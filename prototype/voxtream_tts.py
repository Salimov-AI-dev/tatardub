"""Local Tatar synthesis with the pinned VoXtream3 runtime."""

import gc
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from fetch_voxtream import ROOT, MIMI, REDIM, check
from media_ops import capacity, fit, trim_padding
from voices import RATE, resample


def configure():
    os.environ.update(
        NO_TORCH_COMPILE="1", NO_CUDA_GRAPH="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    sys.path[:0] = [str(ROOT.parent / "vt-runtime"), str(ROOT)]

    import espeakng_loader as loader

    os.environ["ESPEAK_LIBRARY"] = loader.get_library_path()
    os.environ["ESPEAK_DATA_PATH"] = loader.get_data_path()


def load_engine(gpu: bool):
    import torch
    from voxtream import generator
    from voxtream.config import SpeechGeneratorConfig
    from voxtream.resources import resource_path
    from voxtream.utils.generator import setup
    from redimnet2 import ReDimNet2Wrap

    def local_speaker(config, device, dtype):
        state = torch.load(ROOT / REDIM, map_location="cpu", weights_only=True)
        model = ReDimNet2Wrap(**state["model_config"])
        model.load_state_dict(state["state_dict"])
        model.to(device, dtype=dtype)
        model.spec.float()
        model.bn.float()
        return model.eval()

    def local_codec(repo, name):
        if name != MIMI:
            raise ValueError("Unexpected codec")
        return str(ROOT / MIMI)

    settings = json.loads(resource_path("configs/generator.json").read_text("utf8"))
    settings.update(
        model_repo=str(ROOT),
        gguf=False,
        phonemizer="espeak-lib",
        cache_prompt=False,
        max_audio_length_ms=30000,
    )
    config = SpeechGeneratorConfig(**settings)
    # This worker serves one job. Restore package hooks even if initialization fails.
    available = torch.cuda.is_available
    old_dtype = generator.DTYPE_MAP["cuda"]
    old_speaker = generator.load_speaker_encoder
    old_download = setup.hf_hub_download
    try:
        if not gpu:
            torch.cuda.is_available = lambda: False
        elif not torch.cuda.is_bf16_supported(including_emulation=False):
            generator.DTYPE_MAP["cuda"] = torch.float32
        generator.load_speaker_encoder = local_speaker
        setup.hf_hub_download = local_codec
        return generator.SpeechGenerator(config)
    finally:
        generator.DTYPE_MAP["cuda"] = old_dtype
        generator.load_speaker_encoder = old_speaker
        setup.hf_hub_download = old_download
        torch.cuda.is_available = available


def render_lines(engine, roles, turns, duration, report, stage, folder):
    from tatardub_lab.text import normalize_tatar
    import torch

    device = engine.ctx.device
    report["tts_device"] = device
    prompts = {}
    audio = []
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for i, t in enumerate(turns):
            k = t["speaker"]
            path = Path(temp) / f"role-{k}.wav"
            if k not in prompts:
                sample = roles[k].audio
                if len(sample) < RATE:
                    sample = np.tile(sample, int(np.ceil(RATE / len(sample))))
                sf.write(path, sample, RATE)
                prompts[k] = engine.encode_prompt(path)
            text = normalize_tatar(t["tt"])
            torch.manual_seed(1729 + i)
            np.random.seed(1729 + i)
            frames = [
                frame
                for frame, _ in engine.generate_stream(
                    prompt_audio_path=path, prompt_encoding=prompts[k], text=text, language="tt"
                )
            ]
            if not frames:
                raise ValueError("VoXtream3 не вернула звук.")
            raw = np.concatenate(frames).astype("f")
            if not np.isfinite(raw).all() or np.max(abs(raw)) < 1e-5:
                raise ValueError("VoXtream3 вернула некорректный звук.")
            wave = trim_padding(resample(raw, engine.config.mimi_sr, RATE))
            fitted, speed = fit(wave, capacity(turns, i, duration))
            audio.append(fitted)
            t.update(
                spoken_tt=text,
                synthesis_device=device,
                voice_model="VoXtream3",
                raw_speech_seconds=round(len(wave) / RATE, 3),
                tempo=round(speed, 3),
                timing_warning=speed > 1.35,
            )
            stage("speech", 77 + round(18 * (i + 1) / len(turns)))
    return audio


def synthesize(original, turns, duration, report, stage, roles, folder):
    from dub_gpu import memory_mib
    from polyphony import enroll

    stage("references", 75)
    if roles is None:
        roles = enroll(original, turns)
    report["voices"] = [
        dict(
            speaker=k,
            seconds=round(len(p.audio) / RATE, 2),
            reference_turns=list(p.indices),
            review=["short_sample"] if len(p.audio) < 3 * RATE else [],
        )
        for k, p in roles.items()
    ]
    stage("speech", 77)
    configure()
    check()
    import torch

    gpu = memory_mib() >= 3800 and torch.cuda.is_available()
    torch.set_num_threads(4)
    if gpu:
        try:
            return render_lines(load_engine(True), roles, turns, duration, report, stage, folder)
        except RuntimeError as exc:
            report["tts_fallback"] = type(exc).__name__
        gc.collect()
        torch.cuda.empty_cache()
    return render_lines(load_engine(False), roles, turns, duration, report, stage, folder)
