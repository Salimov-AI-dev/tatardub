"""Local Tatar synthesis with the pinned VoXtream3 runtime."""

import gc
from phonetics_tt import tatar_pronunciation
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
        return generator.SpeechGenerator(
            config,
            spk_rate_config=json.loads(
                resource_path("configs/speaking_rate.json").read_text("utf8")
            ),
        )
    finally:
        generator.DTYPE_MAP["cuda"] = old_dtype
        generator.load_speaker_encoder = old_speaker
        setup.hf_hub_download = old_download
        torch.cuda.is_available = available


def emotional_samples(original, roles, turns):
    samples = {}
    if original is None:
        return samples
    for i, t in enumerate(turns):
        k = t["speaker"]
        emotion = t.get("emotion", "neutral")
        if (
            emotion == "neutral"
            or t.get("emotion_confidence", 0) < 0.58
            or t.get("reference_source") != "solo"
            or i not in roles[k].indices
        ):
            continue
        a, b = t.get("clean_interval", (t["start"], t["end"]))
        sample = original[round(a * RATE) : round(b * RATE)]
        if RATE * 1.5 <= len(sample) <= RATE * 7 and len(sample) > len(
            samples.get((k, emotion), [])
        ):
            samples[k, emotion] = sample
    return samples


def best_take(engine, path, prompt, t, seed, room, reader):
    from tatardub_lab.text import normalize_tatar
    from dialogue import syllables
    from pacing import relax
    from expressive import transfer
    from speech_review import playback_match
    from itertools import repeat
    import torch

    text = normalize_tatar(t["tt"])
    source = t.get("prosody")
    count = syllables(text)
    if source:
        target = max(
            0.3, min(room / RATE, t["end"] - t["start"]) - sum(p[1] for p in source["pauses"])
        )
        rate = float(np.clip(syllables(text) / target, 2.5, 4.8))
    best = None
    for attempt in range(3):
        torch.manual_seed(seed + attempt * 10000)
        np.random.seed(seed + attempt * 10000)
        options = {"speaking_rate": repeat(rate)} if source else {}
        frames = [
            frame
            for frame, _ in engine.generate_stream(
                prompt_audio_path=path, prompt_encoding=prompt, text=text, language="tt", **options
            )
        ]
        if not frames:
            continue
        raw = np.concatenate(frames).astype("f")
        if not np.isfinite(raw).all() or np.max(abs(raw)) < 1e-5:
            continue
        wave = trim_padding(resample(raw, engine.config.mimi_sr, RATE))
        if len(wave) > 4 * room:
            if source:
                rate = 4.8
            continue
        fitted, speed = fit(wave, room)
        if source and speed == 1:
            fitted, speed = relax(fitted, room, count)
        meta = dict(
            spoken_tt=text,
            synthesis_device=engine.ctx.device,
            voice_model="VoXtream3",
            raw_speech_seconds=round(len(wave) / RATE, 3),
            tempo=round(speed, 3),
            timing_warning=speed > 1.15,
        )
        if source:
            meta.update(prosody=source, speaking_rate=round(rate, 2))
            if "emotion" in t:
                meta["emotion"] = t["emotion"]
            if "hold" in t:
                meta["hold"] = t["hold"].copy()
            fitted = transfer(fitted, meta, room)
        match = 1.0
        if reader:
            heard = reader.read(fitted)
            match = playback_match(text, heard)
            meta.update(heard_tt=heard, speech_match=round(match, 3))
        density = count * RATE / max(1, len(fitted))
        meta["syllables_per_second"] = round(density, 2)
        meta["timing_warning"] = bool(speed > 1.15 or (count >= 5 and density > 6.2))
        score = match - 1.15 * max(0, speed - 1.08) - 0.07 * max(0, density - 5.5)
        if best is None or score > best[0]:
            best = (score, meta, fitted)
        if match >= 0.78 and speed <= 1.10:
            break
        if source:
            rate = min(4.8, rate * 1.07) if speed > 1.15 else max(2.5, rate * 0.94)
    if best is None:
        raise ValueError("VoXtream3 не вернула пригодную для синхронизации речь.")
    t.update(best[1], attempts=attempt + 1)
    return best[2]


def render_lines(engine, roles, turns, duration, report, stage, folder, original=None):
    from speech_review import TatarReader, ready
    from prosody import suggest_hold
    from pacing import allocate

    report["tts_device"] = engine.ctx.device
    reader = TatarReader() if original is not None and ready("tt") else None
    if reader:
        report.setdefault("review_models", []).append("Whisper large-v3 TT")
    samples = emotional_samples(original, roles, turns)
    # Prefer the stable role prompt to a short or unrepresentative emotional clip.
    samples = {
        k: x for k, x in samples.items() if len(x) >= max(3 * RATE, 0.75 * len(roles[k[0]].audio))
    }
    prompts = {}
    audio = []
    previous_end = 0.0
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for i, t in enumerate(turns):
            k = t["speaker"]
            key = (k, t.get("emotion", "neutral"))
            if key not in samples:
                key = (k, "neutral")
            if key not in prompts:
                sample = samples.get(key, roles[k].audio)
                if len(sample) < RATE:
                    sample = np.tile(sample, int(np.ceil(RATE / len(sample))))
                suffix = "" if key[1] == "neutral" else f"-{len(prompts)}"
                path = Path(temp) / f"role-{k}{suffix}.wav"
                sf.write(path, sample, RATE)
                prompts[key] = (path, engine.encode_prompt(path))
            t["prompt_emotion"] = key[1]
            if (
                original is not None
                and not t.get("separated")
                and (hint := suggest_hold(t, original))
            ):
                t["hold"] = hint
            allocate(turns, i, duration, previous_end)
            room = capacity(turns, i, duration) if "start" in t else round(duration * RATE)
            audio.append(best_take(engine, *prompts[key], t, 1729 + i, room, reader))
            previous_end = max(previous_end, t.get("start", 0) + len(audio[-1]) / RATE)
            stage("speech", 77 + round(18 * (i + 1) / len(turns)))
    return audio


@tatar_pronunciation()
def _configured_synthesis(original, turns, duration, report, stage, roles, folder):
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
    check()
    import torch

    gpu = memory_mib() >= 3800 and torch.cuda.is_available()
    torch.set_num_threads(4)
    if gpu:
        try:
            return render_lines(
                load_engine(True), roles, turns, duration, report, stage, folder, original
            )
        except RuntimeError as exc:
            report["tts_fallback"] = type(exc).__name__
        gc.collect()
        torch.cuda.empty_cache()
    return render_lines(load_engine(False), roles, turns, duration, report, stage, folder, original)


def synthesize(original, turns, duration, report, stage, roles, folder):
    configure()
    return _configured_synthesis(original, turns, duration, report, stage, roles, folder)
