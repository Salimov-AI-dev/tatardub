"""Local, single-clip research worker. The translated stem always passes through OpenVoice."""

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import numpy as np
from tatardub_lab.benchmark import MemorySampler, atomic_json
from tatardub_lab.dialogue_edits import edit_segment
from tatardub_lab.silero import SAMPLE_RATE, SileroTTS
from tatardub_lab.translate_benchmark import NllbTranslator
from tatardub_lab.translation import translation_warnings

from fetch import CACHE, MODELS, verify
from media_ops import assemble, decode, inspect_clip
from voices import RATE, OpenVoice, SpeakerEncoder, cluster, fundamental, reference_audio, resample

LAB = Path(__file__).resolve().parents[2] / "tatardub-lab"


def group_words(words: list[tuple], duration: float) -> list[dict]:
    groups = []
    for start, end, text in words:
        if not text.strip() or end <= start or start >= duration:
            continue
        if groups:
            prev = groups[-1]
            gap = start - prev["end"]
            length = prev["end"] - prev["start"]
            stop = prev["ru"].rstrip().endswith((".", "?", "!", "…"))
            if gap < 0.42 and not (stop and length > 0.65) and length < 9:
                prev["ru"] += text
                prev["end"] = min(duration, max(prev["end"], end))
                continue
        groups.append({"start": max(0, start), "end": min(duration, end), "ru": text.strip()})
    turns = []
    for row in groups:
        if not re.search("[А-Яа-яЁё0-9]", row["ru"]):
            continue
        if turns and row["start"] - turns[-1]["start"] < 0.4:
            turns[-1]["ru"] += " " + row["ru"]
            turns[-1]["end"] = row["end"]
        elif duration - row["start"] > 0.2:
            turns.append(row)
    if not turns:
        raise ValueError("Русская речь не найдена. Проверьте звуковую дорожку.")
    if len(turns) > 100:
        raise ValueError("Больше 100 реплик. Выберите более короткий отрывок.")
    return turns


def recognize(wave: np.ndarray, duration: float) -> list[dict]:
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(CACHE / "faster-whisper-small"),
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
        local_files_only=True,
    )
    segments, _ = model.transcribe(
        wave,
        language="ru",
        beam_size=4,
        temperature=0.0,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 180,
            "min_speech_duration_ms": 150,
        },
    )
    words = [(w.start, w.end, w.word) for s in segments for w in s.words or []]
    return group_words(words, duration)


def sample_turn(wave: np.ndarray, turns: list[dict], i: int) -> np.ndarray:
    t = turns[i]
    start = max(0, t["start"] - 0.075, turns[i - 1]["end"] if i else 0)
    end = min(t["end"] + 0.09, turns[i + 1]["start"] if i + 1 < len(turns) else len(wave) / RATE)
    return wave[round(start * RATE) : round(end * RATE)]


def identify(wave: np.ndarray, turns: list[dict], count: int) -> dict:
    encoder = SpeakerEncoder()
    parts = [sample_turn(wave, turns, i) for i in range(len(turns))]
    vectors = [encoder.embed(resample(p, RATE, 16000)) for p in parts]
    labels = cluster(vectors, count)
    for t, label in zip(turns, labels, strict=True):
        t["speaker"] = label
    return {
        k: reference_audio([p for p, label in zip(parts, labels, strict=True) if k == label])
        for k in sorted(set(labels))
    }


def translate(turns: list[dict]) -> None:
    translator = NllbTranslator()
    try:
        for i, t in enumerate(turns):
            dialogue = {"turns": [{"id": f"line{i}", "text_ru": t["ru"]}]}
            result, meta = translator.translate(dialogue)
            edited = [edit_segment(s["source"], s["translation"]) for s in meta["segments"]]
            tt = " ".join(v for v, _ in edited)
            t.update(
                raw_tt=result[0],
                tt=tt,
                edits=[r for _, r in edited if r],
                warnings=translation_warnings(t["ru"], tt),
            )
    finally:
        translator.close()


def speech(turns: list[dict], refs: dict) -> list[np.ndarray]:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)
    tts = SileroTTS(LAB / ".cache/models/silero/v5_cis_base_nostress.jit")
    voices = {
        k: ("tat_marat" if (fundamental(ref) or 200) < 165 else "tat_albina")
        for k, ref in refs.items()
    }
    waves = []
    for turn in turns:
        turn["carrier"] = voices[turn["speaker"]]
        wave, text = tts.synthesize(turn["tt"], turn["carrier"])
        turn["spoken_tt"] = text
        waves.append(resample(wave, SAMPLE_RATE, RATE))
    return waves


def transfer(turns: list[dict], refs: dict, raw: list[np.ndarray]) -> list[np.ndarray]:
    converter = OpenVoice()
    targets = {k: converter.embed(ref) for k, ref in refs.items()}
    carriers = {t["carrier"] for t in turns}
    sources = {
        name: converter.embed(
            reference_audio([x for t, x in zip(turns, raw, strict=True) if t["carrier"] == name])
        )
        for name in carriers
    }
    converted = []
    for turn, wave in zip(turns, raw, strict=True):
        output = converter.convert(wave, sources[turn["carrier"]], targets[turn["speaker"]])
        turn["voice_model"] = "OpenVoice V2"
        turn["raw_speech_seconds"] = round(len(output) / RATE, 3)
        converted.append(output)
    return converted


def run(
    path: Path,
    folder: Path,
    track: int | None,
    background: int | None,
    speakers: int,
    consent: bool,
    research: bool,
) -> dict:
    if not consent or not research:
        raise ValueError("Нужно подтверждение прав на голоса и режима исследования.")
    started = time.perf_counter()
    prev = started
    report = {
        "schema": 1,
        "status": "processing",
        "stages": {},
        "device": "cpu",
        "gpu_seconds": 0,
        "estimated_cost": None,
        "external_apis": False,
        "speaker_request": speakers,
        "consent": "local-user-confirmed",
        "research_only": True,
        "attempts": 1,
    }
    memory = MemorySampler()

    def stage(name: str, percent: int) -> None:
        nonlocal prev
        now = time.perf_counter()
        if "stage" in report:
            report["stages"][report["stage"]] = round(now - prev, 3)
        prev = now
        report.update(
            stage=name, progress=percent, elapsed=round(now - started, 3), peak_rss=memory.peak
        )
        atomic_json(folder / "progress.json", report)
        print(percent, name, flush=True)
        gc.collect()

    with memory:
        stage("prepare", 2)
        info = inspect_clip(path)
        choices = [a["index"] for a in info["tracks"]]
        if track is None:
            track = next((a["index"] for a in info["tracks"] if a["language"] == "rus"), choices[0])
        if track not in choices or (
            background is not None and (background not in choices or background == track)
        ):
            raise ValueError("Укажите разные дорожки для речи и фона.")
        with path.open("rb") as src:
            report.update(
                input_sha256=hashlib.file_digest(src, "sha256").hexdigest(),
                duration=info["duration"],
                input_bytes=info["size"],
                track=track,
                background=background,
            )
        for model, (_, files) in MODELS.items():
            for name, (size, digest) in files.items():
                verify(CACHE / model.split("/")[-1] / Path(name).name, size, digest)
        original = decode(path, track, info["duration"])
        stage("recognize", 10)
        turns = recognize(resample(original, RATE, 16000), info["duration"])
        report["turns"] = turns
        stage("speakers", 30)
        refs = identify(original, turns, speakers)
        del original
        report["voices"] = [
            {"speaker": k, "seconds": round(len(w) / RATE, 2)} for k, w in refs.items()
        ]
        stage("translate", 40)
        translate(turns)
        stage("speech", 63)
        raw = speech(turns, refs)
        stage("transfer", 75)
        audio = transfer(turns, refs, raw)
        del refs, raw
        stage("export", 91)
        bed = decode(path, background, info["duration"], 2) if background is not None else None
        assemble(folder, path, info, turns, audio, bed)
        report.update(status="completed", output_bytes=(folder / "dub.mp4").stat().st_size)
        stage("done", 100)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speakers", type=int, choices=range(7), default=0)
    parser.add_argument("--track", type=int)
    parser.add_argument("--background", type=int)
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    opts = parser.parse_args()
    opts.out.mkdir(exist_ok=False, parents=True)
    try:
        run(
            opts.video.resolve(),
            opts.out.resolve(),
            opts.track,
            opts.background,
            opts.speakers,
            opts.voice_consent,
            opts.private_research,
        )
    except Exception as e:
        path = opts.out / "progress.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        msg = str(e) if isinstance(e, ValueError) else "Ошибка обработки. Проверьте файл и модели."
        data.update(status="failed", message=msg[:300])
        atomic_json(path, data)
        raise


if __name__ == "__main__":
    main()
