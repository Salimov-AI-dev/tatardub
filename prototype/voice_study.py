"""Re-render selected turns on disjoint enrollment audio for a local blind test."""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import MemorySampler, atomic_json

from media_ops import capacity, fit
from voices import RATE, reference_audio, resample


def split(
    wave: np.ndarray, turns: list[dict], indices: list[int]
) -> tuple[list[np.ndarray], dict[int, np.ndarray]]:
    if (
        not indices
        or len(set(indices)) != len(indices)
        or min(indices) < 0
        or max(indices) >= len(turns)
    ):
        raise ValueError("Укажите номера контрольных реплик без повторов.")
    samples = []
    end = 0
    for t in turns:
        start, stop = round(t["start"] * RATE), round(t["end"] * RATE)
        if start < end or stop <= start or stop > len(wave):
            raise ValueError("Контрольные интервалы должны быть раздельными и внутри записи.")
        samples.append(wave[start:stop])
        end = stop
    refs = {}
    for k in sorted({t["speaker"] for t in turns}):
        clips = [s for i, s in enumerate(samples) if i not in indices and turns[i]["speaker"] == k]
        if not clips:
            raise ValueError("Каждой роли нужна отдельная запись помимо контрольных реплик.")
        refs[k] = reference_audio(clips)
    return samples, refs


def save(path: Path, wave: np.ndarray) -> None:
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-5:
        raise ValueError("Некорректный звук пробы.")
    # Match perceived playback level approximately without clipping or compression.
    gain = min(0.085 / np.sqrt(np.mean(wave**2)), 0.96 / np.max(np.abs(wave)))
    sf.write(path, wave * gain, RATE, subtype="PCM_16")


def study(wave: np.ndarray, script: list[dict], indices: list[int], dest: Path, mode: str) -> None:
    from worker import audition, classic_converter, speech

    turns = [{k: row[k] for k in ("tt", "speaker", "start", "end")} for row in script]
    samples, refs = split(wave, turns, indices)
    out = dest / mode
    out.mkdir(parents=True, exist_ok=False)
    duration = len(wave) / RATE
    started = time.perf_counter()
    report = {"mode": mode, "rate": RATE, "device": "cpu", "turns": []}

    def progress(i: int, n: int):
        print(mode, "role", i, n, round(time.perf_counter() - started, 1), flush=True)

    with MemorySampler() as memory:
        casting = None
        if mode != "classic":
            casting = audition(samples, turns, progress, frozenset(indices))
            if mode == "seed":
                previous = json.loads((dest / "profile/study.json").read_text(encoding="utf-8"))
                for role, earlier in zip(casting.details, previous["roles"], strict=True):
                    if any(role[k] != earlier[k] for k in ("speaker", "reference_turns")):
                        raise ValueError("Для сравнения нужны одни и те же образцы.")
                    casting.carriers[role["speaker"]] = earlier["carrier"]
                casting.details = previous["roles"]
                casting.use_seed()
                report["steps"] = 20
                if os.getenv("TATARDUB_SEED_DML") == "1":
                    report.update(device="cpu+directml", gpu_seconds=None)
            report["converter"] = casting.name
            report["roles"] = casting.details
        raw = speech(turns, refs, duration, casting)
        convert = casting.convert if casting else classic_converter(turns, refs, raw)
        for i in indices:
            t = turns[i]
            x, tempo = fit(raw[i], capacity(turns, i, duration))
            if mode == "seed":
                prev = next(r for r in previous["turns"] if r["index"] == i)
                if (
                    any(
                        t[k] != prev[k] for k in ("speaker", "start", "end", "carrier", "spoken_tt")
                    )
                    or round(tempo, 3) != prev["tempo"]
                ):
                    raise ValueError("Различаются текст, роль или темп.")
            y = convert(t["speaker"], t["carrier"], x)
            if len(y) > capacity(turns, i, duration):
                raise ValueError("Реплика вышла за пределы окна.")
            save(out / f"{i:02d}.wav", y)
            if mode == "classic":
                save(out / f"{i:02d}-original.wav", samples[i])
            report["turns"].append(
                {"index": i, "tempo": round(tempo, 3), "seconds": round(len(y) / RATE, 3), **t}
            )
            print(
                mode,
                "turn",
                i,
                t["speaker"],
                t["carrier"],
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    report.update(elapsed=round(time.perf_counter() - started, 3), peak_rss=memory.peak)
    atomic_json(out / "study.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", type=Path, required=True, help="Local separated speech WAV")
    parser.add_argument("--script", type=Path, required=True, help="Trusted local worker report")
    parser.add_argument(
        "--turns", type=int, nargs="+", required=True, help="Zero-based held-out turns"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("classic", "profile", "seed"),
        default=["classic", "profile", "seed"],
    )
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    args = parser.parse_args()
    info = sf.info(args.speech)
    if info.duration > 91 or info.channels > 2 or info.samplerate > 96000:
        parser.error("Use a short mono or stereo speech stem")
    src, sr = sf.read(args.speech, dtype="float32", always_2d=True)
    wave = resample(src.mean(1), sr, RATE)
    script = json.loads(args.script.read_text(encoding="utf-8"))["turns"]
    for mode in args.modes:
        study(wave, script, args.turns, args.out, mode)
        gc.collect()


if __name__ == "__main__":
    main()
