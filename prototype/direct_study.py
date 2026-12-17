"""Compare direct Tatar synthesis with an existing private Seed-VC study, without re-dubbing it."""

import argparse
import gc
import json
import time
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import MemorySampler, atomic_json

from casting import enrollment
from direct_tts import FPS, OmniVoice, PromptEncoder
from fetch_direct import weights
from media_ops import capacity
from voice_study import save, split
from voices import RATE, resample


def prepare(
    wave: np.ndarray, script: list[dict], baseline: dict
) -> dict[int, tuple[np.ndarray, str]]:
    """Rebuild each prompt in the order actually used by Seed-VC; never use a held-out turn."""
    trials = baseline["turns"]
    held = [t["index"] for t in trials]
    clips, _ = split(wave, script, held)
    prompts = {}
    for t in trials:
        row = script[t["index"]]
        if any(t[k] != row[k] for k in ("speaker", "start", "end", "tt")):
            raise ValueError("Изменились текст, роль или таймкод контрольной реплики.")
    for role in baseline["roles"]:
        speaker = role["speaker"]
        if not any(t["speaker"] == speaker for t in trials):
            continue
        ids = role["reference_turns"]
        if (
            speaker in prompts
            or not ids
            or len(ids) != len(set(ids))
            or any(
                i in held or not 0 <= i < len(script) or script[i]["speaker"] != speaker
                for i in ids
            )
        ):
            raise ValueError("Нужны отдельные образцы речи той же роли.")
        text = [script[i]["ru"].strip() for i in ids]
        audio = enrollment([clips[i] for i in ids])
        if (
            not all(text)
            or round(len(audio) / RATE, 2) != role["seconds"]
            or any(len(clips[i]) > 7 * RATE for i in ids)
        ):
            raise ValueError("Проверьте длину и расшифровку образцов.")
        prompts[speaker] = (audio, " ".join(text))
    if set(prompts) != {t["speaker"] for t in trials}:
        raise ValueError("Нет образца для одной из ролей.")
    return prompts


def first_reference(baseline: dict, script: list[dict], speaker: int) -> dict:
    """Keep the held-out set intact until validation; only change one role's prompt."""
    roles = []
    if speaker not in {t["speaker"] for t in baseline["turns"]}:
        raise ValueError("У выбранной роли нет контрольных реплик.")
    for role in baseline["roles"]:
        if role["speaker"] == speaker:
            ids = role["reference_turns"]
            if len(ids) < 2:
                raise ValueError("У роли уже один образец.")
            ref = script[ids[0]]
            length = round(ref["end"] * RATE) - round(ref["start"] * RATE)
            role = {**role, "reference_turns": ids[:1], "seconds": round(length / RATE, 2)}
        roles.append(role)
    return {**baseline, "roles": roles}


def render(
    speech: Path,
    script_path: Path,
    study: Path,
    steps: int,
    seed: int,
    first_reference_for: int | None = None,
) -> None:
    info = sf.info(speech)
    if info.duration > 91 or info.channels > 2 or info.samplerate > 96000:
        raise ValueError("Нужна короткая запись речи в моно или стерео.")
    src, sr = sf.read(speech, dtype="float32", always_2d=True)
    wave = resample(src.mean(1), sr, RATE)
    script = json.loads(script_path.read_text(encoding="utf-8"))["turns"]
    baseline = json.loads((study / "seed/study.json").read_text(encoding="utf-8"))
    prompts = prepare(wave, script, baseline)
    mode = "direct"
    if first_reference_for is not None:
        mode = "direct-single"
        baseline = first_reference(baseline, script, first_reference_for)
        changed = prepare(wave, script, baseline)
        prompts = {first_reference_for: changed[first_reference_for]}
    out = study / mode
    if out.exists():
        raise FileExistsError(out)
    weights()
    started = time.perf_counter()
    with TemporaryDirectory(dir=study, prefix=".render-") as temp, MemorySampler() as memory:
        stage = Path(temp)
        encoder = PromptEncoder()
        tokens = {k: encoder.encode(w) for k, (w, _) in prompts.items()}
        del encoder
        gc.collect()
        model = OmniVoice()
        roles = [
            {k: r[k] for k in ("speaker", "reference_turns", "seconds")}
            for r in baseline["roles"]
            if r["speaker"] in prompts
        ]
        report = {
            "mode": mode,
            "model": "OmniVoice quint8 per channel",
            "rate": RATE,
            "device": "cpu",
            "language": "tt",
            "steps": steps,
            "seed": seed,
            "roles": roles,
            "turns": [],
        }
        for trial in baseline["turns"]:
            i, speaker = trial["index"], trial["speaker"]
            if speaker not in prompts:
                continue
            room = capacity(script, i, len(wave) / RATE)
            frames = min(round(trial["seconds"] * FPS), room * FPS // RATE)
            if abs(frames / FPS - trial["seconds"]) > 1 / FPS:
                raise ValueError("Не удалось выдержать длительность контрольной реплики.")
            begin = time.perf_counter()
            y = model.synthesize(
                tokens[speaker], prompts[speaker][1], trial["spoken_tt"], frames, seed + i, steps
            )
            if len(y) > room:
                raise ValueError("Реплика не помещается в доступное окно.")
            save(stage / f"{i:02d}.wav", y)
            row = {k: trial[k] for k in ("index", "speaker", "tt", "spoken_tt", "start", "end")}
            row.update(seconds=len(y) / RATE, elapsed=round(time.perf_counter() - begin, 3))
            report["turns"].append(row)
            print(mode, i, "duration", row["seconds"], "elapsed", row["elapsed"], flush=True)
        elapsed = time.perf_counter() - started
        report.update(
            elapsed=round(elapsed, 3),
            peak_rss=memory.peak,
            rtf=round(elapsed / sum(t["seconds"] for t in report["turns"]), 3),
        )
        atomic_json(stage / "study.json", report)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speech", required=True, type=Path)
    parser.add_argument("--script", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=32, choices=range(1, 65))
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument(
        "--first-reference-for",
        type=int,
        help="Separate trial with only the first reference for this speaker ID",
    )
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    args = parser.parse_args()
    render(args.speech, args.script, args.study, args.steps, args.seed, args.first_reference_for)
