"""Prepare offline comparison material, keeping any authorized upload inside its existing job."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import load_corpus, atomic_json
from tatardub_lab.translate_benchmark import ROOT as LAB
from tatardub_lab.translation import load_dialogues

from casting import enrollment
from direct_study import prepare
from fetch import CACHE, MODELS, ROOT, SEPARATORS, verify
from voices import RATE, resample
from voice_study import split, save

PUBLIC = ROOT / "results/quality-trial"


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_folder(folder: Path) -> None:
    if folder == PUBLIC:
        return
    if len(folder.parents) < 2 or folder.resolve() != folder:
        raise ValueError("Invalid trial path")
    job = folder.parents[1]
    if (
        job.parent != ROOT / "work/local"
        or folder != job / "output/quality"
        or not job.is_dir()
        or time.time() >= job.stat().st_mtime + 48 * 3600
        or read(job / "settings.json").get("consent") is not True
    ):
        raise ValueError("Missing or expired local consent")


def prepare_speech(folder: Path, report: dict) -> None:
    """Recreate the authorized short speech stem without running ASR, MT or the dub again."""
    from media_ops import MIX_RATE, decode, inspect_clip
    from separation import isolate

    check_folder(folder)
    if folder == PUBLIC or report.get("consent") is not True:
        raise ValueError("Missing permission for this recording")
    source = folder.parents[1] / "input"
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["input_sha256"]:
            raise ValueError("The clip has changed since transcription")
    duration = inspect_clip(source)["duration"]
    if not 0 < duration <= 91:
        raise ValueError("Expected a short recording")
    mode = report["background_mode"]
    if mode == "dedicated":
        voice = decode(source, report["track"], duration)
    else:
        import torch

        torch.set_num_threads(4)
        name = SEPARATORS[mode]
        for filename, (size, digest) in MODELS[name][1].items():
            verify(CACHE / name.split("/")[-1] / filename, size, digest)
        stereo = decode(source, report["track"], duration, 2, rate=MIX_RATE)
        speech, _ = isolate(stereo, mode, lambda i, n: check_folder(folder))
        voice = resample(speech, MIX_RATE, RATE)
    check_folder(folder)
    temp = folder / "speech.tmp.wav"
    sf.write(temp, voice, RATE, subtype="FLOAT")
    os.replace(temp, folder / "speech.wav")


def scripts(folder: Path) -> tuple[list[dict], list[dict], dict[int, np.ndarray]]:
    check_folder(folder)
    if folder == PUBLIC:
        sets = load_dialogues(LAB / "corpus/dialogues.jsonl") + load_dialogues(
            LAB / "corpus/extra_dialogues.jsonl"
        )
        translations = [
            {
                "id": t["id"],
                "scene": n,
                "ru": t["text_ru"],
                "role": t["speaker"],
                "context": d["context"],
            }
            for n, d in enumerate(sets, 1)
            for t in d["turns"]
        ]
        study = ROOT / "results/voice-comparison"
        script_path = study / "prompt-script.json"
        script = read(
            script_path if script_path.exists() else ROOT / "results/voice-profile/progress.json"
        )["turns"]
        seed = read(study / "seed/study.json")
        wave, sr = sf.read(study / "speech.wav", dtype="float32")
        if sr != RATE:
            raise ValueError("Unexpected sample rate")
        refs = {speaker: audio for speaker, (audio, _) in prepare(wave, script, seed).items()}
        trials = [
            {
                "id": f"calm{n}",
                "tt": t["tt"],
                "speaker": t["speaker"],
                "index": t["index"],
                "ru": script[t["index"]]["ru"],
            }
            for n, t in enumerate(seed["turns"], 1)
        ]
        rows = {r["id"]: r["text_tt"] for r in load_corpus(LAB / "corpus/tts.jsonl")}
        for i, k in enumerate(["tt22", "tt23", "tt24", "tt25", "tt30"]):
            trials.append({"id": k, "tt": rows[k], "speaker": 1 + i % 2})
        trials += [
            {"id": "stress", "tt": "Мин чемпион булам!", "speaker": 1},
            {"id": "letters", "tt": "Җәй көне безнең авылда өч көн яңгыр яуды.", "speaker": 2},
        ]
    else:
        plan = read(folder / "scene.json")
        report = read(folder.parent / "progress.json")
        if not (folder / "speech.wav").exists():
            prepare_speech(folder, report)
        script = report["turns"]
        wave, sr = sf.read(folder / "speech.wav", dtype="float32")
        if wave.ndim != 1 or sr != RATE or len(wave) > 91 * RATE:
            raise ValueError("Expected a short mono speech track")
        allowed = {"index", "speaker", "ru", "tt", "pause_after"}
        if any(
            set(t) - allowed
            or any(
                not isinstance(t.get(k), str) or not t[k].strip() or len(t[k]) > 500
                for k in ("tt", "ru")
            )
            for t in plan["lines"]
        ):
            raise ValueError("Invalid trial fields")
        trials = [{**t, "id": f"clip{i}"} for i, t in enumerate(plan["lines"], 1)]
        held = [t["index"] for t in trials]
        clips, _ = split(wave, script, held)
        refs = {}
        for role, indices in plan["reference"].items():
            speaker = int(role)
            if (
                not indices
                or len(set(indices)) != len(indices)
                or any(
                    i in held or not 0 <= i < len(clips) or script[i]["speaker"] != speaker
                    for i in indices
                )
            ):
                raise ValueError("Contaminated or mismatched reference")
            refs[speaker] = enrollment([clips[i] for i in indices])
        translations = [
            {
                "id": t["id"],
                "scene": 1,
                "role": str(t["speaker"]),
                "context": "Фрагмент мультфильма",
                "ru": t["ru"],
            }
            for t in trials
        ]
    for t in trials:
        if t["speaker"] not in refs or not RATE <= len(refs[t["speaker"]]) <= 7 * RATE:
            raise ValueError("Expected a separate 1–7 s reference for each speaker")
        if "index" in t:
            row = script[t["index"]]
            if t["speaker"] != row["speaker"]:
                raise ValueError("Changed role")
            t["start"] = row["start"]
            t["end"] = row["end"]
            orig = wave[round(RATE * t["start"]) : round(RATE * t["end"])]
            t["original"] = t["id"] + "-ru.wav"
            if not (folder / t["original"]).exists():
                save(folder / t["original"], orig)
            if "pause_after" in t:
                t["pause_s"] = first_pause(orig)
            if folder == PUBLIC:
                t["control"] = t["id"] + "-control.wav"
                control = study / f"seed/{t['index']:02d}.wav"
                dest = folder / t["control"]
                if not dest.exists():
                    dest.write_bytes(control.read_bytes())
        else:
            t["original"] = f"voice{t['speaker']}-ru.wav"
            if not (folder / t["original"]).exists():
                save(folder / t["original"], refs[t["speaker"]])
    return translations, trials, refs


def first_pause(wave: np.ndarray) -> float:
    """Find the first interior low-energy run after the exclamation in a marked test line."""
    hop = round(RATE * 0.01)
    frames = wave[: len(wave) // hop * hop].reshape(-1, hop)
    power = np.mean(frames**2, axis=1)
    quiet = power < power.max() * 10 ** (-3.2)
    for begin, end in np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2):
        if begin >= 12 and end + 12 < len(quiet) and 10 <= end - begin <= 55:
            return round(float(end - begin) * hop / RATE, 3)
    raise ValueError("Check pause manually")


def initialize(folder: Path):
    if folder == PUBLIC:
        folder.mkdir(parents=True, exist_ok=True)
    translations, trials, refs = scripts(folder)
    manifest = {
        "translations": translations,
        "trials": trials,
        "reference_seconds": {str(k): round(len(x) / RATE, 4) for k, x in refs.items()},
    }
    path = folder / "inputs.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Trial inputs changed; use a fresh study")
    if not path.exists():
        atomic_json(path, manifest)
    return manifest, refs
