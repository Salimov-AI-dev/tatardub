"""Rebuild the Silero → Seed-VC control on exactly the references used by Anadil."""

import argparse
import gc
import hashlib
import os
import time
from pathlib import Path

import numpy as np
from tatardub_lab.benchmark import MemorySampler, atomic_json

from casting import Casting, Profile
from quality_set import check_folder, initialize, read
from seed_voice import SeedVoice
from voice_study import save
from voices import RATE, SpeakerEncoder, resample
from worker import speech, voice_probes


def audition(refs: dict[int, np.ndarray]) -> Casting:
    encoder = SpeakerEncoder()
    roles = {
        k: Profile(x, encoder.embed(resample(x, RATE, 16000)), (), len(x) < 2 * RATE)
        for k, x in refs.items()
    }
    casting = Casting(roles, voice_probes())
    casting.audition(encoder, lambda *args: None)
    return casting


def run(folder: Path):
    with MemorySampler() as memory:
        started = time.perf_counter()
        data, refs = initialize(folder)
        out = folder / "control.json"
        casting = audition(refs)
        trials = [dict(t) for t in data["trials"]]
        # Both candidates use their natural rate, without time stretching.
        waves = speech(trials, refs, casting=casting)
        settings = {
            "model": "Silero v5 CIS + Seed-VC V2",
            "device": "cpu",
            "steps": 20,
            "seed": 42,
            "rate": RATE,
            "carriers": {str(k): v for k, v in casting.carriers.items()},
        }
        report = read(out) if out.exists() else {"settings": settings, "rows": {}}
        if settings != report["settings"]:
            raise ValueError("Changed control settings")
        del casting
        gc.collect()
        model = SeedVoice()
        prompts = {k: model.prepare(x) for k, x in refs.items()}
        report["preparation_seconds"] = round(time.perf_counter() - started, 3)
        for t, wave in zip(trials, waves, strict=True):
            check_folder(folder)
            speaker = t["speaker"]
            key = t["id"]
            meta = {
                "tt": t["tt"],
                "speaker": speaker,
                "spoken_tt": t["spoken_tt"],
                "reference_hash": hashlib.sha256(refs[speaker].tobytes()).hexdigest(),
            }
            prev = report["rows"].get(key)
            if prev:
                if any(prev[k] != v for k, v in meta.items()):
                    raise ValueError("Changed control source")
                if (folder / prev["wav"]).exists():
                    continue
            begin = time.perf_counter()
            audio = model.convert(wave, prompts[speaker])
            elapsed = round(time.perf_counter() - begin, 3)
            check_folder(folder)
            name = key + "-seed.wav"
            tmp = folder / (key + "-seed.tmp.wav")
            save(tmp, audio)
            os.replace(tmp, folder / name)
            report["rows"][key] = {
                **meta,
                "wav": name,
                "seconds": round(len(audio) / RATE, 4),
                "conversion_seconds": elapsed,
                "conversion_rtf": round(elapsed * RATE / len(audio), 3),
            }
            report.update(peak_rss=memory.peak, elapsed=round(time.perf_counter() - started, 3))
            atomic_json(out, report)
            print(folder.name, key, elapsed, round(len(audio) / RATE, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    args = parser.parse_args()
    os.environ.pop("TATARDUB_SEED_DML", None)
    for folder in args.folders:
        run(folder.resolve())
        gc.collect()
