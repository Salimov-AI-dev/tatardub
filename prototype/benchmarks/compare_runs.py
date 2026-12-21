"""Verify mechanical equivalence for speed changes on the same local video."""

import argparse
import hashlib
import json
from pathlib import Path

from media_ops import inspect_clip, invoke


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(old, new):
    for key in ("input_sha256", "track", "background", "voice_mode", "speaker_request"):
        if old[key] != new[key]:
            raise ValueError(f"Different {key}")
    if any(r["status"] != "completed" or not r["turns"] for r in (old, new)):
        raise ValueError("Both runs must be complete")
    changes = {}
    if len(old["turns"]) != len(new["turns"]):
        changes["turn_count"] = [len(old["turns"]), len(new["turns"])]
    for field in (
        "ru",
        "tt",
        "spoken_tt",
        "speaker",
        "start",
        "end",
        "audio_end",
        "voice_model",
        "conversion_fallback",
        "timing_warning",
        "speech_match",
    ):
        ids = [
            i
            for i, (before, after) in enumerate(zip(old["turns"], new["turns"]), 1)
            if before.get(field) != after.get(field)
        ]
        if ids:
            changes[field] = ids
    result = dict(changes=changes, turns=len(new["turns"]), elapsed=new["elapsed"])
    if not old.get("cache_hit") and not new.get("cache_hit"):
        result["saved_seconds"] = round(old["elapsed"] - new["elapsed"], 3)
    return result


def validate(baseline, candidate):
    runs = [
        json.loads((folder / "progress.json").read_text("utf8")) for folder in (baseline, candidate)
    ]
    result = compare(*runs)
    result["identical"] = {
        f: digest(baseline / f) == digest(candidate / f)
        for f in ("dub.wav", "dub.mp4", "subtitles.srt")
    }
    mp4 = candidate / "dub.mp4"
    info = inspect_clip(mp4)
    if (
        len(info["tracks"]) != 1
        or info["tracks"][0]["language"] != "tat"
        or abs(info["duration"] - runs[1]["duration"]) > 0.3
    ):
        raise ValueError("Incorrect output track or duration")
    invoke(["-xerror", "-i", mp4, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], timeout=300)
    print(json.dumps(result, indent=2))
    if result["changes"] or not all(result["identical"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    validate(args.baseline, args.candidate)
