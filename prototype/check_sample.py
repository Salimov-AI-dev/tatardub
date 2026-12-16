"""Check an actual sample run using ground truth only AFTER inference."""

import argparse
import json
from pathlib import Path

from media_ops import decode, inspect_clip, invoke
from voices import RATE, SpeakerEncoder, reference_audio, resample
from worker import sample_turn, speech

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1] / "results"
src = root / "lighthouse/source.mp4"
dest = args.run
a = inspect_clip(src)
b = inspect_clip(dest / "dub.mp4")
assert a["duration"] == b["duration"] == 31 and b["tracks"][0]["language"] == "tat"


def streamhash(path):
    return (
        invoke(
            ["-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "hash", "-hash", "sha256", "pipe:1"]
        )
        .decode()
        .strip()
    )


assert streamhash(src) == streamhash(dest / "dub.mp4")
print("same video", streamhash(src), flush=True)
d = json.loads((dest / "progress.json").read_text(encoding="utf-8"))
turns = d["turns"]
truth = json.loads((root / "lighthouse/source.json").read_text(encoding="utf-8"))["turns"]
for i, t in enumerate(turns):
    mid = (t["start"] + t["end"]) / 2
    expected = next(s for s in truth if s["start"] < mid < s["end"])
    assert t["speaker"] == {28: 1, 26: 2}[expected["speaker"]]
    assert t["start"] < t["audio_end"] <= (turns[i + 1]["start"] if i < len(turns) - 1 else 31)
print(len(turns), "speakers and windows verified", flush=True)
original = decode(src, 1, 31)
dubbed = decode(dest / "dub.mp4", 1, 31)
refs = {
    k: reference_audio(
        [sample_turn(original, turns, i) for i, t in enumerate(turns) if t["speaker"] == k]
    )
    for k in (1, 2)
}
carriers = speech(turns, refs)
m = SpeakerEncoder()


def vec(x):
    return m.embed(resample(x, RATE, 16000))


rows = {}
for k in (1, 2):
    ref = vec(refs[k])
    other = vec(refs[3 - k])
    source = vec(reference_audio([s for t, s in zip(turns, carriers) if t["speaker"] == k]))
    out = vec(
        reference_audio(
            [
                dubbed[round(t["start"] * RATE) : round(t["audio_end"] * RATE)]
                for t in turns
                if t["speaker"] == k
            ]
        )
    )
    rows[k] = {
        "carrier_vs_target": float(ref @ source),
        "converted_vs_target": float(ref @ out),
        "converted_vs_other": float(other @ out),
    }
print(rows)
(dest / "checks.json").write_text(
    json.dumps(
        {
            "speaker_cosine": rows,
            "video": streamhash(src),
            "validated_turns": len(turns),
            "duration": 31,
            "human_review": "pending",
        },
        indent=2,
    )
)
