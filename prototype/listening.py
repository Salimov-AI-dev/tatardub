"""Build a self-contained, offline, randomized listening test with a separate answer key."""

import argparse
import base64
import io
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import atomic_json

from voices import RATE


def build(sets: list[Path], dest: Path, seed: int) -> None:
    rng = random.Random(seed)
    modes = ["classic", "profile", "seed"]
    cases = []
    key = []
    pieces = []
    for group, folder in enumerate(sets, 1):
        baseline = json.loads((folder / "classic/study.json").read_text(encoding="utf-8"))["turns"]
        for line in baseline:
            i = line["index"]
            options = rng.sample(modes, len(modes))
            key.append({"case": len(key) + 1, "group": group, "turn": i, "order": options})
            paths = [
                folder / f"classic/{i:02d}-original.wav",
                *(folder / k / f"{i:02d}.wav" for k in options),
            ]
            audio = []
            start = round(sum(len(p) for p in pieces) / RATE, 1)
            for path in paths:
                data = path.read_bytes()
                x, rate = sf.read(io.BytesIO(data), dtype="float32")
                if rate != RATE or x.ndim != 1 or not np.isfinite(x).all() or abs(x).max() < 0.01:
                    raise ValueError("Проверьте звук контрольной записи.")
                audio.append(base64.b64encode(data).decode("ascii"))
                pieces.extend((x, np.zeros(round(0.48 * RATE), dtype="f")))
            pieces.append(np.zeros(RATE, dtype="f"))
            key[-1]["reel_start"] = start
            cases.append(
                {
                    "group": group,
                    "role": line["speaker"],
                    "text": line["tt"],
                    "time": line["start"],
                    "audio": audio,
                }
            )
    dest.mkdir(exist_ok=False, parents=True)
    template = Path(__file__).with_name("listening.html").read_text(encoding="utf-8")
    # No filenames, speaker names or model labels in the blind player.
    payload = json.dumps(cases, ensure_ascii=True).replace("<", "\\u003c")
    (dest / "listen.html").write_text(template.replace("__CASES__", payload), encoding="utf-8")
    sf.write(dest / "compare.wav", np.concatenate(pieces), RATE, subtype="PCM_16")
    atomic_json(dest / "key.json", {"seed": seed, "cases": key})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    build(args.study, args.out, args.seed)
