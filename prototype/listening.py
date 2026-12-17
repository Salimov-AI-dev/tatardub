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


def checked_turns(folder: Path, modes: list[str]) -> list[dict]:
    def read(mode: str) -> dict:
        return json.loads((folder / mode / "study.json").read_text(encoding="utf-8"))

    trials = read("classic")["turns"]
    keys = ("index", "speaker", "tt", "spoken_tt", "start", "end")
    if not trials or len({t["index"] for t in trials}) != len(trials):
        raise ValueError("Пустая выборка или повторяющиеся реплики.")
    for mode in modes:
        current = read(mode)["turns"]
        if [[r[k] for k in keys] for r in trials] != [[r[k] for k in keys] for r in current]:
            raise ValueError("Разметка или текст вариантов расходятся.")
    if "direct" in modes and "seed" in modes:

        def references(mode: str) -> dict:
            return {r["speaker"]: r["reference_turns"] for r in read(mode)["roles"]}

        old, new = references("seed"), references("direct")
        for role in {t["speaker"] for t in trials}:
            if not old.get(role) or new.get(role) != old[role]:
                raise ValueError("Проверяемые варианты используют разные образцы голоса.")
    return trials


def build(sets: list[Path], dest: Path, seed: int, *, duel: bool = False) -> None:
    rng = random.Random(seed)
    modes = ["seed", "direct"] if duel else ["classic", "profile", "seed"]
    groups = [checked_turns(folder, modes) for folder in sets]
    if duel:
        # Counterbalance left/right placement, including the odd final trial.
        first = rng.randrange(2)
        sides = [(first + i) % 2 for i in range(sum(map(len, groups)))]
        rng.shuffle(sides)
    cases = []
    key = []
    pieces = []
    for group, (folder, baseline) in enumerate(zip(sets, groups, strict=True), 1):
        for line in baseline:
            i = line["index"]
            if duel:
                options = modes[::-1] if sides.pop() else modes.copy()
            else:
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
    parser.add_argument("--duel", action="store_true", help="Compare saved Seed-VC with direct TTS")
    args = parser.parse_args()
    build(args.study, args.out, args.seed, duel=args.duel)
