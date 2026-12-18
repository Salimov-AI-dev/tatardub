"""Diagnose timing and role mix-ups on held-out originals. No embeddings are exported."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import atomic_json

from quality_set import PUBLIC, check_folder, read
from voices import RATE, fundamental


def match(vector: np.ndarray, ident: str, speakers: dict, originals: dict) -> dict:
    """Compare only with other roles when computing the closest impostor."""
    own = float(vector @ originals[ident])
    other = max(
        (float(vector @ x) for k, x in originals.items() if speakers[k] != speakers[ident]),
        default=None,
    )
    return {"target": round(own, 4), "other": None if other is None else round(other, 4)}


def timing(path: Path) -> dict:
    signal, sr = sf.read(path, dtype="float32")
    if sr != RATE or signal.ndim != 1 or not np.isfinite(signal).all() or np.std(signal) < 1e-4:
        raise ValueError("Invalid trial audio")
    hz = fundamental(signal)
    return {"seconds": round(len(signal) / sr, 4), "median_hz": round(hz, 1) if hz else None}


def evaluate(folder: Path, verifier) -> dict:
    check_folder(folder)
    rows = [t for t in read(folder / "inputs.json")["trials"] if "index" in t]
    speakers = {t["id"]: t["speaker"] for t in rows}
    sources = {t["id"]: folder / t["original"] for t in rows}
    targets = {k: verifier.read(src) for k, src in sources.items()}
    reports = {model: read(folder / f"{model}.json")["rows"] for model in ("control", "anadil")}
    scores = {}
    for t in rows:
        check_folder(folder)
        key = t["id"]
        row = {"original": timing(sources[key])}
        for model, cases in reports.items():
            path = folder / cases[key]["wav"]
            row[model] = {**timing(path), **match(verifier.read(path), key, speakers, targets)}
        scores[key] = row
    check_folder(folder)
    atomic_json(folder / "role-check.json", {"model": "WavLM Base Plus SV", "rows": scores})
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-folder", type=Path)
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    args = parser.parse_args()
    from check_voices import Verifier

    verifier = Verifier()
    for folder in [PUBLIC] + ([args.private_folder.resolve()] if args.private_folder else []):
        for key, row in evaluate(folder, verifier).items():
            print(key, row, flush=True)
