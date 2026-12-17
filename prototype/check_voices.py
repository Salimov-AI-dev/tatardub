"""Compare role matches to held-out originals. No voice embeddings are exported."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tatardub_lab.benchmark import atomic_json
from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

from fetch_verifier import ROOT, verify_verifier
from voices import normalize, resample


class Verifier:
    def __init__(self) -> None:
        verify_verifier()
        torch.set_num_threads(4)
        self.features = Wav2Vec2FeatureExtractor.from_pretrained(ROOT, local_files_only=True)
        self.model = WavLMForXVector.from_pretrained(
            ROOT, local_files_only=True, weights_only=True
        ).eval()

    @torch.inference_mode()
    def read(self, path: Path) -> np.ndarray:
        x, rate = sf.read(path, dtype="float32")
        inputs = self.features(resample(x, rate, 16000), sampling_rate=16000, return_tensors="pt")
        return normalize(self.model(**inputs).embeddings[0].numpy())


def evaluate(root: Path, verifier: Verifier, modes: list[str]) -> None:
    trials = json.loads((root / "classic/study.json").read_text(encoding="utf-8"))["turns"]
    truth = {t["index"]: t["speaker"] for t in trials}
    targets = {i: verifier.read(root / f"classic/{i:02d}-original.wav") for i in truth}
    report = {}
    for mode in modes:
        current = json.loads((root / mode / "study.json").read_text(encoding="utf-8"))["turns"]
        keys = ("index", "speaker", "spoken_tt", "start", "end")
        if [[r[k] for k in keys] for r in trials] != [[r[k] for k in keys] for r in current]:
            raise ValueError("Разметка или текст вариантов расходятся.")
        rows = []
        for i, k in truth.items():
            v = verifier.read(root / mode / f"{i:02d}.wav")
            own = float(v @ targets[i])
            other = max((float(v @ e) for j, e in targets.items() if truth[j] != k), default=None)
            rows.append(
                {
                    "index": i,
                    "target": round(own, 4),
                    "other": None if other is None else round(other, 4),
                }
            )
        report[mode] = rows
        print(mode, rows, flush=True)
    atomic_json(root / "verification.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, nargs="+")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("classic", "profile", "seed"),
        default=["classic", "profile", "seed"],
    )
    args = parser.parse_args()
    verifier = Verifier()
    for root in args.study:
        evaluate(root, verifier, args.modes)
