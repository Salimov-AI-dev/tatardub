"""Compare direct Anadil with the two synthetic Russian role references only.

Run from the prototype directory with python -m benchmarks.voice_identity.
No actor identification, user uploads or network calls.
"""

import json
from pathlib import Path

import numpy as np
import soundfile as sf

from fetch import ROOT
from role_match import ERes2NetV2
from voices import SpeakerEncoder, resample


def assess(encoder, references, samples):
    refs = {speaker: encoder.embed(wave) for speaker, wave in references.items()}
    margins = {}
    for key, (speaker, wave) in samples.items():
        vec = encoder.embed(wave)
        other = max(vec @ ref for k, ref in refs.items() if k != speaker)
        margins[key] = round(float(vec @ refs[speaker] - other), 4)
    return {
        "nearer_expected": sum(v > 0 for v in margins.values()),
        "total": len(margins),
        "cosine_margins": margins,
    }


def load(folder: Path, name: str):
    path = (folder / name).resolve()
    if path.parent != folder.resolve() or path.suffix != ".wav":
        raise ValueError("Unexpected test file")
    wave, sr = sf.read(path, dtype="float32")
    if wave.ndim != 1 or not np.isfinite(wave).all():
        raise ValueError("Invalid reference")
    return resample(wave, sr, 16000)


def main():
    folder = ROOT / "results/quality-trial"
    refs = {i: load(folder, f"voice{i}-ru.wav") for i in [1, 2]}
    direct = json.loads((folder / "anadil.json").read_text("utf8"))["rows"]
    control = json.loads((folder / "control.json").read_text("utf8"))["rows"]
    if not direct or direct.keys() != control.keys():
        raise ValueError("Missing trials")
    for k, row in direct.items():
        if any(row[field] != control[k][field] for field in ("tt", "speaker", "reference_hash")):
            raise ValueError("Expected matched trials")
    output = {}
    for label, rows in [("direct", direct), ("silero_seed", control)]:
        samples = {k: (v["speaker"], load(folder, v["wav"])) for k, v in rows.items()}
        output[label] = {
            cls.__name__: assess(cls(), refs, samples) for cls in (SpeakerEncoder, ERes2NetV2)
        }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
