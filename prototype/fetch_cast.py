"""Pinned offline diarization and separation graphs."""

import concurrent.futures
from fetch import verify
from fetch_trial import download, local_path

NEMO = "NealCaren/Nemotron-3-Diarization-ONNX"
REV = "46642c09b3bd014c5ceb19d20524fa2f1dc27dee"
ASSETS = [
    (
        NEMO,
        REV,
        "embed.onnx",
        2102458,
        "2e8796e42286abe2e2d7d44a97fab7e5a7d06b2d4cbee82a3a0f730cfff84a33",
    ),
    (
        NEMO,
        REV,
        "mel_filters.bin",
        131584,
        "bce5ec5f194a5913f6508cee5a85512e7bad2352db8fc28f5c6ff75af8b09137",
    ),
    (
        NEMO,
        REV,
        "step_int8.onnx",
        103325385,
        "1f18a5aed4909677d3618c9e6ed6e3003720b6d6e766f0f8b337aa4fcb0a9d2a",
    ),
    (
        "codebucketsolutions/sepformer-whamr16k-onnx",
        "9e2bd8ea10824394f796a1a5229a0478dce3d119",
        "sepformer.onnx",
        106063776,
        "759a0326c99b6fc695bebb7ac9c8037c3d15d44ecf277c07d8d6edfb44db0084",
    ),
    (
        "codebucketsolutions/sepformer-libri3mix-onnx",
        "5c81d94214440c8acb244e7cc6818b9d7f2dca5e",
        "sepformer.onnx",
        106327838,
        "65b7690b243b66c8b60bde174f6f821c7008fec41570d2287e1fe2b43a16975e",
    ),
]
FILES = [dict(repo=r, rev=v, file=f, size=s, digest=h) for r, v, f, s, h in ASSETS]
PATHS = [local_path(a) for a in FILES]


def installed():
    return all(
        p.is_file() and p.stat().st_size == a["size"] for p, a in zip(PATHS, FILES, strict=True)
    )


def checked(i):
    a = FILES[i]
    verify(PATHS[i], a["size"], a["digest"])
    return PATHS[i]


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(download, FILES))
