"""Acquire only pinned inference files. Run once before starting the offline worker."""

import concurrent.futures
import hashlib
import os
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "dub"
SEPARATORS = {"tiger-dnr": "audiojs/tiger-dnr", "mdx-voc-ft": "aaatmy/uvr-mdx-net-onnx"}
MODELS = {
    SEPARATORS["mdx-voc-ft"]: (
        "1d1cf7c799e578a6ba1167c6ecbb010fe4c92649",
        {
            "UVR-MDX-NET-Voc_FT.onnx": (
                66762490,
                "534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
            )
        },
    ),
    SEPARATORS["tiger-dnr"]: (
        "65072a210374cac07ea2ac30a85a4a0b7c71a652",
        {
            "tiger.int8.onnx": (
                7320735,
                "2189859ac7e89cf4d9d284c6f393e737aaa2b3233ed7ee424ad622012bce7bca",
            )
        },
    ),
    "Systran/faster-whisper-small": (
        "536b0662742c02347bc0e980a01041f333bce120",
        {
            "config.json": (2370, "e5047537059bd8f182d9ca64c470201585015187"),
            "tokenizer.json": (2203239, "7818adb6de9fa3064d3ff81226fdd675be1f6344"),
            "vocabulary.txt": (459861, "c9074644d9d1205686f16d411564729461324b75"),
            "model.bin": (
                483546902,
                "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
            ),
        },
    ),
    "OpenVoiceOS-Model-Exports/openvoice-v2": (
        "18784f1ea6ad13cb527551c9eaca35ecce349fa0",
        {
            "tone_ref_encoder.onnx": (
                3259275,
                "3dd4918cab90e1acf7fa5c6f7539c27710e7a3cdfba550468c5ea49399178bf7",
            ),
            "tone_converter.onnx": (
                128051288,
                "7d7ee834c230037ead5cd6b64d44fcd842fbab5cd4cf6fe3ab381fad763325e9",
            ),
        },
    ),
    "onnx-community/wespeaker-voxceleb-resnet34-LM": (
        "6a61a1833ff2583aabeba044f5c8221f00b67ceb",
        {
            "onnx/model.onnx": (
                26535549,
                "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb",
            )
        },
    ),
}


def verify(path: Path, size: int, digest: str) -> None:
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path.name}")
    if len(digest) == 40:
        actual = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
    else:
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Digest mismatch for {path.name}")


def get(url: str, size: int, start: int, end: int) -> bytes:
    whole = start == 0 and end == size - 1
    headers = {} if whole else {"Range": f"bytes={start}-{end}"}
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=55
            ) as r:
                if not whole and r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise OSError("Bad response range")
                data = r.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Truncated download")
                return data
        except OSError as exc:
            if attempt == 4:
                raise
            print("Retry", start, type(exc).__name__, flush=True)
            time.sleep(attempt + 1)
    raise RuntimeError("Unreachable")


def download(url: str, path: Path, size: int, digest: str) -> None:
    if path.exists():
        verify(path, size, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    offset = partial.stat().st_size if partial.exists() else 0
    chunk = 4 * 1024 * 1024
    with partial.open("ab") as out, concurrent.futures.ThreadPoolExecutor(8) as pool:
        while offset < size:
            batch = [
                pool.submit(get, url, size, i, min(i + chunk, size) - 1)
                for i in range(offset, min(offset + 8 * chunk, size), chunk)
            ]
            for future in batch:
                block = future.result()
                out.write(block)
                offset += len(block)
            print(path.name, round(100 * offset / size), flush=True)
    verify(partial, size, digest)
    os.replace(partial, path)


if __name__ == "__main__":
    for model, (revision, files) in MODELS.items():
        for name, (size, digest) in files.items():
            path = CACHE / model.split("/")[-1] / Path(name).name
            download(
                f"https://huggingface.co/{model}/resolve/{revision}/{name}", path, size, digest
            )
            print("Verified", path.name, flush=True)
