"""Pinned Windows GPU inference assets. Downloads are independent of uploaded clips."""

import urllib.request
import zipfile
from pathlib import Path

from fetch import CACHE, verify
from fetch_trial import download

ASR = CACHE / "faster-whisper-large-v3"
FILES = {
    "config.json": (2394, "75336feae814999bae6ccccdecf177639ffc6f9d"),
    "model.bin": (3087284237, "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
    "preprocessor_config.json": (340, "931c77a740890c46365c7ae0c9d350ba3cca908f"),
    "tokenizer.json": (2480617, "3a5e2ba63acdcac9a19ba56cf9bd27f185bfff61"),
    "vocabulary.json": (1068114, "0adcd01e7c237205d593b707e66dd5d7bc785d2d"),
}
VULKAN = CACHE / "llama-vulkan-b12977"
EVENTS = CACHE / "yamnet-onnx"
EVENT_FILES = {
    "yamnet.onnx": (16093406, "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd"),
    "yamnet_class_map.csv": (14096, "9c07d818a6fba1a31c2950732c2fe49a16687c5a"),
}


def fetch_events():
    for file, (size, digest) in EVENT_FILES.items():
        download(
            dict(
                repo="mydubber-org/yamnet-onnx",
                rev="fc1697c7001385c7aead5a7411cf0474a4812a5d",
                file=file,
                size=size,
                digest=digest,
            )
        )


def fetch_torch():
    download(
        dict(
            repo="cuda-wheels",
            file="torch-2.8.0+cu126-cp312-cp312-win_amd64.whl",
            url="https://download-r2.pytorch.org/whl/cu126/torch-2.8.0%2Bcu126-cp312-cp312-win_amd64.whl",
            size=2915418348,
            digest="f6c79eac0018f9d131479ee1b7a68edb030619a316bfbc69275043aa4f338e4c",
        )
    )


def fetch_asr():
    for file, (size, digest) in FILES.items():
        download(
            dict(
                repo="Systran/faster-whisper-large-v3",
                rev="edaa852ec7e145841d8ffdb056a99866b5f0a478",
                file=file,
                size=size,
                digest=digest,
            )
        )


def fetch_vulkan():
    name = "llama-b12977-bin-win-vulkan-x64.zip"
    archive = CACHE / name
    if not archive.exists():
        urllib.request.urlretrieve(
            "https://github.com/ggml-org/llama.cpp/releases/download/b12977/" + name, archive
        )
    verify(archive, 38599391, "7eb25d19b6279242eadcd6bca45a1ffb2660b7de7fe074014ae6e2dc739c511f")
    VULKAN.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.namelist():
            path = Path(item)
            if path.name == "llama-server.exe" or path.suffix == ".dll":
                (VULKAN / path.name).write_bytes(z.read(item))


if __name__ == "__main__":
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(fn) for fn in (fetch_asr, fetch_vulkan, fetch_torch, fetch_events)]
        for job in jobs:
            job.result()
