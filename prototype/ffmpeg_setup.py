"""Install portable FFmpeg from the checked Windows package, without changing PATH."""

import hashlib
import os
import shutil
import urllib.request
import zipfile

from fetch import CACHE

VERSION = "9.0.1"
PREFIX = f"ffmpeg-{VERSION}-essentials_build"
URL = f"https://github.com/GyanD/codexffmpeg/releases/download/{VERSION}/{PREFIX}.zip"
SHA = "fec81ae03971d9dd4be3ebe02e263bd2ec1d789483f931bdba5f5715e65da2e9"


def main() -> None:
    target = CACHE / "ffmpeg"
    target.mkdir(parents=True, exist_ok=True)
    archive = CACHE / (PREFIX + ".zip")
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=90) as stream, tmp.open("wb") as file:
            while block := stream.read(1024 * 1024):
                if file.tell() + len(block) > 200_000_000:
                    raise ValueError("Unexpected archive size")
                file.write(block)
                if file.tell() % (16 * 1024 * 1024) == 0:
                    print(file.tell(), flush=True)
        os.replace(tmp, archive)
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA:
            raise ValueError("FFmpeg package checksum failed")
    with zipfile.ZipFile(archive) as source:
        for name in ("ffmpeg.exe", "ffprobe.exe"):
            with source.open(f"{PREFIX}/bin/{name}") as src, (target / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
    print("Verified portable FFmpeg", VERSION)


if __name__ == "__main__":
    main()
