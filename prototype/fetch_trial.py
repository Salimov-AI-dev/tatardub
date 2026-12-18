"""Fetch only the pinned translation and TTS assets. Resume completed 4 MiB blocks."""

import argparse
import concurrent.futures as cf
import json
import os
from pathlib import Path

from fetch import CACHE, get, verify

FILES = json.loads(Path(__file__).with_name("trial_models.json").read_text(encoding="utf-8"))
BLOCK = 4 * 1024**2
STAGES = {"translation": FILES[:1], "voice": FILES[1:]}


def local_path(asset: dict) -> Path:
    return CACHE / asset["repo"].split("/")[-1] / asset["file"]


def partials(path: Path) -> tuple[Path, Path]:
    return tuple(path.with_name(path.name + suffix) for suffix in (".part", ".map"))


def completed(path: Path, size: int) -> set[int]:
    part, log = partials(path)
    if not part.exists() or not log.exists():
        return set()
    length = part.stat().st_size
    return {
        int(line)
        for line in log.read_text().splitlines()
        if line.isdigit()
        and int(line) in range(0, size, BLOCK)
        and min(int(line) + BLOCK, size) <= length
    }


def download(asset: dict) -> None:
    path = local_path(asset)
    size = asset["size"]
    if path.exists():
        verify(path, size, asset["digest"])
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part, log = partials(path)
    url = (
        asset.get("url")
        or f"https://huggingface.co/{asset['repo']}/resolve/{asset['rev']}/{asset['file']}"
    )
    done = completed(path, size)
    remaining = [i for i in range(0, size, BLOCK) if i not in done]
    print(path.name, "remaining blocks:", len(remaining), flush=True)
    log.write_text("".join(f"{i}\n" for i in sorted(done)), encoding="ascii")
    with (
        part.open("r+b" if part.exists() else "wb") as stream,
        log.open("a", encoding="ascii") as index,
        cf.ThreadPoolExecutor(6) as pool,
    ):

        def submit(i: int):
            return pool.submit(get, url, size, i, min(size, i + BLOCK) - 1)

        pending = {submit(i): i for i in remaining[:6]}
        queue = iter(remaining[6:])
        while pending:
            ready, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for future in ready:
                offset = pending.pop(future)
                stream.seek(offset)
                stream.write(future.result())
                stream.flush()
                index.write(f"{offset}\n")
                index.flush()
                done.add(offset)
                if len(done) % 32 == 0:
                    print(path.name, len(done) * 4, "MiB", flush=True)
                if (i := next(queue, None)) is not None:
                    pending[submit(i)] = i
    verify(part, size, asset["digest"])
    os.replace(part, path)
    log.unlink()
    print("verified", path.name, flush=True)


def check(stage: str) -> None:
    for asset in STAGES[stage]:
        verify(local_path(asset), asset["size"], asset["digest"])


def fetch(stage: str) -> None:
    for asset in STAGES[stage]:
        download(asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=list(STAGES))
    args = parser.parse_args()
    with cf.ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, [args.stage] if args.stage else STAGES))
