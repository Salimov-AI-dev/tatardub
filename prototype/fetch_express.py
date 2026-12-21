import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch_trial import BLOCK, completed, partials, download, local_path
from fetch import verify

MODELS = json.loads(Path(__file__).with_name("express_models.json").read_text())


def tracked_models():
    from fetch_dialogue import ASSET, MODEL

    if MODEL.is_file() or partials(MODEL)[1].exists():
        return {**MODELS, "hy30": [ASSET]}
    return MODELS


def ready(key):
    return all(
        local_path(a).is_file() and local_path(a).stat().st_size == a["size"]
        for a in tracked_models()[key]
    )


def progress():
    rows = []
    latest = 0
    for key, assets in tracked_models().items():
        total = sum(a["size"] for a in assets)
        done = 0
        for a in assets:
            path = local_path(a)
            if path.is_file() and path.stat().st_size == a["size"]:
                done += a["size"]
                continue
            try:
                offsets = completed(path, a["size"])
                latest = max(latest, partials(path)[1].stat().st_mtime)
                done += sum(min(BLOCK, a["size"] - i) for i in offsets)
            except (FileNotFoundError, PermissionError):
                # The downloader can publish a verified file during polling.
                if path.is_file() and path.stat().st_size == a["size"]:
                    done += a["size"]
        rows.append(dict(key=key, total=total, done=done, ready=ready(key)))
    return dict(models=rows, age=max(0, int(time.time() - latest)) if latest else None)


def root(key):
    for asset in MODELS[key]:
        verify(local_path(asset), asset["size"], asset["digest"])
    return local_path(MODELS[key][0]).parents[len(Path(MODELS[key][0]["file"]).parts) - 1]


def fetch(key):
    for asset in MODELS[key]:
        download(asset)
    print("verified", key, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, MODELS))
