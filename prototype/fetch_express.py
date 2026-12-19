import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fetch_trial import download, local_path
from fetch import verify

MODELS = json.loads(Path(__file__).with_name("express_models.json").read_text())


def ready(key):
    return all(
        local_path(a).is_file() and local_path(a).stat().st_size == a["size"] for a in MODELS[key]
    )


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
