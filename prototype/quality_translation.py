"""Translate the same unedited Russian inputs on both backends, preserving failed cases."""

import argparse
import time
from pathlib import Path

from tatardub_lab.benchmark import atomic_json
from tatardub_lab.hy_mt import HyMT, SETTINGS, TEMPLATE
from tatardub_lab.translate_benchmark import NllbTranslator, TreeMemorySampler, NLLB_HASH
from tatardub_lab.translation import translation_warnings

from fetch_trial import FILES, local_path
from quality_set import read, check_folder


def compare(folders: list[Path], mode: str):
    for folder in folders:
        check_folder(folder)
    started = time.perf_counter()
    with TreeMemorySampler() as memory:
        if mode == "nllb":
            model = NllbTranslator()
            settings = {
                "name": "NLLB distilled 600M",
                "hash": NLLB_HASH,
                "beam": 4,
                "dtype": "fp32",
                "by_sentence": True,
            }
        else:
            # Keep the entire loopback server log under the upload TTL for a mixed trial.
            model = HyMT(folders[-1], local_path(FILES[0]), FILES[0]["digest"])
            settings = {
                "name": "Hy-MT3-7B",
                "hash": FILES[0]["digest"],
                "dtype": "Q4_K_M",
                "params": SETTINGS,
                "template": TEMPLATE,
            }
        try:
            load_s = round(time.perf_counter() - started, 3)
            for folder in folders:
                check_folder(folder)
                out = folder / f"{mode}.json"
                report = (
                    read(out)
                    if out.exists()
                    else {"settings": settings, "device": "cpu", "rows": {}}
                )
                if report["settings"] != settings:
                    raise ValueError("Incompatible translation settings")
                for t in read(folder / "inputs.json")["translations"]:
                    check_folder(folder)
                    key = t["id"]
                    source = t["ru"]
                    existing = report["rows"].get(key)
                    if existing and existing["source"] != source:
                        raise ValueError("Changed source text")
                    if existing and existing.get("text"):
                        continue
                    begin = time.perf_counter()
                    row = {"source": source, "attempts": 1 + (existing or {}).get("attempts", 0)}
                    try:
                        if mode == "nllb":
                            lines, details = model.translate(
                                {"turns": [{"id": key, "text_ru": source}]}
                            )
                            row.update(
                                text=lines[0],
                                warnings=translation_warnings(source, lines[0]),
                                segments=details["segments"],
                            )
                        else:
                            row.update(model.translate_turn(source))
                    except (ValueError, KeyError, TimeoutError) as exc:
                        row.update(error=type(exc).__name__)
                    row["elapsed"] = round(time.perf_counter() - begin, 3)
                    report["rows"][key] = row
                    report.update(
                        load_seconds=load_s,
                        peak_rss=memory.peak,
                        inference_seconds=round(
                            sum(x["elapsed"] for x in report["rows"].values()), 3
                        ),
                    )
                    check_folder(folder)
                    atomic_json(out, report)
                    print(mode, key, row["elapsed"], row.get("error", "ok"), flush=True)
        finally:
            model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["nllb", "hy"])
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    compare([f.resolve() for f in args.folders], args.mode)
