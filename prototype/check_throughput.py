"""Reproduce the two offline studies using the synthetic lab corpus only."""

import argparse
import json
import time
from pathlib import Path
from fetch import ROOT
from dub_gpu import enable_cuda


def translation(folder, mode):
    from dub_gpu import load_translator
    from checked_translation import translate_line

    report = {"voice_mode": mode}
    started = time.perf_counter()
    model = load_translator(folder, report)
    report["load_seconds"] = time.perf_counter() - started
    try:
        started = time.perf_counter()
        corpus = ROOT.parent / "tatardub-lab/corpus/dialogues.jsonl"
        with (folder / "comparison.jsonl").open("w", encoding="utf8") as out:
            for row in corpus.read_text("utf8").splitlines()[:5]:
                lines = [
                    dict(
                        ru=t["text_ru"],
                        speaker=t["speaker"],
                        start=i * 3,
                        end=i * 3 + t["target_seconds"],
                    )
                    for i, t in enumerate(json.loads(row)["turns"])
                ]
                for i, t in enumerate(lines):
                    try:
                        t.update(translate_line(model, lines, i))
                    except ValueError as exc:
                        t.update(tt="ERROR", err=str(exc))
                    print(json.dumps(t, ensure_ascii=False), file=out)
        report["inference_seconds"] = time.perf_counter() - started
        return report
    finally:
        model.close()


def speech(folder):
    import soundfile as sf
    from anadil_trial import Anadil
    from anadil_batch import paired
    from quality_set import PUBLIC, initialize
    from voices import RATE
    from model_time import collect

    report = {}
    with collect(report):
        data, refs = initialize(PUBLIC)
        model = Anadil(gpu=True)
        model.steps = 16
        ref = model.reference(refs[1])
        options = [t["tt"] for t in data["trials"]] + ["Хәерле көн!", "Сәлам!", "Рәхмәт!", "Әйе."]
        lengths = [len(model.model.text_tokenizer(t)) for t in options]
        a, b = next(
            (i, j)
            for i in range(len(options))
            for j in range(i + 1, len(options))
            if lengths[i] == lengths[j] and options[i] != options[j]
        )
        report["texts"] = [options[a], options[b]]
        requests = [(t, ref, 1729 + i * 10) for i, t in enumerate(report["texts"])]
        for label in ("single", "paired"):
            started = time.perf_counter()
            waves = (
                paired(model, requests)
                if label == "paired"
                else [model.speak(*r) for r in requests]
            )
            report[label] = dict(
                seconds=time.perf_counter() - started, durations=[len(x) / RATE for x in waves]
            )
            print(label, report[label], flush=True)
            for i, wave in enumerate(waves):
                sf.write(folder / f"{label}-{i}.wav", wave, RATE, subtype="FLOAT")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["speech", "seed", "anadil_plus"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    if args.study == "speech":
        enable_cuda()
        result = speech(args.folder)
    else:
        result = translation(args.folder, args.study)
    print(result)
    (args.folder / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf8"
    )
