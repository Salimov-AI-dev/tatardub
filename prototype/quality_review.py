"""Publish local listening and reading trials, never including model keys in the ballots."""

import base64
import html
import json
import os
import random
from itertools import groupby
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import atomic_json

from fetch_trial import STAGES, completed, local_path, BLOCK
from quality_set import read, check_folder, PUBLIC
from voices import RATE


def write_page(folder: Path, name: str, page: str):
    check_folder(folder)
    path = folder / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, path)


def aligned(folder: Path, rows: list[dict], mode: str) -> dict:
    report = read(folder / f"{mode}.json")["rows"]
    if list(report) != [x["id"] for x in rows] or any(
        report[x["id"]]["source"] != x["ru"] for x in rows
    ):
        raise ValueError("Mismatched or incomplete translations")
    return report


def wav(folder: Path, filename: str) -> str:
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise ValueError("Invalid local recording name")
    path = folder / filename
    info = sf.info(path)
    if info.samplerate != RATE or info.channels != 1 or not 1000 <= info.frames <= RATE * 30:
        raise ValueError("Invalid audition file")
    samples, _ = sf.read(path, dtype="float32")
    if not np.isfinite(samples).all() or len(samples) != info.frames or np.std(samples) < 1e-4:
        raise ValueError("Silent or damaged audition file")
    return base64.b64encode(path.read_bytes()).decode("ascii")


def order_bits(size: int, rng: random.Random) -> list[int]:
    offset = rng.randrange(2)
    bits = [(i + offset) % 2 for i in range(size)]
    rng.shuffle(bits)
    return bits


def voice_cases(
    folder: Path, trials: list[dict], rng: random.Random
) -> tuple[list[dict], list[dict]]:
    direct = read(folder / "anadil.json")["rows"]
    control = read(folder / "control.json")["rows"]
    pairs = [(t, False) for t in trials] + [(t, True) for t in trials if "pause_after" in t]
    flips = order_bits(len(trials), rng) + order_bits(len(pairs) - len(trials), rng)
    cases = []
    key = []
    for (t, pause), flip in zip(pairs, flips, strict=True):
        ident = t["id"]
        rows = [("anadil", direct[ident])]
        if pause:
            row = direct[ident + "-pause"]
            if row.get("pause_s") != t["pause_s"]:
                raise ValueError("Incorrect pause duration")
            rows.append(("anadil-pause", row))
        else:
            rows.append(("seed", control[ident]))
        for _, row in rows:
            if (
                row["tt"] != t["tt"]
                or row["speaker"] != t["speaker"]
                or not row.get("reference_hash")
                or row["reference_hash"] != direct[ident]["reference_hash"]
            ):
                raise ValueError("Incorrect voice assignment")
        if flip:
            rows.reverse()
        names = [t["original"], *[r["wav"] for _, r in rows]]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate recording")
        cases.append(
            {
                "title": t["tt"],
                "ru": t.get("ru", ""),
                "role": t["speaker"],
                "pause": pause,
                "audio": [wav(folder, n) for n in names],
            }
        )
        key.append({"line": ident, "order": [k for k, _ in rows]})
    return cases, key


def publish(folder: Path, mode: str, seed: int) -> None:
    check_folder(folder)
    inputs = read(folder / "inputs.json")
    rng = random.Random(seed)
    cases = []
    key = []
    if mode == "translation":
        rows = inputs["translations"]
        reports = {k: aligned(folder, rows, k) for k in ("nllb", "hy")}
        groups = [list(g) for _, g in groupby(rows, lambda t: t["scene"])]
        flips = order_bits(len(groups), rng)
        for group, flip in zip(groups, flips, strict=True):
            order = list(reports)[:: (-1 if flip else 1)]
            ids = [t["id"] for t in group]
            if any(not reports[k][i].get("text") for k in reports for i in ids):
                raise ValueError("Missing translation")
            # Keep one A/B order within a scene, but rate each upload line separately.
            for block in [group] if folder == PUBLIC else [[t] for t in group]:
                block_ids = [t["id"] for t in block]
                cases.append(
                    {
                        "title": block[0]["context"],
                        "ru": [t["ru"] for t in block],
                        "roles": [t["role"] for t in block],
                        "texts": [[reports[k][i]["text"] for i in block_ids] for k in order],
                    }
                )
                key.append({"lines": block_ids, "order": order})
    else:
        cases, key = voice_cases(folder, inputs["trials"], rng)
    payload = json.dumps(
        {"mode": mode, "scene": "Диалоги" if folder == PUBLIC else "Отрывок", "cases": cases},
        ensure_ascii=True,
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("quality_review.html").read_text(encoding="utf-8")
    atomic_json(folder / (mode + "-key.json"), {"seed": seed, "cases": key})
    write_page(folder, mode + ".html", template.replace("__DATA__", payload))


def progress(stage: str) -> tuple[int, int]:
    size = done = 0
    for asset in STAGES[stage]:
        path = local_path(asset)
        length = asset["size"]
        size += length
        if path.exists() and path.stat().st_size == length:
            done += length
        else:
            done += sum(min(BLOCK, length - offset) for offset in completed(path, length))
    return done, size


def dashboard(folder: Path, states: dict[str, str], *, running: bool) -> None:
    check_folder(folder)
    inputs = read(folder / "inputs.json")
    counts = [len(inputs["translations"]), len(inputs["trials"])]
    speech_count = counts[1] + sum("pause_after" in x for x in inputs["trials"])
    title = "Диалоги и «Маяк»" if folder == PUBLIC else "Ваш отрывок"
    cards = []
    for i, (mode, label, model, stem, total) in enumerate(
        [
            ("translation", "Перевод", "Hy-MT3-7B", "hy", counts[0]),
            ("voice", "Произношение", "Anadil Tatar TTS", "anadil", speech_count),
        ]
    ):
        done, size = progress(mode)
        state = states.get(mode, "")
        ready = (folder / (mode + ".html")).exists()
        current = folder / f"{stem}.json"
        count = (
            sum(1 for x in read(current)["rows"].values() if "error" not in x)
            if current.exists()
            else 0
        )
        detail = (
            f"{count} из {total} · {model}"
            if done == size
            else f"Загрузка · {done / 1e9:.2f} из {size / 1e9:.2f} ГБ"
        )
        pct = 100 if ready else (count / total if done == size else done / size) * 100
        button = (
            f'<a href="{mode}.html">Открыть проверку →</a>'
            if ready
            else f"<strong>{html.escape(state)}</strong>"
        )
        cards.append(
            f"<section><small>0{i + 1} / {model}</small><h2>{label}</h2><p>{detail}</p><progress value='{pct:.2f}' max='100'></progress>{button}</section>"
        )
    template = Path(__file__).with_name("quality_status.html").read_text(encoding="utf-8")
    page = template.replace("__CARDS__", "".join(cards)).replace("__TITLE__", title)
    page = page.replace(
        "__REFRESH__", '<meta http-equiv="refresh" content="30">' if running else ""
    )
    page = page.replace(
        "__STATUS__",
        "Страница обновляется каждые 30 секунд."
        if running
        else "Проверка завершена. Результаты доступны по ссылкам выше."
        if all((folder / (s + ".html")).exists() for s in STAGES)
        else "Обработка остановлена. Подробности — в локальном журнале.",
    )
    write_page(folder, "index.html", page)
