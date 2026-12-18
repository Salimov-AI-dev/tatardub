"""Run the two real offline trials serially as their separately downloaded models become ready."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from fetch import ROOT
from fetch_trial import STAGES, local_path
from quality_review import dashboard, publish
from quality_set import PUBLIC, check_folder, initialize, read
from reference_review import show_references

HERE = Path(__file__).parent.resolve()
LABELS = {"translation": "Перевод диалогов", "voice": "Синтез речи"}


def available(mode: str) -> bool:
    return all(local_path(a).is_file() for a in STAGES[mode])


def remaining(folders: list[Path], mode: str) -> list[Path]:
    result = []
    for folder in folders:
        try:
            check_folder(folder)
        except (ValueError, FileNotFoundError):
            if folder == PUBLIC:
                raise
            continue
        if not (folder / f"{mode}.html").exists():
            result.append(folder)
    return result


def launch(mode: str, folders: list[Path]) -> subprocess.Popen:
    for folder in folders:
        check_folder(folder)
    if mode in {"voice", "control"}:
        script = "anadil_trial.py" if mode == "voice" else "control_trial.py"
        args = [HERE / script, "--voice-consent", "--private-research"]
    else:
        args = [HERE / "quality_translation.py", mode if mode == "nllb" else "hy"]
    return subprocess.Popen(
        [sys.executable, "-X", "utf8", "-u", *args, *folders],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
    )


def run(folders: list[Path], wait_minutes: int, seed: int):
    for folder in folders:
        show_references(folder, *initialize(folder))
    states = dict.fromkeys(STAGES, "Идёт загрузка")
    failed = set()
    end = time.monotonic() + wait_minutes * 60

    def refresh(running=True):
        for folder in folders:
            try:
                dashboard(folder, states, running=running)
            except (ValueError, FileNotFoundError):
                if folder == PUBLIC:
                    raise

    def execute(mode: str, targets: list[Path]):
        print(time.ctime(), mode, "started", len(targets), flush=True)
        process = launch(mode, targets)
        try:
            while process.poll() is None:
                refresh()
                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
        print(time.ctime(), mode, "finished", process.returncode, flush=True)
        return process.returncode

    try:
        controls = []
        for folder in folders:
            baseline = folder / "nllb.json"
            nllb = read(baseline)["rows"] if baseline.exists() else {}
            inputs = read(folder / "inputs.json")
            if not all(nllb.get(t["id"], {}).get("text") for t in inputs["translations"]):
                states["translation"] = "Контрольный перевод"
                if execute("nllb", [folder]):
                    raise RuntimeError("NLLB trial failed")
            control = folder / "control.json"
            rows = read(control)["rows"] if control.exists() else {}
            if not all(
                t["id"] in rows and (folder / rows[t["id"]]["wav"]).is_file()
                for t in inputs["trials"]
            ):
                controls.append(folder)
        states["translation"] = "Идёт загрузка"
        if controls:
            states["voice"] = "Контрольная озвучка"
            if execute("control", controls):
                states["voice"] = "Ошибка контрольной озвучки"
                failed.add("voice")
            else:
                states["voice"] = "Идёт загрузка"
        while pending := [k for k in STAGES if k not in failed and remaining(folders, k)]:
            mode = next((k for k in pending if available(k)), None)
            if mode is None:
                if time.monotonic() >= end:
                    for k in pending:
                        states[k] = "Ожидает загрузки модели"
                    failed.update(pending)
                    break
                refresh()
                time.sleep(12)
                continue
            states[mode] = LABELS[mode]
            targets = remaining(folders, mode)
            code = execute(mode, targets)
            for folder in remaining(targets, mode):
                try:
                    publish(folder, mode, seed)
                    print("Published", folder.name, mode, flush=True)
                except (KeyError, ValueError, OSError) as exc:
                    print("Incomplete", folder.name, mode, repr(exc), flush=True)
                    failed.add(mode)
            if code or mode in failed:
                states[mode] = "Нужна проверка результата"
                failed.add(mode)
            refresh()
    finally:
        refresh(running=False)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-folder", type=Path)
    parser.add_argument("--wait-minutes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=125031)
    parser.add_argument("--voice-consent", required=True, action="store_true")
    parser.add_argument("--private-research", required=True, action="store_true")
    args = parser.parse_args()
    folders = [PUBLIC]
    if args.private_folder:
        folders.append(args.private_folder.resolve())
    run(folders, args.wait_minutes, args.seed)
