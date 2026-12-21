"""Private, bounded replay of checked jobs. No global user media or pickle files."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import time
import re
import numpy as np
from fetch import CACHE, ROOT
from casting import Profile

EXPORTS = ("dub.mp4", "dub.wav", "subtitles.srt", "progress.json")
TTL = 48 * 3600


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def revision():
    code = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(
        [
            *code.glob("*.py"),
            *code.glob("*.json"),
            *code.glob("*requirements.txt"),
            *(ROOT.parent / "tatardub-lab/src/tatardub_lab").glob("*.py"),
        ]
    ):
        h.update(path.read_bytes())
    # Pinned assets are checked by the providers. Invalidate reuse on replacement.
    for path in sorted(CACHE.rglob("*")):
        if path.suffix.lower() not in {
            ".onnx",
            ".gguf",
            ".safetensors",
            ".bin",
            ".npy",
            ".pth",
            ".json",
            ".dll",
            ".onnx_data",
        }:
            continue
        st = path.stat()
        h.update(str((path.relative_to(CACHE), st.st_size, st.st_mtime_ns)).encode())
    return h.hexdigest()


class JobCache:
    def __init__(self, folder, key, owner):
        self.folder = folder
        self.key = key
        self.owner = owner
        self.takes = None
        self.created = None

    @classmethod
    def open(cls, folder, report, separator):
        job = folder.parent
        if (
            folder.name != "output"
            or job.parent not in (ROOT / "work/local", ROOT / "work/preview")
            or not re.fullmatch("[a-f0-9]{32}", job.name)
        ):
            return None
        try:
            owner = (job / "owner").read_text()
            if not re.fullmatch("[a-f0-9]{64}", owner):
                return None
            settings = [
                report[k]
                for k in (
                    "input_sha256",
                    "voice_mode",
                    "speaker_request",
                    "track",
                    "background",
                    "experimental_holds",
                )
            ]
            key = hashlib.sha256(
                json.dumps(
                    [
                        revision(),
                        separator,
                        settings,
                        os.getenv("TATARDUB_CPU_ONLY"),
                        os.getenv("TATARDUB_SEED_DML"),
                        os.getenv("TATARDUB_ANADIL_BATCH"),
                    ]
                ).encode()
            ).hexdigest()
            return cls(folder, key, owner)
        except OSError:
            return None

    def sources(self, kind, files):
        for job in self.folder.parent.parent.iterdir():
            if (
                job == self.folder.parent
                or not re.fullmatch("[a-f0-9]{32}", job.name)
                or job.is_symlink()
            ):
                continue
            try:
                source = job / "output"
                if (
                    source.is_symlink()
                    or time.time() - (job / "owner").stat().st_mtime >= TTL
                    or (job / "owner").read_text() != self.owner
                ):
                    continue
                meta = json.loads((source / (kind + ".json")).read_text())
                if meta["key"] != self.key or not 0 <= time.time() - meta["created"] < TTL:
                    continue
                if all(
                    not (source / name).is_symlink()
                    and digest(source / name) == meta["hashes"][name]
                    for name in files
                ):
                    yield source, meta
            except (OSError, ValueError, TypeError, KeyError):
                continue

    def mark(self, kind, files, created=None):
        data = dict(
            key=self.key,
            created=created or time.time(),
            hashes={f: digest(self.folder / f) for f in files},
        )
        path = self.folder / (kind + ".json")
        path.with_suffix(".tmp").write_text(json.dumps(data))
        path.with_suffix(".tmp").replace(path)

    def complete(self):
        try:
            self.mark("complete", EXPORTS, self.created)
        except OSError:
            pass

    def replay(self):
        for source, meta in self.sources("complete", EXPORTS):
            try:
                record = json.loads((source / "progress.json").read_text("utf8"))
                if record["status"] != "completed":
                    continue
                with tempfile.TemporaryDirectory(dir=self.folder) as temp:
                    for name in EXPORTS[:-1]:
                        shutil.copyfile(source / name, Path(temp) / name)
                    for name in EXPORTS[:-1]:
                        (Path(temp) / name).replace(self.folder / name)
                self.created = meta["created"]
                record.update(
                    cache_hit="complete",
                    cached_seconds=record.get("cached_seconds", record["elapsed"]),
                    model_times={},
                    stages={},
                    gpu_seconds=0,
                    peak_rss=0,
                )
                return record
            except (OSError, ValueError, KeyError):
                continue

    def save_analysis(self, report, original, bed, roles, takes=None):
        if not roles or report.get("large_translation_fallback"):
            return
        try:
            if shutil.disk_usage(self.folder).free < 2_000_000_000:
                return
            arrays = {"original": original, "bed": bed, "report": json.dumps(report)}
            for k, role in roles.items():
                arrays[f"voice{k}"] = role.audio
                arrays[f"center{k}"] = role.center
            if takes is not None:
                for i, wave in enumerate(takes):
                    arrays[f"take{i}"] = wave
            path = self.folder / "analysis.npz"
            with path.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, **arrays)
            path.with_suffix(".tmp").replace(path)
            self.mark("analysis", [path.name], self.created)
        except OSError:
            pass

    def analysis(self):
        # Prefer the furthest valid checkpoint, regardless of directory order.
        partial = None
        for source, meta in self.sources("analysis", ["analysis.npz"]):
            try:
                with np.load(source / "analysis.npz", allow_pickle=False) as data:
                    record = json.loads(str(data["report"]))
                    roles = {}
                    for row in record["voices"]:
                        k = row["speaker"]
                        roles[k] = Profile(
                            data[f"voice{k}"],
                            data[f"center{k}"],
                            tuple(row["reference_turns"]),
                            bool(row["review"]),
                        )
                    record.update(
                        cache_hit="analysis",
                        stages={},
                        model_times={},
                        gpu_seconds=0,
                        translator_preloaded=False,
                    )
                    if "take0" in data and record["voice_mode"] == "anadil_plus":
                        takes = [data[f"take{i}"] for i in range(len(record["turns"]))]
                        restored = (record, data["original"], data["bed"], roles)
                        self.created = meta["created"]
                        self.takes = takes
                        record["cache_hit"] = "takes"
                        return restored
                    if partial is None:
                        partial = (record, data["original"], data["bed"], roles)
                        self.created = meta["created"]
            except (ValueError, KeyError, OSError, EOFError):
                continue
        return partial
