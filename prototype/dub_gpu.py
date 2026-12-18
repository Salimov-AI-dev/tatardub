"""Local GPU availability, conservative memory limits and model selection."""

import os
import subprocess
import sys
from pathlib import Path

from fetch import CACHE, verify
from fetch_gpu import ASR, FILES, VULKAN

TORCH_DIR = CACHE / "torch-cu126"


def memory_mib() -> int:
    if os.getenv("TATARDUB_CPU_ONLY") == "1":
        return 0
    try:
        info = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return int(info.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def enable_cuda() -> bool:
    lib = TORCH_DIR / "torch/lib"
    if not (lib / "torch_cuda.dll").exists() or not memory_mib():
        return False
    sys.path.insert(0, str(TORCH_DIR))
    os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    return True


def load_whisper(report: dict, *, cpu: bool = False):
    from faster_whisper import WhisperModel

    large = all((ASR / name).is_file() for name in FILES)
    if large:
        for name, (size, digest) in FILES.items():
            verify(ASR / name, size, digest)
    folder = ASR if large else CACHE / "faster-whisper-small"
    available = memory_mib()
    report["asr_model"] = folder.name
    gpu = (
        available >= (2900 if large else 1400)
        and (TORCH_DIR / "torch/lib/torch_cuda.dll").is_file()
    )

    def create(device, precision):
        model = WhisperModel(
            str(folder), device=device, compute_type=precision, cpu_threads=6, local_files_only=True
        )
        report.update(asr_device=device, asr_precision=precision)
        return model

    if gpu and not cpu:
        try:
            return create("cuda", "float16" if available >= 4400 else "int8_float16")
        except (RuntimeError, ValueError, OSError) as exc:
            report["asr_fallback"] = type(exc).__name__
    return create("cpu", "int8")


def load_translator(folder: Path, report: dict):
    from tatardub_lab.hy_mt import HyMT
    from fetch_trial import FILES as assets, local_path

    asset = assets[0]
    args = (folder, local_path(asset), asset["digest"])
    layers = min(24, max(0, (memory_mib() - 950) // 174))
    exe = VULKAN / "llama-server.exe"
    if layers and exe.is_file():
        try:
            model = HyMT(*args, executable=exe, gpu_layers=layers)
            report.update(translation_device="vulkan+cpu", translation_gpu_layers=layers)
            return model
        except (RuntimeError, TimeoutError, OSError) as exc:
            report["translation_fallback"] = type(exc).__name__
    report["translation_device"] = "cpu"
    return HyMT(*args)
