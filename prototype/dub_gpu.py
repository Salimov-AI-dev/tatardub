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


def enable_directml():
    """Only opt in for the Studio worker, before any ONNX sessions exist."""
    root = CACHE / "ort-dml"
    if (
        os.getenv("TATARDUB_CPU_ONLY") == "1"
        or os.getenv("TATARDUB_SEED_DML") == "0"
        or memory_mib() < 1800
        or not (root / "onnxruntime/capi/DirectML.dll").is_file()
    ):
        os.environ.pop("TATARDUB_SEED_DML", None)
        return
    sys.path.insert(0, str(root))
    try:
        import onnxruntime as ort

        if "DmlExecutionProvider" in ort.get_available_providers():
            os.environ["TATARDUB_SEED_DML"] = "1"
    except (ImportError, OSError):
        sys.path.remove(str(root))
        os.environ.pop("TATARDUB_SEED_DML", None)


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


def preload_translation(folder, mode):
    """Start only the CPU MoE, never a competing GPU provider."""
    from fetch_dialogue import installed, MODEL, ASSET
    import psutil

    if (
        mode not in {"anadil", "anadil_plus"}
        or not installed()
        or psutil.virtual_memory().available < 18_000_000_000
    ):
        return None
    from tatardub_lab.hy_mt import HyMT

    return HyMT(folder, MODEL, ASSET["digest"])


def load_translator(folder: Path, report: dict, preload=None):
    from tatardub_lab.hy_mt import HyMT
    from fetch_trial import FILES as assets, local_path

    if report.get("voice_mode") in {"anadil_plus", "anadil"}:
        from fetch_dialogue import ASSET, MODEL, installed

        if installed():
            # The MoE weights exceed the whole VRAM budget on the studio machine.
            # Use a memory mapped CPU model. Release it before loading TTS.
            try:
                model = (preload.result() if preload else None) or HyMT(
                    folder, MODEL, ASSET["digest"]
                )
                report["translator_preloaded"] = bool(preload and preload.result() is not None)
            except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
                report["large_translation_fallback"] = type(exc).__name__
            else:
                report.update(
                    translator="Hy-MT3-30B-A3B",
                    translation_device="cpu",
                    translation_quantization="Q3_K_M",
                )
                return model
    report["translator"] = "Hy-MT3-7B"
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
