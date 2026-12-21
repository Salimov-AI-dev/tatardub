"""Short-utterance Seed-VC v2 provider for the pinned Moonbox graphs.

The graph contract is documented in docs/VOICE_MATCH.md. Each role's prompt is
prepared once and kept only for this process. No autoregressive accent conversion.
"""

from dataclasses import dataclass
import hashlib
import os

import numpy as np

from fetch_seed import ROOT, verify_seed
from voices import RATE, fbank, resample
from model_time import measure, observe_session

HOP = 256


def graph(name: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 6
    opts.enable_mem_pattern = False
    opts.log_severity_level = 3
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers = ["CPUExecutionProvider"]
    if os.getenv("TATARDUB_SEED_DML") == "1" and name in {"estimator", "vocoder"}:
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise ValueError("Для этого эксперимента требуется ONNX Runtime DirectML.")
        providers.insert(0, "DmlExecutionProvider")
    with measure(f"seed.{name}.load"):
        net = ort.InferenceSession(str(ROOT / f"{name}.onnx"), opts, providers=providers)
    if net.get_providers()[0] != providers[0]:
        raise ValueError("Выбранный обработчик Seed-VC не запустился.")
    return observe_session(net, "seed." + name)


@dataclass(frozen=True)
class Prompt:
    mel: np.ndarray
    content: np.ndarray
    speaker: np.ndarray


def check_wave(wave: np.ndarray) -> None:
    if wave.ndim != 1 or len(wave) < RATE // 10 or len(wave) > 25 * RATE:
        raise ValueError("Для переноса голоса нужна реплика длиной 0,1–25 с.")
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 1e-5:
        raise ValueError("Недостаточно слышимой речи для переноса тембра.")


class SeedVoice:
    def __init__(self) -> None:
        verify_seed()
        self.bands = np.load(ROOT / "mel_basis.npy", allow_pickle=False)
        self.nets = {key: graph(key) for key in ("content", "regulator", "campplus")}
        self.fallback = None
        self.features = {}
        self.feature_hits = 0
        self.resume()

    def release(self):
        for key in ("estimator", "vocoder"):
            self.nets.pop(key, None)

    def resume(self):
        self.dml = os.getenv("TATARDUB_SEED_DML") == "1"
        try:
            for key in ("estimator", "vocoder"):
                if key not in self.nets:
                    self.nets[key] = graph(key)
        except Exception as exc:
            if not self.dml:
                raise
            self.cpu_retry(exc)

    def cpu_retry(self, exc):
        self.fallback = type(exc).__name__
        self.release()
        os.environ.pop("TATARDUB_SEED_DML", None)
        self.resume()

    def _content(self, audio16: np.ndarray, frames: int) -> np.ndarray:
        audio = (audio16 - audio16.mean()) / np.sqrt(audio16.var() + 1e-7)
        codes = self.nets["content"].run(None, {"wave": audio[None].astype("f")})[0].ravel()
        indices = np.arange(frames) * len(codes) // frames
        token_input = codes[indices].astype(np.int64)[None]
        return self.nets["regulator"].run(None, {"tokens": token_input})[0]

    def prepare(self, reference: np.ndarray) -> Prompt:
        check_wave(reference)
        x = resample(reference, RATE, 16000)
        style = self.nets["campplus"].run(None, {"feat": fbank(x, campplus=True)[None]})[0]
        frames = np.lib.stride_tricks.sliding_window_view(
            np.pad(reference, 384, mode="reflect"), 1024
        )[::HOP]
        spec = np.fft.rfft(frames * np.hanning(1025)[:-1])
        mel = self.bands @ np.sqrt(np.abs(spec) ** 2 + 1e-9).T
        log_mel = np.log(np.maximum(1e-5, mel)).astype("f")
        return Prompt(log_mel, self._content(x, len(frames)), style)

    def convert(
        self, wave: np.ndarray, ref: Prompt, *, steps: int = 20, seed: int = 42
    ) -> np.ndarray:
        check_wave(wave)
        try:
            return self._convert(wave, ref, steps, seed)
        except Exception as exc:
            if not self.dml:
                raise
            self.cpu_retry(exc)
        return self._convert(wave, ref, steps, seed)

    def encoded(self, wave, count):
        # Cache only the source content. Guidance and style remain role-specific.
        key = (wave.dtype.str, count, hashlib.sha256(wave.tobytes()).digest())
        if key in self.features:
            self.feature_hits += 1
            return self.features[key]
        value = self._content(resample(wave, RATE, 16000), count)
        if sum(v.nbytes for v in self.features.values()) + value.nbytes <= 64 * 1024**2:
            self.features[key] = value
        return value

    def _convert(self, wave, ref, steps, seed):
        prefix = ref.mel.shape[1]
        count = len(wave) // HOP
        if count + prefix > 30 * (RATE // HOP) or not 4 <= steps <= 50:
            raise ValueError("Проверьте длину контекста и число шагов Seed-VC.")
        conditions = np.concatenate((ref.content, self.encoded(wave, count)), axis=1)
        # Guided flow: full prompt, speech content only, unconditional.
        data = np.zeros((3, 80, prefix + count), dtype="f")
        style = np.zeros((3, ref.speaker.size), dtype="f")
        style[0] = ref.speaker.ravel()
        prompt = np.zeros_like(data)
        prompt[0, :, :prefix] = ref.mel
        cond = np.repeat(conditions, 3, axis=0)
        cond[2].fill(0)
        feeds = {"x": data, "prompt_x": prompt, "style": style, "cond": cond}
        noise = np.random.default_rng(seed).standard_normal((80, count)).astype("f")
        data[:, :, prefix:] = noise
        times = 1 - np.cos(np.linspace(0, np.pi / 2, steps + 1, dtype="f"))
        for t, delta in zip(times[:-1], np.diff(times), strict=True):
            feeds["t"] = np.full(3, t, dtype="f")
            full, speech, empty = self.nets["estimator"].run(None, feeds)[0][:, :, prefix:]
            update = full + 0.7 * (full - speech) + 0.7 * (full - empty)
            data[:, :, prefix:] += delta * update
        mel = np.ascontiguousarray(data[:1, :, prefix:])
        out = self.nets["vocoder"].run(None, {"mel": mel})[0].ravel()
        check_wave(out)
        if len(out) != count * HOP:
            raise ValueError("Длина синтеза Seed-VC не совпала с таймкодом.")
        return out
