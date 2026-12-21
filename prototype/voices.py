"""Offline speaker clustering and reference-conditioned OpenVoice V2 conversion."""

import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.signal import resample_poly

from fetch import CACHE
from model_time import measure, observe_session

RATE = 22050


def resample(wave: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target:
        return wave
    gcd = math.gcd(source, target)
    return resample_poly(wave, target // gcd, source // gcd).astype(np.float32)


def session(path: Path, *, threads: int = 4, errors_only: bool = False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    if errors_only:
        opts.log_severity_level = 3
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    name = f"onnx.{path.parent.name}/{path.name}"
    with measure(name + ".load"):
        net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return observe_session(net, name)


def normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Не удалось выделить голос. Нужен фрагмент с разборчивой речью.")
    return x / norm


def fbank(wave: np.ndarray, *, campplus: bool = False) -> np.ndarray:
    """80 Kaldi-compatible log-mel bins at 16 kHz, per-recording mean subtraction."""
    x = wave.astype(np.float32) * (1 if campplus else 32768)
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160].copy()
    frames -= frames.mean(1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    if campplus:
        frames[:, 0] *= 0.03
    window = np.hanning(400) ** 0.85 if campplus else np.hamming(400)
    power = np.abs(np.fft.rfft(frames * window, 512)) ** 2
    edges = np.linspace(np.log1p(20 / 700), np.log1p(8000 / 700), 82)
    freqs = np.log1p(np.arange(257) * 16000 / 512 / 700)
    filters = np.maximum(0, 1 - np.abs(freqs[:, None] - edges[1:-1]) / (edges[1] - edges[0]))
    features = np.log(np.maximum(power @ filters, np.finfo(np.float32).eps))
    return (features - features.mean(axis=0)).astype(np.float32)


class SpeakerEncoder:
    def __init__(self):
        self.net = session(CACHE / "wespeaker-voxceleb-resnet34-LM/model.onnx")

    def embed(self, wave: np.ndarray) -> np.ndarray:
        if len(wave) < 1600:
            raise ValueError("Реплика короче 0,1 с.")
        if len(wave) < 16000:
            wave = np.tile(wave, math.ceil(16000 / len(wave)))
        features = fbank(wave)
        name = self.net.get_inputs()[0].name
        out = self.net.run(None, {name: features[None]})
        return normalize(out[-1].reshape(-1))


def cluster(vectors: list[np.ndarray], count: int) -> list[int]:
    if not vectors or not 0 <= count <= 6:
        raise ValueError("Проверьте число голосов и наличие речи.")
    if count > len(vectors):
        raise ValueError("Реплик меньше, чем задано голосов. Попробуйте автоопределение.")
    if len(vectors) == 1 or count == 1:
        return [1] * len(vectors)
    links = linkage(np.stack(vectors), method="average", metric="cosine")
    if count:
        labels = cut_tree(links, n_clusters=count).ravel()
    else:
        labels = fcluster(links, t=0.56, criterion="distance")
        if len(set(labels)) > 6:
            labels = cut_tree(links, n_clusters=6).ravel()
    mapping = {}
    return [mapping.setdefault(int(v), len(mapping) + 1) for v in labels]


def reference_audio(parts: list[np.ndarray]) -> np.ndarray:
    """Use the longest non-overlapping utterances of one cluster. Never pad with another voice."""
    ranked = sorted(parts, key=len, reverse=True)
    if not ranked:
        raise ValueError("Нет записи голоса для переноса тембра.")
    return np.concatenate(ranked)[: RATE * 12]


def fundamental(wave: np.ndarray) -> float | None:
    """Approximate median voiced pitch to select a closer acoustic starting voice."""
    x = resample(wave, RATE, 8000)
    estimates = []
    for frame in np.lib.stride_tricks.sliding_window_view(x, 400)[::160]:
        if np.mean(frame**2) < 1e-5:
            continue
        signal = (frame - frame.mean()) * np.hanning(400)
        corr = np.correlate(signal, signal, mode="full")[399:]
        lag = 20 + int(np.argmax(corr[20:111]))
        if corr[lag] > 0.45 * corr[0]:
            estimates.append(8000 / lag)
    return float(np.median(estimates)) if estimates else None


def spectrogram(x: np.ndarray) -> np.ndarray:
    if len(x) < 1024 or not np.isfinite(x).all():
        raise ValueError("Недостаточно чистой речи для извлечения тембра.")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 384, mode="reflect"), 1024)[::256]
    stft = np.fft.rfft(frames * np.hanning(1025)[:-1])
    return np.sqrt(np.abs(stft) ** 2 + 1e-6).astype(np.float32)


class OpenVoice:
    def __init__(self):
        root = CACHE / "openvoice-v2"
        self.encoder = session(root / "tone_ref_encoder.onnx")
        self.network = session(root / "tone_converter.onnx")

    def embed(self, wave: np.ndarray) -> np.ndarray:
        spec = spectrogram(wave)
        result = self.encoder.run(None, {"spec": spec[None]})[0]
        if not np.isfinite(result).all() or result.size != 256:
            raise ValueError("Модель вернула некорректный отпечаток тембра.")
        return result.reshape(1, 256, 1)

    def convert(self, wave: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        spec = spectrogram(wave)
        inputs = {
            "spec": spec.T[None],
            "spec_lengths": np.array([len(spec)], dtype=np.int64),
            "src_g": source,
            "tgt_g": target,
        }
        out = self.network.run(None, inputs)[0].reshape(-1)
        if (
            not np.isfinite(out).all()
            or abs(len(out) - len(wave)) > 512
            or np.max(np.abs(out)) < 1e-5
        ):
            raise ValueError("Перенос тембра не дал пригодного звука.")
        return out
