"""Stereo UVR vocal isolation and an alternative cinematic TIGER-DnR separator."""

from collections.abc import Callable

import numpy as np
from scipy import fft
from scipy.signal.windows import hann

from voices import CACHE, session

MIX_RATE = 44100
CHUNK = MIX_RATE * 12
OVERLAP = MIX_RATE * 2
FFT = 2048
HOP = 512
WINDOW = hann(FFT, sym=False).astype(np.float32)


def spectrum(x: np.ndarray) -> np.ndarray:
    centered = np.pad(x, FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(centered, FFT)[::HOP]
    return fft.rfft(frames * WINDOW).T


def reconstruct(spec: np.ndarray) -> np.ndarray:
    frames = fft.irfft(spec.T) * WINDOW
    y = np.zeros(len(frames) * HOP + FFT - HOP, dtype=np.float32)
    weights = np.zeros_like(y)
    for i in range(FFT // HOP):
        start = i * HOP
        block = frames[i :: FFT // HOP].ravel()
        y[start : start + len(block)] += block
        weights[start : start + len(block)].reshape(-1, FFT)[:] += WINDOW**2
    sl = slice(FFT // 2, FFT // 2 + CHUNK)
    return y[sl] / np.maximum(weights[sl], 1e-8)


def separate(
    stereo: np.ndarray, progress: Callable[[int, int], None] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dialogue in the mid channel and mask the side with the same stem ratio."""
    net = session(CACHE / "tiger-dnr/tiger.int8.onnx")
    n = len(stereo)
    mid = stereo.mean(axis=1)
    side = (stereo[:, 0] - stereo[:, 1]) * 0.5
    scale = max(float(np.max(np.abs(mid))), 1e-5)
    result = np.zeros((n, 3), np.float32)
    starts = range(0, max(1, n - OVERLAP), CHUNK - OVERLAP)
    fade = np.sin(np.linspace(0, np.pi / 2, OVERLAP, dtype=np.float32)) ** 2
    for i, start in enumerate(starts):
        size = min(n - start, CHUNK)
        sl = slice(start, start + size)
        spec = spectrum(np.pad(mid[sl] / scale, (0, CHUNK - size)))
        model_input = np.stack((spec.real, spec.imag))[None]
        pred = net.run(["stems_spec"], {"mix_spec": model_input})[0][0]
        if pred.shape != (6, *spec.shape) or not np.isfinite(pred).all():
            raise ValueError("Не удалось разделить речь и фон.")
        dialogue, music, effects = pred[::2] + 1j * pred[1::2]
        bed = music + effects
        mask = np.abs(bed) / (np.abs(bed) + np.abs(dialogue) + 1e-7)
        spatial = spectrum(np.pad(side[sl], (0, CHUNK - size))) * mask
        chunk = np.stack(
            (reconstruct(dialogue) * scale, reconstruct(bed) * scale, reconstruct(spatial)), axis=1
        )[:size]
        if i:
            chunk[:OVERLAP] *= fade[:, None]
        if i + 1 < len(starts):
            chunk[-OVERLAP:] *= (1 - fade)[:, None]
        result[sl] += chunk
        if progress:
            progress(i + 1, len(starts))
    voice, mid_bed, side_bed = result.T
    return voice.copy(), np.column_stack((mid_bed + side_bed, mid_bed - side_bed))


def vocals(x: np.ndarray, progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """Estimate vocals on stereo audio using UVR MDX-Net Voc_FT. This can include singing."""
    import torch

    torch.set_num_threads(4)
    model = session(CACHE / "uvr-mdx-net-onnx/UVR-MDX-NET-Voc_FT.onnx")
    name = model.get_inputs()[0].name
    window = torch.hann_window(7680)
    chunk = 255 * 1024
    step = 192 * 1024
    overlap = chunk - step
    scale = max(float(np.max(abs(x))), 1e-5)
    padded = np.pad(x / scale, ((overlap, chunk), (0, 0)))
    result = np.zeros_like(padded)
    fade = np.linspace(0, 1, overlap, dtype=np.float32)[:, None]
    starts = range(0, len(x) + overlap, step)
    for i, start in enumerate(starts):
        sl = slice(start, start + chunk)
        wave = torch.from_numpy(padded[sl].T)
        stft = torch.stft(wave, 7680, 1024, window=window, return_complex=True)
        data = (
            torch.view_as_real(stft[:, :3072]).permute(0, 3, 1, 2).reshape(1, 4, 3072, 256).numpy()
        )
        data[:, :, :3] = 0
        pred = model.run(None, {name: data})[0]
        if pred.shape != data.shape or not np.isfinite(pred).all():
            raise ValueError("Ошибка выделения вокала.")
        inv = torch.from_numpy(pred).reshape(2, 2, 3072, 256).permute(0, 2, 3, 1).contiguous()
        stft.zero_()
        stft[:, :3072] = torch.view_as_complex(inv)
        block = torch.istft(stft, 7680, 1024, window=window, length=chunk).T.numpy()
        block[:overlap] *= fade
        block[-overlap:] *= 1 - fade
        result[sl] += block
        if progress:
            progress(i + 1, len(starts))
    return result[overlap : overlap + len(x)] * (scale * 1.021)


def isolate(
    stereo: np.ndarray, mode: str, progress: Callable[[int, int], None]
) -> tuple[np.ndarray, np.ndarray]:
    if mode == "tiger-dnr":
        return separate(stereo, progress)
    if mode != "mdx-voc-ft":
        raise ValueError("Неизвестный режим выделения фона.")
    voice = vocals(stereo, progress)
    return voice.mean(axis=1), stereo - voice
