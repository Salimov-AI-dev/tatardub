"""Offline, short-form OmniVoice inference using pinned ONNX exports and no carrier TTS."""

import math

import numpy as np
from scipy.special import log_softmax
from tokenizers import Tokenizer

from fetch_direct import ROOT
from voices import RATE, resample, session

CODEBOOKS = 8
MASK = 1024
FPS = 25
SAMPLE_RATE = 24000
HOP = SAMPLE_RATE // FPS
STYLE = "<|denoise|><|lang_start|>tt<|lang_end|><|instruct_start|>None<|instruct_end|>"


class PromptEncoder:
    """Higgs Audio v2: aligned acoustic and semantic features, then residual quantization."""

    def __init__(self) -> None:
        self.acoustic = session(ROOT / "acoustic_encoder.onnx", errors_only=True)
        # The FP16 semantic graph has mixed LayerNormalization types in ORT 1.23.2.
        self.semantic = session(ROOT / "fp32/semantic_encoder.onnx", errors_only=True)
        self.quantize = session(ROOT / "quantizer_encoder.onnx", errors_only=True)

    def encode(self, audio: np.ndarray) -> np.ndarray:
        wave = resample(audio, RATE, SAMPLE_RATE)
        frames = len(wave) // HOP
        if not FPS <= frames <= 7 * FPS or not np.isfinite(wave).all():
            raise ValueError("Нужен образец голоса от 1 до 7 секунд.")
        wave = wave[: frames * HOP]
        speech = resample(wave, SAMPLE_RATE, 16000)
        (a,) = self.acoustic.run(None, {"waveform_24k": wave[None, None].astype(np.float16)})
        (s,) = self.semantic.run(None, {"waveform_16k": speech[None]})
        if (
            a.shape[-1] != frames
            or s.shape[-1] != frames
            or not (np.isfinite(a).all() and np.isfinite(s).all())
        ):
            raise ValueError("Ошибка кодирования образца голоса.")
        (tokens,) = self.quantize.run(
            None, {"acoustic_features": a, "semantic_features": s.astype(np.float16)}
        )
        if tokens.shape != (CODEBOOKS, 1, frames) or tokens.min() < 0 or tokens.max() >= MASK:
            raise ValueError("Неожиданные коды образца голоса.")
        return tokens[:, 0].astype(np.int64)


def reveal_counts(frames: int, steps: int) -> list[int]:
    """Allocate each unknown symbol once; reveal coarse layers first and detail last."""
    if not 1 <= frames <= FPS * 12 or not 1 <= steps <= 64:
        raise ValueError("Недопустимая длина короткой реплики или число шагов.")
    t = np.linspace(0, 1, steps + 1)
    deltas = np.diff(0.1 * t / (1 - 0.9 * t))
    remaining = total = frames * CODEBOOKS
    counts = []
    for delta in deltas[:-1]:
        count = min(remaining, math.ceil(delta * total))
        counts.append(count)
        remaining -= count
    return [*counts, remaining]


def reveal(tokens: np.ndarray, guided: np.ndarray, count: int, rng: np.random.Generator) -> None:
    if not np.isfinite(guided).all():
        raise ValueError("Модель вернула некорректные вероятности.")
    probs = log_softmax(guided, axis=-1)[..., :MASK]
    scores = probs.max(axis=-1) / 5 - np.arange(CODEBOOKS)[:, None] + rng.gumbel(size=tokens.shape)
    scores[tokens != MASK] = -np.inf
    selected = np.argpartition(scores.ravel(), -count)[-count:]
    tokens.flat[selected] = probs.argmax(axis=-1).flat[selected]


def network_feed(ids: np.ndarray, text_length: int) -> dict[str, np.ndarray]:
    length = ids.shape[1]
    positions = np.arange(length, dtype=np.int64)[None]
    return {
        "input_ids": ids[None],
        "audio_mask": positions >= text_length,
        "attention_mask": np.ones_like(positions),
        "position_ids": positions,
    }


class OmniVoice:
    """Independent conditional and unconditional passes avoid padding the shorter sequence."""

    def __init__(self, threads: int = 8) -> None:
        self.network = session(
            ROOT / "omnivoice.quint8_per_channel.onnx", threads=threads, errors_only=True
        )
        self.decoder = session(ROOT / "higgs_decoder.onnx", errors_only=True)
        self.vocab = Tokenizer.from_file(str(ROOT / "tokenizer.json"))

    def synthesize(
        self,
        reference: np.ndarray,
        transcript: str,
        text: str,
        frames: int,
        seed: int,
        steps: int = 32,
    ) -> np.ndarray:
        counts = reveal_counts(frames, steps)
        if not transcript.strip() or not text.strip() or "<|" in transcript + text:
            raise ValueError("Нужны расшифровка образца и татарская реплика без служебных тегов.")
        combined = " ".join((transcript + " " + text).split())
        prompt = STYLE + f"<|text_start|>{combined}<|text_end|>"
        prefix = self.vocab.encode(prompt, add_special_tokens=False).ids
        if len(prefix) > 384:
            raise ValueError("Слишком длинная расшифровка для короткой пробы.")
        target = np.full((CODEBOOKS, frames), MASK, dtype=np.int64)
        ids = np.concatenate((np.tile(prefix, (CODEBOOKS, 1)), reference, target), axis=1)
        conditioned = network_feed(ids, len(prefix))
        unconditioned = network_feed(target, 0)
        rng = np.random.default_rng(seed)
        for count in counts:
            if not count:
                break
            ids[:, -frames:] = target
            # log_softmax discards additive normalization constants from the two passes.
            logits = self.network.run(None, conditioned)[0][0, :, -frames:] * 3
            logits -= 2 * self.network.run(None, unconditioned)[0][0]
            reveal(target, logits, count, rng)
        if (target == MASK).any():
            raise ValueError("Не все коды речи сгенерированы.")
        (decoded,) = self.decoder.run(None, {"codes": target[:, None]})
        wave = decoded.reshape(-1).astype(np.float32)
        if (
            len(wave) != frames * HOP
            or not np.isfinite(wave).all()
            or np.sqrt(np.mean(wave**2)) < 1e-4
        ):
            raise ValueError("Некорректный звук после декодирования.")
        return resample(wave, SAMPLE_RATE, RATE)
