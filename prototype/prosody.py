"""Conservative source-guided vowel emphasis for elongated exclamations."""

import re
from os.path import commonprefix

import numpy as np
from tatardub_lab.silero import SYMBOLS, VOWELS
from tatardub_lab.text import encode_silero

from voices import RATE, resample


def voiced_run(wave: np.ndarray) -> float:
    """Longest continuous periodic sound. Allow a short gap due to pitch tracking."""
    x = resample(wave, RATE, 8000)
    if len(x) < 400:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::80]
    power = (frames**2).mean(axis=1)
    threshold = max(float(power.max()) * 0.04, 1e-7)
    last = -3
    best = first = 0
    for i, frame in enumerate(frames):
        if power[i] < threshold:
            continue
        signal = (frame - frame.mean()) * np.hanning(400)
        corr = np.correlate(signal, signal, "full")[399:]
        if np.max(corr[15:101]) <= 0.55 * corr[0]:
            continue
        if i - last > 3:
            first = i
        last = i
        best = max(best, i - first + 1)
    return best * 0.01


def suggest_hold(turn: dict, wave: np.ndarray) -> dict | None:
    """Match a prolonged source word to a target stem. Avoid guessing in longer sentences."""
    words = turn.get("words", [])
    if not words or not turn["ru"].rstrip().endswith("!"):
        return None
    spoken, _ = encode_silero(turn["tt"], SYMBOLS)
    targets = list(re.finditer("[а-яёәөүҗңһ]+", spoken))
    if len(targets) == 1 and targets[0][0] in {"юк", "әйе"}:
        return None
    isolated = len(words) == 1
    for word in sorted(words, key=lambda w: w["end"] - w["start"], reverse=True):
        src = re.sub("[^а-яё]", "", word["text"].lower())
        seconds = float(word["end"] - word["start"])
        if not src or seconds < (0.60 if isolated else 0.78):
            continue
        if not isolated and seconds < 0.20 * sum(c in VOWELS for c in src):
            continue
        start = round(word["start"] * RATE)
        run = voiced_run(wave[start : round(word["end"] * RATE)])
        if run < (0.28 if isolated else 0.23):
            continue
        # A Russian case ending need not survive translation.
        candidates = []
        for target in targets:
            stem = commonprefix([src, target[0]])
            if len(stem) < 4:
                if len(targets) != 1 or len(words) != 1:
                    continue
                stem = target[0]
            vowels = [i for i, c in enumerate(stem) if c in VOWELS]
            if vowels:
                candidates.append((len(stem), target.start() + vowels[-1]))
        if not candidates:
            continue
        _, index = max(candidates)
        extra = round(min(0.65, max(0.16, run - 0.07, seconds * 0.32)), 3)
        if isolated:
            extra = round(min(0.65, max(extra, run * 1.25)), 3)
        return {"index": index, "vowel": spoken[index], "extra": extra, "voiced_run": round(run, 3)}
    return None
