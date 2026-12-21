"""Short ASR recovery windows and conservative non-lexical foreground restoration."""

import re
from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np
from fetch import verify
from fetch_gpu import EVENTS, EVENT_FILES
from voices import RATE, resample, session
from media_ops import MIX_RATE

_event_sessions = ContextVar("event_sessions", default=None)


@contextmanager
def reuse_events():
    """Keep the CPU YAMNet session for the stem and original mix of one job."""
    token = _event_sessions.set({})
    try:
        yield
    finally:
        _event_sessions.reset(token)


def windows(left: float, right: float, duration: float):
    """Disjoint ownership of word centres with context on both sides."""
    while left < right:
        end = min(right, left + 8)
        yield left, end, max(0, left - 1), min(duration, end + 1)
        left = end


def is_call(text: str) -> bool:
    parts = re.findall(r"\w+", text.casefold())
    # ASR can turn the first syllable of a chorus into a short near-homophone.
    if (
        len(parts) >= 3
        and parts[0] in {"мил", "милая", "ми", "миу", "мяу"}
        and all(re.fullmatch(r"м[ия]+[ую]+", p) for p in parts[1:])
    ):
        return True
    return bool(parts) and all(
        re.fullmatch(r"м+[ияеё]+[ауо]*у+|мя+у+|мур+|ха+|хи+|хе+", p) for p in parts
    )


def split_calls(turns: list[dict], model, mixture: np.ndarray):
    """Keep vocalizations out of speaker enrollment and translation."""
    keep = []
    events = []
    for t in turns:
        if is_call(t["ru"]):
            events.append((t["start"], t["end"], "call"))
        else:
            keep.append(t)
    # A homophone alone is insufficient. Verify repeated ambiguous sounds on the mix.
    i = 0
    while i < len(keep):
        j = i
        while (
            j < len(keep)
            and (j == i or keep[j]["start"] - keep[j - 1]["end"] < 0.8)
            and re.fullmatch(r"(?:мил[\s!.,?…]*)+", keep[j]["ru"], re.I)
        ):
            j += 1
        if j > i and sum(t["ru"].lower().count("мил") for t in keep[i:j]) >= 2:
            a, b = keep[i]["start"], keep[j - 1]["end"]
            clip = mixture[round(max(0, a - 0.35) * 16000) : round((b + 0.35) * 16000)]
            seg, _ = model.transcribe(
                clip,
                language="ru",
                beam_size=5,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            if is_call(" ".join(s.text for s in seg)):
                events.append((a, b, "call"))
                del keep[i:j]
                continue
        i = max(i + 1, j)
    return keep, events


def scene_scores(wave):
    if not all((EVENTS / k).exists() for k in EVENT_FILES):
        return []
    for k, (size, digest) in EVENT_FILES.items():
        verify(EVENTS / k, size, digest)
    path = EVENTS / "yamnet.onnx"
    sessions = _event_sessions.get()
    if sessions is None:
        net = session(path)
    else:
        if path not in sessions:
            sessions[path] = session(path)
        net = sessions[path]
    scores = net.run(["output_0"], {"waveform": wave.astype("f")})[0]
    return scores


def detect_events(wave: np.ndarray, turns: list[dict]) -> list[tuple]:
    scores = scene_scores(wave)
    found = []
    # Pinned AudioSet IDs for laughter, crying, sighs, groans, gasps, cough and meow.
    classes = [*range(13, 24), 33, 34, 39, 42, 78]
    for i, frame in enumerate(scores):
        start, end = 0.48 * i, min(len(wave) / 16000, 0.48 * i + 0.96)
        if max(frame[:4]) > 0.18 or max(frame[classes]) < 0.36:
            continue
        if any(t["start"] < end + 0.08 and t["end"] > start - 0.08 for t in turns):
            continue
        found.append((start, end, "nonverbal"))
    return found


def ambient_mix(bed, stereo, turns, scores, report):
    """Crossfade to the full stereo mix outside speech instead of summing two beds."""
    if not len(scores):
        return
    n = min(len(stereo), len(bed))
    # A 10 ms control envelope avoids allocating multiple full-rate masks.
    step = MIX_RATE // 100
    grid = np.arange(0, n, step) / MIX_RATE
    centers = 0.48 * (1 + np.arange(len(scores)))
    speech = np.interp(grid, centers, np.max(scores[:, :4], axis=1))
    laugh = np.interp(grid, centers, np.max(scores[:, 13:19], axis=1))
    mask = (speech < 0.36) | ((laugh > 0.22) & (laugh > speech))
    for t in turns:
        mask[(grid >= t["start"] - 0.09) & (grid <= t["end"] + 0.13)] = False
    envelope = np.zeros(len(grid), dtype="f")
    for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
        if b - a < 14:
            continue
        fade = min(6, (b - a) // 2)
        envelope[a:b] = 1
        envelope[a : a + fade] = np.linspace(0, 1, fade)
        envelope[b - fade : b] = np.linspace(1, 0, fade)
    for start in range(0, n, 5 * MIX_RATE):
        end = min(start + 5 * MIX_RATE, n)
        alpha = np.interp(np.arange(start, end) / MIX_RATE, grid, envelope).astype("f")[:, None]
        bed[start:end] += alpha * (stereo[start:end] * report["background_gain"] - bed[start:end])
    report["ambient_seconds"] = round(float(envelope.sum()) / 100, 2)


def restore(events: list, turns: list[dict], original: np.ndarray, bed: np.ndarray, report: dict):
    """Mix the isolated foreground only once, with short fades. No music duplication."""
    if not events:
        return
    source = resample(original, RATE, MIX_RATE)
    n = min(len(source), len(bed))
    mask = np.zeros(n, dtype="f")
    kept = []
    for start, end, kind in sorted(events):
        before = max((t["end"] for t in turns if t["end"] <= start), default=0.0)
        after = min((t["start"] for t in turns if t["start"] >= end), default=n / MIX_RATE)
        a = max(0, round(max(start - 0.06, before) * MIX_RATE))
        b = min(n, round(min(end + 0.07, after) * MIX_RATE))
        if b - a < 0.08 * MIX_RATE or any(t["start"] < end and t["end"] > start for t in turns):
            continue
        fade = round(0.012 * MIX_RATE)
        env = np.ones(b - a, dtype="f")
        env[:fade] = np.linspace(0, 1, fade)
        env[-fade:] = env[:fade][::-1].copy()
        mask[a:b] = np.maximum(mask[a:b], env)
        kept.append(dict(start=round(a / MIX_RATE, 3), end=round(b / MIX_RATE, 3), kind=kind))
    bed[:n] += (source[:n] * mask * report["background_gain"])[:, None]
    report["original_events"] = kept
