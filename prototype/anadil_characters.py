"""Anadil phrasing, separate reference-conditioned timbre and dialogue timing."""

import numpy as np
from media_ops import capacity, fit, invoke, trim_padding
from voices import RATE


def target_length(t, room):
    # Source words already use absolute timestamps. Never take the next role's time.
    return min(room, max(round(0.18 * RATE), round((t["end"] - t["start"]) * RATE)))


def choose_take(model, ref, text, seed, wave, t, room):
    target = target_length(t, room)
    t["attempts"] = 1
    if 0.82 * target <= len(wave) <= max(target * 1.23, room) or t.get("source_pause_s"):
        return wave
    try:
        retry = trim_padding(model.speak(text, ref, seed + 3))
    except ValueError:
        t["synthesis_retry"] = True
        return wave
    t["attempts"] = 2
    return min([wave, retry], key=lambda x: abs(np.log(len(x) / target)))


def add_pause(wave, source, missing):
    """Match interior source pauses only at nearby quiet joins in the new speech."""
    if missing < 0.09 * RATE or len(source) < 0.7 * RATE:
        return wave, 0
    hop = round(0.01 * RATE)

    def gaps(x):
        frames = x[: len(x) // hop * hop].reshape(-1, hop)
        rms = np.sqrt(np.mean(frames**2, axis=1))
        quiet = rms < max(0.0001, 0.075 * np.percentile(rms, 90))
        return [
            (int(a * hop), int(b * hop))
            for a, b in np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
            if a >= 12 and b + 12 <= len(frames) and b - a >= 4
        ]

    available = gaps(wave)
    additions = []
    for a, b in gaps(source):
        if b - a < 0.14 * RATE or not available:
            continue
        pos = (a + b) / 2 / len(source)
        x, y = min(available, key=lambda pair: abs(sum(pair) / 2 / len(wave) - pos))
        if abs((x + y) / 2 / len(wave) - pos) > 0.16:
            continue
        extra = min(missing, b - a - (y - x), round(0.45 * RATE))
        if extra < 0.04 * RATE:
            continue
        available.remove((x, y))
        additions.append(((x + y) // 2, extra))
        missing -= extra
    for where, size in sorted(additions, reverse=True):
        wave = wave.copy()
        fade = np.linspace(0, 1, 80)
        wave[where - 80 : where] *= fade[::-1]
        wave[where : where + 80] *= fade
        wave = np.insert(wave, where, np.zeros(size, dtype="f"))
    return wave, sum(size for _, size in additions)


def align(wave, source, t, room):
    target = target_length(t, room)
    wave, added = add_pause(wave, source, target - len(wave))
    # Avoid extreme compression for word timestamps shorter than the voiced phrase.
    goal = min(room, max(target, round(len(wave) / 1.14)))
    if len(wave) > goal:
        result, tempo = fit(wave, goal)
    elif len(wave) < target - 0.055 * RATE:
        tempo = max(0.75, len(wave) / target)
        data = invoke(
            [
                "-f",
                "f32le",
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-af",
                f"atempo={tempo:.7f}",
                "-f",
                "f32le",
                "pipe:1",
            ],
            wave.astype("<f4").tobytes(),
        )
        result = np.frombuffer(data, dtype="<f4")
        if len(result) > room:
            result, factor = fit(result, room)
            tempo *= factor
        if len(result) < len(wave):
            result, tempo = wave, 1.0
    else:
        result, tempo = wave, 1.0
    t.update(
        tempo=round(tempo, 3),
        timing_warning=tempo > 1.15,
        sync_error_ms=round(1000 * (len(result) / RATE - (t["end"] - t["start"]))),
        pause_added=round(added / RATE, 3),
    )
    return result


def character_audio(original, roles, turns, audio, duration, report, stage):
    from seed_voice import SeedVoice

    stage("transfer", 88)
    engine = SeedVoice()
    prompts = {k: engine.prepare(role.audio) for k, role in roles.items()}
    report["conversion"] = "Seed-VC v2"
    output = []
    for i, (t, wave) in enumerate(zip(turns, audio, strict=True)):
        role = t["speaker"]
        source = original[round(t["start"] * RATE) : round(t["end"] * RATE)]
        if t.get("separated"):
            source = np.empty(0, dtype="f")
        try:
            candidate = engine.convert(wave, prompts[role], steps=20, seed=1729 + role)
            if len(candidate) < 0.9 * len(wave) or np.std(candidate) < 0.0001:
                raise ValueError("Invalid converted voice")
            wave = candidate
            t["voice_model"] = "Anadil + Seed-VC v2"
        except (ValueError, RuntimeError) as exc:
            t["conversion_fallback"] = type(exc).__name__
        output.append(align(wave, source, t, capacity(turns, i, duration)))
        stage("transfer", 88 + round(7 * (i + 1) / len(turns)))
    return output
