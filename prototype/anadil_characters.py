"""Anadil phrasing, separate reference-conditioned timbre and dialogue timing."""

import numpy as np
from media_ops import capacity, fit, invoke, trim_padding
from voices import RATE


def target_length(t, room):
    # Source words already use absolute timestamps. Never take the next role's time.
    return min(room, max(round(0.18 * RATE), round((t["end"] - t["start"]) * RATE)))


def review(reader, text, wave):
    from speech_review import playback_match

    if reader is None:
        return {}
    heard = reader.read(wave)
    return dict(heard_tt=heard, speech_match=round(playback_match(text, heard), 3))


def pitch_span(wave):
    """Robust voiced pitch range in semitones, ignoring quiet/unvoiced spans."""
    import parselmouth as pm

    if len(wave) < 0.35 * RATE:
        return None
    pitch = pm.Sound(wave, sampling_frequency=RATE).to_pitch(
        0.01, pitch_floor=75, pitch_ceiling=600
    )
    hz = pitch.selected_array["frequency"]
    voiced = hz[hz > 0]
    if len(voiced) < 20:
        return None
    low, high = np.percentile(voiced, [15, 85])
    return round(float(12 * np.log2(high / low)), 2)


def choose_take(model, ref, text, seed, wave, t, room, reader=None):
    target = target_length(t, room)
    t["attempts"] = 1
    first = review(reader, text, wave)
    t.update(first)
    span = pitch_span(wave) if reader else None
    flat = span is not None and span < 1.1 and len(wave) > 0.6 * RATE
    timing = 0.82 * target <= len(wave) <= max(target * 1.23, room)
    if t.get("source_pause_s") or (timing and first.get("speech_match", 1) >= 0.80 and not flat):
        return wave
    try:
        retry = trim_padding(model.speak(text, ref, seed + 3))
    except (ValueError, RuntimeError) as exc:
        t["synthesis_retry"] = type(exc).__name__
        return wave
    t["attempts"] = 2
    second = review(reader, text, retry)

    def score(audio, metrics, spread):
        speed = max(0, len(audio) / room - 1.10)
        penalty = 0.18 * abs(np.log(len(audio) / target)) + 0.55 * speed
        if spread is not None and spread < 1.1 and len(audio) > 0.6 * RATE:
            penalty += 0.12
        return metrics.get("speech_match", 1) - penalty

    if score(retry, second, pitch_span(retry) if reader else None) > score(wave, first, span):
        t.update(second, selected_take=2)
        return retry
    return wave


def conversion_issue(wave, candidate, t, metrics):
    if (
        not np.isfinite(candidate).all()
        or len(candidate) < 0.9 * len(wave)
        or np.std(candidate) < 0.0001
    ):
        return "invalid_audio"
    before, after = pitch_span(wave), pitch_span(candidate)
    t.update(direct_pitch_span=before, converted_pitch_span=after)
    if metrics:
        t.update(direct_match=t["speech_match"], converted_match=metrics["speech_match"])
        if metrics["speech_match"] + 0.12 < t["speech_match"]:
            return "diction"
    if before is not None and 3 <= before <= 11 and (after is None or after < 0.38 * before):
        return "flat_pitch"
    return None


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
        tempo = max(0.80, len(wave) / target)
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


def character_audio(original, roles, turns, audio, duration, report, stage, reader=None):
    from seed_voice import SeedVoice

    stage("transfer", 88)
    engine = SeedVoice()
    prompts = {k: engine.prepare(role.audio) for k, role in roles.items()}
    report["conversion"] = "Seed-VC v2"
    output = list(audio)
    pending = list(range(len(turns)))
    for attempt in range(2):
        if not pending:
            break
        if attempt and hasattr(engine, "resume") and getattr(engine, "dml", True):
            engine.resume()
        candidates = {}
        for index, i in enumerate(pending):
            t = turns[i]
            role = t["speaker"]
            t["conversion_attempts"] = attempt + 1
            try:
                candidates[i] = engine.convert(
                    audio[i],
                    prompts[role],
                    steps=20 + 4 * attempt,
                    seed=1729 + role + attempt * 10000,
                )
            except (ValueError, RuntimeError) as exc:
                t["conversion_fallback"] = type(exc).__name__
            report["conversion_device"] = "directml+cpu" if getattr(engine, "dml", False) else "cpu"
            if getattr(engine, "fallback", None):
                report["transfer_fallback"] = engine.fallback
            stage(
                "transfer",
                88 + attempt * 5 + round((1 if attempt else 4) * (index + 1) / len(pending)),
            )
        if hasattr(engine, "release") and getattr(engine, "dml", True):
            # Keep GPU graphs only if the review encoder still has ample headroom.
            from dub_gpu import memory_mib

            if attempt or (reader is not None and memory_mib() < 6144):
                engine.release()
            else:
                report["seed_graphs_retained"] = True
        report["seed_content_hits"] = getattr(engine, "feature_hits", 0)
        stage("review_transfer", 93 if not attempt else 95)
        if hasattr(reader, "accelerate"):
            reader.accelerate(report)
        pending = []
        for i, candidate in candidates.items():
            t = turns[i]
            metrics = (
                review(reader, t.get("spoken_tt", ""), candidate)
                if np.isfinite(candidate).all() and len(candidate)
                else {}
            )
            issue = conversion_issue(audio[i], candidate, t, metrics)
            if not issue:
                output[i] = candidate
                t.update(metrics, voice_model="Anadil + Seed-VC v2")
            elif attempt == 0 and issue in {"diction", "flat_pitch"}:
                t["conversion_retry"] = issue
                pending.append(i)
            else:
                t["conversion_fallback"] = issue
        if hasattr(reader, "release"):
            reader.release()
        stage("review_transfer", 93 if not attempt else 95)
    for i, (t, wave) in enumerate(zip(turns, output, strict=True)):
        source = original[round(t["start"] * RATE) : round(t["end"] * RATE)]
        if t.get("separated"):
            source = np.empty(0, dtype="f")
        output[i] = align(wave, source, t, capacity(turns, i, duration))
    return output
