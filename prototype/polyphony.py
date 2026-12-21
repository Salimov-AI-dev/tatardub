"""Offline speaker activity, isolated enrollment and local overlapping speech recovery."""

import re
import numpy as np
from scipy.ndimage import binary_closing, binary_opening, uniform_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

from casting import profile
from fetch_cast import checked
from voices import RATE, SpeakerEncoder, resample, session
from scene_audio import is_call

HZ = 16000


def infer(net, x):
    return net.run(None, {net.get_inputs()[0].name: x})[0]


def activity(x: np.ndarray) -> np.ndarray:
    """Entire short clip in one attention window, preserving channel identity."""
    if not 160 <= len(x) <= 121 * HZ:
        raise ValueError("Expected a short 16 kHz clip")
    mel = np.fromfile(checked(1), dtype="<f4").reshape(128, 257)
    window = np.pad(np.hanning(400), (56, 56)).astype("f")
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 256), 512)[::160][: len(x) // 160]
    power = np.abs(np.fft.rfft(frames * window)) ** 2
    feats = np.log(power @ mel.T + 2**-24).astype("f")
    embeddings = infer(session(checked(0)), feats[None])
    logits = infer(session(checked(2)), embeddings)
    scores = expit(logits[0, : len(feats)])
    if scores.shape != (len(feats), 8) or not np.isfinite(scores).all():
        raise ValueError("Invalid Nemotron output")
    return scores


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def active_mask(scores):
    on = uniform_filter1d(scores, 9, axis=0) > 0.48
    on = binary_closing(np.pad(on, ((12, 12), (0, 0))), np.ones((12, 1), bool))
    return binary_opening(on, np.ones((14, 1), bool))[12:-12]


def separate(x: np.ndarray, count: int, net) -> np.ndarray:
    sr = 16000 if count == 2 else 8000
    source = resample(x, HZ, sr)
    padded = np.pad(source, (0, (-len(source)) % 8))
    out = infer(net, padded[None])[0]
    if out.shape != (len(padded), count) or not np.isfinite(out).all():
        raise ValueError("Invalid SepFormer output")
    stems = np.stack([resample(v, sr, HZ)[: len(x)] for v in out.T])
    return stems


def regions(mask):
    """Include the beginnings and endings of each intersecting speaker run."""
    intervals = []
    for left, right in runs(mask.sum(1) >= 2):
        if right - left < 18:
            continue
        people = [int(k) for k in np.flatnonzero(mask[left:right].sum(0) >= 14)]
        if len(people) < 2:
            continue
        bounds = [(a, b) for k in people for a, b in runs(mask[:, k]) if b > left and a < right]
        a, b = min(x for x, _ in bounds), max(y for _, y in bounds)
        # A participant may start another sentence just before the other
        # channel ends. Keep the whole sentence in the separation window.
        for k in people:
            for start, end in runs(mask[:, k]):
                if right <= start < b and end - a <= 1000:
                    b = max(b, end)
        if intervals and a < intervals[-1][1]:
            start, end, prev = intervals.pop()
            a, b, people = min(start, a), max(end, b), sorted(set(prev + people))
        intervals.append((int(a), int(b), people))
    return intervals


def anchors(x, mask, encoder):
    centers = {}
    solo = mask.sum(1) == 1
    for k in range(8):
        spans = sorted(runs(mask[:, k] & solo), key=lambda p: p[0] - p[1])
        parts = [x[(a + 3) * 160 : (b - 3) * 160] for a, b in spans[:5] if b - a >= 48]
        if parts:
            centers[k] = encoder.embed(np.concatenate(parts)[: HZ * 7])
    return centers


def assignment(stems, people, mask, centers, encoder):
    """One-to-one mapping by clean speaker evidence and source activity."""
    cost = np.zeros((len(stems), len(people)))
    for i, w in enumerate(stems):
        v = encoder.embed(w)
        power = np.sqrt(np.mean(w[: len(mask) * 160].reshape(-1, 160) ** 2, axis=1))
        power /= max(power.sum(), 1e-8)
        for j, k in enumerate(people):
            similarity = float(v @ centers[k]) if k in centers else 0
            cost[i, j] = similarity + float(power @ mask[:, k].astype("f")) * 0.55
    rows, cols = linear_sum_assignment(-cost)
    return [(int(i), people[j]) for i, j in zip(rows, cols, strict=True)]


def overlap_reading(model, w, mix, start, end):
    """Use a little of the pre-SepFormer signal for consonants lost in separation."""
    gain = min(0.25, 0.20 * np.std(w) / max(1e-6, np.std(mix)))
    # Only for ASR. Never include a second speaker in the voice reference.
    audio = np.pad(w + gain * mix, 3200)
    segments, _ = model.transcribe(
        audio,
        language="ru",
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=False,
    )
    return [
        dict(
            text=word.word.strip(),
            start=max(start, start + word.start - 0.2),
            end=min(end, start + word.end - 0.2),
            probability=round(float(word.probability), 3),
        )
        for s in segments
        if s.avg_logprob > -0.5 and s.no_speech_prob < 0.6
        for word in s.words or []
        if word.word.strip()
        and max(start, start + word.start - 0.2) < min(end, start + word.end - 0.2)
    ]


def separated_lines(model, segment, mask, people, offset, centers, encoder, net, review=False):
    stems = separate(segment, len(people), net)
    result = []
    for idx, k in assignment(stems, people, mask, centers, encoder):
        active = np.flatnonzero(mask[:, k])
        if len(active) < 18:
            continue
        a = max(0, int(active[0]) - 6)
        b = min(len(mask), int(active[-1]) + 7)
        w = stems[idx, a * 160 : b * 160]
        peak = float(np.max(abs(w)))
        if peak < 1e-5:
            continue
        w = w * (0.85 / peak)
        segments, _ = model.transcribe(
            w,
            language="ru",
            beam_size=4,
            temperature=0.0,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=4,
        )
        start = (offset + a) / 100
        words = [
            dict(
                start=start + word.start,
                end=min((offset + b) / 100, start + word.end),
                text=word.word.strip(),
                probability=round(float(getattr(word, "probability", 1)), 3),
            )
            for s in segments
            if s.avg_logprob > -1.05
            and s.no_speech_prob < 0.8
            and not re.search(r"(.)\1{7,}|субтитр", s.text, re.I)
            for word in s.words or []
            if word.end > word.start and word.word.strip()
        ]
        text = " ".join(t["text"] for t in words)
        # A long caption generated from a brief noisy stem is unreliable.
        # Reject the separated candidate as a whole; keep the mix transcript.
        letters = len(re.findall("[А-Яа-яЁё]", text))
        too_fast = b - a < 120 and letters > 22 * (b - a) / 100
        if not letters or is_call(text) or too_fast:
            continue
        end = (offset + b) / 100
        alternate = []
        if review and len(words) >= 3 and min(word["probability"] for word in words) < 0.80:
            alternate = overlap_reading(model, w, segment[a * 160 : b * 160], start, end)
        result.append(
            dict(
                start=start,
                end=end,
                _alternate=alternate,
                ru=text,
                words=words,
                speaker=k + 1,
                separated=True,
                _audio=resample(w, HZ, RATE),
            )
        )
    return result


def attribute(turns, scores, valid):
    """Use word intervals so a quick change inside one ASR phrase can split it."""
    out = []
    for turn in turns:
        if turn.get("separated"):
            out.append(turn)
            continue
        groups = []
        for index, word in enumerate(turn["words"]):
            a, b = round(word["start"] * 100), round(word["end"] * 100)
            probs = scores[min(a, len(scores) - 1) : max(a + 1, b), :][:, valid].mean(0)
            # Whisper may attach the first word of the new sentence to
            # the preceding silence. Prefer the next clear syllable.
            if index == 0 and probs.max() < 0.5 and len(turn["words"]) > 1:
                nxt = turn["words"][1]
                following = scores[round(nxt["start"] * 100) : round(nxt["end"] * 100), :][:, valid]
                if len(following) and following.mean(0).max() > 0.65:
                    probs = following.mean(0)
            label = valid[int(probs.argmax())] + 1
            if (
                groups
                and (
                    label == groups[-1]["speaker"]
                    or probs.max() < 0.36
                    # Keep brief continuous clauses together when only the
                    # activity channel changes inside a word group.
                    or (
                        len(turn["words"]) <= 5
                        and turn["end"] - turn["start"] < 2.6
                        and word["text"][:1].islower()
                        and word["start"] - groups[-1]["end"] < 0.3
                        and not groups[-1]["ru"].endswith((".", "?", "!", "…"))
                    )
                    or word["start"] - groups[-1]["start"] < 0.4
                    or turn["end"] - word["start"] < 0.32
                )
            ):
                last = groups[-1]
                last["end"] = word["end"]
                last["words"].append(word)
                last["ru"] += " " + word["text"]
            else:
                groups.append(
                    dict(
                        start=word["start"],
                        end=word["end"],
                        ru=word["text"],
                        speaker=label,
                        words=[word],
                    )
                )
        if len(groups) == 1:
            groups[0]["ru"] = turn["ru"]
        out.extend(groups)
    return out


def replace_interval(turns, left, right, lines, mask):
    def repeated(word):
        a, b = round(word["start"] * 100), round(word["end"] * 100)
        return (
            0 <= left - word["end"] < 1.4
            and b > a
            and mask[a:b].any(1).sum() < 0.4 * (b - a)
            and any(
                word["text"].casefold() == line["words"][0]["text"].casefold() for line in lines
            )
        )

    result = list(lines)
    for t in turns:
        if not t.get("separated") and len(t["words"]) == 1 and repeated(t["words"][0]):
            continue
        if t["end"] <= left or t["start"] >= right or t.get("separated"):
            result.append(t)
            continue
        for before in (True, False):
            words = [
                w
                for w in t["words"]
                if (
                    (w["start"] + w["end"]) / 2 < left
                    if before
                    else (w["start"] + w["end"]) / 2 >= right
                )
            ]
            if before and words and repeated(words[-1]):
                words.pop()
            if words:
                result.append(
                    dict(
                        t,
                        words=words,
                        ru=" ".join(w["text"] for w in words),
                        start=words[0]["start"] if before else max(right, words[0]["start"]),
                        end=min(left, words[-1]["end"]) if before else words[-1]["end"],
                    )
                )
    return sorted(result, key=lambda t: t["start"])


def role_encoder():
    from fetch_roles import PATH

    if PATH.is_file():
        from role_match import ERes2NetV2

        return ERes2NetV2()
    return SpeakerEncoder()


def analyze(model, x, turns, report, stage):
    stage("diarize", 55)
    scores = activity(x)
    mask = active_mask(scores)
    for a, b, _ in report["detected_events"]:
        mask[round(a * 100) : round(b * 100)] = False
    count = report["speaker_request"]
    valid = [int(k) for k in np.argsort(-mask.sum(0)) if mask[:, k].sum() >= 20]
    if not valid or (count and count > len(valid)):
        report["diarization"] = "WeSpeaker"
        return turns
    if count:
        valid = valid[:count]
    mask[:, [k for k in range(8) if k not in valid]] = False
    report["diarization"] = "Nemotron-3"
    stats = report["overlap_regions"] = []
    out = turns
    spans = regions(mask)
    nets = {}
    if spans:
        encoder = role_encoder()
        centers = anchors(x, mask, encoder)
    for i, (a, b, people) in enumerate(spans):
        stage("overlap", 56 + round(3 * i / len(spans)))
        count = len(people)
        item = dict(start=a / 100, end=b / 100, tracks=count, status="unsupported")
        stats.append(item)
        if count > 3 or b - a > 1000:
            continue
        if count not in nets:
            nets[count] = session(checked(count + 1))
        lines = separated_lines(
            model,
            x[a * 160 : b * 160],
            mask[a:b],
            people,
            a,
            centers,
            encoder,
            nets[count],
            report.get("voice_mode") in {"anadil", "anadil_plus"},
        )
        if len(lines) != count:
            item["status"] = "uncertain"
            continue
        for line in lines:
            if not line.get("_alternate"):
                line.pop("_alternate", None)
            line["_region"] = a
        candidate = replace_interval(out, a / 100, b / 100, lines, mask)
        if any(
            not (t.get("separated") and u.get("separated")) and u["start"] - t["start"] < 0.23
            for t, u in zip(candidate, candidate[1:], strict=False)
        ):
            item["status"] = "uncertain"
            continue
        out = candidate
        item["status"] = "separated"
    out = attribute(out, scores, valid)
    if len(out) > 100:
        raise ValueError("После разделения больше 100 реплик. Выберите более короткий отрывок.")
    ids = {}
    for t in out:
        k = t["speaker"] - 1
        t["speaker"] = ids.setdefault(k, len(ids) + 1)
        if not t.get("separated"):
            a, b = round(t["start"] * 100), round(t["end"] * 100)
            solo = mask[a:b, k] & (mask[a:b].sum(1) == 1)
            # Bridge unvoiced consonants and pauses only in the absence
            # of other speakers or detected nonverbal events.
            spans = runs(solo)
            for (_, left), (right, _) in zip(spans, spans[1:], strict=False):
                if (
                    right - left <= 30
                    and not mask[a + left : a + right].any()
                    and not any(
                        event_start < (a + right) / 100 and event_end > (a + left) / 100
                        for event_start, event_end, _ in report["detected_events"]
                    )
                ):
                    solo[left:right] = True
            start, end = max(runs(solo), key=lambda p: p[1] - p[0], default=(0, 0))
            if end - start >= 18:
                t["_solo"] = ((a + int(start)) / 100, (a + int(end)) / 100)
    return out


def enroll(original, turns, *, automatic=False, extended=False, dialogue=False, source16=None):
    encoder = role_encoder() if automatic else SpeakerEncoder()
    if automatic:
        from role_match import ERes2NetV2, match_roles

        if isinstance(encoder, ERes2NetV2):
            match_roles(original, turns, encoder, dialogue=dialogue, source16=source16)
    for t in turns:
        t.pop("_region", None)
    roles = {}
    for k in sorted({t["speaker"] for t in turns}):
        solo = {}
        stems = {}
        fallback = {}
        for i, t in enumerate(turns):
            if t["speaker"] != k:
                continue
            if t.get("separated"):
                stems[i] = t.pop("_audio")
            else:
                if "_solo" in t:
                    a, b = t.pop("_solo")
                    t["clean_interval"] = (float(a), float(b))
                    solo[i] = original[round(a * RATE) : round(b * RATE)]
                a, b = t["start"], t["end"]
                fallback[i] = original[round(max(0, a - 0.1) * RATE) : round((b + 0.1) * RATE)]
        anchors = {i: clip for i, clip in solo.items() if turns[i].pop("_anchor", False)}
        for source, samples in (("solo", anchors or solo), ("stem", stems), ("mixed", fallback)):
            if samples:
                try:
                    roles[k] = (
                        profile(samples, encoder, extended=True)
                        if extended and source == "solo"
                        else profile(samples, encoder)
                    )
                except ValueError:
                    continue
                for index in roles[k].indices:
                    turns[index]["reference_source"] = source
                break
        if k not in roles:
            raise ValueError("Нет достаточно чистой речи для профиля персонажа.")
    return roles
