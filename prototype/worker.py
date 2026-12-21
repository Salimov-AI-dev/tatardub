"""Local, single-clip research worker with reference-conditioned voice conversion."""

import argparse
import gc
import hashlib
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

import numpy as np
from tatardub_lab.benchmark import MemorySampler, atomic_json
from tatardub_lab.dialogue_edits import edit_segment
from tatardub_lab.silero import SAMPLE_RATE, SileroTTS
from tatardub_lab.translate_benchmark import NllbTranslator
from tatardub_lab.translation import translation_warnings

from casting import Casting, profile
from fetch import CACHE, MODELS, SEPARATORS, verify
from media_ops import assemble, capacity, decode, fit, inspect_clip, match_levels, trim_padding
from prosody import suggest_hold
from separation import MIX_RATE, isolate
from scene_audio import reuse_events
from model_time import collect, measure, timed, MeasuredASR
from voices import RATE, OpenVoice, SpeakerEncoder, cluster, fundamental, reference_audio, resample

LAB = Path(__file__).resolve().parents[2] / "tatardub-lab"


def save_progress(path: Path, value: dict) -> None:
    """A concurrent Windows reader may briefly prevent replacement of progress.json."""
    for attempt in range(9):
        try:
            atomic_json(path, value)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.25, 0.02 * 2**attempt))


def group_words(words: list[tuple], duration: float) -> list[dict]:
    groups = []
    for start, end, text in words:
        if not text.strip() or end <= start or start >= duration:
            continue
        word = {"start": max(0, start), "end": min(duration, end), "text": text.strip()}
        if groups:
            prev = groups[-1]
            gap = start - prev["end"]
            length = prev["end"] - prev["start"]
            stop = prev["ru"].rstrip().endswith((".", "?", "!", "…"))
            new_sentence = bool(
                re.match(
                    r"^(Это(му)?|А|Ого|Да|Нет|Ой|Тогда|Теперь|Понятно|Какой|Сначала|Почему|Давай|Здорово)\b",
                    word["text"],
                )
            )
            if (
                gap < 0.42
                and not (stop and length > 0.5)
                and not (new_sentence and length >= 0.5 and not prev["ru"].endswith(","))
                and length < 9
            ):
                prev["ru"] += text
                prev["words"].append(word)
                prev["end"] = min(duration, max(prev["end"], end))
                continue
        groups.append(
            {"start": max(0, start), "end": min(duration, end), "ru": text.strip(), "words": [word]}
        )
    turns = []
    for row in groups:
        if not re.search("[А-Яа-яЁё0-9]", row["ru"]):
            continue
        if turns and row["start"] - turns[-1]["start"] < 0.4:
            turns[-1]["ru"] += " " + row["ru"]
            turns[-1]["words"].extend(row["words"])
            turns[-1]["end"] = row["end"]
        elif duration - row["start"] > 0.2:
            turns.append(row)
    if not turns:
        raise ValueError("Русская речь не найдена. Проверьте звуковую дорожку.")
    if len(turns) > 100:
        raise ValueError("Больше 100 реплик. Выберите более короткий отрывок.")
    return turns


def plausible_segment(text: str) -> bool:
    if re.search(r"(.)\1{7,}", text, re.IGNORECASE):
        return False
    return not re.match(
        r"\s*(редактор субтитров|субтитры (создал|подготовил)|корректор\s+\w\.)",
        text,
        re.IGNORECASE,
    )


def recognize(
    wave: np.ndarray,
    duration: float,
    mixture: np.ndarray | None = None,
    report: dict | None = None,
    stage=None,
) -> list[dict]:
    from dub_gpu import load_whisper

    record = report if report is not None else {}
    with measure("whisper.ru.load"):
        model = MeasuredASR(load_whisper(record))
    try:
        return transcribe(model, wave, duration, mixture, report, stage)
    except (RuntimeError, OSError) as exc:
        if record.get("asr_device") != "cuda":
            raise
        record["asr_fallback"] = type(exc).__name__
    del model
    gc.collect()
    with measure("whisper.ru.load"):
        model = MeasuredASR(load_whisper(record, cpu=True))
    return transcribe(model, wave, duration, mixture, report, stage)


def transcribe(
    model,
    wave: np.ndarray,
    duration: float,
    mixture: np.ndarray | None,
    report: dict | None,
    stage=None,
):
    segments, _ = model.transcribe(
        wave,
        language="ru",
        beam_size=5,
        temperature=0.0,
        word_timestamps=True,
        condition_on_previous_text=False,
        vad_filter=True,
        vad_parameters={
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 180,
            "min_speech_duration_ms": 150,
        },
    )
    words = []
    evidence = {}
    for segment in segments:
        if not plausible_segment(segment.text):
            continue
        for w in segment.words or []:
            words.append((w.start, w.end, w.word))
            evidence[(max(0, w.start), min(duration, w.end), w.word.strip())] = dict(
                probability=round(float(w.probability), 3)
            )
    # VAD may discard an entire shout as a non-speech sound. Retry conspicuous
    # gaps on the original mix with context, retaining only confident words.
    from scene_audio import windows, split_calls, detect_events

    stem = wave
    if mixture is not None:
        wave = mixture
    retry = []
    gaps = [(0.0, words[0][0])] if words else []
    gaps.extend((a[1], b[0]) for a, b in zip(words, words[1:]))
    gaps.append((words[-1][1] if words else 0.0, duration))
    threshold = max(0.005, 0.07 * float(np.max(np.abs(wave))))
    for left, right in gaps:
        if right - left < (1.45 if right == duration else 2.4):
            continue
        gap = wave[round(left * 16000) : round(right * 16000)]
        if not len(gap) or np.max(np.abs(gap)) < threshold:
            continue
        for a, b, offset, stop in windows(left, right, duration):
            for source in (wave, stem):
                region = source[round(offset * 16000) : round(stop * 16000)]
                if np.std(region) < 0.001:
                    continue
                segments, _ = model.transcribe(
                    region,
                    language="ru",
                    beam_size=5,
                    temperature=0.0,
                    word_timestamps=True,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=4,
                )
                found = []
                for segment in segments:
                    if (
                        segment.avg_logprob < -0.85
                        or segment.no_speech_prob > 0.75
                        or not plausible_segment(segment.text)
                    ):
                        continue
                    for w in segment.words or []:
                        mid = offset + (w.start + w.end) * 0.5
                        if (
                            a <= mid < b
                            and left + 0.05 < mid < right - 0.05
                            and w.probability > 0.35
                        ):
                            start = max(left, offset + w.start)
                            end = min(right, offset + w.end)
                            if end > start and not any(
                                min(y, end) - max(x, start) > 0.5 * (end - start)
                                for x, y, _ in retry
                            ):
                                found.append((start, end, w.word))
                                evidence[(start, end, w.word.strip())] = dict(
                                    probability=round(float(w.probability), 3), recovered=True
                                )
                if found:
                    retry.extend(found)
                    break
    words = sorted(words + retry, key=lambda w: w[0])
    # Either pass may prefix actual speech with an incomplete music caption.
    if (
        words
        and words[0][2].strip().casefold() == "субтитры"
        and words[0][0] < 5
        and len(words) > 1
        and words[1][2].strip()[:1].isupper()
    ):
        words = words[1:]
    if words and words[0][2].strip() in {"ДИНАМИЧНАЯ", "ТРЕВОЖНАЯ", "СПОКОЙНАЯ"}:
        words = words[1:]
        if words and words[0][2].strip().startswith("МУЗЫКА"):
            words = words[1:]
    turns = group_words(words, duration) if words or not stage else []
    for t in turns:
        for word in t["words"]:
            word.update(evidence[(word["start"], word["end"], word["text"])])
    if report is not None:
        turns, calls = split_calls(turns, model, wave)
        report["recovered_words"] = len(retry)
        report["detected_events"] = calls + detect_events(stem, turns)
        if stage:
            from fetch_cast import installed

            if installed():
                from polyphony import analyze

                turns = analyze(model, stem, turns, report, stage)
            else:
                report["diarization"] = "WeSpeaker"
    return turns


def sample_turn(wave: np.ndarray, turns: list[dict], i: int) -> np.ndarray:
    t = turns[i]
    start = max(0, t["start"] - 0.075, turns[i - 1]["end"] if i else 0)
    end = min(t["end"] + 0.09, turns[i + 1]["start"] if i + 1 < len(turns) else len(wave) / RATE)
    return wave[round(start * RATE) : round(end * RATE)]


def identify(wave: np.ndarray, turns: list[dict], count: int) -> dict:
    encoder = SpeakerEncoder()
    parts = [sample_turn(wave, turns, i) for i in range(len(turns))]
    vectors = [encoder.embed(resample(p, RATE, 16000)) for p in parts]
    labels = cluster(vectors, count)
    if not count:
        # A brief interjection alone is a poor enrollment sample. Only reattach
        # a singleton when a nearby stable voice is also acoustically plausible.
        for i, label in enumerate(labels):
            if labels.count(label) > 1:
                continue
            if (
                0 < i < len(parts) - 1
                and len(parts[i]) < 1.65 * RATE
                and labels[i - 1] == labels[i + 1]
            ):
                if min(vectors[i] @ vectors[i - 1], vectors[i] @ vectors[i + 1]) > 0.32:
                    labels[i] = labels[i - 1]
                    continue
            if len(parts[i]) >= 1.2 * RATE:
                continue
            candidates = [
                (float(vectors[i] @ vectors[j]), labels[j])
                for j in range(len(parts))
                if abs(i - j) <= 2 and len(parts[j]) >= 1.35 * RATE and labels.count(labels[j]) >= 2
            ]
            if candidates and max(candidates)[0] > 0.32:
                labels[i] = max(candidates)[1]
        mapping = {}
        labels = [mapping.setdefault(v, len(mapping) + 1) for v in labels]
    for t, label in zip(turns, labels, strict=True):
        t["speaker"] = label
    return {
        k: reference_audio([p for p, label in zip(parts, labels, strict=True) if k == label])
        for k in sorted(set(labels))
    }


def translate(turns: list[dict]) -> None:
    translator = NllbTranslator()
    try:
        for i, t in enumerate(turns):
            dialogue = {"turns": [{"id": f"line{i}", "text_ru": t["ru"]}]}
            result, meta = translator.translate(dialogue)
            edited = [edit_segment(s["source"], s["translation"]) for s in meta["segments"]]
            tt = " ".join(v for v, _ in edited)
            t.update(
                raw_tt=result[0],
                tt=tt,
                edits=[r for _, r in edited if r],
                warnings=translation_warnings(t["ru"], tt),
            )
    finally:
        translator.close()


def translate_hy(
    turns: list[dict], folder: Path, stage: Callable, report: dict, preload=None
) -> None:
    from dub_gpu import load_translator

    if report.get("voice_mode") == "voxtream":
        from dialogue import compact_sources

        compact_sources(folder, turns, report["duration"], report)
    with measure("translation.wait"):
        translator = load_translator(folder, report, preload)
    translator.complete = timed(report["translator"] + ".generate")(translator.complete)
    try:
        if report.get("voice_mode") == "voxtream":
            from dialogue import translate_scene

            return translate_scene(translator, turns, report["duration"], stage)
        if report.get("voice_mode") in {"anadil_plus", "anadil"}:
            from checked_translation import translate_dialogue

            def load_backup():
                with measure("translation.backup_load"):
                    fallback = load_translator(folder, {})
                fallback.complete = timed("Hy-MT3-7B.generate")(fallback.complete)
                return fallback

            backup = load_backup if report["translator"] == "Hy-MT3-30B-A3B" else None
            return translate_dialogue(translator, turns, stage, backup=backup)
        for i, t in enumerate(turns, 1):
            row = translator.translate_turn(t["ru"])
            t.update(raw_tt=row["raw"], tt=row["text"], warnings=row["warnings"], edits=[])
            stage("translate", 65 + round(9 * i / len(turns)))
    finally:
        translator.close()


def direct_speech(
    original: np.ndarray,
    turns: list[dict],
    duration: float,
    report: dict,
    stage: Callable,
    roles=None,
    cache=None,
    bed=None,
) -> list[np.ndarray]:
    from tatardub_lab.text import normalize_tatar
    from anadil_trial import Anadil, synthesize
    from anadil_characters import choose_take, character_audio

    enhanced = report.get("voice_mode") == "anadil_plus"
    from quality_set import first_pause

    stage("references", 75)
    if roles is None:
        encoder = SpeakerEncoder()
        roles = {}
        for k in sorted({t["speaker"] for t in turns}):
            samples = {
                i: sample_turn(original, turns, i) for i, t in enumerate(turns) if t["speaker"] == k
            }
            roles[k] = profile(samples, encoder)
        del encoder
    report["voices"] = [
        dict(
            speaker=k,
            seconds=round(len(p.audio) / RATE, 2),
            reference_turns=list(p.indices),
            review=["short_sample"] if p.limited else [],
        )
        for k, p in roles.items()
    ]
    if cache and bed is not None and cache.takes is None:
        cache.save_analysis(report, original, bed, roles)
    stage("speech", 77)
    from dub_gpu import memory_mib
    from speech_review import TatarReader, ready

    if enhanced and cache and cache.takes is not None:
        import torch

        torch.set_num_threads(8)
        reader = TatarReader() if ready("tt") else None
        report["reused_takes"] = len(cache.takes)
        return character_audio(original, roles, turns, cache.takes, duration, report, stage, reader)

    gpu = memory_mib() >= 4590
    try:
        model = Anadil(gpu=gpu)
    except RuntimeError:
        if not gpu:
            raise
        model = None
    if model is None:
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        model = Anadil()
        report["tts_fallback"] = "cuda initialization"
    report["tts_device"] = model.device

    reader = TatarReader() if ready("tt") else None
    if reader:
        report.setdefault("review_models", []).append("Whisper large-v3 TT")
    report["anadil_steps"] = 16
    prompts = {k: model.reference(p.audio) for k, p in roles.items()}
    audio = []
    trials = []
    for i, t in enumerate(turns):
        text = normalize_tatar(t["tt"])
        trial = {"tt": text}
        # A double exclamation has an unambiguous corresponding boundary.
        if t["ru"].count("!") == 2 and text.count("!") == 2 and text.endswith("!"):
            try:
                pause = first_pause(original[round(t["start"] * RATE) : round(t["end"] * RATE)])
            except ValueError:
                pass
            else:
                left, _, right = text.partition("!")
                if left.strip() and right.strip(" !"):
                    trial.update(pause_after=left + "!", pause_s=pause)
                    t["source_pause_s"] = pause
        trials.append(trial)
    model.steps = report["anadil_steps"]
    from anadil_batch import generate_pairs

    paired = generate_pairs(model, trials, prompts, turns, report)
    for i, (t, trial) in enumerate(zip(turns, trials, strict=True)):
        text = trial["tt"]
        ref = prompts[t["speaker"]]
        seed = 1729 + 10 * i
        raw = paired.get(i)
        while raw is None:
            model.steps = report["anadil_steps"]
            try:
                try:
                    raw = synthesize(model, ref, trial, seed, "pause_after" in trial)
                except ValueError:
                    raw = model.speak(text, ref, seed + 2)
                    t.pop("source_pause_s", None)
                    t["synthesis_retry"] = True
                break
            except (RuntimeError, ValueError) as exc:
                if model.device == "cpu":
                    raise
                report["tts_fallback"] = type(exc).__name__
            import torch

            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = Anadil()
            report["tts_device"] = "cpu"
        wave = trim_padding(raw)
        room = capacity(turns, i, duration)
        audio.append(wave)
        speed = 1.0
        t.update(
            spoken_tt=text,
            synthesis_device=model.device,
            voice_model="Anadil Tatar TTS",
            raw_speech_seconds=round(len(wave) / RATE, 3),
            tempo=round(speed, 3),
            timing_warning=speed > 1.35,
        )
        stage("speech", 77 + round(6 * (i + 1) / len(turns)))
    # Review first takes together so the GPU changes models once per phase.
    if reader:
        model.park(True)
        reader.accelerate(report)
        for i, wave in enumerate(audio):
            reader.read(wave)
            stage("review", 83 + round(3 * (i + 1) / len(audio)))
        reader.release()
        model.park(False)
    for i, t in enumerate(turns):
        room = capacity(turns, i, duration)
        wave = audio[i]
        if enhanced or reader:
            wave = choose_take(
                model, prompts[t["speaker"]], t["spoken_tt"], 1729 + 10 * i, wave, t, room, reader
            )
        t["raw_speech_seconds"] = round(len(wave) / RATE, 3)
        if not enhanced:
            wave, speed = fit(wave, room)
            t.update(tempo=round(speed, 3), timing_warning=speed > 1.35)
        audio[i] = wave
        stage("retakes", 86 + round((2 if enhanced else 9) * (i + 1) / len(turns)))
    if enhanced:
        import torch

        del model, prompts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if cache and bed is not None:
            cache.save_analysis(report, original, bed, roles, audio)
        return character_audio(original, roles, turns, audio, duration, report, stage, reader)
    return audio


def synthesizer() -> SileroTTS:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(42)
    return SileroTTS(LAB / ".cache/models/silero/v5_cis_base_nostress.jit")


def voice_probes() -> dict[str, np.ndarray]:
    tts = synthesizer()
    probes = {}
    for name in ("tat_albina", "tat_marat"):
        wave, _ = tts.synthesize("Бүген безнең өчен бик мөһим көн.", name)
        probes[name] = trim_padding(resample(wave, SAMPLE_RATE, RATE))
    return probes


def audition(
    samples: list[np.ndarray],
    turns: list[dict],
    progress: Callable[[int, int], None],
    exclude: frozenset[int] = frozenset(),
) -> Casting:
    encoder = SpeakerEncoder()
    roles = {
        k: profile(
            {i: w for i, w in enumerate(samples) if i not in exclude and turns[i]["speaker"] == k},
            encoder,
        )
        for k in sorted({t["speaker"] for t in turns})
    }
    casting = Casting(roles, voice_probes())
    casting.audition(encoder, progress)
    return casting


def speech(
    turns: list[dict], refs: dict, duration: float | None = None, casting: Casting | None = None
) -> list[np.ndarray]:
    tts = synthesizer()
    voices = (
        casting.carriers
        if casting
        else {
            k: ("tat_marat" if (fundamental(ref) or 200) < 165 else "tat_albina")
            for k, ref in refs.items()
        }
    )
    waves = []
    for i, turn in enumerate(turns):
        turn["carrier"] = voices[turn["speaker"]]
        wave, text = tts.synthesize(turn["tt"], turn["carrier"])
        turn["spoken_tt"] = text
        clean = trim_padding(resample(wave, SAMPLE_RATE, RATE))
        if duration is not None:
            room = capacity(turns, i, duration) / RATE
            if hint := turn.get("hold"):
                extra = float(min(hint["extra"], room - len(clean) / RATE - 0.05))
                if extra >= 0.08:
                    extended, _ = tts.synthesize(
                        turn["tt"], turn["carrier"], hold=(hint["index"], extra)
                    )
                    hint["applied"] = round((len(extended) - len(wave)) / SAMPLE_RATE, 4)
                    clean = trim_padding(resample(extended, SAMPLE_RATE, RATE))
            if len(clean) > room * RATE * 1.15 and not (hint and hint.get("applied")):
                # Ask the acoustic model for a quicker articulation before
                # time compression. Exempt the deferred short-reply experiment.
                if text.rstrip("!.,?") not in {"юк", "әйе"}:
                    quicker, _ = tts.synthesize(turn["tt"], turn["carrier"], speech_rate=1.1)
                    fast = trim_padding(resample(quicker, SAMPLE_RATE, RATE))
                    if len(fast) < len(clean):
                        turn["synthesis_rate"] = 1.1
                        clean = fast
        waves.append(clean)
    return waves


def classic_converter(turns: list[dict], refs: dict, raw: list[np.ndarray]) -> Callable:
    converter = OpenVoice()
    targets = {k: converter.embed(ref) for k, ref in refs.items()}
    carriers = {t["carrier"] for t in turns}
    sources = {
        name: converter.embed(
            reference_audio([x for t, x in zip(turns, raw, strict=True) if t["carrier"] == name])
        )
        for name in carriers
    }
    return lambda k, name, wave: converter.convert(wave, sources[name], targets[k])


def transfer(
    turns: list[dict],
    refs: dict,
    raw: list[np.ndarray],
    duration: float,
    casting: Casting | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[np.ndarray]:
    convert = casting.convert if casting else classic_converter(turns, refs, raw)
    converted = []
    for i, (turn, wave) in enumerate(zip(turns, raw, strict=True)):
        # Convert the final cadence, so time compression never operates on
        # the cloned timbre. The pinned converter rounds down to a 256-sample hop.
        turn["raw_speech_seconds"] = round(len(wave) / RATE, 3)
        wave, speed = fit(wave, capacity(turns, i, duration))
        output = convert(turn["speaker"], turn["carrier"], wave)
        turn["voice_model"] = casting.name if casting else "OpenVoice V2"
        turn.update(tempo=round(speed, 3), timing_warning=speed > 1.35)
        converted.append(output)
        if progress:
            progress(i + 1, len(turns))
    return converted


@reuse_events()
def render_audio(
    mix: np.ndarray,
    stereo: np.ndarray | None,
    folder: Path,
    info: dict,
    report: dict,
    original: np.ndarray,
    bed: np.ndarray,
    stage: Callable[[str, int], None],
    source16=None,
    preload=None,
    cache=None,
) -> list[np.ndarray]:
    """Run downstream providers on the selected speech and 44.1 kHz stereo bed."""
    duration = info["duration"]
    stage("recognize", 52)
    mix16 = resample(mix, RATE, 16000)
    turns = recognize(resample(original, RATE, 16000), duration, mix16, report, stage)
    if turns and report["voice_mode"] in {"voxtream", "anadil", "anadil_plus"}:
        from speech_review import analyze_lines

        from scene_audio import scene_scores

        scores = scene_scores(mix16)
        analyze_lines(original, turns, report, stage, scores, source16=source16)
        if report["voice_mode"] in {"anadil", "anadil_plus"}:
            from checked_translation import split_long_turns

            split_long_turns(turns)
    roles = None
    if turns and "speaker" in turns[0]:
        from polyphony import enroll

        roles = enroll(
            original,
            turns,
            automatic=not report["speaker_request"],
            extended=report["voice_mode"] in {"voxtream", "anadil_plus"},
            dialogue=report["voice_mode"] == "anadil_plus",
            source16=source16,
        )
        if any("activity_slot" in t for t in turns):
            report["diarization"] = "ERes2NetV2 · границы Nemotron-3"
    report["turns"] = turns
    from scene_audio import restore

    restore(report.pop("detected_events", []), turns, original, bed, report)
    if not turns:
        raise ValueError("В отрывке не найдено слов для перевода.")
    if report["voice_mode"] in {"voxtream", "anadil_plus"} and report.get("background_mode") in {
        "mdx-voc-ft",
        "tiger-dnr",
    }:
        from scene_audio import ambient_mix

        ambient_mix(bed, stereo, turns, scores, report)
    stage("speakers", 63)
    refs = (
        {k: p.audio for k, p in roles.items()}
        if roles
        else identify(original, turns, report["speaker_request"])
    )
    report["voices"] = [{"speaker": k, "seconds": round(len(w) / RATE, 2)} for k, w in refs.items()]
    stage("translate", 65)
    mode = report["voice_mode"]
    if mode in {"anadil", "anadil_plus", "seed", "voxtream"}:
        report["translator"] = "Hy-MT3-7B"
        translate_hy(turns, folder, stage, report, preload)
    else:
        report["translator"] = "NLLB-600M"
        translate(turns)
    if mode == "voxtream":
        from voxtream_tts import synthesize

        audio = synthesize(original, turns, duration, report, stage, roles, folder)
    elif mode in {"anadil", "anadil_plus"}:
        del refs
        audio = direct_speech(original, turns, duration, report, stage, roles, cache, bed)
    else:
        audio = converted_speech(original, turns, duration, report, stage, refs, mix, roles)
    return audio


def converted_speech(
    original: np.ndarray,
    turns: list[dict],
    duration: float,
    report: dict,
    stage: Callable,
    refs: dict,
    mix: np.ndarray,
    roles=None,
) -> list[np.ndarray]:
    if report.get("experimental_holds"):
        for turn in turns:
            if hint := suggest_hold(turn, mix):
                turn["hold"] = hint
    casting = None
    if report["voice_mode"] != "classic":
        stage("audition", 74)

        def progress(n, total):
            stage("audition", 74 + round(8 * n / total))

        if roles:
            casting = Casting(roles, voice_probes())
            casting.audition(SpeakerEncoder(), progress)
        else:
            parts = [sample_turn(original, turns, i) for i in range(len(turns))]
            casting = audition(parts, turns, progress)
        report["voices"] = casting.details
        if report["voice_mode"] == "seed":
            casting.use_seed()
    stage("speech", 83)
    raw = speech(turns, refs, duration, casting)
    stage("transfer", 85)
    audio = transfer(
        turns,
        refs,
        raw,
        duration,
        casting,
        lambda n, total: stage("transfer", 85 + round(10 * n / total)),
    )
    return audio


def run(
    path: Path,
    folder: Path,
    track: int | None,
    background: int | None,
    speakers: int,
    consent: bool,
    research: bool,
    separator: str = "mdx-voc-ft",
    voice_mode: str = "classic",
    experimental_holds: bool = False,
) -> dict:
    if not consent or not research:
        raise ValueError("Нужно подтверждение прав на голоса и режима исследования.")
    started = time.perf_counter()
    prev = started
    report = {
        "schema": 3,
        "voice_mode": voice_mode,
        "experimental_holds": experimental_holds,
        "status": "processing",
        "stages": {},
        "device": "cpu",
        "gpu_seconds": 0,
        "estimated_cost": None,
        "external_apis": False,
        "speaker_request": speakers,
        "consent": "local-user-confirmed",
        "research_only": True,
        "attempts": 1,
    }
    memory = MemorySampler()

    def stage(name: str, percent: int) -> None:
        nonlocal prev
        now = time.perf_counter()
        if report.get("stage") != name:
            if "stage" in report:
                prior = report["stage"]
                report["stages"][prior] = round(report["stages"].get(prior, 0) + now - prev, 3)
            prev = now
            gc.collect()
        devices = [report.get(k, "cpu") for k in ("asr_device", "translation_device", "tts_device")]
        if any(v != "cpu" for v in devices):
            report["device"] = "gpu+cpu"
        report.update(
            stage=name, progress=percent, elapsed=round(now - started, 3), peak_rss=memory.peak
        )
        save_progress(folder / "progress.json", report)
        print(percent, name, flush=True)

    def chunk(done: int, total: int) -> None:
        report.update(
            chunks_done=done,
            chunks_total=total,
            progress=5 + round(45 * done / total),
            elapsed=round(time.perf_counter() - started, 3),
            peak_rss=memory.peak,
        )
        save_progress(folder / "progress.json", report)
        print("separate", done, total, flush=True)

    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from dub_gpu import preload_translation

    with memory, collect(report), ExitStack() as cleanup:
        stage("prepare", 2)
        info = inspect_clip(path)
        choices = [a["index"] for a in info["tracks"]]
        if track is None:
            track = next((a["index"] for a in info["tracks"] if a["language"] == "rus"), choices[0])
        if track not in choices or (
            background is not None and (background not in choices or background == track)
        ):
            raise ValueError("Укажите разные дорожки для речи и фона.")
        with path.open("rb") as src:
            report.update(
                input_sha256=hashlib.file_digest(src, "sha256").hexdigest(),
                duration=info["duration"],
                input_bytes=info["size"],
                track=track,
                background=background,
            )
        cache = None
        if voice_mode in {"anadil", "anadil_plus"}:
            from studio_cache import JobCache

            cache = JobCache.open(folder, report, separator)
        if cache:
            cached = cache.replay()
            if cached:
                report.update(cached)
                stage("done", 100)
                cache.complete()
                return report
            checkpoint = cache.analysis()
            if checkpoint:
                record, original, bed, roles = checkpoint
                report.update(record)
                cleanup.enter_context(collect(report))
                turns = report["turns"]
                report.update(stage="prepare", progress=2)
                audio = direct_speech(
                    original, turns, info["duration"], report, stage, roles, cache, bed
                )
                stage("export", 96)
                assemble(folder, path, info, turns, audio, bed)
                report.update(status="completed", output_bytes=(folder / "dub.mp4").stat().st_size)
                stage("done", 100)
                cache.complete()
                return report
        preload = None
        if voice_mode in {"anadil_plus", "anadil"}:
            times = report["model_times"]
            times["translation.preload"] = {"seconds": 0.0, "calls": 0}

            def warm():
                # Replace a reserved entry without resizing the dictionary
                # while the main thread serializes the progress report.
                started_loading = time.perf_counter()
                try:
                    model = preload_translation(folder, voice_mode)
                finally:
                    times["translation.preload"] = dict(
                        seconds=round(time.perf_counter() - started_loading, 6), calls=1
                    )
                if model is not None:
                    cleanup.callback(model.close)
                return model

            pool = ThreadPoolExecutor(max_workers=1)
            preload = pool.submit(warm)
            cleanup.callback(pool.shutdown)
        for model, (_, files) in MODELS.items():
            if model in SEPARATORS.values() and (
                background is not None or model != SEPARATORS[separator]
            ):
                continue
            for name, (size, digest) in files.items():
                verify(CACHE / model.split("/")[-1] / Path(name).name, size, digest)
        mix = decode(path, track, info["duration"])
        stereo = None
        if background is None:
            report["background_mode"] = separator
            stage("separate", 5)
            stereo = decode(path, track, info["duration"], 2, rate=MIX_RATE)
            voice, bed = isolate(stereo, separator, chunk)
            bed, report["background_gain"] = match_levels(voice, bed)
            original = resample(voice, MIX_RATE, RATE)
        else:
            report.update(background_mode="dedicated", background_gain=0.65)
            bed = decode(path, background, info["duration"], 2, rate=MIX_RATE) * 0.65
            original = mix
        source16 = None
        if voice_mode == "anadil_plus":
            source16 = (
                resample(voice, MIX_RATE, 16000)
                if background is None
                else decode(path, track, info["duration"], rate=16000)
            )
        audio = render_audio(
            mix, stereo, folder, info, report, original, bed, stage, source16, preload, cache
        )
        stage("export", 96)
        assemble(folder, path, info, report["turns"], audio, bed)
        report.update(status="completed", output_bytes=(folder / "dub.mp4").stat().st_size)
        stage("done", 100)
        if cache and not report.get("large_translation_fallback"):
            cache.complete()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speakers", type=int, choices=range(7), default=0)
    parser.add_argument("--track", type=int)
    parser.add_argument("--background", type=int)
    parser.add_argument("--separator", choices=tuple(SEPARATORS), default="mdx-voc-ft")
    parser.add_argument(
        "--voice-mode",
        choices=("classic", "profile", "anadil", "anadil_plus", "seed", "voxtream"),
        default="classic",
    )
    parser.add_argument("--experimental-holds", action="store_true")
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    opts = parser.parse_args()
    if opts.voice_mode == "anadil_plus":
        from dub_gpu import enable_directml

        enable_directml()
    opts.out.mkdir(exist_ok=False, parents=True)
    try:
        run(
            opts.video.resolve(),
            opts.out.resolve(),
            opts.track,
            opts.background,
            opts.speakers,
            opts.voice_consent,
            opts.private_research,
            opts.separator,
            opts.voice_mode,
            opts.experimental_holds,
        )
    except Exception as e:
        path = opts.out / "progress.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        msg = str(e) if isinstance(e, ValueError) else "Ошибка обработки. Проверьте файл и модели."
        data.update(status="failed", message=msg[:300])
        save_progress(path, data)
        raise


if __name__ == "__main__":
    from dub_gpu import enable_cuda

    enable_cuda()
    main()
