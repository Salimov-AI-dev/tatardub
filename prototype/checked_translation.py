"""Local dialogue translation with bounded context, independent line retries and TTS checks."""

import re
from tatardub_lab.hy_mt import TEMPLATE
from tatardub_lab.text import normalize_tatar, TextPreparationError
from tatardub_lab.translation import translation_warnings

from dialogue import candidate, loses_subject, syllables
from speech_review import normalized, similarity


CLAUSE = re.compile(
    r"^(?:Но|Однако|Зато|Поэтому|Затем|Потом|Если|Когда|Хотя|Впрочем|Ну|И|А|Так|Ведь|Только|Я|Ты|Он|Она|Оно|Мы|Вы|Они|Это|Теперь|Здесь|Сейчас)\b"
)


def split_long_turns(turns):
    """Repair missing sentence boundaries before enrollment, keeping word times."""
    result = []
    for turn in turns:
        words = turn.get("words", [])
        # ASR may strand an unstressed preposition before a pause. It has no
        # useful standalone translation. Keep every original word and time.
        if result and words and not turn.get("separated"):
            prev = result[-1]
            if (
                not prev.get("separated")
                and prev.get("speaker") is not None
                and prev["speaker"] == turn.get("speaker")
                and len(prev.get("words", [])) == 1
                and prev["ru"].casefold()
                in {
                    "в",
                    "во",
                    "у",
                    "из",
                    "к",
                    "ко",
                    "от",
                    "по",
                    "под",
                    "на",
                    "над",
                    "для",
                    "при",
                    "без",
                    "через",
                    "с",
                    "со",
                }
                and turn["ru"][:1].islower()
                and 0 <= turn["start"] - prev["end"] <= 0.8
                and "initial_ru" not in prev
                and "initial_ru" not in turn
            ):
                result.pop()
                turn = dict(
                    turn,
                    start=prev["start"],
                    ru=prev["ru"] + " " + turn["ru"],
                    words=prev["words"] + words,
                    joined_preposition=True,
                )
                words = turn["words"]
        # Rejoin a dangling continuation created by Whisper's duration cap.
        # Only the tail of a split turn from the same activity channel qualifies.
        if result and words and not turn.get("separated"):
            prev = result[-1]
            if (
                prev.get("split_clause")
                and prev.get("speaker") is not None
                and prev["speaker"] == turn.get("speaker")
                and 0 <= turn["start"] - prev["end"] <= 0.12
                and turn["end"] - prev["start"] <= 7
                and turn["ru"][:1].islower()
                and not prev["ru"].endswith((".", "?", "!", "…"))
                and "initial_ru" not in turn
            ):
                prev["words"].extend(words)
                prev["ru"] += " " + turn["ru"]
                prev["end"] = turn["end"]
                if "_solo" in turn and "_solo" not in prev:
                    prev["_solo"] = turn["_solo"]
                continue
        length = turn["end"] - turn["start"]
        cuts = []
        if length >= 4 and not turn.get("separated") and len(words) >= 5:
            for j in range(2, len(words) - 1):
                prev, cur = words[j - 1], words[j]
                left = prev["end"] - turn["start"]
                right = turn["end"] - cur["start"]
                if min(left, right) < 1.1 or cur["start"] < prev["end"] - 0.05:
                    continue
                boundary = prev["text"].endswith((".", "?", "!", "…", ";"))
                if not boundary and not CLAUSE.match(cur["text"]):
                    continue
                if not boundary and prev["text"].endswith(",") and length < 7:
                    continue
                cuts.append((abs(left - right), j))
        if not cuts or normalized(" ".join(w["text"] for w in words)) != normalized(turn["ru"]):
            result.append(turn)
            continue
        _, cut = min(cuts)
        for group, start, end in (
            (words[:cut], turn["start"], words[cut - 1]["end"]),
            (words[cut:], words[cut]["start"], turn["end"]),
        ):
            part = dict(
                turn,
                words=group,
                start=start,
                end=end,
                ru=" ".join(w["text"] for w in group),
                split_clause=True,
            )
            if "_solo" in part:
                a, b = part.pop("_solo")
                a, b = max(a, start), min(b, end)
                if b - a >= 0.18:
                    part["_solo"] = (a, b)
            result.append(part)
    if len(result) <= 100:
        turns[:] = result


def background(turns, i):
    # Avoid carrying dialogue across scene breaks. Include at most two lines either side.
    lines = []
    for j in range(max(0, i - 2), min(len(turns), i + 3)):
        if j == i or any(
            turns[k + 1]["start"] - turns[k]["end"] > 4 for k in range(min(i, j), max(i, j))
        ):
            continue
        row = turns[j]
        lines.append(f"{'Before' if j < i else 'After'}, voice {row['speaker']}: {row['ru'][:180]}")
    return "\n".join(lines)


def prompt(turns, i):
    row = turns[i]
    return (
        f"[Background Information]\n{background(turns, i)}\n"
        f"Current speaker: voice {row['speaker']}. This is Russian film dialogue. "
        "Use natural spoken literary Tatar in Cyrillic. Preserve names with Tatar case endings, "
        "negation, numbers, questions, emotion and degree of politeness. Do not add information. "
        "Output only the translation of the source line.\n\n"
        "Please translate the following text into Tatar, taking the provided background information into consideration.\n\n"
        f"[Source Text]\n{row['ru']}"
    ).replace("<|", "")


def reject(ru, tt):
    if (
        not tt
        or len(tt) > max(28, 2.4 * len(ru))
        or re.search(r"[^А-Яа-яЁёӘәӨөҮүҖҗҢңҺһ0-9 ,.…–—−!?:;«»“”\"'()%-]", tt)
        or re.search(r"^(?:перевод|тәрҗемә|ответ|җавап|реплика|татарча)\s*:", tt, re.I)
        or loses_subject(ru, tt)
    ):
        return "format"
    try:
        spoken = normalize_tatar(tt)
    except TextPreparationError:
        return "numbers"
    if not re.search("[а-яәөүҗңһё]", spoken, re.I):
        return "empty"
    if normalized(ru) == normalized(tt) and len(ru.split()) >= 3:
        return "copied_source"

    def sentences(text):
        # Include the last phrase even if ASR omitted its final punctuation.
        return sum(bool(normalized(s)) for s in re.split(r"[?!….]+(?:\s+|$)", text))

    source = ru.split()
    implicit = sum(
        1
        for j in range(2, len(source))
        if CLAUSE.match(source[j])
        and not source[j - 1].endswith((".", "?", "!", "…", ","))
        and (j < len(source) - 1 or source[j].endswith((",", "!", "?", "…")))
    )
    if sentences(tt) > max(1, sentences(ru) + implicit):
        return "extra_sentence"

    def repeated(text):
        tokens = " ".join(re.findall(r"[\w-]+", text.lower())) + " "
        return re.search(r"(\b[\w-]+(?:\s+[\w-]+){0,3}\s+)\1\1", tokens)

    if repeated(tt) and not repeated(ru):
        return "repetition"
    digits = re.findall(r"\d+", tt)
    if digits and digits != re.findall(r"\d+", ru):
        return "numbers"
    return ""


def copy_risk(turns, i, tt):
    """Single shared words can be valid loans. Prefer a cleaner independent
    reading when translation is contaminated by its Russian context."""

    def tokens(text):
        return re.findall("[а-яёәөүҗңһ]+", text, re.I)

    ru = turns[i]["ru"]
    source = tokens(ru)
    neighbors = tokens(background(turns, i))
    names = {w.casefold() for w in source + neighbors if w[:1].isupper()}
    source_set = {w.casefold() for w in source}
    nearby = {w.casefold() for w in neighbors} - source_set
    for w in tokens(tt.casefold()):
        if w in source_set and w in {
            "но",
            "вот",
            "ну",
            "или",
            "как",
            "ведь",
            "уже",
            "просто",
            "даже",
            "это",
            "что",
            "где",
            "когда",
            "чтобы",
            "зато",
            "если",
            "только",
        }:
            return True
        if len(w) < 4 or w in names:
            continue
        if w in nearby or (
            w in source_set
            and re.search(
                "(?:ть|ться|ется|ится|ют|ят|ит|ет|ёт|ешь|ёшь|ишь|ли|ого|ему|ыми|ами|ая|ые)$", w
            )
        ):
            return True
    return False


class RejectedTranslation(ValueError):
    """The provider ran successfully but all its previews failed validation."""


def translate_fragments(translator, turns, i):
    """Validate each source clause independently instead of trusting an
    extra sentence in a rejected model response. Never keep half a line."""
    ru = turns[i]["ru"]
    words = ru.split()
    cuts = []
    for j in range(2, len(words) - 1):
        left, right = words[j - 1], words[j]
        if left.endswith((",", ";", ":", ".", "!", "?", "…")) or CLAUSE.match(right):
            cuts.append(j)
    if not cuts:
        return None
    cut = min(cuts, key=lambda j: abs(j - len(words) / 2))
    parts = [" ".join(words[:cut]), " ".join(words[cut:])]
    translations = []
    for part in parts:
        value = candidate(translator, TEMPLATE + part)
        if reject(part, value) or copy_risk(turns, i, value):
            return None
        translations.append(value)
    if normalized(translations[0]) == normalized(translations[1]) and normalized(
        parts[0]
    ) != normalized(parts[1]):
        return None
    tt = " ".join(translations)
    # Both pieces now have an explicit source counterpart.
    if reject(parts[0].rstrip(",;:") + ". " + parts[1], tt):
        return None
    return tt


def translate_line(translator, turns, i):
    ru = turns[i]["ru"]
    if not ru.strip() or len(ru) > 500 or "<|" in ru:
        raise ValueError(f"Недопустимый текст реплики {i + 1}.")
    edits = []
    reserve = None
    for instruction in (
        prompt(turns, i),
        TEMPLATE + ru,
        "Use Tatar Cyrillic only. Spell out numbers in words. Keep names and negation. "
        + TEMPLATE
        + ru,
    ):
        raw = candidate(translator, instruction)
        reason = reject(ru, raw)
        # A previous translation leaking into a different line is especially audible.
        if (
            not reason
            and i
            and len(raw.split()) >= 4
            and normalized(raw) == normalized(turns[i - 1].get("tt", ""))
            and normalized(ru) != normalized(turns[i - 1]["ru"])
            and not edits
        ):
            reason = "repeated_line"
        if reason:
            edits.append(reason + "_retry")
            continue
        warnings = translation_warnings(ru, raw)
        item = dict(tt=raw, raw_tt=raw, warnings=warnings, edits=edits)
        if copy_risk(turns, i, raw):
            warnings.append("possible_russian_word")
            if reserve is None:
                reserve = item
            edits.append("vocabulary_retry")
            continue
        return item
    if reserve is not None:
        return reserve
    turns[i].setdefault("translation_rejections", []).extend(edits)
    if "extra_sentence_retry" in edits:
        recovered = translate_fragments(translator, turns, i)
        if recovered:
            return dict(
                tt=recovered,
                raw_tt=recovered,
                warnings=translation_warnings(ru, recovered),
                edits=edits + ["verified_fragments"],
            )
    raise RejectedTranslation(f"Не удалось получить пригодный для озвучки перевод реплики {i + 1}.")


def compact_long_line(translator, turns, i):
    """Use a back-translation only to veto risky shortening, never as the spoken text."""
    t = turns[i]
    current = t["tt"]
    ru = t["ru"]
    seconds = t["end"] - t["start"]
    count = syllables(normalize_tatar(current))
    if count <= max(6, 5.6 * seconds):
        return
    alt = candidate(
        translator,
        "Please translate the following text into Tatar. Note that the translation style must strictly conform to [natural, concise spoken literary Tatar dialogue in Cyrillic. Retain the meaning, negations, names and numbers without adding words or explanations]:\n\n"
        + ru,
    )
    if reject(ru, alt) or copy_risk(turns, i, alt):
        return
    protected = r"\d+|\b(?:юк|түгел|беркем|беркайчан|бернәрсә)\b|[?!]"
    if (
        re.findall(protected, current.lower()) != re.findall(protected, alt.lower())
        or not 0.6 * count <= syllables(normalize_tatar(alt)) <= 0.9 * count
        or len(re.findall(r"[.!?…]+", current)) != len(re.findall(r"[.!?…]+", alt))
    ):
        return
    # Keep stem spellings already established by the contextual reading.
    if any(
        w[:4] not in alt
        for w in re.findall(r"\b[А-ЯЁӘӨҮҖҢҺ][а-яёәөүҗңһ]{3,}", current)
        if w[:4] in ru
    ):
        return
    back = [
        candidate(translator, TEMPLATE.replace("Tatar", "Russian") + text)
        for text in (current, alt)
    ]
    negative = r"\b(?:не|нет|ни|никто|ничего|без|нельзя|никогда)\b"
    if (
        any(not s or re.search("[әөүҗңһ]", s, re.I) for s in back)
        or re.findall(negative, ru.lower()) != re.findall(negative, back[1].lower())
        or similarity(ru, back[1]) < max(0.65, similarity(ru, back[0]) - 0.03)
    ):
        return
    t.update(tt=alt, warnings=translation_warnings(ru, alt))
    t["edits"].append("shorter_translation")


def translate_dialogue(translator, turns, stage, *, backup=None):
    pending = []
    for i, t in enumerate(turns):
        try:
            t.update(translate_line(translator, turns, i))
        except RejectedTranslation:
            if backup is None:
                raise
            pending.append(i)
        else:
            if "verified_fragments" not in t["edits"]:
                compact_long_line(translator, turns, i)
        stage("translate", 65 + round(8 * (i + 1) / len(turns)))
    if pending:
        # Keep only one llama.cpp process resident at a time.
        translator.close()
        alternate = backup()
        try:
            for i in pending:
                turns[i].update(
                    translate_line(alternate, turns, i), translation_fallback="Hy-MT3-7B"
                )
        finally:
            alternate.close()
    stage("translate", 74)
