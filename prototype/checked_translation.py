"""Local dialogue translation with bounded context, independent line retries and TTS checks."""

import re
from tatardub_lab.hy_mt import TEMPLATE
from tatardub_lab.text import normalize_tatar, TextPreparationError
from tatardub_lab.translation import translation_warnings

from dialogue import candidate, loses_subject, syllables
from speech_review import normalized, similarity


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
    if len(re.findall(r"[?!….]+(?:\s|$)", tt)) > max(1, len(re.findall(r"[?!….]+(?:\s|$)", ru))):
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
    raise ValueError(f"Не удалось получить пригодный для озвучки перевод реплики {i + 1}.")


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


def translate_dialogue(translator, turns, stage):
    for i, t in enumerate(turns):
        t.update(translate_line(translator, turns, i))
        compact_long_line(translator, turns, i)
        stage("translate", 65 + round(9 * (i + 1) / len(turns)))
