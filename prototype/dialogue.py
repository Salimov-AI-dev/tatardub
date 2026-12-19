"""Scene-aware Russian to Tatar dialogue translation."""

import re
from collections import Counter
from tatardub_lab.hy_mt import SETTINGS, TEMPLATE
from tatardub_lab.translation import translation_warnings
from media_ops import capacity
from voices import RATE

VOWELS = "аәеёиоуөыэюяү"


def syllables(text):
    return sum(c in VOWELS for c in text.lower())


def glossary(turns):
    words = Counter()
    inside = set()
    for t in turns:
        for i, w in enumerate(re.findall(r"[А-ЯЁа-яё]+", t["ru"])):
            if w.istitle() and len(w) > 2:
                words[w] += 1
                if i:
                    inside.add(w)
    return [w for w, n in words.most_common() if w in inside and n > 1][:16]


def context_prompt(turns, i, names, seconds, short=False):
    t = turns[i]

    def row(j):
        s = turns[j]
        return f"{s['speaker']} ({s.get('emotion', 'neutral')}) {s['ru'][:180]}"

    before = " / ".join(row(j) for j in range(max(0, i - 2), i))
    after = " / ".join(row(j) for j in range(i + 1, min(len(turns), i + 3)))
    guidance = (
        f"Dialogue context for meaning only. Before [{before}] After [{after}]. "
        f"Proper names [{', '.join(names)}]. Preserve stems with natural Tatar suffixes. "
        f"Speaker {t['speaker']}, feeling {t.get('emotion', 'neutral')}. "
        f"Natural spoken literary Tatar in Cyrillic, about {seconds:.1f} seconds. "
        "Preserve meaning and expressive punctuation. Translate only the final line. "
    )
    if short:
        guidance += f"Use a shorter equivalent within {max(2, round(seconds * 4.7))} syllables. "
    return (guidance + TEMPLATE + t["ru"]).replace("<|", "")


def candidate(translator, prompt):
    result = translator.complete(
        {
            "messages": [{"role": "user", "content": prompt}],
            **SETTINGS,
            "temperature": 0.2,
            "max_tokens": 160,
        }
    )
    choice = result["choices"][0]
    value = choice["message"]["content"].strip().strip('«»"')
    if (
        choice.get("finish_reason") == "length"
        or not re.search("[А-Яа-яӘәӨөҮүҖҗҢңҺһ]", value)
        or re.search(r"[\n\[\]<>]|[a-zA-Z]{4}|^\d+\s*[:(]", value)
    ):
        return ""
    return value


def loses_subject(ru, tt):
    return bool(
        re.search(r"\bкто\b", ru, re.I)
        and re.search(r"\bнәрсә", tt, re.I)
        and not re.search(r"\bкем", tt, re.I)
    )


def safe_shorter(ru, alt, names):
    words = re.findall(r"[а-яё]+", ru, re.I)
    protected = set(names) | {w for w in words[1:] if w.istitle()}

    def polarity(s):
        return bool(re.search(r"\b(?:не|нет|нельзя|никогда|ничего|никто|без)\b", s, re.I))

    return (
        0.32 * syllables(ru) <= syllables(alt) < syllables(ru)
        and not re.search(r"[:<>]|(?:ответ|реплика)\b", alt, re.I)
        and polarity(ru) == polarity(alt)
        and all(w not in ru or w in alt for w in protected)
        and re.findall(r"\d+", ru) == re.findall(r"\d+", alt)
        and (not ru.endswith("?") or alt.endswith("?"))
        and any(w[:4].casefold() in alt.casefold() for w in words if len(w) >= 4)
    )


def compact_sources(folder, turns, duration, report):
    from tatardub_lab.translate_benchmark import QwenTranslator, ROOT

    if not (ROOT / ".cache/models/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf").is_file():
        return
    dense = [
        (t, capacity(turns, i, duration) / RATE)
        for i, t in enumerate(turns)
        if len(t["ru"].split()) >= 3
        and syllables(t["ru"]) > 4.1 * capacity(turns, i, duration) / RATE
    ]
    if not dense:
        return
    names = glossary(turns)
    try:
        model = QwenTranslator(folder)
        try:
            for t, seconds in dense:
                prompt = (
                    f"Ты редактор кинодубляжа. Сократи реплику на русском до {max(2, round(seconds * 1.6))} слов. "
                    "Оставь действие, имена, отрицание, смысл и интонацию. Убери вводные слова, лишние местоимения. "
                    "Верни одну короткую естественную реплику без комментариев. Пример: «Я уже совершенно точно всё решил!» → «Я решил!». Реплика: "
                    + t["ru"]
                )
                alt = candidate(model, prompt.replace("<|", ""))
                if safe_shorter(t["ru"], alt, names):
                    t["compact_ru"] = alt
        finally:
            model.close()
    except (ValueError, RuntimeError, OSError) as exc:
        report["compact_fallback"] = type(exc).__name__


def translate_scene(translator, turns, duration, stage):
    names = glossary(turns)
    for i, t in enumerate(turns):
        seconds = capacity(turns, i, duration) / RATE
        raw = candidate(translator, context_prompt(turns, i, names, seconds))
        edits = []
        if loses_subject(t["ru"], raw):
            retry = candidate(
                translator,
                "Translate the question about a person using кем. "
                + context_prompt(turns, i, names, seconds),
            )
            raw = retry if re.search(r"\bкем", retry, re.I) else ""
            edits.append("subject_retry")
        if not raw or len(raw) > max(36, len(t["ru"]) * 2.5):
            raw = translator.translate_turn(t["ru"])["text"]
            edits.append("single_line_fallback")
        tt = raw
        # Do not shorten a measured delivery just because the translation is
        # longer when a substantial pause follows the same line.
        if (
            "prosody" in t
            and not t.get("separated")
            and syllables(raw) > seconds * 5
            and syllables(t["ru"]) <= seconds * 4.1
        ):
            limit = turns[i + 1]["start"] if i + 1 < len(turns) else duration
            if limit - t["end"] > 1.8:
                t["tail_allowance"] = 1.1
                seconds = capacity(turns, i, duration) / RATE
        budget = max(5, round(seconds * (5.5 if "tail_allowance" in t else 4.8)))
        for attempt in range(2):
            if syllables(tt) <= budget:
                break
            prompt = context_prompt(turns, i, names, seconds, True)
            if attempt:
                prompt = (
                    f"Dub a fast scene. Use at most {max(1, round(budget / 2.6))} words. "
                    f"Keep names, negation, numbers and the central action. Omit filler and redundant pronouns. "
                    + TEMPLATE
                    + t.get("compact_ru", t["ru"])
                ).replace("<|", "")
            alt = candidate(translator, prompt)
            if (
                (0.34 if attempt and "compact_ru" in t else 0.48) * syllables(raw)
                <= syllables(alt)
                < syllables(tt)
                and all(name not in tt or name in alt for name in names)
                and re.findall(r"\d+", tt) == re.findall(r"\d+", alt)
                and (
                    not re.search(r"\bне\b", t["ru"], re.I)
                    or re.search(r"(?:м[аәиы]|түгел|юк|ми|мый)", alt, re.I)
                )
                and not loses_subject(t["ru"], alt)
                and not translation_warnings(t["ru"], alt)
            ):
                tt = alt
                if attempt and "compact_ru" in t:
                    edits.append("compact_source")
                if "shortened" not in edits:
                    edits.append("shortened")
        t.update(raw_tt=raw, tt=tt, edits=edits, warnings=translation_warnings(t["ru"], tt))
        stage("translate", 65 + round(9 * (i + 1) / len(turns)))
