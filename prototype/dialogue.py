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
        guidance += f"Use a shorter equivalent within {max(2, round(seconds * 5.7))} syllables. "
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
        if syllables(tt) > max(5, seconds * 6.2):
            alt = candidate(translator, context_prompt(turns, i, names, seconds, True))
            if (
                0.55 * syllables(tt) <= syllables(alt) < syllables(tt)
                and all(name not in tt or name in alt for name in names)
                and re.findall(r"\d+", tt) == re.findall(r"\d+", alt)
                and not loses_subject(t["ru"], alt)
                and not translation_warnings(t["ru"], alt)
            ):
                tt = alt
                edits.append("shortened")
        t.update(raw_tt=raw, tt=tt, edits=edits, warnings=translation_warnings(t["ru"], tt))
        stage("translate", 65 + round(9 * (i + 1) / len(turns)))
