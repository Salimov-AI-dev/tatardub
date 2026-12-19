"""Small, conservative corrections for the Tatar eSpeak front end."""

import re
from contextlib import contextmanager

LEXICON = {
    "булам": "b_u_ɫ_ˈɑ_m",
    "рәхмәт": "r_æ_x_m_ˈæ_t",
    "югалттыңмы": "j_u_ʁ_ɑ_ɫ_t_t_ˈɯ_ŋ_m_ɯ",
}
QUESTION = re.compile(
    r"(?:[дт][ые](?:ң|гыз|гез|к|м)?|сың|сең|сыз|сез|ган|гән|кан|кән|бар|юк)(?:мы|ме)$"
)


def correct(word, ipa):
    word = word.lower()
    if word in LEXICON:
        return LEXICON[word]
    if QUESTION.search(word):
        phones = ipa.split("_")
        vowels = [i for i, p in enumerate(phones) if re.search("[ɑɒaæɯɤəeiɪoɔøɵœuyʏʊɛ]", p)]
        if len(vowels) >= 2 and "ˈ" in phones[vowels[-1]]:
            phones[vowels[-1]] = phones[vowels[-1]].replace("ˈ", "")
            phones[vowels[-2]] = "ˈ" + phones[vowels[-2]].lstrip("ˌˈ")
            return "_".join(phones)
    return ipa


@contextmanager
def tatar_pronunciation():
    from voxtream.utils.text.phonemizer import _LibESpeak

    original = _LibESpeak.text_to_phonemes

    def adjusted(self, text, voice, tie=False):
        raw = original(self, text, voice, tie)
        if voice != "tt" or tie:
            return raw
        words = re.findall("[а-яёәөүҗңһ]+", text.lower())
        groups = raw.split()
        if len(words) != len(groups):
            return raw
        return " ".join(correct(w, g) for w, g in zip(words, groups, strict=True))

    _LibESpeak.text_to_phonemes = adjusted
    try:
        yield
    finally:
        _LibESpeak.text_to_phonemes = original
