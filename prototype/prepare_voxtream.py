"""Prepare a dedicated VoXtream 0.3.0 install for offline Tatar inference."""

from fetch import CACHE


def prepare():
    marker = CACHE / "vt-runtime/.tt-ready"
    marker.unlink(missing_ok=True)
    # The English-only g2p_en imports a downloader for NLTK corpora.
    # Drop its registry entry in this private, pinned runtime.
    path = CACHE / "vt-runtime/voxtream/utils/text/__init__.py"
    source = path.read_text("utf8")
    source = source.replace("from g2p_en import G2p", "").replace('"g2p_en": G2p,', "")
    if "G2p" in source or "ESpeak" not in source:
        raise RuntimeError("Unexpected VoXtream text registry")
    path.write_text(source, encoding="utf8")

    # On Windows the bundled library has no separate CLI executable.
    phon = path.with_name("phonemizer.py")
    source = phon.read_text("utf8")
    a = (
        source.index("        if self._ESPEAK_LIB is None:", source.index("class ESpeak("))
        if "        self.backend = self._ESPEAK_LIB" in source
        else -1
    )
    if a >= 0:
        b = source.index("        self._lib = _LibESpeak.shared()", a)
        source = source[:a] + '        self._ESPEAK_LIB = "espeak-ng"\n' + source[b:]
    source = source.replace(
        'return is_tool("espeak") or is_tool("espeak-ng")', "return _LibESpeak.find() is not None"
    )
    phon.write_text(source, encoding="utf8")
    from voxtream_tts import configure

    configure()
    from voxtream.generator import SpeechGenerator
    from voxtream.utils.text.phonemizer import ESpeak

    if not callable(SpeechGenerator) or not ESpeak(library="espeak-lib").phonemize_espeak(
        "Сәлам", language="tt"
    ):
        raise RuntimeError("Tatar frontend unavailable")
    marker.write_text("0.3.0", encoding="ascii")


if __name__ == "__main__":
    prepare()
