from types import SimpleNamespace
import pytest
import numpy as np
from speech_review import reconcile, unsupported_gap, playback_match, analyze_lines
from checked_translation import translate_line, reject, prompt
from anadil_characters import conversion_issue, choose_take
from voices import RATE


def row(text):
    return dict(
        ru=text,
        start=0,
        end=1,
        speaker=1,
        words=[dict(text=w, start=0, end=1, probability=0.25) for w in text.split()],
    )


def test_noise_inside_sentence_needs_two_witnesses():
    line = row("Подожди он меня!")
    assert reconcile(line, "Подожди меня", "Подожди он меня") == line["ru"]
    assert reconcile(line, "Подожди меня", "Подожди меня.") == "Подожди меня!"
    assert [w["text"] for w in line["words"]] == ["Подожди", "меня!"]
    assert reconcile(line, "Подожди ещё меня", "Подожди ещё меня") == line["ru"]


@pytest.mark.parametrize("word", ["не", "без", "2", "Алису", "только"])
def test_protect_names_numbers_negation_and_confident_words(word):
    line = row("Я " + word + " жду.")
    if word == "только":
        line["words"][1]["probability"] = 0.99
    assert reconcile(line, "я жду", "я жду") == line["ru"]
    repeated = row("Жду жду тебя.")
    assert reconcile(repeated, "Жду тебя", "Жду тебя") == repeated["ru"]


def test_disagreement_elsewhere_does_not_veto_single_weak_extra():
    t = row("Увидел вчера стоял высокий дом.")
    assert (
        reconcile(t, "Увидел вчера высокий дом", "Увидил вчера высокий дом.")
        == "Увидел вчера высокий дом."
    )
    t = row("Увидел вчера стоял высокий дом.")
    t["words"][2]["probability"] = 0.95
    assert reconcile(t, "Увидел вчера высокий дом", "Увидил вчера высокий дом.") == t["ru"]


def test_replacement_is_local_and_preserves_expression():
    line = row("Где кот?!")
    assert reconcile(line, "Где код", "где код") == "Где код?!"


def test_gap_requires_weak_audio_no_other_support():
    scores = np.zeros((4, 12))
    t = row("Спасибо за просмотр!")
    assert not unsupported_gap(t, "", "", scores)
    for w in t["words"]:
        w["recovered"] = True
    assert unsupported_gap(t, "", "", scores)
    assert not unsupported_gap(t, "Спасибо за просмотр", "", scores)
    assert not unsupported_gap(dict(t, _solo=(0, 0.6)), "", "", scores)
    assert not unsupported_gap(dict(t, separated=True), "", "", scores)
    scores[:, 1] = 0.5
    assert not unsupported_gap(t, "", "", scores)


def test_move_existing_prefix_only_when_two_recognizers_agree(monkeypatch):
    monkeypatch.setattr("speech_review.ready", lambda k: True)
    monkeypatch.setattr(
        "speech_review.recognize_batch", lambda key, x, **opts: ["", "Там наш друг"]
    )
    turns = [dict(row("Там"), end=0.4), dict(row("наш друг."), start=1, end=2, _solo=(1, 2))]
    turns[1]["words"][0].update(start=1, end=1.5)
    report = dict(voice_mode="anadil_plus")
    analyze_lines(
        np.zeros(2 * RATE),
        turns,
        report,
        lambda *x: None,
        np.zeros((6, 12)),
        source16=np.zeros(32000),
    )
    assert len(turns) == 1 and turns[0]["ru"] == "Там наш друг."
    assert report["reconciled_prefixes"] == 1 and not report["unsupported_words"]
    assert turns[0]["start"] == 1 and turns[0]["words"][0]["text"] == "Там"


def test_scene_limit_and_retry():
    lines = [
        row("Ты уже здесь?"),
        dict(row("Нет."), start=2, end=3),
        dict(row("Позже."), start=12, end=13),
    ]
    text = prompt(lines, 1)
    assert "Ты уже здесь?" in text and "Позже" not in text and text.endswith("Нет.")
    answers = iter(["Тәрҗемә: Юк.", "Юк."])
    stub = SimpleNamespace(
        complete=lambda _: {"choices": [{"message": {"content": next(answers)}}]}
    )
    item = translate_line(stub, lines, 1)
    assert item["edits"] == ["format_retry"] and item["tt"] == "Юк."


def test_copying_a_verb_or_neighbor_retries_without_context():
    turns = [row("Он громко поёт."), dict(row("Я слышу музыку."), start=2, end=3)]
    answers = iter(["Ул кычкырып поёт.", "Ул кычкырып җырлый."])
    stub = SimpleNamespace(
        complete=lambda _: {"choices": [{"message": {"content": next(answers)}}]}
    )
    item = translate_line(stub, turns, 0)
    assert item["tt"] == "Ул кычкырып җырлый." and item["edits"] == ["vocabulary_retry"]
    from checked_translation import copy_risk

    assert copy_risk(turns, 1, "Мин громко ишетәм.")
    assert copy_risk([row("Ну, идём.")], 0, "Ну, киттек.")
    assert not copy_risk([row("Вижу Марата.")], 0, "Марата.")


def test_missing_asr_punctuation_is_not_an_extra_sentence():
    assert not reject("Уже поздно Но мы успеем", "Инде соң. Ләкин без өлгерербез.")
    assert not reject("Уже поздно. Мы успеем", "Инде соң. Без өлгерербез.")
    assert reject("Уже поздно", "Инде соң. Без өлгерербез")
    assert reject("Уже поздно Но мы успеем", "Инде соң. Без өлгерербез. Әйдә!")


def test_stranded_preposition_and_missing_pronoun_boundary():
    from checked_translation import split_long_turns

    prefix = dict(row("На"), end=0.4)
    t = dict(row("улице уже светло Мы идём домой"), start=1, end=7)
    for k, w in enumerate(t["words"], 1):
        w.update(start=k, end=k + 1)
    turns = [prefix, t]
    split_long_turns(turns)
    assert [v["ru"] for v in turns] == ["На улице уже светло", "Мы идём домой"]
    assert [(v["start"], v["end"]) for v in turns] == [(0, 4), (4, 7)]
    assert not reject(t["ru"], "Урамда инде якты. Без өйгә кайтабыз.")
    assert reject(t["ru"], "Урамда инде якты. Без өйгә кайтабыз. Килегез!")


@pytest.mark.parametrize("changes", [dict(speaker=2), dict(separated=True), dict(start=2)])
def test_never_join_preposition_across_speakers_overlap_or_long_gap(changes):
    from checked_translation import split_long_turns

    t = dict(row("берегу тихо."), start=1, end=3)
    turns = [dict(row("На"), end=0.4), dict(t, **changes)]
    split_long_turns(turns)
    assert len(turns) == 2


def test_recover_verified_fragments_only_when_both_pass():
    source = row("Свет погас, стало темно.")

    def model(last):
        answers = iter(["Ут сүнде. Әйдә!"] * 3 + ["Ут сүнде,", last])
        return SimpleNamespace(
            complete=lambda _: {"choices": [{"message": {"content": next(answers)}}]}
        )

    item = translate_line(model("караңгы булды."), [source], 0)
    assert item["tt"] == "Ут сүнде, караңгы булды." and "verified_fragments" in item["edits"]
    with pytest.raises(ValueError):
        translate_line(model("Караңгы булды. Әйдә!"), [source], 0)


def test_split_preserves_words_times_speaker_and_clips_solo():
    from checked_translation import split_long_turns

    t = dict(row("Мы долго ждали Но поезд уехал"), end=6, _solo=(1, 5))
    for k, w in enumerate(t["words"]):
        w.update(start=k, end=k + 1)
    turns = [t]
    split_long_turns(turns)
    assert [v["ru"] for v in turns] == ["Мы долго ждали", "Но поезд уехал"]
    assert [(v["start"], v["end"], v["_solo"]) for v in turns] == [(0, 3, (1, 3)), (3, 6, (3, 5))]
    assert all(v["speaker"] == 1 for v in turns)
    overlapping = [dict(t, separated=True)]
    split_long_turns(overlapping)
    assert len(overlapping) == 1


@pytest.mark.parametrize("speaker,expected", [(1, 2), (2, 3)])
def test_join_continuation_across_duration_cap_only_for_same_speaker(speaker, expected):
    from checked_translation import split_long_turns

    t = dict(row("Он долго ждал Но потерял свой"), end=6)
    for k, w in enumerate(t["words"]):
        w.update(start=k, end=k + 1)
    tail = dict(row("билет на поезд"), speaker=speaker, start=6, end=8)
    turns = [t, tail]
    split_long_turns(turns)
    assert len(turns) == expected
    assert " ".join(v["ru"] for v in turns) == t["ru"] + " " + tail["ru"]
    assert turns[-1]["end"] == 8
    assert not reject("Он ушёл Ну,", "Ул китте. Ярар,")


def test_rejected_translation_only_retries_failed_line_after_release():
    from checked_translation import translate_dialogue

    events = []

    class Model:
        def __init__(self, answers):
            self.answers = iter(answers)

        def complete(self, payload):
            events.append(payload["messages"][0]["content"].splitlines()[-1])
            return {"choices": [{"message": {"content": next(self.answers)}}]}

        def close(self):
            events.append("closed")

    rows = [row("Привет!"), row("До завтра!"), row("Спасибо!")]

    def backup():
        assert events[-1] == "closed"
        return Model(["Иртәгәгә кадәр!"])

    translate_dialogue(
        Model(["Сәлам!", "[bad]", "[bad]", "[bad]", "Рәхмәт!"]),
        rows,
        lambda *x: None,
        backup=backup,
    )
    assert [t["tt"] for t in rows] == ["Сәлам!", "Иртәгәгә кадәр!", "Рәхмәт!"]
    assert rows[1]["translation_fallback"] == "Hy-MT3-7B"
    assert events[-2:] == ["До завтра!", "closed"]
    assert len(rows[1]["translation_rejections"]) == 3


def test_invalid_translation_never_reaches_tts():
    stub = SimpleNamespace(
        complete=lambda _: {"choices": [{"message": {"content": "[Source Text]"}}]}
    )
    with pytest.raises(ValueError):
        translate_line(stub, [row("Где он?")], 0)
    assert reject("Кто там?", "Анда нәрсә?")
    assert reject("Нам 5 лет.", "Безгә 3 яшь.")
    assert reject("Смотри!", "Кара! Ул монда!")
    assert reject("Беги!", "Йөгер йөгер йөгер!")
    assert not reject("Беги!", "Йөгер!")


@pytest.mark.parametrize(
    "back,choose",
    [
        ("Мы вернёмся домой вечером.", True),
        ("Мы не вернёмся домой вечером.", False),
        ("Кто-нибудь видел ключ?", False),
    ],
)
def test_dense_line_can_only_use_safe_shorter_translation(back, choose):
    from checked_translation import compact_long_line

    t = row("Мы вернёмся домой вечером.")
    original = "Без бүген кич белән өйгә кайтырбыз."
    t.update(tt=original, raw_tt=original, edits=[])
    alt = "Без кичен өйгә кайтырбыз."
    answers = iter([alt, t["ru"], back])
    stub = SimpleNamespace(
        complete=lambda _: {"choices": [{"message": {"content": next(answers)}}]}
    )
    compact_long_line(stub, [t], 0)
    assert t["tt"] == (alt if choose else original)
    assert t["raw_tt"] == original


def test_word_error_hidden_by_character_similarity_retries_same_role(monkeypatch):
    from anadil_characters import character_audio

    text = "Миңа дөрес юл күрсәт."
    wrong = "Миңа дөрес юк күрсәт."
    assert playback_match(text, wrong) < 0.78
    assert playback_match("Кем килде?", "Кәм килде?") < 0.78
    voices = []

    class Converter:
        def prepare(self, ref):
            return ref

        def convert(self, x, prompt, **kwargs):
            voices.append(prompt)
            return x

    monkeypatch.setattr("seed_voice.SeedVoice", Converter)
    t = dict(speaker=1, start=0, end=1, spoken_tt=text, speech_match=1)
    heard = iter([wrong, text])
    wave = np.sin(2 * np.pi * 200 * np.arange(RATE) / RATE).astype("f")
    character_audio(
        wave,
        {1: SimpleNamespace(audio=7)},
        [t],
        [wave],
        1,
        {},
        lambda *args: None,
        SimpleNamespace(read=lambda x: next(heard)),
    )
    assert t["conversion_retry"] == "diction" and t["speech_match"] == 1 and voices == [7, 7]
    assert "conversion_fallback" not in t


def test_extra_word_and_lost_intonation():
    t = np.arange(RATE) / RATE
    flat = np.sin(2 * np.pi * 200 * t).astype("f")
    rise = np.sin(2 * np.pi * (170 * t + 60 * t * t)).astype("f")
    assert conversion_issue(rise, flat, {}, {}) == "flat_pitch"
    assert conversion_issue(rise, rise, dict(speech_match=1), dict(speech_match=0.6)) == "diction"
    assert conversion_issue(rise, rise, {}, {}) is None
    assert (
        playback_match("Киләсе атнада мин кайтачакмын.", "Һәм киләсе атнада мин кайтачакмын.") < 0.8
    )


def test_extra_word_retries_anadil_even_at_correct_speed():
    wave = np.sin(2 * np.pi * 200 * np.arange(RATE) / RATE).astype("f")
    heard = iter(["Ул монда инде", "Ул монда"])
    t = dict(start=0, end=1)
    choose_take(
        SimpleNamespace(speak=lambda *x: wave),
        None,
        "Ул монда",
        42,
        wave,
        t,
        RATE,
        SimpleNamespace(read=lambda x: next(heard)),
    )
    assert t["selected_take"] == 2 and t["speech_match"] == 1


def test_large_model_falls_back_to_verified_7b(monkeypatch, tmp_path):
    import dub_gpu
    import fetch_dialogue

    used = []

    def load(folder, path, digest, **opts):
        used.append(path)
        if path == fetch_dialogue.MODEL:
            raise RuntimeError("unavailable")
        return "small"

    monkeypatch.setattr("tatardub_lab.hy_mt.HyMT", load)
    monkeypatch.setattr(fetch_dialogue, "installed", lambda: True)
    monkeypatch.setattr(dub_gpu, "memory_mib", lambda: 0)
    report = dict(voice_mode="anadil_plus")
    assert dub_gpu.load_translator(tmp_path, report) == "small"
    assert (
        report["translator"] == "Hy-MT3-7B"
        and report["large_translation_fallback"] == "RuntimeError"
        and len(used) == 2
    )


def test_overlap_retry_needs_both_peers_and_preserves_numbers():
    from speech_review import overlap_consensus

    t = row("Мы сели в саду.")
    alternate = row("Мы пели в саду.")["words"]
    for word in alternate:
        word["probability"] = 0.94
    assert overlap_consensus(t, alternate, "Мы сели в саду", "Мы пели в саду") is None
    assert overlap_consensus(t, alternate, "Мы пели в саду", "Мы пели в саду") == "Мы пели в саду."
    t = row("Мы 3 дня ждали.")
    alternate = row("Мы 2 дня ждали.")["words"]
    for word in alternate:
        word["probability"] = 0.94
    assert overlap_consensus(t, alternate, "Мы 2 дня ждали", "Мы 2 дня ждали") is None
