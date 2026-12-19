import numpy as np
from types import SimpleNamespace
from dialogue import loses_subject, glossary, context_prompt, translate_scene
from expressive import contour, transfer
from speech_review import choose_ru, similarity
from phonetics_tt import correct
from voices import RATE
from voxtream_tts import best_take, emotional_samples


def test_asr_needs_agreement():
    assert choose_ru("Где кот!", "Где код", "Где код?") == "Где код!"
    assert choose_ru("Где кот!", "Где код", "Где кот") == "Где кот!"
    assert choose_ru("Где кот!", "Кот", "Кот") == "Где кот!"
    assert similarity("Әйе!", "әйе") == 1
    assert similarity("иң", "ин") < 1


def test_context_and_shortening():
    lines = [
        dict(ru="Привет, Марат!", speaker=1, start=0, end=0.8, emotion="happiness"),
        dict(ru="Марат дома.", speaker=2, start=1, end=3),
    ]
    names = glossary(lines)
    prompt = context_prompt(lines, 0, names, 1)
    assert names == ["Марат"] and "Марат дома." in prompt and "happiness" in prompt
    assert prompt.endswith(lines[0]["ru"])
    answers = iter(["Исәнмесез, Марат дус!", "Сәлам, Марат!", "Марат өйдә."])
    stub = SimpleNamespace(
        complete=lambda _: {"choices": [{"message": {"content": next(answers)}}]}
    )
    translate_scene(stub, lines, 3, lambda *args: None)
    assert lines[0]["edits"] == ["shortened"]
    assert lines[1]["tt"] == "Марат өйдә."


def test_stress():
    assert correct("Булам", "x") == "b_u_ɫ_ˈɑ_m"
    assert correct("килдеңме", "k_i_l_d_e_ŋ_m_ˈe") == "k_i_l_d_ˈe_ŋ_m_e"
    assert correct("көймә", "x") == "x"


def tone(hz):
    return (0.1 * np.sin(np.arange(RATE) * hz * 2 * np.pi / RATE)).astype("f")


def test_praat_preserves_room_and_follows_rising_pitch():
    wave = tone(180)
    source = contour(wave)
    source["pitch"] = np.linspace(140, 240, 25).tolist()
    t = dict(prosody=source, emotion="anger", hold=dict(index=2, extra=0.14), spoken_tt="сәлам")
    output = transfer(wave, t, RATE * 2)
    assert RATE < len(output) < RATE * 2 and t["hold"]["applied"] > 0
    pitch = contour(output)["pitch"]
    assert t["pitch_transfer"] and pitch[4] < pitch[-4] - 20


def test_pauses_and_silence():
    wave = tone(200)
    wave[int(0.34 * RATE) : int(0.66 * RATE)] = 0
    source = contour(wave)
    assert len(source["pauses"]) == 1
    target = tone(180)
    target[int(0.46 * RATE) : int(0.54 * RATE)] = 0
    t = dict(prosody=source)
    assert RATE < len(transfer(target, t, int(1.2 * RATE))) <= int(1.2 * RATE)
    assert not any(contour(np.zeros(200))["pitch"])


def test_review_retries_keeps_best():
    rates = []

    def stream(**kw):
        rates.append(next(kw["speaking_rate"]))
        yield tone(180), 0

    engine = SimpleNamespace(
        config=SimpleNamespace(mimi_sr=RATE),
        ctx=SimpleNamespace(device="cpu"),
        generate_stream=stream,
    )
    transcripts = iter(["исән", "сәлам"])
    t = dict(tt="Сәлам!", start=0, end=1, prosody=contour(tone(220)))
    result = best_take(
        engine, None, None, t, 123, RATE * 2, SimpleNamespace(read=lambda _: next(transcripts))
    )
    assert t["attempts"] == 2 and t["speech_match"] == 1 and len(result) <= RATE * 2
    assert len(rates) == 2 and all(2 <= r <= 6 for r in rates)


def test_emotional_samples_are_role_bound():
    turns = [
        dict(
            speaker=i,
            emotion="anger",
            emotion_confidence=0.9,
            reference_source=source,
            start=0,
            end=2,
        )
        for i, source in [(1, "solo"), (2, "mixed")]
    ]
    roles = {1: SimpleNamespace(indices=[0]), 2: SimpleNamespace(indices=[1])}
    assert list(emotional_samples(np.ones(RATE * 3), roles, turns)) == [(1, "anger")]


def test_question_about_a_person():
    assert loses_subject("А кто там?", "Анда нәрсә?")
    assert not loses_subject("А кто там?", "Анда кем?")


def test_progress_counts_only_persisted_blocks(monkeypatch, tmp_path):
    import fetch_express as fetch

    size = fetch.BLOCK + 7
    path = tmp_path / "model"
    monkeypatch.setattr(fetch, "MODELS", {"local": [{"size": size}]})
    monkeypatch.setattr(fetch, "local_path", lambda a: path)
    part, log = fetch.partials(path)
    part.write_bytes(bytes(size))
    log.write_text(f"{fetch.BLOCK}\n{fetch.BLOCK}\n")
    row = fetch.progress()["models"][0]
    assert row["done"] == 7 and not row["ready"]
    part.replace(path)
    assert fetch.progress()["models"][0]["ready"]


def test_reconcile_only_confirmed_prefix_without_own_activity():
    from speech_review import redundant_prefix

    previous = dict(start=1, end=1.5, ru="Это")
    current = dict(start=2, end=4, initial_ru="мой дом.", ru="Это мой дом.", _solo=(2, 4))
    assert redundant_prefix(previous, current, "Это мой дом")
    assert not redundant_prefix(previous, current, "Мой дом.")
    assert not redundant_prefix(dict(previous, ru="Это!"), current, current["ru"])
    assert not redundant_prefix(dict(previous, _solo=(1, 1.5)), current, current["ru"])
    assert not redundant_prefix(dict(previous, separated=True), current, current["ru"])


def test_missing_short_words_retrigger_even_on_long_lines():
    from speech_review import playback_match

    assert (
        playback_match("Кара, теге ярда кечкенә ут янып китте.", "Теге ярда кечкенә ут янып китте.")
        < 0.78
    )
    assert playback_match("Бу — иске маяк.", "Бу иске маяк!") == 1
