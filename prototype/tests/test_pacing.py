import numpy as np
from pacing import allocate, relax
from dialogue import safe_shorter
from speech_review import unsupported_word
from scene_audio import ambient_mix
from voices import RATE
from media_ops import MIX_RATE, capacity
from casting import profile


def test_suspect_word_requires_two_abstentions_and_low_speech():
    t = dict(ru="Но", start=1.1, end=1.55)
    scores = np.zeros((5, 24))
    assert unsupported_word(t, "", "", scores)
    assert not unsupported_word(t, "но", "", scores)
    assert not unsupported_word(t, "", "нет", scores)
    assert not unsupported_word(dict(t, _solo=(1.2, 1.4)), "", "", scores)
    assert not unsupported_word(dict(t, ru="Да!"), "", "", scores)
    scores[:, 0] = 0.8
    assert not unsupported_word(t, "", "", scores)


def test_full_mix_only_in_non_speech_gaps():
    stereo = np.tile([0.06, -0.07], (MIX_RATE * 5, 1)).astype("f")
    bed = np.full_like(stereo, 0.01)
    scores = np.zeros((10, 24))
    scores[:3, 0] = 0.9
    scores[6:, 13] = 0.8
    scores[6:, 0] = 0.45
    report = {"background_gain": 2}
    ambient_mix(bed, stereo, [dict(start=2.0, end=3.0)], scores, report)
    for sec in (1, 2.4, 2.9):
        np.testing.assert_allclose(bed[round(sec * MIX_RATE)], 0.01)
    for sec in (1.85, 4):
        np.testing.assert_allclose(bed[round(sec * MIX_RATE)], [0.12, -0.14], atol=1e-6)
    assert 0 < report["ambient_seconds"] < 3


def test_dense_line_can_use_nearby_pause_without_interfering_with_next():
    turns = [
        dict(start=2.0, end=3.0, tt="Бу бик матур озын җөмлә иде.", prosody={"pauses": []}),
        dict(start=3.0, end=5.0, tt="Әйе!", prosody={"pauses": []}),
    ]
    room = capacity(turns, 0, 6)
    allocate(turns, 0, 6, 1.8)
    assert 1.87 < turns[0]["start"] < 2.0
    assert 3.0 < turns[1]["start"] <= 3.55
    assert capacity(turns, 0, 6) > room
    next_start = turns[1]["start"]
    allocate(turns, 1, 6, next_start - 0.04)
    assert turns[1]["start"] == next_start


def test_never_move_overlapping_dialogue():
    turns = [
        dict(
            start=2.0,
            end=3.0,
            tt="Бу бик матур озын җөмлә иде.",
            prosody={"pauses": []},
            separated=True,
        )
    ]
    allocate(turns, 0, 4, 0)
    assert turns[0]["start"] == 2.0


def test_adaptation_preserves_negative_numbers_and_names():
    ru = "Нет, я не куплю 2 билета, Марат!"
    assert not safe_shorter(ru, "Куплю 2 билета, Марат!", [])
    assert not safe_shorter(ru, "Не куплю билеты, Марат!", [])
    assert not safe_shorter(ru, "Не куплю 2 билета!", [])
    assert safe_shorter(ru, "Не куплю 2 билета, Марат!", [])


def test_relax_only_uses_available_space():
    wave = (np.sin(np.arange(RATE) * 0.045) * 0.1).astype("f")
    out, factor = relax(wave, 2 * RATE, 8)
    assert RATE < len(out) < 2 * RATE and 0.86 < factor < 1
    assert relax(wave, RATE, 8)[1] == 1


def test_clean_prompts_can_use_ten_seconds():
    class Encoder:
        def embed(self, _):
            return np.array([1.0, 0.0])

    samples = {i: np.full(3 * RATE, 0.05, dtype="f") for i in range(5)}
    role = profile(samples, Encoder(), extended=True)
    assert len(role.audio) == 9 * RATE and len(role.indices) == 3


def test_join_only_clear_adjacent_singletons():
    from role_match import reconcile

    vectors = np.array([[1.0, 0.0, 0.0], [0.59, 0.807, 0.0], [0.0, 0.0, 1.0]])

    def labels(gap=0.1, slot=1, other=None):
        turns = [
            dict(start=0.0, end=2.0, speaker=1, _solo=(0.0, 2.0)),
            dict(start=2.0 + gap, end=4.0, speaker=slot, _solo=(2.0 + gap, 4.0)),
            dict(start=5.0, end=7.0, speaker=3, _solo=(5.0, 7.0)),
        ]
        mat = vectors.copy()
        if other is not None:
            mat[2] = other
        reconcile(turns, mat, [0, 1, 2])
        return [t["speaker"] for t in turns]

    assert labels() == [1, 1, 2]
    assert labels(gap=0.8) == [1, 2, 3]
    assert labels(slot=2) == [1, 2, 3]
    assert labels(other=[0.55, 0, 0.835]) == [1, 2, 3]


def test_long_pause_protects_translation_from_unnecessary_shortening():
    from dialogue import translate_scene
    from types import SimpleNamespace

    long = "Мин инде чит планетадан килгән кеше булырга теләмим."
    texts = iter([long, "Хәерле көн!"])
    tr = SimpleNamespace(complete=lambda _: {"choices": [{"message": {"content": next(texts)}}]})
    lines = [
        dict(ru="Я больше не хочу быть пришельцем.", start=0.0, end=2.22, prosody={}, speaker=1),
        dict(ru="Добрый день!", start=4.8, end=6.0, speaker=2),
    ]
    translate_scene(tr, lines, 6.1, lambda *a: None)
    assert lines[0]["tt"] == long and not lines[0]["edits"]
    assert capacity(lines, 0, 6.1) == round(3.32 * RATE)
