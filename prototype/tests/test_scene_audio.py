import numpy as np
from scene_audio import windows, is_call, restore, split_calls
from media_ops import MIX_RATE
from voices import RATE


def test_context_overlaps_but_each_word_centre_belongs_to_one_window():
    parts = list(windows(48.8, 73.98, 83.477))
    assert len(parts) == 4
    for previous, current in zip(parts, parts[1:]):
        assert previous[1] == current[0]
        assert previous[3] - current[2] == 2
    assert all(0 <= start <= a < b <= end <= 83.477 for a, b, start, end in parts)


def test_only_isolated_calls_are_removed_from_translation():
    assert is_call("Миу-миу-миииу!")
    assert is_call("Милая,-мяу-миу-мию")
    assert not is_call("Милая, пора домой!")
    assert not is_call("Мил!")
    assert not is_call("Мяу, иди сюда!")
    line = dict(start=2.0, end=3.0, ru="Пойдём!")
    speech, calls = split_calls(
        [dict(start=0.0, end=1.0, ru="Ха-ха!"), line], None, np.zeros(48000)
    )
    assert speech == [line] and calls == [(0.0, 1.0, "call")]


def test_restore_never_doubles_overlaps_or_reintroduces_known_dialogue():
    x = np.full(3 * RATE, 0.1, dtype="f")
    bed = np.zeros((3 * MIX_RATE, 2), dtype="f")
    report = {"background_gain": 1.0}
    restore(
        [(0.0, 1.0, "call"), (0.2, 0.8, "nonverbal"), (1.2, 2.1, "nonverbal")],
        [dict(start=1.0, end=2.0)],
        x,
        bed,
        report,
    )
    assert np.isclose(bed[MIX_RATE // 2, 0], 0.1, atol=0.001)
    assert not bed[MIX_RATE:].any()
    assert np.array_equal(bed[:, 0], bed[:, 1])


def test_quick_answers_are_separated_but_proper_names_stay_in_sentences():
    from worker import group_words

    words = [(0, 0.58, "Нет"), (0.58, 1.3, " Тогда"), (1.3, 1.8, " позови"), (1.8, 2.4, " Максима")]
    assert [t["ru"] for t in group_words(words, 3.0)] == ["Нет", "Тогда позови Максима"]
