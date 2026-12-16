import numpy as np
import pytest

import separation
from media_ops import capacity, match_levels, trim_padding
from prosody import suggest_hold
from separation import CHUNK, MIX_RATE, reconstruct, separate, spectrum
from voices import RATE
from worker import group_words


def test_tiger_transform_shape_and_tail_reconstruction():
    x = np.random.default_rng(42).standard_normal(CHUNK, dtype="float32")
    z = spectrum(x)
    assert z.shape == (1025, 1034)
    np.testing.assert_allclose(reconstruct(z), x, atol=2e-6)


class MusicOnly:
    def run(self, names, data):
        x = data["mix_spec"]
        assert names == ["stems_spec"] and x.shape == (1, 2, 1025, 1034)
        return [np.concatenate((x * 0, x, x * 0), axis=1)]


@pytest.mark.parametrize("size,chunks", [(MIX_RATE, 1), (CHUNK, 1), (CHUNK + 1, 2)])
def test_music_survives_chunk_boundaries_and_stereo(monkeypatch, size, chunks):
    monkeypatch.setattr(separation, "session", lambda _: MusicOnly())
    x = np.random.default_rng(42).standard_normal((size, 2), dtype="float32") * 0.02
    progress = []
    voice, bed = separate(x, lambda n, total: progress.append((n, total)))
    assert progress[-1] == (chunks, chunks)
    np.testing.assert_allclose(bed, x, atol=2e-6)
    assert np.all(voice == 0)


def test_background_gain_bounded_for_quiet_or_missing_stems():
    music = np.full((MIX_RATE, 2), 0.001, dtype="float32")
    bed, gain = match_levels(np.zeros(MIX_RATE), music)
    assert gain == 12 and np.allclose(bed, music * 12)
    assert not match_levels(np.ones(MIX_RATE), music * 0)[0].any()


def test_hold_keeps_subtitles_intact_and_rejects_unvoiced_or_short_words():
    wave = np.sin(2 * np.pi * 235 * np.arange(RATE * 2) / RATE).astype("float32")
    turn = group_words([(0, 0.41, "Я"), (0.45, np.float64(1.65), " капитан!")], 2)[0]
    turn["tt"] = "Мин капитан!"
    hint = suggest_hold(turn, wave)
    assert type(hint["extra"]) is float
    assert turn["tt"][hint["index"]] == hint["vowel"] == "а"
    assert hint["index"] == 9 and 0 < hint["extra"] <= 0.65
    assert suggest_hold(turn, wave * 0) is None
    turn["words"][-1]["end"] = 0.99
    assert suggest_hold(turn, wave) is None
    assert turn["tt"] == "Мин капитан!"


def test_timing_preserves_consonant_margins_and_never_uses_next_line():
    x = np.zeros(RATE, dtype="float32")
    x[4000:10000] = 0.05
    y = trim_padding(x)
    assert len(y) == 6000 + round(0.06 * RATE) + round(0.09 * RATE)
    assert np.array_equal(x[x > 0], y[y > 0])
    turns = [{"start": 0, "end": 0.9}, {"start": 1.1, "end": 1.99}]
    assert capacity(turns, 0, 2) == round(1.06 * RATE)
    assert capacity(turns, 1, 2) == round(0.9 * RATE)
    with pytest.raises(ValueError):
        trim_padding(x * 0)


@pytest.mark.parametrize("ru,tt", [("Капитан!", "Капитан!"), ("Атласом!", "Атлас!")])
def test_isolated_shout_preserves_vowel_of_stem_and_skips_plain_speech(ru, tt):
    wave = np.sin(2 * np.pi * 231 * np.arange(RATE) / RATE).astype("float32")
    turn = group_words([(0, 0.66, ru)], 1)[0]
    turn["tt"] = tt
    hint = suggest_hold(turn, wave)
    assert hint["vowel"] == "а" and hint["extra"] >= 0.3
    turn["ru"] = ru[:-1] + "."
    assert suggest_hold(turn, wave) is None


@pytest.mark.parametrize("tt", ["Юк!", "Әйе!"])
def test_deferred_short_replies_not_extended(tt):
    wave = np.sin(2 * np.pi * 230 * np.arange(RATE) / RATE).astype("float32")
    turn = group_words([(0, 0.9, "Да!" if tt == "Әйе!" else "Нет!")], 1)[0]
    turn["tt"] = tt
    assert suggest_hold(turn, wave) is None


def test_mdx_stereo_channels_and_level_across_overlaps(monkeypatch):
    from types import SimpleNamespace

    class Identity:
        def get_inputs(self):
            return [SimpleNamespace(name="mix")]

        def run(self, names, data):
            assert data["mix"].shape == (1, 4, 3072, 256)
            return [data["mix"]]

    monkeypatch.setattr(separation, "session", lambda _: Identity())
    t = np.arange(10 * MIX_RATE) / MIX_RATE
    stereo = np.column_stack(
        (0.08 * np.sin(2 * np.pi * 440 * t), 0.15 * np.sin(2 * np.pi * 640 * t))
    ).astype("float32")
    progress = []
    voice, bed = separation.isolate(stereo, "mdx-voc-ft", lambda i, n: progress.append((i, n)))
    assert len(progress) >= 2 and progress[-1] == (len(progress), len(progress))
    # Ignore the finite recording edges where removing DC affects discontinuities.
    estimated = (stereo - bed) / 1.021
    np.testing.assert_allclose(estimated[8000:-8000], stereo[8000:-8000], atol=2e-5)
    np.testing.assert_allclose(voice, (stereo - bed).mean(axis=1), atol=1e-6)
