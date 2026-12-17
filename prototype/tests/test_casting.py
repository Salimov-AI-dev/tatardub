import numpy as np
import pytest

from casting import profile, choose
from seed_voice import check_wave
from voice_study import split
from voices import RATE


class FixtureEncoder:
    def embed(self, x):
        return np.array([1.0, 0.0]) if np.mean(x) > 0 else np.array([0.0, 1.0])


def test_long_outlier_does_not_replace_consistent_samples():
    rows = {4: np.ones(2 * RATE) * 0.05, 7: np.ones(3 * RATE) * 0.07, 8: -np.ones(6 * RATE) * 0.09}
    p = profile(rows, FixtureEncoder())
    assert set(p.indices) == {4, 7} and len(p.audio) == 5 * RATE
    assert p.audio.min() > 0 and not p.limited


def test_short_role_warns_without_adding_foreign_voice():
    p = profile({3: np.ones(RATE) * 0.1, 5: np.zeros(2 * RATE)}, FixtureEncoder())
    assert p.indices == (3,)
    carrier, flags = choose(
        {
            "a": {"target": 0.41, "other": 0.42, "rank": 0.33},
            "b": {"target": 0.40, "other": 0.44, "rank": 0.32},
        },
        p,
    )
    assert carrier == "a" and set(flags) == {"short_sample", "ambiguous_role", "similar_candidates"}
    with pytest.raises(ValueError):
        profile({4: np.zeros(RATE)}, FixtureEncoder())


def test_holdout_has_no_prompt_audio_even_at_turn_boundaries():
    ts = [{"speaker": 1, "start": k, "end": k + 1} for k in range(3)]
    wave = np.repeat([0.05, -0.8, 0.07], RATE)
    samples, refs = split(wave, ts, [1])
    assert np.all(refs[1] > 0) and np.all(samples[1] < 0)
    with pytest.raises(ValueError):
        split(wave, ts, [0, 1, 2])
    ts[1]["start"] = 0.95
    with pytest.raises(ValueError):
        split(wave, ts, [1])


@pytest.mark.parametrize(
    "wave", [np.zeros(RATE), np.full(RATE, np.nan), np.ones(200), np.ones((RATE, 2))]
)
def test_seed_rejects_bad_audio_before_inference(wave):
    with pytest.raises(ValueError):
        check_wave(wave)
