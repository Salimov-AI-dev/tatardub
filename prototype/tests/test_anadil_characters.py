from types import SimpleNamespace
import numpy as np
from anadil_characters import align, add_pause, choose_take, character_audio
from role_match import consolidate_short_roles
from voices import RATE
from server import Options


def tone(seconds):
    return (0.1 * np.sin(np.arange(round(RATE * seconds)) * 0.06)).astype("f")


def test_gently_stretch_short_speech_instead_of_trailing_silence():
    t = dict(start=2.0, end=4.0)
    audio, _ = add_pause(tone(1.6), tone(2), int(0.4 * RATE))
    out = align(audio, tone(2), t, 2 * RATE)
    assert 1.94 * RATE < len(out) <= 2 * RATE
    assert np.std(out[-RATE // 8 :]) > 0.04
    assert abs(t["sync_error_ms"]) < 60 and t["tempo"] < 1


def test_only_extend_corresponding_silence():
    original = tone(2)
    original[round(0.8 * RATE) : round(1.2 * RATE)] = 0
    speech = tone(1.7)
    assert add_pause(speech, original, RATE)[1] == 0
    speech[round(0.8 * RATE) : round(0.9 * RATE)] = 0
    out, extra = add_pause(speech, original, round(0.2 * RATE))
    assert len(out) - len(speech) == extra == round(0.2 * RATE)
    assert not np.any(out[round(0.85 * RATE) : RATE])


def test_never_take_time_from_the_next_line():
    t = dict(start=1, end=3)
    out = align(tone(2.1), tone(2), t, round(1.65 * RATE))
    assert len(out) <= round(1.65 * RATE)
    assert t["sync_error_ms"] <= -350


def test_retry_selects_closest_natural_take():
    t = dict(start=0, end=3)
    engine = SimpleNamespace(speak=lambda *args: tone(2.9))
    best = choose_take(engine, None, "test", 42, tone(1.8), t, 3 * RATE)
    assert len(best) > 2.8 * RATE and t["attempts"] == 2
    assert choose_take(engine, None, "test", 42, best, t, 3 * RATE) is best
    assert t["attempts"] == 1


def test_sparse_pairs_require_relative_and_absolute_support():
    turns = [
        dict(speaker=1, start=i * 3, end=i * 3 + 2, _solo=(i * 3, i * 3 + 2)) for i in range(5)
    ]
    sim = np.full((5, 5), 0.55)
    sim[1:4, 1:4] = 0.8
    for similarity, expected in [(0.33, 3), (0.55, 2)]:
        sim[0, 4] = sim[4, 0] = similarity
        clusters = {1: [0], 2: [1, 2, 3], 3: [4]}
        consolidate_short_roles(clusters, turns, sim)
        assert len(clusters) == expected
    turns[0]["separated"] = True
    groups = {1: [0], 2: [1, 2, 3], 3: [4]}
    consolidate_short_roles(groups, turns, sim)
    assert len(groups) == 3


def test_prompts_stay_bound_to_role_and_failed_conversion_preserves_line(monkeypatch):
    assert (
        Options(track=1, speakers=0, consent=True, voice_mode="anadil_plus").voice_mode
        == "anadil_plus"
    )
    used = []

    class Converter:
        def prepare(self, x):
            return x

        def convert(self, x, prompt, **kwargs):
            used.append(prompt)
            if prompt == 2:
                raise ValueError("short output")
            return x

    monkeypatch.setattr("seed_voice.SeedVoice", Converter)
    turns = [
        dict(speaker=k, start=i, end=i + 0.8, voice_model="Anadil Tatar TTS")
        for i, k in enumerate([1, 2, 1])
    ]
    roles = {k: SimpleNamespace(audio=k) for k in [1, 2]}
    output = character_audio(tone(3), roles, turns, [tone(0.8)] * 3, 3, {}, lambda *args: None)
    assert used == [1, 2, 1] and len(output) == 3
    assert turns[1]["conversion_fallback"] == "ValueError"
    assert all(len(x) == round(0.8 * RATE) for x in output)


def test_direct_sample_rate_keeps_separated_stems():
    from role_match import match_roles

    means = []

    def record(x):
        means.append(float(x.mean()))
        return np.array([1.0, 0.0])

    turns = [
        dict(start=0, end=1, speaker=1),
        dict(start=1, end=2, speaker=2, separated=True, _audio=tone(1)),
    ]
    match_roles(
        np.zeros(2 * RATE),
        turns,
        SimpleNamespace(embed=record),
        dialogue=True,
        source16=np.full(32000, 0.3),
    )
    assert np.isclose(means[0], 0.3) and abs(means[1]) < 0.01


def test_locked_progress_is_retried_without_restarting_job(monkeypatch, tmp_path):
    import worker

    attempts = []
    save = worker.atomic_json

    def locked(path, data):
        attempts.append(path)
        if len(attempts) < 3:
            raise PermissionError("locked")
        save(path, data)

    monkeypatch.setattr(worker, "atomic_json", locked)
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    output = tmp_path / "progress.json"
    worker.save_progress(output, {"progress": 88})
    assert len(attempts) == 3 and '"progress": 88' in output.read_text()
