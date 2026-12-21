from types import SimpleNamespace

import numpy as np
import pytest

from anadil_batch import batches, generate_pairs, row_stops
from model_time import collect, measure, observe_session, MeasuredASR
from seed_voice import SeedVoice


def test_events_reuse_weights_inside_one_job_only(monkeypatch):
    import scene_audio

    calls = []

    def create(path):
        calls.append(path)
        return SimpleNamespace(run=lambda names, feed: [feed["waveform"]])

    monkeypatch.setattr(scene_audio, "session", create)
    monkeypatch.setattr(scene_audio, "EVENT_FILES", {})
    for _ in range(2):
        with scene_audio.reuse_events():
            for value in (1, 2):
                assert scene_audio.scene_scores(np.array([value]))[0] == value
    assert len(calls) == 2


def test_equivalence_detects_role_drift_and_never_credits_cache_as_speedup():
    from benchmarks.compare_runs import compare

    old = dict(
        input_sha256="hash",
        track=1,
        background=None,
        voice_mode="anadil_plus",
        speaker_request=0,
        status="completed",
        turns=[dict(speaker=1)],
        elapsed=500,
    )
    new = dict(old, turns=[dict(speaker=2)], elapsed=2, cache_hit="complete")
    assert compare(old, new)["changes"] == {"speaker": [1]}
    assert "saved_seconds" not in compare(old, new)
    with pytest.raises(ValueError):
        compare(old, dict(new, track=2))


def test_job_times_are_local_and_record_failed_attempts(monkeypatch):
    clock = iter([1, 1.5, 2, 2.25, 4, 6])
    monkeypatch.setattr("model_time.perf_counter", lambda: next(clock))
    a, b = {}, {}
    with collect(a):
        net = observe_session(SimpleNamespace(run=lambda: 5, label="ok"), "seed")
        assert net.run() == 5 and net.label == "ok"
        with pytest.raises(ValueError), measure("seed.run"):
            raise ValueError()
        with collect(b):
            with measure("seed.run"):
                pass
    with measure("seed.run"):
        pass
    assert a["model_times"]["seed.run"] == {"calls": 2, "seconds": 0.75}
    assert b["model_times"]["seed.run"] == {"calls": 1, "seconds": 2}


def test_whisper_timer_includes_lazy_segments():
    produced = []

    def segments():
        produced.append(1)
        yield "speech"

    report = {}
    with collect(report):
        model = MeasuredASR(SimpleNamespace(transcribe=lambda: (segments(), 10)))
        result = model.transcribe()
        assert produced and result == (["speech"], 10)
        assert report["model_times"]["whisper.ru"]["calls"] == 1


def test_seed_content_only_reused_for_exact_signal():
    engine = SeedVoice.__new__(SeedVoice)
    engine.features = {}
    engine.feature_hits = 0
    calls = []

    def content(wave, frames):
        calls.append(frames)
        return np.ones((1, frames, 4), dtype="f")

    engine._content = content
    wave = np.ones(8000, dtype="f")
    first = engine.encoded(wave, 30)
    assert engine.encoded(wave.copy(), 30) is first
    wave[200] = 0
    assert engine.encoded(wave, 30) is not first
    assert engine.encoded(wave, 29) is not first
    assert calls == [30, 30, 29] and engine.feature_hits == 1


def test_cpu_seed_resume_does_not_reload(monkeypatch):
    engine = SeedVoice.__new__(SeedVoice)
    engine.nets = {}
    monkeypatch.delenv("TATARDUB_SEED_DML", raising=False)
    calls = []
    monkeypatch.setattr("seed_voice.graph", lambda name: calls.append(name) or object())
    engine.resume()
    engine.resume()
    assert calls == ["estimator", "vocoder"]


def test_batch_preserves_index_role_seed_and_skips_split(monkeypatch):
    assert list(batches([7, 3, 7, None, 7, 3, 9])) == [[0, 2], [1, 5]]
    model = SimpleNamespace(device="cuda+cpu", model=SimpleNamespace(text_tokenizer=list))
    prompts = {i: dict(ref_audio_feat=[i]) for i in [1, 2]}
    turns = [dict(speaker=i) for i in [1, 1, 2]]
    trials = [dict(tt="ab"), dict(tt="cd", pause_after="c"), dict(tt="ef")]
    report = {}
    monkeypatch.delenv("TATARDUB_ANADIL_BATCH", raising=False)
    assert generate_pairs(model, trials, prompts, turns, report) == {}
    monkeypatch.setenv("TATARDUB_ANADIL_BATCH", "2")
    monkeypatch.setattr("anadil_batch.paired", lambda model, rows: rows)
    assert generate_pairs(model, trials, prompts, turns, report) == {
        0: ("ab", prompts[1], 1729),
        2: ("ef", prompts[2], 1749),
    }
    assert report["paired_turns"] == 2

    def fail(model, rows):
        raise RuntimeError("oom")

    monkeypatch.setattr("anadil_batch.paired", fail)
    assert generate_pairs(model, trials, prompts, turns, report) == {}
    assert report["batch_fallback"] == "RuntimeError"


def test_stopping_is_per_row_and_hook_removed_after_failure():
    import torch

    model = SimpleNamespace(stop_head=torch.nn.Identity())
    logits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(RuntimeError), row_stops(model, 2, torch, 0) as lengths:
        assert model.stop_head(logits).argmax(-1)[0].item() == 0
        assert model.stop_head(logits).argmax(-1)[0].item() == 0
        assert lengths == [2, None]
        assert model.stop_head(logits.flip(0)).argmax(-1)[0].item() == 1
        assert lengths == [2, 3]
        raise RuntimeError()
    assert model.stop_head(logits) is logits


@pytest.mark.parametrize("background", [None, 2])
def test_audio_inference_never_opens_video_twice_for_same_format(tmp_path, monkeypatch, background):
    import worker
    import dub_gpu

    path = tmp_path / "input"
    path.write_bytes(b"test")
    monkeypatch.setattr(worker, "MODELS", {})
    monkeypatch.setattr(
        worker,
        "inspect_clip",
        lambda _: dict(tracks=[dict(index=1), dict(index=2)], duration=1, size=4),
    )
    monkeypatch.setattr(dub_gpu, "preload_translation", lambda *a: None)
    decodes = {}

    def decode(path, index, duration, channels=1, rate=worker.RATE):
        key = (index, channels, rate)
        assert key not in decodes
        decodes[key] = np.ones((rate, 2) if channels == 2 else rate, dtype="f")
        return decodes[key]

    monkeypatch.setattr(worker, "decode", decode)
    monkeypatch.setattr(worker, "isolate", lambda stereo, *a: (stereo.mean(axis=1), stereo * 0.1))

    def render(mix, stereo, folder, info, report, original, bed, stage, source16, *args):
        assert mix is decodes[(1, 1, worker.RATE)]
        if background is None:
            assert stereo is decodes[(1, 2, worker.MIX_RATE)]
        else:
            assert stereo is None and original is mix
        assert len(source16) == 16000
        report["turns"] = [{}]
        return [mix]

    monkeypatch.setattr(worker, "render_audio", render)
    monkeypatch.setattr(
        worker, "assemble", lambda folder, *a: (folder / "dub.mp4").write_bytes(b"ok")
    )
    assert (
        worker.run(path, tmp_path, 1, background, 0, True, True, voice_mode="anadil_plus")["status"]
        == "completed"
    )
    assert len(decodes) == (2 if background is None else 3)
