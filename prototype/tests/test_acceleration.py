import json
import os
import time
from types import SimpleNamespace
import numpy as np
import studio_cache as cache
from casting import Profile


def job(tmp_path, k, owner="a", key="model-a"):
    folder = tmp_path / (str(k) * 32) / "output"
    folder.mkdir(parents=True)
    (folder.parent / "owner").write_text(owner)
    return cache.JobCache(folder, key, owner)


def completed(src):
    for name in cache.EXPORTS[:-1]:
        (src.folder / name).write_bytes(b"test")
    (src.folder / "progress.json").write_text(
        json.dumps(dict(status="completed", elapsed=300, stages={"speech": 90}))
    )
    src.complete()


def test_replay_exact_only_no_cross_owner_or_stale(tmp_path):
    src = job(tmp_path, 1)
    completed(src)
    assert job(tmp_path, 2, "b").replay() is None
    assert job(tmp_path, 3, key="model-b").replay() is None
    dest = job(tmp_path, 4)
    restored = dest.replay()
    assert restored["cache_hit"] == "complete" and restored["stages"] == {}
    assert (dest.folder / "dub.mp4").read_bytes() == b"test"
    assert (src.folder / "dub.mp4").stat().st_ino != (dest.folder / "dub.mp4").stat().st_ino
    (src.folder / "dub.wav").write_bytes(b"corrupt")
    assert job(tmp_path, 5).replay() is None
    completed(src)
    expired = time.time() - cache.TTL - 1
    os.utime(src.folder.parent / "owner", (expired, expired))
    assert job(tmp_path, 6).replay() is None


def test_analysis_checkpoint_lossless_and_isolated(tmp_path):
    src = job(tmp_path, 1)
    wave = np.arange(128, dtype="f")
    stereo = np.stack((wave, wave), axis=1)
    report = dict(
        voices=[dict(speaker=2, reference_turns=[0], review=["short_sample"])],
        turns=[dict(ru="Пока!", tt="Сау бул!", speaker=2)],
    )
    src.save_analysis(report, wave, stereo, {2: Profile(wave, wave[:4], (0,), True)})
    dest = job(tmp_path, 2)
    assert dest.replay() is None
    restored, original, bed, roles = dest.analysis()
    assert restored["turns"] == report["turns"]
    assert np.array_equal(original, wave) and np.array_equal(bed, stereo)
    assert roles[2].indices == (0,) and roles[2].limited
    assert np.array_equal(roles[2].audio, wave)
    assert job(tmp_path, 3, "b").analysis() is None
    (src.folder / "analysis.npz").write_bytes(b"truncated")
    assert dest.analysis() is None


def test_checked_takes_resume_before_conversion_and_do_not_extend_expiry(tmp_path):
    src = job(tmp_path, 1)
    report = dict(
        voice_mode="anadil_plus",
        voices=[dict(speaker=1, reference_turns=[0], review=[])],
        turns=[dict(ru="Раз", tt="Бер", speaker=1)],
    )
    wave = np.arange(128, dtype="f")
    stereo = np.stack((wave, wave), axis=1)
    roles = {1: Profile(wave, wave[:2], (0,), False)}
    src.save_analysis(report, wave, stereo, roles, [wave * 2])
    dest = job(tmp_path, 2)
    restored, *_ = dest.analysis()
    assert restored["cache_hit"] == "takes" and np.array_equal(dest.takes[0], wave * 2)
    assert job(tmp_path, 3, "b").analysis() is None
    completed(dest)
    assert json.loads((dest.folder / "complete.json").read_text())["created"] == dest.created


def test_settings_and_revision_isolate_results(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path)
    monkeypatch.setattr(cache, "revision", lambda: "v1")
    src = job(tmp_path / "work/local", 1, "a" * 64)
    values = dict(
        input_sha256="hash",
        voice_mode="anadil_plus",
        speaker_request=0,
        track=1,
        background=None,
        experimental_holds=False,
    )

    def key(**updates):
        return cache.JobCache.open(src.folder, {**values, **updates}, "mdx").key

    old = key()
    for change in (
        dict(input_sha256="other"),
        dict(voice_mode="anadil"),
        dict(track=0),
        dict(background=2),
        dict(speaker_request=3),
    ):
        assert key(**change) != old
    monkeypatch.setattr(cache, "revision", lambda: "v2")
    assert key() != old


def test_reader_reuses_identical_audio_only_and_falls_back():
    from speech_review import TatarReader

    reader = TatarReader.__new__(TatarReader)
    reader.accelerated = True
    reader.cache = {}
    reader.report = {}
    calls = []

    def decode(wave):
        calls.append(len(wave))
        if reader.accelerated:
            raise RuntimeError("oom")
        return "Сәлам"

    reader.decode = decode
    reader.release = lambda: setattr(reader, "accelerated", False)
    wave = np.ones(100, dtype="f")
    assert reader.read(wave) == reader.read(wave.copy()) == "Сәлам"
    assert reader.read(wave * 2) == "Сәлам"
    assert calls == [100, 100, 100] and reader.report["review_device"] == "cpu"


def test_seed_gpu_runtime_fallback_keeps_same_steps_and_seed(monkeypatch):
    from seed_voice import SeedVoice

    engine = SeedVoice.__new__(SeedVoice)
    engine.dml = True
    engine.nets = {}
    monkeypatch.setenv("TATARDUB_SEED_DML", "1")
    monkeypatch.setattr("seed_voice.graph", lambda name: name)
    calls = []

    def convert(wave, ref, steps, seed):
        calls.append((ref, steps, seed))
        if engine.dml:
            raise RuntimeError("oom")
        return wave

    engine._convert = convert
    x = np.ones(16000, dtype="f")
    assert engine.convert(x, 7, steps=24, seed=12) is x
    assert calls == [(7, 24, 12)] * 2 and not engine.dml


def test_low_memory_skips_preload(monkeypatch, tmp_path):
    import dub_gpu

    monkeypatch.setattr("fetch_dialogue.installed", lambda: True)
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=5_000_000_000))
    assert dub_gpu.preload_translation(tmp_path, "anadil_plus") is None
