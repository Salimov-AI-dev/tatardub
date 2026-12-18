import asyncio
import os
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from media_ops import fit, timestamp
from voices import cluster, fbank, reference_audio, spectrogram
from worker import group_words, run


@pytest.mark.parametrize("consent,research", [(False, False), (False, True), (True, False)])
def test_no_processing_without_explicit_consent(consent, research, tmp_path):
    with pytest.raises(ValueError, match="прав"):
        run(tmp_path / "input", tmp_path, None, None, 0, consent, research)
    assert not list(tmp_path.iterdir())


def test_two_voices_are_clustered_without_using_turn_order():
    a, b = np.eye(2)
    for count in (0, 2):
        assert cluster([a, b, b, a, b, a], count) == [1, 2, 2, 1, 2, 1]
    with pytest.raises(ValueError):
        cluster([a], 2)


def test_speaker_and_conversion_input_domains():
    x = np.random.default_rng(42).standard_normal(16000).astype("float32")
    f = fbank(x)
    assert f.shape == (98, 80) and np.abs(f.mean(0)).max() < 1e-5
    assert spectrogram(x).shape == (62, 513)
    with pytest.raises(ValueError):
        spectrogram(np.zeros(50))
    assert len(reference_audio([x] * 20)) == 12 * 22050


def test_sentence_breaks_and_gaps_do_not_merge_adjacent_speakers():
    words = [(0, 0.6, "Я"), (0.62, 1.0, " тут."), (1.05, 2.1, " Слышишь?"), (3, 3.8, "Да.")]
    lines = group_words(words, 4)
    assert [t["ru"] for t in lines] == ["Я тут.", "Слышишь?", "Да."]
    with pytest.raises(ValueError):
        group_words([], 4)


def test_short_audio_is_never_retimed_and_long_audio_is_never_cut():
    wave = np.ones(5000, dtype="float32")
    out, speed = fit(wave, 6000)
    assert out is wave and speed == 1
    with pytest.raises(ValueError):
        fit(wave, 1000)
    assert timestamp(59.9998) == "00:01:00,000"


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(server, "LOCK", asyncio.Lock())
    monkeypatch.setattr(server, "inspect_clip", lambda path: {"tracks": [{"index": 1}]})
    with TestClient(
        server.app, base_url="http://127.0.0.1:8765", headers={"X-TatarDub": "local"}
    ) as c:
        c.get("/api/config")
        yield c


def test_local_upload_belongs_to_one_session_and_requires_permission(client):
    key = client.post("/api/clips", content=b"test").json()["id"]
    url = "/api/clips/" + key
    assert client.get(url + "/file/input").content == b"test"
    assert client.get(url + "/file/owner").status_code == 404
    options = {"track": 1, "speakers": 0, "consent": False}
    assert client.post(url + "/start", json=options).status_code == 403
    assert (
        client.post(url + "/start", json={**options, "consent": True, "background": 1}).status_code
        == 422
    )
    client.cookies.clear()
    assert client.get(url).status_code == 404
    assert client.get(url + "/file/input").status_code == 404
    assert client.delete(url).status_code == 404


def test_history_is_limited_to_completed_jobs_of_this_session(client):
    key = client.post("/api/clips", content=b"test").json()["id"]
    out = server.JOBS / key / "output"
    out.mkdir()
    assert client.get("/api/history").json() == []
    (out / "dub.mp4").write_bytes(b"video")
    (out / "progress.json").write_text('{"status":"completed","duration":12,"voice_mode":"anadil"}')
    (row,) = client.get("/api/history").json()
    assert row["id"] == key and row["voice_mode"] == "anadil"
    client.cookies.clear()
    assert client.get("/api/history").json() == []


def test_external_origin_and_host_rejected(client):
    for header in [{"host": "example.invalid"}, {"origin": "https://example.invalid"}]:
        assert client.get("/api/config", headers=header).status_code == 403


def test_large_upload_is_cleaned_and_owner_can_delete(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_BYTES", 4)
    assert client.post("/api/clips", content=b"12345").status_code == 413
    assert not list(server.JOBS.iterdir())
    key = client.post("/api/clips", content=b"1234").json()["id"]
    assert client.delete("/api/clips/" + key).status_code == 200
    assert not list(server.JOBS.iterdir())


def test_only_expired_job_directories_are_cleaned(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "JOBS", tmp_path)
    for name in ("b" * 32, "a" * 32, "other"):
        path = tmp_path / name
        path.mkdir()
        if name != "a" * 32:
            stamp = time.time() - server.EXPIRES - 1
            os.utime(path, (stamp, stamp))
    server.clean()
    assert {p.name for p in Path(tmp_path).iterdir()} == {"a" * 32, "other"}


def test_locked_worker_log_is_retried(client, monkeypatch):
    key = client.post("/api/clips", content=b"1234").json()["id"]
    remove = server.shutil.rmtree
    calls = []

    def transient(path):
        calls.append(path)
        if len(calls) == 1:
            raise PermissionError("worker.log")
        return remove(path)

    monkeypatch.setattr(server.shutil, "rmtree", transient)
    assert client.delete("/api/clips/" + key).status_code == 200
    assert len(calls) == 2 and not list(server.JOBS.iterdir())
