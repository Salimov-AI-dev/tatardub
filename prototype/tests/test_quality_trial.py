import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from tatardub_lab.benchmark import atomic_json

import fetch_trial
import quality_review
import quality_set
from reference_review import show_references
from anadil_trial import synthesize
from check_quality import match
from quality_review import aligned, dashboard, publish, wav
from quality_set import check_folder, first_pause, read
from voices import RATE


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_set, "PUBLIC", tmp_path)
    monkeypatch.setattr(quality_review, "PUBLIC", tmp_path)
    return tmp_path


def test_upload_requires_exact_directory_current_consent_and_ttl(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_set, "ROOT", tmp_path)
    job = tmp_path / "work/local/123"
    folder = job / "output/quality"
    folder.mkdir(parents=True)
    atomic_json(job / "settings.json", {"consent": False})
    with pytest.raises(ValueError):
        check_folder(folder)
    atomic_json(job / "settings.json", {"consent": True})
    check_folder(folder)
    for bad in (folder.parent, folder / "..", job / "quality", Path(".")):
        with pytest.raises(ValueError):
            check_folder(bad)
    old = time.time() - 48 * 3600 - 1
    os.utime(job, (old, old))
    with pytest.raises(ValueError):
        check_folder(folder)


def test_pause_ignores_outer_silence():
    hop = round(RATE * 0.01)
    audio = np.repeat([0.0, 0.2, 0.0, 0.3, 0.0], np.array([17, 40, 28, 21, 30]) * hop)
    assert first_pause(audio) == round(28 * hop / RATE, 3)
    with pytest.raises(ValueError):
        first_pause(np.ones(RATE))


def test_role_match_excludes_other_lines_of_same_role():
    v = np.array([1.0, 0.0])
    originals = {"a": np.array([0.6, 0.8]), "b": v, "c": np.array([0.8, 0.6])}
    assert match(v, "a", {"a": 1, "b": 1, "c": 2}, originals) == {"target": 0.6, "other": 0.8}
    assert match(v, "a", dict.fromkeys(originals, 1), originals)["other"] is None


def test_reference_page_excludes_target_from_voice_and_escapes_text(study):
    source = 0.03 * np.sin(0.2 * np.arange(RATE))
    sf.write(study / "ru.wav", source, RATE)
    inputs = {
        "trials": [
            dict(speaker=1, index=2, original="ru.wav", start=7.51, ru="<script>"),
            dict(speaker=1, original="ru.wav"),
        ]
    }
    show_references(study, inputs, {1: source})
    page = (study / "references.html").read_text(encoding="utf-8")
    assert page.count("<audio") == 2 and "&lt;script&gt;" in page and "00:07" in page
    assert "https://" not in page


def test_stem_rejects_replaced_upload_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(quality_set, "ROOT", tmp_path)
    job = tmp_path / "work/local/123"
    folder = job / "output/quality"
    folder.mkdir(parents=True)
    atomic_json(job / "settings.json", {"consent": True})
    (job / "input").write_bytes(b"other file")
    with pytest.raises(ValueError, match="changed"):
        quality_set.prepare_speech(folder, dict(consent=True, input_sha256="0" * 64))
    assert not (folder / "speech.wav").exists()


@pytest.mark.parametrize("padding", [0, 10, round(0.09 * RATE)])
def test_synthesis_keeps_both_phrases_and_exact_inner_pause(padding):
    calls = []

    class Model:
        def speak(self, text, ref, seed):
            calls.append((text, ref, seed))
            return np.pad(np.ones(1000, dtype="f"), padding)

    t = {"tt": "Әйе! Мин монда!", "pause_after": "Әйе!", "pause_s": 0.279}
    out = synthesize(Model(), {"speaker": 1}, t, 42, True)
    assert calls == [("Әйе!", {"speaker": 1}, 42), ("Мин монда!", {"speaker": 1}, 43)]
    assert np.count_nonzero(out) == 2000
    active = np.flatnonzero(out)
    assert active[1000] - active[999] - 1 == round(RATE * 0.279)
    with pytest.raises(ValueError):
        synthesize(Model(), {}, dict(t, pause_after="Юк!"), 42, True)


def test_resume_counts_only_complete_distinct_in_bounds_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_trial, "BLOCK", 4)
    path = tmp_path / "weight"
    part, log = fetch_trial.partials(path)
    part.write_bytes(b"abcdefg")
    log.write_text("0\n0\n4\n-1\n5\n12\n8\nbad\n", encoding="ascii")
    assert fetch_trial.completed(path, 10) == {0}
    part.write_bytes(b"0123456789")
    assert fetch_trial.completed(path, 10) == {0, 4, 8}


def test_fetch_reuses_blocks_and_commits_after_verification(tmp_path, monkeypatch):
    import hashlib

    data = b"0123456789"
    asset = {
        "file": "weights",
        "repo": "example/test",
        "size": 10,
        "rev": "fixed",
        "digest": hashlib.sha256(data).hexdigest(),
    }
    monkeypatch.setattr(fetch_trial, "CACHE", tmp_path)
    monkeypatch.setattr(fetch_trial, "BLOCK", 4)
    path = fetch_trial.local_path(asset)
    path.parent.mkdir()
    part, log = fetch_trial.partials(path)
    part.write_bytes(data[:4])
    log.write_text("0\n")
    calls = []

    def get(url, size, begin, end):
        calls.append((begin, end))
        return data[begin : end + 1]

    monkeypatch.setattr(fetch_trial, "get", get)
    fetch_trial.download(asset)
    fetch_trial.download(asset)
    assert path.read_bytes() == data and not part.exists() and not log.exists()
    assert sorted(calls) == [(4, 7), (8, 9)]
    with pytest.raises(ValueError, match="Digest"):
        fetch_trial.download(dict(asset, digest="0" * 64))


def test_translation_review_escapes_text_hides_keys_and_balances_scenes(study):
    rows = [dict(id=str(i), ru="Стой!", context="Сцена", role="A", scene=i // 2) for i in range(8)]
    atomic_json(study / "inputs.json", {"translations": rows, "trials": [{"id": "test"}]})
    for mode in ("nllb", "hy"):
        result = {r["id"]: {"source": r["ru"], "text": "Тукта! </script>"} for r in rows}
        atomic_json(study / f"{mode}.json", {"rows": result})
    publish(study, "translation", 23)
    page = (study / "translation.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 1 and "nllb" not in page and "__DATA__" not in page
    key = read(study / "translation-key.json")["cases"]
    assert len(key) == 4 and sum(t["order"][0] == "hy" for t in key) == 2
    assert key[0]["lines"] == ["0", "1"]
    dashboard(study, {}, running=True)
    index = (study / "index.html").read_text(encoding="utf-8")
    assert 'href="translation.html"' in index and 'href="voice.html"' not in index
    with pytest.raises(ValueError):
        aligned(study, rows[::-1], "hy")
    rows[0]["ru"] = "Да!"
    with pytest.raises(ValueError):
        aligned(study, rows, "hy")


def test_voice_review_compares_same_text_role_and_reference_and_separates_pause(study):
    trial = dict(
        id="line", speaker=2, tt="Әйе! Сәлам!", pause_after="Әйе!", pause_s=0.25, original="ru.wav"
    )
    atomic_json(study / "inputs.json", {"trials": [trial]})
    row = dict(speaker=2, tt=trial["tt"], reference_hash="sample")
    control = {"line": dict(row, wav="seed.wav")}
    direct = {
        "line": dict(row, wav="speech.wav"),
        "line-pause": dict(row, wav="split.wav", pause_s=0.25),
    }
    for i, name in enumerate(["ru", "seed", "speech", "split"]):
        sf.write(study / (name + ".wav"), 0.1 * np.sin(np.arange(RATE) * (0.02 + i * 0.01)), RATE)
    atomic_json(study / "anadil.json", {"rows": direct})
    atomic_json(study / "control.json", {"rows": control})
    publish(study, "voice", 44)
    page = (study / "voice.html").read_text(encoding="utf-8")
    assert "anadil" not in page and "seed.wav" not in page and "__DATA__" not in page
    key = read(study / "voice-key.json")["cases"]
    assert [set(t["order"]) for t in key] == [{"seed", "anadil"}, {"anadil", "anadil-pause"}]
    for field, new in [("tt", "Юк!"), ("speaker", 1), ("reference_hash", "other")]:
        atomic_json(study / "control.json", {"rows": {"line": {**control["line"], field: new}}})
        with pytest.raises(ValueError):
            publish(study, "voice", 44)
    sf.write(study / "silence.wav", np.zeros(RATE), RATE)
    for name in ("silence.wav", "../speech.wav", "report.json"):
        with pytest.raises(ValueError):
            wav(study, name)
