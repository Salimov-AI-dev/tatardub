import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from direct_study import first_reference, prepare
from direct_tts import CODEBOOKS, MASK, reveal, reveal_counts
from listening import build
from voices import RATE


def test_prompt_replays_same_order_and_rejects_target_and_other_speakers():
    wave = np.repeat([0.03, -0.02, 0.02, -0.04], RATE)
    script = [
        dict(speaker=1 if i < 3 else 2, start=i, end=i + 1, tt="Сәлам", ru=str(i)) for i in range(4)
    ]
    row = {**script[2], "index": 2}
    role = dict(speaker=1, reference_turns=[1, 0], seconds=2.0)
    baseline = dict(turns=[row], roles=[role])
    audio, transcript = prepare(wave, script, baseline)[1]
    assert transcript == "1 0" and max(audio[:RATE]) < 0 < min(audio[RATE:])
    variant = first_reference(baseline, script, 1)
    first, single_text = prepare(wave, script, variant)[1]
    assert single_text == "1" and np.array_equal(first, audio[:RATE])
    assert baseline["roles"][0]["reference_turns"] == [1, 0]
    with pytest.raises(ValueError):
        first_reference(baseline, script, 2)
    for wrong in [[1, 2], [1, 3], [0, 0], [-1, 1]]:
        role["reference_turns"] = wrong
        with pytest.raises(ValueError):
            prepare(wave, script, baseline)


@pytest.mark.parametrize("frames,steps", [(1, 64), (42, 32), (95, 16)])
def test_decoding_preserves_existing_choices_and_never_emits_mask(frames, steps):
    x = np.full((CODEBOOKS, frames), MASK)
    rng = np.random.default_rng(42)
    scores = np.zeros((*x.shape, MASK + 1), dtype=np.float32)
    scores[..., MASK] = 100
    for i, count in enumerate(reveal_counts(frames, steps)):
        if count:
            already = x != MASK
            last = x.copy()
            scores[..., i] = 3 + i
            reveal(x, scores, count, rng)
            assert np.array_equal(x[already], last[already])
            assert (x == i).sum() == count
    assert (x != MASK).all()


def test_duel_balances_order_hides_key_and_rejects_mismatched_trials(tmp_path: Path):
    trial = {"index": 0, "speaker": 1, "start": 1, "end": 2, "tt": "Исәнме", "spoken_tt": "исәнме"}
    data = {
        "turns": [{**trial, "index": i} for i in range(7)],
        "roles": [{"speaker": 1, "reference_turns": [9]}],
    }
    audio = 0.1 * np.sin(np.arange(RATE) * 0.2)
    for mode in ("classic", "seed", "direct", "profile"):
        folder = tmp_path / mode
        folder.mkdir()
        (folder / "study.json").write_text(json.dumps(data), encoding="utf-8")
        for i in range(7):
            sf.write(folder / f"{i:02d}.wav", audio, RATE)
            if mode == "classic":
                sf.write(folder / f"{i:02d}-original.wav", audio, RATE)
    dest = tmp_path / "duel"
    build([tmp_path], dest, 23, duel=True)
    cases = json.loads((dest / "key.json").read_text())["cases"]
    assert [c["turn"] for c in cases] == list(range(7))
    assert all(set(c["order"]) == {"direct", "seed"} for c in cases)
    assert sum(c["order"][0] == "direct" for c in cases) in (3, 4)
    html = (dest / "listen.html").read_text(encoding="utf-8")
    assert "direct" not in html and "seed" not in html
    build([tmp_path], tmp_path / "classic_blind", 23)
    data["turns"][0]["spoken_tt"] = "башка"
    (tmp_path / "direct/study.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="текст"):
        build([tmp_path], tmp_path / "mismatch", 12, duel=True)
    data["turns"][0]["spoken_tt"] = trial["spoken_tt"]
    data["roles"][0]["reference_turns"] = [8]
    (tmp_path / "direct/study.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="образцы"):
        build([tmp_path], tmp_path / "mismatch", 12, duel=True)
