"""Run against the loopback server with the synthetic clip. Delete only this test job."""

import argparse
import hashlib
import io
import pathlib
import tempfile
import time

import httpx
import numpy as np
import soundfile as sf

from media_ops import decode, invoke

parser = argparse.ArgumentParser()
parser.add_argument("--mixed", action="store_true")
parser.add_argument("--profile", action="store_true")
parser.add_argument("--preview", action="store_true")
args = parser.parse_args()

origin = "http://127.0.0.1:8766" if args.preview else "http://127.0.0.1:8765"
src = pathlib.Path(__file__).resolve().parents[1] / "results/lighthouse/source.mp4"
with httpx.Client(
    base_url=origin, headers={"X-TatarDub": "local", "Origin": origin}, timeout=35, trust_env=False
) as c:
    print("config", c.get("/api/config").json(), flush=True)
    with tempfile.TemporaryDirectory(dir=src.parent) as tmp:
        upload = src
        if args.mixed:
            # Strip the reference track before upload. Never feed ground truth to separation.
            upload = pathlib.Path(tmp) / "mixed.mp4"
            invoke(["-i", src, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", upload])
        with upload.open("rb") as stream:
            r = c.post("/api/clips", content=stream)
    r.raise_for_status()
    meta = r.json()
    print("uploaded", meta["duration"], len(meta["tracks"]), flush=True)
    url = "/api/clips/" + meta["id"]
    assert len(meta["tracks"]) == (1 if args.mixed else 2)
    assert httpx.get(origin + url, trust_env=False).status_code == 404
    opts = {"track": 1, "background": None if args.mixed else 2, "speakers": 0, "consent": False}
    if args.profile:
        opts["voice_mode"] = "profile"
    assert c.post(url + "/start", json=opts).status_code == 403
    opts["consent"] = True
    assert c.post(url + "/start", json=opts).status_code == 200
    assert c.post(url + "/start", json=opts).status_code == 409
    stage = ""
    for i in range(920):
        r = c.get(url)
        r.raise_for_status()
        d = r.json()
        if d.get("stage") != stage:
            stage = d.get("stage")
            print("stage", stage, d.get("progress"), flush=True)
        if d.get("status") in ("failed", "completed"):
            break
        time.sleep(2)
    assert d["status"] == "completed", d.get("message")
    assert d["voice_mode"] == ("profile" if args.profile else "classic")
    if args.profile:
        for voice in d["voices"]:
            assert len(voice["audition"]) == 2
            assert all(
                d["turns"][i]["speaker"] == voice["speaker"] for i in voice["reference_turns"]
            )
            assert {t["carrier"] for t in d["turns"] if t["speaker"] == voice["speaker"]} == {
                voice["carrier"]
            }
    assert d["background_mode"] == ("mdx-voc-ft" if args.mixed else "dedicated")
    assert len(d["turns"]) == 9
    assert len(d["voices"]) == 2 and all(t["voice_model"] == "OpenVoice V2" for t in d["turns"])
    assert c.get(url + "/file/dub.mp4", headers={"Range": "bytes=0-2047"}).status_code == 206
    for name in ["dub.mp4", "dub.wav", "subtitles.srt", "progress.json"]:
        data = c.get(url + "/file/" + name)
        data.raise_for_status()
        print(name, len(data.content), hashlib.sha256(data.content).hexdigest()[:10])
        if name == "dub.wav":
            y, rate = sf.read(io.BytesIO(data.content), always_2d=True)
            assert rate == 44100 and y.shape == (31 * rate, 2)
            music = decode(src, 2, 31, 2, rate=rate)
            keep = np.ones(len(y), dtype=bool)
            for turn in d["turns"]:
                keep[round(turn["start"] * rate) : round(turn["audio_end"] * rate)] = False
            corr = np.corrcoef(music[keep].ravel(), y[keep].ravel())[0, 1]
            print("background correlation between lines", corr, flush=True)
            assert corr > 0.65
    print("seconds", d["elapsed"], d["stages"], flush=True)
    for _ in range(30):
        if not c.get("/api/config").json()["busy"]:
            break
        time.sleep(0.5)
    deletion = c.delete(url)
    assert deletion.status_code == 200, deletion.status_code
    assert c.get(url).status_code == 404
    print("E2E ok")
