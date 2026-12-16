"""Run against the loopback server with the synthetic clip. Delete only this test job."""

import hashlib
import pathlib
import time

import httpx

origin = "http://127.0.0.1:8765"
src = pathlib.Path(__file__).resolve().parents[1] / "results/lighthouse/source.mp4"
with httpx.Client(
    base_url=origin, headers={"X-TatarDub": "local", "Origin": origin}, timeout=35, trust_env=False
) as c:
    print("config", c.get("/api/config").json(), flush=True)
    with src.open("rb") as stream:
        r = c.post("/api/clips", content=stream)
    r.raise_for_status()
    meta = r.json()
    print("uploaded", meta["duration"], len(meta["tracks"]), flush=True)
    url = "/api/clips/" + meta["id"]
    assert httpx.get(origin + url, trust_env=False).status_code == 404
    opts = {"track": 1, "background": 2, "speakers": 0, "consent": False}
    assert c.post(url + "/start", json=opts).status_code == 403
    opts["consent"] = True
    assert c.post(url + "/start", json=opts).status_code == 200
    assert c.post(url + "/start", json=opts).status_code == 409
    stage = ""
    for i in range(220):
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
    assert len(d["voices"]) == 2 and all(t["voice_model"] == "OpenVoice V2" for t in d["turns"])
    assert c.get(url + "/file/dub.mp4", headers={"Range": "bytes=0-2047"}).status_code == 206
    for name in ["dub.mp4", "dub.wav", "subtitles.srt", "progress.json"]:
        data = c.get(url + "/file/" + name)
        data.raise_for_status()
        print(name, len(data.content), hashlib.sha256(data.content).hexdigest()[:10])
    print("seconds", d["elapsed"], flush=True)
    assert c.delete(url).status_code == 200
    assert c.get(url).status_code == 404
    print("E2E ok")
