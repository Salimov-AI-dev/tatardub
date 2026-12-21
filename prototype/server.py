"""Loopback-only local study. One render at a time, short uploads, no third-party service."""

import argparse
import asyncio
import contextlib
import hashlib
import json
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from media_ops import MAX_BYTES, inspect_clip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOBS = ROOT / "work" / "local"
SAMPLE = ROOT / "results" / "lighthouse" / "source.mp4"
HOSTS = {"127.0.0.1:8765", "localhost:8765"}
EXPIRES = 48 * 3600
LOCK = asyncio.Lock()
TASKS = {}


def clean() -> None:
    for path in JOBS.iterdir():
        if not re.fullmatch("[0-9a-f]{32}", path.name) or path.name in TASKS or path.is_symlink():
            continue
        if path.is_dir() and time.time() - path.stat().st_mtime > EXPIRES:
            shutil.rmtree(path, ignore_errors=True)


@contextlib.asynccontextmanager
async def lifespan(app):
    JOBS.mkdir(parents=True, exist_ok=True)

    async def janitor():
        while True:
            await asyncio.to_thread(clean)
            await asyncio.sleep(600)

    task = asyncio.create_task(janitor())
    yield
    task.cancel()
    for job in list(TASKS.values()):
        job.cancel()
    await asyncio.gather(task, *list(TASKS.values()), return_exceptions=True)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local(request: Request, call_next):
    host = request.headers.get("host")
    if host not in HOSTS or request.headers.get("origin") not in (None, "http://" + host):
        return JSONResponse({"detail": "Только локальный доступ."}, 403)
    if request.method not in ("GET", "HEAD") and request.headers.get("x-tatardub") != "local":
        return JSONResponse({"detail": "Откройте интерфейс прототипа."}, 403)
    token = request.cookies.get("td_owner", "")
    if not re.fullmatch("[0-9a-f]{64}", token):
        token = secrets.token_hex(32)
    request.state.owner = hashlib.sha256(token.encode()).hexdigest()
    response = await call_next(request)
    response.headers.update(
        {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        }
    )
    if request.url.path in ("/", "/api/config"):
        response.set_cookie("td_owner", token, httponly=True, samesite="strict", max_age=EXPIRES)
    return response


def owned(request: Request, key: str) -> Path:
    if re.fullmatch("[0-9a-f]{32}", key):
        folder = JOBS / key
        owner = folder / "owner"
        if owner.is_file() and secrets.compare_digest(owner.read_text(), request.state.owner):
            return folder
    raise HTTPException(404, "Задача не найдена или срок хранения истёк.")


def voice_modes() -> list[str]:
    from fetch_trial import STAGES, local_path
    from fetch_seed import ROOT as seed, FILES

    modes = ["classic", "profile"]

    def installed(group):
        return all(
            local_path(a).is_file() and local_path(a).stat().st_size == a["size"]
            for a in STAGES[group]
        )

    if (
        installed("translation")
        and (ROOT.parent / "tatardub-lab/.cache/tools/llama-b12977/llama-server.exe").is_file()
    ):
        from fetch_voxtream import ready

        if ready():
            modes.append("voxtream")
        if installed("voice") and (ROOT / ".cache/dub/voxcpm-runtime/voxcpm").is_dir():
            modes.append("anadil")
        if all((seed / name).is_file() for name in FILES):
            modes.append("seed")
            if "anadil" in modes:
                modes.insert(0, "anadil_plus")
    return modes


@app.get("/api/model-progress")
def model_progress():
    from fetch_express import progress

    return JSONResponse(progress(), headers={"Cache-Control": "no-store"})


@app.get("/api/config")
def config():
    from fetch_express import ready, tracked_models

    return {
        "pending_models": [name for name in tracked_models() if not ready(name)],
        "sample": SAMPLE.is_file(),
        "busy": LOCK.locked(),
        "voice_modes": voice_modes(),
    }


@app.post("/api/clips")
async def upload(request: Request, sample: bool = False):
    if LOCK.locked():
        raise HTTPException(409, "Уже идёт обработка. Дождитесь окончания.")
    if not request.cookies.get("td_owner"):
        raise HTTPException(403, "Обновите страницу для начала сеанса.")
    async with LOCK:
        if shutil.disk_usage(JOBS).free < 2_000_000_000 or sum(1 for _ in JOBS.iterdir()) >= 12:
            raise HTTPException(409, "Недостаточно места. Удалите прежние задачи.")
        key = secrets.token_hex(16)
        folder = JOBS / key
        folder.mkdir()
        path = folder / "input"
        try:
            (folder / "owner").write_text(request.state.owner)
            if sample:
                await asyncio.to_thread(shutil.copyfile, SAMPLE, path)
            else:
                async with asyncio.timeout(240):
                    with path.open("xb") as target:
                        async for block in request.stream():
                            if target.tell() + len(block) > MAX_BYTES:
                                raise HTTPException(413, "Файл больше 400 МБ.")
                            target.write(block)
            info = await asyncio.to_thread(inspect_clip, path)
            meta = {"id": key, "sample": sample, **info}
            (folder / "metadata.json").write_text(json.dumps(meta))
            return meta
        except BaseException as e:
            shutil.rmtree(folder, ignore_errors=True)
            if isinstance(e, (ValueError, OSError, subprocess.SubprocessError, KeyError)):
                raise HTTPException(
                    422, "Проверьте видео. Нужен файл до 2 минут с аудиодорожкой, максимум 4K."
                ) from e
            raise


class Options(BaseModel):
    track: int = Field(ge=0, le=255)
    background: int | None = Field(default=None, ge=0, le=255)
    speakers: int = Field(ge=0, le=6)
    consent: bool = Field(strict=True)
    voice_mode: Literal["classic", "profile", "anadil", "anadil_plus", "seed", "voxtream"] = (
        "classic"
    )


async def execute(folder: Path, opts: Options):
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(HERE / "worker.py"),
        str(folder / "input"),
        "--out",
        str(folder / "output"),
        "--track",
        str(opts.track),
        "--speakers",
        str(opts.speakers),
        "--voice-mode",
        opts.voice_mode,
        "--voice-consent",
        "--private-research",
    ]
    if opts.background is not None:
        args += ["--background", str(opts.background)]
    proc = None
    try:
        with (folder / "worker.log").open("wb") as stream:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            await asyncio.wait_for(
                proc.wait(),
                timeout=10800
                if opts.voice_mode in {"anadil", "anadil_plus", "seed", "voxtream"}
                else 1800,
            )
    finally:
        if proc is not None and proc.returncode is None:
            import psutil

            with contextlib.suppress(psutil.NoSuchProcess):
                for child in psutil.Process(proc.pid).children(recursive=True):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.terminate()
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            await proc.wait()
        TASKS.pop(folder.name, None)
        LOCK.release()


@app.post("/api/clips/{key}/start")
async def start(request: Request, key: str, opts: Options):
    folder = owned(request, key)
    if not opts.consent:
        raise HTTPException(403, "Подтвердите разрешение на перенос голосов.")
    if opts.voice_mode not in voice_modes():
        raise HTTPException(422, "Модели выбранного режима не установлены.")
    meta = json.loads((folder / "metadata.json").read_text())
    tracks = {t["index"] for t in meta["tracks"]}
    if opts.track not in tracks or (
        opts.background is not None
        and (opts.background not in tracks or opts.background == opts.track)
    ):
        raise HTTPException(422, "Проверьте выбор дорожек.")
    if LOCK.locked() or (folder / "output").exists():
        raise HTTPException(409, "Задача уже запущена или обработчик занят.")
    (folder / "settings.json").write_text(opts.model_dump_json())
    await LOCK.acquire()
    TASKS[key] = asyncio.create_task(execute(folder, opts))
    return {"status": "queued"}


@app.get("/api/clips/{key}")
async def state(request: Request, key: str):
    folder = owned(request, key)
    meta = json.loads((folder / "metadata.json").read_text())
    path = folder / "output" / "progress.json"
    result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if (
        key not in TASKS
        and (folder / "settings.json").exists()
        and result.get("status") not in ("failed", "completed")
    ):
        result.update(status="failed", message="Обработка прервана. Загрузите отрывок заново.")
    return {"meta": meta, "status": "queued" if key in TASKS else "uploaded", **result}


@app.get("/api/history")
def history(request: Request):
    results = []
    for folder in JOBS.iterdir():
        if folder.is_symlink() or not folder.is_dir():
            continue
        try:
            owned(request, folder.name)
            created = folder.stat().st_mtime
            if time.time() - created >= EXPIRES:
                continue
            output = folder / "output"
            if not (output / "dub.mp4").is_file():
                continue
            report = json.loads((output / "progress.json").read_text(encoding="utf-8"))
            if report.get("status") == "completed":
                results.append(
                    dict(
                        id=folder.name,
                        created=created,
                        duration=report["duration"],
                        voice_mode=report.get("voice_mode", "classic"),
                    )
                )
        except (HTTPException, OSError, KeyError, ValueError):
            continue
    return sorted(results, key=lambda t: t["created"], reverse=True)


@app.get("/api/clips/{key}/file/{name}")
async def file(request: Request, key: str, name: str):
    folder = owned(request, key)
    if name not in ("dub.mp4", "dub.wav", "subtitles.srt", "progress.json", "input"):
        raise HTTPException(404)
    if name == "input":
        return FileResponse(folder / "input", media_type="video/mp4")
    path = folder / "output" / name
    if not (folder / "output" / "dub.mp4").is_file() or not path.is_file():
        raise HTTPException(404)
    return FileResponse(
        path,
        filename=name,
        content_disposition_type="inline" if name == "dub.mp4" else "attachment",
    )


@app.delete("/api/clips/{key}")
async def delete(request: Request, key: str):
    folder = owned(request, key)
    if key in TASKS:
        TASKS[key].cancel()
        await asyncio.gather(TASKS[key], return_exceptions=True)
    # Windows may retain the inherited worker.log handle briefly after exit.
    for delay in (0, 0.1, 0.3, 0.7, 1.5):
        if delay:
            await asyncio.sleep(delay)
        try:
            shutil.rmtree(folder)
            return {"deleted": True}
        except FileNotFoundError:
            if not folder.exists():
                return {"deleted": True}
        except PermissionError:
            continue
    raise HTTPException(409, "Файлы ещё заняты. Повторите удаление позже.")


app.mount("/", StaticFiles(directory=HERE / "ui" / "dist", html=True, check_dir=False))

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preview", action="store_true", help="Isolated listening trial on port 8766"
    )
    preview = parser.parse_args().preview
    port = 8766 if preview else 8765
    if preview:
        JOBS = ROOT / "work" / "preview"
        HOSTS = {f"127.0.0.1:{port}", f"localhost:{port}"}
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False)
