"""Restricted short-clip processing. No URL inputs, user-supplied FFmpeg options or shell."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub.media import parse_probe

from fetch import CACHE
from separation import MIX_RATE
from voices import RATE, resample

MAX_BYTES = 400 * 1024**2
MAX_DURATION = 120
FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
INPUT = ["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS]


def binary(name: str) -> str:
    local = CACHE / "ffmpeg" / (name + ".exe")
    if local.is_file():
        return str(local)
    if found := shutil.which(name):
        return found
    raise RuntimeError(f"Не найден {name}. Проверьте установку прототипа.")


def invoke(args: list, data: bytes | None = None, timeout: int = 150) -> bytes:
    cmd = [binary("ffmpeg"), "-v", "error", "-nostdin", "-y", "-max_alloc", "268435456", *args]
    return subprocess.run(
        cmd,
        input=data,
        capture_output=True,
        check=True,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def inspect_clip(path: Path) -> dict:
    size = path.stat().st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError("Размер файла должен быть от 1 байта до 400 МБ.")
    result = subprocess.run(
        [
            binary("ffprobe"),
            "-v",
            "error",
            "-max_alloc",
            "268435456",
            *INPUT,
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,channels,width,height:stream_tags=language",
            "-of",
            "json",
            path.resolve(),
        ],
        capture_output=True,
        check=True,
        timeout=25,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    data = json.loads(result.stdout)
    info = parse_probe(data, size, MAX_DURATION)
    video = next(t for t in data["streams"] if t["codec_type"] == "video")
    if (
        len(data["streams"]) > 32
        or not 1 <= video["width"] <= 3840
        or not 1 <= video["height"] <= 2160
        or any(t.channels > 8 for t in info.audio_tracks)
    ):
        raise ValueError("Слишком много потоков, каналов или размер кадра больше 3840 × 2160.")
    tracks = [
        {"index": t.index, "codec": t.codec, "language": t.language, "channels": t.channels}
        for t in info.audio_tracks
    ]
    return {
        "duration": info.duration_seconds,
        "size": size,
        "video": video["codec_name"],
        "tracks": tracks,
    }


def decode(
    path: Path, index: int, duration: float, channels: int = 1, *, rate: int = RATE
) -> np.ndarray:
    data = invoke(
        [
            *INPUT,
            "-threads",
            "2",
            "-i",
            path.resolve(),
            "-map",
            f"0:{index}",
            "-vn",
            "-af",
            "aresample=async=1:first_pts=0",
            "-t",
            str(duration),
            "-ac",
            str(channels),
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    samples = np.frombuffer(data, dtype="<f4").reshape(-1, channels)
    n = round(duration * rate)
    if len(samples) < rate // 2 or not np.isfinite(samples).all():
        raise ValueError("Аудиодорожка слишком короткая или повреждена.")
    wave = np.pad(samples[:n], ((0, max(0, n - len(samples))), (0, 0)))
    return wave[:, 0] if channels == 1 else wave


def fit(wave: np.ndarray, capacity: int) -> tuple[np.ndarray, float]:
    """Pitch-preserving duration adjustment. Never truncate the end of a word."""
    if capacity < RATE * 0.18:
        raise ValueError("Слишком тесные таймкоды для синхронизации.")
    if len(wave) <= capacity:
        return wave, 1.0
    ratio = len(wave) / capacity
    if ratio > 4:
        raise ValueError(
            "Реплика сильно длиннее доступного интервала. Нужен более короткий перевод."
        )
    for extra in [1.01, 1.07, 1.18]:
        factor = ratio * extra
        filters = []
        left = factor
        while left > 2:
            filters.append("atempo=2")
            left /= 2
        filters.append(f"atempo={left:.7f}")
        data = invoke(
            [
                "-f",
                "f32le",
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-i",
                "pipe:0",
                "-af",
                ",".join(filters),
                "-f",
                "f32le",
                "pipe:1",
            ],
            wave.astype("<f4").tobytes(),
        )
        fitted = np.frombuffer(data, dtype="<f4")
        if RATE * 0.08 < len(fitted) <= capacity:
            return fitted, factor
    raise ValueError("Не удалось уместить фразу без обрезки.")


def timestamp(seconds: float) -> str:
    whole, ms = divmod(round(seconds * 1000), 1000)
    minutes, sec = divmod(whole, 60)
    return f"{minutes // 60:02}:{minutes % 60:02}:{sec:02},{ms:03}"


def trim_padding(wave: np.ndarray) -> np.ndarray:
    """Keep quiet onsets and releases. Discard only excess silence at the edges."""
    active = np.flatnonzero(np.abs(wave) > np.max(np.abs(wave)) * 0.006)
    if not len(active):
        raise ValueError("Синтезатор вернул тишину.")
    return wave[max(0, active[0] - round(0.06 * RATE)) : active[-1] + 1 + round(0.09 * RATE)]


def capacity(turns: list[dict], i: int, duration: float) -> int:
    turn = turns[i]
    deadline = round(duration * RATE)
    for following in turns[i + 1 :]:
        if (
            turn.get("separated")
            and following.get("separated")
            and following["speaker"] != turn["speaker"]
            and following["start"] < turn["end"]
        ):
            continue
        deadline = round(following["start"] * RATE) - round(0.04 * RATE)
        break
    return min(deadline, round((turn["end"] + turn.get("tail_allowance", 0.65)) * RATE)) - round(
        turn["start"] * RATE
    )


def match_levels(speech: np.ndarray, bed: np.ndarray) -> tuple[np.ndarray, float]:
    """Match the original balance to the normalized Tatar dialogue, with bounded gain."""
    block = MIX_RATE // 10
    windows = speech[: len(speech) // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(windows**2, axis=1))
    level = float(np.percentile(rms, 90))
    peak_bed = float(np.percentile(np.abs(bed), 99.5))
    gain = min(12.0, 0.118 / max(0.003, level), 0.32 / max(0.003, peak_bed))
    return bed * gain, round(gain, 3)


def assemble(
    folder: Path,
    src: Path,
    info: dict,
    turns: list[dict],
    audio: list[np.ndarray],
    bed: np.ndarray | None,
) -> None:
    n = round(info["duration"] * RATE)
    tracks = {k: np.zeros(n, dtype="f") for k in sorted({t["speaker"] for t in turns})}
    active = np.zeros(n, dtype=np.int16)
    captions = []
    for i, (turn, wave) in enumerate(zip(turns, audio, strict=True)):
        start = round(turn["start"] * RATE)
        if len(wave) > capacity(turns, i, info["duration"]):
            raise ValueError("Реплика выходит за пределы интервала.")
        finish = start + len(wave)
        level = max(1e-6, float(np.sqrt(np.mean(wave**2))))
        gain = min(0.12 / level, 0.95 / max(float(np.max(np.abs(wave))), 1e-6))
        tracks[turn["speaker"]][start:finish] += wave * gain
        active[start:finish] += 1
        turn.update(audio_end=round(finish / RATE, 3))
        captions.append(
            f"{i + 1}\n{timestamp(turn['start'])} --> {timestamp(finish / RATE)}\n{turn['tt']}\n"
        )
    mix = np.sum(list(tracks.values()), axis=0)
    # Smooth gain changes across overlapping lines without ducking the music.
    if active.max() > 1:
        from scipy.ndimage import uniform_filter1d

        mix *= uniform_filter1d(1 / np.sqrt(np.maximum(1, active).astype("f")), round(RATE * 0.035))
    if bed is not None:
        # Keep the music and effects at 44.1 kHz throughout the mix.
        n_out = len(bed)
        voice = resample(mix, RATE, MIX_RATE)
        mix = np.pad(voice[:n_out], (0, max(0, n_out - len(voice))))[:, None] + bed
    mix *= min(1.0, 0.97 / (float(np.max(np.abs(mix))) + 1e-6))
    if np.max(np.abs(mix)) < 0.001:
        raise ValueError("Получилась пустая звуковая дорожка.")
    sf.write(folder / "dub.wav", mix, MIX_RATE if bed is not None else RATE, subtype="PCM_16")
    (folder / "subtitles.srt").write_text("\n".join(captions), encoding="utf-8-sig")
    video = (
        ["-c:v", "copy"]
        if info["video"] == "h264"
        else [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
        ]
    )
    temp = folder / "building.mp4"
    invoke(
        [
            *INPUT,
            "-threads",
            "2",
            "-i",
            src,
            "-i",
            folder / "dub.wav",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            *video,
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-b:a",
            "160k",
            "-metadata:s:a:0",
            "language=tat",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-movflags",
            "+faststart",
            "-t",
            str(info["duration"]),
            temp,
        ],
        timeout=300,
    )
    result = inspect_clip(temp)
    if (
        abs(result["duration"] - info["duration"]) > 0.3
        or len(result["tracks"]) != 1
        or result["tracks"][0]["language"] != "tat"
    ):
        raise ValueError("Проверка итогового MP4 не прошла.")
    os.replace(temp, folder / "dub.mp4")
