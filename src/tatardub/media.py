"""Bounded local metadata inspection. Server-side isolation is still required."""

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path


class MediaError(ValueError):
    pass


@dataclass(frozen=True)
class AudioTrack:
    index: int
    codec: str
    channels: int
    language: str | None


@dataclass(frozen=True)
class MediaInfo:
    duration_seconds: float
    size_bytes: int
    audio_tracks: tuple[AudioTrack, ...]


def parse_probe(data: dict, size: int, max_duration: float) -> MediaInfo:
    try:
        if not isinstance(data, dict) or not isinstance(data.get("format"), dict):
            raise MediaError("Expected format metadata")
        duration = float(data["format"]["duration"])
        if not math.isfinite(duration) or not 0 < duration <= max_duration:
            raise MediaError("Video duration is invalid or exceeds the limit")
        streams = data["streams"]
        if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
            raise MediaError("Expected a list of stream objects")
        if any(s.get("tags") is not None and not isinstance(s["tags"], dict) for s in streams):
            raise MediaError("Expected stream tag objects")
        if not any(s.get("codec_type") == "video" for s in streams):
            raise MediaError("No video stream")
        tracks = tuple(
            AudioTrack(
                int(s["index"]),
                str(s["codec_name"]),
                int(s["channels"]),
                (s.get("tags") or {}).get("language"),
            )
            for s in streams
            if s.get("codec_type") == "audio"
        )
        if not tracks or any(t.channels < 1 for t in tracks):
            raise MediaError("No valid audio stream")
        return MediaInfo(duration, size, tracks)
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError(f"Invalid media metadata: {exc}") from exc


class MediaEngine:
    def __init__(self, ffprobe: str = "ffprobe"):
        self.ffprobe = ffprobe

    def probe(
        self, path: Path, *, max_bytes: int = 2_000_000_000, max_duration: float = 900
    ) -> MediaInfo:
        path = path.resolve(strict=True)
        if not path.is_file():
            raise MediaError("Input must be a local regular file")
        size = path.stat().st_size
        if not 0 < size <= max_bytes:
            raise MediaError("File size is invalid or exceeds the limit")
        try:
            result = subprocess.run(
                [
                    self.ffprobe,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    "-show_entries",
                    "format=duration:stream=index,codec_type,codec_name,channels:"
                    "stream_tags=language",
                    "-of",
                    "json",
                    str(path),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=True,
            )
            return parse_probe(json.loads(result.stdout), size, max_duration)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            raise MediaError(f"FFprobe inspection failed: {type(exc).__name__}") from exc
