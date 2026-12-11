import math
import subprocess
from unittest.mock import patch

import pytest

from tatardub.media import MediaEngine, MediaError, parse_probe


def metadata(duration="60"):
    return {
        "format": {"duration": duration},
        "streams": [
            {"codec_type": "video"},
            {
                "codec_type": "audio",
                "index": 2,
                "codec_name": "aac",
                "channels": 6,
                "tags": {"language": "rus"},
            },
            {"codec_type": "audio", "index": 3, "codec_name": "aac", "channels": 2},
        ],
    }


def test_preserves_stream_indexes_and_multichannel_audio():
    info = parse_probe(metadata(), 100, 900)
    assert [t.index for t in info.audio_tracks] == [2, 3]
    assert info.audio_tracks[0].channels == 6
    assert info.audio_tracks[1].language is None


@pytest.mark.parametrize("duration", ["nan", "inf", "-1", "0", "901", None, "broken"])
def test_rejects_bad_duration(duration):
    with pytest.raises(MediaError):
        parse_probe(metadata(duration), 100, 900)


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_requires_audio_and_video(kind):
    data = metadata()
    data["streams"] = [s for s in data["streams"] if s["codec_type"] != kind]
    with pytest.raises(MediaError):
        parse_probe(data, 100, 900)


def test_rejects_empty_file_before_process(tmp_path):
    path = tmp_path / "empty.mp4"
    path.touch()
    with patch("tatardub.media.subprocess.run") as run, pytest.raises(MediaError):
        MediaEngine().probe(path)
    run.assert_not_called()


def test_timeout_is_reported(tmp_path):
    path = tmp_path / "input.mp4"
    path.write_bytes(b"not really a movie")
    with patch(
        "tatardub.media.subprocess.run", side_effect=subprocess.TimeoutExpired("ffprobe", 30)
    ):
        with pytest.raises(MediaError, match="TimeoutExpired"):
            MediaEngine().probe(path)


def test_no_shell_and_network_protocols_disabled(tmp_path):
    path = tmp_path / "movie & command.mp4"
    path.write_bytes(b"input")
    import json

    with patch("tatardub.media.subprocess.run") as run:
        run.return_value.stdout = json.dumps(metadata())
        MediaEngine().probe(path)
    args, kwargs = run.call_args
    assert args[0][-1] == str(path.resolve())
    assert "file,pipe" in args[0]
    assert not kwargs.get("shell", False)
    assert math.isfinite(kwargs["timeout"])


@pytest.mark.parametrize(
    "data", [None, [], {}, {"format": None}, {"format": {"duration": "1"}, "streams": [None]}]
)
def test_malformed_metadata_is_controlled_error(data):
    with pytest.raises(MediaError):
        parse_probe(data, 100, 900)
