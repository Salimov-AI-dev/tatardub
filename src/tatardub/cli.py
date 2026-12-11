import argparse
import json
import platform
import shutil
from dataclasses import asdict
from pathlib import Path

from tatardub.media import MediaEngine, MediaError


def main() -> int:
    parser = argparse.ArgumentParser(description="TatarDub local development tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Report available tools without downloading models")
    probe = commands.add_parser("probe", help="Inspect video and list audio tracks")
    probe.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "doctor":
        print(
            json.dumps(
                {
                    "python": platform.python_version(),
                    "platform": platform.system(),
                    "tools": {
                        tool: shutil.which(tool)
                        for tool in ("ffmpeg", "ffprobe", "docker", "nvidia-smi")
                    },
                },
                indent=2,
            )
        )
        return 0
    try:
        print(json.dumps(asdict(MediaEngine().probe(args.path)), ensure_ascii=False, indent=2))
        return 0
    except (MediaError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
