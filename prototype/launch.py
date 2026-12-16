"""Reopen the studio, starting a loopback worker only when needed."""

import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

URL = "http://127.0.0.1:8765/"


def ready() -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(URL, timeout=1) as response:
            return b"<title>TatarDub" in response.read(4096)
    except OSError:
        return False


def main() -> None:
    process = None
    try:
        if not ready():
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", Path(__file__).with_name("server.py")]
            )
            for _ in range(90):
                if ready():
                    break
                if process.poll() is not None:
                    raise RuntimeError("Не удалось запустить TatarDub. Проверьте порт 8765.")
                time.sleep(0.5)
            else:
                raise TimeoutError("Не удалось дождаться запуска студии.")
        webbrowser.open(URL)
        if process:
            print("TatarDub работает. Для остановки нажмите Ctrl+C.")
            process.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


if __name__ == "__main__":
    main()
