"""Original short dialogue for testing. Two synthetic Russian voices, separate effects stem."""

import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw
from tatardub_lab.benchmark import atomic_json
from tatardub_lab.silero import SAMPLE_RATE as SR
from tatardub_lab.silero import SYMBOLS, SileroTTS
from tatardub_lab.text import encode_silero

from media_ops import binary, invoke
from worker import LAB

LINES = [
    (28, "Посмотр+и, на том берег+у загор+елся огон+ёк!"),
    (26, "Это ст+арый ма+як. Он пок+азывает корабл+ям дор+огу."),
    (28, "А кт+о зажиг+ает там св+ет к+аждый в+ечер?"),
    (26, "Мой д+едушка. Он жив+ёт в м+аленьком д+омике у м+оря."),
    (28, "Дав+ай з+автра отвез+ём ем+у пир+ог с +яблоками!"),
    (26, "Хор+ошая ид+ея! Я возьм+у с соб+ой гор+ячий ч+ай."),
]
W, H, FPS = 960, 540, 20


def background() -> Image.Image:
    sky = np.array(
        [
            np.interp(np.arange(H), [0, 235, 325, 326, H], v)
            for v in [[24, 98, 235, 31, 9], [32, 86, 158, 94, 46], [76, 159, 153, 130, 80]]
        ]
    ).T
    image = Image.fromarray(np.repeat(sky[:, None, :], W, 1).astype("uint8"))
    d = ImageDraw.Draw(image)
    rng = np.random.default_rng(42)
    for _ in range(120):
        x, y = rng.integers(0, W), rng.integers(0, 218)
        r = rng.choice([1, 1, 1, 2])
        d.ellipse((x - r, y - r, x + r, y + r), "#ffeabc")
    d.ellipse((102, 48, 192, 138), "#ffebc5")
    d.ellipse((130, 34, 214, 119), "#34386c")
    for y, c in [(293, "#76598b"), (317, "#423b71")]:
        for side in [0, 960]:
            d.polygon(
                [
                    (side, 326),
                    (side, y - 121),
                    (abs(side - 165), y - 84),
                    (abs(side - 380), y + 9),
                    (abs(side - 420), 326),
                ],
                c,
            )
    d.polygon([(302, 333), (426, 298), (552, 301), (652, 333)], "#282f55")
    d.polygon([(446, 305), (463, 157), (500, 157), (517, 305)], "#f7e3ce")
    for y in [187, 245]:
        a = (y - 157) // 9
        d.polygon([(463 - a, y), (500 + a, y), (503 + a, y + 27), (460 - a, y + 27)], "#d75758")
    d.rectangle((456, 130, 506, 160), "#232c53")
    d.rectangle((462, 134, 500, 151), "#ffcd68")
    d.polygon([(446, 130), (481, 102), (516, 130)], "#e45c4d")
    d.rectangle((448, 157, 514, 164), "#1a284a")
    d.rectangle((469, 278, 492, 304), "#303054")
    d.rectangle((0, 470, 960, H), "#342d45")
    for y in (470, 501, 532):
        d.rectangle((0, y, 960, y + 25), "#815050")
        d.line((0, y + 1, 960, y + 1), "#c07c62", 3)
    return image


def puppet(d, x, y, fox, mouth, blink):
    coat = "#ec7941" if fox else "#4caaa7"
    shade = "#c65334" if fox else "#247078"
    cream = "#ffedce"
    ink = "#20243c"
    sign = 1 if fox else -1

    def oval(cx, cy, w, h, color):
        d.ellipse((x + cx - w, y + cy - h, x + cx + w, y + cy + h), color)

    if fox:
        oval(-99, 111, 73, 42, shade)
        oval(-150, 96, 23, 29, cream)
    oval(0, 101, 96, 108, shade)
    oval(0, 105, 66, 79, cream)
    for s in (-1, 1):
        oval(s * 54, 163, 40, 20, coat)
        if fox:
            d.polygon([(x + s * 115, y - 33), (x + s * 99, y - 150), (x + s * 19, y - 80)], coat)
            d.polygon(
                [(x + s * 95, y - 62), (x + s * 91, y - 123), (x + s * 43, y - 75)], "#80354a"
            )
        else:
            d.polygon([(x + s * 103, y + 16), (x + s * 117, y - 122), (x + s * 12, y - 62)], coat)
    oval(0, -8, 118, 99, coat)
    if fox:
        oval(0, 31, 99, 47, cream)
    for s in (-1, 1):
        ex = s * 45 + sign * 10
        if not fox:
            oval(ex, -7, 51, 58, cream)
        if blink:
            d.line((x + ex - 13, y - 17, x + ex + 13, y - 17), ink, 6)
        else:
            oval(ex, -17, 13, 22, ink)
            oval(ex + 4, -25, 4, 6, "white")
        oval(s * 75, 15, 12, 6, "#ef9276")
        oval(s * 76, 110, 23, 41, coat)
    if fox:
        oval(17, 12, 16, 10, ink)
    else:
        d.polygon([(x - 33, y + 1), (x + 3, y + 1), (x - 15, y + 25)], "#f2a32e")
    oval(sign * 15, 39, 14, max(2, mouth), ink)
    if mouth > 8:
        oval(sign * 15, 39 + mouth // 2, 8, 3, "#f38479")
    color = "#359598" if fox else "#edb64d"
    d.rounded_rectangle((x - 78, y + 62, x + 78, y + 88), 12, color)
    d.rounded_rectangle((x + 14, y + 78, x + 44, y + 136), 8, color)


def render(path: Path, speech: np.ndarray, intervals: list[dict]) -> None:
    scene = background()
    cmd = [
        binary("ffmpeg"),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        path,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i in range(math.ceil(len(speech) * FPS / SR)):
            t = i / FPS
            image = scene.copy()
            d = ImageDraw.Draw(image, "RGBA")
            radius = 490 * math.cos(t * 0.92)
            d.polygon([(481, 143), (481 + radius, 98), (481 + radius, 201)], (255, 230, 135, 64))
            for j in range(39):
                x = 480 + int(math.sin(4 * j + t * 1.5) * (j + 10) * 1.3)
                y = 335 + j * 3
                d.line((x - 6 - j % 21, y, x + 12 + j % 17, y), (255, 191, 110, 130), 2)
            beat = speech[i * SR // FPS : (i + 1) * SR // FPS]
            active = next((v["speaker"] for v in intervals if v["start"] <= t <= v["end"]), None)
            for sp, x in [(28, 223), (26, 736)]:
                mouth = round(min(19, 3 + np.sqrt(np.mean(beat**2)) * 165)) if sp == active else 2
                y = 316 + round((5 if sp == active else 2) * math.sin(t * 4 + sp))
                puppet(d, x, y, sp == 28, mouth, (t + sp * 0.6) % 3.4 < 0.13)
            process.stdin.write(image.tobytes())
        process.stdin.close()
        if process.wait(timeout=45):
            raise RuntimeError("Sample render failed")


def main() -> None:
    output = Path(__file__).parent.parent / "results" / "lighthouse"
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    model = SileroTTS(LAB / ".cache/models/silero/v5_cis_base_nostress.jit").model
    parts = [np.zeros(SR, dtype="float32")]
    turns = []
    for speaker, line in LINES:
        _, ids = encode_silero(line, SYMBOLS)
        with torch.inference_mode():
            wave = model(torch.tensor([ids]), torch.tensor([speaker])).numpy().reshape(-1)
        start = sum(map(len, parts)) / SR
        turns.append(
            {
                "start": start,
                "end": start + len(wave) / SR,
                "speaker": speaker,
                "text": line.replace("+", ""),
            }
        )
        parts.extend([wave * 0.85 / max(abs(wave)), np.zeros(int(SR * 1.30), dtype="float32")])
    parts.append(np.zeros(max(SR, 31 * SR - sum(map(len, parts))), dtype="float32"))
    speech = np.concatenate(parts)
    t = np.arange(len(speech)) / SR
    bed = np.zeros_like(t)
    for j, start in enumerate(np.arange(0.1, t[-1], 1.3)):
        tau = t - start
        note = [392, 494, 587, 740, 659, 494, 440, 330][j % 8]
        bed += (
            0.023
            * np.sin(2 * np.pi * note * tau)
            * np.exp(-2 * np.maximum(tau, 0))
            * np.clip(50 * tau, 0, 1)
        )
    atomic_json(output / "source.json", {"duration": len(t) / SR, "turns": turns})
    with tempfile.TemporaryDirectory(dir=output) as temp:
        temp = Path(temp)
        sf.write(temp / "mixed.wav", speech + bed, SR)
        sf.write(temp / "bed.wav", bed, SR)
        render(temp / "clip.mp4", speech, turns)
        invoke(
            [
                "-i",
                temp / "clip.mp4",
                "-i",
                temp / "mixed.wav",
                "-i",
                temp / "bed.wav",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-map",
                "2:a",
                "-metadata:s:a:0",
                "language=rus",
                "-metadata:s:a:1",
                "language=zxx",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-movflags",
                "+faststart",
                output / "source.mp4",
            ]
        )
    print(output / "source.mp4")


if __name__ == "__main__":
    main()
