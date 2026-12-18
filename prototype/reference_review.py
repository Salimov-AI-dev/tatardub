"""Audition the exact in-memory prompts alongside the held-out Russian lines."""

import base64
import html
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

from quality_review import wav, write_page
from quality_set import PUBLIC, check_folder
from voices import RATE


def player(encoded: str, label: str) -> str:
    return (
        f'<audio aria-label="{html.escape(label)}" controls preload="metadata" '
        f'src="data:audio/wav;base64,{encoded}"></audio>'
    )


def show_references(folder: Path, inputs: dict, refs: dict[int, np.ndarray]):
    check_folder(folder)
    cards = []
    for role, signal in refs.items():
        buffer = BytesIO()
        sf.write(buffer, signal, RATE, format="WAV", subtype="PCM_16")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        sample = player(encoded, f"Образец голоса {role}")
        items = []
        for i, t in enumerate(inputs["trials"], 1):
            if t["speaker"] != role or "index" not in t:
                continue
            start = t["start"]
            label = f"Реплика {i} · {int(start) // 60:02d}:{int(start) % 60:02d}"
            audio = player(wav(folder, t["original"]), label)
            items.append(f"<div><b>{label}</b><p>{html.escape(t['ru'])}</p>{audio}</div>")
        if items:
            cards.append(
                f"<section><h2>Голос {role}</h2><article><div><b>Образец · {len(signal) / RATE:.2f} с</b>"
                f"<p>Другие реплики этого персонажа</p>{sample}</div><aside>{''.join(items)}</aside></article></section>"
            )
    template = Path(__file__).with_name("reference_review.html").read_text(encoding="utf-8")
    title = "Маяк" if folder == PUBLIC else "Ваш отрывок"
    write_page(
        folder,
        "references.html",
        template.replace("__TITLE__", title).replace("__CARDS__", "".join(cards)),
    )
