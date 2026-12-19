"""Spend nearby pauses on dense lines without moving overlapping dialogue."""

import numpy as np
from media_ops import capacity, invoke
from voices import RATE


def allocate(turns, index, duration, previous_end):
    from dialogue import syllables
    from tatardub_lab.text import normalize_tatar

    t = turns[index]
    if t.get("separated") or not t.get("prosody"):
        return
    origin = t.setdefault("source_start", t["start"])
    needed = max(0.35, syllables(normalize_tatar(t["tt"])) / 5.0)
    # Leave the next line enough time at a conversational pace. Never push
    # a chain of delays through a scene or change a separated stem's onset.
    room = capacity(turns, index, duration) / RATE
    if room >= needed:
        return
    earliest = max(0.0, origin - 0.55, previous_end + 0.075)
    earlier = max(0.0, min(t["start"] - earliest, needed - room))
    t["start"] = round(t["start"] - earlier, 5)
    shortage = needed - room - earlier
    if shortage > 0.01 and index + 1 < len(turns):
        nxt = turns[index + 1]
        if nxt.get("separated"):
            return
        spare = capacity(turns, index + 1, duration) / RATE - max(
            0.42, syllables(normalize_tatar(nxt["tt"])) / 5.0
        )
        delay = min(
            0.55, shortage, spare, nxt["end"] - nxt["start"] - 0.25, t["end"] + 0.65 - nxt["start"]
        )
        if delay > 0.01:
            nxt.setdefault("source_start", nxt["start"])
            nxt["start"] = round(nxt["start"] + delay, 5)


def relax(wave, room, count):
    """Slow unusually dense native output only when it fits without cutting."""
    if count < 4 or len(wave) >= room * 0.96:
        return wave, 1.0
    target = min(count / 5.15, room / RATE * 0.96)
    factor = max(0.87, len(wave) / RATE / target)
    if factor >= 0.98:
        return wave, 1.0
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
            f"atempo={factor:.7f}",
            "-f",
            "f32le",
            "pipe:1",
        ],
        wave.astype("<f4").tobytes(),
    )
    slower = np.frombuffer(data, dtype="<f4")
    if len(wave) < len(slower) <= room:
        return slower, factor
    return wave, 1.0
