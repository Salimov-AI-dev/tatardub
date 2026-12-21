"""Identify characters from independent speech, using activity only as a timing prior."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, fcluster

from fetch_roles import checked
from voices import RATE, resample, SpeakerEncoder, session, normalize, fbank


class ERes2NetV2(SpeakerEncoder):
    def __init__(self):
        self.net = session(checked())
        self.name = self.net.get_inputs()[0].name

    def embed(self, wave: np.ndarray) -> np.ndarray:
        if len(wave) < 1600:
            raise ValueError("Слишком короткий образец голоса.")
        # 3D-Speaker ONNX expects normalized 16 kHz audio, Povey window,
        # 80 mel bands and utterance mean subtraction.
        features = fbank(wave, campplus=True)
        result = self.net.run(None, {self.name: features[None]})[0]
        return normalize(result.reshape(-1))


def consolidate_short_roles(clusters, turns, similarities):
    """Match sparse replies when there is one well supported narrator in a dialogue."""
    recurring = [g for g in clusters.values() if len(g) >= 2]
    single = [k for k, g in clusters.items() if len(g) == 1]
    if len(recurring) != 1 or len(single) != 2:
        return
    first, second = single
    a, b = clusters[first][0], clusters[second][0]
    sides = [turns[a], turns[b]]
    if any(t.get("separated") or "_solo" not in t or t["end"] - t["start"] > 3.5 for t in sides):
        return
    if sides[0]["speaker"] != sides[1]["speaker"] or sides[0]["end"] > sides[1]["start"]:
        return
    core = recurring[0]
    inner = similarities[np.ix_(core, core)]
    cohesion = float((inner.sum() - np.trace(inner)) / (len(core) * (len(core) - 1)))
    match = float(similarities[a, b])
    nearest = max(float(similarities[i, core].mean()) for i in [a, b])
    if cohesion >= 0.71 and match >= 0.52 and nearest <= min(match + 0.075, cohesion - 0.125):
        clusters[first].extend(clusters.pop(second))
        for t in sides:
            t["paired_reply"] = True


def reconcile(turns: list[dict], vectors: np.ndarray, strong: list[int], *, dialogue=False) -> None:
    if len(strong) < 2:
        return
    slots = np.array([t["speaker"] for t in turns])
    # Cluster only long, isolated speech. No channel number participates
    # in the distance or limits the number of characters inside a channel.
    tree = linkage(vectors[strong], method="average", metric="cosine")
    clusters = {}
    for i, k in zip(strong, fcluster(tree, t=0.36, criterion="distance"), strict=True):
        clusters.setdefault(int(k), []).append(i)
    # Reconnect two short singleton anchors only when each is the other's
    # best acoustic match and neither has a competing long-term identity.
    by_index = {i: key for key, group in clusters.items() for i in group}
    sim = vectors @ vectors.T
    for i, j in zip(strong, strong[1:]):
        left, right = by_index[i], by_index[j]
        if (
            j != i + 1
            or slots[i] != slots[j]
            or clusters.get(left) != [i]
            or clusters.get(right) != [j]
            or not 0 <= turns[j]["start"] - turns[i]["end"] <= 0.20
            or turns[j]["end"] - turns[i]["start"] > 5.5
            or sim[i, j] < 0.56
            or any(t.get("separated") or "_solo" not in t for t in (turns[i], turns[j]))
        ):
            continue
        competing = max((max(sim[i, k], sim[j, k]) for k in strong if k not in (i, j)), default=0.0)
        if sim[i, j] >= competing + 0.10:
            clusters[left].extend(clusters.pop(right))
    if dialogue:
        consolidate_short_roles(clusters, turns, sim)
    lengths = [t["end"] - t["start"] for t in turns]
    groups = sorted(clusters.values(), key=lambda g: -sum(lengths[i] for i in g))[:8]
    labels = {i: k for k, g in enumerate(groups) for i in g}
    scores = np.stack([sim[:, g].mean(1) for g in groups], axis=1)
    prior = np.stack([np.isin(slots, slots[g]) for g in groups], axis=1)
    rank = scores + 0.035 * prior
    # Preserve a channel represented only by short or simultaneous lines
    # if it doesn't match any reliable solo reference.
    unseen = sorted(set(slots) - set(slots[strong]))
    for slot in unseen:
        if rank.shape[1] >= 8:
            break
        rank = np.column_stack([rank, np.where(slots == slot, 0.53, -1.0)])
    regions = {}
    for i, t in enumerate(turns):
        if i in labels:
            t["_anchor"] = True
        elif t.get("separated"):
            regions.setdefault(t["_region"], []).append(i)
        else:
            labels[i] = int(rank[i].argmax())
    for indices in regions.values():
        # A separated scene always needs distinct roles, including when
        # several slots were merged by the solo clustering.
        weights = rank[indices]
        if len(indices) > weights.shape[1]:
            weights = np.pad(
                weights, ((0, 0), (0, len(indices) - weights.shape[1])), constant_values=-0.5
            )
        rows, cols = linear_sum_assignment(-weights)
        for row, col in zip(rows, cols, strict=True):
            labels[indices[row]] = int(col)
    ids = {}
    for i, t in enumerate(turns):
        t["activity_slot"] = int(slots[i])
        t["speaker"] = ids.setdefault(labels[i], len(ids) + 1)


def match_roles(
    original: np.ndarray,
    turns: list[dict],
    encoder: SpeakerEncoder,
    *,
    dialogue=False,
    source16=None,
) -> None:
    strong = []
    vectors = []
    for i, t in enumerate(turns):
        a, b = t.get("_solo", (t["start"], t["end"]))
        # Use the whole line for identification when the activity model
        # only caught an isolated syllable. Enrollment stays solo-only.
        if b - a < 0.6 * (t["end"] - t["start"]):
            a, b = t["start"], t["end"]
        if source16 is not None and not t.get("separated"):
            # Crop on the encoder timebase; avoid resampling short references twice.
            speech = source16[round(a * 16000) : round(b * 16000)]
        else:
            clip = (
                t["_audio"] if t.get("separated") else original[round(a * RATE) : round(b * RATE)]
            )
            if not len(clip):
                return
            speech = resample(clip, RATE, 16000)
        if len(speech) < 1600 or np.max(abs(speech)) < 1e-5:
            return
        vectors.append(encoder.embed(speech))
        if "_solo" in t:
            left, right = t["_solo"]
            if right - left >= 1.45 and right - left >= 0.6 * (t["end"] - t["start"]):
                strong.append(i)
    if strong:
        reconcile(turns, np.stack(vectors), strong, dialogue=dialogue)
