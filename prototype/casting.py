"""Choose representative speech and keep one voice assignment across a role."""

from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from voices import RATE, OpenVoice, SpeakerEncoder, fundamental, normalize, resample


@dataclass(frozen=True)
class Profile:
    audio: np.ndarray
    center: np.ndarray
    indices: tuple[int, ...]
    limited: bool


def profile(samples: dict[int, np.ndarray], encoder: SpeakerEncoder, *, extended=False) -> Profile:
    """Rank one character's clips by consensus, not by length alone.

    All input indices must be from the same speaker. Keep whole utterances in a
    short context; never fill a sparse role with someone else's audio.
    """
    clips = {}
    for i, wave in samples.items():
        if len(wave) < 0.18 * RATE or not np.isfinite(wave).all():
            continue
        power = float(np.sqrt(np.mean(wave**2)))
        if power < 1e-4:
            continue
        clips[i] = wave
    if not clips:
        raise ValueError("Нет достаточно чистой речи для профиля персонажа.")
    vectors = np.stack([encoder.embed(resample(x, RATE, 16000)) for x in clips.values()])
    sim = vectors @ vectors.T
    # Emphasize agreement with other lines and penalize short or overloaded audio.
    consensus = (sim.sum(1) - 1) / max(1, len(clips) - 1)
    quality = np.array(
        [
            0.12 * min(len(w) / (3 * RATE), 1) - 0.25 * min(np.mean(abs(w) >= 0.998) * 100, 1)
            for w in clips.values()
        ]
    )
    order = np.argsort(-(consensus + quality), kind="stable")
    anchor = order[0]
    ids = list(clips)
    keep = []
    length = 0
    for j in order:
        if j != anchor and sim[anchor, j] < 0.34:
            continue
        size = len(clips[ids[j]])
        if keep and (size < 0.85 * RATE or size + length > (10 if extended else 7) * RATE):
            continue
        keep.append(int(j))
        length += size
        if length >= (8 if extended else 4.5) * RATE:
            break
    chosen = tuple(ids[j] for j in keep)
    ref = enrollment([clips[index] for index in chosen])
    return Profile(ref, normalize(vectors[keep].mean(0)), chosen, len(ref) < 2 * RATE)


def enrollment(clips: list[np.ndarray]) -> np.ndarray:
    """Use exactly the same ordered whole-utterance normalization for VC and direct TTS."""
    audio = []
    for clip in clips:
        w = clip[: 7 * RATE]
        if not len(w) or not np.isfinite(w).all() or np.max(abs(w)) < 1e-5:
            raise ValueError("Повреждён или пуст образец голоса.")
        level = max(np.sqrt(np.mean(w**2)) / 0.09, np.max(abs(w)) / 0.95)
        audio.append((w / level).astype("f"))
    return np.concatenate(audio)


def score(
    wave: np.ndarray, speaker: int, roles: dict[int, Profile], encoder: SpeakerEncoder
) -> dict[str, float]:
    """Rank candidates within a role; these are not calibrated probabilities."""
    v = encoder.embed(resample(wave, RATE, 16000))
    own = float(v @ roles[speaker].center)
    other = max((float(v @ p.center) for k, p in roles.items() if k != speaker), default=0.0)
    goal = fundamental(roles[speaker].audio)
    pitch = fundamental(wave)
    offset = abs(float(np.log2(pitch / goal))) if goal and pitch else 0.0
    # Penalize confusing another character with this one, and gross pitch errors.
    rank = own - 0.5 * max(0, other + 0.1 - own) - 0.1 * min(offset, 1)
    return {"target": round(own, 4), "other": round(other, 4), "rank": round(rank, 4)}


def choose(scores: dict[str, dict[str, float]], role: Profile) -> tuple[str, list[str]]:
    ranked = sorted(scores, key=lambda k: scores[k]["rank"], reverse=True)
    best = scores[ranked[0]]
    flags = []
    if role.limited:
        flags.append("short_sample")
    if best["target"] - best["other"] < 0.08:
        flags.append("ambiguous_role")
    if best["rank"] - scores[ranked[1]]["rank"] < 0.035:
        flags.append("similar_candidates")
    return ranked[0], flags


class Casting:
    """Render two probes per role and fix the chosen setup across the entire clip."""

    def __init__(self, roles: dict[int, Profile], probes: dict[str, np.ndarray]) -> None:
        self.roles = roles
        self.probes = probes
        self.carriers: dict[int, str] = {}
        self.details: list[dict] = []
        self.convert: Callable[[int, str, np.ndarray], np.ndarray]
        engine = OpenVoice()
        sources = {key: engine.embed(w) for key, w in probes.items()}
        targets = {k: engine.embed(p.audio) for k, p in roles.items()}
        self.name = "OpenVoice V2"
        self.convert = lambda k, name, wave: engine.convert(wave, sources[name], targets[k])

    def use_seed(self) -> None:
        """Replace only the final converter, keeping the audition decision fixed."""
        from seed_voice import SeedVoice

        model = SeedVoice()
        prompts = {k: model.prepare(p.audio) for k, p in self.roles.items()}
        self.name = "Seed-VC V2"
        self.convert = lambda k, name, wave: model.convert(wave, prompts[k])

    def audition(self, encoder: SpeakerEncoder, progress: Callable[[int, int], None]) -> None:
        for k, role in self.roles.items():
            trial = {
                name: score(self.convert(k, name, wave), k, self.roles, encoder)
                for name, wave in self.probes.items()
            }
            carrier, warnings = choose(trial, role)
            self.carriers[k] = carrier
            self.details.append(
                {
                    "speaker": k,
                    "model": self.name,
                    "seconds": round(len(role.audio) / RATE, 2),
                    "reference_turns": list(role.indices),
                    "carrier": carrier,
                    "audition": trial,
                    "review": warnings,
                }
            )
            progress(len(self.details), len(self.roles))
