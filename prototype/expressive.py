"""Source-relative pitch, prominence, timing and pause transfer."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from voices import RATE


def contour(wave):
    import parselmouth as pm

    wave = np.pad(wave, (0, max(0, int(0.08 * RATE) - len(wave))))
    sound = pm.Sound(wave, sampling_frequency=RATE)
    pitch = sound.to_pitch(0.01, pitch_floor=75, pitch_ceiling=600)
    hz = pitch.selected_array["frequency"]
    ok = hz > 0
    grid = np.linspace(0, 1, 25)
    f = (
        np.interp(grid, pitch.xs()[ok] / sound.duration, hz[ok])
        if ok.sum() >= 5
        else np.zeros_like(grid)
    )
    power = np.sqrt(np.maximum(0, uniform_filter1d(wave.astype(float) ** 2, round(0.055 * RATE))))
    energy = np.interp(grid, np.linspace(0, 1, len(power)), power)
    energy = energy / max(1e-5, np.percentile(energy, 80))
    low = power < max(0.002, np.percentile(power, 85) * 0.12)
    pauses = [
        (round(float((a + b) / 2 / len(wave)), 3), round(float((b - a) / RATE), 3))
        for a, b in np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2)
        if a > 0.13 * RATE and b < len(wave) - 0.13 * RATE and b - a > 0.16 * RATE
    ]
    return dict(pitch=f.round(2).tolist(), energy=energy.round(3).tolist(), pauses=pauses[:4])


def transfer(wave, t, room):
    import parselmouth as pm
    from parselmouth.praat import call

    source = t["prosody"]
    f = np.array(source["pitch"])
    e = np.array(source["energy"])
    grid = np.linspace(0, 1, len(e))
    emotion = t.get("emotion", "neutral")
    strength = {
        "anger": 0.72,
        "enthusiasm": 0.74,
        "happiness": 0.7,
        "sadness": 0.65,
        "fear": 0.65,
    }.get(emotion, 0.5)
    result = wave.copy()
    if np.min(f) > 0 and len(wave) > 0.38 * RATE and (t.get("hold") or np.std(np.log2(f)) > 0.045):
        try:
            sound = pm.Sound(wave, sampling_frequency=RATE)
            manipulation = call(sound, "To Manipulation", 0.01, 75, 600)
            tier = call(manipulation, "Extract pitch tier")
            points = call(call(tier, "Down to TableOfReal", "Hertz"), "To Matrix").values.copy()
            if len(points) > 4:
                ts, values = points.T
                shape = np.interp(ts / sound.duration, grid, np.log2(f / np.median(f)))
                base = np.median(values)
                target = base * 2 ** np.clip(shape, -0.38, 0.38)
                adjusted = values * np.clip((target / values) ** (strength * 0.75), 0.89, 1.13)
                call(tier, "Remove points between", 0, sound.duration)
                for sec, val in zip(ts, adjusted, strict=True):
                    call(tier, "Add point", float(sec), float(val))
                call([tier, manipulation], "Replace pitch tier")
                hint = t.get("hold")
                if hint and room - len(wave) > 0.09 * RATE:
                    # Anchor the extension to a voiced peak near the target syllable.
                    at = (hint["index"] + 0.5) / max(1, len(t["spoken_tt"]))
                    power = uniform_filter1d(wave**2, round(0.04 * RATE))
                    pos = ts[
                        np.argmax(
                            power[np.minimum((ts * RATE).astype(int), len(wave) - 1)]
                            * np.exp(-(((ts / sound.duration - at) / 0.14) ** 2))
                        )
                    ]
                    width = min(0.115, pos - 0.01, sound.duration - pos - 0.01)
                    if width > 0.05 and abs(pos / sound.duration - at) < 0.2:
                        extra = min(0.95 * width, hint["extra"], (room - len(wave)) / RATE - 0.02)
                        durations = call(manipulation, "Extract duration tier")
                        for x, y in [(pos - width, 1), (pos, 1 + extra / width), (pos + width, 1)]:
                            call(durations, "Add point", float(x), float(y))
                        call([durations, manipulation], "Replace duration tier")
                candidate = call(manipulation, "Get resynthesis (overlap-add)").values[0]
                if (
                    len(candidate) <= room
                    and np.isfinite(candidate).all()
                    and np.std(candidate) > 0.25 * np.std(wave)
                ):
                    result = candidate.astype("f")
                    t["pitch_transfer"] = True
                    if hint and len(result) - len(wave) > 0.02 * RATE:
                        hint["applied"] = round((len(result) - len(wave)) / RATE, 3)
        except pm.PraatError:
            t["pitch_transfer"] = False
    envelope = np.interp(np.linspace(0, 1, len(result)), grid, np.clip(e, 0.45, 1.65))
    result *= 1 + strength * 0.5 * (envelope - 1)
    # Extend a local valley without cutting voiced material.
    inserted = 0
    for where, seconds in source["pauses"]:
        extra = min(room - len(result), round(seconds * RATE), round(0.5 * RATE))
        if extra < 0.06 * RATE:
            continue
        pos = round(where * len(wave)) + inserted
        width = round(min(0.16 * RATE, 0.14 * len(wave)))
        left = max(200, pos - width)
        right = min(len(result) - 200, pos + width)
        if right <= left:
            continue
        power = uniform_filter1d(result**2, round(0.025 * RATE))
        valley = left + int(np.argmin(power[left:right]))
        if power[valley] > 0.12 * power.mean():
            continue
        gap = power < power.mean() * 0.12
        existing = np.count_nonzero(gap[max(0, valley - extra // 2) : valley + extra // 2])
        extra -= int(existing)
        if extra < 0.05 * RATE:
            continue
        fade = np.linspace(0, 1, 120)
        result[valley - 120 : valley] *= fade[::-1]
        result[valley : valley + 120] *= fade
        result = np.insert(result, valley, np.zeros(extra, dtype="f"))
        inserted += extra
    t["pause_added"] = round(inserted / RATE, 3)
    return result


def emotion_model():
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    from safetensors.torch import load_file
    from fetch_express import root

    folder = root("emotion")
    config = Wav2Vec2Config.from_pretrained(folder, local_files_only=True)
    state = load_file(folder / "model.safetensors")
    encoder = Wav2Vec2Model(config)
    encoder.load_state_dict(
        {k.removeprefix("wav2vec2."): v for k, v in state.items() if k.startswith("wav2vec2.")}
    )
    encoder.eval()

    def linear(x, name):
        return torch.nn.functional.linear(
            x, state["classifier." + name + ".weight"], state["classifier." + name + ".bias"]
        )

    @torch.inference_mode()
    def predict(x):
        data = torch.from_numpy(x)
        data = (data - data.mean()) / (data.var(unbiased=False) + 1e-7).sqrt()
        h = encoder(data[None]).last_hidden_state.mean(1)
        prob = linear(linear(h, "dense").tanh(), "out_proj").softmax(-1)[0]
        return config.id2label[int(prob.argmax())], round(float(prob.max()), 3)

    return predict
