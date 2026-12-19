"""Additional local recognizers, acoustic analysis and Tatar playback checks."""

from difflib import SequenceMatcher
import re
import numpy as np
from fetch_express import ready, root
from voices import RATE, resample


def normalized(text):
    return "".join(re.findall("[а-яёәөүҗңһ0-9]", text.casefold().replace("ё", "е")))


def similarity(a, b):
    return SequenceMatcher(None, normalized(a), normalized(b), autojunk=False).ratio()


def playback_match(expected, heard):
    score = similarity(expected, heard)
    # A missing short word can change meaning despite very high character overlap.
    pattern = "[а-яёәөүҗңһ0-9]+"
    target = re.findall(pattern, expected.lower())
    words = re.findall(pattern, heard.lower())
    if len(words) < len(target):
        alignment = SequenceMatcher(None, target, words, autojunk=False)
        for tag, i, j, _, _ in alignment.get_opcodes():
            if tag == "delete":
                score -= min(0.45, 0.23 * (j - i))
    return max(0.0, score)


def recognize_batch(key, clips):
    import sherpa_onnx

    folder = root(key)
    cls = sherpa_onnx.OfflineRecognizer
    opts = dict(
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        num_threads=4,
    )
    if key == "qwen":
        model = cls.from_qwen3_asr(
            conv_frontend=str(folder / "conv_frontend.onnx"),
            tokenizer=str(folder / "tokenizer"),
            max_new_tokens=96,
            **opts,
        )
    else:
        model = cls.from_transducer(
            joiner=str(folder / "joiner.int8.onnx"),
            tokens=str(folder / "tokens.txt"),
            model_type="nemo_transducer",
            **opts,
        )
    texts = []
    for clip in clips:
        stream = model.create_stream()
        stream.accept_waveform(16000, np.pad(clip, 1600))
        model.decode_stream(stream)
        text = stream.result.text.split("<asr_text>")[-1].strip()
        texts.append(
            text
            if re.search("[А-Яа-яЁё]", text)
            and not re.search(r"<|субтитр|(.{3,})\1{3}", text, re.I)
            else ""
        )
    return texts


def choose_ru(original, qwen, para):
    if not qwen:
        return original
    agreement = similarity(original, qwen)
    if agreement == 1:
        return original
    if (
        not para
        or similarity(para, qwen) <= similarity(para, original)
        or similarity(para, qwen) < 0.74
    ):
        return original
    if len(normalized(qwen)) < 0.55 * len(normalized(original)):
        return original
    if original.endswith(("!", "?")):
        qwen = qwen.rstrip(".!?") + original[-1]
    return qwen


def redundant_prefix(prev, cur, other):
    # Only reconcile a newly recovered prefix across a gap in speaker activity.
    if (
        "initial_ru" not in cur
        or prev.get("separated")
        or cur.get("separated")
        or "_solo" in prev
        or "_solo" not in cur
        or not 0.1 <= cur["start"] - prev["end"] <= 2
        or prev["end"] - prev["start"] > 0.8
        or not re.fullmatch("[А-Яа-яЁё]{1,6}", prev["ru"].strip())
    ):
        return False
    expected = normalized(prev["ru"]) + normalized(cur["initial_ru"])
    return normalized(cur["ru"]) == expected and normalized(other) == expected


def unsupported_word(t, primary, second, scores):
    if (
        primary
        or second
        or not len(scores)
        or t.get("separated")
        or "_solo" in t
        or t["end"] - t["start"] > 0.85
        or len(t["ru"].split()) != 1
        or t["ru"].endswith(("!", "?"))
    ):
        return False
    center = (t["start"] + t["end"]) / 2
    index = max(0, min(len(scores) - 1, round(center / 0.48) - 1))
    return bool(max(scores[index][:4]) < 0.35)


def analyze_lines(original, turns, report, stage, scores=()):
    from expressive import contour, emotion_model
    import torch

    torch.set_num_threads(4)
    clips = []
    for t in turns:
        wave = t.get("_audio")
        if wave is None:
            wave = original[round(t["start"] * RATE) : round(t["end"] * RATE)]
        t["prosody"] = contour(wave)
        clips.append(resample(wave, RATE, 16000))
    report["review_models"] = []
    stage("second_asr", 60)
    if ready("qwen") and ready("parakeet"):
        primary = recognize_batch("qwen", clips)
        ids = [
            i
            for i, t in enumerate(turns)
            if (primary[i] and normalized(t["ru"]) != normalized(primary[i]))
            or (not primary[i] and t["end"] - t["start"] <= 0.85)
        ]
        extra = recognize_batch("parakeet", [clips[i] for i in ids]) if ids else []
        report["review_models"].append("Qwen3-ASR 1.7B")
        if ids:
            report["review_models"].append("Parakeet TDT v3")
        redundant = []
        unsupported = []
        for i, other in zip(ids, extra, strict=True):
            t = turns[i]
            if unsupported_word(t, primary[i], other, scores):
                unsupported.append(i)
                continue
            text = choose_ru(t["ru"], primary[i], other)
            if text != t["ru"]:
                t["initial_ru"] = t["ru"]
                t["ru"] = text
                if i > 0 and redundant_prefix(turns[i - 1], t, other):
                    redundant.append(i - 1)
        report["unsupported_words"] = [
            dict(start=turns[i]["start"], end=turns[i]["end"]) for i in unsupported
        ]
        for i in sorted(set(redundant + unsupported), reverse=True):
            turns.pop(i)
            clips.pop(i)
        report["reconciled_prefixes"] = len(redundant)
    stage("emotion", 62)
    if ready("emotion"):
        predict = emotion_model()
        report["review_models"].append("Wav2Vec2 RU")
        for t, x in zip(turns, clips, strict=True):
            label, confidence = predict(x)
            t.update(
                emotion=label if confidence >= 0.4 else "neutral", emotion_confidence=confidence
            )


class TatarReader:
    def __init__(self):
        import torch
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration
        from tokenizers import Tokenizer

        folder = root("tt")
        self.processor = WhisperFeatureExtractor(feature_size=128)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.model = WhisperForConditionalGeneration.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()

    def read(self, wave):
        import torch

        features = self.processor(
            np.pad(resample(wave, RATE, 16000), 4800),
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        with torch.inference_mode():
            tokens = self.model.generate(
                **features, language="tt", task="transcribe", max_new_tokens=128
            )
        return self.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True).strip()
