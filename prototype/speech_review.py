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


def analyze_lines(original, turns, report, stage):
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
            if primary[i] and normalized(t["ru"]) != normalized(primary[i])
        ]
        extra = recognize_batch("parakeet", [clips[i] for i in ids]) if ids else []
        report["review_models"].append("Qwen3-ASR 1.7B")
        if ids:
            report["review_models"].append("Parakeet TDT v3")
        for i, other in zip(ids, extra, strict=True):
            t = turns[i]
            text = choose_ru(t["ru"], primary[i], other)
            if text != t["ru"]:
                t["initial_ru"] = t["ru"]
                t["ru"] = text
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
            resample(wave, RATE, 16000),
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        with torch.inference_mode():
            tokens = self.model.generate(
                **features, language="tt", task="transcribe", max_new_tokens=128
            )
        return self.tokenizer.decode(tokens[0].tolist(), skip_special_tokens=True).strip()
