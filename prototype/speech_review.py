"""Additional local recognizers, acoustic analysis and Tatar playback checks."""

from difflib import SequenceMatcher
import re
import numpy as np
from fetch_express import ready, root
from voices import RATE, resample
from model_time import timed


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
    if target == words or normalized(expected) == normalized(heard):
        return score
    protected = {
        "юк",
        "түгел",
        "әйе",
        "кем",
        "ни",
        "нәрсә",
        "кайда",
        "кайчан",
        "ничә",
        "ничек",
        "күпме",
        "беркем",
        "беркайчан",
    }
    if [w for w in target if w in protected] != [w for w in words if w in protected]:
        score -= 0.28
    alignment = SequenceMatcher(None, target, words, autojunk=False)
    for tag, i, j, a, b in alignment.get_opcodes():
        if tag == "delete":
            score -= min(0.45, 0.23 * (j - i))
        elif tag == "insert":
            score -= min(0.45, 0.20 * (b - a))
        elif (
            tag == "replace"
            and j - i == 1
            and b - a == 1
            and max(len(target[i]), len(words[a])) <= 3
        ):
            score -= 0.14
    return max(0.0, score)


def recognize_batch(key, clips, *, retry_empty=False):
    import sherpa_onnx
    from model_time import measure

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
        text = ""
        for padding in (1600, 4800) if retry_empty and len(clip) >= 16000 else (1600,):
            stream = model.create_stream()
            stream.accept_waveform(16000, np.pad(clip, padding))
            with measure(key + ".decode"):
                model.decode_stream(stream)
            value = stream.result.text.split("<asr_text>")[-1].strip()
            if re.search("[А-Яа-яЁё]", value) and not re.search(
                r"<|субтитр|(.{3,})\1{3}", value, re.I
            ):
                text = value
                break
        texts.append(text)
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


def unsupported_gap(t, qwen, para, scores):
    """Retrying without VAD can turn music into a plausible line of subtitles."""
    if (
        t.get("separated")
        or "_solo" in t
        or not len(scores)
        or not t.get("words")
        or not all(w.get("recovered") for w in t["words"])
    ):
        return False
    if any(similarity(t["ru"], hyp) >= 0.45 for hyp in (qwen, para)):
        return False
    if qwen and para or (t["ru"].endswith(("!", "?")) and (qwen or para)):
        return False
    start = min(len(scores) - 1, max(0, round(t["start"] / 0.48) - 1))
    end = max(start + 1, round(t["end"] / 0.48))
    return bool(np.max(np.asarray(scores)[start:end, :4]) < 0.20)


def overlap_consensus(t, alternate, qwen, para):
    """Reject alternate readings that add words or drift away from the isolated voice."""
    if not alternate or not qwen or not para or len(alternate) != len(t["words"]):
        return None
    original = t["ru"]
    text = " ".join(w["text"] for w in alternate)
    protected = r"\d+|\b(?:нет|да|не|ни|без|никто|никогда|ничего|нельзя)\b"
    if re.findall(protected, text.lower()) != re.findall(protected, original.lower()):
        return None
    if similarity(original, text) < 0.62 or min(w["probability"] for w in alternate) < 0.52:
        return None
    gains = [similarity(text, hyp) - similarity(original, hyp) for hyp in (qwen, para)]
    if (
        min(gains) < 0.035
        or sum(gains) < 0.18
        or max(similarity(text, hyp) for hyp in (qwen, para)) < 0.9
    ):
        return None
    if original.endswith(("!", "?")):
        text = text.rstrip(".!?") + original[-1]
    t.update(words=alternate, asr_edit="overlap")
    return text


def reconcile(t, qwen, para):
    """Keep the original word boundaries. Never append a peer's extra text."""
    words = t.get("words", [])
    source = [normalized(w["text"]) for w in words]
    if not all(source) or "".join(source) != normalized(t["ru"]):
        return t["ru"]
    # Only accept a single, localized edit with two matching independent witnesses.
    peers = [[normalized(w) for w in hyp.split() if normalized(w)] for hyp in (qwen, para)]
    if not all(peers):
        return t["ru"]
    if peers[0] != peers[1]:
        # Other spelling errors elsewhere in the utterance should not veto
        # unanimous evidence against one low-confidence interior token.
        options = []
        for k in range(1, len(words) - 1):
            if words[k].get("probability", 1) >= 0.50 or len(source[k]) < 3:
                continue
            shortened = source[:k] + source[k + 1 :]
            if all(
                source[k] not in normalized(hyp)
                and similarity("".join(shortened), hyp) >= 0.75
                and similarity("".join(shortened), hyp) > similarity(t["ru"], hyp) + 0.04
                for hyp in (qwen, para)
            ):
                options.append(shortened)
        if len(options) != 1:
            return t["ru"]
        peers[0] = options[0]
    changes = [
        op
        for op in SequenceMatcher(None, source, peers[0], autojunk=False).get_opcodes()
        if op[0] != "equal"
    ]
    if len(changes) != 1:
        return t["ru"]
    tag, i, j, a, b = changes[0]
    if j - i != 1 or b - a > 1 or len(source) < 2:
        return t["ru"]
    w = words[i]
    token = source[i]
    replacement = peers[0][a] if tag == "replace" else ""
    protected = {
        "не",
        "нет",
        "ни",
        "да",
        "без",
        "никто",
        "ничего",
        "нельзя",
        "никогда",
        "нечего",
        "нигде",
        "никак",
        "ничей",
        "нисколько",
        "нибудь",
    }
    if (
        token in protected
        or replacement in protected
        or re.search(r"\d", token + replacement)
        or source.count(token) > 1
        or (i and w["text"][:1].isupper())
        or not re.fullmatch(r"[а-яёА-ЯЁ]+[.,!?…]*", w["text"])
    ):
        return t["ru"]
    weak = w.get("recovered") or w.get("probability", 1) < 0.65
    if tag == "delete":
        internal = 0 < i < len(source) - 1
        if not weak and (not internal or w.get("probability", 1) >= 0.9):
            return t["ru"]
        if not internal and (
            len(source) < 3 or not w.get("recovered") and w.get("probability", 1) >= 0.35
        ):
            return t["ru"]
    elif (
        not weak or not re.fullmatch("[а-я]+", replacement) or similarity(token, replacement) < 0.5
    ):
        return t["ru"]
    revised = [dict(word) for word in words]
    if tag == "delete":
        revised.pop(i)
        if i == len(revised) and w["text"].endswith((".", "?", "!", "…")):
            revised[-1]["text"] = revised[-1]["text"].rstrip(",.") + w["text"][-1]
    else:
        if w["text"][0].isupper():
            replacement = replacement.capitalize()
        revised[i]["text"] = re.sub("[а-яёА-ЯЁ]+", replacement, w["text"])
    t["words"] = revised
    t["asr_edit"] = tag
    return " ".join(w["text"] for w in revised)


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


def analyze_lines(original, turns, report, stage, scores=(), *, source16=None):
    from expressive import contour, emotion_model
    import torch

    torch.set_num_threads(4)
    checked = report.get("voice_mode") in {"anadil", "anadil_plus"}
    clips = []
    for t in turns:
        wave = t.get("_audio")
        if wave is None and source16 is not None:
            clips.append(source16[round(t["start"] * 16000) : round(t["end"] * 16000)])
            continue
        if wave is None:
            wave = original[round(t["start"] * RATE) : round(t["end"] * RATE)]
        if not checked:
            t["prosody"] = contour(wave)
        clips.append(resample(wave, RATE, 16000))
    alternatives = [t.pop("_alternate", []) for t in turns]
    report["review_models"] = []
    stage("second_asr", 60)
    if ready("qwen") and ready("parakeet"):
        primary = recognize_batch("qwen", clips, retry_empty=checked)
        ids = [
            i
            for i, t in enumerate(turns)
            if (primary[i] and normalized(t["ru"]) != normalized(primary[i]))
            or (not primary[i] and (checked or t["end"] - t["start"] <= 0.85))
        ]
        extra = recognize_batch("parakeet", [clips[i] for i in ids]) if ids else []
        report["review_models"].append("Qwen3-ASR 1.7B")
        if ids:
            report["review_models"].append("Parakeet TDT v3")
        redundant = []
        unsupported = []
        for i, other in zip(ids, extra, strict=True):
            t = turns[i]
            if unsupported_word(t, primary[i], other, scores) or (
                checked and unsupported_gap(t, primary[i], other, scores)
            ):
                unsupported.append(i)
                continue
            text = (
                (
                    overlap_consensus(t, alternatives[i], primary[i], other)
                    or reconcile(t, primary[i], other)
                )
                if checked
                else choose_ru(t["ru"], primary[i], other)
            )
            # A word timestamp can be placed in the preceding silence.
            # Move only an existing token when both peers hear it on this turn.
            if checked and i and text == t["ru"]:
                prev = turns[i - 1]
                joined = prev["ru"] + " " + t["ru"]
                if normalized(primary[i]) == normalized(joined) and redundant_prefix(
                    prev, dict(t, initial_ru=t["ru"], ru=joined), other
                ):
                    text = joined
                    first = t["words"][0]
                    pivot = round(first["start"] + 0.35 * (first["end"] - first["start"]), 4)
                    t["words"] = [
                        dict(text=prev["ru"], start=first["start"], end=pivot, reattached=True),
                        dict(first, start=pivot),
                        *t["words"][1:],
                    ]
                    t["asr_edit"] = "reattach"
            if text != t["ru"]:
                t["initial_ru"] = t["ru"]
                t["ru"] = text
                if i > 0 and redundant_prefix(turns[i - 1], t, other):
                    redundant.append(i - 1)
        report["unsupported_words"] = [
            dict(start=turns[i]["start"], end=turns[i]["end"], ru=turns[i]["ru"])
            for i in unsupported
            if i not in redundant
        ]
        for i in sorted(set(redundant + unsupported), reverse=True):
            turns.pop(i)
            clips.pop(i)
        report["reconciled_prefixes"] = len(redundant)
    if checked:
        report["corrected_lines"] = sum("initial_ru" in t for t in turns)
        return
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
    @timed("whisper.tt.load")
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

        self.hooks = []
        self.cache = {}
        self.accelerated = False
        self.report = None

    def accelerate(self, report):
        """Keep decoder and weights in FP32. Only move the expensive encoder."""
        import torch
        from dub_gpu import memory_mib

        self.report = report
        report.setdefault("review_device", "cpu")
        if self.accelerated or not torch.cuda.is_available() or memory_mib() < 3450:
            return
        try:
            # Whisper.generate infers the device for token ids from conv1.
            # Keep both the input convolutions and decoder on CPU.
            layers = self.model.get_encoder().layers
            layers.cuda()
            self.hooks.append(
                layers[0].register_forward_pre_hook(
                    lambda module, args: (args[0].cuda(), *args[1:])
                )
            )
            self.hooks.append(
                layers[-1].register_forward_hook(lambda module, args, out: (out[0].cpu(), *out[1:]))
            )
            self.accelerated = True
            report["review_device"] = "cuda+cpu"
        except (RuntimeError, MemoryError) as exc:
            report["review_fallback"] = type(exc).__name__
            self.release()

    def release(self):
        import torch

        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.model.get_encoder().layers.cpu()
        self.accelerated = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def read(self, wave):
        import hashlib

        key = hashlib.sha256(wave.tobytes()).digest()
        if key not in self.cache:
            try:
                self.cache[key] = self.decode(wave)
            except RuntimeError as exc:
                if not self.accelerated:
                    raise
                self.report["review_fallback"] = type(exc).__name__
                self.release()
                self.report["review_device"] = "cpu"
            if key not in self.cache:
                self.cache[key] = self.decode(wave)
        return self.cache[key]

    @timed("whisper.tt.decode")
    def decode(self, wave):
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
