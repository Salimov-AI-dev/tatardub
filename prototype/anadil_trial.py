"""Direct Tatar speech with the pinned Anadil adapter and in-memory Russian references."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tatardub_lab.benchmark import MemorySampler, atomic_json

from fetch import CACHE
from fetch_trial import FILES, check, local_path
from quality_set import check_folder, initialize, read
from voice_study import save
from voices import RATE, resample
from model_time import timed

PARAMETERS = {
    "cfg_value": 2.0,
    "inference_timesteps": 10,
    "min_len": 2,
    "max_len": 85,
    "retry_badcase": False,
}
RUNTIME = CACHE / "voxcpm-runtime"


class Anadil:
    @timed("anadil.load")
    def __init__(self, *, gpu: bool = False):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(RUNTIME))
        from importlib.metadata import version
        import torch
        from safetensors.torch import load_file
        from transformers import LlamaTokenizerFast
        from voxcpm.model.voxcpm2 import VoxCPM2Model, LoRAConfig, VoxCPMConfig, AudioVAEV2

        if version("voxcpm") != "2.0.3":
            raise RuntimeError("Use the pinned VoxCPM runtime")
        torch.set_num_threads(8)
        torch.manual_seed(42)
        self.torch = torch
        check("voice")
        base = local_path(FILES[-1]).parent
        tokenizer = LlamaTokenizerFast.from_pretrained(base, local_files_only=True)
        config = VoxCPMConfig.model_validate_json(
            (base / "config.json").read_text(encoding="utf-8")
        )
        # This CPU does not have native bfloat16 instructions. Preserve the cached weights.
        config.dtype = "float32"
        lora = LoRAConfig(**read(local_path(FILES[1]))["lora_config"])
        vae = AudioVAEV2(config=config.audio_vae_config)
        weights = torch.load(base / "audiovae.pth", map_location="cpu", weights_only=True)
        vae.load_state_dict(weights.get("state_dict", weights), strict=True)
        del weights
        self.model = VoxCPM2Model(config, tokenizer, vae, lora, device="cpu")
        base_weights = load_file(str(base / "model.safetensors"), device="cpu")
        missing, extra = self.model.load_state_dict(base_weights, strict=False)
        del base_weights
        if extra or any(not (k.startswith("audio_vae.") or ".lora_" in k) for k in missing):
            raise ValueError("VoxCPM2 checkpoint does not match the model")
        loaded, skipped = self.model.load_lora_weights(str(local_path(FILES[2])))
        if skipped or not loaded or set(loaded) != {k for k in missing if ".lora_" in k}:
            raise ValueError("Anadil LoRA failed to load completely")
        self.adapter_count = len(loaded)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = "cpu"
        self.steps = PARAMETERS["inference_timesteps"]
        if gpu and torch.cuda.is_available():
            self.offload()

    def offload(self):
        """Keep the VAE and the embedding table on CPU. Bound cache to short turns."""
        torch = self.torch
        model = self.model
        # Only token lookup needs this table. The decoder consumes its output on GPU.
        embedding = model.base_lm.embed_tokens
        model.base_lm.embed_tokens = torch.nn.Identity()
        for name, module in model.named_children():
            if name != "audio_vae":
                module.to(device="cuda", dtype=torch.float16)
        model.base_lm.embed_tokens = embedding
        embedding.register_forward_pre_hook(lambda module, args: (args[0].cpu(),))
        embedding.register_forward_hook(
            lambda module, args, out: out.to("cuda", dtype=torch.float16)
        )
        vae = model.audio_vae
        decode = vae.decode
        vae.decode = lambda latent: decode(latent.cpu())
        model.device = "cuda"
        model.config.dtype = "float16"
        for lm in (model.base_lm, model.residual_lm):
            lm.setup_cache(1, 1024, "cuda", torch.float16)
        self.device = "cuda+cpu"

    def park(self, parked):
        """Temporarily move the same weights, preserving their dtype and hooks."""
        if self.device != "cuda+cpu":
            return
        model = self.model
        embedding = model.base_lm.embed_tokens
        model.base_lm.embed_tokens = self.torch.nn.Identity()
        try:
            for name, module in model.named_children():
                if name != "audio_vae":
                    module.to("cpu" if parked else "cuda")
        finally:
            model.base_lm.embed_tokens = embedding
        if parked:
            self.torch.cuda.empty_cache()

    @timed("anadil.reference")
    def reference(self, x: np.ndarray) -> dict:
        torch = self.torch
        vae = self.model.audio_vae
        wave = torch.from_numpy(resample(x, RATE, vae.sample_rate))[None]
        patch = self.model.patch_size
        with torch.inference_mode():
            aligned = torch.nn.functional.pad(wave, (0, -wave.shape[-1] % (patch * vae.chunk_size)))
            z = vae.encode(aligned, vae.sample_rate)
            if not torch.isfinite(z).all():
                raise ValueError("Invalid reference features")
            return {
                "mode": "reference",
                "ref_audio_feat": z.view(vae.latent_dim, -1, patch).permute(1, 2, 0),
            }

    def validate_text(self, text):
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if self.tokenizer.decode(tokens) != text:
            raise ValueError("Tokenizer changed the Tatar spelling")

    @timed("anadil.speak")
    def speak(self, text: str, ref: dict, seed: int) -> np.ndarray:
        self.validate_text(text)
        self.torch.manual_seed(seed)
        wav, _, features = self.model.generate_with_prompt_cache(
            target_text=text, prompt_cache=ref, **{**PARAMETERS, "inference_timesteps": self.steps}
        )
        return self.samples(wav.squeeze(0).numpy(), len(features))

    def samples(self, samples, length):
        if (
            length >= PARAMETERS["max_len"]
            or samples.ndim != 1
            or not np.isfinite(samples).all()
            or len(samples) < 0.12 * self.model.sample_rate
            or np.std(samples) < 0.001
        ):
            raise ValueError("Check silent, truncated or invalid speech")
        return resample(samples, self.model.sample_rate, RATE)


def cut_edges(audio: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Only trim silence at a marked join; retain soft consonants and all internal pauses."""
    active = np.flatnonzero(abs(audio) > abs(audio).max() * 0.01)
    if not len(active):
        raise ValueError("Silent phrase")
    lead = min(int(active[0]), round(0.025 * RATE))
    tail = min(len(audio) - int(active[-1]) - 1, round(0.025 * RATE))
    return audio[active[0] - lead : active[-1] + 1 + tail], lead, tail


def synthesize(model: Anadil, ref: dict, trial: dict, seed: int, split: bool) -> np.ndarray:
    text = trial["tt"]
    if split:
        first = trial["pause_after"]
        if (
            not text.startswith(first)
            or not text[len(first) :].strip()
            or not 0.1 <= trial["pause_s"] <= 0.55
        ):
            raise ValueError("Invalid internal pause")
        left, _, tail = cut_edges(model.speak(first, ref, seed))
        right, lead, _ = cut_edges(model.speak(text[len(first) :].strip(), ref, seed + 1))
        gap = round(trial["pause_s"] * RATE) - tail - lead
        return np.concatenate([left, np.zeros(gap, dtype="f"), right])
    return model.speak(text, ref, seed)


def run(folders: list[Path]) -> None:
    for folder in folders:
        check_folder(folder)
    with MemorySampler() as memory:
        start = time.perf_counter()
        model = Anadil()
        settings = {
            "model": "VoxCPM2 + Anadil",
            "runtime": "voxcpm 2.0.3",
            "sample_rate": model.model.sample_rate,
            "device": "cpu",
            "dtype": "float32",
            "parameters": PARAMETERS,
            "lora_tensors": model.adapter_count,
            "weights": [a["digest"] for a in FILES[1:]],
            "output_rate": RATE,
        }
        load_seconds = round(time.perf_counter() - start, 3)
        print("Loaded", model.adapter_count, "adapter tensors", load_seconds, flush=True)
        for folder in folders:
            data, refs = initialize(folder)
            prompts = {i: model.reference(x) for i, x in refs.items()}
            path = folder / "anadil.json"
            report = read(path) if path.exists() else {"settings": settings, "rows": {}}
            if report["settings"] != settings:
                raise ValueError("Different speech configuration")
            for i, t in enumerate(data["trials"]):
                for split in [False, True] if "pause_after" in t else [False]:
                    check_folder(folder)
                    key = t["id"] + ("-pause" if split else "")
                    prev = report["rows"].get(key, {})
                    seed = 1729 + 10 * i
                    row = {
                        "tt": t["tt"],
                        "speaker": t["speaker"],
                        "seed": seed,
                        "attempts": prev.get("attempts", 0) + 1,
                    }
                    row["reference_hash"] = hashlib.sha256(refs[t["speaker"]].tobytes()).hexdigest()
                    if split:
                        row.update(pause_s=t["pause_s"], second_seed=seed + 1)
                    if prev.get("wav") and (folder / prev["wav"]).is_file():
                        if any(prev.get(k) != v for k, v in row.items() if k != "attempts"):
                            raise ValueError("Changed speech input")
                        continue
                    begin = time.perf_counter()
                    try:
                        wave = synthesize(model, prompts[t["speaker"]], t, seed, split)
                        check_folder(folder)
                        name = key + "-anadil.wav"
                        tmp = folder / (key + ".tmp.wav")
                        save(tmp, wave)
                        if sf.info(tmp).frames != len(wave):
                            raise IOError("Truncated WAV")
                        os.replace(tmp, folder / name)
                        row.update(wav=name, seconds=round(len(wave) / RATE, 4))
                    except ValueError as exc:
                        row["error"] = str(exc)
                    row["elapsed"] = round(time.perf_counter() - begin, 3)
                    if row.get("seconds"):
                        row["rtf"] = round(row["elapsed"] / row["seconds"], 3)
                    report["rows"][key] = row
                    report.update(
                        load_seconds=load_seconds,
                        peak_rss=memory.peak,
                        inference_seconds=round(
                            sum(x["elapsed"] for x in report["rows"].values()), 3
                        ),
                    )
                    check_folder(folder)
                    atomic_json(path, report)
                    print(
                        key, row["elapsed"], row.get("seconds"), row.get("error", "ok"), flush=True
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--voice-consent", action="store_true", required=True)
    parser.add_argument("--private-research", action="store_true", required=True)
    args = parser.parse_args()
    run([f.resolve() for f in args.folders])
