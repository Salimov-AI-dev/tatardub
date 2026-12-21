"""Bounded reference-only VoxCPM2 batches for pinned runtime 2.0.3."""

from collections import defaultdict
from contextlib import contextmanager
import os
from model_time import timed


def batches(lengths, size=2):
    """Never pad the attention prefix or silently move an item's result."""
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        if length is not None:
            groups[length].append(i)
    for ids in groups.values():
        for start in range(0, len(ids) - 1, size):
            yield ids[start : start + size]


@contextmanager
def row_stops(model, count, torch, minimum):
    # The upstream loop only reads the first row's stop flag. Keep the loop
    # alive until every row has finished and crop each latent before decoding.
    lengths = [None] * count
    step = 0

    def stop(module, inputs, logits):
        nonlocal step
        if step > minimum:
            for i, flag in enumerate(logits.argmax(-1).tolist()):
                if lengths[i] is None and flag == 1:
                    lengths[i] = step + 1
        step += 1
        result = torch.zeros_like(logits)
        result[0, int(all(lengths))] = 1
        return result

    handle = model.stop_head.register_forward_hook(stop)
    try:
        yield lengths
    finally:
        handle.remove()


def generate_pairs(model, trials, prompts, turns, report):
    results = {}
    if os.getenv("TATARDUB_ANADIL_BATCH") != "2" or model.device != "cuda+cpu":
        return results
    inputs = [
        (trial["tt"], prompts[t["speaker"]], 1729 + 10 * i)
        for i, (trial, t) in enumerate(zip(trials, turns, strict=True))
    ]
    lengths = [
        None
        if "pause_after" in trials[i]
        else len(model.model.text_tokenizer(text)) + len(ref["ref_audio_feat"])
        for i, (text, ref, _) in enumerate(inputs)
    ]
    for pair in batches(lengths):
        try:
            waves = paired(model, [inputs[i] for i in pair])
        except (ValueError, RuntimeError) as exc:
            report["batch_fallback"] = type(exc).__name__
            if isinstance(exc, RuntimeError):
                break
        else:
            results.update(zip(pair, waves, strict=True))
    report["paired_turns"] = len(results)
    return results


@timed("anadil.pair")
def paired(model, requests):
    """Experimental joint decoding. Any unfinished row goes to ordinary synthesis."""
    from anadil_trial import PARAMETERS

    torch = model.torch
    net = model.model
    if len(requests) != 2 or model.device != "cuda+cpu":
        raise ValueError("Expected a CUDA pair")
    rows = []
    with torch.inference_mode():
        for text, ref, seed in requests:
            model.validate_text(text)
            tokens = torch.LongTensor([*net.text_tokenizer(text), net.audio_start_token])
            prefix, feats, tm, am = net._make_ref_prefix(ref["ref_audio_feat"], tokens.device)
            rows.append(
                (
                    torch.cat((prefix, tokens)),
                    torch.cat((tm, tm.new_ones(len(tokens)))),
                    torch.cat((feats, feats.new_zeros((len(tokens), *feats.shape[1:])))),
                    torch.cat((am, am.new_zeros(len(tokens)))),
                )
            )
        if len(rows[0][0]) != len(rows[1][0]) or len(rows[0][0]) + PARAMETERS["max_len"] > 1024:
            raise ValueError("Incompatible prefix lengths")
        # A joint draw differs from sequential RNG. Opt in only for evaluation.
        torch.manual_seed(requests[0][2] * 65537 + requests[1][2])
        lms = (net.base_lm, net.residual_lm)
        old = [lm.kv_cache for lm in lms]
        try:
            for lm in lms:
                lm.setup_cache(2, 1024, "cuda", torch.float16)
            with row_stops(net, 2, torch, PARAMETERS["min_len"]) as ends:
                args = [torch.stack(col).cuda() for col in zip(*rows, strict=True)]
                args[2] = args[2].half()
                latent, _ = net.inference(
                    *args,
                    min_len=PARAMETERS["min_len"],
                    max_len=PARAMETERS["max_len"],
                    inference_timesteps=model.steps,
                    cfg_value=PARAMETERS["cfg_value"],
                )
        finally:
            for lm, cache in zip(lms, old, strict=True):
                lm.kv_cache = cache
        outputs = []
        for i, end in enumerate(ends):
            limit = min(PARAMETERS["max_len"], 6 * len(net.text_tokenizer(requests[i][0])) + 10)
            if not end or end >= limit:
                raise ValueError("Unfinished batch item")
            wav = net.audio_vae.decode(
                latent[i : i + 1, :, : end * net.patch_size].contiguous().float()
            )
            outputs.append(model.samples(wav[0, 0].cpu().numpy(), end))
        return outputs
