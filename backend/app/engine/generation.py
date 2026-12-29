"""Cached generation following rasbt's gpt_with_kv_cache_optimized.py.

``generate_text_simple_cached`` mirrors the reference function name and flow:

1. prefill the prompt (chunked by the KV window if it is longer than the window),
2. loop: take the last logits, pick the next token (greedy or temperature
   sampling), append it to ``idx``, and feed ONLY that one token back through
   the model with the optimized KV cache,
3. the last generated token does not need an extra forward pass.

``ScratchLM.greedy_generate`` delegates here so the oracle's reference
continuation uses the same optimized cache path as the model.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from .kv_cache import KVCache


@torch.no_grad()
def generate_text_simple_cached(
    model,
    idx: torch.Tensor,
    max_new_tokens: int,
    context_size: Optional[int] = None,
    use_cache: bool = True,
    eos_token_ids: Optional[Sequence[int]] = None,
    temperature: float = 0.0,
    generator: Optional[torch.Generator] = None,
):
    """Return the full sequence ``idx`` extended by at most ``max_new_tokens`` tokens.

    Stops early (without including anything after it) as soon as an EOS token is
    sampled/argmaxed; the EOS token itself is kept in the output, matching the
    thesis ``m_eff`` rule (steps after EOS are ignored).
    """
    model.eval()
    eos = {int(e) for e in (eos_token_ids or [])}
    idx = idx.clone()
    ctx_len = int(context_size or getattr(model, "context_length", 4096))
    window = min(ctx_len, idx.shape[1]) + max(0, int(max_new_tokens) - 1)
    if window > ctx_len:
        raise ValueError("prompt and continuation exceed the supported context")
    do_sample = temperature is not None and float(temperature) > 0.0

    with torch.no_grad():
        if use_cache:
            cache = KVCache(model.n_layers, window_size=window)
            input_tokens = idx[:, -ctx_len:]
            chunk = max(1, min(input_tokens.shape[1], window))
            logits = None
            for i in range(0, input_tokens.shape[1], chunk):
                part = input_tokens[:, i:i + chunk]
                logits = model(part, cache=cache, keep_last=1)["logits"]
            for step in range(int(max_new_tokens)):
                last = logits[:, -1, :].float()
                if do_sample:
                    probs = torch.softmax(last / float(temperature), dim=-1)
                    next_idx = torch.multinomial(probs, 1, generator=generator)
                else:
                    next_idx = last.argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx.to(idx.dtype)], dim=1)
                if eos and int(next_idx[0]) in eos:
                    break
                if step + 1 < int(max_new_tokens):
                    logits = model(next_idx.to(idx.dtype), cache=cache)["logits"]
        else:
            for _ in range(int(max_new_tokens)):
                logits = model(idx[:, -ctx_len:])["logits"]
                last = logits[:, -1, :].float()
                if do_sample:
                    probs = torch.softmax(last / float(temperature), dim=-1)
                    next_idx = torch.multinomial(probs, 1, generator=generator)
                else:
                    next_idx = last.argmax(dim=-1, keepdim=True)
                idx = torch.cat([idx, next_idx.to(idx.dtype)], dim=1)
                if eos and int(next_idx[0]) in eos:
                    break
    return idx
