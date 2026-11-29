"""Greedy and batched beam-search decoding with a KV cache."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import Transformer
from .data import BOS_ID, EOS_ID, PAD_ID


def _max_len(src: torch.Tensor, model: Transformer, a: float = 1.5, b: int = 10) -> int:
    return min(int(src.size(1) * a) + b, model.cfg.max_len - 1)


def _strip(seqs: torch.Tensor) -> list[list[int]]:
    out = []
    for row in seqs.tolist():
        row = row[1:]  # drop BOS
        if EOS_ID in row:
            row = row[: row.index(EOS_ID)]
        out.append([t for t in row if t != PAD_ID])
    return out


@torch.inference_mode()
def greedy_decode(model: Transformer, src: torch.Tensor) -> list[list[int]]:
    b = src.size(0)
    memory, src_mask = model.encode(src)
    cache = model.new_cache()
    ys = torch.full((b, 1), BOS_ID, dtype=torch.long, device=src.device)
    finished = torch.zeros(b, dtype=torch.bool, device=src.device)
    for step in range(_max_len(src, model)):
        logits = model.decode_step(ys[:, -1:], memory, src_mask, cache, step)
        nxt = logits.argmax(-1)
        nxt = nxt.masked_fill(finished, PAD_ID)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= nxt == EOS_ID
        if finished.all():
            break
    return _strip(ys)


@torch.inference_mode()
def beam_search(
    model: Transformer, src: torch.Tensor, beam_size: int = 4, length_penalty: float = 0.6
) -> list[list[int]]:
    """Batched beam search with GNMT length normalisation ((5+len)/6)^alpha."""
    if beam_size == 1:
        return greedy_decode(model, src)
    b, k = src.size(0), beam_size
    device = src.device
    memory, src_mask = model.encode(src)
    memory = memory.repeat_interleave(k, dim=0)
    src_mask = src_mask.repeat_interleave(k, dim=0)
    cache = model.new_cache()

    ys = torch.full((b * k, 1), BOS_ID, dtype=torch.long, device=device)
    scores = torch.zeros(b, k, device=device)
    scores[:, 1:] = float("-inf")  # all beams start identical; keep only one alive
    scores = scores.view(-1)
    finished = torch.zeros(b * k, dtype=torch.bool, device=device)
    lengths = torch.zeros(b * k, dtype=torch.long, device=device)
    base = (torch.arange(b, device=device) * k)[:, None]

    for step in range(_max_len(src, model)):
        logits = model.decode_step(ys[:, -1:], memory, src_mask, cache, step)
        logp = F.log_softmax(logits.float(), dim=-1)
        vocab = logp.size(-1)
        # Finished hypotheses can only be extended with EOS at zero cost.
        logp[finished] = float("-inf")
        logp[finished, EOS_ID] = 0.0

        cand = (scores[:, None] + logp).view(b, k * vocab)
        top_scores, top_idx = cand.topk(k, dim=1)
        beam_idx = torch.div(top_idx, vocab, rounding_mode="floor")
        tokens = (top_idx % vocab).view(-1)
        sel = (base + beam_idx).view(-1)

        was_finished = finished[sel]
        ys = torch.cat([ys[sel], tokens[:, None]], dim=1)
        lengths = lengths[sel] + (~was_finished).long()
        finished = was_finished | (tokens == EOS_ID)
        scores = top_scores.view(-1)
        model.reorder_cache(cache, sel)
        if finished.all():
            break

    lp = ((5.0 + lengths.float()) / 6.0) ** length_penalty
    normed = (scores / lp).view(b, k)
    best = normed.argmax(dim=1) + base.squeeze(1)
    return _strip(ys[best])
