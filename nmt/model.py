"""Transformer encoder-decoder for NMT, implemented from scratch in PyTorch.

Follows "Attention Is All You Need" (Vaswani et al., 2017) with two common
modernisations: pre-layer-norm residual blocks (more stable training) and a
shared source/target embedding tied to the output projection.

Incremental decoding uses a key/value cache so each generated token costs one
decoder step over a single position instead of re-running the whole prefix.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 512
    n_heads: int = 8
    n_enc_layers: int = 3
    n_dec_layers: int = 3
    d_ff: int = 2048
    dropout: float = 0.1
    max_len: int = 256
    pad_id: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[offset : offset + x.size(1)].to(x.dtype)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product attention over `n_heads` parallel subspaces.

    `mask` is a boolean tensor broadcastable to (B, H, Tq, Tk); True = attend.
    `cache` (a dict) enables incremental decoding: for self-attention new keys and
    values are appended; for cross-attention (`static_kv=True`) they are computed
    once from the encoder memory and reused.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, T, d_k)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        cache: dict | None = None,
        static_kv: bool = False,
    ) -> torch.Tensor:
        b, tq, _ = query.shape
        q = self._split_heads(self.q_proj(query))

        if static_kv and cache is not None and "k" in cache:
            k, v = cache["k"], cache["v"]
        else:
            k = self._split_heads(self.k_proj(key))
            v = self._split_heads(self.v_proj(value))
            if cache is not None:
                if not static_kv and "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, tq, self.n_heads * self.d_k)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.dropout(self.attn(h, h, h, src_mask))
        x = x + self.dropout(self.ff(self.ln2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.ln3 = nn.LayerNorm(cfg.d_model)
        self.ff = FeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor | None,
        cache: dict | None = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.dropout(
            self.self_attn(h, h, h, tgt_mask, cache=None if cache is None else cache["self"])
        )
        h = self.ln2(x)
        x = x + self.dropout(
            self.cross_attn(
                h, memory, memory, src_mask,
                cache=None if cache is None else cache["cross"], static_kv=True,
            )
        )
        x = x + self.dropout(self.ff(self.ln3(x)))
        return x


def causal_mask(t: int, device: torch.device) -> torch.Tensor:
    """Lower-triangular boolean mask: position i may attend to positions <= i."""
    return torch.ones(t, t, dtype=torch.bool, device=device).tril()


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos = PositionalEncoding(cfg.d_model, cfg.max_len)
        self.emb_dropout = nn.Dropout(cfg.dropout)
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_enc_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_dec_layers))
        self.enc_ln = nn.LayerNorm(cfg.d_model)
        self.dec_ln = nn.LayerNorm(cfg.d_model)
        self.scale = math.sqrt(cfg.d_model)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, p in self.named_parameters():
            if p.dim() > 1 and "embed" not in name:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()

    def _embed(self, tokens: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return self.emb_dropout(self.pos(self.embed(tokens) * self.scale, offset))

    def _project(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.embed.weight)  # weight tying

    def encode(self, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_mask = (src != self.cfg.pad_id)[:, None, None, :]  # (B,1,1,S)
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_ln(x), src_mask

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        t = tgt.size(1)
        tgt_mask = (tgt != self.cfg.pad_id)[:, None, None, :] & causal_mask(t, tgt.device)[None, None]
        x = self._embed(tgt)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self._project(self.dec_ln(x))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    # ---- incremental decoding -------------------------------------------------
    def new_cache(self) -> list[dict]:
        return [{"self": {}, "cross": {}} for _ in self.decoder]

    @staticmethod
    def reorder_cache(cache: list[dict], index: torch.Tensor) -> None:
        for layer in cache:
            for kind in ("self", "cross"):
                for name in ("k", "v"):
                    if name in layer[kind]:
                        layer[kind][name] = layer[kind][name].index_select(0, index)

    def decode_step(
        self,
        tokens: torch.Tensor,  # (B, 1) last generated token
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        cache: list[dict],
        step: int,
    ) -> torch.Tensor:
        x = self._embed(tokens, offset=step)
        for layer, layer_cache in zip(self.decoder, cache):
            x = layer(x, memory, src_mask, None, cache=layer_cache)
        return self._project(self.dec_ln(x))[:, -1]  # (B, V)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
