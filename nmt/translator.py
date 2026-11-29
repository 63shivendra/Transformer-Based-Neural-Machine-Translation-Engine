"""High-level inference API: text in, text out."""
from __future__ import annotations

from pathlib import Path

import torch

from .data import load_tokenizer, pad
from .decoding import beam_search
from .model import ModelConfig, Transformer


def load_model(checkpoint: str | Path, device: str | torch.device = "cpu") -> tuple[Transformer, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**ckpt["config"])
    model = Transformer(cfg)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model.to(device).eval()
    meta = {k: v for k, v in ckpt.items() if k not in ("model", "optimizer")}
    return model, meta


class Translator:
    def __init__(self, artifacts_dir: str | Path, device: str | None = None, max_batch_tokens: int = 6000):
        artifacts_dir = Path(artifacts_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load_model(artifacts_dir / "model.pt", self.device)
        self.tokenizer = load_tokenizer(artifacts_dir / "tokenizer.json")
        self.max_src_len = self.model.cfg.max_len // 2
        self.max_batch_tokens = max_batch_tokens

    @property
    def src_lang(self) -> str:
        return self.meta.get("src_lang", "en")

    @property
    def tgt_lang(self) -> str:
        return self.meta.get("tgt_lang", "de")

    def encode(self, texts: list[str]) -> list[list[int]]:
        return [e.ids[: self.max_src_len] for e in self.tokenizer.encode_batch(texts)]

    def decode_ids(self, seqs: list[list[int]]) -> list[str]:
        return self.tokenizer.decode_batch(seqs, skip_special_tokens=True)

    def translate_ids(self, src_ids: list[list[int]], beam_size: int = 4) -> list[list[int]]:
        """Length-sorted, token-budgeted batching; returns outputs in input order."""
        order = sorted(range(len(src_ids)), key=lambda i: len(src_ids[i]))
        out: list[list[int] | None] = [None] * len(src_ids)
        budget = max(1, self.max_batch_tokens // max(1, beam_size))
        i = 0
        while i < len(order):
            j, width = i, 0
            while j < len(order):
                width_j = max(width, len(src_ids[order[j]]) or 1)
                if j > i and width_j * (j - i + 1) > budget:
                    break
                width, j = width_j, j + 1
            idx = order[i:j]
            src = pad([src_ids[k] or [0] for k in idx], self.device)
            for k, hyp in zip(idx, beam_search(self.model, src, beam_size=beam_size)):
                out[k] = hyp
            i = j
        return out  # type: ignore[return-value]

    def translate(self, texts: list[str], beam_size: int = 4) -> list[str]:
        if not texts:
            return []
        return self.decode_ids(self.translate_ids(self.encode(texts), beam_size))
