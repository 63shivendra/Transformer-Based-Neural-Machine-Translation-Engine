"""Dataset download, BPE tokenizer training, and token-bucketed batching."""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3

DATASET_REPO = "bentrevett/multi30k"  # Multi30k (WMT16 multimodal task 1), en-de
DATASET_REVISION = "4589883f3d09d4ef6361784e03f0ead219836469"
SPLITS = ("train", "val", "test")  # test = test2016 (1,000 sentences)


def load_multi30k(data_dir: str | Path) -> dict[str, list[dict]]:
    from huggingface_hub import hf_hub_download

    data_dir = Path(data_dir)
    out = {}
    for split in SPLITS:
        path = hf_hub_download(
            DATASET_REPO, f"{split}.jsonl", repo_type="dataset", revision=DATASET_REVISION, local_dir=data_dir
        )
        with open(path, encoding="utf-8") as f:
            out[split] = [json.loads(line) for line in f if line.strip()]
    return out


def train_tokenizer(texts: list[str], vocab_size: int, path: str | Path) -> Tokenizer:
    """Joint (shared source/target) byte-pair-encoding tokenizer."""
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, min_frequency=2)
    tok.train_from_iterator(texts, trainer)
    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i, f"special token {t} has unexpected id"
    tok.save(str(path))
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_pairs(tok: Tokenizer, rows: list[dict], src_lang: str, tgt_lang: str, max_len: int):
    src = [e.ids for e in tok.encode_batch([r[src_lang] for r in rows])]
    tgt = [e.ids for e in tok.encode_batch([r[tgt_lang] for r in rows])]
    return [(s[:max_len], t[: max_len - 2]) for s, t in zip(src, tgt)]


def make_batches(pairs, max_tokens: int, shuffle: bool, seed: int = 0) -> list[list[int]]:
    """Group sentences of similar length so each batch has <= max_tokens (incl. padding)."""
    rng = random.Random(seed)
    lens = [(len(s), len(t) + 2) for s, t in pairs]
    order = sorted(range(len(pairs)), key=lambda i: (lens[i][1] + (rng.random() if shuffle else 0), lens[i][0]))
    batches, cur, cur_max = [], [], 0
    for i in order:
        longest = max(lens[i])
        new_max = max(cur_max, longest)
        if cur and new_max * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, new_max = [], longest
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def pad(seqs: list[list[int]], device) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device, non_blocking=True)


def collate(pairs, idx: list[int], device):
    src = pad([pairs[i][0] for i in idx], device)
    tgt = pad([[BOS_ID] + pairs[i][1] + [EOS_ID] for i in idx], device)
    return src, tgt[:, :-1], tgt[:, 1:]
