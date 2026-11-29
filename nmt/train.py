"""Train the Transformer on Multi30k.

Features: mixed-precision (fp16 autocast + GradScaler), gradient clipping,
Adam with the inverse-square-root warmup schedule from Vaswani et al.,
label smoothing, token-bucketed batching, per-epoch validation BLEU, and
averaging of the last N epoch checkpoints.

    python -m nmt.train --epochs 40
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path

import sacrebleu
import torch
import torch.nn.functional as F

from .data import PAD_ID, collate, encode_pairs, load_multi30k, make_batches, pad, train_tokenizer
from .decoding import greedy_decode
from .model import ModelConfig, Transformer


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--artifacts-dir", default="artifacts")
    p.add_argument("--src", default="en")
    p.add_argument("--tgt", default="de")
    p.add_argument("--vocab-size", type=int, default=8000)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--enc-layers", type=int, default=3)
    p.add_argument("--dec-layers", type=int, default=3)
    p.add_argument("--d-ff", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--max-tokens", type=int, default=4096, help="tokens per batch incl. padding")
    p.add_argument("--warmup", type=int, default=1000, help="warmup steps")
    p.add_argument("--lr-factor", type=float, default=1.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0, help="max gradient L2 norm")
    p.add_argument("--avg-last", type=int, default=5, help="average last N epoch checkpoints")
    p.add_argument("--cpu-threads", type=int, help="PyTorch thread count for CPU training")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def noam_lambda(d_model: int, warmup: int, factor: float):
    def fn(step: int) -> float:
        step = max(step, 1)
        return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
    return fn


@torch.no_grad()
def evaluate(model, pairs, refs, tok, device, amp: bool) -> tuple[float, float]:
    model.eval()
    total_loss, total_tok = 0.0, 0
    for idx in make_batches(pairs, 8000, shuffle=False):
        src, tgt_in, tgt_out = collate(pairs, idx, device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(src, tgt_in)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                               ignore_index=PAD_ID, reduction="sum")
        total_loss += loss.item()
        total_tok += (tgt_out != PAD_ID).sum().item()

    hyps = [None] * len(pairs)
    for idx in make_batches(pairs, 6000, shuffle=False):
        src = pad([pairs[i][0] for i in idx], device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = greedy_decode(model, src)
        for i, h in zip(idx, out):
            hyps[i] = h
    text = tok.decode_batch(hyps, skip_special_tokens=True)
    bleu = sacrebleu.corpus_bleu(text, [refs]).score
    return total_loss / total_tok, bleu


def export(model: Transformer, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().half().cpu() for k, v in model.state_dict().items()}
    torch.save({"config": model.cfg.to_dict(), "model": state, **meta}, path)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    amp = device.type == "cuda" and not args.no_amp
    out_dir, art_dir = Path(args.out_dir), Path(args.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    data = load_multi30k(args.data_dir)
    tok_path = out_dir / "tokenizer.json"
    train_texts = [r[args.src] for r in data["train"]] + [r[args.tgt] for r in data["train"]]
    tok = train_tokenizer(train_texts, args.vocab_size, tok_path)
    train = encode_pairs(tok, data["train"], args.src, args.tgt, args.max_len // 2)
    val = encode_pairs(tok, data["val"], args.src, args.tgt, args.max_len // 2)
    val_refs = [r[args.tgt] for r in data["val"]]
    print(f"train={len(train)} val={len(val)} vocab={tok.get_vocab_size()} device={device} amp={amp}")

    cfg = ModelConfig(vocab_size=tok.get_vocab_size(), d_model=args.d_model, n_heads=args.n_heads,
                      n_enc_layers=args.enc_layers, n_dec_layers=args.dec_layers, d_ff=args.d_ff,
                      dropout=args.dropout, max_len=args.max_len, pad_id=PAD_ID)
    model = Transformer(cfg).to(device)
    print(f"parameters: {model.num_parameters() / 1e6:.1f}M")

    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, noam_lambda(cfg.d_model, args.warmup, args.lr_factor))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    log_f = open(out_dir / "train_log.jsonl", "w", encoding="utf-8")
    best_bleu, recent = -1.0, []
    meta = {"src_lang": args.src, "tgt_lang": args.tgt, "dataset": "multi30k"}
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, ep_loss, ep_tok = time.time(), 0.0, 0
        for idx in make_batches(train, args.max_tokens, shuffle=True, seed=args.seed + epoch):
            src, tgt_in, tgt_out = collate(train, idx, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt_out.reshape(-1),
                                   ignore_index=PAD_ID, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            n = (tgt_out != PAD_ID).sum().item()
            ep_loss += loss.item() * n
            ep_tok += n

        train_time = time.time() - t0
        val_loss, val_bleu = evaluate(model, val, val_refs, tok, device, amp)
        rec = {"epoch": epoch, "step": step, "train_loss": ep_loss / ep_tok, "val_loss": val_loss,
               "val_ppl": math.exp(val_loss), "val_bleu_greedy": val_bleu,
               "lr": sched.get_last_lr()[0], "grad_norm": float(gnorm),
               "train_tok_per_s": ep_tok / train_time, "epoch_s": train_time}
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

        recent.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        recent = recent[-args.avg_last:]
        if val_bleu > best_bleu:
            best_bleu = val_bleu
            export(model, out_dir / "best.pt", {**meta, "epoch": epoch, "val_bleu_greedy": val_bleu})

    # Checkpoint averaging over the last N epochs often adds ~0.5-1 BLEU.
    avg_model = copy.deepcopy(model)
    avg_state = {k: sum(s[k].float() for s in recent) / len(recent) for k in recent[0]}
    avg_model.load_state_dict(avg_state)
    _, avg_bleu = evaluate(avg_model, val, val_refs, tok, device, amp)
    print(f"best single epoch val BLEU={best_bleu:.2f}; average of last {len(recent)} = {avg_bleu:.2f}")
    if avg_bleu > best_bleu:
        export(avg_model, art_dir / "model.pt", {**meta, "epoch": "avg_last_%d" % len(recent),
                                                 "val_bleu_greedy": avg_bleu})
    else:
        shutil.copy(out_dir / "best.pt", art_dir / "model.pt")
    shutil.copy(tok_path, art_dir / "tokenizer.json")
    shutil.copy(out_dir / "train_log.jsonl", art_dir / "train_log.jsonl")
    print(f"exported inference artifacts to {art_dir}/")


if __name__ == "__main__":
    main()
