"""Measure test BLEU, decoding throughput, and per-request latency.

    python -m nmt.benchmark --artifacts-dir artifacts

Writes results/metrics.json. Throughput counts generated target subword
tokens (excluding EOS) per second of wall-clock decode time.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import sacrebleu
import torch

from .data import load_multi30k
from .translator import Translator


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def bleu_and_throughput(tr: Translator, src_texts, refs, beam: int) -> dict:
    src_ids = tr.encode(src_texts)
    tr.translate_ids(src_ids[:64], beam)  # warm-up
    sync(tr.device)
    t0 = time.perf_counter()
    out_ids = tr.translate_ids(src_ids, beam)
    sync(tr.device)
    elapsed = time.perf_counter() - t0
    hyps = tr.decode_ids(out_ids)
    n_tok = sum(len(h) for h in out_ids)
    return {
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
        "sentences": len(src_texts),
        "output_tokens": n_tok,
        "seconds": round(elapsed, 3),
        "tokens_per_sec": round(n_tok / elapsed, 1),
        "sentences_per_sec": round(len(src_texts) / elapsed, 1),
    }


def latency(tr: Translator, src_texts, beam: int, n: int) -> dict:
    for s in src_texts[:20]:  # warm-up
        tr.translate([s], beam)
    times = []
    for s in src_texts[:n]:
        sync(tr.device)
        t0 = time.perf_counter()
        tr.translate([s], beam)
        sync(tr.device)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    q = lambda p: round(times[min(len(times) - 1, int(p * len(times)))], 1)
    return {"requests": len(times), "p50_ms": q(0.50), "p95_ms": q(0.95), "p99_ms": q(0.99),
            "mean_ms": round(statistics.mean(times), 1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts-dir", default="artifacts")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results/metrics.json")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--latency-requests", type=int, default=300)
    p.add_argument("--cpu-threads", type=int, default=2, help="match the deployment's vCPUs")
    args = p.parse_args()

    data = load_multi30k(args.data_dir)
    probe = Translator(args.artifacts_dir, device="cpu")
    src_lang, tgt_lang = probe.src_lang, probe.tgt_lang
    src = [r[src_lang] for r in data["test"]]
    refs = [r[tgt_lang] for r in data["test"]]

    results = {
        "model": {"parameters_m": round(probe.model.num_parameters() / 1e6, 1), **probe.model.cfg.to_dict()},
        "task": f"Multi30k test2016 {src_lang}->{tgt_lang} (sacreBLEU, detokenized, cased)",
        "beam_size": args.beam,
        "torch": torch.__version__,
        "env": {},
        "quality": {},
        "throughput": {},
        "latency_single_sentence": {},
    }

    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for dev in devices:
        if dev == "cpu":
            torch.set_num_threads(args.cpu_threads)
            label = f"cpu_{args.cpu_threads}threads"
            results["env"][label] = f"{platform.processor() or platform.machine()} ({args.cpu_threads} threads)"
        else:
            label = "gpu"
            results["env"][label] = torch.cuda.get_device_name(0)
        tr = Translator(args.artifacts_dir, device=dev)
        print(f"[{label}] beam={args.beam}: BLEU + throughput ...", flush=True)
        r = bleu_and_throughput(tr, src, refs, args.beam)
        results["quality"][f"bleu_beam{args.beam}"] = r["bleu"]
        results["quality"][f"chrf_beam{args.beam}"] = r["chrf"]
        results["throughput"][label] = r
        if dev == devices[0]:
            g = bleu_and_throughput(tr, src, refs, 1)
            results["quality"]["bleu_greedy"] = g["bleu"]
            results["throughput"][f"{label}_greedy"] = g
        print(f"[{label}] latency ...", flush=True)
        results["latency_single_sentence"][label] = latency(tr, src, args.beam, args.latency_requests)
        print(json.dumps({label: [results["throughput"][label], results["latency_single_sentence"][label]]}),
              flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
