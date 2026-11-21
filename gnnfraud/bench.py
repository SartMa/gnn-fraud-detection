"""Efficiency benchmark: every model on the same GPU, one at a time.

The s/epoch figures in tune/final.jsonl come from two GPUs (Kaggle T4 for MLP/GCN/SAGE/
GATv2, a laptop RTX 4070 for CARE-GNN), and some CARE checks shared the GPU. This times
each model's tuned configuration (optionally at other depths) on one idle GPU:

    python -m gnnfraud.bench                                  # tuned configs, all models
    python -m gnnfraud.bench -m gcn sage care --layers 1 2 3 4 8

Per run: median training time per epoch (after warm-up), test-set inference time, peak GPU
memory and trainable parameters. Each model runs the way it was trained: full batch,
except GATv2 on YelpChi/Amazon, which uses neighbour sampling (needs pyg_lib). Failures
such as running out of memory are recorded rather than skipped. Appends to
results/bench.jsonl.
"""
from __future__ import annotations

import argparse
import os.path as osp
import time

import numpy as np
import torch

from .cli import _append, _best, _expand
from .data import load_dataset
from .engine import Config, Runner
from .models import count_params


def bench_one(data, cfg: Config, epochs: int, warmup: int) -> dict:
    run = Runner(data, cfg)
    dev = run.dev
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        run._train_epoch()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(epochs):
        sync()
        t0 = time.perf_counter()
        run._train_epoch()
        sync()
        times.append(time.perf_counter() - t0)
    infer = []
    for _ in range(3):
        sync()
        t0 = time.perf_counter()
        run.predict(data.test_mask)
        sync()
        infer.append(time.perf_counter() - t0)
    return {
        "s_per_epoch": float(np.median(times)),
        "infer_s": float(np.median(infer)),
        "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None,
        "params": count_params(run.model),
    }


def main():
    p = argparse.ArgumentParser(prog="gnnfraud.bench")
    p.add_argument("--root", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("-d", "--datasets", nargs="+", default=["all"])
    p.add_argument("-m", "--models", nargs="+", default=["mlp", "gcn", "sage", "gatv2", "care"])
    p.add_argument("--layers", type=int, nargs="+", default=None, help="default: tuned depth")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    a = p.parse_args()

    path = osp.join(a.out, "bench.jsonl")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    ds_list, m_list = _expand(a.datasets, a.models)
    for ds in ds_list:
        data = load_dataset(ds, a.root)
        for m in m_list:
            b = _best(osp.join(a.out, "tune.jsonl"), ds, m)
            if b is None:
                print(f"no tuned config for {ds}/{m}; skipping")
                continue
            for L in (a.layers or [b["config"]["layers"]]):
                cfg = Config(**{**b["config"], "layers": L, "seed": 0, "device": "auto"})
                rec = {"dataset": ds, "model": m, "layers": L, "hidden": cfg.hidden,
                       "tuned_layers": b["config"]["layers"], "gpu": gpu,
                       "batch_size": cfg.resolved().batch_size, "epochs_timed": a.epochs}
                try:
                    rec.update(bench_one(data, cfg, a.epochs, a.warmup))
                    msg = (f"{rec['s_per_epoch']:.4f} s/epoch | infer {rec['infer_s']:.4f} s | "
                           f"peak {rec['peak_gpu_mb']:.0f} MB | {rec['params']:,} params")
                except torch.cuda.OutOfMemoryError:
                    rec["error"] = "out of GPU memory (full batch)"
                    msg = rec["error"]
                except Exception as e:  # record, keep going
                    rec["error"] = repr(e)[:200]
                    msg = rec["error"]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _append(path, rec)
                print(f"[{ds}/{m} L={L}] {msg}", flush=True)


if __name__ == "__main__":
    main()
