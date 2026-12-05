"""Tables for the dropout / residual / normalisation ablation (README section of the same name).

Each variant is the tuned config with one change, 3 seeds, from results/sweep_tricks_<ds>.jsonl.
Baselines come from results/sweep_depth_<ds>.jsonl: the tuned-depth runs (tag layers-<L>)
and the 8-layer runs (tag layers-8), same GPU and code path.

Run from the repo root:
    python scripts/tricks_summary.py          README tables: test AUPRC (validation AUPRC);
                                              bold = what validation would pick for that model
    python scripts/tricks_summary.py --long   per-dataset tables with std over seeds and Δ vs baseline
"""
import collections
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, ".")
from gnnfraud.cli import _best  # noqa: E402

DS = ("elliptic", "yelpchi", "amazon")
DS_NAME = {"elliptic": "Elliptic", "yelpchi": "YelpChi", "amazon": "Amazon"}
MODELS = ("mlp", "gcn", "sage", "gatv2")
DEEP = ("gcn", "sage")  # 8-layer rows (GATv2 at 8 layers: out of memory / too slow)
NAME = {"mlp": "MLP", "gcn": "GCN", "sage": "GraphSAGE", "gatv2": "GATv2"}
TRICKS = (("+ residual", "residual"), ("+ BatchNorm", "batchnorm"), ("+ LayerNorm", "layernorm"))
DEEP_ROWS = (("plain", None), ("+ residual", "layers-8-residual"),
             ("+ BatchNorm", "layers-8-batchnorm"), ("+ residual + BatchNorm", "layers-8-res-bn"))


def load(path):
    out = collections.defaultdict(list)
    if osp.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[(r["config"]["model"], r.get("tag"))].append(r)
    return out


def mean(runs, split="test"):
    return float(np.mean([r[split]["auprc"] for r in runs]))


def std(runs, split="test"):
    return float(np.std([r[split]["auprc"] for r in runs]))


def collect():
    """{(ds, model): [(label, runs, is_tuned)]} at tuned depth, and {(ds, model): [(label, runs)]} at 8."""
    tuned, deep, cfg = {}, {}, {}
    for ds in DS:
        depth = load(f"results/sweep_depth_{ds}.jsonl")
        tricks = load(f"results/sweep_tricks_{ds}.jsonl")
        for m in MODELS:
            c = _best("results/tune.jsonl", ds, m)["config"]
            cfg[ds, m] = c
            base = depth.get((m, f"layers-{c['layers']}"), [])
            rows = []
            for v in (0, 0.2, 0.5):
                if abs(v - c["dropout"]) < 1e-9:
                    rows.append((f"dropout {v:g}", base, True))
                else:
                    rows.append((f"dropout {v:g}", tricks.get((m, f"dropout-{v}"), []), False))
            rows += [(label, tricks.get((m, tag), []), False) for label, tag in TRICKS]
            tuned[ds, m] = rows
            if m in DEEP:
                deep[ds, m] = [(label, depth.get((m, "layers-8"), []) if tag is None
                                else tricks.get((m, tag), [])) for label, tag in DEEP_ROWS]
    return tuned, deep, cfg


def readme(tuned, deep, cfg):
    hdr = "| Test AUPRC (validation) | " + " | ".join(DS_NAME[d] for d in DS) + " |"
    sep = "|---|" + "---|" * len(DS)
    print("Tuned depth. `*` = tuned value; bold = highest validation AUPRC for that model.\n")
    print("| Layers · tuned dropout | " + " | ".join(DS_NAME[d] for d in DS) + " |")
    print(sep)
    for m in MODELS:
        cells = [f"{cfg[d, m]['layers']} · {cfg[d, m]['dropout']:g}" for d in DS]
        print(f"| {NAME[m]} | " + " | ".join(cells) + " |")
    print()
    print(hdr)
    print(sep)
    for m in MODELS:
        labels = [r[0] for r in tuned[DS[0], m]]
        picks = {}
        for d in DS:
            done = [(mean(runs, "val"), lab) for lab, runs, _ in tuned[d, m] if runs]
            complete = all(runs for _, runs, _ in tuned[d, m])
            picks[d] = max(done)[1] if done and complete else None
        for i, lab in enumerate(labels):
            cells = []
            for d in DS:
                _, runs, is_tuned = tuned[d, m][i]
                if not runs:
                    cells.append("running")
                    continue
                s = f"{mean(runs):.3f}{'*' if is_tuned else ''} ({mean(runs, 'val'):.3f})"
                cells.append(f"**{s}**" if picks[d] == lab else s)
            print(f"| {NAME[m] + ' · ' if i == 0 else ''}{lab} | " + " | ".join(cells) + " |")
    print("\n8 layers (where plain GCN over-smooths).\n")
    print(hdr)
    print(sep)
    for m in DEEP:
        for i, (lab, _) in enumerate(DEEP_ROWS):
            cells = []
            for d in DS:
                runs = deep[d, m][i][1]
                cells.append(f"{mean(runs):.3f} ({mean(runs, 'val'):.3f})" if runs else "running")
            print(f"| {NAME[m] + ' · ' if i == 0 else ''}{lab} | " + " | ".join(cells) + " |")


def long(tuned, deep):
    for d in DS:
        print(f"\n### {DS_NAME[d]} (tuned depth)\n")
        print("| Model | Variant | Test AUPRC | Val AUPRC | Δ test vs tuned |")
        print("|---|---|---|---|---|")
        for m in MODELS:
            base = next(runs for _, runs, t in tuned[d, m] if t)
            for lab, runs, is_tuned in tuned[d, m]:
                if not runs:
                    print(f"| {NAME[m]} | {lab} | – | – | – |")
                    continue
                delta = "" if is_tuned else f"{mean(runs) - mean(base):+.3f}"
                print(f"| {NAME[m]} | {lab}{' (tuned)' if is_tuned else ''} | "
                      f"{mean(runs):.3f} ± {std(runs):.3f} | {mean(runs, 'val'):.3f} | {delta} |")
        print(f"\n### {DS_NAME[d]} (8 layers)\n")
        print("| Model | Variant | Test AUPRC | Val AUPRC | Δ test vs plain 8 layers |")
        print("|---|---|---|---|---|")
        for m in DEEP:
            base = deep[d, m][0][1]
            for i, (lab, runs) in enumerate(deep[d, m]):
                if not runs:
                    print(f"| {NAME[m]} | {lab} | – | – | – |")
                    continue
                delta = "" if i == 0 else f"{mean(runs) - mean(base):+.3f}"
                print(f"| {NAME[m]} | {lab} | {mean(runs):.3f} ± {std(runs):.3f} | "
                      f"{mean(runs, 'val'):.3f} | {delta} |")


def main():
    tuned, deep, cfg = collect()
    long(tuned, deep) if "--long" in sys.argv else readme(tuned, deep, cfg)
    missing = [f"{d}/{m}/{lab}" for (d, m), rows in tuned.items() for lab, runs, _ in rows if not runs]
    missing += [f"{d}/{m}/8L/{lab}" for (d, m), rows in deep.items() for lab, runs in rows if not runs]
    if missing:
        print(f"\nmissing ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
