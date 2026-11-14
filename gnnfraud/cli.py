"""Command line entry points.

  python -m gnnfraud.cli info                       # dataset summaries
  python -m gnnfraud.cli train -d amazon -m sage    # one run, prints metrics
  python -m gnnfraud.cli tune -d all -m gcn sage gatv2 mlp --trials 20 --hours 11
  python -m gnnfraud.cli final -d all -m gcn sage gatv2 mlp --seeds 5
  python -m gnnfraud.cli summary

  # ablation: best tuned CARE-GNN config, every neighbour kept, no RL
  python -m gnnfraud.cli final -d all -m care --set rl=false p_init=1.0 --tag fixed-all \
      --file care_ablation.jsonl

``tune`` and ``final`` append one JSON line per run and skip runs already on disk, so an
interrupted Kaggle session can simply be restarted (copy the results folder back first).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import random
import time
import traceback
from dataclasses import asdict, fields

import numpy as np

from .data import DATASETS, describe, load_dataset
from .engine import Config, Runner
from .models import MODELS

SPACE = {
    "hidden": [32, 64, 128],
    "layers": [1, 2, 3],
    "dropout": [0.0, 0.2, 0.5],
    "lr": [1e-2, 5e-3, 1e-3],
    "weight_decay": [0.0, 5e-4],
    "heads": [2, 4],  # GATv2 only
}
TUNED = ("hidden", "layers", "dropout", "lr", "weight_decay", "heads")
CARE_KEYS = ("lambda_sim", "rl", "rl_step", "p_init", "undersample", "relations")
DEFAULT_MODELS = ["gcn", "sage", "gatv2", "mlp", "care"]


def _key(cfg: dict) -> str:
    keep = {k: cfg[k] for k in ("dataset", "model", "seed", *TUNED, "epochs", "patience",
                                "class_weight", "batch_size", "fanout")}
    if cfg["model"] == "care":  # only for CARE, so keys of earlier runs stay the same
        keep.update({k: cfg[k] for k in CARE_KEYS})
    return hashlib.md5(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


def _overrides(pairs) -> dict:
    """``["rl=false", "p_init=1.0"]`` -> typed values for Config fields."""
    types = {f.name: str(f.type) for f in fields(Config)}
    out = {}
    for kv in pairs or []:
        k, _, v = kv.partition("=")
        if k not in types:
            raise SystemExit(f"--set: unknown config field {k!r}")
        t = types[k]
        out[k] = (v.lower() in ("1", "true", "yes") if t == "bool" else
                  int(v) if t == "int" else float(v) if t == "float" else v)
    return out


def _read(path):
    if not osp.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _append(path, rec):
    os.makedirs(osp.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _expand(ds, ms):
    ds = list(DATASETS) if ds == ["all"] else ds
    ms = list(MODELS) if ms == ["all"] else ms
    return ds, ms


def _run(data, cfg: Config, verbose=False) -> dict:
    res = Runner(data, cfg).fit(verbose=verbose)
    res["key"] = _key(res["config"])
    return res


def _short(r):
    t = r["test"]
    s = (f"val AUPRC {r['val']['auprc']:.4f} | test AUPRC {t['auprc']:.4f} "
         f"F1-fraud {t['f1_fraud']:.4f} AUROC {t['auroc']:.4f} | "
         f"{r['train_s_per_epoch']:.3f}s/ep x {r['epochs_run']}")
    if "care" in r:
        s += f" | p {r['care']['thresholds']}"
    return s


def cmd_info(a):
    for d in _expand(a.datasets, ["mlp"])[0]:
        print(describe(load_dataset(d, a.root)))


def cmd_train(a):
    data = load_dataset(a.dataset, a.root)
    kw = {f.name: getattr(a, f.name) for f in fields(Config) if getattr(a, f.name, None) is not None}
    cfg = Config(**kw)
    print(describe(data))
    print(cfg.resolved())
    r = _run(data, cfg, verbose=True)
    keys = ("val", "test", "test_at_0.5", "best_epoch", "train_s_per_epoch", "params", "peak_gpu_mb")
    print(json.dumps({k: r[k] for k in keys}, indent=1))
    if "care" in r:
        c = r["care"]
        print(f"CARE relations {c['relations']} | thresholds at best epoch {c['thresholds']} "
              f"| RL stopped at epoch {c['rl_stop_epoch']}")
    if a.save:
        _append(osp.join(a.out, "single.jsonl"), r)


def cmd_tune(a):
    path = osp.join(a.out, "tune.jsonl")
    deadline = time.time() + a.hours * 3600
    ds_list, m_list = _expand(a.datasets, a.models)
    datas = {ds: load_dataset(ds, a.root) for ds in ds_list}
    done = {r["key"] for r in _read(path)}

    def trial_list(ds, m):
        rng = random.Random(f"{ds}-{m}")  # same trial list every time -> resumable
        seen, trials = set(), []
        while len(trials) < a.trials and len(seen) < 2000:
            c = {k: rng.choice(v) for k, v in SPACE.items()}
            if m != "gatv2":
                c["heads"] = 4
            if m == "gatv2" and c["hidden"] % c["heads"]:
                continue
            s = json.dumps(c, sort_keys=True)
            if s not in seen:
                seen.add(s)
                trials.append(c)
        return trials

    plans = {(ds, m): trial_list(ds, m) for ds in ds_list for m in m_list}
    # Round-robin: trial i for every pair before trial i+1, so a time cut-off leaves
    # every pair with roughly the same number of trials.
    for i in range(a.trials):
        for (ds, m), trials in plans.items():
            if i >= len(trials):
                continue
            c = trials[i]
            cfg = Config(dataset=ds, model=m, epochs=a.epochs, patience=a.patience, **c)
            if _key(asdict(cfg.resolved())) in done:
                continue
            if time.time() > deadline:
                print("time budget reached; stopping (rerun to resume)")
                return
            try:
                r = _run(datas[ds], cfg)
            except Exception as e:  # one bad config must not kill an unattended run
                print(f"[{ds}/{m} {i + 1}/{len(trials)}] {c} FAILED: {e!r}", flush=True)
                traceback.print_exc()
                continue
            _append(path, r)
            print(f"[{ds}/{m} {i + 1}/{len(trials)}] {c} -> {_short(r)}", flush=True)


def _best(path, ds, m):
    rs = [r for r in _read(path) if r["config"]["dataset"] == ds and r["config"]["model"] == m]
    return max(rs, key=lambda r: r["val"]["auprc"]) if rs else None


def cmd_final(a):
    tpath, fpath = osp.join(a.out, "tune.jsonl"), osp.join(a.out, a.file)
    ds_list, m_list = _expand(a.datasets, a.models)
    over = _overrides(a.set)
    for ds in ds_list:
        data = load_dataset(ds, a.root)
        for m in m_list:
            b = _best(tpath, ds, m)
            if b is None:
                print(f"no tuning results for {ds}/{m}; skipping")
                continue
            done = {r["key"] for r in _read(fpath)}
            for seed in range(a.seeds):
                cfg = Config(**{**b["config"], **over, "seed": seed, "device": "auto"})
                if _key(asdict(cfg.resolved())) in done:
                    continue
                try:
                    r = _run(data, cfg)
                except Exception as e:
                    print(f"[{ds}/{m} seed {seed}] FAILED: {e!r}", flush=True)
                    traceback.print_exc()
                    continue
                if a.tag:
                    r["tag"] = a.tag
                _append(fpath, r)
                print(f"[{ds}/{m} seed {seed}] {_short(r)}", flush=True)


def cmd_refit(a):
    """Elliptic: retrain each final run (same config + seed) on all labelled steps 1-34.

    No validation data is left, so each run trains for its original best epoch and uses
    the threshold its original run picked on validation (steps 30-34). Test is untouched.
    """
    src = osp.join(a.src or a.out, "final.jsonl")
    path = osp.join(a.out, "refit.jsonl")
    base = load_dataset("elliptic", a.root)
    data = base.clone()
    lab = data.y >= 0
    data.train_mask = lab & (data.time <= 34)
    done = {r["key"] for r in _read(path)}
    runs = [r for r in _read(src)
            if r["config"]["dataset"] == "elliptic" and r["config"]["model"] in a.models]
    if not runs:
        print(f"no Elliptic runs for {a.models} in {src}")
    for r0 in runs:
        cfg = Config(**{**r0["config"], "device": "auto", "refit": True,
                        "epochs": r0["best_epoch"], "threshold": r0["test"]["threshold"]})
        if _key(asdict(cfg.resolved())) in done:
            continue
        try:
            r = _run(data, cfg)
        except Exception as e:
            print(f"[{cfg.model} seed {cfg.seed}] FAILED: {e!r}", flush=True)
            traceback.print_exc()
            continue
        r["before"] = {"test": r0["test"], "test_at_0.5": r0["test_at_0.5"]}
        _append(path, r)
        t, b = r["test"], r0["test"]
        print(f"[{cfg.model} seed {cfg.seed}] {cfg.epochs} ep | AUPRC {b['auprc']:.4f} -> {t['auprc']:.4f} "
              f"| F1-fraud {b['f1_fraud']:.4f} -> {t['f1_fraud']:.4f} "
              f"(@0.5: {r['test_at_0.5']['f1_fraud']:.4f})", flush=True)


def cmd_care_filter(a):
    """Retrain one final CARE-GNN run per dataset and measure what its filter keeps.

    For test nodes: share of same-label neighbours over all neighbours vs over the kept
    ones, per layer and relation (see care.label_agreement). Saves results/care_filter.json.
    """
    import torch

    from .care import label_agreement

    finals = [r for r in _read(osp.join(a.out, "final.jsonl"))
              if r["config"]["model"] == "care" and r["config"]["seed"] == a.seed and not r.get("tag")]
    out = {}
    for ds in _expand(a.datasets, ["care"])[0]:
        r0 = next((r for r in finals if r["config"]["dataset"] == ds), None)
        if r0 is None:
            print(f"no final CARE run for {ds} (seed {a.seed}); skipping")
            continue
        data = load_dataset(ds, a.root)
        run = Runner(data, Config(**{**r0["config"], "device": "auto"}))
        res = run.fit(verbose=False)
        y, mask = data.y.to(run.dev), data.test_mask.to(run.dev)
        stats = label_agreement(run.model, run.x, run.graph, y, mask)
        print(f"{ds}: retrained seed {a.seed}, test AUPRC {res['test']['auprc']:.4f} "
              f"(final run: {r0['test']['auprc']:.4f}), thresholds {run.model.thresholds()}")
        print(f"  {'layer':5s} {'relation':8s} {'p':>5s}   same-label share of neighbours, all -> kept")
        for l, row in enumerate(stats):
            for name, s, p in zip(run.rel_names, row, run.model.thresholds()[l]):
                fmt = lambda v: "  n/a" if v is None else f"{v:.3f}"
                print(f"  {l + 1:5d} {name:8s} {p:5.2f}   fraud nodes {fmt(s['all_1'])} -> {fmt(s['kept_1'])}"
                      f"   genuine nodes {fmt(s['all_0'])} -> {fmt(s['kept_0'])}")
        out[ds] = {"config": r0["config"], "test_auprc": res["test"]["auprc"],
                   "relations": run.rel_names, "thresholds": run.model.thresholds(), "layers": stats}
        del run
        torch.cuda.empty_cache()
    path = osp.join(a.out, "care_filter.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("saved", path)


def cmd_care_paper(a):
    """Reproduction check: CARE-GNN with the paper's settings on YelpChi/Amazon.

    The paper's configuration (1 layer, 64 dims, lr 0.01, weight decay 1e-3, lambda_1 2) is
    run twice: on the reference code's row-normalised raw features, and on our standardised
    ones. Same splits, early stopping and metrics as everything else. ``--epochs 31`` caps
    training at the reference code's 31 epochs (the best epoch is still picked on validation).
    Writes results/care_paper.jsonl, with tags paper-rownorm and paper-standard (+ "-31ep").
    """
    import copy

    import scipy.io as sio
    import torch

    from .data import _download_fraud

    path = osp.join(a.out, "care_paper.jsonl")
    done = {(r["key"], r.get("tag")) for r in _read(path)}
    for ds in a.datasets:
        data = load_dataset(ds, a.root)
        raw = torch.tensor(sio.loadmat(_download_fraud(ds, a.root))["features"].toarray(),
                           dtype=torch.float)
        variants = {"paper-rownorm": raw / (raw.sum(1, keepdim=True) + 0.01),  # utils.normalize
                    "paper-standard": data.x}
        for tag, x in variants.items():
            d = copy.copy(data)
            d.x = x
            if a.epochs != 500:
                tag += f"-{a.epochs}ep"
            for seed in range(a.seeds):
                cfg = Config(dataset=ds, model="care", hidden=64, layers=1, dropout=0.0, lr=0.01,
                             weight_decay=1e-3, seed=seed, epochs=a.epochs,
                             patience=min(50, a.epochs))
                if (_key(asdict(cfg.resolved())), tag) in done:
                    continue
                r = _run(d, cfg)
                r["tag"] = tag
                _append(path, r)
                print(f"[{ds}/{tag} seed {seed}] {_short(r)}", flush=True)


def cmd_analysis(a):
    """Milestone 3 on Elliptic: robustness + error analysis by graph structure (see analysis.py)."""
    from . import analysis

    out = osp.join(a.out, "analysis")
    base = load_dataset("elliptic", a.root)
    runs = [r for r in _read(osp.join(a.src or a.out, "refit.jsonl"))
            if r["config"]["model"] in a.models and r["config"]["seed"] < a.seeds]
    if not a.report_only:
        if not runs:
            raise SystemExit(f"no refit runs for {a.models} in {a.src or a.out}")
        analysis.run_robustness(base, runs, out, draws=a.draws, log=lambda s: print(s, flush=True))
    analysis.print_robustness(osp.join(out, "robustness.jsonl"))
    analysis.run_topology(base, out)
    analysis.make_figures(out)


def cmd_summary(a):
    rs = _read(osp.join(a.out, a.file))
    src = a.file
    if not rs and a.file == "final.jsonl":
        rs, src = _read(osp.join(a.out, "tune.jsonl")), "tune (best per pair)"
        best = {}
        for r in rs:
            k = (r["config"]["dataset"], r["config"]["model"])
            if k not in best or r["val"]["auprc"] > best[k]["val"]["auprc"]:
                best[k] = r
        rs = list(best.values())
    groups = {}
    for r in rs:
        m = r["config"]["model"] + (f"/{r['tag']}" if r.get("tag") else "")
        groups.setdefault((r["config"]["dataset"], m), []).append(r)
    w = max([6] + [len(m) for _, m in groups])
    print(f"source: {src}")
    print(f"{'dataset':9s} {'model':{w}s} {'n':>2s}  {'test AUPRC':>15s}  {'test F1-fraud':>15s}  "
          f"{'test AUROC':>15s}  {'s/epoch':>7s}  {'params':>7s}")
    for (ds, m), g in sorted(groups.items()):
        def ms(key):
            v = np.array([r["test"][key] for r in g])
            return f"{v.mean():.4f} ± {v.std():.4f}"
        sp = np.mean([r["train_s_per_epoch"] for r in g])
        print(f"{ds:9s} {m:{w}s} {len(g):2d}  {ms('auprc'):>15s}  {ms('f1_fraud'):>15s}  "
              f"{ms('auroc'):>15s}  {sp:7.3f}  {g[0]['params']:7,d}")


def main():
    p = argparse.ArgumentParser(prog="gnnfraud")
    p.add_argument("--root", default="data", help="dataset folder")
    p.add_argument("--out", default="results", help="results folder")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info")
    s.add_argument("-d", "--datasets", nargs="+", default=["all"])
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("train")
    s.add_argument("-d", "--dataset", required=True, choices=DATASETS)
    s.add_argument("-m", "--model", required=True, choices=MODELS)
    for f in fields(Config):
        if f.name in ("dataset", "model"):
            continue
        if f.name == "fanout":
            s.add_argument("--fanout", type=int, nargs="+")
        elif f.type in ("bool", bool):
            s.add_argument(f"--{f.name.replace('_', '-')}", type=lambda v: v.lower() in ("1", "true", "yes"))
        else:
            typ = {"int": int, "float": float, "str": str}[str(f.type)]
            s.add_argument(f"--{f.name.replace('_', '-')}", type=typ)
    s.add_argument("--save", action="store_true", help="append result to results/single.jsonl")
    s.set_defaults(fn=cmd_train)

    for name, fn in (("tune", cmd_tune), ("final", cmd_final)):
        s = sub.add_parser(name)
        s.add_argument("-d", "--datasets", nargs="+", default=["all"])
        s.add_argument("-m", "--models", nargs="+", default=DEFAULT_MODELS)
        if name == "tune":
            s.add_argument("--trials", type=int, default=20)
            s.add_argument("--epochs", type=int, default=500)
            s.add_argument("--patience", type=int, default=50)
            s.add_argument("--hours", type=float, default=1e9, help="stop starting new runs after this")
        else:
            s.add_argument("--seeds", type=int, default=5)
            s.add_argument("--set", nargs="+", metavar="KEY=VALUE",
                           help="override fields of the tuned config (ablations)")
            s.add_argument("--tag", default="", help="label stored with each run, shown by summary")
            s.add_argument("--file", default="final.jsonl", help="output file in --out")
        s.set_defaults(fn=fn)

    s = sub.add_parser("refit", help="Elliptic: retrain final configs on all of steps 1-34")
    s.add_argument("-m", "--models", nargs="+", default=DEFAULT_MODELS)
    s.add_argument("--src", default=None, help="folder with final.jsonl (default: --out)")
    s.set_defaults(fn=cmd_refit)

    s = sub.add_parser("care-filter", help="CARE-GNN: does the filter keep same-label neighbours?")
    s.add_argument("-d", "--datasets", nargs="+", default=["all"])
    s.add_argument("--seed", type=int, default=0, help="which final run to retrain")
    s.set_defaults(fn=cmd_care_filter)

    s = sub.add_parser("care-paper", help="CARE-GNN with the paper's settings, row-normalised vs "
                                          "standardised features (YelpChi/Amazon)")
    s.add_argument("-d", "--datasets", nargs="+", default=["yelpchi", "amazon"],
                   choices=["yelpchi", "amazon"])
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--epochs", type=int, default=500, help="31 = the reference code's training length")
    s.set_defaults(fn=cmd_care_paper)

    s = sub.add_parser("analysis", help="Elliptic: robustness + error analysis by graph structure")
    s.add_argument("-m", "--models", nargs="+", default=DEFAULT_MODELS)
    s.add_argument("--src", default=None, help="folder with refit.jsonl (default: --out)")
    s.add_argument("--seeds", type=int, default=5)
    s.add_argument("--draws", type=int, default=3, help="repeats of each random perturbation")
    s.add_argument("--report-only", action="store_true", help="only rebuild tables and figures")
    s.set_defaults(fn=cmd_analysis)

    s = sub.add_parser("summary")
    s.add_argument("--file", default="final.jsonl")
    s.set_defaults(fn=cmd_summary)

    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    a = p.parse_args()
    if a.threads:
        import torch
        torch.set_num_threads(a.threads)
    a.fn(a)


if __name__ == "__main__":
    main()
