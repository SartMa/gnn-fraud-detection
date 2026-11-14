"""Milestone 3: two analyses on Elliptic (the largest dataset), across every model.

Both use the refit models (train on steps 1-34, test on 35-49). Each run in
results/refit.jsonl is retrained with the same config, seed, epoch count and threshold;
the analysis then only changes what the trained model sees at test time.

1. Robustness. The trained model scores the test nodes again on a perturbed input:
     edge_drop  f   remove a fraction f of all (undirected) edges; f = 1 leaves no graph
     camo_edges k   every test fraud node gets k new edges to random licit transactions of
                    the same time step: the edge camouflage of the project title
     feat_noise s   Gaussian noise with std s added to every node's (standardised) features
     feat_camo  a   test fraud features moved a of the way to the mean licit training
                    features: feature camouflage. a = 1 makes them all identical
   Random perturbations are drawn ``draws`` times. The threshold stays the refit one.

2. Error analysis by graph structure. Test nodes are grouped by degree and by the labels
   of their labelled neighbours (none labelled / none share the node's label / mixed / all
   share it). Per group: fraud recall, licit false-positive rate and AUPRC. The MLP never
   sees the graph, so its row is the control: a GNN-MLP gap within a group is the graph's
   effect there. A fraud node whose labelled neighbours are all licit is the camouflaged case.

Outputs in <out>/analysis/: robustness.jsonl (one line per model and seed), preds/*.npz
(test-node probabilities; seed 0 also stores embeddings), topology.json and figures.
"""
from __future__ import annotations

import json
import os
import os.path as osp

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch_geometric.utils import coalesce, to_torch_csr_tensor, to_undirected

from .care import Relation
from .engine import Config, Runner, metrics

PERTURB = ([("clean", 0.0)]
           + [("edge_drop", f) for f in (0.1, 0.3, 0.5, 0.7, 1.0)]
           + [("camo_edges", k) for k in (1, 2, 5, 10, 20)]
           + [("feat_noise", s) for s in (0.1, 0.3, 0.5, 1.0)]
           + [("feat_camo", a) for a in (0.25, 0.5, 0.75, 1.0)])
DETERMINISTIC = {("clean", 0.0), ("edge_drop", 1.0)} | {p for p in PERTURB if p[0] == "feat_camo"}
MODEL_ORDER = ("mlp", "gcn", "sage", "gatv2", "care")
DEG_BINS = ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 10**9, "5+"))
CONTEXTS = ("no labelled nbr", "none same label", "mixed", "all same label")


def refit_data(base):
    """Elliptic with the refit training set (labelled steps 1-34), as in ``cli refit``."""
    data = base.clone()
    data.train_mask = (data.y >= 0) & (data.time <= 34)
    return data


# ---------------- perturbations: (data, kind, strength, generator) -> (x, edge_index) ----------------
def perturb(data, kind: str, s: float, g: torch.Generator):
    x, ei, n = data.x, data.edge_index, data.num_nodes
    if kind == "clean":
        return x, ei
    if kind == "edge_drop":
        pairs = ei[:, ei[0] < ei[1]]
        keep = torch.rand(pairs.size(1), generator=g) >= s
        pairs = pairs[:, keep]
        return x, coalesce(to_undirected(pairs, num_nodes=n), num_nodes=n)
    if kind == "camo_edges":
        k, y, t, new = int(s), data.y, data.time, []
        fraud = data.test_mask & (y == 1)
        for step in t[fraud].unique():
            f = (fraud & (t == step)).nonzero().view(-1)
            lic = ((y == 0) & (t == step)).nonzero().view(-1)
            tgt = lic[torch.randint(len(lic), (len(f), k), generator=g)]
            new.append(torch.stack([f.repeat_interleave(k), tgt.reshape(-1)]))
        ei = torch.cat([ei, to_undirected(torch.cat(new, 1), num_nodes=n)], 1)
        return x, coalesce(ei, num_nodes=n)
    if kind == "feat_noise":
        return x + s * torch.randn(x.shape, generator=g), ei
    if kind == "feat_camo":
        mu = x[data.train_mask & (data.y == 0)].mean(0)
        m = data.test_mask & (data.y == 1)
        x = x.clone()
        x[m] = (1 - s) * x[m] + s * mu
        return x, ei
    raise ValueError(kind)


def set_inputs(run: Runner, x, ei, n: int):
    """Point a trained full-batch Runner at new features / edges."""
    run.x = x.to(run.dev)
    if run.care:
        assert run.rel_names == ["homo"], "robustness only supports CARE-GNN on the merged graph"
        run.graph = [Relation(ei, n, run.dev)]
    elif run.cfg.model in ("gcn", "sage"):
        run.graph = to_torch_csr_tensor(ei, size=(n, n)).to(run.dev)
    else:
        run.graph = ei.to(run.dev)
    for conv in getattr(run.model, "convs", []):  # GCNConv caches its normalised adjacency
        for attr in ("_cached_edge_index", "_cached_adj_t"):
            if hasattr(conv, attr):
                setattr(conv, attr, None)


def evaluate(y, p, t, thr) -> dict:
    m = metrics(y, p, thr)
    pred = (p >= thr).astype(int)
    m["precision"] = float(precision_score(y, pred, zero_division=0))
    m["recall"] = float(recall_score(y, pred, zero_division=0))
    pre = t < 43
    m["auprc_35_42"] = float(average_precision_score(y[pre], p[pre]))
    m["f1_fraud_35_42"] = float(f1_score(y[pre], pred[pre], zero_division=0))
    return m


# ---------------- 1. robustness (also saves the clean predictions for 2.) ----------------
def run_robustness(base, refit_runs, out: str, draws: int = 3, log=print):
    data = refit_data(base)
    os.makedirs(osp.join(out, "preds"), exist_ok=True)
    path = osp.join(out, "robustness.jsonl")
    done = set()
    if osp.exists(path):
        done = {(r["model"], r["seed"]) for r in map(json.loads, open(path)) if r}
    tm = data.test_mask
    y, t = data.y[tm].numpy(), data.time[tm].numpy()
    for r0 in refit_runs:
        c = r0["config"]
        model, seed = c["model"], c["seed"]
        if (model, seed) in done:
            continue
        cfg = Config(**{**c, "device": "auto"})
        run = Runner(data, cfg)
        res = run.fit(verbose=False)
        thr = cfg.threshold
        p, emb = run.predict(tm, return_emb=True)
        log(f"[{model} seed {seed}] retrained: test AUPRC {res['test']['auprc']:.4f} "
            f"(refit.jsonl {r0['test']['auprc']:.4f})")
        np.savez_compressed(osp.join(out, "preds", f"{model}_s{seed}.npz"),
                            idx=tm.nonzero().view(-1).numpy(), p=p, threshold=thr,
                            **({"emb": emb.numpy().astype(np.float16)} if seed == 0 else {}))
        rows = []
        for kind, s in PERTURB:
            for d in range(1 if (kind, s) in DETERMINISTIC else draws):
                g = torch.Generator().manual_seed(1000 * d + 17)
                x, ei = perturb(data, kind, s, g)
                set_inputs(run, x, ei, data.num_nodes)
                pp = run.predict(tm)
                rows.append({"kind": kind, "strength": s, "draw": d, "edges": int(ei.size(1)),
                             **evaluate(y, pp, t, thr)})
        rec = {"model": model, "seed": seed, "config": res["config"],
               "retrained_test": res["test"], "refit_test": r0["test"], "results": rows}
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        clean = rows[0]["auprc"]
        worst = {k: min(r["auprc"] for r in rows if r["kind"] == k) for k, _ in PERTURB[1:]}
        log(f"    clean AUPRC {clean:.3f} | worst " + " ".join(f"{k} {v:.3f}" for k, v in worst.items()))
        del run
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return path


def robustness_table(path: str) -> dict:
    """{model: {(kind, strength): (mean, std) of AUPRC over seeds and draws}} plus F1 35-42."""
    recs = [json.loads(l) for l in open(path) if l.strip()]
    tab = {}
    for r in recs:
        for row in r["results"]:
            tab.setdefault(r["model"], {}).setdefault((row["kind"], row["strength"]), []).append(row)
    return tab


def print_robustness(path: str, log=print):
    tab = robustness_table(path)
    models = [m for m in MODEL_ORDER if m in tab]
    for metric, title in (("auprc", "test AUPRC (steps 35-49)"),
                          ("f1_fraud_35_42", "fraud F1, steps 35-42 (before the dark-market shutdown)")):
        log(f"\nRobustness: {title}, mean ± std over seeds x draws")
        log(f"{'perturbation':18s}" + "".join(f"{m:>15s}" for m in models))
        for kind, s in PERTURB:
            cells = []
            for m in models:
                v = np.array([row[metric] for row in tab[m].get((kind, s), [])])
                cells.append(f"{v.mean():.3f} ± {v.std():.3f}" if len(v) else "-")
            log(f"{kind + ' ' + format(s, 'g'):18s}" + "".join(f"{c:>15s}" for c in cells))


# ---------------- 2. error analysis by graph structure ----------------
def node_context(data):
    """Per node: degree and the labels of its labelled neighbours (ground truth, analysis only)."""
    n, y = data.num_nodes, data.y
    src, dst = data.edge_index
    deg = torch.bincount(dst, minlength=n)
    lab = y[src] >= 0
    n_lab = torch.bincount(dst[lab], minlength=n)
    n_same = torch.bincount(dst[lab & (y[src] == y[dst])], minlength=n)
    ctx = torch.full((n,), 0, dtype=torch.long)                    # no labelled nbr
    ctx[(n_lab > 0) & (n_same == 0)] = 1                           # none same label
    ctx[(n_same > 0) & (n_same < n_lab)] = 2                       # mixed
    ctx[(n_lab > 0) & (n_same == n_lab)] = 3                       # all same label
    return deg, ctx


def _group_stats(y, p, thr, m):
    yy, pp = y[m], p[m]
    pred = pp >= thr
    f, l = yy == 1, yy == 0
    return {"recall": float(pred[f].mean()) if f.any() else None,
            "fpr": float(pred[l].mean()) if l.any() else None,
            "auprc": (float(average_precision_score(yy, pp)) if f.sum() >= 10 and l.sum() >= 10 else None)}


def run_topology(base, out: str, log=print) -> dict:
    data = refit_data(base)
    deg, ctx = node_context(data)
    tm = data.test_mask
    idx = tm.nonzero().view(-1)
    y, t = data.y[idx].numpy(), data.time[idx].numpy()
    deg, ctx = deg[idx].numpy(), ctx[idx].numpy()
    groups = {"degree": [(lab, (deg >= lo) & (deg <= hi)) for lo, hi, lab in DEG_BINS],
              "neighbour labels": [(lab, ctx == i) for i, lab in enumerate(CONTEXTS)]}
    preds = {}
    pdir = osp.join(out, "preds")
    for fn in sorted(os.listdir(pdir)):
        z = np.load(osp.join(pdir, fn))
        assert np.array_equal(z["idx"], idx.numpy())
        preds.setdefault(fn.split("_s")[0], []).append((z["p"], float(z["threshold"])))
    res = {}
    for scope, sm in (("steps 35-49", np.ones_like(t, bool)), ("steps 35-42", t < 43)):
        res[scope] = {}
        for gname, buckets in groups.items():
            res[scope][gname] = {}
            for blab, bm in buckets:
                m = bm & sm
                cell = {"n_fraud": int((y[m] == 1).sum()), "n_licit": int((y[m] == 0).sum())}
                for model, runs in preds.items():
                    st = [_group_stats(y, p, thr, m) for p, thr in runs]
                    cell[model] = {k: (None if any(s[k] is None for s in st) else
                                       [float(np.mean([s[k] for s in st])), float(np.std([s[k] for s in st]))])
                                   for k in ("recall", "fpr", "auprc")}
                res[scope][gname][blab] = cell
    with open(osp.join(out, "topology.json"), "w") as f:
        json.dump(res, f, indent=1)
    models = [m for m in MODEL_ORDER if m in preds]
    for scope, gs in res.items():
        for gname, bs in gs.items():
            for metric in ("recall", "fpr", "auprc"):
                what = {"recall": "fraud recall", "fpr": "licit false-positive rate", "auprc": "AUPRC"}[metric]
                log(f"\nError analysis ({scope}) by {gname}: {what} (mean over seeds)")
                log(f"{'group':18s}{'#fraud':>7s}{'#licit':>7s}" + "".join(f"{m:>8s}" for m in models))
                for blab, cell in bs.items():
                    vals = "".join(f"{'-' if cell[m][metric] is None else format(cell[m][metric][0], '.3f'):>8s}"
                                   for m in models)
                    log(f"{blab:18s}{cell['n_fraud']:7d}{cell['n_licit']:7d}" + vals)
    return res


# ---------------- figures ----------------
def make_figures(out: str, log=print):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib missing; skipping figures")
        return
    names = {"mlp": "MLP", "gcn": "GCN", "sage": "GraphSAGE", "gatv2": "GATv2", "care": "CARE-GNN"}
    tab = robustness_table(osp.join(out, "robustness.jsonl"))
    models = [m for m in MODEL_ORDER if m in tab]
    titles = {"edge_drop": "Edges removed (fraction)", "camo_edges": "Camouflage edges per fraud node",
              "feat_noise": "Feature noise (std)", "feat_camo": "Fraud features moved to licit mean"}
    fig, axs = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
    for ax, (kind, title) in zip(axs, titles.items()):
        for m in models:
            xs = [0.0] + [s for k, s in PERTURB if k == kind]
            keys = [("clean", 0.0)] + [(k, s) for k, s in PERTURB if k == kind]
            mu = [np.mean([r["auprc"] for r in tab[m][key]]) for key in keys]
            sd = [np.std([r["auprc"] for r in tab[m][key]]) for key in keys]
            ax.errorbar(xs, mu, yerr=sd, marker="o", capsize=3, label=names[m])
        ax.set_title(title)
        ax.set_xlabel("strength")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("test AUPRC")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(osp.join(out, "robustness.png"), dpi=150)

    topo = json.load(open(osp.join(out, "topology.json")))["steps 35-42"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 4))
    for ax, gname in zip(axs, ("neighbour labels", "degree")):
        bs = topo[gname]
        labels = list(bs)
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            v = [bs[b][m]["recall"][0] if bs[b][m]["recall"] else np.nan for b in labels]
            ax.bar(np.arange(len(labels)) + i * w, v, w, label=names[m])
        ax.set_xticks(np.arange(len(labels)) + 0.4 - w / 2)
        ax.set_xticklabels([f"{b}\n(n={bs[b]['n_fraud']})" for b in labels])
        ax.set_title(f"Fraud recall by {gname} (steps 35-42)")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(osp.join(out, "topology.png"), dpi=150)
    log(f"saved {out}/robustness.png and {out}/topology.png")
