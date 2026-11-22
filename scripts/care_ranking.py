"""Why is CARE-GNN's AUROC high but its AUPRC lower? (care_gnn_explained.md, Section 6.11)

Retrains seed 0 of the tuned CARE-GNN, GraphSAGE and MLP (plus CARE-GNN with class weights and
on one merged graph) and compares where along the test ranking each model gains or loses
precision. For CARE-GNN it also measures, per node, the fraud share of all vs kept neighbours.

Run from the repo root:  python scripts/care_ranking.py yelpchi amazon
Writes results/care_ranking.json. GPU training is not bit-identical, so numbers vary slightly.
"""
import json, sys
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve

sys.path.insert(0, ".")
from gnnfraud.cli import _best
from gnnfraud.data import load_dataset
from gnnfraud.engine import Config, Runner

DATASETS = sys.argv[1:] or ["yelpchi", "amazon"]
VARIANTS = {
    "care": ("care", {}),
    "sage": ("sage", {}),
    "mlp": ("mlp", {}),
    "care_cw": ("care", {"undersample": False, "class_weight": True}),
    "care_merged": ("care", {"relations": "homo"}),
}
out = {}


def ranking_stats(y, p):
    order = np.argsort(-p, kind="stable")
    ys = y[order]
    nf = int(y.sum())
    prec_at = {k: float(ys[:k].mean()) for k in (50, 100, 250, 500, 1000, nf)}
    prec, rec, _ = precision_recall_curve(y, p)
    prec_at_rec = {r: float(prec[rec >= r].max()) for r in (0.1, 0.25, 0.5, 0.75, 0.9)}
    fpr, tpr, _ = roc_curve(y, p)
    tpr_at_fpr = {f: float(tpr[fpr <= f].max()) for f in (0.01, 0.05, 0.1, 0.2)}
    fpr_at_tpr = {t: float(fpr[tpr >= t].min()) for t in (0.9, 0.95)}
    return dict(auprc=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)),
                n_fraud=nf, n=len(y), prec_at=prec_at, prec_at_rec=prec_at_rec,
                tpr_at_fpr=tpr_at_fpr, fpr_at_tpr=fpr_at_tpr)


@torch.no_grad()
def per_node_neigh(run, y_all):
    """Per layer and relation, for every node: #labelled neighbours, #fraud among them,
    over all edges and over kept edges; plus each layer's tanh score."""
    m = run.model
    m.eval()
    h, res = run.x, []
    lab = (y_all >= 0)
    fr = (y_all == 1)
    n = run.x.shape[0]
    for conv in m.convs:
        score = torch.tanh(conv.sim(h).squeeze(-1))
        rels = []
        for r, rel in enumerate(run.graph):
            keep, _ = rel.select(score, float(conv.p[r]))
            d = {}
            for name, src, dst in (("all", rel.src, rel.dst), ("kept", rel.src[keep], rel.dst[keep])):
                l = lab[src]
                d[f"{name}_lab"] = torch.bincount(dst[l], minlength=n).cpu().numpy()
                d[f"{name}_fr"] = torch.bincount(dst[l & fr[src]], minlength=n).cpu().numpy()
            rels.append(d)
        res.append({"score": score.cpu().numpy(), "rels": rels})
        h = F.relu(conv(h, h, run.graph)[0])
    return res


for ds in DATASETS:
    data = load_dataset(ds, "data")
    test = data.test_mask
    y_all = data.y
    y = y_all[test].numpy()
    tidx = test.nonzero().view(-1).numpy()
    preds, info = {}, {}
    for name, (model, over) in VARIANTS.items():
        b = _best("results/tune.jsonl", ds, model)
        cfg = Config(**{**b["config"], **over, "seed": 0, "device": "auto"})
        run = Runner(data, cfg)
        res = run.fit(verbose=False)
        p = run.predict(test)
        preds[name] = p
        info[name] = ranking_stats(y, p)
        print(f"{ds:8s} {name:12s} AUPRC {info[name]['auprc']:.4f} AUROC {info[name]['auroc']:.4f}", flush=True)
        if name == "care":
            neigh = per_node_neigh(run, y_all.to(run.dev))
            rel_names = run.rel_names
        del run
        torch.cuda.empty_cache()

    # --- top-K false positives (K = number of test frauds)
    K = int(y.sum())
    top = {k: set(np.argsort(-v, kind="stable")[:K]) for k, v in preds.items()}
    gen = np.where(y == 0)[0]
    fp = {k: np.array(sorted(i for i in top[k] if y[i] == 0)) for k in preds}
    fn = {k: np.array(sorted(i for i in np.where(y == 1)[0] if i not in top[k])) for k in preds}
    overlap = {k: len(set(fp["care"]) & set(fp[k])) / max(len(fp["care"]), 1) for k in preds}

    def gen_rank_pct(model, idxs):
        """Percentile of these test nodes in `model`'s ranking among genuine test nodes (100 = top)."""
        pg = np.sort(preds[model][gen])
        return float(np.mean([np.searchsorted(pg, preds[model][i]) / len(pg) * 100 for i in idxs]))

    def neigh_table(idxs):
        rows = {}
        nodes = tidx[idxs]
        for l, layer in enumerate(neigh):
            for rname, d in zip(rel_names, layer["rels"]):
                al, af, kl, kf = (d[k][nodes] for k in ("all_lab", "all_fr", "kept_lab", "kept_fr"))
                ok = al > 0
                okk = kl > 0
                rows[f"L{l+1} {rname}"] = dict(
                    all=float(af[ok].sum() / max(al[ok].sum(), 1)),
                    kept=float(kf[okk].sum() / max(kl[okk].sum(), 1)),
                    deg=float(np.mean(al)))
        return rows

    groups = {
        "care top-K FPs (genuine)": fp["care"],
        "sage top-K FPs (genuine)": fp["sage"],
        "all genuine test": gen,
        "care missed frauds": fn["care"],
        "care caught frauds": np.array(sorted(i for i in top["care"] if y[i] == 1)),
    }
    # genuine nodes inside CARE's top-N: where do the other models rank them?
    ranks = {}
    for k, v in preds.items():
        o = np.argsort(-v, kind="stable")
        r = np.empty(len(v), dtype=int)
        r[o] = np.arange(len(v))
        ranks[k] = r
    topn = {}
    for N in (100, 250):
        care_top = np.argsort(-preds["care"], kind="stable")[:N]
        g_idx = np.array([i for i in care_top if y[i] == 0])
        topn[N] = dict(n_genuine={k: int((y[np.argsort(-v, kind="stable")[:N]] == 0).sum()) for k, v in preds.items()},
                       care_fp_median_rank_in={k: float(np.median(ranks[k][g_idx])) for k in preds},
                       care_fp_also_in_topN={k: int((ranks[k][g_idx] < N).sum()) for k in preds})
        groups[f"care top-{N} FPs (genuine)"] = g_idx
    diag = {"topn": topn}
    for g, idxs in groups.items():
        sc = neigh[0]["score"][tidx[idxs]]
        diag[g] = dict(n=len(idxs), neigh=neigh_table(idxs),
                       layer1_score=float(np.mean(sc)),
                       sage_pct=gen_rank_pct("sage", idxs) if "genuine" in g or "FPs" in g else None,
                       mlp_pct=gen_rank_pct("mlp", idxs) if "genuine" in g or "FPs" in g else None)
    out[ds] = dict(info=info, K=K, n_fp={k: len(v) for k, v in fp.items()}, overlap=overlap, diag=diag)
    print(json.dumps(out[ds], indent=1, default=float), flush=True)

with open("results/care_ranking.json", "w") as f:
    json.dump(out, f, indent=1, default=float)
