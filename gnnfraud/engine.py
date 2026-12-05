"""Training / evaluation loop shared by every model and dataset.

Two modes:
  * full-batch (batch_size=0): the whole graph in one step. For GCN/SAGE the graph is
    passed as a sparse adjacency, so memory scales with edges x 1, not edges x hidden.
  * mini-batch (batch_size>0): PyG NeighborLoader with ``fanout`` neighbours per layer.
    Default for GATv2 on YelpChi/Amazon, whose hundreds of neighbours per node would
    otherwise need one attention vector per edge for the whole graph.

CARE-GNN (``model="care"``, see care.py) is always full-batch. Each epoch it trains on a
class-balanced sample of training nodes, then lets the RL module move its thresholds.

Model selection: early stopping on validation AUPRC (threshold-free). The decision
threshold is then picked on validation to maximise fraud-class F1 and applied to test.
"""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score)
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import to_torch_csr_tensor

from .care import CAREGNN, Relation, ThresholdRL
from .models import Net, count_params


@dataclass
class Config:
    dataset: str = "elliptic"
    model: str = "gcn"
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.3
    heads: int = 4
    lr: float = 5e-3
    weight_decay: float = 5e-4
    epochs: int = 500
    patience: int = 50
    class_weight: bool = True     # inverse-frequency weights for the fraud class
    batch_size: int = -1          # -1 = auto, 0 = full batch, >0 = NeighborLoader
    fanout: list = field(default_factory=lambda: [15, 10])
    num_workers: int = 0
    seed: int = 0
    device: str = "auto"
    # Refit mode: train exactly `epochs` epochs on train_mask (no validation-based
    # early stopping) and classify test with `threshold` (fixed beforehand, not tuned on test).
    refit: bool = False
    threshold: float = 0.5
    # CARE-GNN only (paper defaults). relations: "multi" = the separate edge types,
    # "homo" = the merged graph as one relation, "auto" = multi for YelpChi/Amazon and
    # homo for Elliptic (the same undirected graph the other models get).
    lambda_sim: float = 2.0       # lambda_1, weight of the similarity (Simi) loss
    rl: bool = True               # False = thresholds stay at p_init
    rl_step: float = 0.02         # tau
    p_init: float = 0.5
    undersample: bool = True      # balanced sample each epoch instead of class weights
    relations: str = "auto"
    # CARE ablations only: fixed relation weight in Eq. 9 instead of p_r (-1 = use p_r, as
    # in the paper), and keeping a fixed random subset of neighbours instead of the nearest.
    p_weight: float = -1.0
    random_select: bool = False
    # CARE variant: how Eq. 9 joins the node and its neighbours. "sum" = W [h_v + neigh]
    # (the paper), "concat" = W [h_v || neigh] (separate weights for the node itself).
    combine: str = "sum"
    # MLP/GCN/SAGE/GATv2 ablation (the tuned models use neither): a residual connection
    # around each block, and a normalisation layer before each ReLU ("batch" or "layer").
    residual: bool = False
    norm: str = "none"

    def resolved(self) -> "Config":
        c = copy.copy(self)
        if c.model == "care":
            if c.residual or c.norm != "none":
                raise ValueError("residual/norm are for mlp, gcn, sage and gatv2, not CARE-GNN")
            if c.batch_size > 0:
                raise ValueError("CARE-GNN is full-batch only (batch_size 0 or -1)")
            c.batch_size = 0
            if c.relations == "auto":
                c.relations = "homo" if c.dataset == "elliptic" else "multi"
            if c.undersample:  # the sample is balanced, so no class weights
                c.class_weight = False
        if c.batch_size == -1:
            big = c.dataset in ("yelpchi", "amazon")
            c.batch_size = 1024 if (c.model == "gatv2" and big) else 0
        if c.batch_size > 0 and len(c.fanout) != c.layers:  # one fanout per layer
            c.fanout = (list(c.fanout) + [c.fanout[-1]] * c.layers)[:c.layers]
        if c.device == "auto":
            c.device = "cuda" if torch.cuda.is_available() else "cpu"
        return c


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "f1_fraud": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "threshold": float(threshold),
    }


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])]) if len(thr) else 0.5


class Runner:
    """Holds a model + data in one mode; ``fit()`` trains, ``predict()`` returns P(fraud)."""

    def __init__(self, data: Data, cfg: Config):
        self.cfg = cfg = cfg.resolved()
        self.dev = torch.device(cfg.device)
        self.full = cfg.batch_size == 0
        self.care = cfg.model == "care"
        set_seed(cfg.seed)

        self.data = data
        self.y = data.y.clone()

        if self.care:  # model, features and relation graphs
            self._init_care()
        else:
            self.model = Net(cfg.model, data.num_features, cfg.hidden, cfg.layers, cfg.dropout,
                             cfg.heads, cached=self.full, residual=cfg.residual,
                             norm=cfg.norm).to(self.dev)
            if self.full:
                self.x = data.x.to(self.dev)
                if cfg.model in ("gcn", "sage"):
                    self.graph = to_torch_csr_tensor(data.edge_index, size=(data.num_nodes,) * 2)
                else:
                    self.graph = data.edge_index
                self.graph = self.graph.to(self.dev)
            else:
                self.train_loader = self._loader(data.train_mask, shuffle=True)

        tr_y = self.y[data.train_mask]
        if cfg.class_weight:
            pos = tr_y.float().mean().item()
            w = torch.tensor([0.5 / (1 - pos), 0.5 / pos])
        else:
            w = torch.ones(2)
        self.class_w = w.to(self.dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr,
                                    weight_decay=cfg.weight_decay)

    # ---------------- CARE-GNN ----------------
    def _init_care(self):
        cfg, d = self.cfg, self.data
        if cfg.relations == "multi":
            rels = d.relations
        elif cfg.relations == "homo":
            rels = {"homo": d.edge_index}
        else:
            raise ValueError(f"relations must be multi, homo or auto, not {cfg.relations!r}")
        self.rel_names = list(rels)
        self.model = CAREGNN(d.num_features, cfg.hidden, cfg.layers, cfg.dropout,
                             num_rel=len(rels), p_init=cfg.p_init,
                             p_weight=None if cfg.p_weight < 0 else cfg.p_weight,
                             random_select=cfg.random_select,
                             combine=cfg.combine).to(self.dev)
        self.x = d.x.to(self.dev)
        self.graph = [Relation(ei, d.num_nodes, self.dev) for ei in rels.values()]
        self.y_dev = self.y.clamp(min=0).to(self.dev)  # -1 (unlabelled) is never indexed
        train = d.train_mask & (d.y >= 0)
        self.pos_idx = (train & (d.y == 1)).nonzero().view(-1)
        self.neg_idx = (train & (d.y == 0)).nonzero().view(-1)
        self.gen = torch.Generator().manual_seed(cfg.seed)  # negative under-sampling
        self.rl = None
        if cfg.rl:
            self.model.rl_mask = (train & (d.y == 1)).to(self.dev)
            self.rl = ThresholdRL(self.model, tau=cfg.rl_step)
        self.p_history = []

    def _care_sample(self) -> torch.Tensor:
        """All fraud training nodes plus as many random genuine ones (fresh every epoch)."""
        if not self.cfg.undersample:
            return torch.cat([self.pos_idx, self.neg_idx]).to(self.dev)
        n = min(len(self.pos_idx), len(self.neg_idx))
        neg = self.neg_idx[torch.randperm(len(self.neg_idx), generator=self.gen)[:n]]
        return torch.cat([self.pos_idx, neg]).to(self.dev)

    def _care_epoch(self) -> float:
        m, cfg = self.model, self.cfg
        m.train()
        idx = self._care_sample()
        self.opt.zero_grad()
        out = m(self.x, self.graph)
        y = self.y_dev[idx]
        loss = F.cross_entropy(out[idx], y, weight=self.class_w)
        pos_w = self.class_w[1] / self.class_w[0]  # 1 when the sample is balanced
        for s in m.sim_logits:  # Simi loss, Eq. 4 / 11
            loss = loss + cfg.lambda_sim * F.binary_cross_entropy_with_logits(
                s[idx], y.float(), pos_weight=pos_w)
        loss.backward()
        self.opt.step()
        if self.rl is not None:
            self.rl.step()
        self.p_history.append(m.thresholds())
        return loss.item()

    def _care_report(self) -> dict:
        return {
            "relations": self.rel_names,
            "thresholds": self.model.thresholds(),  # at the restored (best) epoch
            "rl_stop_epoch": self.rl.stop_epochs() if self.rl else None,
            "threshold_history": self.p_history,
        }

    # ---------------- helpers ----------------
    def _loader(self, mask, shuffle):
        if "_loader_data" not in self.__dict__:
            self._loader_data = Data(x=self.data.x, edge_index=self.data.edge_index,
                                     y=self.data.y, num_nodes=self.data.num_nodes)
        return NeighborLoader(self._loader_data, num_neighbors=self.cfg.fanout,
                              batch_size=self.cfg.batch_size, input_nodes=mask,
                              shuffle=shuffle, num_workers=self.cfg.num_workers)

    def _eval_loader(self, mask):
        """Evaluation loaders are built once per mask and reused.

        Building a loader converts the whole graph to CSC. Doing that on every validation
        pass (hundreds of times per run on graphs of ~8M edges) exhausted RAM on the laptop.
        Building a loader draws no random numbers, so predictions are unchanged.
        """
        cache = self.__dict__.setdefault("_eval_loaders", {})
        hit = cache.get(id(mask))
        if hit is None or hit[0] is not mask:
            hit = cache[id(mask)] = (mask, self._loader(mask, shuffle=False))
        return hit[1]

    def _train_epoch(self) -> float:
        if self.care:
            return self._care_epoch()
        m = self.model
        m.train()
        if self.full:
            self.opt.zero_grad()
            out = m(self.x, self.graph)
            mask = self.data.train_mask.to(self.dev)
            loss = F.cross_entropy(out[mask], self.y[self.data.train_mask].to(self.dev),
                                   weight=self.class_w)
            loss.backward()
            self.opt.step()
            return loss.item()
        total, n = 0.0, 0
        for b in self.train_loader:
            b = b.to(self.dev)
            self.opt.zero_grad()
            out = m(b.x, b.edge_index)[:b.batch_size]
            loss = F.cross_entropy(out, b.y[:b.batch_size], weight=self.class_w)
            loss.backward()
            self.opt.step()
            total += loss.item() * b.batch_size
            n += b.batch_size
        return total / n

    @torch.no_grad()
    def predict(self, mask: torch.Tensor, return_emb: bool = False):
        """P(fraud) for nodes in ``mask`` (in index order), optionally with embeddings."""
        m = self.model
        m.eval()
        if self.full:
            out, emb = m(self.x, self.graph, return_emb=True)
            idx = mask.nonzero().view(-1).to(self.dev)
            out, emb = out[idx], emb[idx]
        else:
            outs, embs = [], []
            for b in self._eval_loader(mask):
                b = b.to(self.dev)
                o, e = m(b.x, b.edge_index, return_emb=True)
                outs.append(o[:b.batch_size])
                embs.append(e[:b.batch_size])
            out, emb = torch.cat(outs), torch.cat(embs)
        p = out.softmax(-1)[:, 1].cpu().numpy()
        return (p, emb.cpu()) if return_emb else p

    # ---------------- main entry ----------------
    def fit(self, verbose: bool = True) -> dict:
        cfg, d = self.cfg, self.data
        if cfg.refit:
            return self._refit(verbose)
        y_val = d.y[d.val_mask].numpy()
        best, best_state, best_ep, bad = -1.0, None, 0, 0
        times = []
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for ep in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            loss = self._train_epoch()
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

            val_auprc = average_precision_score(y_val, self.predict(d.val_mask))
            if val_auprc > best:
                best, best_ep, bad = val_auprc, ep, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                bad += 1
            if verbose and (ep == 1 or ep % 10 == 0):
                print(f"  ep {ep:4d} loss {loss:.4f} val AUPRC {val_auprc:.4f} (best {best:.4f} @ {best_ep})")
            if bad >= cfg.patience:
                break

        self.model.load_state_dict(best_state)
        p_val = self.predict(d.val_mask)
        thr = best_threshold(y_val, p_val)
        return self._report(times, ep, best_ep, thr, metrics(y_val, p_val, thr))

    def _refit(self, verbose: bool) -> dict:
        times = []
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for ep in range(1, self.cfg.epochs + 1):
            t0 = time.perf_counter()
            loss = self._train_epoch()
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            if verbose and (ep == 1 or ep % 50 == 0):
                print(f"  ep {ep:4d} loss {loss:.4f}")
        return self._report(times, ep, ep, self.cfg.threshold, None)

    def _report(self, times, ep, best_ep, thr, val_metrics) -> dict:
        cfg, d = self.cfg, self.data
        t0 = time.perf_counter()
        p_test = self.predict(d.test_mask)
        infer_s = time.perf_counter() - t0
        y_test = d.y[d.test_mask].numpy()

        res = {
            "config": asdict(cfg),
            "val": val_metrics,
            "test": metrics(y_test, p_test, thr),
            "test_at_0.5": metrics(y_test, p_test, 0.5),
            "best_epoch": best_ep,
            "epochs_run": ep,
            "train_s_per_epoch": float(np.mean(times)),
            "train_s_total": float(np.sum(times)),
            "test_inference_s": infer_s,
            "params": count_params(self.model),
            "peak_gpu_mb": (torch.cuda.max_memory_allocated() / 2**20
                            if self.dev.type == "cuda" else None),
            "gpu": torch.cuda.get_device_name(self.dev) if self.dev.type == "cuda" else None,
        }
        if self.care:
            res["care"] = self._care_report()
        if getattr(d, "time", None) is not None:  # Elliptic: F1 per test time step (dark-market shutdown at 43)
            steps = d.time[d.test_mask].numpy()
            pred = (p_test >= thr).astype(int)
            res["test_f1_by_time"] = {
                int(t): float(f1_score(y_test[steps == t], pred[steps == t], zero_division=0))
                for t in np.unique(steps)}
        return res
