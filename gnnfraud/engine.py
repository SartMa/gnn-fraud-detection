"""Training / evaluation loop shared by every model and dataset.

Two modes:
  * full-batch (batch_size=0): the whole graph in one step. For GCN/SAGE the graph is
    passed as a sparse adjacency, so memory scales with edges x 1, not edges x hidden.
  * mini-batch (batch_size>0): PyG NeighborLoader with ``fanout`` neighbours per layer.
    Default for GATv2 on YelpChi/Amazon, whose hundreds of neighbours per node would
    otherwise need one attention vector per edge for the whole graph.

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

    def resolved(self) -> "Config":
        c = copy.copy(self)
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
        set_seed(cfg.seed)

        self.model = Net(cfg.model, data.num_features, cfg.hidden, cfg.layers, cfg.dropout,
                         cfg.heads, cached=self.full).to(self.dev)
        self.data = data
        self.y = data.y.clone()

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

    # ---------------- helpers ----------------
    def _loader(self, mask, shuffle):
        d = Data(x=self.data.x, edge_index=self.data.edge_index, y=self.data.y,
                 num_nodes=self.data.num_nodes)
        return NeighborLoader(d, num_neighbors=self.cfg.fanout, batch_size=self.cfg.batch_size,
                              input_nodes=mask, shuffle=shuffle,
                              num_workers=self.cfg.num_workers)

    def _train_epoch(self) -> float:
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
            for b in self._loader(mask, shuffle=False):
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
        }
        if getattr(d, "time", None) is not None:  # Elliptic: F1 per test time step (dark-market shutdown at 43)
            steps = d.time[d.test_mask].numpy()
            pred = (p_test >= thr).astype(int)
            res["test_f1_by_time"] = {
                int(t): float(f1_score(y_test[steps == t], pred[steps == t], zero_division=0))
                for t in np.unique(steps)}
        return res
