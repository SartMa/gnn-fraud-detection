"""CARE-GNN: Dou et al., "Enhancing Graph Neural Network-based Fraud Detectors against
Camouflaged Fraudsters", CIKM 2020 (arXiv:2008.08692). Not in PyG, so written here.

Idea: a fraudster camouflages by linking to honest nodes. Before averaging, CARE-GNN
drops the neighbours whose *predicted label* differs most from the node's own, keeps a
separate neighbourhood per relation, and learns how much of each to keep.

One CARE layer l does, for every relation r (paper Section 3):

  1. Label-aware similarity (Eq. 2-4). A one-layer MLP gives each node a scalar fraud
     logit s_v = MLP^(l)(h_v^(l-1)). Distance from v to neighbour u:
         D(v, u) = | tanh(s_v) - tanh(s_u) |
     The MLP has its own supervised loss, L_Simi = BCE(sigmoid(s_v), y_v), so the
     distance tracks labels rather than raw features (which camouflage can fake).
  2. Top-p neighbour selection (Sec. 3.3.1). Keep the ceil(p_r * deg_r(v)) neighbours of v
     with the smallest distance. Selection is discrete, so no gradient flows through it.
  3. Intra-relation aggregation (Eq. 8): mean over the kept neighbours.
  4. Inter-relation aggregation (Eq. 9): sum of the node itself and each relation's mean,
     weighted by that relation's threshold, through one weight matrix W:
         h_v^(l) = ReLU( W [ h_v^(l-1) + sum_r p_r * mean_{u kept in r} h_u^(l-1) ] + b )
     Variant (``combine="concat"``, not in the paper): concatenate instead of adding,
         h_v^(l) = ReLU( W [ h_v^(l-1) || sum_r p_r * mean_{u kept in r} h_u^(l-1) ] + b )
     so W has 2x the input columns and the node's own features get their own weights,
     as in GraphSAGE. The default "sum" is the paper's Eq. 9.
  5. RL threshold update (Eq. 5-7, ``ThresholdRL``), once per epoch. G_r = mean distance
     from fraud training nodes to their kept neighbours. If G_r did not rise since the last
     epoch: reward +1, p_r += tau. Otherwise: reward -1, p_r -= tau. p_r stops moving once
     its last 10 rewards sum to at most 2 in absolute value (it oscillates, so it has converged).

Training loss (Eq. 11): CE(head(h^(L)), y) + lambda_1 * sum_l L_Simi^(l). Both are computed on
a class-balanced sample (every fraud training node plus as many random genuine ones),
drawn again every epoch (Sec. 4.1.4). Defaults are the paper's: p_0 = 0.5, tau = 0.02,
lambda_1 = 2.

Deliberate differences from the paper and the reference code (YingtongDou/CARE-GNN):
  * Full batch: one optimiser step per epoch on the balanced sample, as in the DGL example.
    The reference code uses mini-batches of 1,024 nodes (YelpChi) or 256 (Amazon).
  * Eq. 8's ReLU on the neighbour mean is dropped. The reference code's row-normalised
    features are (almost) all >= 0, so the ReLU does next to nothing there. On our
    standardised features it would zero every negative value before W sees it. Layers after
    the first get ReLU outputs, so dropping it changes nothing for them.
  * With more than one layer, every layer's similarity MLP gets its own Simi loss. The
    paper uses one layer and adds only layer 1's, which would leave deeper layers
    selecting neighbours with an untrained MLP.
  * The paper's terminal condition (Eq. 7) is implemented. The reference code has a TODO.
  * Relations have no self-loops (the reference adjacency lists add them). The node's own
    embedding still enters through the h_v^(l-1) term of Eq. 9.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Relation:
    """One relation's edges, sorted by target node, ready for top-p selection.

    ``edge_index`` row 0 is the neighbour (source) and row 1 the target, as in PyG.
    """

    def __init__(self, edge_index: torch.Tensor, num_nodes: int, device):
        src, dst = edge_index.to(device)
        perm = torch.argsort(dst * num_nodes + src)
        self.src, self.dst, self.n = src[perm], dst[perm], num_nodes
        self.deg = torch.bincount(self.dst, minlength=num_nodes)
        ptr = torch.cat([self.deg.new_zeros(1), self.deg.cumsum(0)])
        # position of each edge inside its target's block of edges
        self.rank = torch.arange(self.dst.numel(), device=device) - ptr[self.dst]
        self._dst_key = self.dst.double() * 4.0  # distances lie in [0, 2], so blocks never mix
        self._rand_key = None

    def select(self, score: torch.Tensor, p: float, random: bool = False):
        """Edge ids of the ceil(p * deg) nearest neighbours of every node, and all distances.

        ``random=True`` keeps the same number of neighbours, chosen by a fixed random
        priority per edge instead of by distance (an ablation: same amount of filtering,
        no label-aware ranking). The priority is drawn once, from its own generator seeded
        from the run's seed, so the same neighbours are used in training and evaluation.
        The returned ids are still grouped by target node, so they can build a CSR matrix.
        """
        d = (score[self.src] - score[self.dst]).abs()
        if random and self._rand_key is None:
            g = torch.Generator().manual_seed(torch.initial_seed() + 7)
            self._rand_key = (2.0 * torch.rand(d.numel(), generator=g)).to(d.device)
        rank_by = self._rand_key if random else d  # both in [0, 2]
        # Sort by (target, distance). Each target's block stays in the same place, because
        # edges are already sorted by target.
        order = torch.argsort(self._dst_key + rank_by.double())
        k = torch.ceil(self.deg.double() * p - 1e-9).long()  # tolerance stops 0.54*50 rounding up to 28
        return order[self.rank < k[self.dst]], d

    def mean(self, keep: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Mean of x over the kept neighbours of every node (zeros if none are kept)."""
        src, dst = self.src[keep], self.dst[keep]
        cnt = torch.bincount(dst, minlength=self.n)
        crow = torch.cat([cnt.new_zeros(1), cnt.cumsum(0)])
        val = 1.0 / cnt[dst].to(x.dtype)
        adj = torch.sparse_csr_tensor(crow, src, val, (self.n, self.n))
        return adj @ x


class CAREConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_rel: int, p_init: float = 0.5,
                 p_weight: float | None = None, random_select: bool = False,
                 combine: str = "sum"):
        super().__init__()
        if combine not in ("sum", "concat"):
            raise ValueError(f"combine must be sum or concat, not {combine!r}")
        self.combine = combine
        self.sim = nn.Linear(in_dim, 1)         # label-aware similarity MLP (Eq. 2)
        # W of Eq. 9. "sum": one matrix shared by the node and its neighbours (the paper).
        # "concat": W [h_v || neigh], i.e. separate weights for the node and the neighbours.
        self.lin = nn.Linear(2 * in_dim if combine == "concat" else in_dim, out_dim)
        # Filtering thresholds p_r. A buffer, so it is saved with the best checkpoint.
        self.register_buffer("p", torch.full((num_rel,), float(p_init), dtype=torch.float64))
        self.rl_dist = [math.nan] * num_rel     # G_r of the last training pass (Eq. 5)
        # Ablations only. The paper uses p_r both to decide how many neighbours to keep and
        # as the relation's weight in Eq. 9. p_weight fixes that weight instead, and
        # random_select keeps the same number of neighbours chosen at random.
        self.p_weight, self.random_select = p_weight, random_select

    def forward(self, x, x_in, rels, rl_mask=None):
        """x: input embedding (used for similarity). x_in: same after dropout (aggregated).

        Returns the pre-activation output and the similarity logits s (for the Simi loss).
        """
        s = self.sim(x).squeeze(-1)
        score = torch.tanh(s.detach())
        # "sum" starts from the node itself (Eq. 9); "concat" collects only the neighbour
        # part, sum_r p_r * mean_r, and puts the node beside it afterwards.
        h = x_in if self.combine == "sum" else torch.zeros_like(x_in)
        for r, rel in enumerate(rels):
            p = float(self.p[r])
            keep, d = rel.select(score, p, random=self.random_select)
            w = p if self.p_weight is None else self.p_weight
            h = h + w * rel.mean(keep, x_in)
            if rl_mask is not None:
                m = rl_mask[rel.dst[keep]]
                self.rl_dist[r] = d[keep][m].mean().item() if bool(m.any()) else math.nan
        if self.combine == "concat":
            h = torch.cat([x_in, h], dim=-1)
        return self.lin(h), s


class CAREGNN(nn.Module):
    """``[CARE layer -> ReLU] x layers -> Linear``, same outer shape as ``models.Net``.

    Dropout is applied to the aggregated input of every layer, not to the input of the
    similarity MLP, so dropout noise does not decide which neighbours are kept.
    """

    def __init__(self, in_dim: int, hidden: int = 64, layers: int = 1, dropout: float = 0.0,
                 num_rel: int = 1, p_init: float = 0.5, out_dim: int = 2,
                 p_weight: float | None = None, random_select: bool = False,
                 combine: str = "sum"):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList(
            CAREConv(in_dim if i == 0 else hidden, hidden, num_rel, p_init, p_weight, random_select,
                     combine)
            for i in range(layers))
        self.head = nn.Linear(hidden, out_dim)
        self.rl_mask = None     # bool [N]: fraud training nodes, set by the trainer
        self.sim_logits = []    # per layer, from the last forward pass

    def forward(self, x, rels, return_emb: bool = False):
        track = self.rl_mask if self.training else None
        self.sim_logits = []
        for conv in self.convs:
            x_in = F.dropout(x, self.dropout, self.training)
            x, s = conv(x, x_in, rels, track)
            x = F.relu(x)
            self.sim_logits.append(s)
        emb = x
        out = self.head(F.dropout(x, self.dropout, self.training))
        return (out, emb) if return_emb else out

    def thresholds(self) -> list:
        return [[round(float(v), 4) for v in conv.p] for conv in self.convs]


@torch.no_grad()
def label_agreement(model: CAREGNN, x, rels, y, centre_mask) -> list:
    """Does the filter keep neighbours that share the node's label?

    For every layer and relation, the share of edges whose two ends have the same label,
    over all edges and over the edges CARE keeps. Only edges into ``centre_mask`` nodes
    with a labelled neighbour count. Results are given separately for fraud (1) and genuine
    (0) centre nodes. The fraud case is the camouflage one: a high "all" share for genuine
    nodes and a low one for fraud nodes means fraudsters mostly link to honest nodes.
    """
    model.eval()
    out, h = [], x
    for conv in model.convs:
        score = torch.tanh(conv.sim(h).squeeze(-1))
        row = []
        for r, rel in enumerate(rels):
            keep, _ = rel.select(score, float(conv.p[r]))
            stats = {}
            for name, src, dst in (("all", rel.src, rel.dst), ("kept", rel.src[keep], rel.dst[keep])):
                ok = centre_mask[dst] & (y[src] >= 0)
                same = y[src] == y[dst]
                for cls in (1, 0):
                    c = ok & (y[dst] == cls)
                    stats[f"{name}_{cls}"] = float(same[c].float().mean()) if bool(c.any()) else None
                    stats[f"n_{name}_{cls}"] = int(c.sum())
            row.append(stats)
        out.append(row)
        h = F.relu(conv(h, h, rels)[0])
    return out


class ThresholdRL:
    """Eq. 5-7: each (layer, relation) threshold moves by +-tau once per epoch until converged."""

    def __init__(self, model: CAREGNN, tau: float = 0.02, window: int = 10, tol: int = 2):
        self.model, self.tau, self.window, self.tol = model, tau, window, tol
        shape = [(l, r) for l, c in enumerate(model.convs) for r in range(len(c.p))]
        self.prev = {k: None for k in shape}
        self.rewards = {k: [] for k in shape}
        self.stopped = {k: None for k in shape}  # epoch at which Eq. 7 fired
        self.epoch = 0

    def step(self):
        self.epoch += 1
        for (l, r), prev in self.prev.items():
            if self.stopped[(l, r)] is not None:
                continue
            conv = self.model.convs[l]
            g = conv.rl_dist[r]
            if math.isnan(g):
                continue
            if prev is not None:
                f = 1 if prev - g >= 0 else -1                  # Eq. 6
                self.rewards[(l, r)].append(f)
                new = round(float(conv.p[r]) + f * self.tau, 6)
                if 0.0 < new <= 1.0:                              # p must stay in (0, 1]
                    conv.p[r] = new
                last = self.rewards[(l, r)][-self.window:]
                if len(last) == self.window and abs(sum(last)) <= self.tol:  # Eq. 7
                    self.stopped[(l, r)] = self.epoch
            self.prev[(l, r)] = g

    def stop_epochs(self) -> list:
        L = len(self.model.convs)
        return [[self.stopped[(l, r)] for r in range(len(self.model.convs[l].p))] for l in range(L)]
