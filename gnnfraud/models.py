"""MLP baseline and three PyG GNNs with one shared shape (CARE-GNN is in care.py).

    input -> [dropout -> conv -> (norm) -> ReLU (+ skip)] x layers -> dropout -> Linear head

The output of the last conv block is the node embedding (``forward(..., return_emb=True)``),
used later for t-SNE. ``layers`` can go to 4 or 8 for over-smoothing ablations.

Two optional extras, off by default (the tuned models use neither):
  * ``norm``: "batch" (BatchNorm over nodes) or "layer" (LayerNorm per node), applied to
    each conv output before the ReLU.
  * ``residual``: add each block's input to its output, h_l = ReLU(norm(conv(h_{l-1}))) +
    skip(h_{l-1}), the "res" block of PyG's DeepGCNLayer. ``skip`` is the identity when the
    widths match and a bias-free Linear otherwise (the first layer, input -> hidden). For
    GCN that projection gives the node's own features a weight of their own, like
    GraphSAGE's W_self.
With both off, the model is built exactly as before (same modules, same initial weights).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

NET_MODELS = ("mlp", "gcn", "sage", "gatv2")
MODELS = NET_MODELS + ("care",)
NORMS = ("none", "batch", "layer")


class Net(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.5, heads: int = 4, out_dim: int = 2,
                 cached: bool = False, residual: bool = False, norm: str = "none"):
        super().__init__()
        if kind not in NET_MODELS:
            raise ValueError(f"unknown model {kind!r}; choose from {NET_MODELS}")
        if norm not in NORMS:
            raise ValueError(f"unknown norm {norm!r}; choose from {NORMS}")
        self.kind, self.dropout = kind, dropout
        self.residual, self.norm = residual, norm
        self.convs = nn.ModuleList()
        # Extra modules are created only when used, so the default model (and its random
        # initialisation) is identical to the one every earlier run trained.
        self.norms = nn.ModuleList() if norm != "none" else None
        self.skips = nn.ModuleList() if residual else None
        d = in_dim
        for _ in range(layers):
            if kind == "mlp":
                conv = nn.Linear(d, hidden)
            elif kind == "gcn":
                # cached=True is only valid for full-batch training on one fixed graph
                conv = GCNConv(d, hidden, cached=cached)
            elif kind == "sage":
                conv = SAGEConv(d, hidden, aggr="mean")  # keeps a separate weight for the node itself
            else:  # gatv2
                if hidden % heads:
                    raise ValueError("hidden must be divisible by heads")
                conv = GATv2Conv(d, hidden // heads, heads=heads, dropout=dropout)
            self.convs.append(conv)
            if self.norms is not None:
                self.norms.append(nn.BatchNorm1d(hidden) if norm == "batch" else nn.LayerNorm(hidden))
            if self.skips is not None:
                self.skips.append(nn.Identity() if d == hidden else nn.Linear(d, hidden, bias=False))
            d = hidden
        self.head = nn.Linear(hidden, out_dim)

    @property
    def uses_graph(self) -> bool:
        return self.kind != "mlp"

    def forward(self, x, edge_index=None, return_emb: bool = False):
        for i, conv in enumerate(self.convs):
            h_in = x
            x = F.dropout(x, self.dropout, self.training)
            x = conv(x) if self.kind == "mlp" else conv(x, edge_index)
            if self.norms is not None:
                x = self.norms[i](x)
            x = F.relu(x)
            if self.skips is not None:
                x = x + self.skips[i](h_in)
        emb = x
        out = self.head(F.dropout(x, self.dropout, self.training))
        return (out, emb) if return_emb else out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
