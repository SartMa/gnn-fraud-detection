"""MLP baseline and three PyG GNNs with one shared shape (CARE-GNN is in care.py).

    input -> [conv -> ReLU -> dropout] x layers -> Linear head (2 classes)

The output of the last conv block is the node embedding (``forward(..., return_emb=True)``),
used later for t-SNE. ``layers`` can go to 4 or 8 for over-smoothing ablations.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

NET_MODELS = ("mlp", "gcn", "sage", "gatv2")
MODELS = NET_MODELS + ("care",)


class Net(nn.Module):
    def __init__(self, kind: str, in_dim: int, hidden: int = 64, layers: int = 2,
                 dropout: float = 0.5, heads: int = 4, out_dim: int = 2,
                 cached: bool = False):
        super().__init__()
        if kind not in NET_MODELS:
            raise ValueError(f"unknown model {kind!r}; choose from {NET_MODELS}")
        self.kind, self.dropout = kind, dropout
        self.convs = nn.ModuleList()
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
            d = hidden
        self.head = nn.Linear(hidden, out_dim)

    @property
    def uses_graph(self) -> bool:
        return self.kind != "mlp"

    def forward(self, x, edge_index=None, return_emb: bool = False):
        for conv in self.convs:
            x = F.dropout(x, self.dropout, self.training)
            x = conv(x) if self.kind == "mlp" else conv(x, edge_index)
            x = F.relu(x)
        emb = x
        out = self.head(F.dropout(x, self.dropout, self.training))
        return (out, emb) if return_emb else out


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
