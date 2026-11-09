"""Dataset loading for Elliptic, YelpChi and Amazon.

Every dataset comes back as one PyG ``Data`` object with the same fields:

    x           float [N, F]   features, standardised with training-set statistics
    edge_index  long  [2, E]   undirected, no self-loops, no duplicates
    y           long  [N]      1 = fraud/illicit, 0 = genuine/licit, -1 = unlabelled
    train_mask, val_mask, test_mask   bool [N]   (labelled nodes only)
    time        long  [N]      Elliptic only: time step 1..49
    relations   dict[str, long [2, E_r]]   the separate edge types, for CARE-GNN
                YelpChi: rur (same user), rtr (same product+month), rsr (same product+star)
                Amazon:  upu (same product), usu (same star in a week), uvu (similar text)
                Elliptic: in / out (money received / sent; directed, so the two differ)
                Same convention as edge_index: row 0 = neighbour (source), row 1 = target.

Splits
    Elliptic : temporal. train = steps 1-29, val = 30-34, test = 35-49
               (the paper's train 1-34 / test 35-49, with 30-34 held out for tuning).
    YelpChi, Amazon : stratified random 40 / 20 / 40 over labelled nodes, fixed seed.
               Amazon's first 3,305 nodes are unlabelled (as in the CARE-GNN code).

edge_index is the merged graph that every model except CARE-GNN uses: the .mat file's
'homo' matrix for YelpChi/Amazon, and the money-flow graph made undirected for Elliptic.
"""
from __future__ import annotations

import os
import os.path as osp
import urllib.request
import zipfile

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, remove_self_loops, to_undirected

DATASETS = ("elliptic", "yelpchi", "amazon")
_FRAUD = {
    "yelpchi": ("FraudYelp", "YelpChi.mat"),
    "amazon": ("FraudAmazon", "Amazon.mat"),
}
_RELATIONS = {
    "yelpchi": ("rur", "rtr", "rsr"),
    "amazon": ("upu", "usu", "uvu"),
}
# data.dgl.ai is a CDN in front of this S3 bucket; some networks fail the TLS handshake
# with the CDN but reach the bucket fine.
_FRAUD_MIRRORS = ("https://data.dgl.ai/dataset", "https://dgl-data.s3.amazonaws.com/dataset")
SPLIT_SEED = 42  # data split is fixed; model seeds vary separately


def _download_fraud(name: str, root: str) -> str:
    zip_name, mat_name = _FRAUD[name]
    raw = osp.join(root, "raw_fraud")
    mat = osp.join(raw, mat_name)
    if not osp.exists(mat):
        os.makedirs(raw, exist_ok=True)
        zpath = osp.join(raw, zip_name + ".zip")
        for i, base in enumerate(_FRAUD_MIRRORS):
            url = f"{base}/{zip_name}.zip"
            print(f"Downloading {url}")
            try:
                urllib.request.urlretrieve(url, zpath)
                break
            except OSError as e:
                if i == len(_FRAUD_MIRRORS) - 1:
                    raise
                print(f"  failed ({e}); trying the next mirror")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(raw)
        os.remove(zpath)
    return mat


def _stratified_split(y: np.ndarray, idx: np.ndarray, frac=(0.4, 0.2, 0.4), seed=SPLIT_SEED):
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in np.unique(y[idx]):
        ci = idx[y[idx] == c]
        ci = ci[rng.permutation(len(ci))]
        n_tr = int(round(frac[0] * len(ci)))
        n_va = int(round(frac[1] * len(ci)))
        parts[0].append(ci[:n_tr])
        parts[1].append(ci[n_tr:n_tr + n_va])
        parts[2].append(ci[n_tr + n_va:])
    return [np.concatenate(p) for p in parts]


def _mask(n: int, idx) -> torch.Tensor:
    m = torch.zeros(n, dtype=torch.bool)
    m[torch.as_tensor(idx, dtype=torch.long)] = True
    return m


def _load_fraud(name: str, root: str) -> Data:
    import scipy.io as sio

    m = sio.loadmat(_download_fraud(name, root))
    x = torch.tensor(m["features"].toarray(), dtype=torch.float)
    y = torch.tensor(m["label"].ravel(), dtype=torch.long)
    coo = m["homo"].tocoo()
    edge_index = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)

    labelled = np.arange(len(y))
    if name == "amazon":
        labelled = labelled[3305:]
        y[:3305] = -1
    tr, va, te = _stratified_split(y.numpy(), labelled)
    n = len(y)
    return Data(x=x, edge_index=edge_index, y=y,
                train_mask=_mask(n, tr), val_mask=_mask(n, va), test_mask=_mask(n, te))


def _load_elliptic(root: str) -> Data:
    import pandas as pd
    from torch_geometric.datasets import EllipticBitcoinDataset

    ds = EllipticBitcoinDataset(osp.join(root, "elliptic"))
    d = ds[0]
    # PyG drops the time-step column; read it back from the raw CSV (same row order).
    feat_csv = osp.join(root, "elliptic", "raw", "elliptic_txs_features.csv")
    cols = pd.read_csv(feat_csv, header=None, usecols=[1, 2])
    time = torch.tensor(cols[1].values, dtype=torch.long)
    assert torch.allclose(torch.tensor(cols[2].values, dtype=torch.float), d.x[:, 0]), \
        "row order of raw CSV does not match the PyG dataset"

    y = d.y.clone()  # PyG: 0 licit, 1 illicit, 2 unknown
    y[y == 2] = -1
    lab = y >= 0
    return Data(x=d.x, edge_index=d.edge_index, y=y, time=time,
                train_mask=lab & (time <= 29),
                val_mask=lab & (time >= 30) & (time <= 34),
                test_mask=lab & (time >= 35))


def _clean(ei: torch.Tensor, n: int, undirected: bool = True) -> torch.Tensor:
    ei, _ = remove_self_loops(ei)
    if undirected:
        ei = to_undirected(ei, num_nodes=n)
    return coalesce(ei, num_nodes=n)


def _relations(name: str, root: str, n: int) -> dict:
    """The separate edge types (see module docstring), each cleaned like edge_index."""
    if name == "elliptic":
        from torch_geometric.datasets import EllipticBitcoinDataset

        flow = EllipticBitcoinDataset(osp.join(root, "elliptic"))[0].edge_index  # sender -> receiver
        # "in": a node's neighbours are its senders; "out": its receivers.
        return {"in": _clean(flow, n, undirected=False),
                "out": _clean(flow.flip(0), n, undirected=False)}
    import scipy.io as sio

    m = sio.loadmat(_download_fraud(name, root))
    rels = {}
    for r in _RELATIONS[name]:
        coo = m[f"net_{r}"].tocoo()
        rels[r] = _clean(torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long), n)
    return rels


def load_dataset(name: str, root: str = "data") -> Data:
    """Load (and cache) one dataset in the common format described above."""
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
    cache = osp.join(root, "processed", f"{name}.pt")
    if osp.exists(cache):
        data = torch.load(cache, weights_only=False)
        if "relations" not in data:  # cache written before CARE-GNN was added
            data.relations = _relations(name, root, data.num_nodes)
            torch.save(data, cache)
        return data

    data = _load_elliptic(root) if name == "elliptic" else _load_fraud(name, root)
    data.edge_index = _clean(data.edge_index, data.num_nodes)
    data.relations = _relations(name, root, data.num_nodes)

    # Standardise with training statistics only (no test leakage).
    tr = data.x[data.train_mask]
    mu, sd = tr.mean(0), tr.std(0)
    data.x = (data.x - mu) / torch.where(sd > 1e-8, sd, torch.ones_like(sd))
    data.name = name

    os.makedirs(osp.dirname(cache), exist_ok=True)
    torch.save(data, cache)
    return data


def describe(data: Data) -> str:
    n, e = data.num_nodes, data.edge_index.size(1)
    parts = [f"{data.name}: {n:,} nodes, {e:,} directed edges (avg degree {e / n:.1f}), "
             f"{data.num_features} features"]
    for s in ("train", "val", "test"):
        m = getattr(data, f"{s}_mask")
        yy = data.y[m]
        parts.append(f"  {s:5s}: {int(m.sum()):6,} labelled, {int(yy.sum()):5,} fraud "
                     f"({100 * yy.float().mean():.1f}%)")
    rels = getattr(data, "relations", None) or {}
    if rels:
        parts.append("  relations: " + ", ".join(f"{r} {ei.size(1):,}" for r, ei in rels.items()))
    return "\n".join(parts)
