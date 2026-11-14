# Catching Fraudsters Who Try to Look Normal

GNN course project (Semester 7). **Question:** can graph neural networks spot fraud when
fraudsters hide by connecting to honest users, so that their neighbourhood looks clean?

Team: Bojja Sunhith Reddy · Chandrahas Reddy · Vignesh Pasupuleti · Sarthak Maheshwari

The course brief is `GNN Project Information.pdf` and our Milestone 1 deck is
`Catching Fraudsters Who Try to Look Normal (1).pptx`.

---

## Project status

| Milestone | Status |
|---|---|
| 1. Proposal: datasets, task, why features + edges (22 Sep) | ✅ Presented |
| 2. Three GNNs on three datasets, tuned and benchmarked | ✅ GCN, GraphSAGE, CARE-GNN (+ GATv2 and an MLP baseline) |
| 3. Two of six analyses on the largest dataset (Elliptic) | ✅ Robustness + error analysis by graph structure, all five models ([Milestone 3](#milestone-3-analyses-on-elliptic)) |
| Presentation for Milestones 2 + 3 (late Nov 2026) | ⬜ Not started |

### Done
- **Data pipeline** for all three datasets, with one shared format, fixed splits, and features scaled using training statistics only (`gnnfraud/data.py`).
- **Models:** MLP (no-graph baseline), GCN, GraphSAGE and GATv2, all built from PyG layers (`gnnfraud/models.py`).
- **Training and evaluation:** early stopping on validation AUPRC, with the decision threshold chosen on validation. Test data is never used for any choice (`gnnfraud/engine.py`).
- **Hyperparameter tuning on Kaggle (T4 GPU, 5.4 h):** 20 random configurations for each model–dataset pair, then 5 seeds of each pair's best configuration (`results/tune.jsonl`, `results/final.jsonl`).
- **Elliptic refit:** tuned configurations retrained on all of time steps 1–34, the same training set as Weber et al. 2019 (`results/refit.jsonl`).
- **Comparison with published results:** Weber et al. 2019, BWGNN (ICML 2022) and GADBench (NeurIPS 2023). See [Results](#results).
- **CARE-GNN** (Dou et al., CIKM 2020), written from the paper because it isn't in PyG (`gnnfraud/care.py`). It went through the same tuning, 5 seeds and Elliptic refit as the other models, plus ablations, a reproduction check against the paper and a check of what its neighbour filter keeps. See [CARE-GNN](#care-gnn). These runs used a local RTX 4070 Laptop GPU, not Kaggle.

- **Milestone 3 analyses on Elliptic (Kaggle T4):** robustness to edge removal, camouflage edges, feature noise and feature camouflage, and errors by node degree and neighbour labels, for all five models × 5 seeds (`results/analysis/`). See [Milestone 3](#milestone-3-analyses-on-elliptic).

### Left to do
1. **Optional checks:**
   - Run GraphSAGE on YelpChi once without feature scaling. Our YelpChi numbers are much higher than GADBench's. For CARE-GNN, scaling explains most of the gap ([reproduction check](#reproduction-check-against-the-paper)).
   - Find out why GCN on Elliptic (0.47 F1) is so far below Weber's GCN (0.63).
2. **Slides** for the late-November presentation. Figures: `results/analysis/robustness.png`, `results/analysis/topology.png`.

---

## Datasets

| | Elliptic (largest) | YelpChi | Amazon |
|---|---|---|---|
| Node | Bitcoin transaction | review | reviewer account |
| Edge | money flow (made undirected) | same user / same product+rating / same product+month (merged) | same product / same star in a week / similar reviews (merged) |
| Nodes / directed edges | 203,769 / 468,710 | 45,954 / 7,693,958 | 11,944 / 8,796,784 |
| Features | 165 | 32 | 25 |
| Fraud rate (labelled) | 9.8% | 14.5% | 9.5% |
| Split | temporal: train 1–29, val 30–34, test 35–49 | stratified random 40/20/40 | stratified random 40/20/40 (first 3,305 nodes unlabelled) |
| Source | PyG `EllipticBitcoinDataset` | DGL `FraudYelp.zip` (.mat) | DGL `FraudAmazon.zip` (.mat) |

All data downloads automatically on first use, with no DGL install needed.

## Models

| Model | How it uses neighbours | What it tests |
|---|---|---|
| MLP | ignores the graph | baseline: is the graph useful at all? |
| GCN | averages all neighbours, weighted by degree | does blind averaging fail under camouflage? |
| GraphSAGE | keeps a node's own features separate from the neighbour summary | does this protect the lone fraudster? |
| GATv2 | learns a weight for each neighbour | does learning which neighbours to trust help? |
| CARE-GNN | per relation, drops the neighbours whose predicted label differs most; RL learns how many to keep | the method built for camouflaged fraud |

Shared architecture: `[conv → ReLU → dropout] × L → Linear`. The output of the last conv
layer is the node embedding, for t-SNE. CARE-GNN has the same outer shape, with a CARE layer
as the conv (see [CARE-GNN](#care-gnn)).

---

## Results

Test-set means ± standard deviation over 5 seeds. The primary metric is **AUPRC**, with fraud-class F1 alongside it.
Accuracy is misleading at a 10% fraud rate.

### AUPRC

| | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic (refit, train 1–34) | 0.606 ± 0.024 | 0.523 ± 0.058 | **0.692 ± 0.024** | 0.674 ± 0.017 | 0.539 ± 0.069 |
| YelpChi | 0.602 ± 0.004 | 0.319 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 | 0.693 ± 0.010 |
| Amazon | 0.879 ± 0.017 | 0.610 ± 0.002 | **0.896 ± 0.003** | 0.891 ± 0.011 | 0.865 ± 0.005 |

### Fraud-class F1 (threshold chosen on validation)

| | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic (refit) | 0.632 | 0.468 | **0.657** | 0.638 | 0.517 |
| YelpChi | 0.562 | 0.355 | **0.650** | 0.596 | 0.642 |
| Amazon | 0.832 | 0.592 | 0.832 | **0.841** | 0.808 |

### AUROC

| | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic (refit) | 0.904 | 0.880 | **0.921** | 0.905 | 0.878 |
| YelpChi | 0.868 | 0.709 | 0.911 | 0.887 | **0.916** |
| Amazon | 0.967 | 0.909 | **0.970** | **0.970** | 0.966 |

On Elliptic, the table above uses the refit. With the original training set (steps 1–29, selected on 30–34), CARE-GNN gets 0.409 AUPRC. MLP gets 0.488, GCN 0.471, GraphSAGE 0.581 and GATv2 0.590.

**What this says**
- **GCN is below the no-graph MLP on all three datasets.** Averaging over neighbours hurts when fraudsters connect to honest nodes, which is the camouflage effect.
- **GraphSAGE is best overall.** Keeping a node's own features separate from the neighbour summary is what helps.
- **CARE-GNN helps most where camouflage is strongest.** YelpChi is the dataset with the most camouflage: only about 18% of a fraud review's R-T-R/R-S-R neighbours are fraud. There CARE-GNN is second on AUPRC (0.693), clearly above GATv2 and the MLP, with the best AUROC of all models (0.916). Its neighbour filter is responsible: without it, AUPRC falls to 0.577 ([ablation](#ablation)). On Amazon and Elliptic it is below the MLP. CARE-GNN sums a node and its neighbours before one shared weight matrix, so it can't keep the node's own features apart the way GraphSAGE does. On Amazon, giving it the merged graph (less neighbour mixing) lifts it to 0.891.
- **On Amazon the graph adds little:** the features alone already reach about 0.88 AUPRC.
- **Elliptic collapses after time step 43** (the dark-market shutdown reported by Weber et al.). For steps 35–42, MLP, GraphSAGE and GATv2 reach about 0.66 F1, GCN 0.43 and CARE-GNN 0.50. Every model is at 0.03 or less for steps 43–49.

### Comparison with published results

| | Reference | Theirs | Ours |
|---|---|---|---|
| Elliptic, illicit F1 (same test steps 35–49) | Weber et al. 2019 | MLP 0.653 · GCN 0.628 · Skip-GCN 0.705 · RF 0.788 | MLP 0.632 · GCN 0.468 · SAGE 0.657 |
| YelpChi, AUROC (same 40/20/40 split) | BWGNN paper, ICML 2022 | GraphSAGE 78.3 · CARE-GNN 76.2 · BWGNN 90.5 | GraphSAGE 91.1 · GATv2 88.7 · CARE-GNN 91.6 |
| Amazon, AUROC (same split) | BWGNN paper | GraphSAGE 87.0 · CARE-GNN 90.5 · BWGNN 98.1 | GraphSAGE 97.0 · GATv2 97.0 · CARE-GNN 96.6 |
| YelpChi / Amazon, AUROC (40% train) | CARE-GNN paper, CIKM 2020 | CARE-GNN 75.7 / 89.7 | CARE-GNN 91.6 / 96.6 (paper's settings and preprocessing: see [reproduction check](#reproduction-check-against-the-paper)) |
| YelpChi / Amazon, AUPRC (tuned, 70% train) | GADBench, NeurIPS 2023 | GraphSAGE 46.6 / 82.5 · XGBoost+graph 91.1 / 93.3 | GraphSAGE 72.0 / 89.6 |

Tree models (random forest, XGBoost) beat every GNN in both Weber and GADBench. Expect that question in the presentation.

---

## CARE-GNN

Dou et al., *Enhancing GNN-based Fraud Detectors against Camouflaged Fraudsters*, CIKM 2020.
It isn't in PyG, so `gnnfraud/care.py` implements it from the paper (Section 3, Eq. 2–11),
checked against the authors' code (YingtongDou/CARE-GNN).

### How it works

Each CARE layer does the following for every relation (edge type) separately:

1. **Label-aware similarity.** A one-layer MLP gives each node a fraud score, trained
   directly on the labels (the "Simi" loss). The distance between two nodes is
   `|tanh(s_v) − tanh(s_u)|`. It compares predicted labels rather than raw features,
   because a camouflaged fraudster can fake its features.
2. **Top-p filter.** Keep the `ceil(p_r · degree)` neighbours with the smallest distance and drop the rest.
3. **Aggregate.** Average the kept neighbours within each relation. Then sum the node itself
   and each relation's average, weighted by `p_r`, through one weight matrix:
   `h_v = ReLU(W [h_v + Σ_r p_r · mean_kept_r(h_u)] + b)`.
4. **Reinforcement learning for `p_r`.** Once per epoch, compare the mean distance between
   fraud training nodes and their kept neighbours with the previous epoch's. If it did not
   rise, raise `p_r` by 0.02; if it rose, lower `p_r` by 0.02. When the last 10 moves sum to
   at most 2 in absolute value, `p_r` has converged and stops moving.

Loss = cross-entropy + 2 × Simi loss. Every epoch trains on a class-balanced sample: all
fraud training nodes plus as many random genuine ones (the paper's under-sampling). The
other models use class weights instead.

**Relations used.** YelpChi gets R-U-R (same user), R-T-R (same product, same month) and
R-S-R (same product, same star rating). Amazon gets U-P-U (same product), U-S-U (same star
rating within a week) and U-V-U (similar review text). These come from the `net_*` matrices
in the `.mat` files. Elliptic has one kind of edge, so CARE-GNN gets the same undirected
graph as the other models. Splitting it into money-in and money-out relations is tested in
the [ablation](#ablation).

**Differences from the paper and the reference code** (all deliberate):

| | Paper / reference code | Here | Why |
|---|---|---|---|
| Batching | mini-batches of 1,024 (YelpChi) / 256 (Amazon) nodes, 31 epochs | full batch: one step per epoch on the balanced sample, early stopping on validation AUPRC | same protocol as our other models; the DGL example does the same |
| ReLU on the neighbour mean (Eq. 8) | yes | no | the reference code's row-normalised features are (almost) all ≥ 0, so there the ReLU does next to nothing; on our standardised features it would erase every negative value |
| Simi loss with more than 1 layer | layer 1 only (the paper uses 1 layer) | every layer | otherwise layers 2–3 would select neighbours with an untrained MLP |
| RL terminal condition (Eq. 7) | in the paper; a TODO in the code | implemented | |
| Self-loops inside relations | added by the reference code | none | the node's own embedding already enters through `h_v` |
| Features | row-normalised raw features | standardised with training statistics, like all our models | fair comparison; the effect is measured in the [reproduction check](#reproduction-check-against-the-paper) |

### Tuned configurations and learned thresholds

The search space and budget were the same as for the other models (20 random configurations, then 5 seeds).

| | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| Best config | 2 layers, 64 dims, dropout 0.2, lr 1e-3, wd 5e-4 | 3 layers, 128 dims, dropout 0.2, lr 1e-3, wd 0 | 1 layer, 64 dims, dropout 0.2, lr 5e-3, wd 5e-4 |
| Learned `p` (mean of 5 seeds) | layer 1: 0.38 · layer 2: 0.35 | R-U-R / R-T-R / R-S-R — layer 1: 0.50 / 0.50 / 0.50 · layer 2: 0.47 / 0.42 / 0.40 · layer 3: 0.34 / 0.28 / 0.30 | U-P-U / U-S-U / U-V-U: 0.38 / 0.32 / 0.44 |
| s/epoch · params · peak GPU memory | 0.048 s · 15,145 · 577 MB | 0.118 s · 37,797 · 808 MB | 0.032 s · 1,820 · 671 MB |

Run times are from an RTX 4070 Laptop GPU, so they can't be compared directly with the other models' Kaggle T4 times.

The RL behaves as the paper describes. On YelpChi it keeps R-U-R (same user, the
homophilous relation) at the highest threshold and filters R-T-R and R-S-R hardest.
Most thresholds stop moving within 11–25 epochs.

### Does the filter keep the right neighbours?

`python -m gnnfraud.cli care-filter` retrains seed 0 of each final run (it reproduces the
final run's test AUPRC to ±0.002). For test nodes, it then measures the share of
neighbours with the same label as the node, over all neighbours and over the neighbours
CARE keeps. The fraud-node columns are the camouflage case (`results/care_filter.json`).

| Dataset | Relation (layer) | `p` | Fraud nodes: all → kept | Genuine nodes: all → kept |
|---|---|---|---|---|
| YelpChi | R-U-R (3) | 0.34 | 0.907 → 0.925 | 0.998 → 0.998 |
| YelpChi | R-T-R (3) | 0.28 | 0.177 → **0.379** | 0.859 → 0.922 |
| YelpChi | R-S-R (3) | 0.28 | 0.187 → **0.387** | 0.867 → 0.921 |
| Amazon | U-P-U (1) | 0.38 | 0.176 → **0.383** | 0.875 → 0.986 |
| Amazon | U-S-U (1) | 0.32 | 0.066 → **0.163** | 0.977 → 0.991 |
| Amazon | U-V-U (1) | 0.50 | 0.068 → **0.117** | 0.980 → 0.991 |
| Elliptic | money flow (1) | 0.10 | 0.395 → 0.440 | 0.982 → 0.991 |

The filter roughly doubles the share of fraud neighbours that a fraudster keeps in the
camouflaged relations. Even so, 60–90% of what it keeps is still honest, so filtering
reduces camouflage but does not remove it.

### Ablation

Each row is the tuned configuration with one change, 5 seeds, test AUPRC
(`results/care_ablation.jsonl`). Elliptic uses the original protocol (train on steps 1–29,
select on 30–34), not the refit. The first two changes are the paper's own ablation
(Fixed-All and Fixed-Half, its Figure 4).

| Variant | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| **CARE-GNN** (RL thresholds, separate relations, under-sampling) | 0.409 ± 0.054 | 0.693 ± 0.010 | 0.865 ± 0.005 |
| Fixed-All: keep every neighbour, no RL | 0.423 ± 0.048 | 0.577 ± 0.007 | 0.825 ± 0.002 |
| Fixed-Half: keep the closest 50%, no RL | 0.390 ± 0.023 | 0.679 ± 0.004 | 0.861 ± 0.002 |
| Merged graph as one relation | – | 0.638 ± 0.004 | **0.891 ± 0.002** |
| Elliptic split into money-in / money-out relations | **0.476 ± 0.025** | – | – |
| Class weights instead of under-sampling | 0.441 ± 0.041 | **0.705 ± 0.009** | 0.866 ± 0.004 |

- **Filtering is what makes CARE-GNN work.** Keeping every neighbour costs 0.116 AUPRC on
  YelpChi and 0.040 on Amazon. On Elliptic, where a fraud node's neighbours are 40% fraud
  anyway, it makes no difference.
- **The RL adds little on top of a fixed filter.** Learned thresholds beat keeping the closest
  50% by about 0.01 (0.014 on YelpChi, 0.004 on Amazon). Most of the gain comes from ranking
  neighbours by predicted label, not from the exact share kept.
- **Separate relations help on YelpChi (+0.055) but hurt on Amazon (−0.026).** In Eq. 9 the node
  and the neighbour means of all relations are summed before the one shared weight matrix.
  Three relations add about 1.1× the node's own features in neighbour averages (the
  thresholds sum to about 1.1). The merged graph adds about 0.35×. On Amazon the node's own
  features carry the signal, so less mixing is better. With the merged graph, CARE-GNN
  matches GATv2 (0.891). It also scores higher on validation (0.897 vs 0.885), so tuning the
  relation choice would have picked it.
- **On Elliptic, money direction matters (+0.067).** With separate money-in and money-out
  relations, in 4 of 5 seeds the RL drives the first layer's money-out threshold down to
  about 0.1 and keeps money-in at 0.5.
- **Under-sampling is not what holds CARE-GNN back.** The class weights the other models use
  give the same or slightly better results.

### Reproduction check against the paper

Our CARE-GNN scores far higher than the paper's (AUROC 91.6 vs 75.7 on YelpChi). To check
whether the implementation is at fault, `care-paper` runs the paper's configuration
(1 layer, 64 dims, lr 0.01, weight decay 1e-3, λ1 = 2) twice:

- on the reference code's row-normalised raw features;
- on our standardised features.

`--epochs 31` caps training at the reference code's length. Test results over 5 seeds (`results/care_paper.jsonl`):

| | YelpChi AUROC | YelpChi AUPRC | Amazon AUROC | Amazon AUPRC |
|---|---|---|---|---|
| CARE-GNN paper (40% train, best test epoch) | 75.7 | – | 89.7 | – |
| Paper settings, row-normalised, 31 epochs | 80.6 ± 0.4 | 0.407 | 92.8 ± 0.4 | 0.824 |
| Paper settings, row-normalised, early stopping | 81.9 ± 2.0 | 0.438 | 93.3 ± 0.7 | 0.834 |
| Paper settings, standardised, 31 epochs | 85.0 ± 0.4 | 0.535 | 96.3 ± 0.3 | 0.847 |
| Paper settings, standardised, early stopping | 87.9 ± 0.2 | 0.602 | 96.9 ± 0.1 | 0.885 |
| Tuned, standardised (main results) | 91.6 ± 0.2 | 0.693 | 96.6 ± 0.1 | 0.865 |

- **With the paper's preprocessing and training length, we land within 5 AUROC points
  (YelpChi) and 3 points (Amazon) of the paper.** Most of our advantage comes from the
  features. Row normalisation discards each feature's scale. On Amazon it is dominated by a
  few features up to 5,525, which squash the rest. Standardising alone is worth 6 points
  (YelpChi) and 4 points (Amazon). Longer training adds 0.5–3 points, and tuning (3 layers on
  YelpChi) adds about 4.
- **The remaining gap was not isolated.** Candidates: mini-batch vs full-batch training, the
  paper's tanh distance vs the reference code's raw logit, the reference code's self-loops,
  and our 40/20/40 split vs the paper's 40/60.
- **On Amazon the paper's own settings beat our tuned config** (0.885 vs 0.865 AUPRC, level with
  the MLP's 0.879). Their weight decay of 1e-3 is outside our shared search space. The main
  table keeps the validation-selected config, like every other model, but the tuned Amazon
  number slightly understates CARE-GNN.
- The same scaling effect probably explains why our GraphSAGE numbers are far above the
  published ones (see [Left to do](#left-to-do)).

## Milestone 3: analyses on Elliptic

Elliptic is the largest dataset, so both analyses run on it. Each uses all five models
(the three chosen GNNs plus GATv2 and the MLP control) with 5 seeds. Every run in
`results/refit.jsonl` is retrained with the same config, seed, epoch count and threshold:
train on steps 1–34, test on steps 35–49. The retrained models match the refit numbers
(mean clean AUPRC: GCN 0.526 vs 0.523, GraphSAGE 0.692 vs 0.692, CARE-GNN 0.536 vs 0.539;
the MLP's match exactly). The rest of the gap is GPU non-determinism. Code: `gnnfraud/analysis.py`.
Notebook: `kaggle/analysis/` (about 25 min on a T4). Outputs: `results/analysis/`.

### Analysis 1: robustness

The trained models are **not** retrained. Only what they see at test time changes, which
mimics a fraudster adapting after the model is deployed. Random perturbations are drawn
3 times. The threshold stays the one chosen before.

| Perturbation | What it simulates |
|---|---|
| Edges removed (10–100%) | missing data; at 100% every GNN sees no graph at all |
| Camouflage edges (k = 1–20) | each test fraudster links to k random licit transactions of the same time step, the camouflage in our title |
| Feature noise (std 0.1–1.0) | noisy or unreliable features, on all nodes |
| Feature camouflage (a = 0.25–1) | test fraudsters' features moved a of the way to the average licit transaction; at a = 1 every fraudster looks like the average licit transaction |

![robustness](results/analysis/robustness.png)

Test AUPRC, mean over 5 seeds × draws (chance = 0.065):

| Perturbation | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| clean | 0.606 | 0.526 | **0.692** | 0.677 | 0.536 |
| 50% of edges removed | 0.606 | 0.577 | **0.668** | 0.664 | 0.564 |
| all edges removed | 0.606 | 0.663 | **0.686** | 0.636 | 0.654 |
| 1 camouflage edge per fraudster | **0.606** | 0.218 | 0.580 | 0.585 | 0.547 |
| 5 camouflage edges | **0.606** | 0.083 | 0.435 | 0.344 | 0.508 |
| 20 camouflage edges | **0.606** | 0.076 | 0.374 | 0.123 | 0.451 |
| feature noise std 0.5 | 0.353 | 0.452 | **0.579** | 0.559 | 0.406 |
| feature noise std 1.0 | 0.208 | 0.315 | 0.370 | **0.385** | 0.248 |
| feature camouflage a = 0.5 | 0.417 | 0.420 | **0.546** | 0.423 | 0.346 |
| feature camouflage a = 0.75 | 0.205 | 0.338 | **0.349** | 0.282 | 0.238 |
| feature camouflage a = 1 | 0.114 | 0.188 | 0.137 | **0.207** | 0.206 |

Fraud F1 on steps 35–42, before the dark-market shutdown (clean → 5 camouflage edges → 20 camouflage edges):
MLP 0.715 → 0.715 → 0.715, GCN 0.523 → 0.004 → 0.000, GraphSAGE 0.727 → 0.240 → 0.108,
GATv2 0.721 → 0.327 → 0.067, **CARE-GNN 0.576 → 0.571 → 0.544**.

- **Camouflage edges are the attack that works.** A single link from each fraudster to an
  honest transaction cuts GCN from 0.526 to 0.218 AUPRC. Five links push it to chance.
  GATv2's attention does not save it: 0.677 → 0.123 at 20 links. GraphSAGE degrades more slowly,
  because its own-feature weight still carries the signal.
- **CARE-GNN is the only GNN that holds up against camouflage edges.** Its fraud F1 barely
  moves (0.576 → 0.544 at 20 links), because the label-aware filter drops the added licit
  neighbours. That is exactly what it was designed for, and the clearest win for CARE-GNN
  anywhere in the project. It is still below the MLP, which ignores the graph and so cannot
  be attacked through it.
- **On Elliptic, the graph does not help the clean models much.** With every edge removed, GCN
  *improves* (0.526 → 0.663, above the MLP) and so does CARE-GNN (0.536 → 0.654). GraphSAGE is
  unchanged (0.692 → 0.686). 71 of the 165 features already summarise each node's neighbours,
  so the graph adds little that the features don't. For GCN, blending in neighbours costs more than it gives.
- **The graph helps when the features are attacked.** With noisy features, every GNN loses
  less than the MLP: at std 0.5, GraphSAGE keeps 0.579 vs the MLP's 0.353. Averaging over neighbours
  cancels independent noise. With camouflaged features (a = 0.5–0.75), GraphSAGE and GCN keep
  more signal than the MLP, because their neighbours still look suspicious.
- **The trade-off:** relying on the graph protects against feature camouflage and exposes the
  model to edge camouflage. Relying on features does the opposite. Of the GNNs, GraphSAGE
  balances the two best. CARE-GNN is the most robust to edge camouflage. GCN is the most fragile.

### Analysis 2: errors by graph structure

Test nodes are grouped by degree and by the true labels of their *labelled* neighbours.
The labels are used only for grouping, never by the models.
"None same label" for a fraud node means every labelled neighbour is licit: a fraudster
camouflaged in the real data, not one we created. The MLP never sees the graph, so within a
group the gap between a GNN and the MLP is the graph's effect. Shown for steps 35–42. After step 43,
every model fails for reasons unrelated to structure. The full tables, including
false-positive rates, AUPRC and steps 35–49, are in `results/analysis/topology.json`.

![topology](results/analysis/topology.png)

Fraud recall (share of fraudsters caught), steps 35–42, mean over 5 seeds:

| Fraud node's labelled neighbours | # fraud | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|---|
| none labelled | 467 | 0.681 | 0.496 | **0.705** | 0.653 | 0.511 |
| **all licit (camouflaged)** | 236 | **0.710** | 0.210 | 0.517 | 0.683 | 0.392 |
| mixed | 55 | 0.371 | 0.247 | 0.353 | 0.465 | **0.469** |
| all fraud | 156 | 0.469 | 0.472 | 0.495 | **0.527** | 0.481 |

| Degree | # fraud | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|---|
| 1 | 569 | **0.635** | 0.376 | 0.589 | 0.606 | 0.385 |
| 2 | 288 | 0.725 | 0.499 | 0.691 | **0.741** | 0.706 |
| 3–4 | 40 | 0.165 | 0.260 | 0.235 | **0.340** | 0.240 |
| 5+ | 17 | 0.153 | 0.012 | **0.259** | 0.141 | 0.024 |

- **Camouflaged fraudsters are where GNNs lose.** The MLP catches 71% of fraudsters whose
  labelled neighbours are all licit. GCN catches 21%, CARE-GNN 39% and GraphSAGE 52%. Only GATv2 (68%)
  nearly keeps up: attention can down-weight the honest neighbours. This is the
  edge-camouflage result of analysis 1 again, this time in the natural data.
- **The graph helps when neighbours are fraud too.** For fraudsters with all-fraud or mixed
  neighbours, the GNNs match or beat the MLP (GATv2 0.527 and CARE-GNN 0.469 vs the MLP's 0.469 and 0.371).
  Within that group, AUPRC rises from the MLP's 0.31 to 0.50–0.51 for GraphSAGE and GATv2.
- **Guilt by association.** Licit transactions whose labelled neighbours are all fraud get
  flagged by GCN (5.1% false positives) and GATv2 (2.3%), but never by the MLP or GraphSAGE (0%).
- **Most fraud has degree 1–2** (857 of 914 fraud nodes in steps 35–42). On degree 1, GCN
  averages the node 50/50 with its single neighbour and catches 38% vs the MLP's 64%.
  Higher-degree fraudsters are rare and hard for every model (recall ≤ 0.34).

### What both analyses say

Camouflage through edges is the main weakness of GNN fraud detectors on Elliptic. It shows up
in the real data, for fraudsters whose neighbours are all licit, and it can be created
on purpose with a handful of links. The architecture decides how much it hurts: GCN's forced averaging
collapses, GraphSAGE's separate self-weight and GATv2's attention limit the damage, and
CARE-GNN's label-aware filter is the only defence that holds up as more links are added.
In return, the graph protects against noisy or camouflaged features, which the MLP cannot handle.

---

## How to run

The MLP/GCN/GraphSAGE/GATv2 results were trained on Kaggle (T4 GPU). CARE-GNN's were
trained on a laptop GPU ([section 4](#4-care-gnn-on-a-local-gpu)). Without a GPU, the
laptop is only for setup and quick smoke tests.

### 1. Local setup (once)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python pyg_lib -f https://data.pyg.org/whl/torch-2.6.0+cpu.html
```

### 2. Local smoke test (seconds to minutes)

```bash
.venv/bin/python -m gnnfraud.cli info                                    # downloads + summarises all datasets
.venv/bin/python -m gnnfraud.cli train -d amazon -m sage --epochs 5      # one short run
.venv/bin/python -m gnnfraud.cli --out results summary                   # table from results/final.jsonl
.venv/bin/python -m gnnfraud.cli --out results summary --file refit.jsonl
```

### 3. Training on Kaggle

You need the Kaggle CLI with an API token in `~/.kaggle/`. The notebooks are set up
for the `sartma` account. To use a different account, change the `id` fields in
`kaggle/**/kernel-metadata.json` and `kaggle/code_dataset/dataset-metadata.json`.

```bash
# a) upload the current code as a new version of the private dataset sartma/gnnfraud-code
kaggle/push_code.sh "what changed"
kaggle datasets status sartma/gnnfraud-code          # wait for "ready"

# b) full tuning + final seeds (GPU, about 5.5 h): kaggle/gnn_fraud_kaggle.ipynb
kaggle kernels push -p kaggle

# c) Elliptic refit on steps 1-34 (GPU, about 7 min): kaggle/refit/elliptic_refit.ipynb
#    reads final.jsonl from the attached gnn-fraud-tuning output
kaggle kernels push -p kaggle/refit

# d) Milestone 3 analyses on Elliptic (GPU, about 25 min): kaggle/analysis/elliptic_analysis.ipynb
#    reads results/refit.jsonl, which push_code.sh uploads with the code
kaggle kernels push -p kaggle/analysis

# e) check progress, then download outputs
kaggle kernels status sartma/gnn-fraud-tuning
kaggle kernels output sartma/gnn-fraud-tuning -p kaggle_output
kaggle kernels output sartma/gnn-fraud-elliptic-refit -p kaggle_output/refit
kaggle kernels output sartma/gnn-fraud-elliptic-analysis -p kaggle_output/analysis
#    then copy the .jsonl files (and results/analysis/) into results/ and commit them
```

**Resuming:** `tune`, `final` and `refit` add one JSON line per run and skip runs that
are already saved. If a Kaggle session is cut off, attach its output to the notebook and
run it again. It carries on where it stopped.

**Kaggle gotcha:** an attached previous output also contains an old copy of
`gnnfraud/*.py`. The notebooks therefore load the code only from a path containing
`gnnfraud-code`.

### 4. CARE-GNN on a local GPU

CARE-GNN is full-batch and needs no `pyg_lib`, so a venv that reuses an existing CUDA
torch is enough. On Windows, use `.venv/Scripts/python.exe` in place of `.venv/bin/python`.
The results took about 1.5 h on an RTX 4070 Laptop GPU: tuning, final seeds and refit
about 1 h, plus ablations and checks.

```bash
uv venv .venv --system-site-packages        # reuse the CUDA torch already installed
uv pip install --python .venv/bin/python torch_geometric

PY=".venv/bin/python -W ignore -m gnnfraud.cli"
$PY tune -d all -m care --trials 20          # appends to results/tune.jsonl
$PY final -d all -m care --seeds 5           # results/final.jsonl
$PY refit -m care                            # Elliptic steps 1-34 -> results/refit.jsonl

# ablations (results/care_ablation.jsonl), each = best tuned config with one change
F="--seeds 5 --file care_ablation.jsonl"
$PY final -d all -m care --set rl=false p_init=1.0 --tag fixed-all $F
$PY final -d all -m care --set rl=false p_init=0.5 --tag fixed-half $F
$PY final -d yelpchi amazon -m care --set relations=homo --tag merged-graph $F
$PY final -d elliptic -m care --set relations=multi --tag in-out $F
$PY final -d all -m care --set undersample=false class_weight=true --tag class-weights $F
$PY summary --file care_ablation.jsonl

$PY care-filter                              # what the filter keeps -> results/care_filter.json
$PY care-paper                               # paper settings, row-norm vs standardised features
$PY care-paper --epochs 31                   # ... and the reference code's training length
$PY summary --file care_paper.jsonl
```

If `data.dgl.ai` fails with an SSL error, the download falls back to the S3 bucket behind it.

### CLI reference

```
python -m gnnfraud.cli [--root data] [--out results] [--threads N] <command>
  info     [-d DATASETS]                 dataset summaries (incl. CARE relations)
  train    -d DATASET -m MODEL [--hidden --layers --dropout --lr --epochs ...]   one run
  tune     -d all -m gcn sage gatv2 mlp care --trials 20 --hours 9                random search
  final    -d all -m ... --seeds 5 [--set KEY=VALUE ...] [--tag T] [--file F]
                                         best tuned config per pair, N seeds (--set: ablations)
  refit    [-m MODELS] [--src DIR]       Elliptic: retrain final runs on steps 1-34
  care-filter [-d DATASETS]              CARE-GNN: same-label share of all vs kept neighbours
  care-paper  [--epochs 31]              CARE-GNN with the paper's settings, two feature scalings
  analysis [--src DIR] [--draws 3] [--report-only]
                                         Elliptic: robustness + error analysis by graph structure
  summary  [--file final.jsonl]          mean ± std table (tagged runs listed separately)
```

CARE-GNN options (for `train` or `--set`): `lambda_sim` (2), `rl` (true), `rl_step` (0.02),
`p_init` (0.5), `undersample` (true), `relations` (auto = separate relations on
YelpChi/Amazon and the merged graph on Elliptic; also `multi` or `homo`).

Search space: hidden {32, 64, 128}, layers {1, 2, 3}, dropout {0, 0.2, 0.5},
lr {1e-2, 5e-3, 1e-3}, weight decay {0, 5e-4}, GATv2 heads {2, 4}. Training uses up to 500 epochs,
stopping after 50 epochs without improvement in validation AUPRC, with class-weighted cross-entropy.
CARE-GNN uses the paper's balanced under-sampling instead of class weights.
GCN, GraphSAGE and the MLP train on the whole graph at once. GATv2 on YelpChi and Amazon
samples neighbours per batch: 15, then 10 per hop, in batches of 1,024 nodes.

---

## Repository layout

```
gnnfraud/            data.py · models.py · care.py (CARE-GNN) · engine.py (train/eval) · cli.py
gnnfraud/analysis.py Milestone 3: perturbations, errors by degree / neighbour labels, figures
kaggle/              gnn_fraud_kaggle.ipynb (tune+final) · refit/ (Elliptic refit) · analysis/ (Milestone 3)
                     code_dataset/ (metadata for the Kaggle code upload) · push_code.sh
results/             tune.jsonl · final.jsonl · refit.jsonl  (one JSON line per run:
                     config, val/test metrics, per-epoch time, parameters, Elliptic F1 per time step;
                     CARE-GNN runs add learned thresholds per epoch and the GPU name)
                     care_ablation.jsonl · care_paper.jsonl · care_filter.json  (CARE-GNN checks;
                     their s/epoch is ~4x too high because 3 runs shared the GPU, so take
                     efficiency numbers from final.jsonl / refit.jsonl only)
                     analysis/  robustness.jsonl · topology.json · *.png · preds/ (test-node
                                probabilities per model and seed; seed 0 adds embeddings)
requirements.txt
```

## References
- Weber et al., *Anti-Money Laundering in Bitcoin*, KDD Workshop 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Dou et al., *Enhancing GNN-based Fraud Detectors against Camouflaged Fraudsters* (CARE-GNN), CIKM 2020. [arXiv:2008.08692](https://arxiv.org/abs/2008.08692)
- Tang et al., *Rethinking Graph Neural Networks for Anomaly Detection* (BWGNN), ICML 2022. [arXiv:2205.15508](https://arxiv.org/abs/2205.15508)
- Tang et al., *GADBench*, NeurIPS 2023. [arXiv:2306.12251](https://arxiv.org/abs/2306.12251)
