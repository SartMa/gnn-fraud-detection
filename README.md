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
| 3. Two of six analyses on the largest dataset (Elliptic) | ⬜ Not started |
| Presentation for Milestones 2 + 3 (late Nov 2026) | ⬜ Not started |

### Done
- **Data pipeline** for all three datasets, with one shared format, fixed splits, and features scaled using training statistics only (`gnnfraud/data.py`).
- **Models:** MLP (no-graph baseline), GCN, GraphSAGE and GATv2, all built from PyG layers (`gnnfraud/models.py`).
- **Training and evaluation:** early stopping on validation AUPRC, with the decision threshold chosen on validation. Test data is never used for any choice (`gnnfraud/engine.py`).
- **Hyperparameter tuning on Kaggle (T4 GPU, 5.4 h):** 20 random configurations for each model–dataset pair, then 5 seeds of each pair's best configuration (`results/tune.jsonl`, `results/final.jsonl`).
- **Elliptic refit:** tuned configurations retrained on all of time steps 1–34, the same training set as Weber et al. 2019 (`results/refit.jsonl`).
- **Comparison with published results:** Weber et al. 2019, BWGNN (ICML 2022) and GADBench (NeurIPS 2023). See [Results](#results).
- **CARE-GNN** (Dou et al., CIKM 2020), written from the paper because it isn't in PyG (`gnnfraud/care.py`). It went through the same tuning, 5 seeds and Elliptic refit as the other models, plus ablations, a reproduction check against the paper and a check of what its neighbour filter keeps. See [CARE-GNN](#care-gnn). These runs used a local RTX 4070 Laptop GPU, not Kaggle.
- **Dropout, residual connections and normalisation** for the MLP, GCN, GraphSAGE and GATv2 on all three datasets, 3 seeds per variant. Residual connections are the change that matters, mostly for GCN. See [Dropout, residual connections and normalisation](#dropout-residual-connections-and-normalisation).

### Left to do
1. **Two analyses on Elliptic, across all three models** (GCN, GraphSAGE, CARE-GNN). Proposed: **robustness** (drop 10–50% of edges, add Gaussian noise to features) and **error analysis by graph structure** (accuracy by node degree, and by whether a node's neighbours share its class). `care.label_agreement` already measures neighbour label agreement for CARE.
   Two analyses of the brief's six are already covered on Elliptic for all three models, so they could be presented instead ([Hyperparameters, depth and cost](#hyperparameters-depth-and-cost-all-models)):
   - **Ablation:** depth 1, 2, 3, 4 and 8 layers.
   - **Efficiency:** time per epoch, inference time, parameters and peak GPU memory, all on one GPU.
2. **Optional checks:**
   - Run GraphSAGE on YelpChi once without feature scaling. Our YelpChi numbers are much higher than GADBench's. For CARE-GNN, scaling explains most of the gap ([reproduction check](#reproduction-check-against-the-paper)).
   - Find out why GCN on Elliptic (0.47 F1) is so far below Weber's GCN (0.63).
3. **Slides** for the late-November presentation.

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
| YelpChi | 0.602 ± 0.004 | 0.318 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 | 0.693 ± 0.010 |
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
- **GraphSAGE is best overall.** Keeping a node's own features separate from the neighbour summary is what helps. Giving GCN that separate path through a residual connection lifts it from 0.611 to 0.884 on Amazon and from 0.316 to 0.475 on YelpChi (3 seeds; see [dropout, residual connections and normalisation](#dropout-residual-connections-and-normalisation)).
- **CARE-GNN helps most where camouflage hurts most.** On YelpChi the features alone are weak (MLP 0.602), and only about 18% of a fraud review's R-T-R/R-S-R neighbours are fraud, against 91% for R-U-R. Amazon's fraudsters have even fewer fraud neighbours (6–18% per relation), but there the features alone reach 0.879, so the camouflage matters less. There CARE-GNN is second on AUPRC (0.693), clearly above GATv2 and the MLP, with the best AUROC of all models (0.916). Its filter does keep more fraud neighbours for fraudsters, but the [ablation](#ablation) shows that most of the gain comes from how much weight the neighbour average gets, not from which neighbours are kept. On Amazon and Elliptic it is below the MLP. CARE-GNN sums a node and its neighbours before one shared weight matrix, so it can't keep the node's own features apart the way GraphSAGE does. On Amazon, giving it the merged graph (less neighbour mixing) lifts it to 0.891.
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
   `--set combine=concat` (not in the paper) concatenates instead of summing,
   `W [h_v ‖ Σ_r p_r · mean_kept_r(h_u)]`, so the node's own features get their own weights
   as in GraphSAGE. The default, `combine=sum`, is the paper's.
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

On average over seeds, the RL keeps R-U-R (same user, the homophilous relation) at the
highest threshold and filters R-T-R and R-S-R hardest. This does not hold in every seed: at
layer 3, R-U-R is highest in only 3 of 5 seeds. Thresholds stop moving within 11–25 epochs.

**YelpChi's layer-1 thresholds never move.** In every seed and relation, they bounce
0.50 ↔ 0.52 (or 0.48). Raising p adds farther neighbours, which raises the distance the
reward measures, so the RL mostly reacts to its own last move. After 10 alternating rewards,
the stopping rule (Eq. 7) freezes p at 0.50 at epoch 11. Deeper layers drift down before
stopping at epochs 18–24, because their inputs change faster during training. Frozen at
epoch 11: 15 of 15 thresholds in layer 1, 10 of 15 in layer 2, 1 of 15 in layer 3.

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
select on 30–34), not the refit.

In the paper, the threshold p_r does two jobs: it sets how many neighbours are kept, and it
weights their average in Eq. 9. The paper's own ablation (Fixed-All and Fixed-Half, its
Figure 4) changes both at once. Rows B and C are our controls to separate the two effects:
B keeps every neighbour at half weight, and C keeps a fixed random half (`--set p_weight=0.5`
and `--set random_select=true`).

| Variant | Neighbours kept | Weight on their average | Elliptic | YelpChi | Amazon |
|---|---|---|---|---|---|
| A. Fixed-All (paper): no filter, no RL | all | 1.0 | 0.423 ± 0.048 | 0.577 ± 0.007 | 0.825 ± 0.002 |
| B. Keep all, half weight (control) | all | 0.5 | 0.416 ± 0.054 | 0.686 ± 0.002 | 0.862 ± 0.003 |
| C. Random half (control) | random 50% | 0.5 | 0.367 ± 0.032 | 0.658 ± 0.006 | 0.847 ± 0.006 |
| D. Fixed-Half (paper): closest 50%, no RL | closest 50% | 0.5 | 0.390 ± 0.023 | 0.679 ± 0.004 | 0.861 ± 0.002 |
| **E. CARE-GNN** (RL thresholds) | closest p_r | p_r | 0.409 ± 0.054 | 0.693 ± 0.010 | 0.865 ± 0.005 |
| Merged graph as one relation | | | – | 0.638 ± 0.004 | **0.891 ± 0.002** |
| Elliptic split into money-in / money-out relations | | | **0.476 ± 0.025** | – | – |
| Class weights instead of under-sampling | | | 0.441 ± 0.041 | 0.705 ± 0.009 | 0.866 ± 0.004 |
| Concatenate node and neighbours (`combine=concat`, not in the paper) | closest p_r | p_r | 0.468 ± 0.040 | **0.749 ± 0.006** | 0.883 ± 0.005 |

- **Most of the gain over Fixed-All comes from the weight, not the filter.** Halving the
  weight on the neighbour average while keeping every neighbour (A → B) gives +0.109 AUPRC on
  YelpChi and +0.037 on Amazon. Everything CARE-GNN adds on top of that (B → E) is +0.007
  and +0.003.
- **The label-aware choice carries some signal.** Choosing the half by predicted label beats
  choosing it at random (C → D: +0.021 on YelpChi, +0.014 on Amazon). But dropping neighbours,
  even well-chosen ones, does not beat keeping them all at half weight (D vs B). The RL adds
  +0.014 / +0.004 over a fixed 50%. On Elliptic, every variant falls within the noise.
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
- **Concatenating instead of summing is the biggest single improvement.**
  - **What changes:** `W [h_v ‖ Σ_r p_r · mean_r]` gives the node's own features a weight of
    their own, as GraphSAGE does, instead of mixing them with the neighbour averages before
    one shared W. Nothing else changes: same tuned config, filter and RL.
  - **Test AUPRC rises on all three datasets:** +0.059 on Elliptic, +0.056 on YelpChi and
    +0.018 on Amazon. AUROC and fraud F1 rise too. On YelpChi it reaches 0.749, above
    GraphSAGE's 0.720.
  - **Validation agrees on YelpChi and Amazon** (0.733 vs 0.680 and 0.892 vs 0.885), so model
    selection would have picked it. On Elliptic, validation is lower (0.885 vs 0.901), so
    the Elliptic gain may be noise.
  - **Caveats:**
    - W has twice the input columns, so the model has about 2× the parameters (YelpChi
      74,661 vs 37,797).
    - The config was tuned for the sum, not re-tuned.
    - On YelpChi the best epochs (488–494) are at the 500-epoch cap, as for GraphSAGE.
  - **It confirms the ablation's lesson:** what limits CARE-GNN is how its aggregation mixes
    the node with its neighbours, not which neighbours it picks.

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

---

## Hyperparameters, depth and cost (all models)

Everything in this section ran on one RTX 4070 Laptop GPU, one job at a time. Test AUPRC is
the mean of 3 seeds. Elliptic uses the original protocol: train on steps 1–29, select on
30–34, no refit.

### What mattered in the random search

How much mean validation AUPRC changes between a hyperparameter's best and worst value,
averaged over the three datasets (`results/tune.jsonl`, 20 configurations per model and dataset).

| | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Layers | 0.023 | 0.065 | 0.017 | 0.031 | 0.034 |
| Hidden size | 0.009 | 0.023 | 0.030 | 0.034 | 0.045 |
| Dropout | 0.056 | 0.045 | 0.045 | 0.061 | 0.064 |
| Learning rate | 0.033 | **0.104** | 0.015 | 0.021 | 0.022 |
| Weight decay | 0.005 | 0.023 | 0.008 | 0.017 | 0.015 |

- **Dropout matters most for four of the five models.** For GCN it's the learning rate: on Amazon, lr 0.001 gives 0.469 and lr 0.01 gives 0.683.
- **Validation is a reliable guide on YelpChi but a weak one on Elliptic.** Spearman correlation between validation and test AUPRC across the 20 configurations is 0.82–0.99 on YelpChi but 0.31–0.85 on Elliptic.

### Depth: one controlled sweep per model

Each model's tuned configuration with only the number of layers changed
(`results/sweep_depth_*.jsonl`). `*` marks the tuned depth.

| Test AUPRC | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic · MLP | 0.529 | 0.434 | 0.500* | 0.510 | 0.491 |
| Elliptic · GCN | 0.410 | 0.475* | 0.452 | 0.427 | 0.336 |
| Elliptic · GraphSAGE | 0.564 | 0.614* | 0.561 | 0.558 | 0.427 |
| Elliptic · GATv2 | 0.550* | 0.535 | 0.435 | 0.549 | out of GPU memory |
| Elliptic · CARE-GNN | 0.512 | 0.368* | 0.477 | 0.345 | 0.334 |
| YelpChi · MLP | 0.570 | 0.603 | 0.604* | 0.603 | 0.597 |
| YelpChi · GCN | 0.276 | 0.319 | 0.316* | 0.276 | 0.262 |
| YelpChi · GraphSAGE | 0.640 | 0.707 | 0.719* | **0.721** | 0.718 |
| YelpChi · GATv2 | 0.657 | 0.653* | 0.263 | – | – |
| YelpChi · CARE-GNN | 0.593 | 0.687 | 0.684* | 0.683 | 0.636 |
| Amazon · MLP | 0.894 | 0.876 | 0.874* | 0.876 | 0.893 |
| Amazon · GCN | 0.611* | 0.644 | 0.531 | 0.513 | 0.331 |
| Amazon · GraphSAGE | 0.890 | 0.895 | 0.894* | 0.896 | 0.893 |
| Amazon · GATv2 | 0.893 | **0.899*** | 0.888 | – | – |
| Amazon · CARE-GNN | 0.868* | 0.843 | 0.818 | 0.797 | 0.683 |

GATv2 on YelpChi and Amazon samples neighbours per hop (15, then 10). From 4 hops on, the
sample covers most of the graph, so depths 4 and 8 were not run there.

- **GCN over-smooths.** From its best depth to 8 layers it loses 0.313 on Amazon (0.644 → 0.331) and 0.139 on Elliptic.
- **GraphSAGE barely changes with depth** (−0.003 on YelpChi and Amazon at 8 layers). Its separate weight for the node itself acts like a skip connection.
- **CARE-GNN is in between** (−0.185 on Amazon, −0.051 on YelpChi). **GATv2 collapses at 3 layers on YelpChi** (0.263).
- **Depth doesn't matter for the MLP,** which has no graph to over-smooth.

### Dropout, residual connections and normalisation

Each model's tuned configuration with one change, 3 seeds (`results/sweep_tricks_*.jsonl`).
The unchanged runs are the depth sweep's. Two options were added to the MLP, GCN, GraphSAGE and
GATv2 for this (`gnnfraud/models.py`):

- **Residual connection** (`--set residual=true`): each layer's input is added to its output,
  `h = ReLU(norm(conv(dropout(x)))) + skip(x)`, in the order of PyG's `DeepGCNLayer` "res" block.
  Where input and output sizes differ (the first layer, for every tuned model here), `skip` is a
  learned linear map without bias. Elsewhere it is the identity.
- **Normalisation** (`--set norm=batch` or `norm=layer`): BatchNorm or LayerNorm on each
  layer's output, before the ReLU.

Both are off by default, and off builds exactly the model every earlier run used. Dropout was
tried at the two values of {0, 0.2, 0.5} each model wasn't tuned to. GATv2 at 8 layers was not
run (out of memory on Elliptic, too slow with sampling on the others).

Test AUPRC, with validation AUPRC in brackets. `*` marks the tuned dropout; **bold** is the
variant with the highest validation AUPRC for that model, which tuning would have picked.

| Test AUPRC (validation) | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| MLP · dropout 0 | 0.408 (0.833) | 0.537 (0.529) | 0.874* (0.903) |
| dropout 0.2 | 0.452 (0.880) | 0.604* (0.602) | 0.891 (0.898) |
| dropout 0.5 | 0.500* (0.895) | 0.512 (0.498) | 0.857 (0.871) |
| + residual | 0.393 (0.868) | **0.627 (0.619)** | **0.892 (0.907)** |
| + BatchNorm | 0.584 (0.892) | 0.598 (0.602) | 0.884 (0.896) |
| + LayerNorm | **0.387 (0.907)** | 0.596 (0.598) | 0.887 (0.881) |
| GCN · dropout 0 | 0.376 (0.839) | 0.310 (0.314) | 0.604 (0.678) |
| dropout 0.2 | 0.450 (0.884) | 0.316* (0.321) | 0.611* (0.687) |
| dropout 0.5 | 0.475* (0.889) | 0.295 (0.307) | 0.597 (0.665) |
| + residual | 0.424 (0.862) | **0.475 (0.461)** | **0.884 (0.889)** |
| + BatchNorm | **0.492 (0.915)** | 0.270 (0.290) | 0.601 (0.681) |
| + LayerNorm | 0.426 (0.908) | 0.281 (0.291) | 0.616 (0.691) |
| GraphSAGE · dropout 0 | 0.418 (0.904) | 0.625 (0.614) | 0.890 (0.897) |
| dropout 0.2 | 0.535 (0.938) | 0.719* (0.724) | 0.894* (0.901) |
| dropout 0.5 | 0.614* (0.950) | 0.619 (0.622) | 0.864 (0.886) |
| + residual | 0.533 (0.936) | **0.736 (0.729)** | **0.911 (0.913)** |
| + BatchNorm | **0.559 (0.961)** | 0.709 (0.713) | 0.892 (0.901) |
| + LayerNorm | 0.660 (0.959) | 0.720 (0.719) | 0.879 (0.885) |
| GATv2 · dropout 0 | 0.521 (0.911) | 0.644 (0.634) | 0.899* (0.887) |
| dropout 0.2 | 0.550* (0.949) | 0.653* (0.646) | 0.881 (0.883) |
| dropout 0.5 | 0.553 (0.931) | 0.542 (0.544) | 0.834 (0.850) |
| + residual | 0.441 (0.893) | **0.712 (0.708)** | **0.889 (0.895)** |
| + BatchNorm | **0.665 (0.958)** | 0.648 (0.647) | 0.881 (0.883) |
| + LayerNorm | 0.564 (0.955) | 0.646 (0.639) | 0.895 (0.894) |

At 8 layers, where plain GCN over-smooths:

| Test AUPRC (validation) | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| GCN · plain | 0.336 (0.860) | 0.262 (0.276) | 0.331 (0.398) |
| + residual | 0.420 (0.898) | 0.472 (0.458) | 0.893 (0.893) |
| + BatchNorm | 0.213 (0.879) | 0.264 (0.280) | 0.331 (0.372) |
| + residual + BatchNorm | 0.429 (0.865) | 0.472 (0.463) | 0.899 (0.898) |
| GraphSAGE · plain | 0.427 (0.914) | 0.718 (0.722) | 0.893 (0.903) |
| + residual | 0.401 (0.903) | 0.727 (0.714) | 0.905 (0.913) |
| + BatchNorm | 0.560 (0.959) | 0.619 (0.621) | 0.893 (0.900) |
| + residual + BatchNorm | 0.441 (0.913) | 0.742 (0.737) | 0.907 (0.909) |

`python scripts/tricks_summary.py` prints these tables; add `--long` for standard deviations and
changes against the tuned model.

**What this says**
- **Residual connections help on YelpChi and Amazon.** Validation picks them for all 8
  model–dataset pairs there, and test AUPRC goes up in 7 of the 8 (+0.017 to +0.274, with
  GATv2 on YelpChi going from 0.653 to 0.712). The exception is GATv2 on Amazon (−0.010).
- **GCN gains most: 0.611 → 0.884 on Amazon and 0.316 → 0.475 on YelpChi.** Amazon's GCN has
  one layer, so the only change there is a learned weight on the node's own features,
  `ReLU(GCN(x)) + W·x`. That is the separate self weight GraphSAGE has built in. It closes
  almost all of GCN's gap to GraphSAGE on Amazon (0.894) and about 40% of it on YelpChi (0.719).
  This is the same lesson as CARE-GNN's concatenation variant ([ablation](#ablation)): when most
  of a fraudster's neighbours are honest, the node's own features need their own path.
- **Residual connections also stop GCN from over-smoothing; BatchNorm alone doesn't.** At 8
  layers, a residual connection takes GCN from 0.331 to 0.893 on Amazon and from 0.262 to 0.472
  on YelpChi, about where residual GCN is at its tuned depth. BatchNorm alone leaves it at 0.331
  and 0.264, and lowers it on Elliptic (0.213). GraphSAGE hardly over-smooths, but residual +
  BatchNorm at 8 layers gives its best YelpChi score (0.742, validation 0.737). That is close to
  CARE-GNN with concatenation (0.749, 5 seeds).
- **Normalisation changes little on YelpChi and Amazon:** within ±0.02. The exceptions are GCN
  on YelpChi (BatchNorm −0.046, LayerNorm −0.035) and GraphSAGE + BatchNorm at 8 layers on
  YelpChi (0.619 ± 0.050, unstable across seeds).
- **Elliptic doesn't follow this pattern, and its validation is a poor guide.**
  - Residual connections lower test AUPRC for every model, by 0.05–0.11, and lower validation too.
  - Validation picks a normalisation for every model instead. That pick beats the tuned model on
    test for GCN (+0.017) and GATv2 (+0.115, to 0.665), but not for GraphSAGE (−0.055).
  - For the MLP, the pick is LayerNorm, which has the best validation score (0.907) and the worst
    test score (0.387). MLP + BatchNorm reaches 0.584 on test with validation flat.
- **We haven't isolated why residual connections hurt on Elliptic.** One candidate: the skip
  carries each layer's input around the dropout, which weakens the regularisation, and Elliptic
  is where removing dropout hurts most (next point).
- **Dropout: the tuned value is right.** Changing it lowered test AUPRC in 22 of 24 cases. The
  exceptions:
  - the MLP on Amazon with 0.2 (+0.017; its validation is lower, so tuning was right not to pick it);
  - GATv2 on Elliptic with 0.5 (+0.003, within noise).

  Removing dropout on Elliptic costs every model 0.03–0.20. On YelpChi, the MLP and GraphSAGE
  lose 0.07–0.10 at both 0 and 0.5, and GATv2 loses 0.111 at 0.5.
- **Two Elliptic caveats:**
  - **BatchNorm sees more than the training nodes.** Training is full-batch on the whole graph,
    so BatchNorm's statistics include the features (never the labels) of unlabelled and
    test-period nodes. Message passing sees those features anyway, but for the MLP it is new
    information about the shifted test period. We haven't tested whether that explains the MLP's
    gain.
  - **Weber et al.'s Skip-GCN** is GCN with a skip connection, and it beat their GCN on F1 (0.705
    vs 0.628). Here GCN + residual also raises Elliptic F1 (0.444 → 0.499) and AUROC
    (0.873 → 0.889), even though AUPRC falls (0.475 → 0.424).
- **Noise:** over 3 seeds, the standard deviation of test AUPRC is at most 0.015 in nearly every
  YelpChi and Amazon cell, but 0.02–0.11 in most Elliptic cells. Elliptic differences under
  about 0.05 shouldn't be read as real.

### CARE-GNN's similarity-loss weight λ₁

Same setup, only λ₁ changed (`results/sweep_lambda_*.jsonl`; λ₁ = 2 is seeds 0–2 of the final runs).

| Test AUPRC | λ₁ = 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| Elliptic | 0.478 | 0.436 | 0.415 | 0.367 | 0.347 |
| YelpChi | 0.692 | 0.705 | 0.697 | 0.686 | 0.690 |
| Amazon | 0.842 | 0.868 | 0.868 | 0.868 | 0.868 |

- **On Amazon, without the loss (λ₁ = 0) the scorer is untrained.** The RL then keeps most neighbours (thresholds 0.85 / 0.85 / 0.61) and AUPRC drops by 0.026.
- **Any λ₁ > 0 gives the same result on Amazon.** With one layer, λ₁ only scales the gradient of the scorer's own parameters, which Adam normalises away.
- **On Elliptic, test AUPRC falls as λ₁ grows** while validation stays flat at about 0.89.

### Cost on one GPU

Tuned configurations, median of 20 epochs after warm-up (`python -m gnnfraud.bench`, `results/bench.jsonl`):

| ms per epoch · parameters · peak MB | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | 19 · 7,490 · 476 | 26 · 14,914 · 591 | 53 · 75,522 · 1,064 | 88 · 43,010 · 2,284 | 40 · 15,145 · 577 |
| YelpChi | 6 · 37,506 · 321 | 81 · 37,506 · 1,166 | 67 · 74,370 · 743 | 1,049 · 42,242 · 913 | 99 · 37,797 · 811 |
| Amazon | 2 · 36,610 · 187 | 31 · 3,586 · 838 | 60 · 19,906 · 683 | 92 · 40,450 · 428 | 28 · 1,820 · 672 |

- **GATv2 on YelpChi and Amazon trains on sampled mini-batches,** which is why it is slow there.
- **At 8 layers, full-batch GATv2 on Elliptic needs 10.9 GB,** more than this 8 GB GPU has. Training runs out of memory, and the benchmark (which spills into shared system memory) takes 18.8 s per epoch.
- **Cost grows linearly with depth for the other GNNs.** At 8 layers, peak memory stays at or below 3.0 GB for all of them.
- Repeat timings vary by about ±20%.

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

# d) check progress, then download outputs
kaggle kernels status sartma/gnn-fraud-tuning
kaggle kernels output sartma/gnn-fraud-tuning -p kaggle_output
kaggle kernels output sartma/gnn-fraud-elliptic-refit -p kaggle_output/refit
#    then copy the .jsonl files into results/ and commit them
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
$PY final -d all -m care --set rl=false p_init=1.0 p_weight=0.5 --tag all-weight-half $F
$PY final -d all -m care --set rl=false p_init=0.5 random_select=true --tag random-half $F
$PY final -d all -m care --set rl=false p_init=0.5 --tag fixed-half $F
$PY final -d yelpchi amazon -m care --set relations=homo --tag merged-graph $F
$PY final -d elliptic -m care --set relations=multi --tag in-out $F
$PY final -d all -m care --set undersample=false class_weight=true --tag class-weights $F
$PY final -d all -m care --set combine=concat --tag concat $F
$PY summary --file care_ablation.jsonl

$PY care-filter                              # what the filter keeps -> results/care_filter.json
$PY care-paper                               # paper settings, row-norm vs standardised features
$PY care-paper --epochs 31                   # ... and the reference code's training length
$PY summary --file care_paper.jsonl
```

If `data.dgl.ai` fails with an SSL error, the download falls back to the S3 bucket behind it.

### 5. Depth, λ₁ and dropout/residual/normalisation sweeps, and the cost benchmark

The depth and λ₁ sweeps take about 4 hours on the laptop GPU, and the dropout/residual/normalisation
sweep about 6 (half of it is GATv2 on YelpChi). Run **one job at a time**: three in parallel
overloaded the 8 GB GPU and crashed. GATv2 with neighbour sampling needs `pyg_lib`. For
torch 2.14 + CUDA 13.0 on Windows there is a wheel:
`uv pip install --python .venv/Scripts/python.exe pyg_lib -f https://data.pyg.org/whl/torch-2.14.0+cu130.html`.

```bash
for D in elliptic yelpchi amazon; do
  for L in 1 2 3 4 8; do      # GATv2 on YelpChi/Amazon: 1 2 3 only
    $PY final -d $D -m mlp gcn sage gatv2 care --set layers=$L --tag layers-$L --seeds 3 --file sweep_depth_$D.jsonl
  done
  for LAM in 0 0.5 1 4; do
    $PY final -d $D -m care --set lambda_sim=$LAM --tag lambda-$LAM --seeds 3 --file sweep_lambda_$D.jsonl
  done
done
.venv/bin/python -m gnnfraud.bench                                   # tuned configs, all models
.venv/bin/python -m gnnfraud.bench -m mlp gcn sage care --layers 1 2 3 4 8

# dropout / residual / normalisation (baselines are the depth sweep's runs)
for D in elliptic yelpchi amazon; do
  F="--seeds 3 --file sweep_tricks_$D.jsonl"
  for M in mlp gcn sage gatv2; do
    $PY final -d $D -m $M --set residual=true --tag residual $F
    $PY final -d $D -m $M --set norm=batch --tag batchnorm $F
    $PY final -d $D -m $M --set norm=layer --tag layernorm $F
    for P in 0 0.2 0.5; do    # skip the model's tuned dropout: that run is in sweep_depth
      $PY final -d $D -m $M --set dropout=$P --tag dropout-$P $F
    done
  done
  for M in gcn sage; do
    $PY final -d $D -m $M --set layers=8 residual=true --tag layers-8-residual $F
    $PY final -d $D -m $M --set layers=8 norm=batch --tag layers-8-batchnorm $F
    $PY final -d $D -m $M --set layers=8 residual=true norm=batch --tag layers-8-res-bn $F
  done
done
python scripts/tricks_summary.py
```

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
  summary  [--file final.jsonl]          mean ± std table (tagged runs listed separately)
```

MLP/GCN/GraphSAGE/GATv2 options (for `train` or `--set`): `residual` (false), `norm` (none;
also `batch` or `layer`). Not available for CARE-GNN.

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
                     bench.py (same-GPU cost benchmark)
presentation/        care_gnn_slides.md (slide brief for the CARE-GNN part) · full_deck_draft.md
kaggle/              gnn_fraud_kaggle.ipynb (tune+final) · refit/ (Elliptic refit)
                     code_dataset/ (metadata for the Kaggle code upload) · push_code.sh
results/             tune.jsonl · final.jsonl · refit.jsonl  (one JSON line per run:
                     config, val/test metrics, per-epoch time, parameters, Elliptic F1 per time step;
                     CARE-GNN runs add learned thresholds per epoch and the GPU name)
                     care_ablation.jsonl · care_paper.jsonl · care_filter.json  (CARE-GNN checks;
                     their s/epoch is ~4x too high because 3 runs shared the GPU, so take
                     efficiency numbers from bench.jsonl)
                     sweep_depth_*.jsonl · sweep_lambda_*.jsonl · bench.jsonl  (all models)
                     sweep_tricks_*.jsonl  (dropout / residual / normalisation)
scripts/             care_ranking.py (CARE-GNN top-k ranking) · tricks_summary.py (tables above)
requirements.txt
```

## References
- Weber et al., *Anti-Money Laundering in Bitcoin*, KDD Workshop 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Dou et al., *Enhancing GNN-based Fraud Detectors against Camouflaged Fraudsters* (CARE-GNN), CIKM 2020. [arXiv:2008.08692](https://arxiv.org/abs/2008.08692)
- Tang et al., *Rethinking Graph Neural Networks for Anomaly Detection* (BWGNN), ICML 2022. [arXiv:2205.15508](https://arxiv.org/abs/2205.15508)
- Tang et al., *GADBench*, NeurIPS 2023. [arXiv:2306.12251](https://arxiv.org/abs/2306.12251)
