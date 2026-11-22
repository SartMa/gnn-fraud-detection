> **Five-model deck.** All results are in, including the depth sweeps and the cost benchmark. For
> the detailed CARE-GNN slides, use `care_gnn_slides.md`.

# Slide brief: "Catching Fraudsters Who Try to Look Normal", Milestones 2 + 3

This file is the complete content for a slide deck. Every number in it comes from our
experiment logs (`results/*.jsonl` in the repo). Please use the numbers exactly as given.
Do not round them differently, and do not invent any numbers.

---

## 0. Instructions for the slide designer

**Talk:** 10–15 minutes, GNN course project, presented by a team of four students to the
course instructor. Milestone 1 (the proposal) was already presented. This deck covers
Milestone 2 (three GNNs compared and tuned on three datasets) and the analysis the
instructor asked for (hyperparameters, depth, efficiency).

**Deck size:** 23 main slides plus an appendix of backup slides. Each main slide makes one
point, stated in its title. Slide titles below are written as that point, so keep them as
full sentences.

**Format:** 16:9. Clean and academic, with a white background. Equations in LaTeX. Use
the same footer on every slide: "GNN Course Project · Milestones 2 + 3" and the slide number.

**Colours.** Keep them consistent on every chart. These are colour-blind-safe (Okabe–Ito):

| Item | Colour |
|---|---|
| MLP (no graph) | grey `#8C8C8C` |
| GCN | orange `#E69F00` |
| GraphSAGE | blue `#0072B2` |
| GATv2 | pink `#CC79A7` |
| CARE-GNN (our main new model; highlight it) | green `#009E73` |
| Fraud / illicit | vermillion `#D55E00` |
| Genuine / licit | sky blue `#56B4E9` |

**Ordering:** datasets always appear as Elliptic, YelpChi, Amazon. Models always appear as
MLP, GCN, GraphSAGE, GATv2, CARE-GNN.

**Charts:**
- Put the value on every bar or point.
- Bar charts of AUPRC start at 0 and show a dashed line for "random guessing", which equals
  the fraud rate of the test set (given with each chart).
- Error bars or "±" values are the standard deviation over seeds.

**Speaker notes:** each slide has them under "Notes". Put them in the slide's notes field,
not on the slide.

---

## 1. Title slide

- **Title:** Catching Fraudsters Who Try to Look Normal
- **Subtitle:** Milestones 2 + 3: five models, three fraud graphs, and a camouflage-resistant GNN
- **Team:** Bojja Sunhith Reddy · Chandrahas Reddy · Vignesh Pasupuleti · Sarthak Maheshwari
- **Footer:** GNN Course Project · November 2026

Notes: Last time we asked whether GNNs can catch fraudsters who hide by connecting to
honest users. Today we answer it with five models on three real fraud graphs, including
CARE-GNN, a model built specifically for this problem, which we implemented ourselves.

---

## 2. Recap: one question, three real fraud graphs

**Question:** Can graph neural networks spot fraud when fraudsters connect to honest users
so that their neighbourhood looks clean?

**Task:** node classification, fraud vs genuine. Only labelled nodes are trained on and scored.

| | Elliptic (largest) | YelpChi | Amazon |
|---|---|---|---|
| Node | Bitcoin transaction | review | reviewer account |
| Edge | money flows between transactions | same user · same product + same star rating · same product + same month | same product · same star rating within a week · similar review text |
| Nodes | 203,769 | 45,954 | 11,944 |
| Edges | 234,355 | 3,846,979 | 4,398,392 |
| Features per node | 165 | 32 | 25 |
| Labelled nodes (fraud share) | 46,564 (9.8%) | 45,954 (14.5%) | 8,639 (9.5%) |
| Train / validation / test | by time: steps 1–29 / 30–34 / 35–49 | random 40% / 20% / 40% | random 40% / 20% / 40% |

Notes: Same three datasets as Milestone 1. Elliptic is the largest and is split by time, so
we always predict the future. YelpChi and Amazon have three kinds of edges each, which
matters for CARE-GNN later.

---

## 3. Fraudsters' neighbourhoods really do look honest

**Chart:** grouped bar chart, one group per dataset. Two bars per group:

1. Fraud node: what share of its neighbours are fraud (vermillion).
2. Genuine node: what share of its neighbours are genuine (sky blue).

This uses the merged graph that GCN, GraphSAGE and GATv2 see, and all labelled nodes.

| Dataset | Fraud node: share of neighbours that are fraud | Genuine node: share of neighbours that are genuine | Average neighbours per node |
|---|---|---|---|
| Elliptic | 54.1% | 97.6% | 2.3 |
| YelpChi | 18.4% | 86.8% | 167.4 |
| Amazon | 8.6% | 97.4% | 736.5 |

**Side box: not every edge type is camouflaged** (YelpChi, share of fraud neighbours for a fraud review):

| Edge type | Share of fraud neighbours for a fraud review |
|---|---|
| R-U-R: same user | 90.9% |
| R-T-R: same product, same month | 17.6% |
| R-S-R: same product, same star rating | 18.6% |

**Takeaway (large text):** On Amazon, 91% of a fraudster's neighbours are honest. If a model
simply averages its neighbours, the fraudster looks honest too.

Notes: This is the camouflage problem, measured on our data. Genuine nodes sit among genuine
nodes, but fraud nodes also sit mostly among genuine nodes. Some edge types are useful (two
reviews by the same user share the label 91% of the time), while others are mostly
camouflage. A good model has to tell these apart.

---

## 4. Five models, five ways to use the neighbours

| Model | How it uses neighbours | What it tests |
|---|---|---|
| MLP | ignores the graph | Baseline: is the graph useful at all? |
| GCN | averages all neighbours (degree-weighted) | Does blind averaging fail under camouflage? |
| GraphSAGE | keeps the node's own features separate from the neighbour average | Does protecting the node's own signal help? |
| GATv2 | learns a weight for each neighbour (attention) | Can the model learn which neighbours to trust? |
| CARE-GNN | per edge type, drops neighbours whose predicted label differs most, and learns how many to keep | The method designed for camouflaged fraud |

- **Badge:** "The three required GNNs: GCN · GraphSAGE · CARE-GNN. GATv2 and MLP are extra reference points."
- **Small print:** every model has the same outer shape: [graph layer → ReLU → dropout] × L layers → linear classifier.

Notes: GCN, GraphSAGE and CARE-GNN are our three GNNs. GATv2 is kept as an extra result
and the MLP is the no-graph baseline. GCN, GraphSAGE and GATv2 come from PyTorch Geometric.
CARE-GNN is not in any library, so we implemented it ourselves.

---

## 5. Same rules for every model: tuned fairly, tested once

Two columns.

**Left: protocol**
- Features standardised using training statistics only.
- Main metric: **AUPRC** (area under the precision–recall curve). Fraud is only 6–15% of
  nodes, so a model that calls everything genuine would have 85–94% accuracy and be useless.
  We also report fraud-class F1, with the threshold chosen on validation, and AUROC.
- Training stops when validation AUPRC hasn't improved for 50 epochs (500 at most).
- The test set is never used for any choice.
- Elliptic: after tuning, models are retrained on steps 1–34 (the same training set as
  Weber et al. 2019) and tested on steps 35–49.

**Right: tuning**
- Random search: 20 configurations for each of the 15 model–dataset pairs, 300 runs in total.
- The best configuration by validation AUPRC is then run with 5 seeds; we report mean ± std.

| Hyperparameter | Values searched |
|---|---|
| Layers | 1, 2, 3 |
| Hidden size | 32, 64, 128 |
| Dropout | 0, 0.2, 0.5 |
| Learning rate | 0.001, 0.005, 0.01 |
| Weight decay | 0, 0.0005 |
| GATv2 attention heads | 2, 4 |

- **Small print:** GPUs: Kaggle T4 for MLP/GCN/GraphSAGE/GATv2 tuning; a laptop RTX 4070 for CARE-GNN, the sweeps and the timing benchmark.

Notes: All five models get the same budget and the same selection rule, so differences come
from the models, not from how hard we tuned them.

---

## 6. CARE-GNN: decide which neighbours to listen to before averaging

**Diagram:** a left-to-right pipeline with 5 boxes and arrows.

1. **Multi-relational graph:** nodes, features, labels, R edge types.
2. **Label-aware similarity:** a tiny classifier scores every node's "fraudness"; neighbours are compared by that score.
3. **Neighbour filter (per edge type):** keep the top p_r share of most similar neighbours; reinforcement learning tunes p_r.
4. **Relation-aware aggregation:** average the kept neighbours within each edge type, then combine the edge types weighted by p_r.
5. **Classifier:** fraud or genuine.

Below the diagram, a two-column box: **two kinds of camouflage and the fix for each**.

| Camouflage | What the fraudster does | CARE-GNN's fix |
|---|---|---|
| Feature camouflage | makes its own features look normal | compare neighbours by *predicted label*, learned from labels, not by raw features |
| Relation camouflage | connects to many honest users | filter out dissimilar neighbours, separately for each edge type |

- **Citation:** Dou et al., "Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters", CIKM 2020.

Notes: CARE stands for CAmouflage-REsistant. It doesn't replace the GNN; it changes which
neighbours get aggregated and how edge types are combined.

---

## 7. Steps 1–2: score every node, keep only the most similar neighbours

**Step 1: label-aware similarity** (Eq. 2–4 in the paper). A one-layer MLP gives each node a
fraud score from its current embedding. The MLP is trained directly on the labels.

$$ s_v = \mathrm{MLP}^{(l)}\big(h_v^{(l-1)}\big), \qquad D^{(l)}(v,u) = \big|\tanh(s_v) - \tanh(s_u)\big| $$

$$ \mathcal{L}_{\text{Simi}} = \text{cross-entropy}\big(\sigma(s_v),\, y_v\big) \quad\text{(on labelled training nodes)} $$

**Step 2: top-p filter.** For node v and edge type r, sort the neighbours by distance and
keep the closest ⌈p_r · degree⌉.

**Visual:** 10 neighbour circles sorted by similarity:

```
0.98 0.95 0.90 0.85 0.80 | 0.65 0.55 0.40 0.30 0.10
```

With p = 0.5, the first 5 are kept (green) and the last 5 are dropped (grey, crossed out).
Label it "illustrative".

Notes: Comparing raw features would be fooled by feature camouflage. Comparing predicted
labels is harder to fake. Each node needs only one score, so this is cheap even with
millions of edges.

---

## 8. Steps 3–4: learn how many to keep, then combine edge types

**Step 3: reinforcement learning for p_r.** Done once per epoch, separately for each layer
and edge type.
- Measure G = the average distance between fraud training nodes and the neighbours they kept.
- If G did not go up since the last epoch: reward +1, so p_r += 0.02 (keep more).
- If G went up: reward −1, so p_r −= 0.02 (keep fewer).
- Stop updating p_r once the last 10 rewards sum to at most 2 in absolute value (it is oscillating, so it has converged).

**Step 4: relation-aware aggregation** (Eq. 8–9):

$$ h_v^{(l)} = \mathrm{ReLU}\Big( W^{(l)} \big[\, h_v^{(l-1)} + \sum_{r=1}^{R} p_r^{(l)} \cdot \mathrm{mean}_{u \in \text{kept}_r(v)}\, h_u^{(l-1)} \big] \Big) $$

The threshold p_r doubles as the weight of edge type r, so no extra attention parameters are needed.

**Loss** (Eq. 11):

$$ \mathcal{L} = \mathcal{L}_{\text{GNN}} + \lambda_1\, \mathcal{L}_{\text{Simi}}, \qquad \lambda_1 = 2 $$

Plus L2 regularisation. Each epoch trains on all fraud training nodes plus an equal number
of random genuine ones (class balancing by under-sampling).

Notes: The reinforcement learning here is a simple bandit: two actions (up or down), with a
reward from the change in distance. Starting value p = 0.5, step 0.02; these are the
paper's defaults.

---

## 9. We implemented CARE-GNN ourselves and checked it against the paper's code

Three columns.

**Column 1: built from scratch.** It isn't in PyTorch Geometric or any other library.
- About 200 lines of PyTorch, written from the paper and checked line by line against the authors' code.
- Neighbour selection is fully vectorised: one GPU sort per edge type handles millions of edges.
- Training time per epoch: 0.03–0.12 s on a laptop GPU.

**Column 2: verified.**
- Neighbour selection, averaging and gradients match a slow per-node reference implementation exactly.
- The threshold updates follow Eq. 5–7, including the stopping rule, which the authors' code leaves as a TODO.
- Retraining a run reproduces its test AUPRC to within 0.002.

**Column 3: deliberate differences from the paper.**

| Paper | Ours | Why |
|---|---|---|
| Mini-batches, 31 epochs | Full graph, early stopping | Same protocol as our other models |
| Row-normalised features | Standardised features | Same input for every model |
| ReLU on the neighbour mean | No ReLU there | It would erase every negative value of standardised features |
| Similarity loss on layer 1 only | On every layer | Deeper layers would otherwise filter with an untrained scorer |

Notes: Because we wrote it ourselves, we could also measure what its filter actually keeps,
which we show in a few slides.

---

## 10. GraphSAGE wins overall; CARE-GNN is runner-up on YelpChi; GCN loses everywhere

**Chart:** grouped bar chart of test AUPRC. Three groups (datasets), five bars each (models,
in model colours), with ± std as error bars. Dashed "random guessing" line per group:
Elliptic 0.065, YelpChi 0.145, Amazon 0.095.

| Test AUPRC (mean ± std, 5 seeds) | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic* | 0.606 ± 0.024 | 0.523 ± 0.058 | **0.692 ± 0.024** | 0.674 ± 0.017 | 0.539 ± 0.069 |
| YelpChi | 0.602 ± 0.004 | 0.319 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 | 0.693 ± 0.010 |
| Amazon | 0.879 ± 0.017 | 0.610 ± 0.002 | **0.896 ± 0.003** | 0.891 ± 0.011 | 0.865 ± 0.005 |

*Elliptic: trained on steps 1–34, tested on steps 35–49.

**Small table under the chart:**

| Fraud-class F1 / AUROC | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | 0.632 / 0.904 | 0.468 / 0.880 | **0.657 / 0.921** | 0.638 / 0.905 | 0.517 / 0.878 |
| YelpChi | 0.562 / 0.868 | 0.355 / 0.709 | **0.650** / 0.911 | 0.596 / 0.887 | 0.642 / **0.916** |
| Amazon | 0.832 / 0.967 | 0.592 / 0.909 | 0.832 / **0.970** | **0.841 / 0.970** | 0.808 / 0.966 |

Notes: Bold marks the best per dataset. Random guessing would score the fraud rate.

---

## 11. Four lessons from the main results

Four numbered takeaway cards. Each has a short headline and one line of evidence.

1. **Blind averaging hurts.** GCN is below the no-graph MLP on all three datasets (YelpChi 0.319 vs 0.602). Averaging all neighbours pulls fraudsters toward "honest".
2. **Protect the node's own signal.** GraphSAGE keeps the node's own features separate from the neighbour average and is best on every dataset.
3. **Filtering neighbours helps most where camouflage hurts most:** weak features and only one trustworthy relation (YelpChi). CARE-GNN has the best AUROC on YelpChi (0.916) and is second on AUPRC (0.693), far above GCN (0.319). On Amazon and Elliptic it is below the MLP.
4. **Sometimes features are enough.** On Amazon, the MLP alone reaches 0.879 AUPRC; the best GNN adds only 0.017.

Notes: Lesson 3 is the subtle one. CARE-GNN's filter works, as we show next, but it then
adds the neighbour average to the node's own features through one shared weight matrix.
GraphSAGE keeps them apart.

---

## 12. On Elliptic, every model breaks after the dark market shuts down

**Chart:** line chart of illicit-class F1 by test time step (x = 35…49) on Elliptic, one
line per model (5 lines, model colours). A vertical dashed line at step 43, labelled
"dark market shut down (Weber et al. 2019)". Optionally, light grey bars on a secondary
axis showing the number of illicit transactions per step.

| Step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MLP | 0.908 | 0.585 | 0.608 | 0.702 | 0.552 | 0.596 | 0.520 | 0.788 | 0.000 | 0.084 | 0.000 | 0.000 | 0.000 | 0.063 | 0.040 |
| GCN | 0.801 | 0.238 | 0.416 | 0.303 | 0.368 | 0.287 | 0.362 | 0.682 | 0.000 | 0.005 | 0.000 | 0.000 | 0.000 | 0.031 | 0.000 |
| GraphSAGE | 0.909 | 0.652 | 0.546 | 0.655 | 0.588 | 0.567 | 0.638 | 0.810 | 0.000 | 0.054 | 0.000 | 0.000 | 0.000 | 0.020 | 0.028 |
| GATv2 | 0.901 | 0.525 | 0.632 | 0.705 | 0.531 | 0.637 | 0.532 | 0.790 | 0.000 | 0.062 | 0.000 | 0.067 | 0.000 | 0.031 | 0.007 |
| CARE-GNN | 0.823 | 0.283 | 0.456 | 0.530 | 0.386 | 0.442 | 0.378 | 0.696 | 0.000 | 0.013 | 0.000 | 0.080 | 0.000 | 0.000 | 0.007 |
| Illicit transactions in the test set | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |

**Takeaway:** steps 35–42 give an F1 of about 0.66 for MLP, GraphSAGE and GATv2 (GCN 0.43, CARE-GNN 0.50). From step 43 onward, F1 is 0.03 or less for every model.

Notes: After the shutdown, fraud behaves differently and no model trained on the past
recognises it. This matches what Weber et al. found with random forests. It is a limit of
learning from the past, not of any one architecture.

---

## 13. CARE-GNN's filter doubles the share of fraud neighbours a fraudster keeps

**Chart:** paired bars (a "before → after" dumbbell chart works well). For fraud test nodes,
it shows the share of neighbours that are also fraud, over all neighbours vs over the ones
CARE-GNN keeps.

| Dataset · edge type (layer) | Kept share p | All neighbours | Kept by CARE-GNN |
|---|---|---|---|
| YelpChi · R-U-R, same user (3) | 0.34 | 90.7% | 92.5% |
| YelpChi · R-T-R, same product, same month (3) | 0.28 | 17.7% | **37.9%** |
| YelpChi · R-S-R, same product, same star rating (3) | 0.28 | 18.7% | **38.7%** |
| Amazon · U-P-U, same product (1) | 0.38 | 17.6% | **38.3%** |
| Amazon · U-S-U, same star rating in a week (1) | 0.32 | 6.6% | **16.3%** |
| Amazon · U-V-U, similar review text (1) | 0.50 | 6.8% | **11.7%** |
| Elliptic · money flow (1) | 0.10 | 39.5% | 44.0% |

**Takeaway:** the filter does what the paper claims. In the camouflaged edge types it
roughly doubles the share of fraud among a fraudster's kept neighbours. Even so, 60–90% of
what it keeps is still honest, so camouflage is reduced, not removed.

Notes: Measured on test nodes with a retrained seed-0 model. The learned thresholds also make
sense: on YelpChi the RL keeps the most "same user" neighbours (the informative edge type)
and filters "same product" neighbours hardest.

---

## 14. Ablation: CARE-GNN's gain comes mostly from down-weighting neighbours, not from picking them

**Chart:** grouped bars or a table with coloured cells. Each row is the tuned CARE-GNN with
one change. Test AUPRC, 5 seeds. Elliptic here uses training steps 1–29 and model
selection on 30–34 (no refit).

| Variant | Neighbours kept | Weight on their average | Elliptic | YelpChi | Amazon |
|---|---|---|---|---|---|
| A. No filter, no RL (paper's "Fixed-All") | all | 1.0 | 0.423 ± 0.048 | 0.577 ± 0.007 | 0.825 ± 0.002 |
| B. Keep all, half weight (our control) | all | 0.5 | 0.416 ± 0.054 | 0.686 ± 0.002 | 0.862 ± 0.003 |
| C. Random half (our control) | random 50% | 0.5 | 0.367 ± 0.032 | 0.658 ± 0.006 | 0.847 ± 0.006 |
| D. Closest half, no RL (paper's "Fixed-Half") | closest 50% | 0.5 | 0.390 ± 0.023 | 0.679 ± 0.004 | 0.861 ± 0.002 |
| **E. CARE-GNN (full)** | closest p_r | p_r | 0.409 ± 0.054 | 0.693 ± 0.010 | 0.865 ± 0.005 |
| One merged graph instead of separate edge types | | | n/a | 0.638 ± 0.004 | **0.891 ± 0.002** |
| Elliptic split into money-in / money-out edge types | | | **0.476 ± 0.025** | n/a | n/a |
| Class weights instead of under-sampling | | | 0.441 ± 0.041 | **0.705 ± 0.009** | 0.866 ± 0.004 |

**Takeaways** (3 bullets):
- Halving the weight on the neighbour average (A → B) is worth +0.109 AUPRC on YelpChi and +0.037 on Amazon. Filtering and RL together add only +0.007 / +0.003 on top of that (B → E).
- Choosing neighbours by predicted label beats choosing them at random (+0.021 / +0.014), but it doesn't beat keeping all of them at half weight.
- Separate edge types help on YelpChi (+0.055) but hurt on Amazon (−0.026). On Elliptic, money direction helps (+0.067).

Notes: Why does merging help on Amazon? CARE-GNN adds each edge type's neighbour average
onto the node's own features. With three edge types that is about 1.1 times the node's
own signal; with one merged graph it is about 0.35 times. On Amazon the node's own features
carry the signal, so less mixing is better.

---

## 15. Our CARE-GNN beats the paper's numbers, mostly because of feature scaling

**Chart:** horizontal bars or a "waterfall" of test AUROC (×100) for YelpChi, with Amazon in
a second panel. Each row adds one change, from the paper's setup to ours.

| Setup | YelpChi AUROC | Amazon AUROC |
|---|---|---|
| CARE-GNN paper (40% training data) | 75.7 | 89.7 |
| Ours, paper settings + paper preprocessing (row-normalised), 31 epochs | 80.6 ± 0.4 | 92.8 ± 0.4 |
| … with early stopping instead of 31 epochs | 81.9 ± 2.0 | 93.3 ± 0.7 |
| … with our standardised features | 87.9 ± 0.2 | 96.9 ± 0.1 |
| … with our tuned hyperparameters (main results) | 91.6 ± 0.2 | 96.6 ± 0.1 |

**Takeaway:** with the paper's preprocessing we land within 3–5 points of the paper.
Standardising the features adds 4–6 points. The same effect probably explains why all our
models score above published numbers.

Notes: Row normalisation divides each feature by the row sum, which throws away scale. On
Amazon a few features reach 5,525 and squash all the others. The remaining 3–5 point gap
comes from differences we did not isolate: full-batch training, the distance definition,
self-loops in the authors' code, and our 40/20/40 split.

---

## 16. Hyperparameters (1/3): 300 tuning runs show what matters

**Chart:** heatmap. Rows are hyperparameters, columns are models. Each cell is the
sensitivity of validation AUPRC to that hyperparameter: the gap between its best and worst
value's mean, averaged over the three datasets. Darker means more sensitive.

| Sensitivity (AUPRC gap) | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Layers | 0.023 | 0.065 | 0.017 | 0.031 | 0.034 |
| Hidden size | 0.009 | 0.023 | 0.030 | 0.034 | 0.045 |
| Dropout | 0.056 | 0.045 | 0.045 | 0.061 | 0.064 |
| Learning rate | 0.033 | **0.104** | 0.015 | 0.021 | 0.022 |
| Weight decay | 0.005 | 0.023 | 0.008 | 0.017 | 0.015 |

**Findings** (bullets, each with its number):
- **Dropout is the most important setting for most models.** On YelpChi, dropout 0.5 drops CARE-GNN's mean validation AUPRC from 0.644 (at 0.2) to 0.504.
- **GCN needs a high learning rate.** On Amazon its mean validation AUPRC is 0.469 at lr 0.001 vs 0.683 at lr 0.01.
- **Depth hurts GCN, not GraphSAGE.** On Amazon, GCN goes from 0.624 (1 layer) to 0.483 (3 layers), while GraphSAGE stays flat (0.890 / 0.888 / 0.890).
- **Weight decay barely matters** (≤ 0.023 for every model).

Notes: This is a random search, so each value was tried in about 7 runs with the other
settings varying. Slide 18 controls depth properly.

---

## 17. Hyperparameters (2/3): tuning is reliable on YelpChi, noisy on Elliptic

**Chart:** small table or dot plot. Spearman rank correlation between validation AUPRC and
test AUPRC over each model's 20 tuning runs.

| Spearman(validation, test) | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | +0.49 | +0.59 | +0.56 | +0.85 | +0.31 |
| YelpChi | +0.98 | +0.82 | +0.99 | +0.96 | +0.99 |
| Amazon | +0.43 | +0.95 | +0.58 | +0.65 | +0.81 |

**Second visual:** the range of test AUPRC across the 20 tuning runs on Elliptic vs YelpChi.

| Test AUPRC range over 20 configs | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | 0.238–0.580 | 0.235–0.584 | 0.402–0.625 | 0.299–0.601 | 0.242–0.528 |
| YelpChi | 0.490–0.597 | 0.264–0.316 | 0.567–0.717 | 0.253–0.662 | 0.343–0.698 |

**Takeaway:** on YelpChi, picking the best configuration on validation also picks the best
on test. On Elliptic, validation (steps 30–34) is a weak guide to the future (steps 35–49),
so tuning there is partly luck.

Notes: This is why CARE-GNN's Elliptic result has the largest spread (± 0.069): the setting
that won on steps 30–34 did not transfer well.

---

## 18. Hyperparameters (3/3): depth, where GCN over-smooths and GraphSAGE doesn't

**Experiment:** each model's tuned configuration with only the number of layers changed
(1, 2, 3, 4, 8), 3 seeds each. Elliptic here trains on steps 1–29 and selects on 30–34
(no refit). Depths 4 and 8 were outside the tuning range.

**Chart:** three small line charts, one per dataset. x = layers on a categorical axis
(1, 2, 3, 4, 8), y = test AUPRC, one line per model in the model colours. Mark each model's
tuned depth with a hollow circle.

| Test AUPRC (3 seeds) | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic · MLP | 0.529 | 0.434 | 0.500 ◯ | 0.510 | 0.491 |
| Elliptic · GCN | 0.410 | 0.475 ◯ | 0.452 | 0.427 | 0.336 |
| Elliptic · GraphSAGE | 0.564 | 0.614 ◯ | 0.561 | 0.558 | 0.427 |
| Elliptic · GATv2 | 0.550 ◯ | 0.535 | 0.435 | 0.549 | does not fit in 8 GB |
| Elliptic · CARE-GNN | 0.512 | 0.368 ◯ | 0.477 | 0.345 | 0.334 |
| YelpChi · MLP | 0.570 | 0.603 | 0.604 ◯ | 0.603 | 0.597 |
| YelpChi · GCN | 0.276 | 0.319 | 0.316 ◯ | 0.276 | 0.262 |
| YelpChi · GraphSAGE | 0.640 | 0.707 | 0.719 ◯ | 0.721 | 0.718 |
| YelpChi · GATv2 | 0.657 | 0.653 ◯ | 0.263 | not run | not run |
| YelpChi · CARE-GNN | 0.593 | 0.687 | 0.684 ◯ | 0.683 | 0.636 |
| Amazon · MLP | 0.894 | 0.876 | 0.874 ◯ | 0.876 | 0.893 |
| Amazon · GCN | 0.611 ◯ | 0.644 | 0.531 | 0.513 | 0.331 |
| Amazon · GraphSAGE | 0.890 | 0.895 | 0.894 ◯ | 0.896 | 0.893 |
| Amazon · GATv2 | 0.893 | 0.899 ◯ | 0.888 | not run | not run |
| Amazon · CARE-GNN | 0.868 ◯ | 0.843 | 0.818 | 0.797 | 0.683 |

**Takeaways:**
- **GCN over-smooths.** From its best depth to 8 layers it loses 0.313 on Amazon (0.644 → 0.331).
- **GraphSAGE is unaffected** (−0.003 on YelpChi and Amazon). Its separate weight for the node itself acts like a skip connection.
- **CARE-GNN is in between** (−0.185 on Amazon).
- **GATv2 collapses at 3 layers on YelpChi** (0.263).
- **The MLP has no graph, so depth hardly matters for it.**

Notes: "not run" — GATv2 on YelpChi and Amazon samples neighbours per hop (15, then 10).
From 4 hops on, the sample covers most of the graph, so we stopped at 3. At 8 layers,
full-graph GATv2 on Elliptic needs 10.9 GB of GPU memory.

---

## 19. CARE-GNN's own knob: the similarity loss must be on, but its weight hardly matters

Each dataset's tuned CARE-GNN, with only λ₁ (the weight of the similarity loss) changed. 3 seeds.

| Test AUPRC | λ₁ = 0 | 0.5 | 1 | 2 (paper) | 4 |
|---|---|---|---|---|---|
| Elliptic | 0.478 | 0.436 | 0.415 | 0.367 | 0.347 |
| YelpChi | 0.692 | 0.705 | 0.697 | 0.686 | 0.690 |
| Amazon | 0.842 | 0.868 | 0.868 | 0.868 | 0.868 |

**Takeaways:**
- **On Amazon, turning the loss off (λ₁ = 0) leaves the scorer untrained.** The RL then keeps most neighbours (0.85 / 0.85 / 0.61), and AUPRC drops by 0.026.
- **Any λ₁ > 0 gives the same Amazon result.** With one layer, the Adam optimiser normalises away the loss scale.
- **On Elliptic, test AUPRC falls as λ₁ grows** while validation stays flat (≈ 0.89): the time-shift problem again.

---

## 20. Cost on one GPU: CARE-GNN is as cheap as GCN and GraphSAGE; GATv2 is the expensive one

Every model's tuned configuration, timed on the same GPU (RTX 4070 Laptop), one model at a
time. Median of 20 training epochs.

**Chart:** scatter of test AUPRC (y) against time per epoch (x, log scale), one panel per
dataset, in model colours.

| Time per epoch (ms) | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | 19.1 | 26.3 | 52.5 | 88.2 | 39.8 |
| YelpChi | 5.9 | 81.3 | 66.8 | 1,049.4† | 98.9 |
| Amazon | 2.1 | 31.4 | 59.9 | 92.0† | 28.0 |

| Parameters / peak GPU memory (MB) | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic | 7,490 / 476 | 14,914 / 591 | 75,522 / 1,064 | 43,010 / 2,284 | 15,145 / 577 |
| YelpChi | 37,506 / 321 | 37,506 / 1,166 | 74,370 / 743 | 42,242 / 913† | 37,797 / 811 |
| Amazon | 36,610 / 187 | 3,586 / 838 | 19,906 / 683 | 40,450 / 428† | 1,820 / 672 |

† GATv2 on YelpChi and Amazon trains on sampled mini-batches (full-graph attention would not fit), which makes it slow.

**Takeaways:**
- **GATv2 on YelpChi is about 10× slower than any other GNN.**
- **Depth makes attention expensive.** At 8 layers, full-graph GATv2 on Elliptic needs 10.9 GB, more than the GPU has (18.8 s per epoch once it spills into system memory).
- **Every other GNN stays at or below 3.0 GB, even at 8 layers.**
- **On Amazon, CARE-GNN is the smallest GNN** (1,820 parameters).

---

## 21. Our numbers vs published results

| Comparison | Published | Ours |
|---|---|---|
| Elliptic, illicit F1 (same test steps 35–49): Weber et al. 2019 | MLP 0.653 · GCN 0.628 · Skip-GCN 0.705 · Random forest 0.788 | MLP 0.632 · GCN 0.468 · GraphSAGE 0.657 · CARE-GNN 0.517 |
| YelpChi, AUROC (same 40/20/40 split): BWGNN paper, ICML 2022 | GraphSAGE 78.3 · CARE-GNN 76.2 · BWGNN 90.5 | GraphSAGE 91.1 · GATv2 88.7 · CARE-GNN 91.6 |
| Amazon, AUROC (same split): BWGNN paper | GraphSAGE 87.0 · CARE-GNN 90.5 · BWGNN 98.1 | GraphSAGE 97.0 · GATv2 97.0 · CARE-GNN 96.6 |
| YelpChi / Amazon, AUROC: CARE-GNN paper, CIKM 2020 | CARE-GNN 75.7 / 89.7 | CARE-GNN 91.6 / 96.6 |
| YelpChi / Amazon, AUPRC: GADBench, NeurIPS 2023 | GraphSAGE 46.6 / 82.5 · XGBoost + graph features 91.1 / 93.3 | GraphSAGE 72.0 / 89.6 |

**Two honest caveats** (callout box):
- On Elliptic, our GCN is well below Weber's (0.468 vs 0.628); we haven't found why yet.
- Tree models (random forest, XGBoost) still beat every GNN in Weber et al. and in GADBench.

Notes: On YelpChi and Amazon we are far above published GNN numbers. Slide 15 shows that
feature standardisation explains most of it.

---

## 22. Conclusions

Six short statements, each with one number:

1. **Camouflage is real.** A fraud account on Amazon has 91% honest neighbours, and a fraud review on YelpChi 82%.
2. **Averaging blindly fails.** GCN is below the no-graph MLP on all three datasets.
3. **Keeping the node's own signal separate wins.** GraphSAGE is best overall (AUPRC 0.692 / 0.720 / 0.896).
4. **How much neighbour information is mixed in matters more than which neighbours.** CARE-GNN's filter doubles a fraudster's share of fraud neighbours. But halving the neighbour weight alone gives +0.109 AUPRC on YelpChi, and the filter adds only +0.007 on top of that.
5. **Time shift beats every model.** On Elliptic, all models fall to F1 ≈ 0 after the dark-market shutdown.

6. **Depth needs protection.** At 8 layers GCN loses 0.313 AUPRC on Amazon, while GraphSAGE, which keeps the node's own signal separate, loses 0.003.

---

## 23. Limitations and next steps

- CARE-GNN mixes the node's own features and its neighbours through one weight matrix. A GraphSAGE-style separate weight for the node itself is a natural fix to try.
- On Elliptic, tuning is noisy because validation is a poor guide to the future. A rolling, time-aware validation scheme would help.
- Tree models with graph features remain a strong baseline we have not run.
- Remaining analyses on Elliptic across GCN, GraphSAGE and CARE-GNN: robustness (dropping edges, noisy features) and errors by graph position.

---

# Appendix (backup slides)

## A1. Tuned configurations (best validation AUPRC of 20 random configurations)

| Dataset | Model | Layers | Hidden | Dropout | LR | Weight decay | Other |
|---|---|---|---|---|---|---|---|
| Elliptic | MLP | 3 | 32 | 0.5 | 0.01 | 0 | |
| Elliptic | GCN | 2 | 64 | 0.5 | 0.01 | 0.0005 | |
| Elliptic | GraphSAGE | 2 | 128 | 0.5 | 0.01 | 0 | |
| Elliptic | GATv2 | 1 | 128 | 0.2 | 0.005 | 0.0005 | 2 heads |
| Elliptic | CARE-GNN | 2 | 64 | 0.2 | 0.001 | 0.0005 | merged graph |
| YelpChi | MLP | 3 | 128 | 0.2 | 0.01 | 0 | |
| YelpChi | GCN | 3 | 128 | 0.2 | 0.01 | 0 | |
| YelpChi | GraphSAGE | 3 | 128 | 0.2 | 0.001 | 0.0005 | |
| YelpChi | GATv2 | 2 | 128 | 0.2 | 0.001 | 0.0005 | 4 heads, neighbour sampling 15/10 |
| YelpChi | CARE-GNN | 3 | 128 | 0.2 | 0.001 | 0 | 3 edge types |
| Amazon | MLP | 3 | 128 | 0 | 0.01 | 0.0005 | |
| Amazon | GCN | 1 | 128 | 0.2 | 0.01 | 0 | |
| Amazon | GraphSAGE | 3 | 64 | 0.2 | 0.01 | 0.0005 | |
| Amazon | GATv2 | 2 | 128 | 0 | 0.01 | 0 | 2 heads, neighbour sampling 15/10 |
| Amazon | CARE-GNN | 1 | 64 | 0.2 | 0.005 | 0.0005 | 3 edge types |

## A2. Mean validation AUPRC by hyperparameter value (random search, about 7 runs per cell)

**Layers**

| | Elliptic 1 / 2 / 3 | YelpChi 1 / 2 / 3 | Amazon 1 / 2 / 3 |
|---|---|---|---|
| MLP | 0.876 / 0.876 / 0.881 | 0.474 / 0.511 / 0.528 | 0.881 / 0.891 / 0.885 |
| GCN | 0.836 / 0.861 / 0.863 | 0.264 / 0.293 / 0.286 | 0.624 / 0.526 / 0.483 |
| GraphSAGE | 0.929 / 0.949 / 0.929 | 0.626 / 0.641 / 0.655 | 0.890 / 0.888 / 0.890 |
| GATv2 | 0.913 / 0.901 / 0.895 | 0.590 / 0.612 / 0.546 | 0.872 / 0.876 / 0.868 |
| CARE-GNN | 0.890 / 0.898 / 0.890 | 0.550 / 0.628 / 0.598 | 0.872 / 0.866 / 0.856 |

**Dropout**

| | Elliptic 0 / 0.2 / 0.5 | YelpChi 0 / 0.2 / 0.5 | Amazon 0 / 0.2 / 0.5 |
|---|---|---|---|
| MLP | 0.860 / 0.879 / 0.900 | 0.509 / 0.575 / 0.480 | 0.898 / 0.895 / 0.866 |
| GCN | 0.862 / 0.858 / 0.838 | 0.281 / 0.285 / 0.275 | 0.589 / 0.608 / 0.506 |
| GraphSAGE | 0.924 / 0.943 / 0.943 | 0.628 / 0.681 / 0.586 | 0.893 / 0.902 / 0.881 |
| GATv2 | 0.886 / 0.930 / 0.883 | 0.611 / 0.576 / 0.514 | 0.880 / 0.880 / 0.842 |
| CARE-GNN | 0.876 / 0.901 / 0.896 | 0.630 / 0.644 / 0.504 | 0.867 / 0.876 / 0.848 |

**Learning rate**

| | Elliptic 0.001 / 0.005 / 0.01 | YelpChi 0.001 / 0.005 / 0.01 | Amazon 0.001 / 0.005 / 0.01 |
|---|---|---|---|
| MLP | 0.855 / 0.875 / 0.893 | 0.496 / 0.506 / 0.548 | 0.880 / 0.887 / 0.890 |
| GCN | 0.804 / 0.874 / 0.885 | 0.276 / 0.270 / 0.287 | 0.469 / 0.557 / 0.683 |
| GraphSAGE | 0.925 / 0.935 / 0.940 | 0.645 / 0.634 / 0.656 | 0.885 / 0.895 / 0.893 |
| GATv2 | 0.898 / 0.909 / 0.897 | 0.609 / 0.570 / 0.609 | 0.874 / 0.878 / 0.865 |
| CARE-GNN | 0.893 / 0.890 / 0.891 | 0.565 / 0.603 / 0.616 | 0.862 / 0.857 / 0.871 |

**Hidden size**

| | Elliptic 32 / 64 / 128 | YelpChi 32 / 64 / 128 | Amazon 32 / 64 / 128 |
|---|---|---|---|
| MLP | 0.871 / 0.881 / 0.882 | 0.517 / 0.506 / 0.514 | 0.883 / 0.883 / 0.889 |
| GCN | 0.844 / 0.877 / 0.842 | 0.275 / 0.278 / 0.289 | 0.551 / 0.571 / 0.558 |
| GraphSAGE | 0.919 / 0.944 / 0.945 | 0.605 / 0.646 / 0.667 | 0.888 / 0.892 / 0.889 |
| GATv2 | 0.896 / 0.892 / 0.909 | 0.591 / 0.616 / 0.546 | 0.865 / 0.880 / 0.869 |
| CARE-GNN | 0.886 / 0.900 / 0.889 | 0.530 / 0.637 / 0.611 | 0.855 / 0.870 / 0.865 |

## A3. Edge-type statistics: share of same-label neighbours, all labelled nodes

| Dataset · edge type | Edges (directed) | Average neighbours | Fraud node: fraud neighbours | Genuine node: genuine neighbours |
|---|---|---|---|---|
| Elliptic · merged | 468,710 | 2.3 | 54.1% | 97.6% |
| Elliptic · money in | 234,355 | 1.2 | 56.1% | 97.4% |
| Elliptic · money out | 234,355 | 1.2 | 52.2% | 97.7% |
| YelpChi · merged | 7,693,958 | 167.4 | 18.4% | 86.8% |
| YelpChi · R-U-R | 98,630 | 2.1 | 90.9% | 99.8% |
| YelpChi · R-T-R | 1,147,232 | 25.0 | 17.6% | 85.9% |
| YelpChi · R-S-R | 6,805,486 | 148.1 | 18.6% | 86.8% |
| Amazon · merged | 8,796,784 | 736.5 | 8.6% | 97.4% |
| Amazon · U-P-U | 351,216 | 29.4 | 17.7% | 87.6% |
| Amazon · U-S-U | 7,132,958 | 597.2 | 6.7% | 97.7% |
| Amazon · U-V-U | 2,073,474 | 173.6 | 6.4% | 98.0% |

## A4. CARE-GNN's learned thresholds (mean of 5 seeds; starting value 0.5)

| Dataset | Layer | Thresholds per edge type |
|---|---|---|
| YelpChi | 1 | R-U-R 0.50 · R-T-R 0.50 · R-S-R 0.50 |
| YelpChi | 2 | R-U-R 0.47 · R-T-R 0.42 · R-S-R 0.40 |
| YelpChi | 3 | R-U-R 0.34 · R-T-R 0.28 · R-S-R 0.30 |
| Amazon | 1 | U-P-U 0.38 · U-S-U 0.32 · U-V-U 0.44 |
| Elliptic | 1 / 2 | 0.38 / 0.35 (one merged edge type) |

Most thresholds stop moving within 11–25 epochs.
