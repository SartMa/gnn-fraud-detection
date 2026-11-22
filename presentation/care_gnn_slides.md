# Slide brief: CARE-GNN, what it is, how we built it, and how it behaves

This file is the complete content for a slide deck about **CARE-GNN** in our GNN course
project. Every number comes from our experiment logs (`results/*.jsonl` in the repo). Please
use the numbers exactly as given. Do not round them differently, and do not invent any.

---

## 0. Instructions for the slide designer

**Context:** a GNN course project on fraud detection, by a team of four students, presented
to the course instructor. This deck is the CARE-GNN part of the talk: what the model is,
how we implemented it, how it performs, and how its hyperparameters and depth affect it.
The other models (MLP, GCN, GraphSAGE, GATv2) appear only as points of comparison.

**Length:** 21 main slides plus backup slides. Slides marked ★ form a short version of 11
slides (about 8 minutes) if time is tight.

**Format:**
- 16:9, white background, clean and academic. Equations in LaTeX.
- The slide title states the slide's point; keep the titles as written.
- Footer on every slide: "GNN Course Project · CARE-GNN" and the slide number.

**Colours.** Okabe–Ito, colour-blind-safe; keep them consistent everywhere:

| Item | Colour |
|---|---|
| CARE-GNN (the hero of this deck; always the most prominent) | green `#009E73` |
| GraphSAGE | blue `#0072B2` |
| GCN | orange `#E69F00` |
| GATv2 | pink `#CC79A7` |
| MLP (no graph) | grey `#8C8C8C` |
| Fraud | vermillion `#D55E00` |
| Genuine | sky blue `#56B4E9` |
| YelpChi relations: R-U-R / R-T-R / R-S-R | dark green `#1B7837` / gold `#B8860B` / purple `#762A83` |
| Amazon relations: U-P-U / U-S-U / U-V-U | dark green `#1B7837` / gold `#B8860B` / purple `#762A83` |

**Ordering:** datasets always appear as Elliptic, YelpChi, Amazon.

**Charts:**
- Label every bar or point with its value.
- AUPRC bar charts start at 0 and show a dashed "random guessing" line equal to the test fraud rate: Elliptic 0.065, YelpChi 0.145, Amazon 0.095.
- "±" is the standard deviation over seeds.

**Speaker notes:** each slide has them under "Notes". Put them in the slide's notes field.

**Glossary for the slides:**
- **AUPRC:** area under the precision–recall curve; 1.0 is perfect.
- **Relation** (edge type): YelpChi and Amazon connect nodes in three different ways.

---

## 1. ★ Title

- **Title:** CARE-GNN: catching camouflaged fraudsters by choosing which neighbours to trust
- **Subtitle:** our implementation and analysis on Elliptic, YelpChi and Amazon
- **Team:** Bojja Sunhith Reddy · Chandrahas Reddy · Vignesh Pasupuleti · Sarthak Maheshwari
- **Citation:** Dou et al., "Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters", CIKM 2020

Notes: CARE stands for CAmouflage-REsistant. It is the third GNN in our comparison and the
only one designed for fraud. It isn't in any library, so we implemented it ourselves.

---

## 2. ★ The problem: fraudsters' neighbours mostly look honest

**Chart (left, 60%):** grouped bars, one group per dataset, on the merged graph with all
labelled nodes. Two bars per group:
- Fraud node: what share of its neighbours are fraud (vermillion).
- Genuine node: what share of its neighbours are genuine (sky blue).

| Dataset | Fraud node: share of fraud neighbours | Genuine node: share of genuine neighbours | Average neighbours per node |
|---|---|---|---|
| Elliptic (Bitcoin transactions) | 54.1% | 97.6% | 2.3 |
| YelpChi (reviews) | 18.4% | 86.8% | 167.4 |
| Amazon (user accounts) | 8.6% | 97.4% | 736.5 |

**Right (40%): consequence box.** "Average your neighbours and a fraudster looks honest."
Plain GCN, which averages all neighbours, scores *below* a model that ignores the graph (test AUPRC):

| | MLP (no graph) | GCN (averages neighbours) |
|---|---|---|
| Elliptic | 0.606 | 0.523 |
| YelpChi | 0.602 | 0.319 |
| Amazon | 0.879 | 0.610 |

Notes: On Amazon, 91% of a fraudster's neighbours are honest; on YelpChi, 82%. This is
"relation camouflage". Fraudsters may also make their own features look normal, which is
"feature camouflage". CARE-GNN targets both.

---

## 3. ★ Not every kind of edge is camouflaged, so treat edge types separately

**Chart:** horizontal bars per relation, showing the share of fraud neighbours for a fraud
node. Add a thin marker for the genuine-node share. All labelled nodes.

| Dataset · relation | What links two nodes | Average neighbours | Fraud node: fraud neighbours | Genuine node: genuine neighbours |
|---|---|---|---|---|
| YelpChi · R-U-R | same user wrote both reviews | 2.1 | **90.9%** | 99.8% |
| YelpChi · R-T-R | same product, same month | 25.0 | 17.6% | 85.9% |
| YelpChi · R-S-R | same product, same star rating | 148.1 | 18.6% | 86.8% |
| Amazon · U-P-U | reviewed the same product | 29.4 | 17.7% | 87.6% |
| Amazon · U-S-U | same star rating within a week | 597.2 | 6.7% | 97.7% |
| Amazon · U-V-U | similar review text | 173.6 | 6.4% | 98.0% |
| Elliptic · money in | received money from | 1.2 | 56.1% | 97.4% |
| Elliptic · money out | sent money to | 1.2 | 52.2% | 97.7% |

**Takeaway:** some relations are informative (R-U-R: 91% fraud neighbours), while most are
mostly camouflage. A model should learn how much to trust each relation, and this is
CARE-GNN's design.

Notes: The merged graph used by GCN or GraphSAGE mixes the informative R-U-R edges with
millions of camouflaged R-S-R edges. Elliptic has only one kind of edge, so we either use it
as is or split it by the direction of the money.

---

## 4. ★ CARE-GNN: filter the neighbours first, then aggregate

**Diagram:** a left-to-right pipeline with 5 boxes and arrows.

1. **Multi-relational graph:** nodes, features, partial labels, R relations.
2. **Label-aware similarity:** a small classifier scores each node's "fraudness"; neighbours are compared by that score.
3. **Neighbour filter, per relation:** keep the top p_r share of the most similar neighbours; reinforcement learning tunes p_r.
4. **Relation-aware aggregation:** average the kept neighbours within each relation, then combine the relations weighted by p_r.
5. **Classifier:** fraud / genuine.

**Under the diagram: two kinds of camouflage, two fixes.**

| Camouflage | What the fraudster does | CARE-GNN's fix |
|---|---|---|
| Feature camouflage | makes its own features look normal | compare neighbours by *predicted label*, learned from labels, not raw features |
| Relation camouflage | connects to many honest users | drop dissimilar neighbours, separately per relation, before averaging |

Notes: CARE-GNN keeps the usual GNN recipe of aggregating neighbours, but changes which
neighbours are aggregated and how different relations are combined.

---

## 5. Step 1: compare neighbours by predicted label, not by raw features

**Equations** (paper Eq. 2–4):

$$ s_v^{(l)} = \mathrm{MLP}^{(l)}\big(h_v^{(l-1)}\big) \qquad \text{(one score per node)} $$

$$ D^{(l)}(v,u) = \big|\tanh(s_v) - \tanh(s_u)\big|, \qquad S^{(l)}(v,u) = 1 - D^{(l)}(v,u) $$

$$ \mathcal{L}_{\text{Simi}} = \text{binary cross-entropy}\big(\sigma(s_v),\ y_v\big) \quad \text{on labelled training nodes} $$

**Worked example (illustrative numbers):**

| Node | tanh(score) | Distance to centre | Similarity |
|---|---|---|---|
| Centre (fraud) | 0.80 | – | – |
| Neighbour A | 0.75 | 0.05 | 0.95 |
| Neighbour B | 0.70 | 0.10 | 0.90 |
| Neighbour C | −0.30 | 1.10 | −0.10 |
| Neighbour D | −0.60 | 1.40 | −0.40 |

**Two reasons, as side notes:**
- It is trained on labels, so the score tracks "fraud vs genuine" rather than surface features a fraudster can fake.
- One score per node means comparing a node with all its neighbours is a subtraction per edge, cheap even with 7 million edges.

Notes: The MLP has its own loss, the "Simi" loss, so it learns to predict fraud directly.
Similar scores mean the two nodes probably share a label.

---

## 6. Step 2: keep only the most similar neighbours, separately for each relation

**Rule:** for node v and relation r, sort the neighbours by distance and keep the closest ⌈p_r · degree_r(v)⌉.

**Visual (illustrative):** 10 neighbour circles sorted by similarity, with p_r = 0.5:

```
kept:    0.98  0.95  0.90  0.85  0.80
dropped: 0.65  0.55  0.40  0.30  0.10
```

Kept circles are green; dropped circles are grey and crossed out.

- **Key point:** each relation has its own threshold p_r, and each layer has its own too, so CARE-GNN can keep 34% of "same user" neighbours but only 28% of "same product, same month" neighbours (YelpChi, layer 3, learned, mean of 5 seeds).
- **Implementation note (small text):** we do this for all nodes at once on the GPU with one sort per relation, about 6.8 million edges for YelpChi's largest relation.

Notes: "Top-p" here means the top share of neighbours; it has nothing to do with language-model sampling.

---

## 7. ★ Step 3: reinforcement learning decides how many neighbours to keep

**Left, the rule** (paper Eq. 5–7), done once per epoch for every layer and relation:
1. G_r = the average distance between fraud training nodes and the neighbours they kept.
2. If G_r did not rise since the last epoch: reward +1, so p_r ← p_r + 0.02.
3. If G_r rose: reward −1, so p_r ← p_r − 0.02.
4. Stop when the last 10 rewards sum to at most 2 in absolute value (p_r is oscillating, so it has converged).

Start at p_r = 0.5. This is a simple two-armed bandit, not deep RL.

**Right, chart:** line chart of p_r over the first 30 epochs. Amazon, seed 0, three lines in
the relation colours, with a dotted vertical line where each one stops.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25–30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| U-P-U | 0.50 | 0.52 | 0.54 | 0.56 | 0.54 | 0.52 | 0.50 | 0.48 | 0.46 | 0.44 | 0.42 | 0.40 | 0.38 | 0.36 | 0.38 | 0.36 | 0.38 | 0.36 | 0.38 | 0.36 | 0.38 | 0.38 | 0.38 | 0.38 | 0.38 |
| U-S-U | 0.50 | 0.52 | 0.54 | 0.52 | 0.54 | 0.52 | 0.50 | 0.48 | 0.46 | 0.44 | 0.42 | 0.40 | 0.38 | 0.36 | 0.34 | 0.32 | 0.30 | 0.32 | 0.30 | 0.32 | 0.30 | 0.32 | 0.30 | 0.32 | 0.32 |
| U-V-U | 0.50 | 0.52 | 0.50 | 0.52 | 0.50 | 0.52 | 0.50 | 0.52 | 0.50 | 0.52 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |

RL stopped at epoch 21 (U-P-U), 24 (U-S-U) and 11 (U-V-U).

Notes: U-P-U and U-S-U drift down, so CARE keeps fewer of those neighbours. U-V-U wobbles
at 0.5 and freezes after 10 epochs. Within about 25 epochs, every threshold has settled.

---

## 8. Step 4: combine the relations, weighted by what the RL learned

**Equation** (paper Eq. 8–9), shown large:

$$ h_v^{(l)} = \mathrm{ReLU}\Big( W^{(l)} \Big[\, h_v^{(l-1)} \;+\; \sum_{r=1}^{R} p_r^{(l)} \cdot \underbrace{\mathrm{mean}_{u \in \text{kept}_r(v)} h_u^{(l-1)}}_{\text{intra-relation}} \Big] \Big) $$

Three callouts pointing at parts of the equation:
- **h_v:** the node keeps its own embedding.
- **mean over kept neighbours:** each relation averaged separately (intra-relation).
- **p_r:** the RL threshold doubles as the relation's weight, so no attention parameters are needed (inter-relation).

**Training loss** (Eq. 11):

$$ \mathcal{L} = \underbrace{\mathcal{L}_{\text{GNN}}}_{\text{classify}} + \lambda_1 \underbrace{\mathcal{L}_{\text{Simi}}}_{\text{train the scorer}} + \lambda_2 \lVert\Theta\rVert^2, \qquad \lambda_1 = 2 $$

**Class balance:** each epoch uses all fraud training nodes plus the same number of random
genuine nodes (under-sampling), as in the paper.

Notes: One weight matrix W is shared by the node and all its neighbour averages. That
matters later: it means the neighbours are mixed into the node's own signal. GraphSAGE
keeps them separate.

---

## 9. ★ We implemented CARE-GNN from scratch and verified it

Three columns.

**Built:**
- Not in PyTorch Geometric or any other library.
- About 200 lines of PyTorch, written from the paper and cross-checked against the authors' code.
- Neighbour selection is vectorised: one GPU sort per relation instead of a Python loop over nodes.
- 0.03–0.12 s per training epoch on a laptop GPU (RTX 4070).

**Verified:**
- Neighbour selection, the neighbour means and their gradients match a slow per-node reference exactly.
- The threshold updates follow Eq. 5–7, including the stopping rule (which the authors' code leaves as a TODO).
- Retraining a run reproduces its test AUPRC to within 0.002.

**Deliberate differences from the paper:**

| Paper | Ours | Why |
|---|---|---|
| Mini-batches, 31 epochs | Full graph, early stopping on validation | Same protocol as our other four models |
| Row-normalised features | Standardised features | Same input for every model |
| ReLU on the neighbour mean | None there | It would erase every negative value of standardised features |
| Similarity loss on layer 1 only | On every layer | Deeper layers would otherwise filter with an untrained scorer |

Notes: Because it is our own code, we could also look inside it: what the filter keeps, and
what the thresholds converge to.

---

## 10. Same rules as every other model: tuned fairly, tested once

**Left: protocol**
- **Splits:**
  - Elliptic by time: train on steps 1–29, validate on 30–34, test on 35–49. For the final numbers, models are retrained on steps 1–34.
  - YelpChi and Amazon: stratified random 40% / 20% / 40%.
- **Metric:** AUPRC. Fraud is only 6–15% of nodes, so accuracy is meaningless. We also report fraud-class F1 (threshold chosen on validation) and AUROC.
- **Stopping:** early stopping on validation AUPRC (patience 50, at most 500 epochs).
- **Test data:** never used for any choice.

**Right: tuning, and what won**
- **Search:** random search over 20 configurations per dataset; the best by validation AUPRC is then run with 5 seeds.
- **Search space:** layers {1, 2, 3}, hidden {32, 64, 128}, dropout {0, 0.2, 0.5}, learning rate {0.001, 0.005, 0.01}, weight decay {0, 0.0005}.

| Best CARE-GNN configuration | Layers | Hidden | Dropout | LR | Weight decay | Relations |
|---|---|---|---|---|---|---|
| Elliptic | 2 | 64 | 0.2 | 0.001 | 0.0005 | 1 (merged) |
| YelpChi | 3 | 128 | 0.2 | 0.001 | 0 | 3 |
| Amazon | 1 | 64 | 0.2 | 0.005 | 0.0005 | 3 |

Notes: The search space and budget are identical for all five models in our project.

---

## 11. ★ Results: CARE-GNN is runner-up on YelpChi, with the best AUROC of all models

**Chart:** grouped bar chart of test AUPRC. Three dataset groups, five bars each, with
CARE-GNN highlighted in green and the others muted. Error bars show ± std; dashed line for
random guessing.

| Test AUPRC (5 seeds) | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic* | 0.606 ± 0.024 | 0.523 ± 0.058 | **0.692 ± 0.024** | 0.674 ± 0.017 | 0.539 ± 0.069 |
| YelpChi | 0.602 ± 0.004 | 0.319 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 | 0.693 ± 0.010 |
| Amazon | 0.879 ± 0.017 | 0.610 ± 0.002 | **0.896 ± 0.003** | 0.891 ± 0.011 | 0.865 ± 0.005 |

*Elliptic: retrained on steps 1–34, tested on steps 35–49.

**Small table under the chart:**

| CARE-GNN | Fraud-class F1 | AUROC |
|---|---|---|
| Elliptic | 0.517 | 0.878 |
| YelpChi | 0.642 | **0.916** (best of all 5 models) |
| Amazon | 0.808 | 0.966 |

**Takeaways:**
- YelpChi is where camouflage hurts most: the features alone are weak (MLP 0.602) and only one relation, R-U-R, can be trusted. (Amazon's fraudsters have even fewer fraud neighbours, but there the features alone reach 0.879.) On YelpChi CARE-GNN more than doubles GCN (0.693 vs 0.319), beats GATv2 and the MLP, and is second only to GraphSAGE.
- On Amazon and Elliptic it is below the MLP.

Notes: Slides 14–15 explain the Amazon result: CARE's filter works, but how much neighbour
information gets mixed into a node matters more than which neighbours are picked.

---

## 12. ★ The filter works as designed: it doubles the share of fraud neighbours a fraudster keeps

**Chart:** dumbbell chart (before → after) per relation. For fraud test nodes, the share of
neighbours that are also fraud, over all neighbours vs over the ones CARE-GNN keeps.

| Dataset · relation (layer) | Learned p | All neighbours | Kept by CARE-GNN |
|---|---|---|---|
| YelpChi · R-U-R, same user (3) | 0.34 | 90.7% | 92.5% |
| YelpChi · R-T-R, same product + month (3) | 0.28 | 17.7% | **37.9%** |
| YelpChi · R-S-R, same product + star (3) | 0.28 | 18.7% | **38.7%** |
| Amazon · U-P-U, same product (1) | 0.38 | 17.6% | **38.3%** |
| Amazon · U-S-U, same star in a week (1) | 0.32 | 6.6% | **16.3%** |
| Amazon · U-V-U, similar text (1) | 0.50 | 6.8% | **11.7%** |
| Elliptic · money flow (1) | 0.10 | 39.5% | 44.0% |

**Takeaway:** in the camouflaged relations the filter roughly doubles the share of fraud
among the neighbours that are kept. But 60–90% of what it keeps is still honest:
camouflage is reduced, not removed. Slide 14 asks whether this actually improves accuracy.

Notes: Measured on test nodes, using a retrained seed-0 model (`python -m gnnfraud.cli care-filter`).
For genuine nodes, the share of genuine neighbours rises from 86–99.8% before filtering to 92–99.8% after.

---

## 13. The learned thresholds: sensible on average, but layer 1 never moves

**Chart:** heatmap. Rows are layers × datasets, columns are relations; cell value is the learned
p, mean of 5 seeds, starting from 0.5. Lighter colour = keeps more neighbours.

| | Relation 1 | Relation 2 | Relation 3 |
|---|---|---|---|
| YelpChi layer 1 | R-U-R 0.50 | R-T-R 0.50 | R-S-R 0.50 |
| YelpChi layer 2 | R-U-R 0.47 | R-T-R 0.42 | R-S-R 0.40 |
| YelpChi layer 3 | R-U-R 0.34 | R-T-R 0.28 | R-S-R 0.30 |
| Amazon layer 1 | U-P-U 0.38 | U-S-U 0.32 | U-V-U 0.44 |
| Elliptic layers 1 / 2 | merged 0.38 / 0.35 | | |

**Takeaways:**
- **YelpChi layer 1 never moves.** In all 5 seeds, p bounces 0.50 ↔ 0.52 for 10 epochs and the stopping rule freezes it at 0.50 at epoch 11. Raising p adds farther neighbours, which raises the distance the RL measures, so the RL mostly reacts to its own last move.
- **Deeper layers do move.** Their inputs change fast while the network learns, so the distances grow and p is pushed down: 1 of 15 layer-3 thresholds froze at epoch 11, against 15 of 15 in layer 1.
- **R-U-R is kept at the highest share on average, but not in every seed.** At layer 3 it is highest in 3 of 5 seeds. Its fraud neighbours do not drift away as the model learns, so nothing pushes its p down.
- Thresholds settle within 11–25 epochs.

**Small table (YelpChi, layer 3, per seed, R-U-R / R-T-R / R-S-R):** seed 0: 0.34 / 0.28 / 0.28 · seed 1: 0.26 / 0.28 / 0.28 · seed 2: 0.28 / 0.30 / 0.32 · seed 3: 0.34 / 0.28 / 0.30 · seed 4: 0.50 (frozen) / 0.28 / 0.30.

Notes: The RL responds to a sensible signal: relations whose neighbours drift away from
fraud nodes get filtered harder. But it is crude. In layer 1 it never leaves its starting
value, and per seed the ordering of the relations is not stable. Our ablation (slide 14)
shows the exact thresholds matter little: the RL adds +0.014 over a fixed 50% on YelpChi.

---

## 14. ★ Ablation: CARE-GNN's gain comes mostly from down-weighting neighbours, not from picking them

**Why this slide:** in the paper, p_r does two jobs. It sets *how many* neighbours are kept
and it is the *weight* on their average (Eq. 9). The paper's own ablation ("Fixed-All": keep
every neighbour, p = 1) changes both at once. We added two control variants (B and C) to
separate the two effects.

Each row is the tuned CARE-GNN with one change. Test AUPRC, 5 seeds. Elliptic here trains on
steps 1–29 and selects on 30–34 (no refit).

| Variant | Neighbours kept | Weight on neighbour average | Elliptic | YelpChi | Amazon |
|---|---|---|---|---|---|
| A. No filter (paper's "Fixed-All") | all | 1.0 | 0.423 ± 0.048 | 0.577 ± 0.007 | 0.825 ± 0.002 |
| B. Keep all, half weight (our control) | all | 0.5 | 0.416 ± 0.054 | 0.686 ± 0.002 | 0.862 ± 0.003 |
| C. Random half (our control) | random 50% | 0.5 | 0.367 ± 0.032 | 0.658 ± 0.006 | 0.847 ± 0.006 |
| D. Label-aware half (paper's "Fixed-Half") | closest 50% | 0.5 | 0.390 ± 0.023 | 0.679 ± 0.004 | 0.861 ± 0.002 |
| **E. Full CARE-GNN** (RL thresholds) | closest p_r | p_r | 0.409 ± 0.054 | **0.693 ± 0.010** | **0.865 ± 0.005** |

**Chart:** a waterfall per dataset (YelpChi and Amazon; Elliptic is too noisy to read). It
starts at A and adds each step's change: grey for weighting, red for random dropping, green
for the label-aware choice and the RL.

| Step | What changes | YelpChi | Amazon |
|---|---|---|---|
| A → B | halve the weight on neighbours | **+0.109** | **+0.037** |
| B → C | drop a random half of the neighbours | −0.028 | −0.015 |
| C → D | choose the half by predicted label instead of at random | +0.021 | +0.014 |
| D → E | let RL set the share per relation and layer | +0.014 | +0.004 |
| B → E | everything CARE adds on top of "keep all, half weight" | +0.007 | +0.003 |

**Takeaways:**
1. **Most of the paper-style "filter" gain is weighting.** Halving the neighbour weight alone gives +0.109 (YelpChi) and +0.037 (Amazon).
2. **The label-aware choice is real but small.** Picking neighbours by predicted label beats picking them at random (+0.021, +0.014), so the similarity measure carries signal, as slide 12 showed.
3. **Dropping neighbours, even well-chosen ones, doesn't beat keeping them all at half weight** (0.679 vs 0.686; 0.861 vs 0.862). The full model is only +0.007 / +0.003 above that simple baseline.
4. **Elliptic:** every variant falls within the noise (± 0.02–0.05).

Notes: This is the most surprising result of our CARE-GNN study. Its filter does what it
promises (slide 12), but on our data the accuracy gain comes from *how much* neighbour
information is mixed into a node, not from *which* neighbours. That matches our other
findings: GraphSAGE wins by keeping the node's own signal separate, and on Amazon less
mixing helps (next slide).

---

## 15. Other design choices: which relations, and how to handle class imbalance

Same setup as slide 14: the tuned CARE-GNN with one change, test AUPRC, 5 seeds.

| Variant | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| **Full CARE-GNN** (separate relations, under-sampling) | 0.409 ± 0.054 | 0.693 ± 0.010 | 0.865 ± 0.005 |
| One merged graph instead of separate relations | n/a | 0.638 ± 0.004 | **0.891 ± 0.002** |
| Elliptic split into money-in / money-out relations | **0.476 ± 0.025** | n/a | n/a |
| Class weights instead of under-sampling | 0.441 ± 0.041 | **0.705 ± 0.009** | 0.866 ± 0.004 |

**Chart:** for each dataset, horizontal bars of the change from the full model (green = better, red = worse).

**Takeaways:**
1. **Separate relations help on YelpChi (+0.055) but hurt on Amazon (−0.026).** With three relations, about 1.1× the node's own signal is added as neighbour averages (the three thresholds sum to about 1.1); with one merged graph, about 0.35×. On Amazon the node's own features carry the signal, so less mixing wins (0.891, level with GATv2), the same lesson as slide 14.
2. **Money direction helps on Elliptic (+0.067).** In 4 of 5 seeds the RL nearly switches off money-out (p ≈ 0.1) and keeps money-in at 0.5.
3. **Under-sampling (the paper's choice) isn't needed.** Class weights, as our other models use, do as well or slightly better.

Notes: The merged-graph variant also scores higher on validation for Amazon (0.897 vs
0.885), so tuning the relation choice would have picked it.

---

## 16. Hyperparameters (1/3): what mattered in CARE-GNN's 20-configuration search

**Chart:** small multiples, one panel per hyperparameter, each with three lines (one per
dataset). x = value tried, y = mean validation AUPRC of the runs that used it.

| Mean validation AUPRC (runs with that value) | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| **Layers** 1 / 2 / 3 | 0.890 / 0.898 / 0.890 | 0.550 / **0.628** / 0.598 | **0.872** / 0.866 / 0.856 |
| **Hidden** 32 / 64 / 128 | 0.886 / **0.900** / 0.889 | 0.530 / **0.637** / 0.611 | 0.855 / **0.870** / 0.865 |
| **Dropout** 0 / 0.2 / 0.5 | 0.876 / **0.901** / 0.896 | 0.630 / **0.644** / 0.504 | 0.867 / **0.876** / 0.848 |
| **Learning rate** 0.001 / 0.005 / 0.01 | 0.893 / 0.890 / 0.891 | 0.565 / 0.603 / **0.616** | 0.862 / 0.857 / **0.871** |
| **Weight decay** 0 / 0.0005 | 0.889 / **0.893** | 0.582 / **0.606** | 0.860 / **0.874** |

**Sensitivity ranking** (gap between best and worst value, averaged over datasets):

| Rank | Hyperparameter | Sensitivity |
|---|---|---|
| 1 | Dropout | 0.064 |
| 2 | Hidden size | 0.045 |
| 3 | Layers | 0.034 |
| 4 | Learning rate | 0.022 |
| 5 | Weight decay | 0.015 |

**Takeaways:**
- **Dropout 0.2 is the sweet spot everywhere.** Dropout 0.5 hurts badly on YelpChi (0.504).
- **YelpChi wants capacity** (64–128 hidden, 2–3 layers). Amazon is best with 1 layer.
- **Weight decay hardly matters.**

Notes: This is a random search, so each value was tried in 3–12 runs while the other settings
varied too. The next slide changes depth alone.

---

## 17. ★ Hyperparameters (2/3): depth, with 1–2 layers enough and 8 layers hurting everywhere

**Experiment:** controlled depth sweep. Each dataset's tuned CARE-GNN is retrained with only
the number of layers changed (1, 2, 3, 4, 8); everything else stays fixed. 3 seeds each.
Note that 4 and 8 layers were outside the tuning range.

**Chart:** three small line charts, one per dataset. In each:
- x = layers on a categorical axis (1, 2, 3, 4, 8); y = test AUPRC.
- CARE-GNN is a thick green line with ± std as a shaded band, and its tuned depth marked with a hollow circle.
- GCN (orange) and GraphSAGE (blue) are thin dashed reference lines, from the context table below.

| Test AUPRC (3 seeds) | 1 layer | 2 layers | 3 layers | 4 layers | 8 layers |
|---|---|---|---|---|---|
| Elliptic | **0.512 ± 0.020** | 0.368 ± 0.023 ◯ | 0.477 ± 0.059 | 0.345 ± 0.026 | 0.334 ± 0.018 |
| YelpChi | 0.593 ± 0.001 | **0.687 ± 0.004** | 0.684 ± 0.006 ◯ | 0.683 ± 0.004 | 0.636 ± 0.005 |
| Amazon | **0.868 ± 0.004** ◯ | 0.843 ± 0.005 | 0.818 ± 0.006 | 0.797 ± 0.011 | 0.683 ± 0.030 |

◯ = the depth chosen by tuning. Elliptic here trains on steps 1–29 and selects on 30–34 (no refit).

**Context: the same sweep for GCN and GraphSAGE** (thin reference lines in the chart; test AUPRC, 3 seeds):

| | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic · GCN | 0.410 | 0.475 | 0.452 | 0.427 | 0.336 |
| Elliptic · GraphSAGE | 0.564 | 0.614 | 0.561 | 0.558 | 0.427 |
| YelpChi · GCN | 0.276 | 0.319 | 0.316 | 0.276 | 0.262 |
| YelpChi · GraphSAGE | 0.640 | 0.707 | 0.719 | 0.721 | 0.718 |
| Amazon · GCN | 0.611 | 0.644 | 0.531 | 0.513 | 0.331 |
| Amazon · GraphSAGE | 0.890 | 0.895 | 0.894 | 0.896 | 0.893 |

**Validation AUPRC for CARE-GNN** (small grey table; on Elliptic this is the more reliable trend):

| | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic | 0.901 | 0.896 | 0.908 | 0.874 | 0.854 |
| YelpChi | 0.576 | 0.674 | 0.673 | 0.666 | 0.623 |
| Amazon | 0.886 | 0.868 | 0.853 | 0.843 | 0.761 |

**Cost of depth** (same GPU, from the benchmark):

| Time per epoch / parameters | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic | 31 ms / 10,920 | 39 ms / 15,145 | 51 ms / 19,370 | 65 ms / 23,595 | 114 ms / 40,495 |
| YelpChi | 27 ms / 4,515 | 67 ms / 21,156 | 100 ms / 37,797 | 137 ms / 54,438 | 272 ms / 121,002 |
| Amazon | 28 ms / 1,820 | 61 ms / 6,045 | 94 ms / 10,270 | 123 ms / 14,495 | 261 ms / 31,395 |

**Takeaways:**
- **Amazon: every extra layer hurts** (0.868 → 0.683 at 8 layers, −0.185). With 737 neighbours per node, two hops already reach most of the graph, and each layer adds more neighbour averages into the node's own signal.
- **YelpChi: one hop is not enough** (0.593), and 2–4 layers form a plateau (≈ 0.685). 8 layers drops to 0.636.
- **Elliptic:** test AUPRC jumps around between depths, but validation is flat up to 3 layers and falls at 4 and 8. Deep models don't help here either.
- **Cost grows linearly** with depth: 8 layers is about 10× slower than 1 layer on YelpChi.
- **Compared with the other GNNs,** CARE-GNN degrades less than GCN but more than GraphSAGE. From each model's best depth to 8 layers on Amazon:

  | Model | Change from best depth to 8 layers |
  |---|---|
  | GCN | −0.313 |
  | CARE-GNN | −0.185 |
  | GraphSAGE | −0.003 |

Notes: This is the classic over-smoothing effect. As layers are stacked, every node's
representation becomes an average of a huge neighbourhood, and fraud and genuine nodes
start to look alike. CARE's filter slows this down but does not stop it. GraphSAGE barely
changes because it keeps the node's own embedding in a separate weight, which works like a
skip connection. That is the same design point as slides 14–15: how much neighbour signal
is mixed into the node matters most.

---

## 18. Hyperparameters (3/3): the similarity loss must be on, but its weight λ₁ hardly matters

**Experiment:** controlled sweep of λ₁, the weight of the similarity ("Simi") loss. Each
dataset's tuned CARE-GNN, only λ₁ changed, 3 seeds. At λ₁ = 0 the fraudness scorer is never
trained, so the neighbour ranking comes from an untrained (random) scorer.

**Chart:** line chart of test AUPRC vs λ₁ (x = 0, 0.5, 1, 2, 4), one line per dataset. Mark
λ₁ = 2 as "paper's default, used in our main results".

| Test AUPRC (3 seeds) | λ₁ = 0 | 0.5 | 1 | 2 (paper) | 4 |
|---|---|---|---|---|---|
| Elliptic | **0.478 ± 0.026** | 0.436 ± 0.025 | 0.415 ± 0.026 | 0.367 ± 0.022 | 0.347 ± 0.113 |
| YelpChi | 0.692 ± 0.003 | **0.705 ± 0.004** | 0.697 ± 0.001 | 0.686 ± 0.006 | 0.690 ± 0.001 |
| Amazon | 0.842 ± 0.005 | **0.868 ± 0.003** | **0.868 ± 0.003** | **0.868 ± 0.004** | **0.868 ± 0.003** |

| Validation AUPRC | 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| Elliptic | 0.893 | 0.890 | 0.892 | 0.896 | 0.894 |
| YelpChi | 0.684 | 0.690 | 0.682 | 0.673 | 0.675 |
| Amazon | 0.861 | 0.886 | 0.886 | 0.886 | 0.886 |

**Side box: what the RL keeps on Amazon** (learned thresholds, U-P-U / U-S-U / U-V-U):
- λ₁ = 0, untrained scorer: 0.85 / 0.85 / 0.61, so most neighbours are kept.
- λ₁ ≥ 0.5, trained scorer: 0.40 / 0.33 / 0.43.

**Takeaways:**
- **On Amazon, switching the loss off hurts** (0.868 → 0.842). Without a trained scorer, the distances carry no signal and the RL stops filtering.
- **Its weight barely matters.** On Amazon every λ₁ from 0.5 to 4 gives the same result. With one layer, λ₁ only scales the gradient of the scorer's own parameters, and the Adam optimiser normalises gradient scale per parameter. With 2–3 layers (YelpChi) the effect stays small (0.686–0.705).
- **YelpChi: even an untrained scorer (λ₁ = 0) scores 0.692.** Its thresholds stay at 0.5, so it keeps a near-random half of the neighbours at weight 0.5, which matches slide 14: there, which neighbours are kept matters little.
- **Elliptic:** test AUPRC falls as λ₁ grows (0.478 → 0.347) while validation stays flat (≈ 0.89). It is the time-shift problem again: validation cannot tell these settings apart.

Notes: The λ₁ = 2 numbers are seeds 0–2 of the main runs, so the Elliptic value (0.367)
differs from the 5-seed figure (0.409). The paper found λ₁ = 2 best; on our data the choice
between 0.5 and 4 makes little difference.

---

## 19. Cost: CARE-GNN is as cheap as GCN and GraphSAGE, and much cheaper than GATv2

**Experiment:** every model's tuned configuration, timed on the same GPU (RTX 4070 Laptop),
one model at a time. Median over 20 training epochs after warm-up.

**Chart:** scatter plot of test AUPRC (y) against training time per epoch (x, log scale),
one panel per dataset, points in model colours. It shows the accuracy–cost trade-off at a glance.

| Time per epoch (ms) | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic | 19.1 | 26.3 | 52.5 | 88.2 | **39.8** |
| YelpChi | 5.9 | 81.3 | 66.8 | 1,049.4† | **98.9** |
| Amazon | 2.1 | 31.4 | 59.9 | 92.0† | **28.0** |

| Trainable parameters | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic | 7,490 | 14,914 | 75,522 | 43,010 | **15,145** |
| YelpChi | 37,506 | 37,506 | 74,370 | 42,242 | **37,797** |
| Amazon | 36,610 | 3,586 | 19,906 | 40,450 | **1,820** |

| Peak GPU memory (MB) | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic | 476 | 591 | 1,064 | 2,284 | **577** |
| YelpChi | 321 | 1,166 | 743 | 913† | **811** |
| Amazon | 187 | 838 | 683 | 428† | **672** |

| Test-set inference (ms) | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic | 2.6 | 6.1 | 22.7 | 32.9 | **18.4** |
| YelpChi | 1.4 | 10.8 | 17.0 | 493.7† | **64.5** |
| Amazon | 0.7 | 3.6 | 8.9 | 172.6† | **23.5** |

† GATv2 on YelpChi and Amazon trains on sampled mini-batches (attention over all edges at once would not fit in memory), which is why it is slow there.

**Takeaways:**
- **CARE's extra work** (one sort per relation per layer) costs little: it is in the same range as GCN and GraphSAGE, and about 10× faster than GATv2 on YelpChi.
- **On Amazon, CARE-GNN is the smallest GNN** (1,820 parameters), yet reaches 0.865 AUPRC.
- **Scoring the whole test set takes 18–65 ms.** Filtering runs in every forward pass, so prediction is a larger share of the cost for CARE than for GCN.

Notes: The figures in the main results logs came from two different GPUs (Kaggle T4 and the
laptop), so we re-timed everything on one GPU for this slide.

---

## 20. Why our numbers beat the paper's: mostly feature scaling

**Chart:** horizontal "waterfall" bars of test AUROC (×100). One panel each for YelpChi and
Amazon. Each row adds one change, going from the paper's setup to ours.

| Setup | YelpChi AUROC | Amazon AUROC |
|---|---|---|
| CARE-GNN paper (40% training data) | 75.7 | 89.7 |
| Ours: paper's settings + paper's preprocessing (row-normalised features), 31 epochs | 80.6 ± 0.4 | 92.8 ± 0.4 |
| … early stopping instead of 31 epochs | 81.9 ± 2.0 | 93.3 ± 0.7 |
| … our standardised features instead | 87.9 ± 0.2 | 96.9 ± 0.1 |
| … our tuned hyperparameters (main result) | 91.6 ± 0.2 | 96.6 ± 0.1 |

**Takeaways:**
- With the paper's own preprocessing and training length, our implementation lands within 3–5 points of the paper, which is evidence that it is faithful.
- Standardising features instead of row-normalising them adds 4–6 points. Row normalisation discards each feature's scale; on Amazon a few features reach 5,525 and squash all the others.
- On Amazon, the paper's own settings (weight decay 0.001, outside our search space) reach 0.885 AUPRC, better than our tuned 0.865.

Notes: The remaining 3–5 points come from differences we did not isolate: full-batch vs
mini-batch training, the exact distance formula, self-loops in the authors' code, and our
40/20/40 split versus their 40/60.

---

## 21. ★ What we learned about CARE-GNN

**Six takeaways** (icons or numbered cards):

1. **The filter does what it claims, mechanically.** It doubles the share of fraud neighbours that a fraudster keeps (YelpChi 18% → 38%).
2. **But accuracy comes mainly from how much neighbour information is mixed in.** Halving the neighbour weight alone is worth +0.109 AUPRC on YelpChi. Filtering and RL add only +0.007 on top of that.
3. **It helps most where camouflage hurts most:** weak features and only one trustworthy relation (YelpChi). It has the best AUROC of all models on YelpChi (0.916) and more than doubles GCN's AUPRC there (0.693 vs 0.319).
4. **Its weak spot is the aggregation.** The node and its neighbours share one weight matrix, so neighbours dilute the node's own signal. On Amazon the MLP (0.879) and GraphSAGE (0.896) beat it, while merging the relations (less mixing) lifts it to 0.891.
5. **Keep it shallow, and keep the similarity loss on.**
   - 1–2 layers are enough; 8 layers cost up to 0.185 AUPRC (Amazon).
   - Dropout 0.2 is best on every dataset.
   - λ₁ must be above 0, but its exact value barely matters.
6. **Faithful to the paper.** With the paper's preprocessing we are within 3–5 AUROC points of its results; standardised features explain our higher scores.

**Next steps** (small box):
- Give the node's own embedding a separate weight (GraphSAGE-style), since mixing is the bottleneck.
- Tune the neighbour weight and the relation choice (separate vs merged, money direction) instead of tying the weight to p_r.
- Run the remaining robustness and error analyses on Elliptic.

---

# Backup slides

## B1. CARE-GNN on Elliptic over time: it breaks when the dark market shuts down

**Line chart:** illicit-class F1 by test time step (x = 35…49), CARE-GNN in green and
GraphSAGE (the best model) in blue for reference. Vertical dashed line at step 43, labelled
"dark market shut down".

| Step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CARE-GNN | 0.823 | 0.283 | 0.456 | 0.530 | 0.386 | 0.442 | 0.378 | 0.696 | 0.000 | 0.013 | 0.000 | 0.080 | 0.000 | 0.000 | 0.007 |
| GraphSAGE | 0.909 | 0.652 | 0.546 | 0.655 | 0.588 | 0.567 | 0.638 | 0.810 | 0.000 | 0.054 | 0.000 | 0.000 | 0.000 | 0.020 | 0.028 |
| Illicit transactions in the test set | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |

Every model collapses after step 43 (F1 ≤ 0.03 for steps 43–49), as Weber et al. 2019 also found.

## B2. Choosing settings on Elliptic is partly luck

Spearman rank correlation between validation and test AUPRC across CARE-GNN's 20 tuning
runs: Elliptic **+0.31**, YelpChi **+0.99**, Amazon **+0.81**.

Range of test AUPRC across those 20 configurations:

| Dataset | Test AUPRC range |
|---|---|
| Elliptic | 0.242–0.528 |
| YelpChi | 0.343–0.698 |
| Amazon | 0.778–0.883 |

On Elliptic, validation (steps 30–34) is a weak guide to the future (steps 35–49). That is
why CARE-GNN's Elliptic result varies most (± 0.069).

## B3. Full results of all five models

| | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
|---|---|---|---|---|---|
| Elliptic AUPRC / F1 / AUROC | 0.606 / 0.632 / 0.904 | 0.523 / 0.468 / 0.880 | 0.692 / 0.657 / 0.921 | 0.674 / 0.638 / 0.905 | 0.539 / 0.517 / 0.878 |
| YelpChi AUPRC / F1 / AUROC | 0.602 / 0.562 / 0.868 | 0.319 / 0.355 / 0.709 | 0.720 / 0.650 / 0.911 | 0.654 / 0.596 / 0.887 | 0.693 / 0.642 / 0.916 |
| Amazon AUPRC / F1 / AUROC | 0.879 / 0.832 / 0.967 | 0.610 / 0.592 / 0.909 | 0.896 / 0.832 / 0.970 | 0.891 / 0.841 / 0.970 | 0.865 / 0.808 / 0.966 |

## B4. Published CARE-GNN numbers vs ours (AUROC)

| Source | YelpChi | Amazon |
|---|---|---|
| CARE-GNN paper (Dou et al., CIKM 2020) | 75.7 | 89.7 |
| CARE-GNN as reported in the BWGNN paper (ICML 2022) | 76.2 | 90.5 |
| Ours (tuned, standardised features) | 91.6 | 96.6 |
| Ours (paper's settings and preprocessing, 31 epochs) | 80.6 | 92.8 |
