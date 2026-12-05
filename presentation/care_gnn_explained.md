# CARE-GNN, explained simply

This file explains, in plain language:

1. what problem CARE-GNN solves,
2. how it works, step by step,
3. what our team built and ran,
4. what results we got,
5. what the analysis tells us.

Every number comes from our result files in `results/`. The slide brief
([care_gnn_slides.md](care_gnn_slides.md)) uses the same numbers, laid out as slides.

**Contents**

1. [The short version](#1-the-short-version)
2. [The problem: fraudsters hide among honest users](#2-the-problem-fraudsters-hide-among-honest-users)
3. [How CARE-GNN works](#3-how-care-gnn-works)
4. [What we did](#4-what-we-did)
5. [Main results](#5-main-results)
6. [Analysis](#6-analysis)
7. [What we learned](#7-what-we-learned)
8. [Limitations and next steps](#8-limitations-and-next-steps)
9. [Questions we may be asked](#9-questions-we-may-be-asked)
10. [Glossary](#10-glossary)
11. [Where to find things](#11-where-to-find-things)

---

## 1. The short version

- **The problem.** In a fraud graph, fraudsters connect to many honest users on purpose. A
  normal GNN averages a node's neighbours, so a fraudster ends up looking honest.
- **CARE-GNN's fix** (Dou et al., CIKM 2020):
  - First drop the neighbours that look different from the node, separately for each
    type of edge, and only then average.
  - A simple trial-and-error rule decides how many neighbours to keep. The paper calls it
    reinforcement learning.
- **What we did.**
  - We wrote CARE-GNN ourselves, because it is not in any library, and checked it carefully.
  - We ran it on Elliptic, YelpChi and Amazon under the same tuning rules as our other four
    models.
- **Results** (test AUPRC; 1.0 is perfect):

  | Elliptic | YelpChi | Amazon |
  |---|---|---|
  | 0.539 | 0.693 | 0.865 |

  - On **YelpChi**, where camouflage hurts most (Section 2.5), CARE-GNN is second best (after GraphSAGE).
    It also has the best AUROC of all five models (0.916).
  - On **Elliptic and Amazon**, it is below even the MLP, which ignores the graph completely.
- **The biggest finding.**
  - The filter works: it doubles the share of fraud neighbours that a fraudster keeps.
  - But most of CARE-GNN's gain comes from giving the neighbours **less weight**, not from
    **choosing** them.
  - Keeping all neighbours at half weight scores almost the same as the full CARE-GNN.
- **Hyperparameters:**
  - 1–2 layers are enough, and 8 layers hurt.
  - Dropout 0.2 is best on every dataset.
  - The similarity loss must be switched on, but its exact weight barely matters.
- **Comparison with the paper.**
  - Our scores are higher than the paper's, mainly because we scale the features
    differently.
  - With the paper's own preprocessing, we land within 3–5 AUROC points of the paper. This
    is evidence that our implementation is faithful.

---

## 2. The problem: fraudsters hide among honest users

### 2.1 Fraud detection as a graph problem

Each dataset is a graph. Nodes are the things we want to classify, and edges connect related
nodes.

| | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| A node is | a Bitcoin transaction | a hotel or restaurant review | a user account |
| An edge means | money flowed between them | same user, or same product (see 2.4) | same product, same rating, or similar text (see 2.4) |
| Nodes | 203,769 | 45,954 | 11,944 |
| Features per node | 165 | 32 | 25 |
| Fraud share (labelled nodes) | 9.8% | 14.5% | 9.5% |

**The task** is to say, for each node, "fraud" or "genuine". This is called *node
classification*. We only know the labels of the training nodes, and the model must predict
the rest.

### 2.2 How a normal GNN thinks

A GNN updates each node by mixing its own features with an **average of its neighbours'**
features. Stacking layers repeats this, so information spreads further, from neighbours to
neighbours of neighbours.

This hides an assumption: **you are similar to your neighbours**. The technical word is
*homophily*. In a friendship network that is often true. In fraud, it often is not.

### 2.3 Camouflage

Fraudsters break this assumption on purpose. The CARE-GNN paper names two tricks:

- **Feature camouflage:** the fraudster makes its own features look normal, for example by
  writing reviews that read like real ones.
- **Relation camouflage:** the fraudster connects to lots of honest users, for example by
  reviewing popular products that many honest people also review.

We measured relation camouflage in our three datasets, using all labelled nodes:

| Dataset | Fraud node: share of its neighbours that are fraud | Genuine node: share of its neighbours that are genuine | Average neighbours per node |
|---|---|---|---|
| Elliptic | 54.1% | 97.6% | 2.3 |
| YelpChi | 18.4% | 86.8% | 167.4 |
| Amazon | 8.6% | 97.4% | 736.5 |

**How to read this:**
- On Amazon, 91% of a fraud account's neighbours are honest. On YelpChi, 82% are.
- If you average them, the fraudster looks honest.
- Genuine nodes have no such problem: their neighbours are nearly all genuine.

**Proof that this hurts:** GCN, which averages all neighbours, scores *below* an MLP that
ignores the graph completely (test AUPRC):

| | MLP (no graph) | GCN (averages neighbours) |
|---|---|---|
| Elliptic | 0.606 | 0.523 |
| YelpChi | 0.602 | 0.318 |
| Amazon | 0.879 | 0.610 |

### 2.4 Not every kind of edge is equally camouflaged

YelpChi and Amazon connect nodes in **three different ways**, called *relations* or edge
types. Elliptic has only one kind of edge, but we can split it by the direction of the money.

| Dataset · relation | What links two nodes | Average neighbours | Fraud node: fraud neighbours | Genuine node: genuine neighbours |
|---|---|---|---|---|
| YelpChi · R-U-R | the same user wrote both reviews | 2.1 | **90.9%** | 99.8% |
| YelpChi · R-T-R | same product, same month | 25.0 | 17.6% | 85.9% |
| YelpChi · R-S-R | same product, same star rating | 148.1 | 18.6% | 86.8% |
| Amazon · U-P-U | reviewed the same product | 29.4 | 17.7% | 87.6% |
| Amazon · U-S-U | gave the same star rating within a week | 597.2 | 6.7% | 97.7% |
| Amazon · U-V-U | wrote similar review text | 173.6 | 6.4% | 98.0% |
| Elliptic · money in | received money from | 1.2 | 56.1% | 97.4% |
| Elliptic · money out | sent money to | 1.2 | 52.2% | 97.7% |

**What this shows:**
- R-U-R is very useful: a fraud review's "same user" neighbours are 91% fraud, because one
  fraudster writes many fake reviews. The other relations are mostly camouflage.
- A normal GNN merges all edges into one graph. The few useful R-U-R edges then get drowned
  by millions of camouflaged R-S-R edges.
- A better model would **treat each relation separately and learn how much to trust each
  one**. That is CARE-GNN's design.

### 2.5 Which dataset is "most camouflaged"? It depends on what you measure

| | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| Fraud node: share of fraud neighbours | 54.1% | 18.4% | **8.6%** (most camouflaged) |
| Features alone (MLP, test AUPRC) | 0.606 | **0.602** (weakest) | 0.879 |
| Loss from blind averaging (GCN minus MLP) | −0.083 | **−0.283** (biggest) | −0.269 |
| Is there one trustworthy edge type? | – | **yes:** R-U-R, 90.9% fraud neighbours | no: 6–18% for all three |

- **Counting neighbours, Amazon is the most camouflaged.** 91% of a fraudster's neighbours
  are honest, against 82% on YelpChi.
- **On Amazon, though, the camouflage barely matters.**
  - The features alone already reach 0.879.
  - So the best strategy there is to rely on the node's own features and mostly ignore the
    neighbours.
- **On YelpChi the camouflage hurts most.**
  - The features alone are weak (0.602), so a model has to use the graph, yet most edges are
    camouflage. Blind averaging loses the most here (GCN 0.318).
  - The one trustworthy edge type, R-U-R, is only about 2 of a review's 167 neighbours. In a
    merged graph it gets drowned.
- **This is exactly the situation CARE-GNN is built for:** treat the edge types separately
  and learn which ones to trust.
  - That is why CARE-GNN does best on YelpChi.
  - It is also why keeping the relations separate helps there (+0.055) but hurts on Amazon
    (−0.026; Section 6.4).

So when this file says CARE-GNN helps most "where camouflage hurts most", it means YelpChi:
weak features, mostly camouflaged edges, and one trustworthy edge type.

---

## 3. How CARE-GNN works

### 3.1 The idea, with an everyday example

Say you want to know whether someone is a scammer, so you ask the people they know. If the
scammer has made friends with many honest people on purpose, asking everyone tells you
nothing. A smarter approach:

1. **Guess from behaviour:** first make a rough guess, for each person, of how scammer-like
   they look.
2. **Listen to the similar ones:** only listen to the contacts whose guess is close to the
   person's own.
3. **Treat each kind of contact separately:** do this for coworkers, neighbours and online
   friends one at a time. Learn how many of each kind are worth listening to.

That is CARE-GNN. **CARE** stands for **CA**mouflage-**RE**sistant.

```
 graph with                  fraud score       per relation: keep the       average kept
 several relations   ──►     for every   ──►   closest p_r share of   ──►  neighbours,   ──►  fraud /
 (edge types)                node              neighbours                   combine           genuine
                                                    ▲
                                    trial-and-error rule adjusts p_r every epoch
```

Each CARE layer does four steps, explained below.

### 3.2 Step 1: give every node a "fraud score"

- **The scorer.** A tiny model (one linear layer) reads the node's current features and
  outputs **one number**, `s_v`.
- **How it is trained.** It learns directly from the fraud labels through its own loss,
  called the **Simi loss** (binary cross-entropy). So `s_v` is a quick guess of "how
  fraud-like is this node?"
- **Distance between two connected nodes:**
  ```
  distance(v, u) = | tanh(s_v) − tanh(s_u) |
  ```
  `tanh` squashes each score into the range −1 to +1. A small distance means the two nodes
  probably have the same label.

**Example** (made-up numbers):

| Node | tanh(score) | Distance to the centre node | |
|---|---|---|---|
| Centre node (fraud) | 0.80 | – | |
| Neighbour A | 0.75 | 0.05 | very similar → keep |
| Neighbour B | 0.70 | 0.10 | similar → keep |
| Neighbour C | −0.30 | 1.10 | different → drop |
| Neighbour D | −0.60 | 1.40 | very different → drop |

**Why use a score instead of comparing raw features?**
- **It resists feature camouflage.** The score is trained on labels, so it follows "fraud
  vs genuine" rather than surface features that a fraudster can fake.
- **It is cheap.** With one number per node, comparing a node with a neighbour is one
  subtraction. That stays fast even with 7 million edges.

### 3.3 Step 2: keep only the closest neighbours, per relation

For a node `v` and a relation `r`:

1. Sort `v`'s neighbours in that relation by distance.
2. Keep the closest `ceil(p_r × number of neighbours)` and drop the rest.

`p_r` is a number between 0 and 1: **the share of neighbours to keep**. Each relation has its
own `p_r`, and so does each layer.

**Example:** 10 neighbours and `p_r = 0.5`, so the 5 closest are kept.

```
kept:    0.98  0.95  0.90  0.85  0.80      (similarity to the centre node)
dropped: 0.65  0.55  0.40  0.30  0.10
```

### 3.4 Step 3: a trial-and-error rule chooses `p_r`

How many neighbours to keep is not set by hand; CARE-GNN learns it. Every `p_r` starts at
0.5. Once per epoch, for every relation and layer:

1. **Measure** G = the average distance between the **fraud** training nodes and the
   neighbours they kept.
2. **If G did not go up** since the last epoch, that is good: `p_r` goes up by 0.02, so a few
   more neighbours are kept.
3. **If G went up**, that is bad: `p_r` goes down by 0.02, so fewer neighbours are kept.
4. **Stop** changing `p_r` once it just bounces up and down. The rule is: the last 10 moves
   (+1 or −1 each) add up to somewhere between −2 and +2.

The paper calls this reinforcement learning. Really it is **a very simple rule**: a
"bandit" with two actions, up or down. No neural network is involved.

**A real example**, from Amazon (seed 0):

| Relation | What happened | Stopped at epoch | Final `p` |
|---|---|---|---|
| U-P-U (same product) | rose to 0.56, fell to 0.36, then bounced 0.36 ↔ 0.38 | 21 | 0.38 |
| U-S-U (same rating in a week) | rose to 0.54, fell to 0.30, then bounced 0.30 ↔ 0.32 | 24 | 0.32 |
| U-V-U (similar text) | bounced 0.50 ↔ 0.52 from the start | 11 | 0.50 |

All thresholds settled within about 25 epochs.

### 3.5 Step 4: combine everything

```
new h_v = ReLU( W · [ h_v  +  p_1 · mean(kept neighbours in relation 1)
                           +  p_2 · mean(kept neighbours in relation 2)
                           +  p_3 · mean(kept neighbours in relation 3) ] )
```

- **`h_v` is kept.** The node keeps its own features.
- **One average per relation.** The kept neighbours are averaged separately in each relation.
- **`p_r` does two jobs.** Each average is multiplied by `p_r`, so `p_r` decides:
  - (a) **how many** neighbours are kept;
  - (b) **how loudly** that relation speaks.

  **Remember this.** It is the key to our most important result (Section 6.3).
- **One shared `W`.** A single weight matrix `W` is shared by the node and all the neighbour
  averages. They are added together before `W`, so the model cannot keep "me" apart from "my
  neighbours". GraphSAGE uses a separate weight for the node itself, and this difference
  explains several of our results.

### 3.6 Training

- **Loss** = classification loss (cross-entropy) + **λ₁ × Simi loss**, with λ₁ = 2 (the
  paper's value). There is also the usual weight decay.
- **Class balance.** Each epoch uses all fraud training nodes plus the same number of randomly
  chosen genuine nodes. This is called *under-sampling* and is the paper's choice. Our other
  models use class weights instead.
- **More layers.** A 2-layer CARE-GNN does steps 1–4 twice. Each layer has its own scorer and
  its own thresholds.

### 3.7 All the knobs

| Knob | What it controls | Value |
|---|---|---|
| Layers | how many times steps 1–4 repeat (how far information spreads) | tuned: 1, 2 or 3 |
| Hidden size | length of each node's feature vector inside the model | tuned: 32, 64 or 128 |
| Dropout | random switching-off of features during training, against overfitting | tuned: 0, 0.2 or 0.5 |
| Learning rate | step size of the optimiser (Adam) | tuned: 0.001, 0.005 or 0.01 |
| Weight decay | penalty on large weights, against overfitting | tuned: 0 or 0.0005 |
| λ₁ | weight of the Simi loss | 2 (paper); swept 0–4 in Section 6.7 |
| Starting `p` | share of neighbours kept at the start | 0.5 |
| RL step | how much `p` moves per epoch | 0.02 |
| RL stopping rule | when `p` freezes | last 10 moves sum to between −2 and +2 |

---

## 4. What we did

### 4.1 We built CARE-GNN from scratch

- **No library has it.** CARE-GNN is not in PyTorch Geometric or any other library.
- **Our code.** We wrote [care.py](../gnnfraud/care.py), about 200 lines of PyTorch,
  following the paper's equations (Eq. 2–11). We checked it against the authors' code
  (github.com/YingtongDou/CARE-GNN).
- **Fast.** Step 2 runs for all nodes at once on the GPU, with one sort per relation instead
  of a Python loop over nodes. YelpChi's biggest relation alone has about 6.8 million edges.
  One training epoch takes 0.03–0.12 s on our laptop GPU (RTX 4070).
- **Same pipeline as the other models.**
  - It plugs into the same data loading ([data.py](../gnnfraud/data.py)), which now also
    reads the three relations from the dataset files.
  - It uses the same training code ([engine.py](../gnnfraud/engine.py)) and the same
    command-line tool ([cli.py](../gnnfraud/cli.py)) as the other four models.

### 4.2 We checked that it is correct

- **Selection and averaging are exact.** We compared neighbour selection, the neighbour
  averages and their gradients with a slow, simple per-node version. They match exactly.
- **The RL rule follows the paper.** We tested it against Eq. 5–7, including the stopping
  rule. The authors' own code leaves the stopping rule as a TODO.
- **Runs are reproducible.** Retraining a run gives the same test AUPRC to within 0.002.
- **The paper's result reproduces.** With the paper's settings we get close to its numbers
  (Section 6.9).

### 4.3 Where we differ from the paper, on purpose

| The paper does | We do | Why |
|---|---|---|
| Mini-batches, 31 epochs | Whole graph at once, early stopping on validation | Same training rules as our other four models |
| Row-normalised features (each node's features divided by their sum) | Standardised features (each feature scaled to mean 0, std 1, using training data only) | Every model gets the same input; this turns out to matter a lot (Section 6.9) |
| ReLU on the neighbour average | No ReLU there | With standardised features, a ReLU would erase every negative value |
| Simi loss on layer 1 only | Simi loss on every layer | Otherwise layers 2–3 would choose neighbours with an untrained scorer |

### 4.4 How we trained and tested (same rules for all five models)

- **Data splits:**
  - **Elliptic, by time:** train on time steps 1–29, validate on 30–34 and test on 35–49. For
    the final numbers we retrain on steps 1–34, the same as the Elliptic paper (Weber et al.
    2019). We call this the *refit*.
  - **YelpChi and Amazon:** a random 40% / 20% / 40% split (train / validation / test), with
    the same fraud share in each part.
- **Main metric: AUPRC** (area under the precision–recall curve).
  - Fraud is only 6–15% of nodes, so *accuracy* is useless: saying "genuine" every time
    already gives about 90%.
  - AUPRC asks: when the model ranks nodes by fraud score, how much of the top of its list
    is really fraud? 1.0 is perfect.
  - Random guessing gives AUPRC equal to the test fraud share: Elliptic 0.065, YelpChi
    0.145, Amazon 0.095.
  - We also report **fraud-class F1**, with the cut-off chosen on validation, and **AUROC**.
    Section 4.5 explains how AUPRC and AUROC differ.
- **Early stopping.** Training stops when validation AUPRC has not improved for 50 epochs,
  with at most 500 epochs.
- **Test data is never used to make a choice.** It is only used for the final score.

### 4.5 AUPRC vs AUROC, in our fraud setting

**The suspect list.** Every model gives each test node a fraud score. Sort the nodes from
most to least suspicious and picture an investigator checking them from the top. Three
things can be counted along the way:

| Term | Question | Fraud meaning |
|---|---|---|
| **Precision** | of the cases checked so far, how many were really fraud? | wasted investigation effort |
| **Recall** (true positive rate) | of all fraudsters, how many have been found so far? | fraud caught |
| **False positive rate** | of all honest users, how many have been wrongly flagged so far? | honest users bothered |

**The two metrics:**
- **AUROC** (what the CARE-GNN paper calls "AUC") is the area under recall vs false positive
  rate.
  - Meaning: pick one random fraudster and one random honest user. AUROC is how often the
    fraudster gets the higher score.
  - 0.5 is a coin toss and 1.0 is perfect.
- **AUPRC** is the area under precision vs recall.
  - Meaning: every time the investigator finds a fraudster, note the precision at that
    moment. AUPRC is the average of those precisions.
  - 1.0 is perfect. Random guessing gives the test fraud share: 0.065 Elliptic, 0.145
    YelpChi, 0.095 Amazon.

**A tiny example.** A list of 6 nodes, in score order: F F G F G G (F = fraud, G = genuine).
- **AUPRC:** fraudsters are found at positions 1, 2 and 4, where precision is 1/1, 2/2 and
  3/4. AUPRC = (1 + 1 + 0.75) / 3 = 0.917.
- **AUROC:** there are 3 × 3 = 9 fraud–genuine pairs, and in 8 of them the fraudster is
  ranked higher. AUROC = 8/9 = 0.889.

**Why they disagree when fraud is rare.**
- False positive rate = false alarms ÷ **all honest users**. Honest users are about 90% of
  our data, so false alarms look cheap.
- Precision = real frauds ÷ **cases checked**. Every false alarm counts.
- So **AUROC hardly notices false alarms at the top of the list, and AUPRC punishes them.**

**A real example: Amazon, seed 0.** The test set has 3,456 accounts: 329 fraud and 3,127
genuine.

| Top 100 suspects | Fraud | Genuine (false alarms) | False alarms ÷ 3,127 honest | AUROC | AUPRC |
|---|---|---|---|---|---|
| GraphSAGE | 97 | 3 | 0.10% | 0.972 | 0.893 |
| CARE-GNN | 93 | 7 | 0.22% | 0.966 | 0.864 |

The AUPRC gap (0.029) is about 5× the AUROC gap (0.006). Most of it comes from those few
false alarms at the top, where an investigator looks first.

**Which one matters for fraud?**
- A fraud team only checks the **top of the list**. AUPRC focuses there, so it is our main
  metric.
- AUROC measures the whole list, including the deep end nobody checks. We report it because
  the CARE-GNN paper and most papers we compare against use it.
- **Two reading rules:**
  - never compare an AUPRC number with an AUROC number, because their random baselines
    differ;
  - compare AUPRC across datasets only against each dataset's random baseline.

### 4.6 Two kinds of hyperparameter experiments

These two are easy to mix up:

| | **Random search** (tuning) | **Controlled sweeps** (analysis) |
|---|---|---|
| Goal | find the best setting | understand what one knob does |
| How | try **20 random combinations** of layers, hidden size, dropout, learning rate and weight decay; pick the best by validation AUPRC; rerun it with 5 seeds | take the tuned model and change **only one knob**, keeping everything else fixed; 3 seeds per value |
| Weakness | many knobs change at once, so it cannot cleanly say what one knob does | does not search for a better setting |
| What we swept | – | depth (1, 2, 3, 4, 8 layers), **for all five models**; λ₁ (0, 0.5, 1, 2, 4) for CARE-GNN |

### 4.7 Every CARE-GNN experiment we ran

| Experiment | Question it answers | Result file |
|---|---|---|
| Tuning: 20 random configurations per dataset | which setting is best? | `tune.jsonl` |
| Final: 5 seeds of the best setting, plus the Elliptic refit | how good is it? | `final.jsonl`, `refit.jsonl` |
| Filter check | does the filter keep the right neighbours? | `care_filter.json` |
| Ablation: 7 variants, 5 seeds each | which part of CARE-GNN actually helps? | `care_ablation.jsonl` |
| Depth sweep (all five models) | how does the number of layers matter? | `sweep_depth_*.jsonl` |
| λ₁ sweep | how much does the Simi loss weight matter? | `sweep_lambda_*.jsonl` |
| Cost benchmark (all five models, one GPU) | how fast and how big is it? | `bench.jsonl` |
| Paper reproduction | is our implementation faithful? | `care_paper.jsonl` |
| Ranking analysis (seed 0; CARE-GNN, GraphSAGE, MLP) | why is CARE-GNN's AUPRC lower than its AUROC suggests? | `care_ranking.json` |

---

## 5. Main results

Test AUPRC, mean ± standard deviation over 5 seeds:

| | MLP | GCN | GraphSAGE | GATv2 | **CARE-GNN** |
|---|---|---|---|---|---|
| Elliptic (refit) | 0.606 ± 0.024 | 0.523 ± 0.058 | **0.692 ± 0.024** | 0.674 ± 0.017 | 0.539 ± 0.069 |
| YelpChi | 0.602 ± 0.004 | 0.318 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 | 0.693 ± 0.010 |
| Amazon | 0.879 ± 0.017 | 0.610 ± 0.002 | **0.896 ± 0.003** | 0.891 ± 0.011 | 0.865 ± 0.005 |

CARE-GNN's other metrics:

| CARE-GNN | Fraud-class F1 | AUROC |
|---|---|---|
| Elliptic | 0.517 | 0.878 |
| YelpChi | 0.642 | **0.916** (best of all five models) |
| Amazon | 0.808 | 0.966 |

**What this means:**
- **YelpChi** is where camouflage hurts most (weak features, one trustworthy edge type;
  Section 2.5), and that is where CARE-GNN shines:
  - it more than doubles GCN (0.693 vs 0.318);
  - it beats GATv2 and the MLP;
  - it is second only to GraphSAGE.
- **Amazon and Elliptic:** CARE-GNN is below the MLP.
  - On Amazon the node's own features are already very strong (MLP 0.879). Mixing in
    neighbours, even filtered ones, waters them down (Sections 6.3–6.4).
- **Best AUROC but only second on AUPRC (YelpChi)?** The two metrics measure different
  things (Section 4.5).
  - AUROC measures how well the model ranks fraud above genuine **over the whole list**.
  - AUPRC focuses on the **top of the list**, where the model is most confident.
  - CARE-GNN orders the bottom of the list better than GraphSAGE but puts more false alarms
    at the top. Section 6.11 shows why.
- **Why Elliptic has two CARE-GNN numbers.**
  - **0.539** is the refit (trained on steps 1–29 and then retrained on 1–34). It is the
    number for the main table.
  - **0.409** is without the refit (trained on 1–29 only). All analysis experiments use this
    version, because they need the validation set.
  - Please don't mix the two up.

---

## 6. Analysis

### 6.1 Does the filter keep the right neighbours? Yes, partly.

**What we did.** We took a trained model and looked at the fraud test nodes. For each one we
measured the share of its neighbours that are also fraud, two ways:
- over **all** neighbours;
- over only the neighbours CARE-GNN **kept**.

| Dataset · relation (layer) | Learned `p` | Fraud share among all neighbours | Fraud share among kept neighbours |
|---|---|---|---|
| YelpChi · R-U-R, same user (3) | 0.34 | 90.7% | 92.5% |
| YelpChi · R-T-R, same product + month (3) | 0.28 | 17.7% | **37.9%** |
| YelpChi · R-S-R, same product + star (3) | 0.28 | 18.7% | **38.7%** |
| Amazon · U-P-U, same product (1) | 0.38 | 17.6% | **38.3%** |
| Amazon · U-S-U, same star in a week (1) | 0.32 | 6.6% | **16.3%** |
| Amazon · U-V-U, similar text (1) | 0.50 | 6.8% | **11.7%** |
| Elliptic · money flow (1) | 0.10 | 39.5% | 44.0% |

**What it means:**
- **The filter does what the paper promises.** In the camouflaged relations it roughly
  **doubles** the share of fraud among a fraudster's kept neighbours.
- **But camouflage is reduced, not removed.** 60–90% of what it keeps is still honest.
- **Genuine nodes:** the share of genuine neighbours goes from 86–99.8% before filtering to
  92–99.8% after.

### 6.2 What thresholds did the RL learn? Sensible on average, but layer 1 never moves

Learned `p` (share of neighbours kept), mean of 5 seeds, starting from 0.5:

| | Relation 1 | Relation 2 | Relation 3 |
|---|---|---|---|
| YelpChi layer 1 | R-U-R 0.50 | R-T-R 0.50 | R-S-R 0.50 |
| YelpChi layer 2 | R-U-R 0.47 | R-T-R 0.42 | R-S-R 0.40 |
| YelpChi layer 3 | R-U-R 0.34 | R-T-R 0.28 | R-S-R 0.30 |
| Amazon layer 1 | U-P-U 0.38 | U-S-U 0.32 | U-V-U 0.44 |
| Elliptic layers 1 / 2 | merged graph 0.38 / 0.35 | | |

**Why YelpChi's layer 1 is exactly 0.50: the RL never moved.**

In all 5 seeds and all 3 relations, layer 1 did the same thing (seed 0, R-U-R shown):

```
epoch:  1    2    3    4    5    6    7    8    9    10   11   12 ... 500
p:      0.50 0.52 0.50 0.52 0.50 0.52 0.50 0.52 0.50 0.52 0.50 0.50 ... 0.50  (frozen)
```

The RL mostly reacts to its own previous move, like a ping-pong:
- **If `p` goes up,** each node keeps a few extra neighbours. The extra ones are always the
  farthest of the kept set, because they were next in line. So the average distance G goes
  up, the reward is −1, and `p` goes down.
- **If `p` goes down,** the farthest kept neighbours are dropped. G goes down, the reward is
  +1, and `p` goes up.
- **After 10 epochs** the rewards read +1, −1, +1, −1, … and add up to 0. The stopping rule
  (Section 3.4) reads that as "converged" and freezes `p` at epoch 11, the earliest possible
  moment. Training then runs for 300–500 more epochs with layer 1 stuck at the starting
  value of 0.50.

The ping-pong only breaks when the fraud scores themselves change a lot from one epoch to
the next. The deeper the layer, the more that happens:
- **Layer 1:** its scorer reads the raw features, and YelpChi uses a small learning rate
  (0.001). Its scores barely move in the first 10 epochs.
- **Deeper layers:** their scorers read the output of the layers before them, which changes
  a lot while the network learns.
  - As the model learns, fraud scores move towards +1 and honest scores towards −1, so a
    fraud node drifts further from its mostly honest neighbours.
  - G then rises every epoch even while `p` falls, so `p` keeps going down until the scores
    settle.
- **Amazon fits this pattern.** It uses a 5× larger learning rate (0.005), and its layer-1
  thresholds did move. That is consistent with this explanation, though we have not proven
  it is the only cause.

| YelpChi | Thresholds frozen at epoch 11 | Mean learned `p` (R-U-R / R-T-R / R-S-R) |
|---|---|---|
| Layer 1 | 15 of 15 | 0.50 / 0.50 / 0.50 |
| Layer 2 | 10 of 15 | 0.47 / 0.42 / 0.40 |
| Layer 3 | 1 of 15 | 0.34 / 0.28 / 0.30 |

**Does the RL really find the useful relation (R-U-R)? Partly.** Layer 3, per seed:

| Seed | R-U-R | R-T-R | R-S-R |
|---|---|---|---|
| 0 | **0.34** | 0.28 | 0.28 |
| 1 | 0.26 | 0.28 | 0.28 |
| 2 | 0.28 | 0.30 | 0.32 |
| 3 | **0.34** | 0.28 | 0.30 |
| 4 | **0.50** (frozen at epoch 11) | 0.28 | 0.30 |

- **R-U-R is highest in only 3 of 5 seeds.** The mean (0.34) is pulled up by seed 4, where
  R-U-R froze at 0.50.
- **At layer 2, R-U-R is never below the other two**, but mostly because it froze at 0.50
  while they drifted down.
- **Why R-U-R tends to stay higher:**
  - A fraud review's "same user" neighbours are mostly fraud too (91%). As the model learns,
    both scores move to +1 together, so their distance does not grow, and nothing pushes
    `p` down.
  - R-T-R and R-S-R neighbours are mostly honest, so the distance grows and `p` gets pushed
    down.
  - So the RL responds to the right signal, but crudely. It does not "decide" R-U-R is
    useful; R-U-R simply does not trigger the downward push.
- **For R-U-R, `p` hardly changes which neighbours are kept.** A review has about 2 "same
  user" neighbours, and with 1 or 2 neighbours any `p` from 0.26 to 0.50 keeps exactly one.
  So for R-U-R, `p` mostly acts as the weight on that neighbour, not as a filter.

**What it means:**
- **Layer 1 on YelpChi was never tuned by the RL.** 0.50 is the starting value, frozen by
  the stopping rule.
- **In deeper layers the RL lowered all three relations**, and the camouflaged ones a bit
  more on average.
- **"Deeper layers filter harder"** really means the deeper layers are the only ones where
  the RL got to move.
- **Thresholds settle within 11–25 epochs.**
- **In practice the exact values matter little.** The RL adds only +0.014 over a fixed 50%
  on YelpChi (Section 6.3).
- **This comes from the paper's own rule** (Eq. 5–7), which we implemented as written. The
  authors' code skips the stopping rule, so there `p` would keep bouncing around its
  starting value instead of freezing.

### 6.3 Ablation: which part of CARE-GNN actually helps? (our most important result)

**Why we did this.** Remember from Section 3.5 that `p_r` does **two jobs**: it sets *how
many* neighbours are kept and *how much weight* their average gets.
- The paper's own ablation ("Fixed-All", which keeps every neighbour with p = 1) changes both
  jobs at once.
- So it cannot tell which job helps. We added two **control** variants (B and C) to separate
  them.

**Setup.** Each row is the tuned CARE-GNN with one change; test AUPRC, 5 seeds. Elliptic here
is without the refit.

| Variant | Neighbours kept | Weight on the neighbour average | Elliptic | YelpChi | Amazon |
|---|---|---|---|---|---|
| A. No filter (paper's "Fixed-All") | all | 1.0 | 0.423 ± 0.048 | 0.577 ± 0.007 | 0.825 ± 0.002 |
| B. Keep all, half weight (**our control**) | all | 0.5 | 0.416 ± 0.054 | 0.686 ± 0.002 | 0.862 ± 0.003 |
| C. Random half (**our control**) | a random 50% | 0.5 | 0.367 ± 0.032 | 0.658 ± 0.006 | 0.847 ± 0.006 |
| D. Closest half (paper's "Fixed-Half") | the closest 50% | 0.5 | 0.390 ± 0.023 | 0.679 ± 0.004 | 0.861 ± 0.002 |
| **E. Full CARE-GNN** (RL thresholds) | the closest `p_r` | `p_r` | 0.409 ± 0.054 | **0.693 ± 0.010** | **0.865 ± 0.005** |

The same table read as steps, from A to E:

| Step | What changes | YelpChi | Amazon |
|---|---|---|---|
| A → B | halve the weight on neighbours (keep them all) | **+0.109** | **+0.037** |
| B → C | drop a random half of the neighbours | −0.028 | −0.015 |
| C → D | choose the half by fraud score instead of at random | +0.021 | +0.014 |
| D → E | let the RL set the share per relation and layer | +0.014 | +0.004 |
| B → E | **everything CARE adds on top of "keep all, half weight"** | **+0.007** | **+0.003** |

**What it means:**
1. **Most of the gain is the weight, not the filter.** Just turning down the neighbours'
   weight, with no filtering at all, gives +0.109 on YelpChi and +0.037 on Amazon.
2. **The fraud-score choice is real but small.** Choosing neighbours by fraud score beats
   choosing them at random (+0.021, +0.014). So the scorer does carry signal, as 6.1 showed.
3. **Dropping neighbours, even well-chosen ones, does not beat keeping them all at half
   weight:** D vs B is 0.679 vs 0.686 on YelpChi and 0.861 vs 0.862 on Amazon. The full model
   is only +0.007 / +0.003 above that simple baseline.
4. **Elliptic** is too noisy to read: all variants are within ± 0.02–0.05 of each other.

**An everyday picture.** Think of the neighbour average as a radio playing while you try to
decide something. CARE-GNN does two things at once:
- it **turns the volume down** (weight 0.3–0.5 instead of 1);
- it **changes the station** (picks which neighbours to hear).

Our controls show that turning the volume down does almost all the work. This matches the
rest of our project: GraphSAGE wins because it keeps the node's own signal separate from
the neighbours'.

### 6.4 Other design choices: relations and class balance

Same setup as 6.3 (the tuned CARE-GNN with one change, test AUPRC, 5 seeds):

| Variant | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| **Full CARE-GNN** (separate relations, under-sampling) | 0.409 ± 0.054 | 0.693 ± 0.010 | 0.865 ± 0.005 |
| One merged graph instead of separate relations | – | 0.638 ± 0.004 | **0.891 ± 0.002** |
| Elliptic split into money-in / money-out relations | **0.476 ± 0.025** | – | – |
| Class weights instead of under-sampling | 0.441 ± 0.041 | 0.705 ± 0.009 | 0.866 ± 0.004 |
| **Concatenate** node and neighbours instead of adding (not in the paper) | 0.468 ± 0.040 | **0.749 ± 0.006** | 0.883 ± 0.005 |

**What it means:**
- **Concatenating instead of adding is the biggest single improvement.**
  - **The change:** the formula becomes `W [ h_v ‖ Σ p_r · mean(kept) ]`, where ‖ means
    "put side by side". The node's own features now get their own weights, as in GraphSAGE,
    instead of being mixed with the neighbours before one shared W.
  - **The result:** AUPRC rises on all three datasets (+0.059, +0.056, +0.018). On YelpChi it
    reaches 0.749, above GraphSAGE's 0.720.
  - **Validation agrees** on YelpChi (0.733 vs 0.680) and Amazon (0.892 vs 0.885), so tuning
    would have picked it. On Elliptic validation is slightly lower, so that gain may be
    noise.
  - **Caveats:** the model has about twice the parameters, and the settings were tuned for
    the original sum, not re-tuned.
  - This confirms the lesson of 6.3: what holds CARE-GNN back is **how** it mixes the node
    with its neighbours.
- **Separate relations help on YelpChi (+0.055) but hurt on Amazon (−0.026).**
  - With three relations, the neighbour averages add up to about **1.1×** the node's own
    signal, because the three thresholds sum to about 1.1. With one merged graph it is about
    **0.35×**.
  - On Amazon the node's own features carry the signal, so less mixing wins. With the merged
    graph CARE-GNN reaches 0.891, level with GATv2.
  - This is the same lesson as 6.3. The merged graph also scores higher on validation
    (0.897 vs 0.885), so tuning would have picked it.
- **On Elliptic, the direction of the money matters (+0.067).** In 4 of 5 seeds the RL
  almost switches off "money out" (p ≈ 0.1) and keeps "money in" at 0.5.
- **Under-sampling (the paper's choice) is not needed.** Class weights, as our other models
  use, do as well or slightly better.

### 6.5 Hyperparameters from the random search

For each value of a knob, this is the average validation AUPRC of the tuning runs that used
it:

| Mean validation AUPRC | Elliptic | YelpChi | Amazon |
|---|---|---|---|
| **Layers** 1 / 2 / 3 | 0.890 / 0.898 / 0.890 | 0.550 / **0.628** / 0.598 | **0.872** / 0.866 / 0.856 |
| **Hidden** 32 / 64 / 128 | 0.886 / **0.900** / 0.889 | 0.530 / **0.637** / 0.611 | 0.855 / **0.870** / 0.865 |
| **Dropout** 0 / 0.2 / 0.5 | 0.876 / **0.901** / 0.896 | 0.630 / **0.644** / 0.504 | 0.867 / **0.876** / 0.848 |
| **Learning rate** 0.001 / 0.005 / 0.01 | 0.893 / 0.890 / 0.891 | 0.565 / 0.603 / **0.616** | 0.862 / 0.857 / **0.871** |
| **Weight decay** 0 / 0.0005 | 0.889 / **0.893** | 0.582 / **0.606** | 0.860 / **0.874** |

Which knob matters most: the gap between a knob's best and worst value, averaged over the
datasets.

| Rank | Knob | Gap |
|---|---|---|
| 1 | Dropout | 0.064 |
| 2 | Hidden size | 0.045 |
| 3 | Layers | 0.034 |
| 4 | Learning rate | 0.022 |
| 5 | Weight decay | 0.015 |

The best configuration found for each dataset:

| | Layers | Hidden | Dropout | Learning rate | Weight decay | Relations |
|---|---|---|---|---|---|---|
| Elliptic | 2 | 64 | 0.2 | 0.001 | 0.0005 | 1 (merged) |
| YelpChi | 3 | 128 | 0.2 | 0.001 | 0 | 3 |
| Amazon | 1 | 64 | 0.2 | 0.005 | 0.0005 | 3 |

**What it means:**
- **Dropout 0.2 is the sweet spot everywhere.** Dropout 0.5 hurts badly on YelpChi (0.504).
- **YelpChi wants a bigger model** (64–128 hidden, 2–3 layers). Amazon is best with 1 layer.
- **Weight decay hardly matters.**
- **Caveat:** each value was tried in only 3–12 runs while the other knobs changed too. That
  is why we also ran the controlled depth sweep below.

### 6.6 Depth: how many layers?

**What we did.** We took each dataset's tuned CARE-GNN and changed **only** the number of
layers (1, 2, 3, 4, 8), with 3 seeds each. Note that 4 and 8 were outside the tuning range.

| Test AUPRC | 1 layer | 2 layers | 3 layers | 4 layers | 8 layers |
|---|---|---|---|---|---|
| Elliptic | **0.512** | 0.368 ◯ | 0.477 | 0.345 | 0.334 |
| YelpChi | 0.593 | **0.687** | 0.684 ◯ | 0.683 | 0.636 |
| Amazon | **0.868** ◯ | 0.843 | 0.818 | 0.797 | 0.683 |

◯ = the depth chosen by tuning.

**The same sweep for the other GNNs** (we ran it for all five models):

| Test AUPRC | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Elliptic · GCN | 0.410 | 0.475 | 0.452 | 0.427 | 0.336 |
| Elliptic · GraphSAGE | 0.564 | 0.614 | 0.561 | 0.558 | 0.427 |
| YelpChi · GCN | 0.276 | 0.319 | 0.316 | 0.276 | 0.262 |
| YelpChi · GraphSAGE | 0.640 | 0.707 | 0.719 | 0.721 | 0.718 |
| Amazon · GCN | 0.611 | 0.644 | 0.531 | 0.513 | 0.331 |
| Amazon · GraphSAGE | 0.890 | 0.895 | 0.894 | 0.896 | 0.893 |

Change from each model's best depth to 8 layers, on Amazon:

| Model | Change |
|---|---|
| GCN | −0.313 |
| CARE-GNN | −0.185 |
| GraphSAGE | −0.003 |

**What it means:**
- **Amazon: every extra layer hurts** (0.868 → 0.683). With 737 neighbours per node, two hops
  already reach most of the graph.
- **YelpChi: one layer is not enough** (0.593). 2–4 layers form a flat plateau around 0.685,
  and 8 layers drops to 0.636.
- **Elliptic:** test AUPRC jumps around, but validation AUPRC (0.901, 0.896, 0.908, 0.874,
  0.854) is flat up to 3 layers and falls at 4 and 8. Deep models don't help here either.
- **Why deep models get worse: over-smoothing.**
  - Each layer mixes in more neighbours. After many layers, every node's features are an
    average over a huge part of the graph, so fraud and genuine nodes start to look the same.
  - CARE-GNN's filter **slows this down** (it loses less than GCN) but **does not stop it**.
  - GraphSAGE barely changes because it keeps the node's own features in a separate weight,
    which works like a shortcut that protects the node's own signal.
- **Cost grows in a straight line with depth.** On YelpChi, 8 layers is about 10× slower than
  1 layer (272 ms vs 27 ms per epoch).

### 6.7 λ₁: how much should the fraud scorer's loss count?

**What we did.** We took the tuned CARE-GNN and changed only λ₁, the weight of the Simi loss,
with 3 seeds each.
- At **λ₁ = 0** the scorer is never trained, so neighbours are ranked by a random, untrained
  scorer.
- λ₁ = 2 is the paper's value and the one in our main results.

| Test AUPRC | λ₁ = 0 | 0.5 | 1 | 2 (paper) | 4 |
|---|---|---|---|---|---|
| Elliptic | **0.478** | 0.436 | 0.415 | 0.367 | 0.347 |
| YelpChi | 0.692 | **0.705** | 0.697 | 0.686 | 0.690 |
| Amazon | 0.842 | **0.868** | **0.868** | **0.868** | **0.868** |

**What it means:**
- **On Amazon, switching the loss off hurts** (0.868 → 0.842).
  - Without a trained scorer, the distances mean nothing.
  - So the RL stops filtering: it keeps 0.85 / 0.85 / 0.61 of the neighbours, compared with
    0.40 / 0.33 / 0.43 with a trained scorer.
- **But the exact weight barely matters.** On Amazon, every λ₁ from 0.5 to 4 gives exactly the
  same result. Why:
  - With one layer, the Simi loss only touches the scorer's own weights, and changing λ₁ only
    scales their gradient.
  - Adam, the optimiser, automatically rescales each weight's step size, so that scaling
    cancels out.
  - With 2–3 layers (YelpChi) the effect is still small (0.686–0.705).
- **On YelpChi even an untrained scorer gets 0.692.** Its thresholds stay at 0.5, so it keeps
  a near-random half of the neighbours at weight 0.5. That matches 6.3: on our data, *which*
  neighbours are kept matters little.
- **On Elliptic, test AUPRC falls as λ₁ grows**, but validation stays flat at about 0.89. So
  validation cannot tell these settings apart (see 6.10).
- The λ₁ = 2 numbers here are seeds 0–2 of the main runs, so Elliptic's 0.367 differs from the
  5-seed 0.409.

### 6.8 Cost: is CARE-GNN expensive?

Every model's tuned configuration, timed on the same GPU (RTX 4070 Laptop), one model at a
time. The figure is the median over 20 training epochs after warm-up.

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

† GATv2 on YelpChi and Amazon trains on sampled mini-batches, because attention over all
edges at once does not fit in memory. That is why it is slow there.

**What it means:**
- **CARE-GNN's extra work is cheap.** Its extra step is one sort per relation per layer. Its
  cost is in the same range as GCN and GraphSAGE, and it is about 10× faster than GATv2 on
  YelpChi.
- **On Amazon it is the smallest GNN** (1,820 parameters) and still reaches 0.865 AUPRC.
- **Scoring the whole test set takes 18–65 ms.** The filter runs in every forward pass, so
  prediction costs CARE-GNN more than it costs GCN.

### 6.9 Our numbers vs the paper's: why ours are higher

Our CARE-GNN scores far higher than the paper reports (AUROC 91.6 vs 75.7 on YelpChi). That
could mean a bug, so we checked: we ran the paper's own configuration (1 layer, 64 hidden,
learning rate 0.01, weight decay 0.001, λ₁ = 2) and changed our setup back towards the
paper's one step at a time.

| Setup | YelpChi AUROC | Amazon AUROC |
|---|---|---|
| CARE-GNN paper (40% training data) | 75.7 | 89.7 |
| Ours: paper's settings + paper's preprocessing (row-normalised), 31 epochs | 80.6 ± 0.4 | 92.8 ± 0.4 |
| … with early stopping instead of a fixed 31 epochs | 81.9 ± 2.0 | 93.3 ± 0.7 |
| … with our standardised features instead (31 epochs) | 85.0 ± 0.4 | 96.3 ± 0.3 |
| … standardised features and early stopping | 87.9 ± 0.2 | 96.9 ± 0.1 |
| … with our tuned hyperparameters (main result) | 91.6 ± 0.2 | 96.6 ± 0.1 |

**What it means:**
- **Our implementation is faithful.** With the paper's preprocessing and training length, we
  land within 5 points (YelpChi) and 3 points (Amazon) of the paper.
- **Feature scaling explains most of our advantage.**
  - Row normalisation divides each node's features by their sum, which throws away each
    feature's scale.
  - On Amazon a few features reach 5,525 and squash all the others.
  - Standardising instead is worth 6 points (YelpChi) and 4 points (Amazon). Longer training
    adds 0.5–3 points, and tuning adds about 4 on YelpChi.
- **The last 3–5 points were not isolated.** Possible causes:
  - whole-graph vs mini-batch training;
  - small details of the distance formula;
  - self-loops in the authors' code;
  - our 40/20/40 split vs their 40/60.
- **On Amazon, the paper's settings beat our tuned ones** (0.885 vs 0.865 AUPRC). Their
  weight decay (0.001) was outside our shared search space. So our main Amazon number slightly
  undersells CARE-GNN.

### 6.10 Elliptic: why its results are noisy

**1. The data changes over time.**

A dark market shut down around time step 43. After that, every model fails: illicit-class F1
is 0.03 or less for steps 43–49, as the Elliptic paper (Weber et al. 2019) also found.

| Test step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CARE-GNN F1 | 0.823 | 0.283 | 0.456 | 0.530 | 0.386 | 0.442 | 0.378 | 0.696 | 0.000 | 0.013 | 0.000 | 0.080 | 0.000 | 0.000 | 0.007 |
| GraphSAGE F1 | 0.909 | 0.652 | 0.546 | 0.655 | 0.588 | 0.567 | 0.638 | 0.810 | 0.000 | 0.054 | 0.000 | 0.000 | 0.000 | 0.020 | 0.028 |
| Illicit transactions | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |

**2. Validation is a weak guide to the test set.**
- Across CARE-GNN's 20 tuning runs, the rank correlation between validation AUPRC and test
  AUPRC is only **+0.31** on Elliptic, against **+0.99** on YelpChi and **+0.81** on Amazon.
- So on Elliptic, picking the setting with the best validation score is partly luck. Test
  AUPRC ranged from 0.242 to 0.528 across those 20 runs.
- That is why CARE-GNN's Elliptic result has the biggest spread (± 0.069), and why Elliptic
  numbers in the depth and λ₁ sweeps jump around.

### 6.11 Why CARE-GNN's AUPRC lags behind its AUROC

**The puzzle.**
- On YelpChi, CARE-GNN has the best AUROC of all five models (0.916) but only the
  second-best AUPRC (0.693, against GraphSAGE's 0.720).
- On Amazon its AUROC is close to GraphSAGE's (0.966 vs 0.970), but its AUPRC is clearly
  lower (0.865 vs 0.896).

**What we did.**
- We retrained seed 0 of the tuned CARE-GNN, GraphSAGE and MLP, plus two CARE-GNN variants:
  class weights instead of under-sampling, and one merged graph.
- For each model we looked at the test-set suspect list: how clean is the top, and how clean
  is the bottom?
- Script: `scripts/care_ranking.py`; output: `results/care_ranking.json`.
- This is one seed, so small differences should not be over-read.

**Step 1: where on the list does CARE-GNN lose?**

YelpChi has 18,382 test reviews, of which 2,671 are fraud:

| Share of real fraud among the top … suspects | 100 | 250 | 500 | 1,000 | 2,671 (= number of frauds) |
|---|---|---|---|---|---|
| GraphSAGE | 99% | 98.8% | 96.0% | 87.9% | 64.8% |
| CARE-GNN | 97% | 94.4% | 89.4% | 82.4% | 64.8% |

| Honest reviews wrongly flagged before catching … | 90% of frauds | 95% of frauds |
|---|---|---|
| GraphSAGE | 26.4% | 40.7% |
| CARE-GNN | **23.2%** | **33.4%** |

- **Top of the list: CARE-GNN has more false alarms.** Its top 250 holds 14 honest reviews;
  GraphSAGE's holds 3.
- **By position 2,671 the two are level** (64.8% each).
- **Bottom of the list: CARE-GNN is better.** To catch 95% of frauds it wrongly flags 33.4%
  of honest reviews, against GraphSAGE's 40.7%. It is better at finding the hidden,
  hard-to-spot frauds.

Amazon has 3,456 test accounts, of which 329 are fraud:

| Share of real fraud among the top … suspects | 100 | 250 | 329 (= number of frauds) |
|---|---|---|---|
| GraphSAGE | 97% | 94.8% | 81.8% |
| CARE-GNN | 93% | 91.6% | 81.5% |

- **The top of the list looks the same as on YelpChi:** 7 honest accounts in CARE-GNN's top
  100, against 3 for GraphSAGE.
- **But on Amazon CARE-GNN has no advantage at the bottom**, which is why its AUROC is also
  slightly lower there.

**Step 2: why this gives "high AUROC, lower AUPRC".**
- AUPRC is decided mostly by the top of the list (Section 4.5), where CARE-GNN loses.
- AUROC counts every fraud–honest pair equally, and most pairs involve the lower part of the
  list. On YelpChi, CARE-GNN's better bottom wins it the best AUROC.

**Step 3: who are the false alarms at the top? An "echo chamber".**

We compared the honest reviews in CARE-GNN's YelpChi top 250 with a typical honest review:

| YelpChi, honest reviews | Own fraud score (layer 1, −1 to +1) | R-S-R neighbours that are fraud: all → kept (layer 3) | R-T-R neighbours that are fraud: all → kept (layer 3) |
|---|---|---|---|
| Typical honest review (all 15,711) | −0.28 | 13.3% → 7.8% | 14.1% → 7.7% |
| Honest reviews in CARE-GNN's top 250 (14) | 0.43 | 45.6% → **76.8%** | 31.5% → **70.6%** |

The other models rank those same 14 reviews far lower:

| Model | Median position of the 14 reviews |
|---|---|
| CARE-GNN | 176 |
| GraphSAGE | 1,029 |
| MLP | 2,936 |

None of the 14 is in GraphSAGE's top 250.

**What is happening, step by step:**
1. **They live in fraud-heavy neighbourhoods.** These are honest reviews where almost half
   of the same-product-same-rating neighbours are fraud, for example honest reviews of a
   product hit by a spam campaign. None has a "same user" neighbour that could vouch for it.
2. **Their own score is already a bit suspicious:** 0.43, against −0.28 for a typical honest
   review.
3. **The filter keeps the suspicious neighbours.** CARE-GNN keeps the neighbours whose score
   is closest to the node's own. Because the node already looks a bit suspicious, it keeps
   the suspicious neighbours, and the fraud share rises from 46% to 77%.
4. **Those neighbours are mixed in strongly.** They are averaged in at about 1.1× the weight
   of the node's own features (Section 6.4). That pushes the node further towards "fraud",
   right into the top of the list.

**So the filter agrees with each node's first impression.**
- **For most nodes that works well.** Typical honest reviews end up with fewer fraud
  neighbours (13% → 8%), and caught frauds with more (21% → 51% for R-S-R). That is why the
  bulk of the list is well ordered and AUROC is high.
- **For the few honest nodes whose first impression is wrong**, the filter reinforces the
  mistake and makes them look confidently fraudulent.
- **Amazon shows the same thing.** The honest accounts in CARE-GNN's top 100 score 0.81,
  against −0.64 for a typical honest account. Their same-product fraud neighbours rise from
  20.5% to 50.0% after filtering, while for a typical honest account they fall from 12.5% to
  1.4%.

**Step 4: what does and does not fix it.**

| Variant | YelpChi: honest in top 250 | YelpChi AUPRC | Amazon: honest in top 100 | Amazon AUPRC |
|---|---|---|---|---|
| CARE-GNN | 14 | 0.698 | 7 | 0.864 |
| CARE-GNN with class weights instead of under-sampling | 15 | 0.701 | 6 | 0.863 |
| CARE-GNN on one merged graph (less neighbour mixing) | 13 | 0.635 | **2** | **0.890** |
| GraphSAGE (node's own features kept separate) | **3** | **0.720** | 3 | 0.893 |

- **Under-sampling is not the cause.** Class weights give the same false alarms.
- **Less neighbour mixing fixes it on Amazon:** 7 → 2 false alarms in the top 100, and AUPRC
  0.864 → 0.890. On YelpChi merging does not help, because it also loses the trustworthy
  R-U-R edge type (AUPRC 0.635).
- **GraphSAGE avoids the problem** because it keeps the node's own features in a separate
  weight, so a noisy neighbourhood cannot overrule the node's own evidence.

**In one sentence:** CARE-GNN's filter keeps the neighbours that agree with a node's first
impression and then mixes them in strongly. This sorts the bulk of the list well (high
AUROC), but it turns a few honest nodes in fraud-heavy neighbourhoods into confident false
alarms at the very top (lower AUPRC).

**Notes:**
- **Elliptic was not part of this analysis.** Its low AUPRC is mostly the time shift
  (Section 6.10).
- **These are single retrained runs, so they differ slightly from the 5-seed means**, for
  example CARE-GNN on YelpChi gives 0.698 here against the 0.693 mean.
- **GPU training is not bit-identical.** Two retrains of GraphSAGE on Amazon gave 0.886 and
  0.893, with 2 and 3 false alarms in the top 100. CARE-GNN had 7 both times.

---

## 7. What we learned

1. **The filter does what it claims, mechanically.** It doubles the share of fraud neighbours
   that a fraudster keeps (YelpChi: 18% → 38%).
2. **But accuracy comes mainly from how much neighbour information is mixed in.**
   - Halving the neighbour weight alone is worth +0.109 AUPRC on YelpChi.
   - Filtering and RL add only +0.007 on top of that.
3. **It helps most where camouflage hurts most** (weak features, one trustworthy edge
   type). On YelpChi it has the best AUROC of all
   models (0.916) and more than doubles GCN's AUPRC (0.693 vs 0.318).
4. **Its weak spot is the aggregation.**
   - The node and its neighbours share one weight matrix, so neighbours water down the
     node's own signal.
   - On Amazon the MLP (0.879) and GraphSAGE (0.896) beat it. Merging the relations (less
     mixing) lifts it to 0.891.
5. **Keep it shallow, and keep the similarity loss on.**
   - 1–2 layers are enough; 8 layers cost up to 0.185 AUPRC (Amazon).
   - Dropout 0.2 is best on every dataset.
   - λ₁ must be above 0, but its exact value barely matters.
6. **It is faithful to the paper.** With the paper's preprocessing we are within 3–5 AUROC
   points of its results. Standardised features explain our higher scores.
7. **The filter is an echo chamber.** It keeps the neighbours that agree with a node's first
   impression.
   - That orders the bulk of the list well, giving the best AUROC on YelpChi.
   - But it turns a few honest nodes in fraud-heavy neighbourhoods into confident false
     alarms at the top, which costs AUPRC (Section 6.11).

**The thread that connects everything:** across the ablation, the merged-graph test, the depth
sweep and the GraphSAGE comparison, the same lesson keeps coming back. **How much neighbour
signal gets mixed into a node matters more than which neighbours are chosen.** GraphSAGE
handles this best, because it keeps "me" and "my neighbours" separate.

---

## 8. Limitations and next steps

**Limitations:**
- **Elliptic is noisy** (Section 6.10), so the conclusions there are weak. YelpChi and Amazon
  give clearer results.
- **The sweeps use 3 seeds**, not 5. Small differences (under about 0.01) should not be
  over-read.
- **The paper's gap was not fully explained:** the last 3–5 AUROC points (Section 6.9).
- **We did not tune** the relation choice or the neighbour weight separately. Our ablation
  suggests both would help.
- **Tree models** (random forest, XGBoost) beat every GNN in both the Elliptic paper and the
  GADBench benchmark. We did not run them.

**Next steps:**
- **Give the node's own features a separate weight**, GraphSAGE-style, since mixing is the
  bottleneck. *Done since:* concatenating instead of adding lifts AUPRC to 0.468 / 0.749 /
  0.883 (Section 6.4). The next step is to tune that variant properly.
- **Tune the neighbour weight and the relation choice** (separate vs merged, money direction)
  instead of tying the weight to `p_r`.
- **Run the two remaining Milestone 3 analyses on Elliptic.** Proposed: robustness
  (dropping edges, noisy features) and error analysis by graph structure.

---

## 9. Questions we may be asked

**Why did you implement CARE-GNN yourselves?**
It is not in PyTorch Geometric or any other library. We wrote it from the paper and checked
it against the authors' code and against a slow reference version.

**Is the "reinforcement learning" real RL?**
Only in a very simple sense. It is a two-action bandit: move `p` up or down by 0.02 depending
on whether the average distance to kept neighbours went up. There is no policy network.

**Why is CARE-GNN worse than the MLP on Amazon?**
- On Amazon the node's own features are already very strong: the MLP alone gets 0.879.
- CARE-GNN adds the node and its neighbour averages together before one weight matrix, so
  the neighbours dilute that signal.
- With the merged graph (less mixing) it gets 0.891.

**Then why use a graph at all?**
On YelpChi the graph clearly helps: GraphSAGE 0.720 and CARE-GNN 0.693, against the MLP's
0.602. On Amazon the graph adds little; the features do most of the work.

**Isn't Amazon more camouflaged than YelpChi?**
- Yes, if you count neighbours: 8.6% of an Amazon fraudster's neighbours are fraud,
  against 18.4% on YelpChi.
- But on Amazon the features alone almost solve the task (MLP 0.879), so the camouflage
  barely matters.
- On YelpChi the features are weak (0.602), so the graph is needed, and only one edge type
  (R-U-R) can be trusted. That is where camouflage hurts most and where CARE-GNN's
  per-relation filtering pays off (Section 2.5).

**Why are your scores so much higher than the paper's?**
- Mostly feature scaling: we standardise, and the paper row-normalises.
- With the paper's preprocessing we land within 3–5 AUROC points of the paper (Section 6.9).

**What does your ablation add beyond the paper's?**
- The paper's "Fixed-All" variant changes both the number of neighbours and their weight at
  once.
- Our two controls separate the two effects. They show that the weight does most of the work
  (Section 6.3).

**Why does CARE-GNN have the best AUROC on YelpChi but not the best AUPRC?**
- It orders the bottom of the list better than GraphSAGE: it flags fewer honest reviews
  while catching the last, hidden frauds.
- But it puts more honest reviews at the very top: 14 in its top 250, against 3 for
  GraphSAGE.
- Those are honest reviews in fraud-heavy neighbourhoods. The filter keeps their suspicious
  neighbours because the node already looks a bit suspicious, then mixes them in strongly.
- AUROC rewards the good bottom; AUPRC punishes the bad top (Section 6.11).

**Why AUPRC and not accuracy?**
- Fraud is only 6–15% of nodes, so always answering "genuine" scores about 90% accuracy.
- AUPRC focuses on how well the model finds the rare fraud cases.

**Why are some GATv2 depths missing from the depth sweep?**
- On Elliptic, 8-layer GATv2 needs about 11 GB of GPU memory, and our GPU has 8 GB.
- On YelpChi and Amazon, GATv2 trains on sampled neighbours (15, then 10 per hop). From 4
  hops on, the sample already covers most of the graph, so 4 and 8 layers were not run.

**Why does Elliptic have two numbers for CARE-GNN (0.539 and 0.409)?**
- 0.539 is retrained on time steps 1–34. It is the number in the main table, matching the
  Elliptic paper's setup.
- 0.409 is trained on 1–29 only. The analysis experiments use it because they need the
  validation steps (30–34).

**Why are the Elliptic results so unstable?**
- The data changes over time; the dark market shut down at step 43.
- Validation is a weak guide to the test set there (rank correlation +0.31).

**Why does deeper not mean better?**
- Over-smoothing: each layer averages over more of the graph, so nodes start to look alike.
- CARE-GNN slows this down but does not stop it. GraphSAGE resists it best.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Node classification** | predicting a label (fraud / genuine) for each node of a graph |
| **Relation / edge type** | one kind of connection, e.g. "same user" or "same product, same month" |
| **Homophily** | connected nodes tend to have the same label |
| **Camouflage** | fraudsters hiding by connecting to honest nodes (relation camouflage) or faking normal features (feature camouflage) |
| **Aggregation** | combining a node's neighbours into one vector, usually by averaging |
| **Fraud score / Simi loss** | CARE-GNN's tiny per-node fraud guess, and the loss that trains it |
| **`p_r` / threshold** | share of neighbours kept in relation `r`; also the weight on that relation's average |
| **Under-sampling** | training each epoch on all fraud nodes plus an equal number of random genuine nodes |
| **Class weights** | making mistakes on the rare class cost more in the loss |
| **AUPRC** | area under the precision–recall curve; 1.0 is perfect, random guessing = fraud share |
| **AUROC** | area under the ROC curve; how well fraud is ranked above genuine, 0.5 = random |
| **F1 (fraud class)** | balance of precision and recall for the fraud class, at a cut-off chosen on validation |
| **Seed** | the random starting point of a run; we average over several seeds |
| **Ablation** | removing or changing one part of a model to see how much it matters |
| **Over-smoothing** | with many layers, all nodes' features become similar averages |
| **Random search** | trying random combinations of hyperparameters and keeping the best |
| **Controlled sweep** | changing one hyperparameter while keeping the rest fixed |
| **Refit** | retraining the chosen setting on training + validation data before testing |

---

## 11. Where to find things

| What | Where |
|---|---|
| CARE-GNN code | [gnnfraud/care.py](../gnnfraud/care.py) |
| Training and evaluation | [gnnfraud/engine.py](../gnnfraud/engine.py) |
| Commands (tune, final, refit, care-filter, care-paper) | [gnnfraud/cli.py](../gnnfraud/cli.py) |
| Cost benchmark | [gnnfraud/bench.py](../gnnfraud/bench.py) |
| Ranking analysis (Section 6.11) | [scripts/care_ranking.py](../scripts/care_ranking.py) → `results/care_ranking.json` |
| All results (one JSON line per run) | [results/](../results/) |
| Full write-up with every table | [README.md](../README.md), sections "CARE-GNN" and "Hyperparameters, depth and cost" |
| Slide brief for Claude Design | [care_gnn_slides.md](care_gnn_slides.md) |
| Five-model deck draft | [full_deck_draft.md](full_deck_draft.md) |

**Main commands** (from the repo folder; on Windows use `.venv/Scripts/python.exe`):

```bash
python -m gnnfraud.cli tune  -d all -m care --trials 20   # random search
python -m gnnfraud.cli final -d all -m care --seeds 5     # 5 seeds of the best setting
python -m gnnfraud.cli refit -m care                      # Elliptic, retrain on steps 1-34
python -m gnnfraud.cli care-filter                        # what the filter keeps
python -m gnnfraud.cli care-paper --epochs 31             # paper settings, two feature scalings
python -m gnnfraud.cli summary --file care_ablation.jsonl # mean ± std tables
python -m gnnfraud.bench                                  # same-GPU cost benchmark
```

The paper: Dou et al., *Enhancing Graph Neural Network-based Fraud Detectors against
Camouflaged Fraudsters*, CIKM 2020 ([arXiv:2008.08692](https://arxiv.org/abs/2008.08692)).
