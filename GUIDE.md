# Study guide: the project, one dataset at a time

A reference to come back to. Every number here comes from the result files:
- `results/tune.jsonl`, `results/final.jsonl`, `results/refit.jsonl` for MLP, GCN, GraphSAGE and GATv2;
- the same files (CARE-GNN rows) plus `results/care_*.json*` for CARE-GNN;
- `results/analysis/` for the Milestone 3 analyses on Elliptic.

Contents:
- [0. Basics](#0-basics-read-once): the task, what each model computes, the metrics, config terms, the exact training recipe
- [1. Elliptic](#1-elliptic)
- [2. YelpChi](#2-yelpchi)
- [3. Amazon](#3-amazon) (to come)

---

## 0. Basics (read once)

### The task
Every dataset is a graph whose nodes are either **fraud (1)** or **genuine (0)**; some
nodes have no label (-1). The task is to predict fraud for each node. Fraud is rare, at
6–15% of labelled nodes.

**The project question:** fraudsters "camouflage" by linking to honest nodes, so their
neighbourhood looks clean. Does looking at neighbours (a GNN) still help, and which kind
of GNN copes best?

### The five models
| Model | How it treats a node's neighbours |
|---|---|
| MLP | Ignores them; it uses only the node's own features. This is the baseline: does the graph help at all? |
| GCN | Blends the node with its neighbours, weighted by degree. The node's own features get no special treatment. |
| GraphSAGE | Two separate weights: one for the node's own features and one for the mean of its neighbours. |
| GATv2 | Learns an attention weight for each neighbour (self included), so it can ignore some neighbours. |
| CARE-GNN | For each edge type, drops the neighbours whose predicted label looks least like the node's own, then aggregates the rest. A small reinforcement-learning (RL) rule learns how many to keep. |

All share one shape: `[dropout → layer → ReLU] × L → dropout → Linear → 2 scores`.

### What each layer computes, exactly (checked against the code and PyG 2.8)

Notation:
- `h_i` = node i's vector going into the layer;
- `N(i)` = its neighbours, `d_i` = how many it has (its degree);
- `W`, `b` = learned weights and bias.

Each layer's output then goes through ReLU.

**MLP** (`nn.Linear`): `h_i' = W h_i + b`. Neighbours never appear.

**GCN** (`GCNConv`, with self-loops and symmetric normalisation, as in Weber et al.):

    h_i' = Σ over j in N(i) ∪ {i} of  [ 1 / sqrt((d_i+1)(d_j+1)) ] · W h_j  + b

- The node itself is just one more term, with weight `1/(d_i+1)`, **and it goes through
  the same `W` as its neighbours**.
- Checked on a tiny graph: a degree-1 node keeps 1/2 of itself, a degree-2 node 1/3.
- So the more neighbours a node has, the less of its own signal survives. There is no
  way for GCN to say "trust myself more".

**GraphSAGE** (`SAGEConv`, mean aggregation, root weight on):

    h_i' = W_self h_i  +  W_nbr · mean over j in N(i) of h_j  +  b

- Two **separate** weight matrices. The model can learn to trust the node's own features
  and use neighbours only as extra evidence, or down-weight them.
- A node with no neighbours just gets `W_self h_i + b`.

**GATv2** (`GATv2Conv`, self-loops on, LeakyReLU slope 0.2, heads concatenated).
For each head k:

    score_ij = a_k · LeakyReLU( W_k,target h_i + W_k,source h_j )        for j in N(i) ∪ {i}
    α_ij     = softmax over j of score_ij        (the weights sum to 1 over neighbours + self)
    h_i'     = concat over heads of  Σ_j α_ij · W_k,source h_j   + b

- Each neighbour (and the node itself) gets a learned weight `α` that depends on both
  nodes' features. It can give the node itself most of the weight, or ignore a neighbour.
- Dropout is also applied to the `α`s during training.

**CARE-GNN** (`gnnfraud/care.py`). For each edge type r, inside each layer:
1. A tiny scorer gives each node a fraud score `s = w · h + c`. It is trained directly on
   the labels with its own loss, the "Simi" loss.
2. Distance from i to neighbour j: `|tanh(s_i) − tanh(s_j)|`. This compares *predicted
   labels*, not raw features.
3. Keep only the `ceil(p_r · d_i)` closest neighbours.
4. Combine:

       h_i' = W [ h_i + Σ_r p_r · mean over kept j of h_j ] + b

   The node itself and the neighbour means are **added together before one shared `W`**.
   This is like GCN, not like GraphSAGE's separate weights.
5. Once per epoch, the RL rule moves each `p_r` by ±0.02. If fraud nodes' kept neighbours
   did not get further away, it adds 0.02; otherwise it subtracts 0.02. `p_r` freezes once
   it starts oscillating: its last 10 moves sum to at most ±2.

### Metrics, explained

The model gives every test node a **score**: its predicted probability of being fraud,
between 0 and 1. Some metrics judge only how the scores **rank** nodes. Others first need
a **threshold**: score ≥ threshold means "flag as fraud".

Running example: the Elliptic test set has 16,670 labelled nodes, of which 1,083 are
fraud and 15,587 licit.

**Precision and recall** (the building blocks):
- **Precision** = of the nodes we flagged, the share that really are fraud.
  "How many of our alarms were right?"
- **Recall** = of all real fraud nodes, the share we flagged. "How much fraud did we catch?"
- Example: we flag 1,000 nodes and 700 are really fraud. Then:
  - precision = 700/1,000 = 0.70;
  - recall = 700/1,083 = 0.65.

**Accuracy is useless here.** Calling every node licit gives 15,587/16,670 = **93.5%
accuracy** while catching zero fraud. That's why we never report it.

**Fraud F1**
- The harmonic mean of precision and recall: `2·P·R / (P+R)`. In the example,
  2·0.70·0.65/1.35 = **0.67**.
- It is high only if **both** are high: flagging everything gives recall 1.0, but
  precision is 0.065, so F1 is 0.12.
- It **needs a threshold.**

**Threshold (chosen on validation)**
- After training, we try every possible cut-off on the validation set and keep the one
  with the highest fraud F1. That same cut-off is then used on test.
- On Elliptic the chosen thresholds are about 0.85–0.93, not 0.5. The class-weighted
  loss (see the config section) pushes all scores upward.

**Fraud F1 @ 0.5:** the same F1 at the naive cut-off of 0.5. It shows how much
choosing the threshold matters. On Elliptic, MLP gets **0.438 at 0.5** vs **0.632 at its
chosen threshold**.

**Macro F1**
- First compute F1 for the licit class the same way, then average the two.
- Licit F1 is almost always about 0.98, because licit is easy. So macro F1 ≈
  (fraud F1 + 0.98) / 2. Example: GraphSAGE (0.657 + 0.983)/2 = 0.82.
- It hides weak fraud detection behind the easy class, so it's secondary.

**AUPRC, our main metric** (area under the precision–recall curve; we compute it as
"average precision")
- Sort all test nodes from highest to lowest score. Walk down the list. Every time
  you reach a real fraud node, note the precision so far: the share of the nodes passed
  that were fraud.
- AUPRC is the **average of those precisions over all fraud nodes**.
- Toy example: 10 nodes, 2 fraud, ranked fraud, licit, fraud, licit, …
  - At the 1st fraud: precision 1/1 = 1.0.
  - At the 2nd fraud: 2/3 = 0.67.
  - AUPRC = (1.0 + 0.67)/2 = **0.83**.
- **Meaning:** an investigator works down our ranked list. On average, at the moment
  they find each fraud case, this share of the cases they checked was fraud.
- **No threshold needed.** Perfect = 1.0. **Random guessing = the fraud rate**
  (0.065 on Elliptic test).
- **The random baseline depends on the data.** It equals the fraud rate of *the set being
  scored*.
  - Why: with random scores the list is shuffled, so at any point down the list the share
    of fraud passed so far ≈ the overall fraud rate. Every precision in the average ≈ π,
    so AUPRC ≈ π.
  - Test-set baselines: Elliptic 1,083 / 16,670 = **0.065**, YelpChi 2,671 / 18,382 =
    **0.145**, Amazon 329 / 3,456 = **0.095**. Elliptic's validation set (16.8% fraud) has
    a baseline of 0.168.
  - AUROC is different: its random baseline is always 0.5, whatever the fraud rate.
  - So **raw AUPRC can't be compared across datasets**. Compare the lift, AUPRC ÷
    baseline. GraphSAGE: Elliptic 0.692 / 0.065 ≈ 10.6×, YelpChi 0.720 / 0.145 ≈ 5.0×,
    Amazon 0.896 / 0.095 ≈ 9.4×. The same applies to validation vs test on Elliptic.
- GraphSAGE's 0.692 on Elliptic is about 10× random. The fraud after step 43 is ranked
  low, and that drags it down.

**AUROC** (area under the ROC curve)
- Pick one random fraud node and one random licit node. AUROC = the chance the fraud
  node gets the higher score.
- Random = 0.5, perfect = 1.0. GraphSAGE 0.921 on Elliptic means 92.1% of the
  1,083 × 15,587 ≈ 16.9 million fraud–licit pairs are ordered correctly.
- **Why it flatters:**
  - Most licit nodes are easy to push to the bottom, so AUROC gets high quickly.
  - It ignores whether the **top** of the list is clean, which is what an investigator
    cares about.
  - That's why AUPRC is primary and AUROC is mostly for comparing with papers that
    report it.

**F1 per time step (Elliptic only):** fraud F1 computed separately for each test step,
35–49. It shows *when* the model fails (after step 43).

**mean ± std:** each number is the average over 5 runs with different random seeds.
The std (standard deviation) shows how much it varies from seed to seed. For example,
0.692 ± 0.024 means most runs fall roughly between 0.67 and 0.72.

**Validation vs test**
- Validation is used to pick everything: the configuration, the stopping epoch and the
  threshold.
- Test is used **only** to report. Because we tune on validation, validation scores are
  optimistic. Test is the honest number.

**Efficiency metrics:**

| Metric | Meaning |
|---|---|
| s/epoch | Average seconds per training epoch |
| total train (s) | Total time to train one run |
| test inference (s) | Time to score the whole test set once |
| params | Number of trainable weights in the model |
| peak GPU (MB) | The most GPU memory used at any moment |
| best epoch | The epoch whose weights we kept |
| epochs run | How many epochs ran before early stopping (best epoch + 50, or the cap) |

**CARE-GNN only:**
- the learned keep-share `p` per relation and layer;
- the epoch where its RL stopped adjusting `p`;
- the full history of `p`.

**Not recorded:** separate precision and recall, accuracy, confusion matrix. Per-node
predictions are not saved by the training runs. The Milestone 3 analysis does save
Elliptic test-node predictions for every model and seed (`results/analysis/preds/*.npz`),
so precision, recall and confusion matrices can be computed from those for Elliptic.

### Why F1 needs a threshold

- The model never says "fraud" or "not fraud". It outputs a **probability** per node,
  for example 0.83.
- F1 counts **decisions**: flagged or not flagged. To turn a probability into a decision
  you need a cut-off, the threshold. "Flag if score ≥ threshold."
- Different thresholds give different F1 from the *same* model. Toy example, 6 nodes:

  | Node | A | B | C | D | E | F |
  |---|---|---|---|---|---|---|
  | Score | 0.95 | 0.90 | 0.80 | 0.60 | 0.55 | 0.20 |
  | Truth | fraud | fraud | licit | fraud | licit | licit |

  | Threshold | Flagged | Precision | Recall | F1 |
  |---|---|---|---|---|
  | 0.92 | A | 1/1 = 1.00 | 1/3 = 0.33 | 0.50 |
  | 0.70 | A, B, C | 2/3 = 0.67 | 2/3 = 0.67 | 0.67 |
  | 0.58 | A, B, C, D | 3/4 = 0.75 | 3/3 = 1.00 | **0.86** |
  | 0.50 | A–E | 3/5 = 0.60 | 1.00 | 0.75 |

  A lower threshold catches more fraud (recall ↑) but raises more false alarms
  (precision ↓). F1 peaks somewhere in between.
- **AUPRC and AUROC don't need a threshold.** They score the *ranking* of all nodes and
  so cover every possible threshold at once. That's why AUPRC is our primary metric.
- **We pick the threshold on validation, never on test.** We try every cut-off on
  validation, keep the one with the highest fraud F1, and apply it unchanged to test.
  Picking it on test would be cheating: it would tune the answer to the exam.
- **Why not just use 0.5?** Our scores are shifted upward by the class weights (next
  section), so 0.5 flags too much. MLP on Elliptic: fraud F1 0.438 at 0.5, 0.632 at its
  validation-chosen threshold (≈ 0.90).

### What the class-weighted loss does

- **Cross-entropy loss** for one node = `−log(probability the model gave to the true class)`.
  It is small when the model is confident and right, and large when it is confident and
  wrong.
  - A fraud node scored 0.3 fraud: loss = −log 0.3 = 1.20.
  - A licit node scored 0.7 licit: loss = −log 0.7 = 0.36.
- Training minimises the **sum** of these over all training nodes.
- **The problem without weights:** Elliptic training has 23,510 licit and only 2,871 fraud
  nodes (89% vs 11%). Licit nodes dominate the sum. The cheapest way to lower it is to
  lean towards "licit" for everything. "Always licit" is already 89% accurate and catches
  zero fraud.
- **The fix:** multiply each node's loss by a class weight.
  - fraud weight = `0.5 / π` = 0.5 / 0.109 = **4.59**
  - licit weight = `0.5 / (1 − π)` = 0.5 / 0.891 = **0.56**

  So one fraud mistake costs about **8×** a licit mistake.
- **Why these numbers:** they make each class count **equally** in total.

  | Class | Nodes × weight | Total |
  |---|---|---|
  | fraud | 2,871 × 4.59 | ≈ 13,190 |
  | licit | 23,510 × 0.56 | ≈ 13,190 |

  To the loss, the training set "looks" 50/50.
- **Side effect: inflated scores, hence thresholds of about 0.9** [reasoned].
  - The model learns probabilities for a pretend 50/50 world, but the real world is about
    11% fraud.
  - Converting back divides the odds by about 8. A weighted score of 0.90 (odds 9 : 1)
    corresponds to roughly 9/8 ≈ 1.1 : 1, i.e. about **0.53 real probability**.
  - So a threshold of about 0.9 on our scores ≈ about 0.5 on a "real" scale. This
    assumes the scores are well calibrated, so treat it as an approximation.
- **CARE-GNN gets the same "50/50" effect a different way (under-sampling).** Each epoch
  it trains on all 2,871 fraud nodes plus 2,871 randomly drawn licit ones and ignores the
  rest, with no weights. The ablation found class weights slightly better for it on
  Elliptic (0.441 vs 0.409).

### Config terms, explained

What a GNN layer does: every node holds a vector of numbers. At the start this is its
165 Elliptic features. A layer gives each node a **new** vector, computed from its own
vector and its neighbours' vectors. After the last layer, a final linear layer (the
"head") turns each node's vector into 2 scores, fraud vs genuine. The order inside
`gnnfraud/models.py` is:

    input → [dropout → layer → ReLU] × layers → dropout → Linear head → 2 scores

ReLU sets negative numbers to 0, which lets the model learn non-linear patterns.

| Term | What it is | Our values | Effect |
|---|---|---|---|
| **hidden** (hidden size) | Length of the vector each node holds between layers. A layer turns 165 numbers into `hidden` numbers. | 32, 64, 128 | Bigger: more capacity, more parameters, slower, more risk of overfitting. |
| **layers** | Number of GNN layers. Each layer looks one more hop away: 1 layer = direct neighbours, 2 = also neighbours of neighbours, 3 = three hops. For the MLP it's just the number of hidden dense layers, with no neighbours. | 1, 2, 3 | More hops: more context, but also more honest nodes mixed in (camouflage) and more over-smoothing, where all nodes start to look alike. |
| **dropout** | During training only, each number going into a layer is set to 0 with this probability, at random, every epoch. For GATv2 it also drops attention weights. Off at test time. | 0, 0.2, 0.5 | Stops the model leaning on a few features: regularisation against overfitting. 0.5 = half the inputs dropped each time. |
| **lr** (learning rate) | Step size of each Adam weight update. | 0.01, 0.005, 0.001 | Big = fast but can overshoot and get noisy. Small = slow and steady, needs more epochs. |
| **weight decay** | A penalty that pulls every weight a little toward 0 at each update (L2 regularisation). | 0, 5e-4 | Keeps weights small: another guard against overfitting. 5e-4 is mild. |
| **heads** (GATv2 only) | Several independent attention calculations run side by side, and their outputs are joined. Each head gets `hidden/heads` numbers. | 2, 4 | More heads = several "opinions" about which neighbours matter. 128 hidden with 2 heads → 2 × 64. |
| **epochs** | One epoch = one pass over the training nodes. Full-batch models do **one weight update per epoch**, using the whole graph at once. | cap 500 | |
| **patience** | Stop if validation AUPRC hasn't improved for this many epochs; then roll back to the best epoch. | 50 | Saves time and avoids overfitting. |
| **class weight** | In the loss, each fraud mistake is weighted `0.5/π` and each genuine mistake `0.5/(1-π)`, where π = training fraud rate. On Elliptic (π = 0.109) that's 4.59 vs 0.56, so **a fraud mistake costs about 8× more**. | on | Without it the model would just say "licit" for everything. Side effect: scores shift upward, hence thresholds around 0.9. |
| **batch size / full batch** | Full batch (0) = the whole graph in every step. Mini-batch = 1,024 training nodes per step, plus their sampled neighbourhoods. | full batch for all, except GATv2 on YelpChi and Amazon (1,024) | Full batch sees every neighbour; mini-batch saves memory. |
| **fanout** | With mini-batches: how many neighbours are sampled per node at each hop. | [15, 10]: 15 at hop 1, 10 at hop 2 | Used only for GATv2 on YelpChi and Amazon. |
| **seed** | Number that fixes the randomness (initial weights, dropout, sampling). | 0–4 for the final runs | Different seeds show how stable a result is (the ± std). |
| **params** | Count of trainable numbers. GraphSAGE on Elliptic = 2·165·128+128 (layer 1: self weight + neighbour weight + bias) + 2·128·128+128 (layer 2) + 128·2+2 (head) = **75,522**. | | |
| CARE λ (`lambda_sim`) | Weight of CARE's extra "similarity" loss, which trains its small fraud scorer used for filtering. | 2 (paper value) | |
| CARE `p_init` / RL step | `p` = share of neighbours kept for each edge type. It starts at 0.5 (keep the closest 50%) and moves ±0.02 per epoch. | 0.5 / 0.02 | |
| CARE under-sampling | Each epoch trains on all fraud training nodes plus an equal number of random genuine ones, instead of using class weights. | on | Throws away most genuine nodes each epoch. |
| CARE relations | `multi` = separate edge types; `homo` = one merged graph. | multi for YelpChi and Amazon, homo for Elliptic | |

### Tuning, final runs and refit, explained
1. **Tuning:** for each model and dataset, try 20 random configurations from the grid.
   Each one trains on **train** and is scored on **validation**. Keep the configuration
   with the best validation AUPRC.
2. **Final runs:** retrain the winning configuration with 5 seeds and report test
   mean ± std.
3. **Refit (Elliptic only)**
   - **Why:** Weber et al., the paper we compare with, train on steps 1–34. Our tuning
     trains on 1–29, because 30–34 were held back as validation. Once tuning is over,
     the validation data has done its job, so we retrain on 1–34. That gives the model
     the most recent data and makes our setup match Weber's.
   - **The catch:** with 30–34 now in training, nothing is left to early-stop on or to
     pick a threshold on. So each refit run:
     - trains for exactly the **best epoch** its earlier run found. Example: GraphSAGE
       seed 0 stopped best at epoch 261, so its refit trains 261 epochs.
     - uses the **threshold** its earlier run picked on steps 30–34.
   - Test (35–49) is still untouched.
   - The refit numbers are the ones we report for Elliptic.

### How every model is trained (identical recipe; file references in brackets)
1. **Features** (`data.py`):
   - Each feature is standardised, `(x − mean) / std`, using the **training nodes' mean
     and std only**.
   - On Elliptic these statistics come from steps 1–29 and are kept unchanged for the refit.
   - Features with std ≈ 0 are left unscaled.
2. **Graph** (`data.py`):
   - Self-loops removed, edges made undirected (A→B also gives B→A), duplicates merged.
   - YelpChi and Amazon use the merged `homo` graph from the `.mat` file.
   - CARE-GNN gets the separate relation graphs, cleaned the same way.
3. **Unlabelled nodes** (Elliptic's unknowns, Amazon's first 3,305) stay in the graph and
   pass their features to neighbours. They are never in the loss or the metrics.
4. **Loss** (`engine.py`):
   - Cross-entropy with class weights `0.5/(1−π)` (genuine) and `0.5/π` (fraud), where π
     is the training fraud rate. This makes both classes count equally in total.
   - CARE-GNN instead uses its paper's recipe: each epoch, all fraud training nodes plus
     the same number of freshly drawn random genuine ones, with no class weights.
   - CARE-GNN also adds `2 × Simi loss` for each layer.
5. **Optimiser:** Adam with PyTorch defaults (β = 0.9, 0.999), the tuned learning rate and
   weight decay. There is no learning-rate schedule and no gradient clipping.
6. **One epoch:**
   - Full-batch models (everything except GATv2 on YelpChi and Amazon): one forward pass
     over the whole graph, loss on the training nodes, **one weight update**.
   - Mini-batch GATv2: the training nodes are shuffled into batches of 1,024. Each batch
     samples 15 neighbours per node at hop 1 and 10 at hop 2 (PyG `NeighborLoader`), and
     there is one update per batch.
7. **Early stopping:**
   - After every epoch the model is switched to evaluation mode (dropout off) and scores
     the validation nodes.
   - Training stops when validation AUPRC hasn't improved for **50** epochs, or at
     **500** epochs, and the best epoch's weights are restored.
   - Mini-batch GATv2 also scores validation and test through sampled neighbourhoods, so
     its evaluation is slightly random.
8. **Threshold:** sklearn `precision_recall_curve` on validation; pick the cut-off with the
   highest fraud F1 and apply it unchanged to test.
9. **Randomness:**
   - `seed` fixes Python, NumPy and PyTorch randomness.
   - GPU sparse operations are not bit-exact, so rerunning the same seed can move a score
     by about 0.01. For example, the Milestone 3 retrain of GCN gave 0.526 AUPRC vs 0.523
     in the refit.
   - The data split uses its own fixed seed (42).
10. **Tuning** (`cli.py tune`): 20 random configurations per model–dataset pair from the
   grid below.
   - Each pair's list is fixed (generated from the pair's name), so a restarted run picks
     up where it stopped.
   - The pairs are run round-robin (trial 1 for every pair, then trial 2, …).
   - All tuning runs use seed 0.
   - GATv2 only gets configurations where `hidden` divides evenly by `heads`.

   The grid:

   | Hyperparameter | Values |
   |---|---|
   | hidden | {32, 64, 128} |
   | layers | {1, 2, 3} |
   | dropout | {0, 0.2, 0.5} |
   | lr | {0.01, 0.005, 0.001} |
   | weight decay | {0, 5e-4} |
   | GATv2 heads | {2, 4} |

   The configuration with the best **validation** AUPRC wins.
11. **Final runs:** the winning configuration is retrained with **5 seeds** (0–4).
   Results are reported as mean ± std. The seed changes only initialisation and
   sampling; the data split is fixed.
12. **Hardware:**
   - MLP, GCN, GraphSAGE, GATv2: Kaggle Tesla T4. Tuning plus final seeds took 5.4 h.
   - CARE-GNN: a teammate's RTX 4070 laptop GPU, so its times are not comparable.
13. **The test set is never used** for any choice: not the configuration, the epoch or the threshold.

### How to read the "why" sections
Every explanation is tagged with how we know it:
- **[measured]** = a number from our own runs;
- **[cited]** = stated in a paper (quoted with its numbers);
- **[reasoned]** = follows from how the model computes, not separately tested;
- **[untested]** = a plausible idea we have not checked. It says what would check it.

---

## 1. Elliptic

### 1.1 What the data is
- **Nodes:** 203,769 Bitcoin transactions.
- **Edges:** 234,355 money flows (one transaction's output spent by another). We store
  them both ways, giving 468,710.
- **Labels:**

  | Label | Count | Share |
  |---|---|---|
  | Illicit (fraud) | 4,545 | 9.8% of labelled nodes |
  | Licit | 42,019 | |
  | Unknown | 157,205 | **77% of all nodes** |

- **Features:** 165 per node.
  - 93 "local" features: amount, fees, number of inputs and outputs, …
  - 72 "aggregated" features that the dataset creators **already computed from each
    node's neighbours**.
- **Time:** 49 time steps of about two weeks each.
  - **No edge crosses time steps**, so every step is its own separate graph.
  - Test-time graphs are never seen in training.
- **Very sparse:** average degree 2.3, median 2, maximum 473.
- **Neighbours of a fraud node:**
  - 60% are unlabelled.
  - Of the labelled ones, 54% are fraud.

  Compared with YelpChi and Amazon, there is **little camouflage** here.
- **Neighbours of a licit node:** 98% of the labelled ones are licit.
- **Source:** PyG `EllipticBitcoinDataset`. Time steps are read from the raw CSV.
- **Reference paper:** Weber et al. 2019.

### 1.2 How we split it (by time, like Weber)
| Part | Time steps | Labelled nodes | Fraud | Fraud rate |
|---|---|---|---|---|
| Train (tuning) | 1–29 | 26,381 | 2,871 | 10.9% |
| Validation | 30–34 | 3,513 | 591 | 16.8% |
| Test | 35–49 | 16,670 | 1,083 | **6.5%** (= AUPRC chance level) |
| Train (refit) | 1–34 | 29,894 | 3,462 | 11.6% |

**Refit.** Weber trains on all of steps 1–34. After tuning, we retrained each final run
on steps 1–34:
- **for exactly its original best epoch count**, because no validation data is left for
  early stopping;
- **with the threshold** its original run chose on steps 30–34.

**The refit numbers are the ones we report.**

**Worked example: GraphSAGE, all 5 seeds** (`results/final.jsonl` → `results/refit.jsonl`):

| Seed | Stage 1 (train 1–29): best epoch / ran | Val AUPRC | Threshold chosen on 30–34 | Stage 1 test AUPRC / F1 | Refit (train 1–34): epochs, threshold | Refit test AUPRC / F1 |
|---|---|---|---|---|---|---|
| 0 | 261 / 311 | 0.958 | 0.928 | 0.582 / 0.617 | 261, 0.928 | 0.678 / 0.659 |
| 1 | 234 / 284 | 0.949 | 0.884 | 0.578 / 0.589 | 234, 0.884 | 0.691 / 0.656 |
| 2 | 183 / 233 | 0.946 | 0.899 | 0.618 / 0.610 | 183, 0.899 | 0.688 / 0.654 |
| 3 | 349 / 399 | 0.961 | 0.914 | 0.576 / 0.580 | 349, 0.914 | 0.737 / 0.698 |
| 4 | 179 / 229 | 0.950 | 0.921 | 0.548 / 0.581 | 179, 0.921 | 0.666 / 0.621 |

What stays the same between stage 1 and the refit:
- configuration;
- seed, and so the starting weights;
- feature scaling (statistics from steps 1–29);
- number of epochs, which in full batch is the number of weight updates;
- threshold.

Only the training nodes change: 26,381 → 29,894, and fraud 2,871 → 3,462.

**What the refit assumes (not tested):**
- The best epoch count found on 1–29 is still about right with 13% more data.
- A threshold chosen for the stage-1 model still suits the refit model, which is a
  different set of weights.

If either is off, the refit numbers are slightly *pessimistic*, not inflated, because
nothing was tuned on test.

Unlabelled nodes stay in the graph, so their features flow through messages, but they
never enter the loss or the metrics.

### 1.3 Winning configurations (from 20 tuning trials each)
| Model | hidden | layers | dropout | lr | weight decay | other | Params | Val AUPRC range over 20 trials |
|---|---|---|---|---|---|---|---|---|
| MLP | 32 | 3 | 0.5 | 0.01 | 0 | | 7,490 | 0.834 – **0.920** |
| GCN | 64 | 2 | 0.5 | 0.01 | 5e-4 | | 14,914 | 0.699 – **0.915** |
| GraphSAGE | 128 | 2 | 0.5 | 0.01 | 0 | | 75,522 | 0.898 – **0.962** |
| GATv2 | 128 | 1 | 0.2 | 0.005 | 5e-4 | 2 heads | 43,010 | 0.855 – **0.949** |
| CARE-GNN | 64 | 2 | 0.2 | 0.001 | 5e-4 | one merged relation, λ = 2, RL step 0.02, start p = 0.5, under-sampling | 15,145 | 0.859 – **0.925** |

Everything trains on the full graph (no mini-batches).

Best epochs per seed (= the epoch count used in the refit):

| Model | Best epoch, seeds 0–4 |
|---|---|
| MLP | 388, 123, 133, 138, 133 |
| GCN | 248, 200, 172, 49, 171 |
| GraphSAGE | 261, 234, 183, 349, 179 |
| GATv2 | 144, 185, 223, 168, 131 |
| CARE-GNN | 480, 266, 253, 461, 345 |

CARE-GNN seeds 0 and 3 ran into the 500-epoch cap, so they may be under-trained.

### 1.4 Results (test steps 35–49, mean of 5 seeds)
**Refit (train 1–34), the reported numbers:**

| Model | AUPRC | AUROC | Fraud F1 | Macro F1 | Fraud F1 @0.5 | Macro F1 @0.5 | Threshold (mean) |
|---|---|---|---|---|---|---|---|
| MLP | 0.606 ± 0.024 | 0.904 | 0.632 ± 0.026 | 0.805 | 0.438 | 0.684 | 0.90 |
| GCN | 0.523 ± 0.058 | 0.880 | 0.468 ± 0.060 | 0.720 | 0.451 | 0.698 | 0.88 |
| **GraphSAGE** | **0.692 ± 0.024** | **0.921** | **0.657 ± 0.024** | **0.820** | 0.605 | 0.787 | 0.91 |
| GATv2 | 0.674 ± 0.017 | 0.905 | 0.638 ± 0.022 | 0.809 | 0.582 | 0.774 | 0.87 |
| CARE-GNN | 0.539 ± 0.069 | 0.878 | 0.517 ± 0.067 | 0.745 | 0.501 | 0.730 | 0.88 |

**Before the refit (train 1–29), for comparison:**

| Model | Val AUPRC | Test AUPRC | Test AUROC | Fraud F1 | Macro F1 |
|---|---|---|---|---|---|
| MLP | 0.895 | 0.488 | 0.876 | 0.549 | 0.759 |
| GCN | 0.904 | 0.471 | 0.868 | 0.455 | 0.713 |
| GraphSAGE | 0.953 | 0.581 | 0.888 | 0.596 | 0.786 |
| GATv2 | 0.948 | 0.590 | 0.881 | 0.571 | 0.772 |
| CARE-GNN | 0.901 | 0.409 | 0.855 | 0.447 | 0.706 |

**Precision, recall and confusion matrix (refit, at each run's threshold, mean of 5 seeds).**
These come from the test predictions saved by the Milestone 3 retrain
(`results/analysis/preds/`). That retrain matches the refit to within about 0.01 F1, so
F1 here differs slightly from the table above.

| Model | Precision | Recall | Fraud F1 | True fraud caught (TP) | Fraud missed (FN) | False alarms (FP) | Licit correctly passed (TN) |
|---|---|---|---|---|---|---|---|
| MLP | 0.768 | 0.539 | 0.632 | 584 | 499 | 185 | 15,402 |
| GCN | 0.736 | **0.341** | 0.457 | 369 | **714** | 149 | 15,438 |
| GraphSAGE | **0.909** | 0.508 | 0.651 | 550 | 533 | **56** | 15,531 |
| GATv2 | 0.825 | 0.531 | 0.643 | 575 | 508 | 129 | 15,458 |
| CARE-GNN | 0.713 | 0.399 | 0.511 | 432 | 651 | 183 | 15,404 |

On steps 35–42 only (before the shutdown), GraphSAGE has precision 0.925, recall 0.600
and AUPRC 0.800.

**Fraud F1 per test time step (refit):**

| Step | 35 | 36 | 37 | 38 | 39 | 40 | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Fraud nodes | 182 | 33 | 40 | 111 | 81 | 112 | 116 | 239 | 24 | 24 | 5 | 2 | 22 | 36 | 56 |
| MLP | .91 | .59 | .61 | .70 | .55 | .60 | .52 | .79 | .00 | .08 | .00 | .00 | .00 | .06 | .04 |
| GCN | .80 | .24 | .42 | .30 | .37 | .29 | .36 | .68 | .00 | .01 | .00 | .00 | .00 | .03 | .00 |
| GraphSAGE | .91 | .65 | .55 | .66 | .59 | .57 | .64 | .81 | .00 | .05 | .00 | .00 | .00 | .02 | .03 |
| GATv2 | .90 | .52 | .63 | .71 | .53 | .64 | .53 | .79 | .00 | .06 | .00 | .07 | .00 | .03 | .01 |
| CARE-GNN | .82 | .28 | .46 | .53 | .39 | .44 | .38 | .70 | .00 | .01 | .00 | .08 | .00 | .00 | .01 |

**Efficiency (refit runs):**

| Model | s/epoch | Total train (s) | Test inference (s) | Params | Peak GPU (MB) | GPU |
|---|---|---|---|---|---|---|
| MLP | 0.057 | 10.5 | 0.003 | 7,490 | 478 | T4 |
| GCN | 0.069 | 11.6 | 0.006 | 14,914 | 590 | T4 |
| GraphSAGE | 0.108 | 26.0 | 0.033 | 75,522 | 1,064 | T4 |
| GATv2 | 0.130 | 22.2 | 0.034 | 43,010 | 2,286 | T4 |
| CARE-GNN | 0.048 | 17.4 | 0.023 | 15,145 | 577 | RTX 4070 (not comparable) |

**CARE-GNN extras:**
- **Learned keep-share `p` at the end, as (layer 1, layer 2), per refit seed:**
  (0.10, 0.04), (0.50, 0.46), (0.10, 0.40), (0.50, 0.08), (0.38, 0.50).
  This is **very unstable** across seeds.
- **Ablation** (train 1–29 protocol, test AUPRC, 5 seeds each):

  | Variant | Test AUPRC |
  |---|---|
  | Normal CARE-GNN | 0.409 ± 0.054 |
  | Keep all neighbours, no RL | 0.423 ± 0.048 |
  | Keep the closest 50%, no RL | 0.390 ± 0.023 |
  | Split edges into money-in and money-out relations | **0.476 ± 0.025** |
  | Class weights instead of under-sampling | 0.441 ± 0.041 |

### 1.5 Why the models behaved this way (tagged; see "How to read the why sections")

Two Milestone 3 measurements are used as evidence below. Both use the trained refit
models and change only what they see **at test time**:
- **"Edges removed":** every edge deleted, so each node sees only itself.
- **"Neighbour-label groups":** test fraud nodes grouped by the labels of their labelled
  neighbours. "All labelled neighbours licit" is natural camouflage.

Group numbers are for steps 35–42, to keep the post-shutdown collapse out.

#### A. Things that affect every model

**1. The collapse after step 43 is a change in the data, not a weakness of one model.**
- [measured] Every model, including the MLP that never sees the graph, has fraud F1 ≤
  0.08 on steps 43–49, against 0.43–0.67 on 35–42.
- [cited] Weber: after the dark market closes at step 43, "this event causes all methods
  to perform poorly". Even a random forest retrained after every test step can't recover.
- [measured] Fraud also becomes rare: 24, 24, 5, 2, 22, 36, 56 fraud nodes per step,
  against 33–239 before.

**2. Validation looks much better than test.**
- [measured] Before the refit, validation AUPRC was 0.90–0.95 but test was 0.41–0.59.
- [measured] Part of this is arithmetic. Chance-level AUPRC equals the fraud rate, which is
  16.8% on validation vs 6.5% on test. The same ranking quality gives a higher AUPRC
  where fraud is more common.
- [measured] Part is the step-43 collapse: on steps 35–42 alone, test AUPRC is
  0.64–0.80.
- [measured] **Consequence:** validation is a noisy guide to test here. Among MLP tuning
  trials, the best on validation (0.920) scored 0.540 on test. A trial with validation
  0.910 scored 0.578, and one with 0.882 scored 0.580. "Best configuration" on Elliptic is
  partly luck.

**3. The refit helps every model.**
- [measured] GraphSAGE 0.581 → 0.692, MLP 0.488 → 0.606, GATv2 0.590 → 0.674, GCN
  0.471 → 0.523, CARE-GNN 0.409 → 0.539.
- [reasoned] It adds 13% more labelled nodes (26,381 → 29,894) and 21% more fraud
  (2,871 → 3,462), all from the most recent steps, closest in time to the test.
- [untested] We can't say whether "more data" or "more recent data" matters more. Training
  on 1–29 plus a random 5 steps from earlier would separate them.

**4. The thresholds are about 0.85–0.93, not 0.5.**
- [reasoned] The class weights (4.59 vs 0.56, about 8:1) make the loss behave as if fraud
  were 50% of the data instead of about 11%. The model's probabilities are therefore
  inflated, and the best F1 cut-off moves up.
- [measured] Choosing the threshold on validation matters: MLP fraud F1 is 0.438 at 0.5
  and 0.632 at its chosen threshold.

**5. The MLP is already strong without a graph.**
- [measured] MLP 0.606 AUPRC, about 9× chance.
- [cited] Weber: the 72 aggregated features summarise each transaction's one-hop
  neighbours (computed by the dataset creators). In Weber, a random forest drops from
  0.788 F1 with all features to 0.694 with local features only. Their MLP barely
  changes (0.653 vs 0.649), so the evidence is clear for the forest and weak for the MLP.

  So part of the "graph" information is already inside the MLP's input.
- [measured, see 1.5-B6] At test time, GraphSAGE gains almost nothing from neighbours.
  That fits the graph having little to add beyond those features.

#### B. Each model vs the others

**6. GraphSAGE is best overall, and it wins on precision.**
- [measured] Recall is similar to the MLP's (0.508 vs 0.539). Precision is much higher:
  0.909 vs 0.768, with **56 false alarms vs 185**. It has the lowest false-alarm rate in
  every neighbour-label group.
- [measured] It is not one lucky configuration. All 20 GraphSAGE tuning trials reach
  validation AUPRC ≥ 0.898 (median 0.940). The MLP's 20 trials have median 0.882.
- [measured] It is not just model size. MLP trials at 128 wide reach only 0.840–0.920.
- [measured, important] Removing **all** edges at test time barely changes GraphSAGE:
  0.692 → 0.686 on 35–49, and 0.800 → 0.813 on 35–42. On clean Elliptic, GraphSAGE's test
  predictions **barely use the neighbours**. Its `W_self` path does nearly all the work.
- [untested] So where does its lead over the MLP come from? One idea: training *with*
  neighbours shaped `W_self` into a better feature detector, for example because the
  neighbour term acts as a regulariser. Training GraphSAGE with no edges (and an MLP
  with GraphSAGE's exact configuration) on Kaggle would test this. Until then this is an
  open question, and we should say so in the presentation.

**7. GATv2 is second, and it does use the graph.**
- [measured] Removing all edges lowers GATv2 from 0.677 to 0.636. It is the only model
  that clearly loses from losing its edges.
- [measured] On naturally camouflaged fraud (all labelled neighbours licit, 236 fraud
  nodes), GATv2 keeps recall at 0.68, close to the MLP's 0.71. GraphSAGE gets 0.52 and
  GCN 0.21.
- [reasoned] Attention can give the node itself most of the weight (`α_ii`), so licit
  neighbours don't drown it out.
- [measured, Milestone 3] When we add 20 fake edges from each test fraud node to random
  licit nodes, GATv2 falls to 0.123 AUPRC. Its attention did not learn to reject
  arbitrary licit neighbours, only the ones it saw in training.

**8. GCN is worst, below the MLP, because the graph actively hurts it.**
- [measured] With **all edges removed at test time, GCN improves from 0.526 to 0.663**,
  which is better than the MLP's 0.606.
- [measured] The improvement is steady as edges are removed:

  | Edges removed | 0% | 30% | 50% | 70% | 100% |
  |---|---|---|---|---|---|
  | GCN AUPRC | 0.526 | 0.555 | 0.577 | 0.610 | 0.663 |

  On this data, GCN's neighbour mixing is a net loss.
- [measured] It loses on **recall, not precision**: recall 0.341 vs MLP 0.539, precision
  0.736 vs 0.768. GCN *misses* fraud; it doesn't raise more false alarms.
- [measured] The missed fraud is the camouflaged fraud. When all labelled neighbours are
  licit, GCN recall is **0.21 vs the MLP's 0.71**.
- [reasoned] This follows from the formula. A node's own features get weight
  `1/(d+1)` and go through the **same `W`** as its neighbours, so GCN can't keep its own
  signal apart. A fraud node with two licit neighbours keeps only 1/3 of itself.
- [measured, caveat] The degree breakdown doesn't follow a clean "worse with more
  neighbours" line:

  | Degree | GCN recall | MLP recall |
  |---|---|---|
  | 1 | 0.38 | 0.64 |
  | 2 | 0.50 | 0.73 |
  | 3–4 | 0.26 | 0.17 |
  | 5+ | 0.01 | 0.15 |

  The 3–4 and 5+ groups have only 40 and 17 fraud nodes, so they are noisy. The
  neighbour-label evidence is the stronger argument.

**9. CARE-GNN is second worst on clean data, but the most robust to fake edges.**
- [measured] Like GCN, it gets *better* without edges: 0.536 → 0.654.
- [reasoned] Its layer adds `h_i + p·mean(neighbours)` before one shared `W`, which is
  the same "no separate self weight" problem as GCN.
- [reasoned] Its distinctive strength, choosing between edge types, has nothing to work
  with here: Elliptic gives it a single merged relation.
- [measured] The ablation (train 1–29 protocol):

  | Change | AUPRC |
  |---|---|
  | Normal | 0.409 |
  | Splitting edges into money-in and money-out relations | **0.476** (+0.067) |
  | Class weights instead of under-sampling | 0.441 (+0.032) |
  | Turning the filter off | 0.423 (+0.014, i.e. the filter itself doesn't help on clean Elliptic) |
- [measured] It is unstable. The learned keep-share `p` ends anywhere between 0.04 and
  0.50 depending on the seed, and it has the largest seed-to-seed spread (± 0.069).
- [reasoned] Under-sampling trains on only 2,871 + 2,871 of 26,381 nodes per epoch, and
  a different licit subset each time. That adds noise. The class-weights ablation (+0.032)
  agrees.
- [measured, Milestone 3] With 20 fake licit edges added per fraud node, CARE-GNN still
  scores 0.451 AUPRC and keeps recall at about 0.42. GraphSAGE falls to 0.374, GATv2 to
  0.123 and GCN to 0.076. **Its filter does exactly what it was designed for: it drops
  injected camouflage edges.** It's just that clean Elliptic has little such camouflage.
- [untested] Two of its five tuning-run seeds ran into the 500-epoch cap (best epochs 480
  and 461). It may gain a little from a higher cap.

### 1.6 Compared with Weber et al. 2019 (same train 1–34 / test 35–49)

Weber's numbers are from their Table 1. Our precision and recall come from the saved
test predictions.

| Model | Precision | Recall | Illicit F1 | Source |
|---|---|---|---|---|
| Random forest (all features) | 0.956 | 0.670 | **0.788** | Weber |
| Random forest (local features only) | 0.803 | 0.611 | 0.694 | Weber |
| Skip-GCN | 0.812 | 0.623 | 0.705 | Weber |
| MLP (all features) | 0.694 | 0.617 | 0.653 | Weber |
| GCN | 0.812 | 0.512 | 0.628 | Weber |
| GraphSAGE | 0.909 | 0.508 | 0.651 (reported 0.657) | ours |
| GATv2 | 0.825 | 0.531 | 0.643 (reported 0.638) | ours |
| MLP | 0.768 | 0.539 | 0.632 | ours |
| CARE-GNN | 0.713 | 0.399 | 0.511 (reported 0.517) | ours |
| GCN | 0.736 | 0.341 | 0.457 (reported 0.468) | ours |

**How their setup differs from ours** (from the paper's text):

| | Weber | Ours |
|---|---|---|
| Features | 166 (includes the time step) | 165 (time step left out), standardised |
| MLP | 1 hidden layer of 50, 200 epochs, Adam lr 0.001 | tuned: 3 × 32, early stopping, lr 0.01 |
| GCN | 2 layers, 100 dims, **1,000 epochs**, Adam lr 0.001, loss weights **0.3 / 0.7** (fraud about 2.3× licit) | 2 × 64, early-stopped (about 50–250 epochs), lr 0.01, fraud about **8×** licit |
| Random forest | 50 trees, max_features 50 (scikit-learn) | not run |
| Threshold | not stated (presumably 0.5 / argmax) | chosen on validation |
| Graph direction, feature scaling | not stated | undirected, standardised |

**What we can say with logic, not guesses:**
- **On Elliptic we do not beat the best published results.** Our best GNN (GraphSAGE
  0.657) is level with Weber's MLP (0.653) and below Skip-GCN (0.705) and the random
  forest (0.788).
- [cited + measured] In both papers, plain GCN is below the MLP: Weber 0.628 < 0.653, ours
  0.468 < 0.632. Our edge-removal result explains why on our side: neighbour mixing hurts.
- [reasoned] Skip-GCN feeds the raw features to the output past the GCN layer. It is the
  same "keep the node's own signal separate" idea that makes our GraphSAGE work. Both
  papers point the same way.
- [measured vs cited] Our GraphSAGE has **higher precision than every Weber model except
  the random forest** (0.909 vs ≤ 0.812), but lower recall (0.508 vs 0.62–0.67). The
  random forest beats us on both.
- [untested] **Why our GCN is 0.16 F1 below Weber's GCN.** Their recall is 0.512, ours
  0.341. The setups differ in four concrete ways, each testable with one Kaggle run:
  - class-weight ratio (8:1 vs 2.3:1);
  - training length (early stopping vs 1,000 epochs at lr 0.001);
  - feature standardisation;
  - directed vs undirected edges.

  We have not run any of these, so we can't say which one matters.
- [untested] **Why the random forest wins.** The common explanation is that trees handle
  hand-crafted, unevenly scaled features well. We didn't run a forest, so for us this is
  Weber's result, not our finding.

### 1.7 Caveats and open items
- The GCN gap to Weber is not explained (see the four candidates above).
- Why GraphSAGE beats the MLP even though it barely uses neighbours at test time is not
  explained. The test is described in 1.5-B6.
- CARE-GNN ran on different hardware, so its timings can't be compared. Two of its
  tuning-run seeds hit the 500-epoch cap.
- The refit has no validation, so it reuses the epoch count and threshold from the
  steps 1–29 runs.
- Training runs don't save per-node predictions. The Milestone 3 analysis retrains the
  refit runs and saves them (`results/analysis/preds/`). Precision, recall and the
  confusion matrix above come from those.

---

## 2. YelpChi

### 2.1 What the data is
- **Nodes:** 45,954 Yelp reviews of hotels and restaurants in Chicago. **Every node is
  labelled.**
  - 6,677 are spam (fraud), **14.5%**.
  - 39,277 are genuine ("recommended" by Yelp's filter).
- **Features:** 32 hand-crafted features per review, from the review text and behaviour
  statistics.
- **Three relations (edge types)** between reviews:

  | Relation | Meaning | Undirected edges | Avg neighbours | Fraud node's neighbours that are fraud | Genuine node's neighbours that are genuine |
  |---|---|---|---|---|---|
  | R-U-R | same user | 49,315 | 2.1 | **0.91** | 1.00 |
  | R-T-R | same product, same month | 573,616 | 25.0 | **0.18** | 0.86 |
  | R-S-R | same product, same star rating | 3,402,743 | 148.1 | **0.19** | 0.87 |
  | Merged ("homo") | any of the three | 3,846,979 | 167.4 | **0.18** | 0.87 |

  The edge counts match the CARE-GNN paper's Table 2.
- **Camouflage is heavy:**
  - 94.5% of fraud reviews have mostly genuine neighbours in the merged graph, and 82.5%
    have fewer than 25% fraud neighbours.
  - 99.5% of genuine reviews have mostly genuine neighbours.
- **The one honest relation (R-U-R) barely reaches fraud.**
  - Only **18%** of fraud reviews have any same-user neighbour, against 58% of genuine
    reviews. When it exists, it's 91% fraud.
  - R-U-R is only **1.3%** of the merged edges; R-S-R is 88.5%. **In the merged graph the
    informative relation is drowned** by the camouflaged ones.
- **Dense:** about 167 neighbours per review (median 168, max 501).
- **Source:** DGL `FraudYelp.zip` (`.mat` file: `homo`, `net_rur`, `net_rtr`, `net_rsr`,
  `features`, `label`).
- **Reference papers:** CARE-GNN (Dou et al. 2020), BWGNN (Tang et al. 2022), GADBench
  (Tang et al. 2023).

### 2.2 How we split it (random, stratified by label)
| Part | Nodes | Fraud | Fraud rate (= random AUPRC) |
|---|---|---|---|
| Train | 18,382 (40%) | 2,671 | 14.5% |
| Validation | 9,190 (20%) | 1,335 | 14.5% |
| Test | 18,382 (40%) | 2,671 | **14.5%** |

- Split seed 42, the same for every model.
- Unlike Elliptic there is no time order, so **validation and test come from the same
  distribution**. [measured] Validation AUPRC ≈ test AUPRC in every tuning trial (best
  GraphSAGE: 0.720 val, 0.717 test). So here validation is a reliable guide.
- No refit: the train/val/test proportions already match BWGNN (40% / 20% / 40%) and the
  CARE paper's 40% training ratio.
- Class weights: π = 0.145, so fraud 3.44 vs genuine 0.58 (about 5.9:1).

### 2.3 Winning configurations (20 tuning trials each)
| Model | hidden | layers | dropout | lr | weight decay | other | Params | Val AUPRC over 20 trials (min – median – max) |
|---|---|---|---|---|---|---|---|---|
| MLP | 128 | 3 | 0.2 | 0.01 | 0 | | 37,506 | 0.465 – 0.503 – **0.598** |
| GCN | 128 | 3 | 0.2 | 0.01 | 0 | | 37,506 | 0.259 – 0.280 – **0.329** |
| GraphSAGE | 128 | 3 | 0.2 | 0.001 | 5e-4 | | 74,370 | 0.562 – 0.633 – **0.720** |
| GATv2 | 128 | 2 | 0.2 | 0.001 | 5e-4 | 4 heads, mini-batch 1,024, fanout 15/10 | 42,242 | 0.256 – 0.612 – **0.661** |
| CARE-GNN | 128 | 3 | 0.2 | 0.001 | 0 | 3 relations, λ = 2, RL, under-sampling | 37,797 | 0.326 – 0.621 – **0.683** |

- Every winner uses 128 hidden (the grid maximum) and dropout 0.2. Every winner except
  GATv2 uses 3 layers (also the maximum).
- GCN and the MLP have identical parameter counts: GCNConv has the same weights as a
  linear layer.
- GATv2 is the only mini-batched model. It sees **15 sampled neighbours at hop 1 out of
  about 167** (about 9%).

**Best epochs per seed (seeds 0–4) and epochs run:**

| Model | Best epoch | Ran |
|---|---|---|
| MLP | 187, 204, 268, 397, 263 | +50 each |
| GCN | 371, 233, 284, 268, 351 | +50 each |
| GraphSAGE | 469, 497, 499, **500, 499** | **all 5 hit the 500 cap** |
| GATv2 | 425, 283, 455, 379, 327 | one seed hit the cap |
| CARE-GNN | 331, 489, 491, 483, 476 | 4 of 5 hit the cap |

- GraphSAGE and CARE-GNN were **still improving when stopped**. Their numbers are
  slightly under-trained.
- [measured] How much it matters: a GraphSAGE configuration with a 10× higher lr (0.01)
  converged by epoch 325 and reached 0.712 validation vs 0.720. The cost of the cap looks
  small (≤ 0.01), but it's not zero.

### 2.4 Results (test, mean of 5 seeds)
| Model | AUPRC | AUROC | Fraud F1 | Macro F1 | Fraud F1 @0.5 | Macro F1 @0.5 | Thresholds (5 seeds) |
|---|---|---|---|---|---|---|---|
| MLP | 0.602 ± 0.004 | 0.868 ± 0.002 | 0.562 ± 0.003 | 0.743 | 0.513 | 0.685 | 0.69–0.73 |
| GCN | 0.318 ± 0.006 | 0.709 ± 0.011 | 0.355 ± 0.008 | 0.587 | 0.353 | 0.559 | 0.52–0.59 |
| **GraphSAGE** | **0.720 ± 0.002** | 0.911 ± 0.001 | **0.650 ± 0.003** | **0.795** | 0.612 | 0.760 | 0.59–0.76 |
| GATv2 | 0.654 ± 0.007 | 0.887 ± 0.003 | 0.596 ± 0.005 | 0.761 | 0.548 | 0.713 | 0.62–0.69 |
| CARE-GNN | 0.693 ± 0.010 | **0.916 ± 0.002** | 0.642 ± 0.005 | 0.788 | 0.591 | 0.742 | 0.72–0.79 |

- Lift over random (AUPRC ÷ 0.145):

  | MLP | GCN | GraphSAGE | GATv2 | CARE-GNN |
  |---|---|---|---|---|
  | 4.2× | **2.2×** | 5.0× | 4.5× | 4.8× |

- Seed-to-seed spread is tiny (± 0.002–0.010), much smaller than on Elliptic. The ranking
  is stable.
- **Not available:** precision, recall and confusion matrices. YelpChi predictions were
  not saved; only Elliptic's were, in Milestone 3.

**Efficiency:**

| Model | s/epoch | Total train (s) | Test inference (s) | Params | Peak GPU (MB) | GPU |
|---|---|---|---|---|---|---|
| MLP | 0.007 | 2.3 | 0.002 | 37,506 | 322 | T4 |
| GCN | 0.135 | 47.6 | 0.024 | 37,506 | 1,161 | T4 |
| GraphSAGE | 0.100 | 50.1 | 0.023 | 74,370 | 744 | T4 |
| GATv2 | **1.261** | 533.2 | 0.804 | 42,242 | 916 | T4 (mini-batch: many updates per epoch) |
| CARE-GNN | 0.118 | 56.0 | 0.072 | 37,797 | 808 | RTX 4070 (not comparable) |

**CARE-GNN extras:**
- **Learned keep-share `p`** for (R-U-R, R-T-R, R-S-R), per layer:
  - **Layer 1: 0.5 / 0.5 / 0.5 in all 5 seeds.** The RL froze at epoch 11 every time, so
    layer 1 is effectively "keep the closest 50%".
  - Layer 2: 0.30–0.50.
  - Layer 3: R-T-R and R-S-R at 0.28–0.32; R-U-R 0.26–0.50. R-U-R is kept higher than
    R-T-R in 3 of 5 seeds, so "RL trusts the honest relation more" is only weakly
    supported.
- **Filter check** (seed 0, test nodes; share of a fraud node's neighbours that are also
  fraud):

  | Relation | All neighbours | Kept, layer 1 | Kept, layer 2 | Kept, layer 3 |
  |---|---|---|---|---|
  | R-T-R | 0.177 | 0.220 | 0.270 | **0.379** |
  | R-S-R | 0.187 | 0.227 | 0.280 | **0.387** |
  | R-U-R | 0.907 | | | 0.925 |

  For genuine nodes, R-T-R goes 0.859 → 0.922 at layer 3.
- **Ablation** (test AUPRC, 5 seeds):

  | Variant | AUPRC | AUROC |
  |---|---|---|
  | **CARE-GNN** | 0.693 ± 0.010 | 0.916 |
  | Keep all neighbours, no RL ("Fixed-All") | **0.577** ± 0.007 | 0.875 |
  | Keep closest 50%, no RL ("Fixed-Half") | 0.679 ± 0.004 | 0.914 |
  | Merged graph as one relation | 0.638 ± 0.004 | 0.880 |
  | Class weights instead of under-sampling | **0.705** ± 0.009 | 0.919 |

### 2.5 Why the models behaved this way

#### A. One training-free measurement that explains a lot
We asked how well **a single feature** separates fraud from genuine on the test nodes
(single-feature AUROC; 0.5 = useless). We computed it on the node's own features and
after the averaging that each model does. Nothing is trained here.

| Features used | Best single feature | Mean of top 5 | Mean of all 32 |
|---|---|---|---|
| Own features (what the MLP and GraphSAGE's `W_self` see) | **0.671** | 0.612 | 0.541 |
| GCN mix, 1 hop (`Â X`) | 0.562 | 0.547 | 0.520 |
| Mean of merged-graph neighbours | 0.548 | 0.539 | 0.517 |
| Mean of R-T-R neighbours | 0.523 | 0.519 | 0.509 |
| Mean of R-S-R neighbours | 0.545 | 0.536 | 0.516 |
| Mean of R-U-R neighbours | **0.687** | 0.653 | 0.545 |

- [measured] **Averaging over the merged graph destroys most of the fraud signal.** The
  best feature drops from 0.671 to about 0.55.
- [measured] The R-U-R average keeps it, even slightly improves it.
  - Caveat: 82% of fraud reviews have **no** R-U-R neighbour, so their R-U-R average is
    all zeros. "Has no same-user reviews" is itself a fraud signal.

#### B. Each model vs the others

**1. GCN fails badly: 2.2× random, and far below the MLP.**
- [measured] **Every one of GCN's 20 configurations (validation 0.26–0.33) is below every
  one of the MLP's 20 (0.47–0.60).** It isn't a tuning problem; it's the architecture.
- [reasoned] With about 168 neighbours, GCN gives a node's own features weight
  `1/(d+1) ≈ 1/169 ≈ 0.6%`. About 81% of the remaining mix comes from genuine neighbours.
  A fraud review's vector becomes roughly the average of a mostly-genuine neighbourhood,
  nearly the same as a genuine review's.
- [measured] Section A shows exactly that: after GCN's mixing the best feature is only
  0.562.
- [measured] Even 1-layer GCN is bad (validation 0.26–0.27). One hop of mixing already
  destroys the signal; it's not over-smoothing from depth.

**2. GraphSAGE is best (0.720).**
- [reasoned] `W_self h_i` passes the node's own features through untouched, and Section A
  shows those are the informative ones. The neighbour mean enters through a separate
  `W_nbr`, which the model can down-weight.
- [measured] It's not luck: **its worst configuration (0.562) is close to the MLP's best
  (0.598)**, and its median (0.633) beats the MLP's best.
- [untested] We have no edge-removal test for YelpChi (Milestone 3 was Elliptic only),
  so we can't say how much of GraphSAGE's lead over the MLP comes from reading neighbours
  at test time. On Elliptic the answer was "almost none". Here we don't know.
- [measured] It was still improving at the 500-epoch cap. See 2.3: the likely cost is
  ≤ 0.01.

**3. CARE-GNN is second on AUPRC (0.693), with the best AUROC (0.916).**
- [measured] **The filter is what makes it work.** With all neighbours kept it scores
  0.577, *below the MLP*. With the filter it scores 0.693.
- [reasoned] CARE has no separate self weight. It adds `h_i + Σ p_r · mean(kept)` before
  one `W`, so without filtering it suffers GCN-style dilution. The filter removes the
  diluting neighbours: the fraud share among kept R-T-R/R-S-R neighbours rises from about
  0.18 to about 0.38 by layer 3.
- [measured] **Separate relations help.** Merging them into one costs 0.055 (0.693 →
  0.638). That fits Section A: R-U-R is informative but only 1.3% of the merged edges.
- [measured] **The RL adds only a little.** Fixed-Half without RL scores 0.679, against
  0.693 with RL (+0.014). In layer 1 the RL never moved `p` from 0.5 at all.
- [measured] Class weights instead of under-sampling: 0.705 (+0.012). Under-sampling is
  not what holds it back.
- [reasoned] Why it's below GraphSAGE: GraphSAGE avoids dilution by keeping the node's
  own features separate. CARE avoids it by deleting neighbours, but still mixes the node
  with what's left (60% of which is still genuine). On this data, keeping self separate
  works better.
- [untested] Combining the two (CARE's filter with a separate self weight) is the
  obvious next experiment.
- [untested] Its AUROC is the highest but its AUPRC isn't. AUROC rewards ranking the many
  easy genuine reviews low, AUPRC rewards a clean top of the list. CARE seems slightly
  better at the first and GraphSAGE at the second. We don't have predictions to look
  deeper.

**4. GATv2 is in the middle (0.654).**
- [measured] It beats the MLP (+0.052) but trails GraphSAGE (−0.066).
- [reasoned] Attention can put weight on the node itself, so it avoids GCN's collapse.
- [untested] Two candidate reasons it trails GraphSAGE:
  - It sees only 15 sampled neighbours per node at hop 1 (out of about 167), while
    GraphSAGE sees all of them.
  - Attention scores are computed from features, and Section A shows neighbour features
    carry little signal here.

  Running GraphSAGE with the same 15/10 sampling would separate the two.
- [measured] It is the slowest by far: 1.26 s/epoch, against 0.10 for GraphSAGE.

**5. The MLP (0.602) shows what the features alone can do.** That's 4.2× random. Every
model except GCN improves on it.

### 2.6 Compared with published results

**(a) BWGNN paper (Tang et al., ICML 2022), Table 2, YelpChi 40% training.**
- Their setup: the remaining data is split 1:2 into validation and test. **These are the
  same 40/20/40 proportions as ours**, but a different random draw.
- Training: 100 epochs, Adam lr 0.01, hidden 64, weighted cross-entropy.
- Model kept: the one with the best validation macro-F1. Threshold searched on
  validation in steps of 0.05. DGL implementations, 10 runs.
- AUROC and macro-F1 (%):

  | Model | Their AUROC | Our AUROC | Their macro-F1 | Our macro-F1 |
  |---|---|---|---|---|
  | MLP | 66.5 | **86.8** | 57.6 | **74.3** |
  | GCN | 56.5 | 70.9 | 54.3 | 58.7 |
  | GAT (theirs) / GATv2 (ours) | 57.2 | 88.7 | 54.6 | 76.1 |
  | GraphSAGE | 78.3 | **91.1** | 65.5 | **79.5** |
  | CARE-GNN | 76.2 | **91.6** | 63.3 | **78.8** |
  | BWGNN (homo) | 84.0 | – | 71.0 | – |
  | BWGNN (hetero), their best | **90.5** | – | **77.0** | – |

**(b) CARE-GNN paper (Dou et al., CIKM 2020), Table 3, 40% training.**
- Their setup:
  - the rest of the data is the test set;
  - every model gets the same settings: 1 layer, 64 dims, lr 0.01, weight decay 1e-3,
    batch 1,024, under-sampling;
  - "best testing results after thirty epochs".
- AUROC: GCN 52.5, GAT 56.2, GraphSAGE 54.0, **CARE-GNN 75.7**.
- Ours: GCN 70.9, GATv2 88.7, GraphSAGE 91.1, CARE-GNN 91.6.

**(c) GADBench (Tang et al., NeurIPS 2023).** Their YelpChi split uses **70% training**
(their Table 3), so it is *not* our split.

| Result | Their number | Ours (40% train) |
|---|---|---|
| Tuned AUPRC (Table 4): MLP / GCN / GraphSAGE / GAT | 47.7 / 20.9 / 46.6 / 43.6 | 60.2 / 31.8 / 72.0 / 65.4 (GATv2) |
| Tuned AUPRC: BWGNN | 61.5 | – |
| Tuned AUPRC: XGBoost, **no graph** | **84.0** | – |
| Tuned AUPRC: RF+graph / XGBoost+graph | 83.9 / **91.1** | – |
| Relation-aware models (Table 5, AUROC / AUPRC): CARE-GNN | **95.2 / 81.1** | 91.6 / 69.3 |
| Relation-aware models (Table 5, AUROC / AUPRC): XGBoost+graph | 96.2 / 87.0 | – |

Their GNN search space: hidden ∈ {16, 32, 64}, **100 epochs fixed**, lr 10^U(−3, −1),
model kept by best validation AUPRC.

**What follows by logic:**
- **We beat every GNN number in the BWGNN and CARE papers at the same 40% training ratio,
  except BWGNN (hetero), which ties our GraphSAGE on AUROC (90.5 vs 91.1) and loses on
  macro-F1 (77.0 vs 79.5).**
- **[reasoned] The gap is in the setup, not the GNN designs.** Our **no-graph MLP (86.8
  AUROC) beats their BWGNN (homo) (84.0)**, the method that paper proposes. An MLP can't
  win through graph design, so the difference has to come from features, preprocessing
  or training.
- [measured] Even our *worst* MLP configuration has AUROC 0.819, 15 points above their
  MLP (66.5).
- **Concrete differences we can point to:**
  - [measured, CARE only] **Feature preprocessing.** Rerunning CARE-GNN with the paper's
    exact settings:

    | Setup | AUROC | AUPRC |
    |---|---|---|
    | Row-normalised features, 31 epochs (closest to the paper) | 80.6 ± 0.4 | 0.407 |
    | Standardised features, 31 epochs | 85.0 ± 0.4 | 0.535 |
    | Standardised, early stopping (up to 500 epochs) | 87.9 ± 0.2 | 0.602 |
    | Fully tuned (main result) | 91.6 | 0.693 |

    Standardising is worth **+4.4 AUROC** by itself.
  - [measured] **Training length.** Our best models peaked at epochs 300–500. BWGNN and
    GADBench train 100 epochs, and the CARE paper about 30.
  - [measured] **Width.** Every winner uses hidden 128. That's outside GADBench's range
    (≤ 64) and above BWGNN's 64. Among our GraphSAGE trials, hidden 32 never exceeded
    0.661 validation.
  - [untested] Whether BWGNN and GADBench standardise features: neither paper says.
- [reasoned] **The remaining 4.9-point gap** between the paper's 75.7 and our closest
  reproduction (80.6) is unexplained. Candidates:
  - their mini-batches vs our full batch;
  - a different random split;
  - the reference code adding self-loops to relations.
- **Where we lose:**
  - [cited] **Tree models win here too.** GADBench's XGBoost with **no graph at all**
    gets 84.0 AUPRC, and XGBoost+graph 91.1. That's far above every GNN in any paper,
    ours included.
  - The training sets differ (70% vs 40%), so the numbers aren't directly comparable,
    but the gap (91.1 vs 72.0) is too large to be only that.
  - [cited] GADBench's CARE-GNN reaches 81.1 AUPRC with 70% training, against our 69.3
    with 40%. It's above ours, but again with 75% more labelled training data. We can't
    say how much of the gap is data.
  - [untested] Why GADBench's GraphSAGE (46.6) is far below ours (72.0) despite more
    training data. Candidates: 100 fixed epochs, hidden ≤ 64, their search space and
    preprocessing.

### 2.7 Caveats and open items
- GraphSAGE (all 5 seeds) and CARE-GNN (4 of 5) hit the 500-epoch cap, so they are
  slightly under-trained (likely ≤ 0.01).
- No saved YelpChi predictions, so no precision, recall or confusion matrix.
- No YelpChi edge-removal test, so GraphSAGE's dependence on neighbours here is unknown.
- One GATv2 configuration (h128, 3 layers, 2 heads, lr 0.005) collapsed to 0.256
  validation. Probably unstable training; not investigated.
- The comparisons with published results use the same split *proportions* but different
  random draws. GADBench uses a different training ratio altogether.

## 3. Amazon
*(to come)*
