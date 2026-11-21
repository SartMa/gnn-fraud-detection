# Study guide: the project, one dataset at a time

A reference to come back to. Every number here comes from the result files:
- `results/tune.jsonl`, `results/final.jsonl`, `results/refit.jsonl` for MLP, GCN, GraphSAGE and GATv2;
- the same files (CARE-GNN rows) plus `results/care_*.json*` for CARE-GNN;
- `results/analysis/` for the Milestone 3 analyses on Elliptic.

Contents:
- [0. Basics](#0-basics-read-once): the task, the metrics, how we train
- [1. Elliptic](#1-elliptic)
- [2. YelpChi](#2-yelpchi) (to come)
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

All share one shape: `[dropout → layer → ReLU] × L → Linear → 2 classes`.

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

### How every model is trained (identical recipe)
1. **Features:** standardise each feature with the training set's mean and std only.
2. **Graph:** edges made undirected, duplicates merged, self-loops removed.
3. **Loss:** cross-entropy with class weights `0.5/(1-π)` (genuine) and `0.5/π` (fraud),
   where π is the training fraud rate.
   - CARE-GNN instead uses its paper's recipe: each epoch, all fraud training nodes plus
     the same number of random genuine ones, and no class weights.
   - CARE-GNN also adds its similarity ("Simi") loss with weight λ = 2.
4. **Optimiser:** Adam.
5. **Epochs:** up to **500**. Validation AUPRC is checked after every epoch, training
   stops after **50** epochs with no improvement, and the best epoch's weights are kept.
6. **Threshold:** picked on validation to maximise fraud F1, then applied to test.
7. **Tuning:** 20 random configurations per model–dataset pair from this grid:

   | Hyperparameter | Values |
   |---|---|
   | hidden | {32, 64, 128} |
   | layers | {1, 2, 3} |
   | dropout | {0, 0.2, 0.5} |
   | lr | {0.01, 0.005, 0.001} |
   | weight decay | {0, 5e-4} |
   | GATv2 heads | {2, 4} |

   The configuration with the best **validation** AUPRC wins.
8. **Final runs:** the winning configuration is retrained with **5 seeds** (0–4).
   Results are reported as mean ± std. The seed changes only initialisation and
   sampling; the data split is fixed.
9. **Hardware:**
   - MLP, GCN, GraphSAGE, GATv2: Kaggle Tesla T4. Tuning plus final seeds took 5.4 h.
   - CARE-GNN: a teammate's RTX 4070 laptop GPU, so its times are not comparable.
10. **The test set is never used** for any choice: not the configuration, the epoch or the threshold.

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

### 1.5 Why the models behaved this way
- **Every model collapses after step 43.** A large dark market shut down then (Weber et
  al.), and the fraud that came after looks different from anything in training. This
  is a data problem, not a model problem.
- **Validation (0.90–0.95) is much higher than test (0.41–0.59).** Two reasons:
  - Steps 30–34 resemble the training period, while the test steps drift.
  - Validation has more fraud (16.8% vs 6.5%), and AUPRC rises with the fraud rate.

  So validation scores here are optimistic.
- **The refit helps every model** (GraphSAGE 0.581 → 0.692, MLP 0.488 → 0.606), because
  steps 30–34 are the most recent, most test-like data.
- **The MLP is already strong** because 72 of its features are pre-computed neighbour
  summaries. The "graph signal" is partly baked into the features.
- **GraphSAGE is best:** a separate weight for the node itself, plus neighbour
  information on top. It is also the biggest model (75k params).
- **GATv2 is close behind:** attention can down-weight unhelpful neighbours.
- **GCN is worst, below the MLP.** With degree about 2, GCN's own-feature share is only
  about 1/3 (self-loop weight 1/(d+1)). Most of a fraud node's neighbours are unlabelled
  transactions, mostly licit in reality. The node's own signal gets diluted.
- **CARE-GNN is second worst:**
  - Elliptic has only one edge type, so the per-relation filter has nothing to choose between.
  - It sums self and neighbours before one shared weight, with no separate self weight
    like GraphSAGE has.
  - Under-sampling uses only 2,871 + 2,871 of 26,381 training nodes per epoch.
  - Its learned `p` jumps around between seeds, which gives the highest std (±0.069).
  - The ablation agrees: splitting money-in/out (+0.067) and using class weights
    (+0.032) both help.
- **The chosen thresholds are about 0.85–0.93, not 0.5.** A fraud mistake costs about 8×
  a licit one in the loss (weights 4.59 vs 0.56), which pushes probabilities up. Choosing the threshold on
  validation matters: the MLP's fraud F1 goes from 0.438 at 0.5 to 0.632.

### 1.6 Compared with published results (Weber et al. 2019, same train 1–34 / test 35–49)
| Model | Weber illicit F1 | Ours (fraud F1) |
|---|---|---|
| Random forest | **0.788** | – |
| Skip-GCN | 0.705 | – |
| MLP | 0.653 | 0.632 |
| GCN | 0.628 | **0.468** |
| GraphSAGE | – | 0.657 |
| GATv2 | – | 0.638 |
| CARE-GNN | – | 0.517 |

**On Elliptic we do not beat the published results.**
- Our MLP and GNNs are on par with Weber's MLP and GCN.
- Weber's random forest beats every GNN.
- Our GCN is 0.16 below Weber's GCN. The reason is **unexplained so far**. We made the
  graph undirected and standardised features; either could matter, but neither is tested.

Weber also reports the collapse after step 43.

### 1.7 Caveats and open items
- The GCN gap to Weber is not explained.
- CARE-GNN ran on different hardware, so its timings can't be compared. Two of its
  tuning-final seeds hit the 500-epoch cap.
- The refit has no validation, so it reuses the epoch count and threshold from the
  steps 1–29 runs.
- Training runs don't save per-node predictions. The Milestone 3 analysis retrains the
  refit runs and saves them (`results/analysis/preds/`).

---

## 2. YelpChi
*(to come)*

## 3. Amazon
*(to come)*
