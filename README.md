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
| 2. Three GNNs on three datasets, tuned and benchmarked | 🟡 Two GNNs + GATv2 + MLP baseline done; third model (CARE-GNN) not built yet |
| 3. Two of six analyses on the largest dataset (Elliptic) | ⬜ Not started |
| Presentation for Milestones 2 + 3 (late Nov 2026) | ⬜ Not started |

### Done
- **Data pipeline** for all three datasets, with one shared format, fixed splits, and features scaled using training statistics only (`gnnfraud/data.py`).
- **Models:** MLP (no-graph baseline), GCN, GraphSAGE and GATv2, all built from PyG layers (`gnnfraud/models.py`).
- **Training and evaluation:** early stopping on validation AUPRC, with the decision threshold chosen on validation. Test data is never used for any choice (`gnnfraud/engine.py`).
- **Hyperparameter tuning on Kaggle (T4 GPU, 5.4 h):** 20 random configurations for each model–dataset pair, then 5 seeds of each pair's best configuration (`results/tune.jsonl`, `results/final.jsonl`).
- **Elliptic refit:** tuned configurations retrained on all of time steps 1–34, the same training set as Weber et al. 2019 (`results/refit.jsonl`).
- **Comparison with published results:** Weber et al. 2019, BWGNN (ICML 2022) and GADBench (NeurIPS 2023). See [Results](#results).

### Left to do
1. **Third model: CARE-GNN.** It isn't in PyG, so use the authors' code (YingtongDou/CARE-GNN) or the DGL example. It must run on all three datasets, Elliptic included. On YelpChi and Amazon it uses the separate relations (`net_rur`, `net_upu`, …), which are already in `data/raw_fraud/*.mat`. If it replaces GATv2, keep GATv2 as an extra result.
2. **Two analyses on Elliptic, across all three models.** Proposed: **robustness** (drop 10–50% of edges, add Gaussian noise to features) and **error analysis by graph structure** (accuracy by node degree, and by whether a node's neighbours share its class).
3. **Optional checks:**
   - Run YelpChi once without feature scaling. Our YelpChi numbers are much higher than GADBench's, and scaling may explain why.
   - Find out why GCN on Elliptic (0.47 F1) is so far below Weber's GCN (0.63).
4. **Slides** for the late-November presentation.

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
| CARE-GNN *(to do)* | filters out suspicious neighbours | the method built for camouflaged fraud |

Shared architecture: `[conv → ReLU → dropout] × L → Linear`. The output of the last conv
layer is the node embedding, for t-SNE.

---

## Results

Test-set means ± standard deviation over 5 seeds. The primary metric is **AUPRC**, with fraud-class F1 alongside it.
Accuracy is misleading at a 10% fraud rate.

### AUPRC

| | MLP | GCN | GraphSAGE | GATv2 |
|---|---|---|---|---|
| Elliptic (refit, train 1–34) | 0.606 ± 0.024 | 0.523 ± 0.058 | **0.692 ± 0.024** | 0.674 ± 0.017 |
| YelpChi | 0.602 ± 0.004 | 0.319 ± 0.006 | **0.720 ± 0.002** | 0.654 ± 0.007 |
| Amazon | 0.879 ± 0.017 | 0.610 ± 0.002 | **0.896 ± 0.003** | 0.891 ± 0.011 |

### Fraud-class F1 (threshold chosen on validation)

| | MLP | GCN | GraphSAGE | GATv2 |
|---|---|---|---|---|
| Elliptic (refit) | 0.632 | 0.468 | **0.657** | 0.638 |
| YelpChi | 0.562 | 0.355 | **0.650** | 0.596 |
| Amazon | 0.832 | 0.592 | 0.832 | **0.841** |

**What this says**
- **GCN is below the no-graph MLP on all three datasets.** Averaging over neighbours hurts when fraudsters connect to honest nodes, which is the camouflage effect.
- **GraphSAGE is best overall.** Keeping a node's own features separate from the neighbour summary is what helps.
- **On Amazon the graph adds little:** the features alone already reach about 0.88 AUPRC.
- **Elliptic collapses after time step 43** (the dark-market shutdown reported by Weber et al.). Every model is at about 0.66 F1 for steps 35–42 and 0.03 or less for steps 43–49.

### Comparison with published results

| | Reference | Theirs | Ours |
|---|---|---|---|
| Elliptic, illicit F1 (same test steps 35–49) | Weber et al. 2019 | MLP 0.653 · GCN 0.628 · Skip-GCN 0.705 · RF 0.788 | MLP 0.632 · GCN 0.468 · SAGE 0.657 |
| YelpChi, AUROC (same 40/20/40 split) | BWGNN paper, ICML 2022 | GraphSAGE 78.3 · CARE-GNN 76.2 · BWGNN 90.5 | GraphSAGE 91.1 · GATv2 88.7 |
| Amazon, AUROC (same split) | BWGNN paper | GraphSAGE 87.0 · CARE-GNN 90.5 · BWGNN 98.1 | GraphSAGE 97.0 · GATv2 97.0 |
| YelpChi / Amazon, AUPRC (tuned, 70% train) | GADBench, NeurIPS 2023 | GraphSAGE 46.6 / 82.5 · XGBoost+graph 91.1 / 93.3 | GraphSAGE 72.0 / 89.6 |

Tree models (random forest, XGBoost) beat every GNN in both Weber and GADBench. Expect that question in the presentation.

---

## How to run

**All real training runs on Kaggle (GPU).** The laptop is only for setup and quick smoke tests.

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

### CLI reference

```
python -m gnnfraud.cli [--root data] [--out results] [--threads N] <command>
  info     [-d DATASETS]                 dataset summaries
  train    -d DATASET -m MODEL [--hidden --layers --dropout --lr --epochs ...]   one run
  tune     -d all -m gcn sage gatv2 mlp --trials 20 --hours 9                     random search
  final    -d all -m ... --seeds 5       best tuned config per pair, N seeds
  refit    [-m MODELS] [--src DIR]       Elliptic: retrain final runs on steps 1-34
  summary  [--file final.jsonl]          mean ± std table
```

Search space: hidden {32, 64, 128}, layers {1, 2, 3}, dropout {0, 0.2, 0.5},
lr {1e-2, 5e-3, 1e-3}, weight decay {0, 5e-4}, GATv2 heads {2, 4}. Training uses up to 500 epochs,
stopping after 50 epochs without improvement in validation AUPRC, with class-weighted cross-entropy.
GCN, GraphSAGE and the MLP train on the whole graph at once. GATv2 on YelpChi and Amazon
samples neighbours per batch: 15, then 10 per hop, in batches of 1,024 nodes.

---

## Repository layout

```
gnnfraud/            data.py · models.py · engine.py (train/eval) · cli.py
kaggle/              gnn_fraud_kaggle.ipynb (tune+final) · refit/ (Elliptic refit)
                     code_dataset/ (metadata for the Kaggle code upload) · push_code.sh
results/             tune.jsonl · final.jsonl · refit.jsonl  (one JSON line per run:
                     config, val/test metrics, per-epoch time, parameters, Elliptic F1 per time step)
requirements.txt
```

## References
- Weber et al., *Anti-Money Laundering in Bitcoin*, KDD Workshop 2019. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Dou et al., *Enhancing GNN-based Fraud Detectors against Camouflaged Fraudsters* (CARE-GNN), CIKM 2020. [arXiv:2008.08692](https://arxiv.org/abs/2008.08692)
- Tang et al., *Rethinking Graph Neural Networks for Anomaly Detection* (BWGNN), ICML 2022. [arXiv:2205.15508](https://arxiv.org/abs/2205.15508)
- Tang et al., *GADBench*, NeurIPS 2023. [arXiv:2306.12251](https://arxiv.org/abs/2306.12251)
