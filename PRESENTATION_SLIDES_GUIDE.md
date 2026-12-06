# DeepNT+ — Thesis Presentation Slide Deck Guide

**Title:** Hybrid Path-Centric GNN Approach for Robust and Dynamic Network Tomography (DeepNT+)  
**Dataset & Codebase:** `c:\Users\KINGDOM\Desktop\Thesis\colab`

---

## Slide 1: Title Slide
- **Title:** Hybrid Path-Centric GNN Approach for Robust and Dynamic Network Tomography (**DeepNT+**)
- **Core Idea:** Combining Graph Neural Networks, Additive Network Tomography, Closed-Form Convex Refinement, and Causal Temporal Modeling for end-to-end Round-Trip Time (RTT) prediction.

---

## Slide 2: Problem Statement & Motivation
- **Network Tomography Goal:** Given RTT measurements for **45% observed paths** (context) on a router-level Internet graph, predict RTT for the remaining **55% hidden paths** (target).
- **Why Classical Tomography Fails Alone:**
  - Underdetermined linear system ($A x = y$ with more edges than observed paths).
  - Unseen tail edges fall back to crude hop-proportional priors.
- **Why Standard GNNs (GAT / GraphSAGE) Fail Alone:**
  - Ignore physical delay additivity along paths ($y_p = \sum_{e \in p} x_e + b$).
  - Lack calibrated uncertainty for active probing.
- **Strict Zero-Leakage Protocol:** Hidden target RTTs (`y[tgt]`) **never** enter the model forward pass; all feature normalizations and vocabularies are fitted strictly on the `train` split.

---

## Slide 3: Real-World Datasets (IPv4 & IPv6)

Both datasets are constructed from authentic **CAIDA Ark** traceroutes and **CAIDA ITDK / Scamper Warts** under a **10-Graph Balanced Split** (`6 train / 2 val / 2 test`):

| Property | **IPv4 (`data/ipv4`)** | **IPv6 (`data/ipv6`)** |
|---|---|---|
| **Source** | CAIDA Ark + ITDK (`midar-iff-snmp`) + Ego-Expansion | CAIDA Scamper `.warts` (Flag-based binary parser) |
| **Graphs (Split)** | **10** (`6 train / 2 val / 2 test`) | **10** (`6 train / 2 val / 2 test`) |
| **Monitors** | 3 (`dac-bd`, `abz2-uk`, `acc-gh`) — balanced in all graphs | 5 (`scq-es`, `prg-cz`, `cdg4-fr`, `san-us`, `iad-us`) |
| **Total Nodes** | **19,000** (`1,900`/graph; `11,400 train`) | **41,256** (`26,798` unique; `27,251 train`) |
| **Total Edges** | **31,191** | **57,223** |
| **Total Paths** | **1,326** (`596 obs / 730 hidden`) | **90,000** (`54,000 train`; `87,993 ok`; **92.8% edge cov**) |
| **Timestamps** | Real UTC (`has_real_timestamps = True`) | Real UTC (`has_real_timestamps = True`) |

### Key IPv6 Data Engineering Fixes
1. **Proper Flag-Based Warts Parser:** Replaced fixed-offset `0x10 0x02` byte scanning (which accidentally read `tx.tv_usec` as `Uniform(0–1000 ms)` noise) with variable-length flag-based decoding (`median RTT = 98.69 ms` vs old `505.59 ms`), proper `src`/`dst` separation, and real UTC timestamps.
2. **Prefix-Clustered Sampling & Strict Quality Filtering:** `0.05–1000.0 ms` marked `ok`, `>1000.0 ms` flagged `rtt_outlier_high`, zero placeholder nodes for anonymous hops.

---

## Slide 4: Zero-Leakage Feature Engineering

| Level | Static Structural Features (Train-Standardised) | Dynamic Per-Episode Context Features (From `ctx` Only) |
|---|---|---|
| **Node** | Base 8: `interface_count`, `degree`, `norm_degree`, `clustering_coeff`, `pagerank`, `closeness_centrality`, `betweenness_centrality`, `k_core`<br>+ IPv6 extra 3: `bfs_depth`, `is_leaf`, `iid_type` (`::1/::2` vs EUI-64 vs random) | `log1p(cnt)` (context paths traversing node), `mean_r` (normalized context rate-z) |
| **Edge** | `log1p(path_count_all)`, IPv6 `cross_p48` (cross-`/48` boundary), `mean_hop_pos` | `log1p(cov_e)` (context edge coverage count) |
| **Path** | `hops`, IPv6 `use_prefix` (`dst_p32`, `tail_p32_1`, `tail_p32_2` via train-only `min_freq=5` vocab + 15% UNK dropout, `cross_p48_count`) | `log1p(unseen_edges)` (always on, pure topology), `cov_p` (edge coverage ratio) |

> **Note:** `use_geo=False` by default for pure structural evaluation; `has_loss=False` because CAIDA Ark datasets lack packet-loss labels.

---

## Slide 5: DeepNT+ Architecture Diagram

```mermaid
flowchart LR
    X["Node + Context Features"] --> GNN["Split-Weight Spatial GNN (2 layers, d=64)"]
    GNN --> Edge["Additive Tomography Layer (x_e >= 0)"]
    GNN --> Path["Ordered Path Encoder (Transformer) + Prefix/Unseen Fusion"]
    Path --> TGN["Temporal Causal Branch (TGN GRU + Transformer)"]
    Edge --> Yadd["y_add = A_tgt x_e + b"]
    Yadd --> Ygnn["Neural Estimate (y_gnn)"]
    Path --> Ygnn
    TGN --> Ygnn
    Edge --> Ridge["Closed-Form Ridge Refinement (y_convex)"]
    Ygnn --> Gate["6-Input Topology Residual Gate (g_res)"]
    Ridge --> Gate
    Gate --> Yhat["Final Prediction: y_hat = y_c + g_res * (y_g - y_c)"]
    Path --> Var["Uncertainty Head (MC-Dropout)"]
```

---

## Slide 6: Core Architectural Equations

1. **Split-Weight Spatial GNN (`SplitWeightConv`):**
   $$h_v' = W_{\text{self}} h_v + W_{\text{nbr}} \cdot \text{mean}_{u \in \mathcal{N}(v)} h_u$$
2. **Additive Tomography Layer (Non-negative Link Delays):**
   $$x_e = \text{softplus}\big(\text{MLP}_{\text{edge}}([h_u + h_v \,\|\, |h_u - h_v| \,\|\, e_{\text{feat}} \,\|\, \log(1 + \text{cov}_e)])\big) \cdot \tau_{\text{edge}} \ge 0$$
   $$y_{\text{add}} = A_{\text{tgt}} x_e + b$$
3. **Closed-Form Dual Ridge Refinement (Context-Anchored):**
   $$x_{\text{ref}} = \max\!\big(0,\; x_0 + A_c^T (A_c A_c^T + \alpha I)^{-1}(y_{\text{ctx}} - A_c x_0)\big), \qquad \hat{y}_{\text{convex}} = A_{\text{tgt}} x_{\text{ref}} + b$$
4. **6-Input Topology-Aware Residual Gate ($b_g = -2.0$):**
   $$g_{\text{res}} = \sigma\!\big(\text{MLP}_{\text{gate}}([c_{\text{cov}}, \tfrac{\log(1+n_{\text{ctx}})}{5}, \text{rel\_err}, \tfrac{\log(1+\text{hops})}{4}, \tfrac{\log(1+\text{unseen\_e})}{4}, \tfrac{\log(1+\text{unseen\_n})}{4}])\big)$$
   $$\hat{y} = \hat{y}_{\text{convex}} + g_{\text{res}} \cdot (\hat{y}_{\text{gnn}} - \hat{y}_{\text{convex}})$$

---

## Slide 7: Multi-Term Loss & Training Protocol

- **Optimizer:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), `CosineAnnealingLR`, `grad_clip = 1.0`.
- **Total Loss:**
  1. **Log-Space Laplace NLL:** $\frac{1}{|T|}\sum_{p \in T} \big(e^{-s_p}|z_p - \mu_p| + s_p\big) + 0.5\,|z_p - \mu_p|$
  2. **Scale-Normalized ms-Space MAE Alignment:** $0.1 \cdot \frac{\text{mean}(|\hat{y} - y|)}{\text{median}(y_{\text{ctx}})}$
  3. **Context Tomography Loss:** $0.5 \cdot \text{mean}(|z(y_{\text{add,ctx}}) - z(y_{\text{ctx}})|)$
  4. **Residual Regularization:** $0.02 \cdot \text{mean}(|z(\hat{y}) - z(\hat{y}_{\text{convex}})|)$
- **Causal Training & Evaluation:** For `DeepNT+ (full)` (`temporal=True`), both training and evaluation use `6` causal time-ordered blocks (`t_ctx < t_tgt_block`).
- **Uncertainty:** Heteroscedastic `var_head` (aleatoric) + `20` MC-Dropout passes (epistemic).

---

## Slide 8: Verified Benchmark Results (Kaggle Tesla T4 GPU)

*(From `results/kaggle_run_v14/authentic_master_benchmark_summary.csv`, 5-seed evaluation)*

| Dataset | Model | Test MAE (ms) | Test R² | Comparison vs Baselines |
|---|---|---:|---:|---|
| **IPv4 (Expanded Max)** | **`DeepNT+ (Full Dynamic)`** | **43.52 ± 0.86** | **60.1%** | Beats Convex (`46.28 ms`) & Median (`78.80 ms`) |
| **IPv6 (Dense Clustered)** | **`DeepNT (Neural Tomo)`** | **13.60 ± 0.87** | **77.5%** | Beats Convex (`26.98 ms`) & Median (`85.37 ms`); ECE = `0.030` |
| **IPv6 (Proper Warts)** | **`DeepNT+ (Full Dynamic)`** | **46.67 ± 1.09** | **36.3%** | Beats Median (`100.84 ms`); fixed from noisy `255 ms` |

- **Software & Scientific Verification:** `13 / 13` unit tests in `tests/test_deepnt_plus.py` `[PASS]` (verifying zero target leakage, causal evaluation, closed-form ridge equivalence, outlier exclusion, and calibration).
