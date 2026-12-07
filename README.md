# DeepNT+

DeepNT+ is a hybrid, path-centric network tomography model for estimating the
round-trip time (RTT) of hidden network paths from network topology, structural
features, observed path RTTs, tomography relationships, and temporal context.

## Research Task

Given a network graph and RTT measurements for observed paths (45%), the model predicts
RTT for hidden paths (55%) without using hidden RTT as an input at validation or test
time. Hidden RTT is strictly used only for training loss and evaluation.

## Main Components & Current Implementation State

- **Split-Weight Spatial GNN:** Uses separate self and undirected-neighbor transformation weights ($W_{\text{self}} h_v + W_{\text{nbr}} \cdot \text{mean}_{u \in \mathcal{N}(v)} h_u$) over undirected physical topology (`SplitWeightConv` in `deepnt_plus/layers.py`).
- **Ordered Path Encoder & Prefix Fusion:** Encodes path router sequences with positional embeddings and Transformer self-attention, fused with topology-only `unseen_edges` and IPv6 `/32` prefix embeddings (`use_prefix=True` with train-only `min_freq=5` vocabulary and 15% `<UNK>` dropout).
- **Additive Tomography & Exact Non-Negative PGD:** Enforces physical non-negativity $x_e \ge 0$ and path additivity ($y = A x + b$), refined via Projected Gradient Descent (`nonnegative_ridge_pgd` in `deepnt_plus/model.py`) solving $\min_{x \ge 0} \frac{1}{2}\|Ax - y\|_2^2 + \frac{\alpha}{2}\|x - x_0\|_2^2$.
- **Coverage-Aware 6-Input Residual Gate:** Anchors predictions on convex tomography with learned neural residual corrections ($b_g = -2.0$, $g_{\text{res}} \in (0, 1)$) conditioned on `[cov_p, n_ctx, rel_err, hops, unseen_edges, unseen_nodes]`.
- **Post-Fusion Residual Learning (`ResidualPredictionHead`):** Learns signed log-space corrections on top of the fused base estimate (`expm1(log1p(y_base) + delta)`), guaranteeing non-negative RTT outputs while supporting both positive and negative adjustments.
- **Dynamic Context Warm-Start:** Calibrates link delay priors from observed context path rates to reduce cross-continent access-link biases.
- **Aligned Multi-Term Loss:** Combines log-space Laplace NLL, scale-normalized ms-space MAE alignment (`0.1 * |y_hat - y| / median_ctx`), context tomography loss (`0.5`), direct GNN branch auxiliary supervision (`gnn_aux_weight=0.3`), and residual regularization (`0.02`).
- **Temporal Causal Branch (TGN + GRU + Transformer):** `temporal=False` by default in `ModelConfig`; explicitly enabled for `DeepNT+ (full)` / `Full Dynamic` when `has_real_timestamps=True`, using causal time-ordered blocks (`t_ctx < t_tgt_block`) in both training and evaluation.
- **Calibrated Uncertainty & Active Probing:** Heteroscedastic uncertainty head with Monte Carlo Dropout (`20` passes) and validation-set conformal $\sigma$ scaling (`fit_sigma_scale` in `deepnt_plus/metrics.py`); supports active path acquisition (BALD, Edge Coverage).
- **Validation-Optimized Weighted Ensemble:** Combines `GraphSAGE + GAT + DeepNT+` using `scipy.optimize.minimize` weights fitted strictly on the validation set (`kaggle_kernel_run/run_kaggle.py`).
- **Packet-Loss Head (Optional Extension):** `has_loss=False` by default; inactive in current experiments because CAIDA Ark IPv4/IPv6 datasets contain no `packet_loss` labels.

## Active Datasets (10-Graph Balanced Splits: 6 Train / 2 Val / 2 Test)

| Dataset | Graphs (`Train / Val / Test`) | Total Nodes (`Train`) | Edges | Paths (`Train / Ok`) | Monitors | Timestamps |
|---|---|---:|---:|---:|---:|---|
| **IPv4 ITDK-Strict (`data/ipv4`)** | 10 (`6 / 2 / 2`) | **19,000** (`11,400`) | 31,191 | 1,326 (`596 obs / 730 hid`) | 3 (`dac-bd`, `abz2-uk`, `acc-gh`) | Real UTC (`has_real_timestamps=True`) |
| **IPv4 Clean Gap-Free (`ipv4_11k_clean_10graphs`)** | 10 (`6 / 2 / 2`) | **50,789** (`30,409`; ITDK `ifaces` + `nodes.geo`) | 53,704 (`89.8%` geo) | **11,653** unique (`5,247 obs / 6,406 hid`) | 3 (`dac-bd`, `abz2-uk`, `acc-gh`) | Real UTC (`has_real_timestamps=True`) |
| **IPv6 (`data/ipv6`)** | 10 (`6 / 2 / 2`) | **41,256** (`27,251`; 26,798 uniq) | 57,223 | 90,000 (`54,000 train`; `87,993 ok`; **92.8% edge cov**) | 5 (`scq-es`, `prg-cz`, `cdg4-fr`, `san-us`, `iad-us`) | Real UTC (`has_real_timestamps=True`) |

## Kaggle Tesla T4 GPU Benchmark Results (Version 19, Zero-Leakage)

*(Evaluated on 3 seeds × 25 epochs, `use_geo=False` pure structural/prefix track; full log in `results/kaggle_run_v19/deepnt-model-benchmark-suite.log`)*

| Dataset | Model | Family | Test MAE (ms) | Test R² (%) | Cov90 (%) | ECE |
|---|---|---|---:|---:|---:|---:|
| **IPv4 (10-Graph, 19k Nodes)** | Median | Non-Graph | 78.80 | -0.4% | — | — |
| | Graph context median | Non-Graph | 77.87 | -0.4% | — | — |
| | Hop-count (Linear w/ Intercept) | Non-Graph | 79.08 | -3.8% | — | — |
| | Convex Tomography (Tuned Ridge) | Analytical Tomography | 45.66 | 60.2% | — | — |
| | GAT (Pure Spatial GNN) | Standard GNN | 54.92 ± 5.14 | 47.7% | — | — |
| | GraphSAGE (Pure Spatial GNN) | Standard GNN | 53.66 ± 1.66 | 49.2% | — | — |
| | DeepNT (Neural Tomo, No Convex) | Neural Tomography | 48.77 ± 4.97 | 54.7% | 78.1% | 0.136 |
| | **DeepNT (Static + Convex Gate)** | **Hybrid Tomography** | **45.17 ± 0.72** | 57.1% | **82.0%** | **0.110** |
| | **DeepNT+ (Full Dynamic, Ours)** | **Dynamic Hybrid** | **46.19 ± 0.69** | **59.7%** | 81.3% | 0.111 |
| **IPv6 (10-Graph, 41k Nodes, 90k Paths)** | Median | Non-Graph | 94.03 | -3.3% | — | — |
| | Graph context median | Non-Graph | 93.55 | 0.1% | — | — |
| | Hop-count (Linear w/ Intercept) | Non-Graph | 111.84 | -61.6% | — | — |
| | Convex Tomography (Tuned Ridge) | Analytical Tomography | 32.78 | 80.5% | — | — |
| | GAT (Pure Spatial GNN) | Standard GNN | 38.76 ± 5.77 | 74.6% | — | — |
| | GraphSAGE (Pure Spatial GNN) | Standard GNN | 36.78 ± 2.89 | 77.4% | — | — |
| | DeepNT (Neural Tomo, No Convex) | Neural Tomography | 38.25 ± 1.46 | 74.8% | 58.3% | 0.307 |
| | **DeepNT (Static + Convex Gate)** | **Hybrid Tomography** | **27.40 ± 2.14** | **85.3%** | 62.1% | 0.275 |
| | **DeepNT+ (Full Dynamic, Ours)** | **Dynamic Hybrid** | **27.71 ± 1.83** | **85.1%** | **71.3%** | **0.171** |

## Performance & Diagnostic Visualizations

### 1. Test MAE & R² Comparison (IPv4 vs IPv6)
![Test MAE and R2 Comparison](results/kaggle_run_v19/v19_ipv4_ipv6_mae_r2_comparison.png)

### 2. Actual vs. Predicted Delay Scatter Plot (IPv4 19k & IPv6 41k)
![Delay Scatter Plot](results/kaggle_run_v19/v19_delay_scatter_ipv4_ipv6.png)

### 3. Absolute Error CDF & Uncertainty Calibration
![Error CDF](results/kaggle_run_v19/v19_error_cdf.png)
![Uncertainty Calibration Curve](results/kaggle_run_v19/authentic_uncertainty_calibration.png)
![Cov90 and ECE Comparison](results/kaggle_run_v19/v19_uncertainty_ece_cov90.png)

### 4. Base-Paper-Style Evaluation (10%, 20%, 30% Sampling | 5 Seeds)

*(Independent evaluation following DeepNT Base Paper Appendix A.2: $\frac{|S|}{|T|} \in \{10\%, 20\%, 30\%\}$, Train = $|S|/2$, Val = $|S|/2$, Test = $T \setminus S$ on `data/ipv4`; full details in [BASE_PAPER_EVALUATION_REPORT.md](results/base_paper_protocol/BASE_PAPER_EVALUATION_REPORT.md))*

| Sampling Rate | Best Neural Model | MAPE (Ratio ↓) | MAPE (% ↓) | MSE (ms² ↓) | MAE (ms ↓) | R² (%) |
|---|---|---:|---:|---:|---:|---:|
| **10%** | DeepNT (Neural Tomo, No Convex) | **0.4418** | **44.18%** | **4961.5** | **52.41 ± 2.15** | **38.7%** |
| **20%** | DeepNT (Static + Convex Gate) | 0.3877 | 38.77% | **4493.6** | **48.10 ± 0.91** | **44.9%** |
| **30%** | DeepNT (Static + Convex Gate) | 0.3537 | 35.37% | **4170.0** | **45.44 ± 0.84** | **48.6%** |

![Base-Paper-Style MAPE and MSE Comparison](results/base_paper_protocol/base_paper_protocol_comparison.png)

### 5. Dataset RTT Distributions, Convergence & IPv6 Warts Parser Verification
![Clean RTT Distributions](results/kaggle_run_v19/v19_rtt_distributions_ipv4_ipv6.png)
![100-Epoch Validation MAE Convergence](results/val_mae_convergence_100ep.png)
![IPv6 Warts Parser Audit](results/ipv6_rtt_histogram_comparison.png)

## Repository Structure

| Path | Purpose |
|---|---|
| `deepnt_plus/` | Core PyTorch library (`model.py`, `layers.py`, `tgn.py`, `data.py`, `train.py`, `metrics.py`, `baselines.py`, `active.py`, `run.py`) |
| `kaggle_kernel_run/run_kaggle.py` | Kaggle Tesla T4 GPU benchmark runner (causal eval, PGD, MC-dropout + conformal calibration, ensemble) |
| `scripts/` | Dataset builders (`build_ipv4_50k_10graphs.py`, `generate_max_ipv4_graphs.py`, `split_ipv4_5_to_10_graphs.py`, `reconstruct_ipv6_proper.py`, `reconstruct_ipv6_20k_10g.py`, `geo_utils.py`) & `eval_base_paper_protocol.py` |
| `tests/` | Unit & contract test suite (`13 / 13` passing: zero leakage, causality, closed-form ridge, calibration) |
| `results/kaggle_run_v19/` | Latest Kaggle GPU benchmark CSV, logs, and publication-quality charts |
| `results/base_paper_protocol/` | Standalone Base-Paper-style 10%/20%/30% evaluation results, comparison charts, and report |
| `EXPERIMENT_RESULTS_SUMMARY.md` | Ablation & optimization results summary (PGD, calibration, residual head, ensemble, and removed baselines) |
| `PRESENTATION_SLIDES_GUIDE.md` | Slide-by-slide thesis presentation guide |
