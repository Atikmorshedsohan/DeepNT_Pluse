# DeepNT+ Dual-Protocol Evaluation Report

This report preserves the **existing DeepNT+ graph-level evaluation** unchanged and adds an **independent Base-Paper-Style Evaluation** following the sampling, splitting, and metric protocol of the original DeepNT paper (ICLR 2025 under review, Section 5.2.1 & Appendix A.2).

---

## A. Existing DeepNT+ Evaluation (Unchanged)

- **Protocol:** Graph-level inductive split (`6 train / 2 val / 2 test`), `45%` observed context paths per graph, zero target leakage, `use_geo=False`.
- **Source:** [authentic_master_benchmark_summary.csv](file:///c:/Users/KINGDOM/Desktop/Thesis/colab/results/kaggle_run_v19/authentic_master_benchmark_summary.csv)

| Dataset | Model | Family | Test MAE (ms) | Test R² (%) | Cov90 (%) | ECE |
|---|---|---|---:|---:|---:|---:|
| **IPv4 (`data/ipv4`, 19k nodes)** | Median | Non-Graph | 78.80 | -0.4% | — | — |
| | Convex Tomography (Tuned Ridge) | Analytical Tomography | 45.66 | 60.2% | — | — |
| | GAT (Pure Spatial GNN) | Standard GNN | 54.92 ± 5.14 | 47.7% | — | — |
| | GraphSAGE (Pure Spatial GNN) | Standard GNN | 53.66 ± 1.66 | 49.2% | — | — |
| | DeepNT (Neural Tomo, No Convex) | Neural Tomography | 48.77 ± 4.97 | 54.7% | 78.1% | 0.136 |
| | **DeepNT (Static + Convex Gate)** | **Hybrid Tomography** | **45.17 ± 0.72** | 57.1% | **82.0%** | **0.110** |
| | **DeepNT+ (Full Dynamic, Ours)** | **Dynamic Hybrid** | **46.19 ± 0.69** | **59.7%** | 81.3% | 0.111 |

---

## B. Base-Paper-Style Evaluation (10%, 20%, 30% Sampling | 5 Independent Seeds)

- **Script:** [eval_base_paper_protocol.py](file:///c:/Users/KINGDOM/Desktop/Thesis/colab/scripts/eval_base_paper_protocol.py)
- **Protocol (Base Paper Appendix A.2):**
  - Sampling rate $\frac{|S|}{|T|} \in \{10\%, 20\%, 30\%\}$ per graph on `kaggle_staging/data/ipv4` (`10` graphs).
  - Half of $S$ is used for training ($\frac{|S|}{2}$) and half of $S$ for validation ($\frac{|S|}{2}$).
  - The remaining $T \setminus S$ paths (`90%`, `80%`, `70%`) are held out strictly for testing (test context = $S$, zero target leakage).
  - Repeated across **5 independent seeds (`0..4`)**; mean ± std reported below.
- **Outputs:** [base_paper_protocol_summary.csv](file:///c:/Users/KINGDOM/Desktop/Thesis/colab/results/base_paper_protocol/base_paper_protocol_summary.csv), [base_paper_protocol_all_runs.csv](file:///c:/Users/KINGDOM/Desktop/Thesis/colab/results/base_paper_protocol/base_paper_protocol_all_runs.csv), [base_paper_protocol_comparison.png](file:///c:/Users/KINGDOM/Desktop/Thesis/colab/results/base_paper_protocol/base_paper_protocol_comparison.png)

| Sampling Rate ($\|S\|/\|T\|$) | Model | MAPE (Ratio ↓) | MAPE (% ↓) | MSE (ms² ↓) | MAE (ms ↓) | R² (% ↑) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **10%** (`5% tr / 5% va / 90% te`) | Convex Tomography (Tuned Ridge) | 0.4971 | 49.71% | 5315.4 | 52.57 ± 3.23 | 34.4% |
| | GAT | 0.5010 | 50.10% | 5896.2 | 58.01 ± 2.37 | 27.2% |
| | GraphSAGE | 0.5323 | 53.23% | 6042.2 | 58.88 ± 6.52 | 25.4% |
| | **DeepNT (Neural Tomo, No Convex)** | **0.4418** | **44.18%** | **4961.5** | **52.41 ± 2.15** | **38.7%** |
| | DeepNT (Static + Convex Gate) | 0.4441 | 44.41% | 5217.4 | 53.06 ± 2.24 | 35.5% |
| | DeepNT+ (Full Dynamic, Ours — Causal) | 0.5186 | 51.86% | 6794.3 | 62.56 ± 3.76 | 16.0% |
| **20%** (`10% tr / 10% va / 80% te`) | Convex Tomography (Tuned Ridge) | 0.4479 | 44.79% | **4459.9** | **47.84 ± 1.55** | **45.2%** |
| | GAT | 0.4115 | 41.15% | 5234.8 | 52.55 ± 1.94 | 35.8% |
| | GraphSAGE | 0.3983 | 39.83% | 5289.7 | 52.57 ± 2.30 | 35.1% |
| | **DeepNT (Neural Tomo, No Convex)** | **0.3870** | **38.70%** | 4688.9 | 49.63 ± 1.14 | 42.5% |
| | DeepNT (Static + Convex Gate) | 0.3877 | 38.77% | 4493.6 | 48.10 ± 0.91 | 44.9% |
| | DeepNT+ (Full Dynamic, Ours — Causal) | 0.4025 | 40.25% | 5806.8 | 55.83 ± 2.06 | 28.7% |
| **30%** (`15% tr / 15% va / 70% te`) | Convex Tomography (Tuned Ridge) | 0.4062 | 40.62% | **4035.8** | **45.13 ± 0.74** | **50.3%** |
| | GAT | 0.3820 | 38.20% | 4784.8 | 50.10 ± 1.17 | 41.1% |
| | GraphSAGE | 0.3686 | 36.86% | 4639.0 | 48.45 ± 1.56 | 42.9% |
| | **DeepNT (Neural Tomo, No Convex)** | **0.3500** | **35.00%** | 4261.9 | 46.41 ± 1.05 | 47.5% |
| | DeepNT (Static + Convex Gate) | 0.3537 | 35.37% | 4170.0 | 45.44 ± 0.84 | 48.6% |
| | DeepNT+ (Full Dynamic, Ours — Causal) | 0.3704 | 37.04% | 5264.2 | 51.91 ± 2.77 | 35.0% |

---

## C. Comparison & Methodological Distinctions

### 1. Reported Base Paper Table 2 Values (Different Dataset & Protocol)
*(Explicitly reported in Base Paper Table 2 for Internet dataset: 10 graphs, avg 2,866.0 nodes, 3,119.6 edges, 20% topological incompleteness, 10 runs):*
- **10%:** `MAPE = 0.6907`, `MSE = 84.4514`
- **20%:** `MAPE = 0.6299`, `MSE = 76.5168`
- **30%:** `MAPE = 0.5842`, `MSE = 71.0797`

> [!IMPORTANT]
> **Direct MSE comparison between our CAIDA Ark `ms` RTT dataset and the Base Paper's Table 2 is invalid** because the Base Paper's Internet dataset uses different node/edge sets (`2,866` avg nodes, `3,119.6` avg edges), `20%` topological incompleteness, and a different RTT/edge-label scale (`MSE ~ 71–84` vs `~4,036–5,315 ms²` on `data/ipv4` where RTTs range `100–400 ms`).

### 2. Key Insights Across Protocols on `data/ipv4`
1. **Static Hybrid (`DeepNT`) beats all baselines in MAPE across 10%, 20%, and 30%:** Even at just 10% sampling (`5%` train = ~6–7 paths per graph!), `DeepNT (Neural Tomo)` achieves `MAPE = 0.4418` (`44.18%`) vs `GAT = 0.5010`, `GraphSAGE = 0.5323`, and `Convex = 0.4971`.
2. **Why Causal `DeepNT+ (Full Dynamic)` has higher error under 10%/20%/30% Base-Paper sampling:** In the causal 6-block mode, early test blocks only see past context (`t_ctx < t_tgt_block`), so when total context $S$ is only 10% (`~13` paths), early causal blocks have nearly zero context paths (`0–2`), whereas non-causal models see all $S$. Under our primary **45% graph-level split**, `DeepNT+ (Full Dynamic)` has sufficient context and achieves **`R² = 59.7%`**.
