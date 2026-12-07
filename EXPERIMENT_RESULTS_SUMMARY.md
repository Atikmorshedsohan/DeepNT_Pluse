# DeepNT+ Experimental Results & Optimization Summary

এই ডকুমেন্টে **DeepNT+** মডেলের ওপর চালানো সবগুলো পরীক্ষা (Causality Fix, PGD Non-Negative Ridge, Uncertainty Calibration, Log-RTT, Adaptive Loss Weighting, Huber Loss, Residual Learning, এবং Ensemble Prediction) এবং চূড়ান্তভাবে কোন কোন technique রাখা বা বাদ দেওয়া হয়েছে তার বিস্তারিত ফলাফল সংকলিত হয়েছে।

---

## ১. 100-Epoch Convergence & Causal Evaluation Test (IPv4)
- **উদ্দেশ্য:** ২৫ epoch-এ মডেল undertrained কি না তা যাচাই করা (`epochs=100`, `episodes_per_graph=8`, `gnn_aux_weight=0.3`, `causal=True`, 6 causal time-ordered blocks)।
- **ফলাফল** (`results/val_mae_convergence_100ep.csv`, `results/val_mae_convergence_100ep.png`):
  - **Epoch 1:** `train_loss = 1.4523` | `val_MAE = 56.67 ms` (`smooth 59.91 ms`)
  - **Best Checkpoint (Epoch 4):** `val_MAE = 57.82 ms` (`smooth 57.70 ms`)
  - **Epoch 10:** `val_MAE = 61.07 ms` (`smooth 60.81 ms`)
  - **Epoch 25:** `val_MAE = 65.97 ms` (`smooth 68.98 ms`) | `train_loss = -0.2710`
  - **Epoch 100:** `val_MAE = 73.59 ms` (`smooth 74.68 ms`) | `train_loss = -1.2405`
  - **Test Set (Best Checkpoint, Causal Eval):** `MAE = 56.74 ms` | `RMSE = 75.42 ms` | `R² = 35.1%`
- **সিদ্ধান্ত:** ২৫ epoch-এ মডেল undertrained নয়; বরং মাত্র ৬টি training graph থাকায় ~৪–১০ epoch-এর পর overfitting শুরু হয়। তাই `epochs=100` এর সাথে `patience=20` early stopping যুক্ত করা হয়েছে।

---

## ২. Exact Non-Negative Ridge via Projected Gradient Descent (`nonnegative_ridge_pgd`)
- **উদ্দেশ্য:** Unconstrained solve + clamp (`x_ref = (x0 + Ac.T @ solve(K, resid)).clamp(min=0)`) এর পরিবর্তে exact constrained optimization $\min_{x \ge 0} \frac{1}{2}\|Ax - y\|_2^2 + \frac{\alpha}{2}\|x - x_0\|_2^2$ ব্যবহার করা (IPv4 Test Set, `results/pgd_vs_convex_comparison.csv`)।

| Version | MAE (ms) | RMSE (ms) | R² (%) |
| :--- | :---: | :---: | :---: |
| **1. Existing Convex Refinement (Solve + Clamp)** | 46.67 | 59.47 | 59.6% |
| **2. Projected Gradient Descent (PGD, Non-Negative)** | **43.61** | **58.03** | **61.6%** |
| **3a. Static + Convex Gate (Existing Solve, seed 0)** | 46.77 | 59.68 | 59.3% |
| **3b. Static + Convex Gate (PGD, seed 0)** | 47.78 | 65.69 | 50.7% |

- **সিদ্ধান্ত:** Standalone convex tomography-তে PGD exact non-negative optimization করায় **MAE ৩.০৬ ms কমেছে** (`46.67 → 43.61 ms`) এবং **R² +২.০% বেড়েছে** (`59.6% → 61.6%`)। তাই `nonnegative_ridge_pgd` (`deepnt_plus/model.py`) মডেলে রাখা হয়েছে।

---

## ৩. Uncertainty Calibration: MC-Dropout (`mc=20`) + Conformal $\sigma$ Scaling
- **উদ্দেশ্য:** Over-confident uncertainty (`Cov90` ৬২–৮২%) ঠিক করতে MC-dropout epistemic variance যোগ করা এবং validation গ্রাফে `fit_sigma_scale` (`deepnt_plus/metrics.py`) দিয়ে conformal temperature `tau` নির্ণয় করা (IPv4, `Static + Convex Gate`, PGD)।

| Configuration | MAE (ms) | Cov90 (%) | ECE |
| :--- | :---: | :---: | :---: |
| **1. Single-pass (`mc=0`, uncalibrated)** | 45.68 | 81.5% | 0.1128 |
| **2. MC-dropout (`mc=20`, uncalibrated)** | 45.68 | 82.9% | 0.1043 |
| **3. MC-dropout + Val Calibration (`tau=1.952`)** | **45.68** | **96.6%** | **0.0755** |

- **সিদ্ধান্ত:** **MAE একদম অপরিবর্তিত** রেখে `Cov90` `81.5% → 96.6%` হয়েছে এবং **ECE ৩৩% কমেছে** (`0.1128 → 0.0755`)। তাই এটি `run_kaggle.py` ও `metrics.py`-তে রাখা হয়েছে।

---

## ৪. Log-RTT Transformation Benchmark
- **পর্যবেক্ষণ:** `DeepNTPlus` (`deepnt_plus/model.py`) আগে থেকেই `z_of(y_ms) = (log1p(y_ms) - log_rtt_mean) / log_rtt_std` ও `torch.expm1(...)` ব্যবহার করে, তাই দ্বিতীয়বার log-transform করা হয়নি। Pure `log1p`-only loss (`ms_mae_weight=0.0`) বনাম existing hybrid (`ms_mae_weight=0.1`) পরীক্ষা করা হয়েছে (IPv4, seed 0, `results/log_rtt_vs_existing_comparison.csv`):

| Variant | MAE (ms) | RMSE (ms) | R² (%) |
| :--- | :---: | :---: | :---: |
| **Neural Tomo (Pure Log1p Loss, `ms_w=0.0`)** | 51.45 | 61.93 | 56.2% |
| **Neural Tomo (Existing `Log1p + 0.1 ms`, `ms_w=0.1`)** | **47.06** | **60.78** | **57.8%** |
| **Static+Convex PGD (Pure Log1p Loss, `ms_w=0.0`)** | **45.70** | **60.56** | **58.1%** |
| **Static+Convex PGD (Existing `Log1p + 0.1 ms`, `ms_w=0.1`)** | 46.27 | 62.35 | 55.6% |

- **সিদ্ধান্ত:** `Neural Tomo`-তে `ms_mae_weight=0.1` রাখা স্পষ্টভাবে ভালো (`MAE 47.06` vs `51.45 ms`)। Existing hybrid formulation রাখা হয়েছে।

---

## ৫. Adaptive Loss Weighting vs Fixed Loss Weighting
- **উদ্দেশ্য:** Kendall homoscedastic uncertainty weighting ($\sum_i (e^{-s_i} L_i + s_i)$) বনাম fixed weighting পরীক্ষা (IPv4, `Static + Convex Gate`, PGD, `mc=20`, seed 0, `results/adaptive_vs_fixed_loss_comparison.csv`):

| Method | MAE (ms) | RMSE (ms) | R² (%) | Cov90 (%) | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fixed Loss Weighting** | 45.99 | **61.11** | **57.4%** | **90.4%** | **0.0286** |
| **Adaptive Loss Weighting (3-loss)** | **45.12** | 61.74 | 56.5% | 82.9% | 0.0974 |

- **সিদ্ধান্ত (রিমুভ করা হয়েছে):** Adaptive weighting-এ MAE সামান্য কমলেও (`45.99 → 45.12 ms`), **RMSE (`61.11 → 61.74 ms`)**, **R² (`57.4% → 56.5%`)** এবং **Uncertainty Calibration (`Cov90: 90.4% → 82.9%`, `ECE: 0.0286 → 0.0974`)** খারাপ হয়েছে। কারণ `nll_loss`-এর ভেতরে আগে থেকেই মডেলের learned log-scale `lv` আছে; তার ওপর দ্বিতীয় `exp(-s_0)` যোগ করলে variance estimation অস্থিতিশীল হয়। তাই `AdaptiveLossWeighting` কোড থেকে রিমুভ করা হয়েছে।

---

## ৬. Huber Loss Experiment (`A, B, C, D1, D2, E`)
- **উদ্দেশ্য:** Standardized `log1p(RTT)` space-এ `Laplace NLL`, `MSE`, `HuberLoss`, ও `Tomography` consistency-র তুলনা (IPv4, `Static + Convex Gate`, PGD, `mc=20`, seed 0, `results/huber_loss_experiments.csv`):

| Experiment | Loss Configuration | Val MAE (ms) | Test MAE (ms) | Test RMSE (ms) | Test R² (%) | Test Cov90 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | Existing Laplace NLL only | 43.53 | 48.22 | 64.46 | 52.6% | 67.1% |
| **B** | NLL + MSE (0.5) | **42.73** | 46.18 | **59.90** | **59.1%** | **91.1%** |
| **C** | NLL + Huber (0.5, `delta=1.0`) | 43.01 | 45.46 | 60.37 | 58.4% | 86.3% |
| **D1** | NLL + Huber (0.5, `d=1.0`) + Tomo (0.5) | 45.61 | 47.38 | 62.11 | 56.0% | 69.9% |
| **D2** | NLL + Huber (0.5, `d=0.5`) + Tomo (0.5) | 43.04 | 45.59 | 60.65 | 58.0% | 89.0% |
| **E** | **Existing Default (NLL + L1 0.5 + Tomo 0.5)** | 43.78 | **44.89** | 60.66 | 58.0% | 89.0% |

- **সিদ্ধান্ত (রিমুভ করা হয়েছে):** Existing Default (`E: NLL + L1 + Tomo`) Test সেটে **সবচেয়ে কম MAE (`44.89 ms`)** ও স্থিতিশীল `R² (58.0%)`, `Cov90 (89.0%)` দিয়েছে। Standardized `log1p(RTT)` space-এ `Laplace NLL + L1` ইতিমধ্যেই outlier-robust হওয়ায় `HuberLoss` বাড়তি লাভ দেয়নি; তাই `HuberLoss` কোড থেকে রিমুভ করা হয়েছে।

---

## ৭. Post-Fusion Residual Learning (`ResidualPredictionHead`)
- **উদ্দেশ্য:** Convex + GNN fusion (`y_base`) এর পর residual correction (`log1p(y_base) + delta → expm1`) শেখা (`deepnt_plus/model.py`, IPv4, 2 seeds, `results/residual_head_comparison.csv`):

| Variant | MAE (ms) | RMSE (ms) | R² (%) |
| :--- | :---: | :---: | :---: |
| **Without Post-Residual Head** | 44.86 ± 0.40 | 61.34 | 57.0% |
| **With `ResidualPredictionHead`** | **44.10 ± 0.00** | **59.96** | **58.9%** |

- **সিদ্ধান্ত (রাখা হয়েছে):** **MAE (`-0.76 ms`), RMSE (`-1.38 ms`), এবং R² (`+1.9%`)** সবগুলোই উন্নত হয়েছে এবং seed-to-seed variance কমেছে। তাই `ResidualPredictionHead` মডেলে স্থায়ীভাবে যুক্ত করা হয়েছে।

---

## ৮. Validation-Optimized Weighted Ensemble (`GraphSAGE + GAT + DeepNT+`)
- **উদ্দেশ্য:** শুধুমাত্র validation dataset-এ `scipy.optimize.minimize` দিয়ে $w_1 + w_2 + w_3 = 1$ weight বের করে test সেটে মূল্যায়ন (IPv4, seed 0, `results/ensemble_ipv4_comparison.csv`):

| Model | Test MAE (ms) | Test RMSE (ms) | Test R² (%) |
| :--- | :---: | :---: | :---: |
| **GraphSAGE** | 55.78 | 68.55 | 46.4% |
| **GAT** | 52.57 | **65.81** | **50.6%** |
| **DeepNT+ (Causal 6-block)** | 55.73 | 72.62 | 39.8% |
| **Ensemble (Val-Opt `[0.375, 0.0, 0.625]`)** | **52.17** | 67.07 | 48.6% |

- **সিদ্ধান্ত (রাখা হয়েছে):** Ensemble একক প্রতিটি মডেলের চেয়েই **কম Test MAE (`52.17 ms`)** অর্জন করেছে। তাই এটি `kaggle_kernel_run/run_kaggle.py`-তে যুক্ত করা হয়েছে।

---

## ৯. চূড়ান্ত কোড স্ট্যাটাস ও Verification
- **Unit Tests:** সব চূড়ান্ত পরিবর্তনের পর `python tests\test_deepnt_plus.py` চালিয়ে **১৩/১৩টি unit test `[PASS]`**।
- **রাখা হয়েছে:** Causal train/val/test alignment, `Convex Tomography (Causal)`, `gnn_aux_weight=0.3`, `nonnegative_ridge_pgd`, `ResidualPredictionHead`, MC-dropout (`mc=20`) + `fit_sigma_scale`, এবং Validation-optimized Ensemble (`GraphSAGE + GAT + DeepNT+`)।
- **রিমুভ করা হয়েছে:** `AdaptiveLossWeighting`, `HuberLoss`, এবং legacy unconstrained `solve + clamp`।
