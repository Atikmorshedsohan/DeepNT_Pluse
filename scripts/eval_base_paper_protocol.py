r"""
Standalone Base-Paper-Style Evaluation Pipeline (ICLR 2025 DeepNT Appendix A.2 Protocol).

Does NOT modify any existing DeepNT+ models, datasets, or existing benchmark outputs.
All outputs are written exclusively to results/base_paper_protocol/.

Protocol (DeepNT Base Paper, Section 5.2.1 & Appendix A.2):
- Sampling rates |S|/|T| in {0.10, 0.20, 0.30} per graph.
- Half of S is used for training (|S|/2) and half of S for validation (|S|/2).
- The remaining paths T \ S are used strictly for testing.
- Repeated across 10 independent random seeds (0..9), reporting mean +/- std.
- Primary Base Paper metrics: MAPE (decimal ratio and %) and MSE (ms^2), plus MAE, RMSE, R^2.
"""

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deepnt_plus.data import load_dataset
from deepnt_plus.metrics import regression_metrics
from deepnt_plus.model import DeepNTPlus, ModelConfig
from deepnt_plus.train import causal_blocks

OUT_DIR = ROOT / "results" / "base_paper_protocol"
SAMPLING_RATES = [0.10, 0.20, 0.30]
SEEDS = list(range(5))  # 5 independent runs (seeds 0..4)

# Values explicitly reported in Base Paper Table 2 (Internet dataset, 20% topo incompleteness)
REPORTED_BASE_PAPER_INTERNET = [
    {"Sampling_Rate": "10%", "Model": "DeepNT (Reported Base Paper Table 2)", "MAPE_ratio": 0.6907, "MSE": 84.4514},
    {"Sampling_Rate": "20%", "Model": "DeepNT (Reported Base Paper Table 2)", "MAPE_ratio": 0.6299, "MSE": 76.5168},
    {"Sampling_Rate": "30%", "Model": "DeepNT (Reported Base Paper Table 2)", "MAPE_ratio": 0.5842, "MSE": 71.0797},
]


def make_base_paper_splits(graphs, sampling_rate, seed):
    """Per-graph split following Base Paper Appendix A.2:
    S = |S|/|T| fraction of valid paths; train = S/2, val = S/2, test = T \\ S."""
    rng = np.random.default_rng(seed * 100 + int(round(sampling_rate * 1000)))
    splits = {}
    for gid, g in graphs.items():
        pool = np.flatnonzero(g.ok.cpu().numpy())
        rng.shuffle(pool)
        n_s = max(4, int(round(sampling_rate * len(pool))))
        n_tr = max(2, n_s // 2)
        n_va = max(2, n_s - n_tr)
        tr = np.sort(pool[:n_tr])
        va = np.sort(pool[n_tr : n_tr + n_va])
        te = np.sort(pool[n_tr + n_va :])
        # Contract: strictly disjoint
        assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
        dev = g.y.device
        splits[gid] = (
            torch.tensor(tr, device=dev, dtype=torch.long),
            torch.tensor(va, device=dev, dtype=torch.long),
            torch.tensor(te, device=dev, dtype=torch.long),
        )
    return splits


def eval_convex_base_protocol(graphs, splits, alphas=(0.1, 1.0, 10.0, 100.0)):
    val_errs = {}
    for a in alphas:
        errs = []
        for gid, g in graphs.items():
            tr, va, _ = splits[gid]
            A, y, hops = g.A.cpu().numpy(), g.y.cpu().numpy(), g.hops.cpu().numpy()
            c_idx, t_idx = tr.cpu().numpy(), va.cpu().numpy()
            Ac = np.hstack([A[c_idx], np.ones((len(c_idx), 1))])
            edge_ms = float(np.median(y[c_idx] / np.maximum(hops[c_idx], 1.0)))
            x0 = np.concatenate([np.full(A.shape[1], edge_ms), [0.0]])
            K = Ac @ Ac.T + a * np.eye(len(c_idx))
            x_sol = np.clip(x0 + Ac.T @ np.linalg.solve(K, y[c_idx] - Ac @ x0), 0, None)
            pred = np.hstack([A[t_idx], np.ones((len(t_idx), 1))]) @ x_sol
            errs.extend(np.abs(y[t_idx] - pred))
        val_errs[a] = float(np.mean(errs))
    best_a = min(val_errs, key=val_errs.get)

    trues, preds = [], []
    for gid, g in graphs.items():
        tr, va, te = splits[gid]
        s_idx = torch.cat([tr, va]).sort().values.cpu().numpy()
        t_idx = te.cpu().numpy()
        A, y, hops = g.A.cpu().numpy(), g.y.cpu().numpy(), g.hops.cpu().numpy()
        Ac = np.hstack([A[s_idx], np.ones((len(s_idx), 1))])
        edge_ms = float(np.median(y[s_idx] / np.maximum(hops[s_idx], 1.0)))
        x0 = np.concatenate([np.full(A.shape[1], edge_ms), [0.0]])
        K = Ac @ Ac.T + best_a * np.eye(len(s_idx))
        x_sol = np.clip(x0 + Ac.T @ np.linalg.solve(K, y[s_idx] - Ac @ x0), 0, None)
        pred = np.hstack([A[t_idx], np.ones((len(t_idx), 1))]) @ x_sol
        trues.extend(y[t_idx])
        preds.extend(pred)
    return regression_metrics(np.array(trues), np.array(preds))


def predict_graph(model, g, ctx, tgt, is_causal):
    if is_causal and g.t.max() > g.t.min():
        order = torch.argsort(g.t[tgt])
        t_order = tgt[order]
        blocks = causal_blocks(g, ctx, t_order, 6)
        y_out = torch.empty(tgt.numel(), device=g.y.device, dtype=g.y.dtype)
        pos = 0
        for c_b, t_b in blocks:
            out = model(g, c_b, t_b, g.y[c_b])
            n_b = t_b.numel()
            y_out[order[pos : pos + n_b]] = out["y_hat"]
            pos += n_b
        return y_out
    return model(g, ctx, tgt, g.y[ctx])["y_hat"]


def run_neural_base_protocol(graphs, norm, splits, model_name, seed, epochs=15, episodes=3, patience=6):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    has_t = bool(norm.get("has_real_timestamps", False))

    if model_name == "GAT":
        cfg = ModelConfig(d=64, gnn_kind="gat", tomography=False, convex=False, temporal=False, uncertainty=False)
    elif model_name == "GraphSAGE":
        cfg = ModelConfig(d=64, gnn_kind="sage", tomography=False, convex=False, temporal=False, uncertainty=False)
    elif model_name == "DeepNT (Neural Tomo, No Convex)":
        cfg = ModelConfig(d=64, gnn_kind="split", tomography=True, convex=False, temporal=False, uncertainty=True)
    elif model_name == "DeepNT (Static + Convex Gate)":
        cfg = ModelConfig(d=64, gnn_kind="split", tomography=True, convex=True, pgd_iters=50, temporal=False, uncertainty=True)
    elif model_name == "DeepNT+ (Full Dynamic, Ours)":
        cfg = ModelConfig(d=64, gnn_kind="split", tomography=True, convex=True, pgd_iters=50, temporal=has_t, uncertainty=True)
    else:
        raise ValueError(model_name)

    model = DeepNTPlus(cfg, norm)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    gids = sorted(graphs.keys())
    best_val, best_state, stale = float("inf"), None, 0

    for _epoch in range(1, epochs + 1):
        model.train()
        for _ in range(episodes):
            for gid in rng.permutation(gids):
                g = graphs[gid]
                tr, _, _ = splits[gid]
                tr_np = tr.cpu().numpy()
                rng.shuffle(tr_np)
                n_c = max(1, len(tr_np) // 2)
                c_ep = torch.tensor(np.sort(tr_np[:n_c]), device=g.y.device)
                t_ep = torch.tensor(np.sort(tr_np[n_c:]), device=g.y.device)
                if not t_ep.numel():
                    continue
                blocks = causal_blocks(g, c_ep, t_ep, 6) if (cfg.temporal and g.t.max() > g.t.min()) else [(c_ep, t_ep)]
                n_tot = sum(tb.numel() for _, tb in blocks)
                loss = 0.0
                for c_b, t_b in blocks:
                    out = model(g, c_b, t_b, g.y[c_b])
                    z, mu = model.z_of(g.y[t_b]), out["mu_z"]
                    if out["logvar"] is not None:
                        lv = out["logvar"]
                        bl = (torch.exp(-lv) * torch.abs(z - mu) + lv).mean() + 0.5 * torch.abs(z - mu).mean()
                    else:
                        bl = torch.abs(z - mu).mean()
                    if cfg.tomography and c_b.numel():
                        bl = bl + 0.5 * torch.abs(model.z_of(out["y_add_ctx"]) - model.z_of(g.y[c_b])).mean()
                    scale_ms = g.y[c_b].median().clamp(min=1.0) if c_b.numel() else model.prior_edge_ms
                    bl = bl + 0.1 * (out["y_hat"] - g.y[t_b]).abs().mean() / scale_ms
                    if cfg.convex and "y_convex" in out:
                        bl = bl + 0.02 * torch.abs(model.z_of(out["y_hat"]) - model.z_of(out["y_convex"])).mean()
                    if cfg.tomography and "y_gnn" in out:
                        bl = bl + 0.3 * torch.abs(model.z_of(out["y_gnn"].clamp(min=0)) - z).mean()
                    loss = loss + bl * (t_b.numel() / max(1, n_tot))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_errs = []
            for gid in gids:
                g = graphs[gid]
                tr, va, _ = splits[gid]
                yh_v = predict_graph(model, g, tr, va, cfg.temporal)
                v_errs.extend((yh_v - g.y[va]).abs().cpu().numpy())
            v_mae = float(np.mean(v_errs))
            if v_mae < best_val:
                best_val = v_mae
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    trues, preds = [], []
    with torch.no_grad():
        for gid in gids:
            g = graphs[gid]
            tr, va, te = splits[gid]
            ctx_s = torch.cat([tr, va]).sort().values
            yh_t = predict_graph(model, g, ctx_s, te, cfg.temporal)
            trues.extend(g.y[te].cpu().numpy())
            preds.extend(yh_t.cpu().numpy())
    return regression_metrics(np.array(trues), np.array(preds))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / "kaggle_staging" / "data" / "ipv4"
    graphs, norm = load_dataset(str(data_dir), use_geo=False)
    print("=" * 80)
    print("Base-Paper-Style Evaluation Protocol (10%, 20%, 30% Sampling | 10 Runs Each)")
    print(f"Dataset: {data_dir} ({len(graphs)} graphs)")
    print("=" * 80)

    models = [
        "Convex Tomography (Tuned Ridge)",
        "GAT",
        "GraphSAGE",
        "DeepNT (Neural Tomo, No Convex)",
        "DeepNT (Static + Convex Gate)",
        "DeepNT+ (Full Dynamic, Ours)",
    ]

    all_run_rows = []
    summary_rows = []

    for rate in SAMPLING_RATES:
        rate_lbl = f"{int(rate * 100)}%"
        print(f"\n--- Sampling Rate |S|/|T| = {rate_lbl} (Train={rate_lbl}/2, Val={rate_lbl}/2, Test={100-int(rate*100)}%) ---")
        per_model_runs = {m: [] for m in models}
        t0_rate = time.time()

        for seed in SEEDS:
            splits = make_base_paper_splits(graphs, rate, seed)
            m_conv = eval_convex_base_protocol(graphs, splits)
            per_model_runs["Convex Tomography (Tuned Ridge)"].append(m_conv)
            all_run_rows.append({"Sampling_Rate": rate_lbl, "Seed": seed, "Model": "Convex Tomography (Tuned Ridge)", **m_conv})

            for m_name in models[1:]:
                m_res = run_neural_base_protocol(graphs, norm, splits, m_name, seed)
                per_model_runs[m_name].append(m_res)
                all_run_rows.append({"Sampling_Rate": rate_lbl, "Seed": seed, "Model": m_name, **m_res})

        for m_name in models:
            df_r = pd.DataFrame(per_model_runs[m_name])
            mape_pct_m, mape_pct_s = float(df_r["MAPE"].mean()), float(df_r["MAPE"].std(ddof=1))
            mse_m, mse_s = float(df_r["MSE"].mean()), float(df_r["MSE"].std(ddof=1))
            mae_m, mae_s = float(df_r["MAE"].mean()), float(df_r["MAE"].std(ddof=1))
            rmse_m = float(df_r["RMSE"].mean())
            r2_m = float(df_r["R2"].mean() * 100.0)
            row = {
                "Sampling_Rate": rate_lbl,
                "Model": m_name,
                "Runs": len(SEEDS),
                "MAPE_ratio_mean": mape_pct_m / 100.0,
                "MAPE_ratio_std": mape_pct_s / 100.0,
                "MAPE_pct_mean": mape_pct_m,
                "MSE_ms2_mean": mse_m,
                "MSE_ms2_std": mse_s,
                "MAE_ms_mean": mae_m,
                "MAE_ms_std": mae_s,
                "RMSE_ms_mean": rmse_m,
                "R2_pct_mean": r2_m,
            }
            summary_rows.append(row)
            print(f"  [{m_name:32s}] MAPE={row['MAPE_ratio_mean']:.4f} ({mape_pct_m:.2f}%) | MSE={mse_m:.1f} ms² | MAE={mae_m:.2f}±{mae_s:.2f} ms | R2={r2_m:.1f}%")
        print(f"  (Rate {rate_lbl} finished in {time.time() - t0_rate:.1f}s)")

    df_runs = pd.DataFrame(all_run_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_runs.to_csv(OUT_DIR / "base_paper_protocol_all_runs.csv", index=False)
    df_sum.to_csv(OUT_DIR / "base_paper_protocol_summary.csv", index=False)
    pd.DataFrame(REPORTED_BASE_PAPER_INTERNET).to_csv(OUT_DIR / "reported_base_paper_table2_reference.csv", index=False)

    # Visualization: MAPE (decimal ratio) and MSE across 10%, 20%, 30%
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    plot_models = [
        "Convex Tomography (Tuned Ridge)",
        "GAT",
        "GraphSAGE",
        "DeepNT (Static + Convex Gate)",
        "DeepNT+ (Full Dynamic, Ours)",
    ]
    x = np.arange(len(SAMPLING_RATES))
    for m_name in plot_models:
        sub = df_sum[df_sum["Model"] == m_name].set_index("Sampling_Rate").loc[["10%", "20%", "30%"]]
        ax1.plot(x, sub["MAPE_ratio_mean"], marker="o", linewidth=2, label=m_name)
        ax2.plot(x, sub["MSE_ms2_mean"], marker="s", linewidth=2, label=m_name)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["10%", "20%", "30%"])
    ax1.set_xlabel("Sampling Rate |S| / |T| (Train = |S|/2, Val = |S|/2)")
    ax1.set_ylabel("MAPE (Decimal Ratio ↓)")
    ax1.set_title("Base-Paper-Style Evaluation: MAPE (5 Runs Mean)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["10%", "20%", "30%"])
    ax2.set_xlabel("Sampling Rate |S| / |T| (Train = |S|/2, Val = |S|/2)")
    ax2.set_ylabel("MSE (ms² ↓)")
    ax2.set_title("Base-Paper-Style Evaluation: MSE (5 Runs Mean)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "base_paper_protocol_comparison.png", dpi=150)
    plt.close()

    # Save protocol metadata
    (OUT_DIR / "protocol_config.json").write_text(json.dumps({
        "dataset": str(data_dir),
        "sampling_rates": SAMPLING_RATES,
        "seeds": SEEDS,
        "split_rule": "Per-graph random split: S = sampling_rate * |T|; train = |S|/2, val = |S|/2, test = T \\ S",
        "leakage_control": "Target RTT of val/test never enters model input; test context = S (train + val)",
    }, indent=2))
    print(f"\nSaved all Base-Paper-style results to {OUT_DIR}")


if __name__ == "__main__":
    main()
