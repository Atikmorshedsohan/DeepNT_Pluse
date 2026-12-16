import sys
import os
import time
import math
from pathlib import Path
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm as _norm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 80)
print("🛡️ KAGGLE GPU AUTHENTIC BENCHMARK SUITE: 100% LEAKAGE-FREE EVALUATION")
print("   (Zero Geographical Distance, Pure Topological & Traffic Features Only)")
print("=" * 80)
print(f"PyTorch Version : {torch.__version__}")
cuda_avail = torch.cuda.is_available()
print(f"CUDA Available  : {cuda_avail}")
device = torch.device("cuda:0" if cuda_avail else "cpu")
if cuda_avail:
    print(f"GPU Accelerator : {torch.cuda.get_device_name(0)}")
    print(f"Total GPU VRAM  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
print("=" * 80)

# 1. Locate dataset
found_root = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "deepnt_plus" in dirs and "data" in dirs:
        found_root = Path(root)
        break

if not found_root:
    for root, dirs, files in os.walk("."):
        if "deepnt_plus" in dirs and "data" in dirs:
            found_root = Path(root)
            break

if not found_root:
    found_root = Path("/kaggle/input/datasets/atikmorshedsohan/deepnt-plus-network-tomography-suite")

print(f"✅ Authentic Suite Root: {found_root}")
sys.path.insert(0, str(found_root))

from deepnt_plus import data, layers
from deepnt_plus.metrics import fit_sigma_scale, calibration_metrics
from deepnt_plus.model import DeepNTPlus, ModelConfig
from deepnt_plus.train import enable_mc_dropout
from deepnt_plus.tgn import TemporalBranch

# 2. Authentic Graph Loader (Unified directly from deepnt_plus.data)
load_authentic_graphs = data.load_dataset

# 3. GPU In-Memory Graph Caching (eliminates per-episode dense A matrix PCIe copy overhead)
def cache_graphs_on_device(graphs, target_device):
    cached = {}
    for gid, g in graphs.items():
        cached[gid] = data.GraphData(**{
            k: v.to(target_device) if isinstance(v, torch.Tensor) else v
            for k, v in g.__dict__.items()
        })
    return cached

# 4. Fair Tuned Convex Baseline (Validation-Tuned Residual Ridge with Edge Prior)
def evaluate_convex(graphs, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0), causal=False, n_blocks=6, anchor='edge'):
    """Fair classical / causal convex tomography baseline:
    Regularizes toward the observed context median per-edge delay x0 (warm start) or median-anchored deviation.
    Tuned over alpha grid on the validation split, then evaluated on the test split."""
    val_graphs = [g for g in graphs.values() if g.split == 'val']
    test_graphs = [g for g in graphs.values() if g.split == 'test']

    def solve_graph(g, alpha, is_causal):
        ctx = torch.nonzero(g.observed & g.ok).squeeze(-1)
        tgt = torch.nonzero(~g.observed & g.ok).squeeze(-1)
        A = g.A.cpu().numpy()
        y = g.y.cpu().numpy()
        hops = g.hops.cpu().numpy()

        if not is_causal:
            c_idx = ctx.cpu().numpy()
            t_idx = tgt.cpu().numpy()
            if len(c_idx) == 0:
                med = float(np.median(y[c_idx])) if len(c_idx) else 50.0
                return t_idx, np.full(len(t_idx), med)

            if anchor == 'median':
                med = float(np.median(y[c_idx]))
                Ac = A[c_idx]
                resid = y[c_idx] - med
                K = Ac @ Ac.T + alpha * np.eye(len(c_idx))
                x_ref = Ac.T @ np.linalg.solve(K, resid)
                return t_idx, np.clip(med + A[t_idx] @ x_ref, 0, None)

            Ac = np.hstack([A[c_idx], np.ones((len(c_idx), 1))])
            edge_ms = float(np.median(y[c_idx] / np.maximum(hops[c_idx], 1.0)))
            x0 = np.concatenate([np.full(A.shape[1], edge_ms), [0.0]])
            resid = y[c_idx] - Ac @ x0
            K = Ac @ Ac.T + alpha * np.eye(len(c_idx))
            x_sol = np.clip(x0 + Ac.T @ np.linalg.solve(K, resid), 0, None)
            At = np.hstack([A[t_idx], np.ones((len(t_idx), 1))])
            return t_idx, At @ x_sol
        else:
            t_order = tgt[torch.argsort(g.t[tgt])]
            all_t, all_p = [], []
            for chunk in torch.tensor_split(t_order, n_blocks):
                if not chunk.numel():
                    continue
                c_sub = ctx[g.t[ctx] < g.t[chunk].min()].cpu().numpy()
                t_sub = chunk.cpu().numpy()
                all_t.extend(t_sub)
                if len(c_sub) == 0:
                    med = float(np.median(y[ctx.cpu().numpy()])) if ctx.numel() else 50.0
                    all_p.extend(np.full(len(t_sub), med))
                else:
                    Ac = np.hstack([A[c_sub], np.ones((len(c_sub), 1))])
                    edge_ms = float(np.median(y[c_sub] / np.maximum(hops[c_sub], 1.0)))
                    x0 = np.concatenate([np.full(A.shape[1], edge_ms), [0.0]])
                    resid = y[c_sub] - Ac @ x0
                    K = Ac @ Ac.T + alpha * np.eye(len(c_sub))
                    x_sol = np.clip(x0 + Ac.T @ np.linalg.solve(K, resid), 0, None)
                    At = np.hstack([A[t_sub], np.ones((len(t_sub), 1))])
                    all_p.extend(At @ x_sol)
            return np.array(all_t), np.array(all_p)

    # 1. Validation Tuning
    val_errors = {}
    for a in alphas:
        errs = []
        for g in val_graphs:
            t_idx, y_pred = solve_graph(g, a, causal)
            errs.extend(np.abs(g.y[t_idx].cpu().numpy() - y_pred))
        val_errors[a] = float(np.mean(errs)) if errs else float('inf')

    best_alpha = min(val_errors, key=val_errors.get)

    # 2. Test Evaluation with best alpha
    trues, preds = [], []
    for g in test_graphs:
        t_idx, y_pred = solve_graph(g, best_alpha, causal)
        trues.extend(g.y[t_idx].cpu().numpy())
        preds.extend(y_pred)

    y_t, y_p = np.array(trues), np.array(preds)
    abs_err = np.abs(y_t - y_p)
    mse = float(np.mean(abs_err**2))
    ss_tot = np.sum((y_t - np.mean(y_t))**2)
    return {
        'MAE': float(np.mean(abs_err)),
        'MSE': mse,
        'RMSE': float(np.sqrt(mse)),
        'MAPE': float(np.mean(abs_err / np.maximum(np.abs(y_t), 1e-5)) * 100),
        'R2': float(1.0 - np.sum(abs_err**2) / (ss_tot if ss_tot > 0 else 1.0)),
        'MdAPE': float(np.median(abs_err / np.maximum(y_t, 1e-5)) * 100),
        'best_alpha': best_alpha,
        'val_MAE': val_errors[best_alpha]
    }

# 5. Non-Graph Baselines (Median, Hop-count with Intercept)
def evaluate_simple_baselines(graphs):
    train_y = np.concatenate([g.y[g.ok & g.observed].cpu().numpy() for g in graphs.values() if g.split == 'train'])
    train_hops = np.concatenate([g.hops[g.ok & g.observed].cpu().numpy() for g in graphs.values() if g.split == 'train'])
    test_y = np.concatenate([g.y[~g.observed & g.ok].cpu().numpy() for g in graphs.values() if g.split == 'test'])
    test_hops = np.concatenate([g.hops[~g.observed & g.ok].cpu().numpy() for g in graphs.values() if g.split == 'test'])

    ss_tot = np.sum((test_y - np.mean(test_y))**2)

    def _reg_stats(y_true, y_pred):
        e = np.abs(y_true - y_pred)
        mse_v = float(np.mean(e ** 2))
        return {
            'MAE': float(np.mean(e)),
            'MSE': mse_v,
            'RMSE': float(np.sqrt(mse_v)),
            'MAPE': float(np.mean(e / np.maximum(np.abs(y_true), 1e-5)) * 100),
            'R2': float(1.0 - np.sum(e ** 2) / ss_tot) if ss_tot > 0 else float('nan'),
        }

    # 1. Median (global train) & Graph context median (per-graph observed)
    med = float(np.median(train_y))
    res_med = _reg_stats(test_y, np.full_like(test_y, med))

    g_med_preds = []
    for g in graphs.values():
        if g.split != 'test':
            continue
        ctx_m = g.observed & g.ok
        tgt_m = (~g.observed) & g.ok
        gm = float(np.median(g.y[ctx_m].cpu().numpy())) if ctx_m.any() else med
        g_med_preds.append(np.full(int(tgt_m.sum()), gm))
    g_med_arr = np.concatenate(g_med_preds) if g_med_preds else np.array([])
    res_gmed = _reg_stats(test_y, g_med_arr) if len(g_med_arr) else res_med

    # 2. Hop-count regression with INTERCEPT (y = w1 * hops + w0)
    X_train_hop = np.stack([train_hops, np.ones_like(train_hops)], axis=1)
    params, _, _, _ = np.linalg.lstsq(X_train_hop, train_y, rcond=None)
    pred_hop = np.clip(test_hops * params[0] + params[1], 0, None)
    res_hop = _reg_stats(test_y, pred_hop)
    res_hop.update({'slope': float(params[0]), 'intercept': float(params[1])})

    return {
        'Median': res_med,
        'Graph context median': res_gmed,
        'Hop-count (Linear w/ Intercept)': res_hop,
    }

# 6. Authentic Training & Evaluation Engine (with GPU Graph Caching & 5 Seeds)
def train_and_eval_authentic(graphs_cached, norm, model_name='DeepNT+ (Full Dynamic, Ours)',
                             epochs=100, episodes_per_graph=6, patience=20, seeds=[0, 1, 2, 3, 4], loss_type='laplace', anchor='edge'):
    """Trains and evaluates models using authentic library architecture,
    caching graphs on GPU to avoid PCIe bottleneck, with full 5-seed evaluation."""
    seed_metrics = []
    final_preds, final_trues, final_sigmas = [], [], []
    all_val_preds, all_test_preds, val_trues_ref = [], [], None

    # Map model name to ModelConfig
    use_pref = bool(norm.get('has_prefix', False))
    use_pgeo = bool(norm.get('has_path_geo', False))
    pgd_steps = 40 if use_pref else 100
    if model_name == 'DeepNT+ (Full Dynamic, Ours)':
        cfg = ModelConfig(d=64, gnn_kind='split', tomography=True, convex=True, pgd_iters=pgd_steps, anchor=anchor, temporal=True, use_prefix=use_pref, use_geo=use_pgeo, uncertainty=True)
    elif model_name == 'DeepNT (Static + Convex Gate)':
        cfg = ModelConfig(d=64, gnn_kind='split', tomography=True, convex=True, pgd_iters=pgd_steps, anchor=anchor, temporal=False, use_prefix=use_pref, use_geo=use_pgeo, uncertainty=True)
    elif model_name == 'DeepNT (Neural Tomo, No Convex)':
        cfg = ModelConfig(d=64, gnn_kind='split', tomography=True, convex=False, anchor=anchor, temporal=False, use_prefix=use_pref, use_geo=use_pgeo, uncertainty=True)
    elif model_name == 'GAT':
        cfg = ModelConfig(d=64, gnn_kind='gat', tomography=False, convex=False, temporal=False, uncertainty=False)
    elif model_name == 'GraphSAGE':
        cfg = ModelConfig(d=64, gnn_kind='sage', tomography=False, convex=False, temporal=False, uncertainty=False)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    train_ids = [k for k, g in graphs_cached.items() if g.split == 'train']
    val_ids = [k for k, g in graphs_cached.items() if g.split == 'val']
    test_ids = [k for k, g in graphs_cached.items() if g.split == 'test']

    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        model = DeepNTPlus(cfg, norm).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        def _block_sigma(g, c_b, t_b, out_det, mc=0):
            if out_det['logvar'] is None or model.var_head is None:
                return None
            if mc > 0 and model.var_head is not None:
                enable_mc_dropout(model)
                passes = [model(g, c_b, t_b, g.y[c_b]) for _ in range(mc)]
                model.eval()
                var_epi = torch.stack([p['mu_z'] for p in passes]).var(0)
                var_alea = torch.stack([2.0 * torch.exp(2.0 * p['logvar']) for p in passes]).mean(0)
                return torch.sqrt((var_epi + var_alea).clamp(min=1e-12)) * model.log_rtt_std
            return np.sqrt(2.0) * torch.exp(out_det['logvar']) * model.log_rtt_std

        def predict_ordered(g, ctx, tgt, mc=0):
            if cfg.temporal and g.t.max() > g.t.min():
                order = torch.argsort(g.t[tgt])
                t_order = tgt[order]
                blocks = [(ctx[g.t[ctx] < g.t[ch].min()], ch) for ch in torch.tensor_split(t_order, 6) if ch.numel()]
                y_out = torch.empty(tgt.numel(), device=device, dtype=g.y.dtype)
                s_out = torch.empty(tgt.numel(), device=device, dtype=g.y.dtype)
                pos = 0
                has_sig = False
                for c_b, t_b in blocks:
                    out = model(g, c_b, t_b, g.y[c_b])
                    n_b = t_b.numel()
                    y_out[order[pos:pos + n_b]] = out['y_hat']
                    sig_b = _block_sigma(g, c_b, t_b, out, mc=mc)
                    if sig_b is not None:
                        has_sig = True
                        s_out[order[pos:pos + n_b]] = sig_b
                    pos += n_b
                return y_out, (s_out if has_sig else None)
            out = model(g, ctx, tgt, g.y[ctx])
            sig = _block_sigma(g, ctx, tgt, out, mc=mc)
            return out['y_hat'], sig

        best_val, best_state, stale = float('inf'), None, 0

        for epoch in range(1, epochs + 1):
            model.train()
            for _ in range(episodes_per_graph):
                for gid in rng.permutation(train_ids):
                    g = graphs_cached[gid]
                    pool = np.flatnonzero(g.ok.cpu().numpy())
                    rng.shuffle(pool)
                    n_ctx = max(2, int(round(rng.uniform(0.25, 0.55) * len(pool))))
                    ctx = torch.tensor(np.sort(pool[:n_ctx]), device=device)
                    tgt = torch.tensor(np.sort(pool[n_ctx:]), device=device)

                    if cfg.temporal and g.t.max() > g.t.min():
                        t_order = tgt[torch.argsort(g.t[tgt])]
                        blocks = [(ctx[g.t[ctx] < g.t[ch].min()], ch) for ch in torch.tensor_split(t_order, 6) if ch.numel()]
                    else:
                        blocks = [(ctx, tgt)]

                    n_tot_t = sum(t_b.numel() for _, t_b in blocks)
                    loss = 0.0
                    for c_b, t_b in blocks:
                        out = model(g, c_b, t_b, g.y[c_b])
                        z, mu = model.z_of(g.y[t_b]), out['mu_z']
                        if out['logvar'] is not None:
                            lv = out['logvar']
                            b_loss = (torch.exp(-lv) * torch.abs(z - mu) + lv).mean() + 0.5 * torch.abs(z - mu).mean()
                        else:
                            b_loss = torch.abs(z - mu).mean()
                        if model.cfg.tomography and c_b.numel():
                            b_loss = b_loss + 0.5 * torch.abs(model.z_of(out['y_add_ctx']) - model.z_of(g.y[c_b])).mean()
                        scale_ms = g.y[c_b].median().clamp(min=1.0) if c_b.numel() else model.prior_edge_ms
                        b_loss = b_loss + 0.1 * (out['y_hat'] - g.y[t_b]).abs().mean() / scale_ms
                        if model.cfg.convex and 'y_convex' in out:
                            b_loss = b_loss + 0.02 * torch.abs(model.z_of(out['y_hat']) - model.z_of(out['y_convex'])).mean()
                        if model.cfg.tomography and 'y_gnn' in out:
                            b_loss = b_loss + 0.3 * torch.abs(model.z_of(out['y_gnn'].clamp(min=0)) - z).mean()
                        loss = loss + b_loss * (t_b.numel() / max(1, n_tot_t))

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            sched.step()

            # Multi-mask smoothed validation (causal blocks when cfg.temporal is True)
            model.eval()
            with torch.no_grad():
                val_maes = []
                for gid in val_ids:
                    g = graphs_cached[gid]
                    ctx = torch.nonzero(g.observed & g.ok).squeeze(-1)
                    tgt = torch.nonzero(~g.observed & g.ok).squeeze(-1)
                    y_hat_v, _ = predict_ordered(g, ctx, tgt)
                    val_maes.append((y_hat_v - g.y[tgt]).abs().mean().item())

                    v_pool = np.flatnonzero(g.ok.cpu().numpy())
                    val_rng = np.random.default_rng(3000 + epoch)
                    for _ in range(2):
                        val_rng.shuffle(v_pool)
                        v_n_ctx = max(2, int(round(val_rng.uniform(0.25, 0.55) * len(v_pool))))
                        v_ctx = torch.tensor(np.sort(v_pool[:v_n_ctx]), device=device)
                        v_tgt = torch.tensor(np.sort(v_pool[v_n_ctx:]), device=device)
                        y_hat_m, _ = predict_ordered(g, v_ctx, v_tgt)
                        val_maes.append((y_hat_m - g.y[v_tgt]).abs().mean().item())

                mean_val = float(np.mean(val_maes)) if val_maes else float('inf')
                if mean_val < best_val:
                    best_val = mean_val
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    stale = 0
                else:
                    stale += 1
                    if stale >= patience:
                        break

        # Evaluate best checkpoint: calibrate sigma on val (MC-dropout + conformal), then evaluate test
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            sigma_scale = 1.0
            v_trues, v_preds, v_sigmas = [], [], []
            if val_ids:
                mc_val = 20 if model.var_head is not None else 0
                for gid in val_ids:
                    g = graphs_cached[gid]
                    ctx = torch.nonzero(g.observed & g.ok).squeeze(-1)
                    tgt = torch.nonzero(~g.observed & g.ok).squeeze(-1)
                    yh_v, sig_v = predict_ordered(g, ctx, tgt, mc=mc_val)
                    v_trues.extend(g.y[tgt].cpu().numpy())
                    v_preds.extend(yh_v.cpu().numpy())
                    if sig_v is not None:
                        v_sigmas.extend(sig_v.cpu().numpy())
                if v_sigmas:
                    v_mu = np.log1p(np.clip(np.array(v_preds), 0, None))
                    sigma_scale = fit_sigma_scale(v_trues, v_mu, v_sigmas, dist='laplace', target_level=0.90)
                if val_trues_ref is None:
                    val_trues_ref = np.array(v_trues)
                all_val_preds.append(np.array(v_preds))

            s_preds, s_trues, s_sigmas, s_disjoint_err, s_unfilt_err = [], [], [], [], []
            for gid in test_ids:
                g = graphs_cached[gid]
                ctx = torch.nonzero(g.observed & g.ok).squeeze(-1)
                tgt = torch.nonzero(~g.observed & g.ok).squeeze(-1)
                y_hat_t, sig_t = predict_ordered(g, ctx, tgt, mc=20)
                s_preds.extend(y_hat_t.cpu().numpy())
                s_trues.extend(g.y[tgt].cpu().numpy())
                if g.path_prefix_ids is not None:
                    unseen_p = (g.path_prefix_ids[tgt, 0] == 0).cpu().numpy()
                    if unseen_p.any():
                        s_disjoint_err.extend(np.abs(y_hat_t.cpu().numpy()[unseen_p] - g.y[tgt].cpu().numpy()[unseen_p]))
                tgt_all = torch.nonzero(~g.observed).squeeze(-1)
                if tgt_all.numel() > tgt.numel():
                    y_hat_all, _ = predict_ordered(g, ctx, tgt_all)
                    s_unfilt_err.extend((y_hat_all - g.y[tgt_all]).abs().cpu().numpy())

                if sig_t is not None:
                    s_sigmas.extend((sig_t * sigma_scale).cpu().numpy())

            y_t, y_p = np.array(s_trues), np.array(s_preds)
            abs_err = np.abs(y_t - y_p)
            rel_err = abs_err / np.maximum(y_t, 1e-5)
            mae = float(np.mean(abs_err))
            mse = float(np.mean(abs_err**2))
            rmse = float(np.sqrt(mse))
            mape = float(np.mean(rel_err) * 100)
            ss_tot = np.sum((y_t - np.mean(y_t))**2)
            r2 = float(1.0 - np.sum(abs_err**2) / (ss_tot if ss_tot > 0 else 1.0))
            mdape = float(np.median(rel_err) * 100)

            cov90, ece, nll, mpiw90 = np.nan, np.nan, np.nan, np.nan
            if s_sigmas:
                mu = np.log1p(np.clip(y_p, 0, None))
                cal = calibration_metrics(y_t, mu, np.array(s_sigmas), dist='laplace')
                cov90 = cal['coverage_90']
                ece = cal['ECE_reg']
                nll = cal['NLL']
                mpiw90 = cal['MPIW_90_ms']

            seed_metrics.append({
                'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'R2': r2, 'MdAPE': mdape,
                'Cov90': cov90, 'ECE': ece, 'NLL': nll, 'MPIW_90_ms': mpiw90,
                'Disjoint_MAE': float(np.mean(s_disjoint_err)) if s_disjoint_err else np.nan,
                'Unfiltered_MAE': float(np.mean(s_unfilt_err)) if s_unfilt_err else mae,
            })
            if seed == seeds[0]:
                final_preds, final_trues, final_sigmas = s_preds, s_trues, s_sigmas
            all_test_preds.append(np.array(s_preds))

    df_m = pd.DataFrame(seed_metrics)
    return {
        'MAE_mean': df_m['MAE'].mean(), 'MAE_std': df_m['MAE'].std() if len(df_m) > 1 else 0.0,
        'Disjoint_MAE_mean': df_m['Disjoint_MAE'].mean(),
        'Unfiltered_MAE_mean': df_m['Unfiltered_MAE'].mean(),
        'MSE_mean': df_m['MSE'].mean(), 'MSE_std': df_m['MSE'].std() if len(df_m) > 1 else 0.0,
        'RMSE_mean': df_m['RMSE'].mean(), 'RMSE_std': df_m['RMSE'].std() if len(df_m) > 1 else 0.0,
        'MAPE_mean': df_m['MAPE'].mean(), 'MAPE_std': df_m['MAPE'].std() if len(df_m) > 1 else 0.0,
        'R2_mean': df_m['R2'].mean(), 'R2_std': df_m['R2'].std() if len(df_m) > 1 else 0.0,
        'MdAPE_mean': df_m['MdAPE'].mean(),
        'Cov90_mean': df_m['Cov90'].mean(),
        'ECE_mean': df_m['ECE'].mean(),
        'NLL_mean': df_m['NLL'].mean(),
        'MPIW_90_ms_mean': df_m['MPIW_90_ms'].mean(),
        'trues': final_trues, 'preds': final_preds, 'sigmas': final_sigmas,
        'val_trues': val_trues_ref,
        'val_preds': np.mean(all_val_preds, axis=0) if all_val_preds else None,
        'test_preds_mean': np.mean(all_test_preds, axis=0) if all_test_preds else None,
    }

# 7. Execute Authentic Benchmark Suite
def main():
    datasets = [
        ('IPv4 (Expanded Max, Pure)', found_root / 'data' / 'ipv4', False),
        ('IPv6 (10-Graphs 41k, Proper)', found_root / 'data' / 'ipv6', False),
    ]

    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("results_10graphs_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_suite_start = time.time()
    summary_rows = []
    scatter_records = {}
    calibration_records = {}
    EVAL_SEEDS = [0, 1, 2]  # 3-seed fast GPU evaluation (completes well under 30h quota)

    for name, path, use_geo in datasets:
        if not path.exists():
            print(f"⚠️ Skipping {name}: path {path} not found")
            continue
        track_label = "GeoLite2 Side-Information Track (use_geo=True)" if use_geo else "Pure Structural Zero-Geo Track (use_geo=False)"
        print(f"\n{'='*75}")
        print(f"🌟 EVALUATING DATASET: {name} | {track_label}")
        print(f"{'='*75}")

        graphs, norm = load_authentic_graphs(path, use_geo=use_geo)
        print(f"   edge_dim={norm['edge_dim']} | has_real_timestamps={norm['has_real_timestamps']}")
        graphs_cached = cache_graphs_on_device(graphs, device)
        has_temporal = norm.get('has_real_timestamps', False)

        if not has_temporal:
            print("⚠️ [Dataset Notice]: This dataset lacks fine-grained synchronized traceroute timestamps.")
            print("   In accordance with thesis methodology, it is evaluated strictly under static/non-causal regime")
            print("   to prevent artificial temporal artifacts.")

        # 1. Non-Graph Baselines
        simples = evaluate_simple_baselines(graphs)
        for s_name, s_res in simples.items():
            print(f"  [{s_name:32s}] MAE: {s_res['MAE']:.2f} ms | RMSE: {s_res['RMSE']:.2f} ms | MSE: {s_res['MSE']:.1f} ms² | MAPE: {s_res['MAPE']:.1f}% | R2: {s_res['R2']*100:.1f}%")
            summary_rows.append({
                'Dataset': name, 'Model': s_name, 'Family': 'Non-Graph',
                'MAE': s_res['MAE'], 'MAE_std': 0.0, 'RMSE': s_res['RMSE'], 'MSE': s_res['MSE'],
                'MAPE': s_res['MAPE'], 'R2': s_res['R2']*100, 'Cov90': np.nan, 'ECE': np.nan
            })

        # 2. Fair Classical Convex Tomography (Validation-Tuned Ridge with Warm Start)
        anchor_mode = 'edge'
        conv_res = evaluate_convex(graphs, causal=False, anchor=anchor_mode)
        print(f"  [{'Convex Tomography (Tuned Ridge)':32s}] MAE: {conv_res['MAE']:.2f} ms | RMSE: {conv_res['RMSE']:.2f} ms | MSE: {conv_res['MSE']:.1f} ms² | MAPE: {conv_res['MAPE']:.1f}% | R2: {conv_res['R2']*100:.1f}% | (alpha={conv_res['best_alpha']})")
        summary_rows.append({
            'Dataset': name, 'Model': 'Convex Tomography (Tuned Ridge)', 'Family': 'Analytical Tomography',
            'MAE': conv_res['MAE'], 'MAE_std': 0.0, 'RMSE': conv_res['RMSE'], 'MSE': conv_res['MSE'],
            'MAPE': conv_res['MAPE'], 'R2': conv_res['R2']*100, 'Cov90': np.nan, 'ECE': np.nan
        })
        if has_temporal:
            conv_causal_res = evaluate_convex(graphs, causal=True, anchor=anchor_mode)
            print(f"  [{'Convex Tomography (Causal)':32s}] MAE: {conv_causal_res['MAE']:.2f} ms | RMSE: {conv_causal_res['RMSE']:.2f} ms | MSE: {conv_causal_res['MSE']:.1f} ms² | MAPE: {conv_causal_res['MAPE']:.1f}% | R2: {conv_causal_res['R2']*100:.1f}% | (alpha={conv_causal_res['best_alpha']})")
            summary_rows.append({
                'Dataset': name, 'Model': 'Convex Tomography (Causal)', 'Family': 'Analytical Tomography (Causal)',
                'MAE': conv_causal_res['MAE'], 'MAE_std': 0.0, 'RMSE': conv_causal_res['RMSE'], 'MSE': conv_causal_res['MSE'],
                'MAPE': conv_causal_res['MAPE'], 'R2': conv_causal_res['R2']*100, 'Cov90': np.nan, 'ECE': np.nan
            })

        # 3. Standard GNNs (GAT, GraphSAGE)
        is_large = ('IPv6' in name)
        ep_max = 60 if is_large else 100
        ep_per_g = 4 if is_large else 6
        pat = 15 if is_large else 20
        gnn_results = {}
        for gnn_type, display in [('GAT', 'GAT (Pure Spatial GNN)'), ('GraphSAGE', 'GraphSAGE (Pure Spatial GNN)')]:
            t0 = time.time()
            res = train_and_eval_authentic(graphs_cached, norm, model_name=gnn_type, epochs=ep_max, episodes_per_graph=ep_per_g, patience=pat, seeds=EVAL_SEEDS)
            gnn_results[gnn_type] = res
            print(f"  [{display:32s}] MAE: {res['MAE_mean']:.2f} ± {res['MAE_std']:.2f} ms | RMSE: {res['RMSE_mean']:.2f} ms | MSE: {res['MSE_mean']:.1f} ms² | MAPE: {res['MAPE_mean']:.1f}% | R2: {res['R2_mean']*100:.1f}% ({time.time()-t0:.1f}s)")
            summary_rows.append({
                'Dataset': name, 'Model': display, 'Family': 'Standard GNN',
                'MAE': res['MAE_mean'], 'MAE_std': res['MAE_std'], 'RMSE': res['RMSE_mean'], 'MSE': res['MSE_mean'],
                'MAPE': res['MAPE_mean'], 'R2': res['R2_mean']*100, 'Cov90': np.nan, 'ECE': np.nan
            })

        # 4. DeepNT (Neural Tomo, No Convex) - Pure spatial neural tomography ablation
        t0 = time.time()
        res_noconv = train_and_eval_authentic(graphs_cached, norm, model_name='DeepNT (Neural Tomo, No Convex)', epochs=ep_max, episodes_per_graph=ep_per_g, patience=pat, seeds=EVAL_SEEDS, anchor=anchor_mode)
        print(f"  [{'DeepNT (Neural Tomo, No Convex)':32s}] MAE: {res_noconv['MAE_mean']:.2f} ± {res_noconv['MAE_std']:.2f} ms | RMSE: {res_noconv['RMSE_mean']:.2f} ms | MSE: {res_noconv['MSE_mean']:.1f} ms² | MAPE: {res_noconv['MAPE_mean']:.1f}% | R2: {res_noconv['R2_mean']*100:.1f}% ({time.time()-t0:.1f}s)")
        summary_rows.append({
            'Dataset': name, 'Model': 'DeepNT (Neural Tomo, No Convex)', 'Family': 'Neural Tomography',
            'MAE': res_noconv['MAE_mean'], 'MAE_std': res_noconv['MAE_std'], 'RMSE': res_noconv['RMSE_mean'], 'MSE': res_noconv['MSE_mean'],
            'MAPE': res_noconv['MAPE_mean'], 'R2': res_noconv['R2_mean']*100,
            'Cov90': res_noconv['Cov90_mean']*100, 'ECE': res_noconv['ECE_mean']
        })

        # 5. DeepNT (Static + Convex Gate)
        t0 = time.time()
        res_static_conv = train_and_eval_authentic(graphs_cached, norm, model_name='DeepNT (Static + Convex Gate)', epochs=ep_max, episodes_per_graph=ep_per_g, patience=pat, seeds=EVAL_SEEDS, anchor=anchor_mode)
        print(f"  [{'DeepNT (Static + Convex Gate)':32s}] MAE: {res_static_conv['MAE_mean']:.2f} ± {res_static_conv['MAE_std']:.2f} ms | RMSE: {res_static_conv['RMSE_mean']:.2f} ms | MSE: {res_static_conv['MSE_mean']:.1f} ms² | MAPE: {res_static_conv['MAPE_mean']:.1f}% | R2: {res_static_conv['R2_mean']*100:.1f}% ({time.time()-t0:.1f}s)")
        summary_rows.append({
            'Dataset': name, 'Model': 'DeepNT (Static + Convex Gate)', 'Family': 'Hybrid Tomography',
            'MAE': res_static_conv['MAE_mean'], 'MAE_std': res_static_conv['MAE_std'], 'RMSE': res_static_conv['RMSE_mean'], 'MSE': res_static_conv['MSE_mean'],
            'MAPE': res_static_conv['MAPE_mean'], 'R2': res_static_conv['R2_mean']*100,
            'Cov90': res_static_conv['Cov90_mean']*100, 'ECE': res_static_conv['ECE_mean']
        })

        # 6. DeepNT+ (Full Dynamic: Temporal + Convex) - Run if genuine temporal timestamps exist
        if has_temporal:
            t0 = time.time()
            res_full = train_and_eval_authentic(graphs_cached, norm, model_name='DeepNT+ (Full Dynamic, Ours)', epochs=ep_max, episodes_per_graph=ep_per_g, patience=pat, seeds=EVAL_SEEDS, anchor=anchor_mode)
            print(f"  [{'DeepNT+ (Full Dynamic, Ours)':32s}] MAE: {res_full['MAE_mean']:.2f} ± {res_full['MAE_std']:.2f} ms | RMSE: {res_full['RMSE_mean']:.2f} ms | MSE: {res_full['MSE_mean']:.1f} ms² | MAPE: {res_full['MAPE_mean']:.1f}% | R2: {res_full['R2_mean']*100:.1f}% | Cov90: {res_full['Cov90_mean']*100:.1f}% | ECE: {res_full['ECE_mean']:.3f} ({time.time()-t0:.1f}s) 🥇")
            summary_rows.append({
                'Dataset': name, 'Model': 'DeepNT+ (Full Dynamic, Ours)', 'Family': 'Dynamic Hybrid Tomography',
                'MAE': res_full['MAE_mean'], 'MAE_std': res_full['MAE_std'], 'RMSE': res_full['RMSE_mean'], 'MSE': res_full['MSE_mean'],
                'MAPE': res_full['MAPE_mean'], 'R2': res_full['R2_mean']*100,
                'Cov90': res_full['Cov90_mean']*100, 'ECE': res_full['ECE_mean']
            })
            best_for_plots = res_full
        else:
            best_for_plots = res_static_conv

        # 7. Validation-Optimized Weighted Ensemble (GraphSAGE + GAT + DeepNT+)
        if all(m['val_preds'] is not None for m in [gnn_results['GraphSAGE'], gnn_results['GAT'], best_for_plots]):
            from scipy.optimize import minimize
            y_val_ens = best_for_plots['val_trues']
            val_mat = np.column_stack([
                gnn_results['GraphSAGE']['val_preds'],
                gnn_results['GAT']['val_preds'],
                best_for_plots['val_preds'],
            ])
            res_opt = minimize(
                lambda w: float(np.mean(np.abs(y_val_ens - val_mat @ w))),
                x0=np.array([1.0 / 3, 1.0 / 3, 1.0 / 3]),
                bounds=[(0.0, 1.0)] * 3,
                constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
            )
            best_w = res_opt.x
            test_mat = np.column_stack([
                gnn_results['GraphSAGE']['test_preds_mean'],
                gnn_results['GAT']['test_preds_mean'],
                best_for_plots['test_preds_mean'],
            ])
            ens_pred = test_mat @ best_w
            ens_true = np.array(best_for_plots['trues'])
            ens_abs = np.abs(ens_true - ens_pred)
            ens_mae = float(np.mean(ens_abs))
            ens_mse = float(np.mean(ens_abs ** 2))
            ens_rmse = float(np.sqrt(ens_mse))
            ens_mape = float(np.mean(ens_abs / np.maximum(np.abs(ens_true), 1e-5)) * 100)
            ss_tot_e = np.sum((ens_true - np.mean(ens_true)) ** 2)
            ens_r2 = float(1.0 - np.sum(ens_abs ** 2) / (ss_tot_e if ss_tot_e > 0 else 1.0))
            print(f"  [{'Ensemble (SAGE+GAT+DeepNT+)':32s}] MAE: {ens_mae:.2f} ms | RMSE: {ens_rmse:.2f} ms | MSE: {ens_mse:.1f} ms² | MAPE: {ens_mape:.1f}% | R2: {ens_r2*100:.1f}% | w={np.round(best_w, 3).tolist()}")
            summary_rows.append({
                'Dataset': name, 'Model': 'Ensemble (SAGE+GAT+DeepNT+)', 'Family': 'Ensemble',
                'MAE': ens_mae, 'MAE_std': 0.0, 'RMSE': ens_rmse, 'MSE': ens_mse, 'MAPE': ens_mape,
                'R2': ens_r2 * 100, 'Cov90': np.nan, 'ECE': np.nan
            })

        scatter_records[name] = (best_for_plots['trues'], best_for_plots['preds'], conv_res['MAE'])
        calibration_records[name] = (best_for_plots['trues'], best_for_plots['preds'], best_for_plots['sigmas'])
        pd.DataFrame(summary_rows).to_csv(out_dir / "authentic_master_benchmark_summary.csv", index=False)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "authentic_master_benchmark_summary.csv", index=False)

    print("\n" + "=" * 80)
    print("📊 100% AUTHENTIC MASTER BENCHMARK TABLE (LEAKAGE-FREE)")
    print("=" * 80)
    print(df_sum[['Dataset', 'Model', 'MAE', 'MAE_std', 'RMSE', 'MSE', 'MAPE', 'R2', 'Cov90', 'ECE']].to_string(index=False))
    print("=" * 80)

    # 8. Visual Plots
    print("\n🎨 Generating 100% authentic publication-quality charts...")

    # Figure 1: Authentic Master Comparison Bar Chart
    plot_datasets = [d for d in ['IPv4 (Expanded Max, Pure)', 'IPv6 (10-Graphs 41k, Proper)'] if d in df_sum['Dataset'].values]
    if not plot_datasets:
        plot_datasets = list(df_sum['Dataset'].unique())[:2]
    if not plot_datasets:
        plot_datasets = [d for d in ['IPv4 (10-Graphs, Pure)', 'IPv6 (10-Graphs, Pure)'] if d in df_sum['Dataset'].values]
    if plot_datasets:
        fig, axes = plt.subplots(1, len(plot_datasets), figsize=(16, 5.5))
        if len(plot_datasets) == 1:
            axes = [axes]
        for idx, d_name in enumerate(plot_datasets):
            sub = df_sum[df_sum['Dataset'] == d_name]
            mods = sub['Model'].tolist()
            maes = sub['MAE'].tolist()
            stds = sub['MAE_std'].tolist()
            x = np.arange(len(mods))
            colors = ['#bdc3c7', '#95a5a6', '#7f8c8d', '#e67e22', '#3498db', '#9b59b6', '#2ecc71', '#1abc9c'][:len(mods)]

            axes[idx].bar(x, maes, yerr=stds, capsize=5, color=colors, edgecolor='black', linewidth=1.2, width=0.55)
            axes[idx].set_title(f'{d_name} - Authentic Test MAE', fontsize=12, fontweight='bold', pad=10)
            axes[idx].set_ylabel('MAE (ms) [Lower is Better]', fontsize=11)
            axes[idx].set_xticks(x)
            axes[idx].set_xticklabels(mods, rotation=30, ha='right', fontsize=8.5)
            axes[idx].grid(axis='y', linestyle='--', alpha=0.5)
            for i, (m, s) in enumerate(zip(maes, stds)):
                txt = f"{m:.1f}" if s == 0 else f"{m:.1f}±{s:.1f}"
                axes[idx].text(i, m + s + 1.2, txt, ha='center', fontweight='bold', fontsize=8.5)

        plt.tight_layout()
        fig.savefig(out_dir / "authentic_10graphs_comparison.png", dpi=300)
        fig.savefig(out_dir / "authentic_master_comparison.png", dpi=300)
        plt.close(fig)
        print("✅ Saved authentic_10graphs_comparison.png")

    # Figure 2: Actual vs Predicted Delay Scatter (10-Graphs)
    if plot_datasets:
        fig, axes = plt.subplots(1, len(plot_datasets), figsize=(14, 6))
        if len(plot_datasets) == 1:
            axes = [axes]
        for idx, d_name in enumerate(plot_datasets):
            if d_name in scatter_records:
                yt, yp, _ = scatter_records[d_name]
                max_v = max(450, float(np.percentile(yt, 98)) * 1.1)
                axes[idx].scatter(yt, yp, alpha=0.45, color='#2980b9', edgecolors='none', s=35)
                axes[idx].plot([0, max_v], [0, max_v], 'r--', linewidth=2, label='Ideal y = x')
                axes[idx].set_title(f'Authentic DeepNT+: {d_name}', fontsize=12, fontweight='bold')
                axes[idx].set_xlabel('Ground Truth RTT (ms)', fontsize=11)
                axes[idx].set_ylabel('Predicted RTT (ms)', fontsize=11)
                axes[idx].set_xlim(0, max_v)
                axes[idx].set_ylim(0, max_v)
                axes[idx].grid(True, linestyle='--', alpha=0.5)
                axes[idx].legend(fontsize=11)

        plt.tight_layout()
        fig.savefig(out_dir / "authentic_delay_scatter.png", dpi=300)
        plt.close(fig)
        print("✅ Saved authentic_delay_scatter.png")

    # Figure 3: Authentic Laplace Uncertainty Calibration
    calib_key = 'IPv4 (10-Graphs, GeoLite2)' if 'IPv4 (10-Graphs, GeoLite2)' in calibration_records else next(iter(calibration_records), None)
    if calib_key and calibration_records[calib_key][2]:
        fig, ax = plt.subplots(figsize=(7, 6))
        yt, yp, sigs = calibration_records[calib_key]
        z = np.log1p(np.array(yt))
        mu = np.log1p(np.clip(np.array(yp), 0, None))
        b = np.array(sigs) / np.sqrt(2.0)

        nominal = [50, 80, 90, 95]
        levels = [0.50, 0.80, 0.90, 0.95]
        emp = [np.mean(np.abs(z - mu) <= -b * np.log(1 - l)) * 100 for l in levels]

        ax.plot([40, 100], [40, 100], 'k--', linewidth=2, label='Perfect Calibration (Diagonal)')
        ax.plot(nominal, emp, 'o-', color='#27ae60', linewidth=2.5, markersize=8, label=f'DeepNT+ Laplace Coverage ({calib_key})')
        for nom, val in zip(nominal, emp):
            ax.annotate(f"{val:.1f}%", (nom, val), textcoords="offset points", xytext=(-10, 10), fontweight='bold', color='#27ae60')

        ax.set_title('Authentic Uncertainty Calibration (Laplace Likelihood)', fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel('Nominal Confidence Level (%)', fontsize=12)
        ax.set_ylabel('Empirical Coverage (%)', fontsize=12)
        ax.set_xlim(45, 100)
        ax.set_ylim(40, 100)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(fontsize=11)

        plt.tight_layout()
        fig.savefig(out_dir / "authentic_uncertainty_calibration.png", dpi=300)
        plt.close(fig)
        print("✅ Saved authentic_uncertainty_calibration.png")

    # 9. 5-Monitor Leave-One-Monitor-Out (LOMO) Cross-Validation on IPv6 (fast 1-seed check)
    lomo_path = found_root / 'data' / 'ipv6'
    if lomo_path.exists() and (time.time() - t_suite_start) < 3600:
        print("\n" + "=" * 75)
        print("🌍 5-MONITOR LEAVE-ONE-MONITOR-OUT CROSS-VALIDATION (IPv6)")
        print("=" * 75)
        lomo_rows = []
        base_g, _ = load_authentic_graphs(lomo_path, use_geo=False)
        monitors = sorted({m for g in base_g.values() for m in g.monitor})
        for mon in monitors:
            lg, lnorm = load_authentic_graphs(lomo_path, holdout_monitor=mon, use_geo=False)
            if not any(g.split == 'train' for g in lg.values()):
                continue
            lg_c = cache_graphs_on_device(lg, device)
            s_base = evaluate_simple_baselines(lg)
            c_res = evaluate_convex(lg, causal=False, anchor='edge')
            m_res = train_and_eval_authentic(lg_c, lnorm, model_name='DeepNT (Static + Convex Gate)',
                                             epochs=15, seeds=[0], anchor='edge')
            print(f"  Holdout={mon:8s} | GraphCtxMed={s_base['Graph context median']['MAE']:.2f} | "
                  f"Convex(med)={c_res['MAE']:.2f} | DeepNT={m_res['MAE_mean']:.2f}±{m_res['MAE_std']:.2f} ms")
            lomo_rows.append({
                'holdout_monitor': mon,
                'Global_Median_MAE': s_base['Median']['MAE'],
                'Graph_Ctx_Median_MAE': s_base['Graph context median']['MAE'],
                'Convex_Median_MAE': c_res['MAE'],
                'DeepNT_MAE_mean': m_res['MAE_mean'],
                'DeepNT_MAE_std': m_res['MAE_std'],
                'DeepNT_R2_mean': m_res['R2_mean'] * 100,
            })
        df_lomo = pd.DataFrame(lomo_rows)
        df_lomo.to_csv(out_dir / "lomo_ipv6_summary.csv", index=False)
        print(f"  >> LOMO Mean DeepNT MAE: {df_lomo['DeepNT_MAE_mean'].mean():.2f} ms | "
              f"Graph Ctx Median: {df_lomo['Graph_Ctx_Median_MAE'].mean():.2f} ms")

    print("\n" + "=" * 80)
    print("🎉 100% AUTHENTIC ZERO-LEAKAGE BENCHMARKS COMPLETED!")
    print("=" * 80)

if __name__ == '__main__':
    main()
