"""DeepNT+ : split-weight spatial GNN + tomography layer + ridge (convex) refinement + temporal branch
(TGN memory, GRU, Transformer) + heteroscedastic uncertainty head, fused per path.

The forward pass receives `y_ctx`, the RTT of the context paths only. It never reads `g.y`, so a hidden
target RTT cannot reach the prediction (tests/test_deepnt_plus.py enforces this).
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import GNN, PathEncoder
from .tgn import TemporalBranch


@dataclass
class ModelConfig:
    node_dim: int = 8
    edge_dim: int = None             # 1 (path count only) or 2 (with geographical distance); None auto-detects from norm
    d: int = 64
    gnn_kind: str = 'split'          # split | sage | gat
    gnn_layers: int = 2
    heads: int = 4
    dropout: float = 0.1
    context_features: bool = True    # observation encoder: node-level summary of the context measurements
    tomography: bool = True          # additive path model y = A x + b with GNN-predicted edge latents x >= 0
    convex: bool = True              # ridge refinement of x from the context paths + learned fusion gate
    pgd_iters: int = 200             # PGD iterations for exact non-negative ridge refinement
    use_post_residual: bool = True   # Post-fusion ResidualPredictionHead (y_hat = f(y_base, path_emb))
    anchor: str = 'edge'             # 'edge' (hop-proportional x0) | 'median' (median-anchored signed deviation)
    temporal: bool = False           # TGN memory + GRU + Transformer over the measurement history (causal only)
    use_prefix: bool = False         # destination/tail /32 prefix embeddings (train-vocab + UNK)
    use_geo: bool = False            # GeoLite2 path-level features (country + great-circle dist; off by default)
    uncertainty: bool = True         # heteroscedastic uncertainty head
    struct_uncertainty: bool = True  # feed structural uncertainty features (unseen_e, unseen_n, hops, rel_err, n_ctx) to var_head
    has_loss: bool = False           # packet-loss head (only trained where labels exist)
    history_k: int = 8
    mem_dim: int = 32

    def to_dict(self):
        return asdict(self)


def nonnegative_ridge_pgd(A, y, x0, alpha=0.1, iterations=200):
    """Solve min_{x >= 0} 0.5 * ||A @ x - y||_2^2 + 0.5 * alpha * ||x - x0||_2^2 via PGD."""
    with torch.no_grad():
        v = torch.ones(A.shape[1], device=A.device, dtype=A.dtype)
        v = v / v.norm().clamp(min=1e-8)
        for _ in range(20):
            v_new = A.T @ (A @ v)
            v = v_new / v_new.norm().clamp(min=1e-8)
        lam_max = (A @ v).pow(2).sum()
        L = (lam_max * 1.02 + alpha).clamp(min=1e-8)
    step_size = 1.0 / L

    x = x0.clone().clamp(min=0.0)
    use_gram = A.shape[1] <= 512
    if use_gram:
        AtA = A.T @ A
        Aty = A.T @ y
        for _ in range(iterations):
            gradient = AtA @ x - Aty + alpha * (x - x0)
            x = torch.clamp(x - step_size * gradient, min=0.0)
    else:
        for _ in range(iterations):
            gradient = A.T @ (A @ x - y) + alpha * (x - x0)
            x = torch.clamp(x - step_size * gradient, min=0.0)
    return x


class ResidualPredictionHead(nn.Module):
    """Post-fusion residual correction head: predicts signed log-space correction delta
    on top of base_prediction while guaranteeing non-negative RTT output via expm1."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.residual_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.residual_net[-1].weight)
        nn.init.zeros_(self.residual_net[-1].bias)

    def forward(self, path_embedding, base_prediction):
        residual = self.residual_net(path_embedding).squeeze(-1)
        log_base = torch.log1p(base_prediction.clamp(min=0.0))
        return torch.expm1((log_base + residual).clamp(min=0.0, max=12.0))


class DeepNTPlus(nn.Module):
    def __init__(self, cfg: ModelConfig, norm: dict):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        for k in ('log_rtt_mean', 'log_rtt_std', 'rate_mean', 'rate_std', 'prior_edge_ms'):
            self.register_buffer(k, torch.tensor(float(norm[k])))
        extra_n = norm.get('extra_node_dim', 0)
        self.gnn = GNN(cfg.gnn_kind, cfg.node_dim + extra_n + 2, d, cfg.gnn_layers, cfg.dropout, cfg.heads)
        edge_feat_dim = cfg.edge_dim if cfg.edge_dim is not None else norm.get('edge_dim', 1)
        self.edge_mlp = nn.Sequential(nn.Linear(2 * d + edge_feat_dim + 1, d), nn.ReLU(), nn.Linear(d, 1))
        self.bias_raw = nn.Parameter(torch.zeros(()))
        self.path_enc = PathEncoder(d, cfg.heads, 1, cfg.dropout)
        self.unseen_proj = nn.Linear(1, d)
        nn.init.zeros_(self.unseen_proj.weight)
        nn.init.zeros_(self.unseen_proj.bias)

        in_extra_path = 0
        if getattr(cfg, 'use_prefix', False) and norm.get('has_prefix', False):
            self.prefix_emb = nn.Embedding(max(2, norm.get('prefix_vocab_size', 2)), 16)
            in_extra_path += 3 * 16 + norm.get('path_topo_dim', 0)
        else:
            self.prefix_emb = None
        if getattr(cfg, 'use_geo', False) and norm.get('has_path_geo', False):
            self.country_emb = nn.Embedding(max(2, norm.get('country_vocab_size', 2)), 8)
            in_extra_path += 8 + norm.get('path_geo_dim', 0)
        else:
            self.country_emb = None
        self.path_extra_mlp = nn.Sequential(nn.Linear(in_extra_path, d), nn.ReLU(), nn.Linear(d, d)) if in_extra_path > 0 else None
        self.temporal = TemporalBranch(d, cfg.mem_dim, 16, cfg.history_k, cfg.heads, cfg.dropout) if cfg.temporal else None
        self.res_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.res_head[-1].weight)
        nn.init.zeros_(self.res_head[-1].bias)
        self.post_residual_head = ResidualPredictionHead(2 * d) if getattr(cfg, 'use_post_residual', True) else None
        self.alpha_raw = nn.Parameter(torch.tensor(math.log(math.e ** 10 - 1)))          # ridge strength, starts at 10
        self.gate = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.constant_(self.gate[-1].bias, -2.0)                                      # anchor on convex estimate (residual form)
        var_in_dim = 2 * d + (6 if getattr(cfg, 'struct_uncertainty', True) else 1)
        self.var_head = nn.Sequential(nn.Linear(var_in_dim, d), nn.ReLU(), nn.Linear(d, 1)) if cfg.uncertainty else None
        self.loss_head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1)) if cfg.has_loss else None

    def z_of(self, y_ms):
        return (torch.log1p(y_ms) - self.log_rtt_mean) / self.log_rtt_std

    def _rate_z(self, y_ms, hops):
        return (torch.log1p(y_ms / hops) - self.rate_mean) / self.rate_std

    def forward(self, g, ctx, tgt, y_ctx):
        cfg = self.cfg
        A, N = g.A, g.x.size(0)
        n_ctx, n_t = ctx.numel(), tgt.numel()
        dev = g.x.device

        cnt = torch.zeros(N, device=dev)
        mean_r = torch.zeros(N, device=dev)
        if cfg.context_features and n_ctx:
            Qc = g.Q[ctx]
            cnt = Qc.sum(0)
            mean_r = (Qc.T @ self._rate_z(y_ctx, g.hops[ctx])) / cnt.clamp(min=1)
        node_parts = [g.x]
        if g.extra_node_feat is not None:
            node_parts.append(g.extra_node_feat)
        node_parts.extend([torch.log1p(cnt).unsqueeze(-1), mean_r.unsqueeze(-1)])
        h = self.gnn(torch.cat(node_parts, -1), g.edge_index)

        cov_e = A[ctx].sum(0) if n_ctx else torch.zeros(A.size(1), device=dev)
        hu, hv = h[g.edge_uv[:, 0]], h[g.edge_uv[:, 1]]
        e_in = torch.cat([hu + hv, (hu - hv).abs(), g.edge_feat, torch.log1p(cov_e).unsqueeze(-1)], -1)
        x_e = F.softplus(self.edge_mlp(e_in).squeeze(-1)) * self.prior_edge_ms               # ms per edge
        b = F.softplus(self.bias_raw) * self.prior_edge_ms

        Z = self.path_enc(h, g.node_pad, g.node_mask)
        Zt = Z[tgt]
        # Pure topology unseen-edge signal (always on, flag-independent)
        unseen_e = (A[tgt] * (cov_e == 0).float()).sum(1) if n_ctx else g.hops[tgt]
        Zt = Zt + self.unseen_proj(torch.log1p(unseen_e).unsqueeze(-1))

        if self.path_extra_mlp is not None:
            parts = []
            if self.prefix_emb is not None and g.path_prefix_ids is not None:
                p_ids = g.path_prefix_ids[tgt, :3]
                if self.training:
                    p_ids = p_ids.masked_fill(torch.rand_like(p_ids.float()) < 0.15, 0)
                parts.extend([self.prefix_emb(p_ids[:, 0]), self.prefix_emb(p_ids[:, 1]), self.prefix_emb(p_ids[:, 2])])
                if g.path_topo_feat is not None:
                    parts.append(g.path_topo_feat[tgt])
            if self.country_emb is not None and g.path_prefix_ids is not None and g.path_geo_feat is not None:
                c_ids = g.path_prefix_ids[tgt, 3]
                if self.training:
                    c_ids = c_ids.masked_fill(torch.rand_like(c_ids.float()) < 0.15, 0)
                parts.extend([self.country_emb(c_ids), g.path_geo_feat[tgt]])
            if parts:
                Zt = Zt + self.path_extra_mlp(torch.cat(parts, -1))
        c = torch.zeros(n_t, cfg.d, device=dev)
        if self.temporal is not None:
            r_ctx = self.z_of(y_ctx) if n_ctx else torch.zeros(0, device=dev)
            c = self.temporal(Z, g.node_pad, g.node_mask, A, N, ctx, tgt, g.t[ctx], g.t[tgt], r_ctx)

        y_add = A[tgt] @ x_e + b
        if getattr(cfg, 'anchor', 'edge') == 'median' and n_ctx:
            ctx_med_log = torch.log1p(y_ctx.median())
            base = 0.5 * (ctx_med_log + torch.log1p(y_add)) if cfg.tomography else ctx_med_log.expand(n_t)
        else:
            base = torch.log1p(y_add) if cfg.tomography else self.log_rtt_mean.expand(n_t)
        y_g = torch.expm1((base + self.log_rtt_std * self.res_head(torch.cat([Zt, c], -1)).squeeze(-1)).clamp(max=12.0))

        cov_p = ((A[tgt] * (cov_e > 0).float()).sum(1) / g.hops[tgt]) if n_ctx else torch.zeros(n_t, device=dev)
        unseen_n = ((cnt[g.node_pad[tgt]] == 0) & g.node_mask[tgt]).float().sum(1)
        rel_err = torch.zeros(n_t, device=dev)
        lam = torch.zeros(n_t, device=dev)
        y_c = y_g
        if cfg.convex and cfg.tomography and n_ctx:
            alpha = F.softplus(self.alpha_raw) + 1e-3
            if getattr(cfg, 'anchor', 'edge') == 'median':
                med = y_ctx.median()
                Ac = A[ctx]
                resid = y_ctx - med
                K = Ac @ Ac.T + alpha * torch.eye(n_ctx, device=dev)
                x_ref = Ac.T @ torch.linalg.solve(K, resid)
                y_c = (med + A[tgt] @ x_ref).clamp(min=0.0)
            else:
                Ac = torch.cat([A[ctx], torch.ones(n_ctx, 1, device=dev)], 1)
                ctx_rate = (y_ctx / g.hops[ctx].clamp(min=1.0)).median().clamp(min=0.1)
                scale = (ctx_rate / self.prior_edge_ms).clamp(0.2, 5.0)
                x0 = torch.cat([x_e * scale, b.view(1)])
                resid = y_ctx - Ac @ x0
                x_ref = nonnegative_ridge_pgd(
                    Ac, y_ctx, x0, alpha=alpha, iterations=getattr(cfg, 'pgd_iters', 200)
                )
                y_c = torch.cat([A[tgt], torch.ones(n_t, 1, device=dev)], 1) @ x_ref
            rel = (resid.abs() / y_ctx.clamp(min=1)).mean()
            rel_err = rel.expand(n_t)
            gate_in = torch.stack([
                cov_p,
                torch.full((n_t,), math.log1p(n_ctx) / 5, device=dev),
                rel_err,
                torch.log1p(g.hops[tgt]) / 4.0,
                torch.log1p(unseen_e) / 4.0,
                torch.log1p(unseen_n) / 4.0,
            ], -1)
            g_res = torch.sigmoid(self.gate(gate_in).squeeze(-1))
            lam = 1.0 - g_res
            y_base = y_c + g_res * (y_g - y_c)
        else:
            y_base = y_g

        if self.post_residual_head is not None:
            y_hat = self.post_residual_head(torch.cat([Zt, c], -1), y_base)
        else:
            y_hat = y_base

        out = {'y_hat': y_hat, 'mu_z': self.z_of(y_hat.clamp(min=0)), 'y_gnn': y_g, 'y_convex': y_c, 'lam': lam,
               'cov': cov_p, 'y_add_ctx': (A[ctx] @ x_e + b) if n_ctx else torch.zeros(0, device=dev), 'logvar': None,
               'loss_logit': None}
        if self.var_head is not None:
            if getattr(cfg, 'struct_uncertainty', True):
                v_feat = torch.stack([
                    cov_p,
                    torch.full((n_t,), math.log1p(n_ctx) / 5, device=dev),
                    rel_err,
                    torch.log1p(g.hops[tgt]) / 4.0,
                    torch.log1p(unseen_e) / 4.0,
                    torch.log1p(unseen_n) / 4.0,
                ], -1)
                v_in = torch.cat([Zt, c, v_feat], -1)
            else:
                v_in = torch.cat([Zt, c, cov_p.unsqueeze(-1)], -1)
            out['logvar'] = self.var_head(v_in).squeeze(-1).clamp(-6, 3)
        if self.loss_head is not None:
            out['loss_logit'] = self.loss_head(torch.cat([Zt, c], -1)).squeeze(-1)
        return out
