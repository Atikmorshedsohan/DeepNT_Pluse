"""Load the processed dataset written by Dataset_Build.ipynb into per-graph tensors.

Model inputs and targets are kept apart: `GraphData.y` holds the true RTT of every path, but the model only
ever receives `y[ctx]` for the context (observed) paths, never `y[tgt]`.
"""
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

NODE_FEATURES = ['interface_count', 'degree', 'norm_degree', 'clustering_coeff', 'pagerank',
                 'closeness_centrality', 'betweenness_centrality', 'k_core']
LOG_COLUMNS = {'interface_count', 'degree', 'betweenness_centrality', 'k_core'}


@dataclass
class GraphData:
    gid: str
    split: str
    x: torch.Tensor                # [N, F] standardised structural node features
    node_ids: list
    edge_uv: torch.Tensor          # [E, 2] node indices of each undirected edge
    edge_feat: torch.Tensor        # [E, 1] log1p(path_count_all), standardised (structural)
    edge_index: torch.Tensor       # [2, 2E] both directions, for message passing
    A: torch.Tensor                # [M, E] tomography matrix
    Q: torch.Tensor                # [M, N] path-node incidence
    node_pad: torch.Tensor         # [M, L] ordered node indices (padded with 0)
    node_mask: torch.Tensor        # [M, L] True where the entry is a real node
    path_ids: list
    sources: list
    destinations: list
    t: torch.Tensor                # [M] hours since the first measurement in the dataset
    hops: torch.Tensor             # [M]
    y: torch.Tensor                # [M] TRUE RTT in ms (target side only)
    observed: torch.Tensor         # [M] bool: RTT visible to the model as context
    ok: torch.Tensor               # [M] bool: not flagged as an RTT outlier
    monitor: list
    loss: torch.Tensor             # [M] packet loss in [0, 1], NaN where unavailable
    path_geo_feat: torch.Tensor = None    # [M, 3] standardised GeoLite2 [log1p(dist_km), log1p(phys_lb_ms), is_geo_valid]
    path_topo_feat: torch.Tensor = None   # [M, 1] standardised prefix-topology features (log1p(cross_p48_count))
    path_prefix_ids: torch.Tensor = None  # [M, 4] train-vocab ids: [dst_p32, tail1_p32, tail2_p32, dst_country]
    extra_node_feat: torch.Tensor = None  # [N, K] optional extra structural/address node features (e.g. bfs_depth, is_leaf, iid_type)

    @property
    def n_paths(self):
        return self.A.shape[0]


def _standardise(values, mean, std):
    return (values - mean) / (std if std > 1e-8 else 1.0)


def leave_monitor_out(paths, holdout):
    """Split for a cross-vantage-point test: graphs dominated by `holdout` are the test set, the last graph of each
    other monitor is validation, everything else trains."""
    dom = paths.groupby('graph_id')['monitor_id'].agg(lambda s: s.value_counts().idxmax())
    if holdout not in set(dom):
        raise ValueError(f"no graph is dominated by monitor {holdout!r}; monitors: {sorted(set(dom))}")
    rest = [g for g in dom.index if dom[g] != holdout]
    val = {max(g for g in rest if dom[g] == m) for m in sorted({dom[g] for g in rest})}
    return {g: 'test' if dom[g] == holdout else 'val' if g in val else 'train' for g in dom.index}


def load_dataset(processed_dir, holdout_monitor=None, use_geo=False):
    """Returns ({graph_id: GraphData}, normalisation dict). All statistics come from the train graphs only.
    holdout_monitor: optional Ark monitor id (e.g. 'dac-bd') to run a leave-one-vantage-point-out split instead of
    the split stored in the dataset files.
    use_geo: whether to load geo_distance_km as an edge feature. Defaults to False to prevent silent
    leakage when lat/lon coordinates are unverified or noisy."""
    proc = Path(processed_dir)
    nodes = pd.read_csv(proc / 'node_features.csv', dtype={'graph_id': str, 'node_id': str})
    edges = pd.read_csv(proc / 'edge_features.csv', dtype={'graph_id': str, 'edge_id': str, 'src': str, 'dst': str})
    paths = pd.read_csv(proc / 'paths_all.csv', dtype={'graph_id': str, 'path_id': str}, keep_default_na=False)
    truth = pd.read_csv(proc / 'path_ground_truth.csv', dtype={'path_id': str}, keep_default_na=False).set_index('path_id')

    # Parse authentic timestamps from measurement_time UTC and reject synthetic/wrapped placeholders
    t_all = pd.to_datetime(paths['measurement_time'].replace('', np.nan), errors='coerce', utc=True)
    span_h = (t_all.max() - t_all.min()).total_seconds() / 3600.0 if t_all.notna().any() else 0.0
    is_synthetic_ts = bool(t_all.notna().any() and (span_h < 24.0 or t_all.nunique() < 0.1 * len(t_all)))
    has_real_timestamps = bool(t_all.notna().any() and not is_synthetic_ts)
    if has_real_timestamps:
        t0 = t_all.min()
        paths['t_hours'] = (t_all - t0).dt.total_seconds() / 3600.0
    else:
        paths['t_hours'] = 0.0

    split_of = paths.groupby('graph_id')['split'].first().to_dict()
    if holdout_monitor is not None:
        split_of = leave_monitor_out(paths, holdout_monitor)
    graph_ids = sorted(split_of)

    node_frame = nodes.copy()
    for c in NODE_FEATURES:
        node_frame[c] = pd.to_numeric(node_frame[c], errors='coerce')
        if c in LOG_COLUMNS:
            node_frame[c] = np.log1p(node_frame[c].clip(lower=0))
    train_nodes = node_frame[node_frame['graph_id'].map(split_of) == 'train']
    node_stats = {c: (float(train_nodes[c].mean()), float(train_nodes[c].std() or 1.0)) for c in NODE_FEATURES}
    edge_log = np.log1p(edges['path_count_all'].astype(float))
    train_edges = edge_log[edges['graph_id'].map(split_of) == 'train']
    edge_stats = (float(train_edges.mean()), float(train_edges.std() or 1.0))

    has_geo = bool(use_geo and ('geo_distance_km' in edges.columns and edges['geo_distance_km'].notna().any()))
    if has_geo:
        geo_log = np.log1p(edges['geo_distance_km'].astype(float).clip(lower=0))
        train_geo = geo_log[edges['graph_id'].map(split_of) == 'train']
        if train_geo.notna().any():
            geo_mean = float(train_geo.mean())
            geo_std = float(train_geo.std())
            geo_stats = (geo_mean, geo_std if geo_std > 0 else 1.0)
        else:
            geo_stats = (0.0, 1.0)

    EXTRA_NODE_COLS = ['bfs_depth', 'is_leaf', 'iid_type']
    has_extra_node = set(EXTRA_NODE_COLS) <= set(nodes.columns)
    extra_node_stats = {}
    if has_extra_node:
        for c in EXTRA_NODE_COLS:
            node_frame[c] = pd.to_numeric(node_frame[c], errors='coerce')
        tr_en = node_frame[node_frame['graph_id'].map(split_of) == 'train']
        for c in EXTRA_NODE_COLS:
            m = float(tr_en[c].mean())
            s = float(tr_en[c].std())
            extra_node_stats[c] = (m, s if s > 0 else 1.0)

    has_extra_edge = {'cross_p48', 'mean_hop_pos'} <= set(edges.columns)
    if has_extra_edge:
        tr_ed = edges[edges['graph_id'].map(split_of) == 'train']
        cp_s = (float(tr_ed['cross_p48'].astype(float).mean()), float(tr_ed['cross_p48'].astype(float).std()) or 1.0)
        hp_s = (float(tr_ed['mean_hop_pos'].astype(float).mean()), float(tr_ed['mean_hop_pos'].astype(float).std()) or 1.0)

    has_prefix = {'dst_p32', 'tail_p32_1', 'tail_p32_2'} <= set(paths.columns)
    has_cross_cnt = 'cross_p48_count' in paths.columns
    has_path_geo = bool(use_geo and ({'src_dst_dist_km', 'phys_lb_ms', 'dst_country'} <= set(paths.columns)))
    prefix_vocab, country_vocab = {}, {}
    tr_p = paths[paths['graph_id'].map(split_of) == 'train']
    if has_prefix:
        p_counts = Counter()
        for col in ('dst_p32', 'tail_p32_1', 'tail_p32_2'):
            p_counts.update(v for v in tr_p[col].astype(str) if v and v != 'UNK')
        # Only prefixes seen >= 5 times in train get an ID; unseen/rare map to 0 (<UNK>)
        prefix_vocab = {p: i + 1 for i, p in enumerate(p for p, c in sorted(p_counts.items()) if c >= 5)}
    if has_cross_cnt:
        tr_cc = np.log1p(pd.to_numeric(tr_p['cross_p48_count'], errors='coerce').clip(lower=0).dropna())
        p_cc_stats = (float(tr_cc.mean()) if len(tr_cc) else 0.0, float(tr_cc.std()) if len(tr_cc) > 1 and tr_cc.std() > 0 else 1.0)
    if has_path_geo:
        c_counts = Counter(v for v in tr_p['dst_country'].astype(str) if v and v != 'UNK')
        country_vocab = {cc: i + 1 for i, cc in enumerate(cc for cc, c in sorted(c_counts.items()) if c >= 5)}
        tr_d = np.log1p(pd.to_numeric(tr_p['src_dst_dist_km'], errors='coerce').clip(lower=0).dropna())
        tr_lb = np.log1p(pd.to_numeric(tr_p['phys_lb_ms'], errors='coerce').clip(lower=0).dropna())
        p_dist_stats = (float(tr_d.mean()) if len(tr_d) else 0.0, float(tr_d.std()) if len(tr_d) > 1 and tr_d.std() > 0 else 1.0)
        p_lb_stats = (float(tr_lb.mean()) if len(tr_lb) else 0.0, float(tr_lb.std()) if len(tr_lb) > 1 and tr_lb.std() > 0 else 1.0)

    graphs = {}
    for gid in graph_ids:
        nf = node_frame[node_frame['graph_id'] == gid].reset_index(drop=True)
        ef = edges[edges['graph_id'] == gid].reset_index(drop=True)
        pf = paths[paths['graph_id'] == gid].reset_index(drop=True)
        gt = truth.loc[pf['path_id']]
        idx = {n: i for i, n in enumerate(nf['node_id'])}

        feats = np.stack([_standardise(nf[c].fillna(node_stats[c][0]).to_numpy(float), *node_stats[c])
                          for c in NODE_FEATURES], axis=1)
        uv = np.array([[idx[a], idx[b]] for a, b in zip(ef['src'], ef['dst'])], dtype=np.int64)
        f_count = _standardise(np.log1p(ef['path_count_all'].astype(float)).to_numpy(), *edge_stats)
        if has_geo:
            f_geo = _standardise(
                np.log1p(ef['geo_distance_km'].astype(float).clip(lower=0)).fillna(geo_stats[0]).to_numpy(),
                *geo_stats,
            )
            e_cols = [f_count, f_geo]
        else:
            e_cols = [f_count]
        if has_extra_edge:
            e_cols.append(_standardise(ef['cross_p48'].astype(float).to_numpy(), *cp_s))
            e_cols.append(_standardise(ef['mean_hop_pos'].astype(float).to_numpy(), *hp_s))
        e_feat = np.stack(e_cols, axis=1)
        A = sp.load_npz(proc / 'tomography' / f'A_{gid}.npz').toarray().astype(np.float32)
        assert A.shape == (len(pf), len(ef)), f"{gid}: A shape {A.shape} != paths x edges"

        seqs = [[idx[n] for n in s.split('|')] for s in pf['path_nodes']]
        L = max(map(len, seqs))
        pad = np.zeros((len(seqs), L), dtype=np.int64)
        mask = np.zeros((len(seqs), L), dtype=bool)
        Q = np.zeros((len(seqs), len(nf)), dtype=np.float32)
        for i, s in enumerate(seqs):
            pad[i, :len(s)] = s
            mask[i, :len(s)] = True
            Q[i, s] = 1.0
        hops = pf['path_length'].to_numpy(float)
        assert np.allclose(A.sum(1), hops), f"{gid}: A row sums differ from path_length"

        t = pf['t_hours'].fillna(pf['t_hours'].median()).fillna(0.0).to_numpy(float)
        loss = pd.to_numeric(gt['packet_loss'], errors='coerce').to_numpy(float)
        pg_feat, pt_feat, pg_ids = None, None, None
        if has_prefix or has_path_geo:
            p_cols = [
                [prefix_vocab.get(str(v).strip(), 0) for v in pf['dst_p32']] if has_prefix else [0] * len(pf),
                [prefix_vocab.get(str(v).strip(), 0) for v in pf['tail_p32_1']] if has_prefix else [0] * len(pf),
                [prefix_vocab.get(str(v).strip(), 0) for v in pf['tail_p32_2']] if has_prefix else [0] * len(pf),
                [country_vocab.get(str(v).strip(), 0) for v in pf['dst_country']] if has_path_geo else [0] * len(pf),
            ]
            pg_ids = torch.tensor(np.stack(p_cols, axis=1), dtype=torch.long)
        if has_cross_cnt:
            cc_raw = pd.to_numeric(pf['cross_p48_count'], errors='coerce').clip(lower=0).to_numpy(float)
            pt_feat = torch.tensor(
                _standardise(np.nan_to_num(np.log1p(cc_raw), nan=p_cc_stats[0]), *p_cc_stats)[:, None],
                dtype=torch.float32,
            )
        if has_path_geo:
            d_raw = pd.to_numeric(pf['src_dst_dist_km'], errors='coerce').clip(lower=0).to_numpy(float)
            lb_raw = pd.to_numeric(pf['phys_lb_ms'], errors='coerce').clip(lower=0).to_numpy(float)
            valid = (~np.isnan(d_raw)).astype(np.float32)
            d_log = _standardise(np.nan_to_num(np.log1p(d_raw), nan=p_dist_stats[0]), *p_dist_stats)
            lb_log = _standardise(np.nan_to_num(np.log1p(lb_raw), nan=p_lb_stats[0]), *p_lb_stats)
            pg_feat = torch.tensor(np.stack([d_log, lb_log, valid], axis=1), dtype=torch.float32)
        ex_nf = None
        if has_extra_node:
            ex_nf = torch.tensor(np.stack([
                _standardise(nf[c].fillna(extra_node_stats[c][0]).to_numpy(float), *extra_node_stats[c])
                for c in EXTRA_NODE_COLS
            ], axis=1), dtype=torch.float32)
        graphs[gid] = GraphData(
            gid=gid, split=split_of[gid], x=torch.tensor(feats, dtype=torch.float32), node_ids=list(nf['node_id']),
            edge_uv=torch.tensor(uv), edge_feat=torch.tensor(e_feat, dtype=torch.float32),
            edge_index=torch.tensor(np.concatenate([uv.T, uv.T[::-1]], axis=1)),
            A=torch.tensor(A), Q=torch.tensor(Q), node_pad=torch.tensor(pad), node_mask=torch.tensor(mask),
            path_ids=list(pf['path_id']), sources=list(pf['source_node']), destinations=list(pf['destination_node']),
            t=torch.tensor(t, dtype=torch.float32), hops=torch.tensor(hops, dtype=torch.float32),
            y=torch.tensor(pd.to_numeric(gt['rtt_ms']).to_numpy(float), dtype=torch.float32),
            observed=torch.tensor(pf['observed'].to_numpy(int) == 1),
            ok=torch.tensor(~gt['quality_flag'].astype(str).str.contains('rtt_outlier').to_numpy()),
            monitor=list(pf['monitor_id']), loss=torch.tensor(loss, dtype=torch.float32),
            path_geo_feat=pg_feat, path_topo_feat=pt_feat, path_prefix_ids=pg_ids, extra_node_feat=ex_nf)

    tr = [g for g in graphs.values() if g.split == 'train']
    y = torch.cat([g.y[g.ok & g.observed] for g in tr])
    hops = torch.cat([g.hops[g.ok & g.observed] for g in tr])
    log_y = torch.log1p(y)
    rate = torch.log1p(y / hops.clamp(min=1.0))
    norm = {
        'fit_on': 'train graphs only',
        'log_rtt_mean': float(log_y.mean()), 'log_rtt_std': float(log_y.std() or 1.0),
        'rate_mean': float(rate.mean()), 'rate_std': float(rate.std() or 1.0),
        'prior_edge_ms': float((y / hops.clamp(min=1.0)).median().clamp(min=1.0)),
        'node_stats': node_stats, 'edge_stats': edge_stats,
        'edge_dim': (2 if has_geo else 1) + (2 if has_extra_edge else 0),
        'extra_node_dim': len(EXTRA_NODE_COLS) if has_extra_node else 0,
        'path_topo_dim': 1 if has_cross_cnt else 0,
        'path_geo_dim': 3 if has_path_geo else 0,
        'prefix_vocab_size': len(prefix_vocab) + 1 if has_prefix else 0,
        'country_vocab_size': len(country_vocab) + 1 if has_path_geo else 0,
        'has_real_timestamps': has_real_timestamps,
        'has_prefix': has_prefix,
        'has_path_geo': has_path_geo,
    }
    return graphs, norm


def describe(graphs):
    rows = []
    for g in graphs.values():
        rows.append({'graph': g.gid, 'split': g.split, 'nodes': len(g.node_ids), 'edges': g.A.shape[1],
                     'paths': g.n_paths, 'observed': int(g.observed.sum()), 'hidden': int((~g.observed).sum()),
                     'outliers': int((~g.ok).sum()), 'median_rtt_ms': float(g.y[g.ok].median())})
    return pd.DataFrame(rows)
