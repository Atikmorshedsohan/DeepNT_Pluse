r"""Build a 10-graph, ~20k+ real-node IPv6 dataset from all 5 CAIDA .warts files and re-verify all contracts.

Strict rules:
- 10 graphs total (2 per monitor, 6 train / 2 val / 2 test).
- NO placeholder nodes for anonymous hops; NO relaxed RTT/loop filters.
- Proper flag-based Warts parser + real UTC timestamps + GeoLite2 + node/edge/path features.
- Re-verifies load_dataset(), tomography matrix A.sum(1)==hops, RTT distribution, and hidden edge_coverage.
"""
import ipaddress
import json
import struct
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scripts.geo_utils import DEFAULT_GEOLITE_DIR, haversine_km, load_locations_map, lookup_cidr_blocks
from scripts.reconstruct_ipv6_proper import DATASET_DIR, parse_trace_proper

OUT_DIR = Path(r'C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\reconstructed_dataset\ipv6')
RTT_MIN_MS, RTT_MAX_MS = 0.05, 1000.0


def _p32(ip: str) -> str:
    try:
        return str(ipaddress.IPv6Network(f'{ip}/32', strict=False))
    except ValueError:
        return 'UNK'


def _p48(ip: str) -> str:
    try:
        return str(ipaddress.IPv6Network(f'{ip}/48', strict=False))
    except ValueError:
        return 'UNK'


def _iid_type(ip: str) -> int:
    try:
        raw = ipaddress.IPv6Address(ip).packed
        iid = int.from_bytes(raw[8:], 'big')
        if iid <= 255:
            return 0
        if raw[11] == 0xFF and raw[12] == 0xFE:
            return 1
        return 2
    except ValueError:
        return 2

MONITORS_10G = [
    ('topology-ipv6-01.warts', 'scq-es', [('graph_01', 'train'), ('graph_02', 'train')]),
    ('topology-ipv6-02.warts', 'prg-cz', [('graph_03', 'train'), ('graph_04', 'train')]),
    ('topology-ipv6-03.warts', 'cdg4-fr', [('graph_05', 'train'), ('graph_06', 'val')]),
    ('topology-ipv6-04.warts', 'san-us', [('graph_07', 'train'), ('graph_08', 'val')]),
    ('topology-ipv6-05.warts', 'iad-us', [('graph_09', 'test'), ('graph_10', 'test')]),
]


def build_20k_10graph_ipv6(scan_per_file=250000, paths_per_file=18000, max_per_prefix=60, obs_rate=0.45, seed=2026):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'tomography').mkdir(exist_ok=True)

    loc_map = load_locations_map(DEFAULT_GEOLITE_DIR)
    blocks_v6 = DEFAULT_GEOLITE_DIR / 'GeoLite2-City-Blocks-IPv6.csv'

    per_graph_items = []
    all_selected_ips = set()

    for fname, monitor, g_specs in MONITORS_10G:
        wfile = DATASET_DIR / fname
        by_prefix = defaultdict(list)
        scanned = 0
        with open(wfile, 'rb') as f:
            while scanned < scan_per_file:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                magic, otype, length = struct.unpack('>HHI', hdr)
                if magic != 0x1205:
                    break
                payload = f.read(length)
                if len(payload) < length:
                    break
                if otype != 0x0006:
                    continue
                rec = parse_trace_proper(payload)
                if rec and rec['rtt_ms'] >= RTT_MIN_MS and len(rec['hops']) >= 3:
                    by_prefix[_p32(rec['dst_ip'])].append(rec)
                    scanned += 1

        # Prioritise /32 clusters with >=2 traces (capped at max_per_prefix for broad real-node diversity), then fill
        clusters = sorted(by_prefix.values(), key=lambda r: -len(r))
        selected = []
        for recs in clusters:
            if len(recs) >= 2:
                selected.extend(recs[:max_per_prefix])
            if len(selected) >= paths_per_file:
                break
        if len(selected) < paths_per_file:
            used = {id(r) for r in selected}
            for recs in clusters:
                for r in recs:
                    if id(r) not in used:
                        selected.append(r)
                        if len(selected) >= paths_per_file:
                            break
                if len(selected) >= paths_per_file:
                    break
        selected = selected[:paths_per_file]
        selected.sort(key=lambda r: r['timestamp'])
        for it in selected:
            all_selected_ips.add(it['hops'][0])
            all_selected_ips.add(it['hops'][-1])

        half = len(selected) // 2
        per_graph_items.append((g_specs[0][0], monitor, g_specs[0][1], selected[:half]))
        per_graph_items.append((g_specs[1][0], monitor, g_specs[1][1], selected[half:]))
        print(f"Scanned {fname} ({monitor:7s}): {scanned:6,d} valid -> {len(selected):5,d} paths -> 2 graphs")

    print(f"Resolving GeoLite2 for {len(all_selected_ips):,} unique endpoint IPs...")
    geo_map = lookup_cidr_blocks(all_selected_ips, blocks_v6, loc_map, is_v6=True)

    path_rows, truth_rows, node_rows, edge_rows, A_blocks = [], [], [], [], []
    cov_all = []
    unique_nodes_global = set()

    for g_idx, (gid, monitor, split, chunk) in enumerate(per_graph_items):
        G = nx.Graph()
        edge_pos_sum = defaultdict(float)
        edge_pos_cnt = defaultdict(int)
        for it in chunk:
            hops = it['hops']
            L = max(1, len(hops) - 1)
            for pos_i, (a, b) in enumerate(zip(hops[:-1], hops[1:])):
                u, v = (a, b) if a < b else (b, a)
                if not G.has_edge(u, v):
                    G.add_edge(u, v, edge_id=f'{u}-{v}', path_count=0)
                G[u][v]['path_count'] += 1
                edge_pos_sum[(u, v)] += (pos_i + 1) / L
                edge_pos_cnt[(u, v)] += 1

        n_obs = int(round(obs_rate * len(chunk)))
        obs_mask = np.zeros(len(chunk), dtype=int)
        obs_mask[np.random.default_rng(seed + g_idx + 1).choice(len(chunk), n_obs, replace=False)] = 1

        edges_list = sorted(G.edges(), key=lambda e: (min(e), max(e)))
        edge_to_idx = {f'{min(u, v)}-{max(u, v)}': i for i, (u, v) in enumerate(edges_list)}
        A = np.zeros((len(chunk), len(edges_list)), dtype=np.float32)

        for k, it in enumerate(chunk):
            hops = it['hops']
            eids = [f'{min(a, b)}-{max(a, b)}' for a, b in zip(hops[:-1], hops[1:])]
            for eid in eids:
                A[k, edge_to_idx[eid]] = 1.0
            cross_cnt = sum(1 for a, b in zip(hops[:-1], hops[1:]) if _p48(a) != _p48(b))
            src, dst = hops[0], hops[-1]
            sg, dg = geo_map.get(src), geo_map.get(dst)
            dst_cc = dg[0] if (dg and dg[0]) else 'UNK'
            if sg and dg and not (np.isnan(sg[1]) or np.isnan(dg[1])):
                dkm = round(haversine_km(sg[1], sg[2], dg[1], dg[2]), 2)
                lb_ms = round(dkm / 100.0, 3)
            else:
                dkm, lb_ms = np.nan, np.nan

            pid = f'{gid}_p{k:05d}'
            path_rows.append({
                'graph_id': gid, 'path_id': pid, 'split': split,
                'source_node': src, 'destination_node': dst,
                'path_nodes': '|'.join(hops), 'path_edges': '|'.join(eids), 'path_length': len(eids),
                'measurement_time': it['timestamp'], 'monitor_id': monitor,
                'measurement_method': 'caida_ark_scamper_warts_proper', 'observed': int(obs_mask[k]),
                'raw_measurement_id': f'{monitor}_20k_{g_idx}_{k:05d}',
                'dst_p32': _p32(dst), 'tail_p32_1': _p32(hops[-1]),
                'tail_p32_2': _p32(hops[-2] if len(hops) >= 2 else hops[-1]),
                'dst_country': dst_cc, 'src_dst_dist_km': dkm, 'phys_lb_ms': lb_ms,
                'cross_p48_count': cross_cnt,
            })
            q_flag = 'ok' if RTT_MIN_MS <= it['rtt_ms'] <= RTT_MAX_MS else 'rtt_outlier_high'
            truth_rows.append({
                'path_id': pid, 'rtt_ms': it['rtt_ms'], 'rtt_raw': it['rtt_ms'], 'rtt_raw_unit': 'ms',
                'rtt_source': it['rtt_source'], 'packet_loss': np.nan, 'quality_flag': q_flag,
            })

        ok_mask = np.array([RTT_MIN_MS <= it['rtt_ms'] <= RTT_MAX_MS for it in chunk])
        obs_edges = (A[(obs_mask == 1) & ok_mask].sum(axis=0) > 0).astype(float)
        hid_A = A[(obs_mask == 0) & ok_mask]
        hid_cov = (hid_A @ obs_edges) / np.maximum(hid_A.sum(axis=1), 1.0)
        cov_all.append(hid_cov)

        sp.save_npz(OUT_DIR / 'tomography' / f'A_{gid}.npz', sp.csr_matrix(A))
        A_blocks.append(sp.csr_matrix(A))

        n_nodes = G.number_of_nodes()
        unique_nodes_global.update(G.nodes())
        deg = dict(G.degree())
        cc = nx.clustering(G)
        pr = nx.pagerank(G, max_iter=100)
        clos = nx.closeness_centrality(G)
        betw = nx.betweenness_centrality(G, k=min(150, n_nodes), seed=seed)
        kcore = nx.core_number(G)
        root_node = chunk[0]['hops'][0]
        bfs_d = nx.single_source_shortest_path_length(G, root_node) if root_node in G else {}

        for nid in sorted(G.nodes()):
            d = deg[nid]
            node_rows.append({
                'graph_id': gid, 'node_id': nid,
                'interface_count': d, 'degree': d,
                'norm_degree': d / max(1, n_nodes - 1),
                'clustering_coeff': cc[nid], 'pagerank': pr[nid],
                'closeness_centrality': clos[nid], 'betweenness_centrality': betw[nid],
                'k_core': kcore[nid],
                'bfs_depth': bfs_d.get(nid, 10),
                'is_leaf': 1 if d <= 1 else 0,
                'iid_type': _iid_type(nid),
            })
        for u, v in edges_list:
            edge_rows.append({
                'graph_id': gid, 'edge_id': f'{u}-{v}', 'src': u, 'dst': v,
                'path_count_all': G[u][v]['path_count'],
                'cross_p48': 1 if _p48(u) != _p48(v) else 0,
                'mean_hop_pos': round(edge_pos_sum[(u, v)] / max(1, edge_pos_cnt[(u, v)]), 4),
            })

        print(f"  {gid} ({monitor:7s}, {split:5s}): {n_nodes:5d} nodes, {len(edges_list):5d} edges, "
              f"mean_deg={2*len(edges_list)/n_nodes:.2f}, hidden_edge_cov={hid_cov.mean():.3f}")

    sp.save_npz(OUT_DIR / 'tomography' / 'A_matrix.npz', sp.block_diag(A_blocks, format='csr'))
    pd.DataFrame(node_rows).to_csv(OUT_DIR / 'node_features.csv', index=False)
    pd.DataFrame(edge_rows).to_csv(OUT_DIR / 'edge_features.csv', index=False)
    df_paths = pd.DataFrame(path_rows)
    df_paths.to_csv(OUT_DIR / 'paths_all.csv', index=False)
    df_paths[df_paths['observed'] == 1].to_csv(OUT_DIR / 'paths_observed.csv', index=False)
    df_paths[df_paths['observed'] == 0].to_csv(OUT_DIR / 'paths_unobserved.csv', index=False)
    df_truth = pd.DataFrame(truth_rows)
    df_truth.to_csv(OUT_DIR / 'path_ground_truth.csv', index=False)

    mean_cov = float(np.concatenate(cov_all).mean())
    print(f"\nTOTAL: 10 graphs | {len(node_rows):,} nodes ({len(unique_nodes_global):,} unique) | "
          f"{len(edge_rows):,} edges | {len(df_paths):,} paths | mean hidden edge_coverage={mean_cov:.3f}")
    (OUT_DIR / 'config.json').write_text(json.dumps({
        'dataset': 'IPv6 20k+ 10-Graph Real-Topology (Strict Filter, Proper Warts, PathGeo)',
        'num_graphs': 10, 'total_paths': len(df_paths),
        'total_nodes': len(node_rows), 'unique_nodes': len(unique_nodes_global),
        'total_edges': len(edge_rows), 'mean_hidden_edge_coverage': mean_cov,
    }, indent=2))


def verify_dataset():
    import torch
    from deepnt_plus.data import load_dataset
    graphs, norm = load_dataset(OUT_DIR)
    df_t = pd.read_csv(OUT_DIR / 'path_ground_truth.csv')
    ok_r = df_t[df_t['quality_flag'] == 'ok']['rtt_ms']
    print("\n=== IPv6 DATA RE-VERIFICATION ===")
    print(f"Graphs loaded: {len(graphs)} | splits: { {k: g.split for k, g in graphs.items()} }")
    print(f"norm flags: extra_node_dim={norm['extra_node_dim']}, edge_dim={norm['edge_dim']}, "
          f"path_geo_dim={norm['path_geo_dim']}, has_real_timestamps={norm['has_real_timestamps']}, has_path_geo={norm['has_path_geo']}")
    print(f"RTT ok count: {len(ok_r):,}/{len(df_t):,} | outliers: {(df_t['quality_flag']!='ok').sum():,} | "
          f"min={ok_r.min():.2f}, median={ok_r.median():.2f}, mean={ok_r.mean():.2f}, max={ok_r.max():.2f} ms")
    for gid, g in graphs.items():
        assert torch.allclose(g.A.sum(1), g.hops), f"{gid}: A sum != hops"
        assert torch.isfinite(g.x).all() and torch.isfinite(g.y).all(), f"{gid}: non-finite tensors"
    print("All 10 graphs passed load_dataset(), A.sum(1)==hops, and finiteness checks!")


if __name__ == '__main__':
    build_20k_10graph_ipv6()
    verify_dataset()
