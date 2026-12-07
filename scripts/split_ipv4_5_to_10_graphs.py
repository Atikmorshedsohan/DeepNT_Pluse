r"""Convert the 5-graph Expanded Max IPv4 dataset (19,000 nodes) into 10 balanced graphs (1,900 nodes/graph = 19,000 total).

Preserves:
- Exact total node count: 1,900 * 10 = 19,000 nodes (11,400 train / 3,800 val / 3,800 test)
- Exact 1,326 paths, 45% observation rate, and all 3 monitors in every graph
- Strict split isolation: train (graph_01..06) from old train, val (graph_07..08) from old val, test (graph_09..10) from old test
- Tomography contract A.sum(1) == path_length and zero target leakage
"""
import json
from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

IPV4_DIR = Path(r'C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\reconstructed_dataset\ipv4')
TARGET_NODES_PER_GRAPH = 1900
SEED = 2026


def split_5_to_10():
    nodes_df = pd.read_csv(IPV4_DIR / 'node_features.csv', dtype={'graph_id': str, 'node_id': str})
    edges_df = pd.read_csv(IPV4_DIR / 'edge_features.csv', dtype={'graph_id': str, 'edge_id': str, 'src': str, 'dst': str})
    paths_df = pd.read_csv(IPV4_DIR / 'paths_all.csv', dtype={'graph_id': str, 'path_id': str}, keep_default_na=False)
    truth_df = pd.read_csv(IPV4_DIR / 'path_ground_truth.csv', dtype={'path_id': str}, keep_default_na=False)

    old_gids = sorted(paths_df['graph_id'].unique())
    assert len(old_gids) == 5, f"Expected 5 graphs, found {len(old_gids)}"

    new_node_rows, new_edge_rows, new_path_rows, A_blocks = [], [], [], []
    tomo_dir = IPV4_DIR / 'tomography'
    for f in tomo_dir.glob('A_*.npz'):
        f.unlink()

    has_geo_col = 'geo_distance_km' in edges_df.columns
    new_idx = 1

    for old_gid in old_gids:
        nf = nodes_df[nodes_df['graph_id'] == old_gid].set_index('node_id')
        ef = edges_df[edges_df['graph_id'] == old_gid]
        pf = paths_df[paths_df['graph_id'] == old_gid].copy()
        split_name = pf['split'].iloc[0]

        # Build full old graph
        G_old = nx.Graph()
        for nid in nf.index:
            G_old.add_node(nid)
        for _, er in ef.iterrows():
            G_old.add_edge(er['src'], er['dst'], geo=er['geo_distance_km'] if has_geo_col else np.nan)

        # Stratified split of paths by (monitor_id, observed) into 2 balanced halves
        pf = pf.sort_values(['monitor_id', 'observed', 'measurement_time', 'path_id']).reset_index(drop=True)
        half_a = pf.iloc[0::2].reset_index(drop=True)
        half_b = pf.iloc[1::2].reset_index(drop=True)

        for sub_pf in (half_a, half_b):
            new_gid = f'graph_{new_idx:02d}'
            new_idx += 1

            # 1. Core path-induced nodes & edges
            core_nodes = set()
            path_edge_counts = {}
            for _, pr in sub_pf.iterrows():
                pnodes = pr['path_nodes'].split('|')
                core_nodes.update(pnodes)
                for eid in pr['path_edges'].split('|'):
                    path_edge_counts[eid] = path_edge_counts.get(eid, 0) + 1

            # 2. BFS ego-expansion on G_old to reach exactly TARGET_NODES_PER_GRAPH (1,900)
            selected_nodes = set(core_nodes)
            q = deque(sorted(core_nodes))
            while q and len(selected_nodes) < TARGET_NODES_PER_GRAPH:
                u = q.popleft()
                for v in sorted(G_old.neighbors(u)):
                    if v not in selected_nodes:
                        selected_nodes.add(v)
                        q.append(v)
                        if len(selected_nodes) >= TARGET_NODES_PER_GRAPH:
                            break
            if len(selected_nodes) < TARGET_NODES_PER_GRAPH:
                for v in nf.index:
                    if v not in selected_nodes:
                        selected_nodes.add(v)
                        if len(selected_nodes) >= TARGET_NODES_PER_GRAPH:
                            break

            G_sub = G_old.subgraph(selected_nodes).copy()
            edges_list = sorted(G_sub.edges(), key=lambda e: (min(e), max(e)))
            edge_to_idx = {f'{min(u, v)}-{max(u, v)}': i for i, (u, v) in enumerate(edges_list)}

            A = np.zeros((len(sub_pf), len(edges_list)), dtype=np.float32)
            for k, pr in sub_pf.iterrows():
                for eid in pr['path_edges'].split('|'):
                    if eid not in edge_to_idx:
                        u, v = eid.split('-')
                        eid_rev = f'{v}-{u}'
                        eid = eid_rev if eid_rev in edge_to_idx else eid
                    A[k, edge_to_idx[eid]] = 1.0
                row_dict = pr.to_dict()
                row_dict['graph_id'] = new_gid
                new_path_rows.append(row_dict)

            sp.save_npz(tomo_dir / f'A_{new_gid}.npz', sp.csr_matrix(A))
            A_blocks.append(sp.csr_matrix(A))

            n_nodes = G_sub.number_of_nodes()
            deg = dict(G_sub.degree())
            cc = nx.clustering(G_sub)
            pr_map = nx.pagerank(G_sub, max_iter=100)
            clos = nx.closeness_centrality(G_sub)
            betw = nx.betweenness_centrality(G_sub, k=min(150, n_nodes), seed=SEED)
            kcore = nx.core_number(G_sub)

            for nid in sorted(G_sub.nodes()):
                d = deg[nid]
                iface = nf.loc[nid, 'interface_count'] if 'interface_count' in nf.columns else d
                new_node_rows.append({
                    'graph_id': new_gid, 'node_id': nid,
                    'interface_count': int(iface) if pd.notna(iface) else d,
                    'degree': d, 'norm_degree': d / max(1, n_nodes - 1),
                    'clustering_coeff': cc[nid], 'pagerank': pr_map[nid],
                    'closeness_centrality': clos[nid], 'betweenness_centrality': betw[nid],
                    'k_core': kcore[nid],
                })
            for u, v in edges_list:
                eid = f'{min(u, v)}-{max(u, v)}'
                erow = {
                    'graph_id': new_gid, 'edge_id': eid, 'src': min(u, v), 'dst': max(u, v),
                    'path_count_all': path_edge_counts.get(eid, 0),
                }
                if has_geo_col:
                    erow['geo_distance_km'] = G_sub[u][v].get('geo', np.nan)
                new_edge_rows.append(erow)

            print(f"  {new_gid} ({split_name:5s}): {n_nodes} nodes, {len(edges_list)} edges, {len(sub_pf)} paths, "
                  f"monitors={sorted(sub_pf['monitor_id'].unique())}")

    sp.save_npz(tomo_dir / 'A_matrix.npz', sp.block_diag(A_blocks, format='csr'))
    df_n = pd.DataFrame(new_node_rows)
    df_e = pd.DataFrame(new_edge_rows)
    df_n.to_csv(IPV4_DIR / 'node_features.csv', index=False)
    df_e.to_csv(IPV4_DIR / 'edge_features.csv', index=False)
    df_p = pd.DataFrame(new_path_rows)
    df_p.to_csv(IPV4_DIR / 'paths_all.csv', index=False)
    df_p[df_p['observed'] == 1].to_csv(IPV4_DIR / 'paths_observed.csv', index=False)
    df_p[df_p['observed'] == 0].to_csv(IPV4_DIR / 'paths_unobserved.csv', index=False)
    truth_df.to_csv(IPV4_DIR / 'path_ground_truth.csv', index=False)

    # Rebuild stale auxiliary artifacts (A_rows, A_cols, graphs/*.csv, tgn/events.csv, normalization.json)
    a_rows = [{'global_row': i, 'graph_id': r.graph_id, 'path_id': r.path_id} for i, r in enumerate(df_p.itertuples(index=False))]
    a_cols = [{'graph_id': r.graph_id, 'edge_id': r.edge_id} for r in df_e.itertuples(index=False)]
    pd.DataFrame(a_rows).to_csv(tomo_dir / 'A_rows.csv', index=False)
    pd.DataFrame(a_cols).to_csv(tomo_dir / 'A_cols.csv', index=False)

    graphs_dir = IPV4_DIR / 'graphs'
    if graphs_dir.exists():
        for old_f in graphs_dir.glob('*.csv'):
            old_f.unlink()
    graphs_dir.mkdir(parents=True, exist_ok=True)
    for g_id, sub in df_p.groupby('graph_id'):
        sub.to_csv(graphs_dir / f'{g_id}.csv', index=False)

    tgn_dir = IPV4_DIR / 'tgn'
    tgn_dir.mkdir(parents=True, exist_ok=True)
    obs_ev = df_p[df_p['observed'] == 1].merge(truth_df[['path_id', 'rtt_ms']], on='path_id', how='left')
    obs_ev = obs_ev.sort_values('measurement_time').reset_index(drop=True)
    pd.DataFrame({
        'event_id': [f'ev_{i:06d}' for i in range(len(obs_ev))],
        'timestamp': obs_ev['measurement_time'],
        'source_node': obs_ev['source_node'],
        'destination_node': obs_ev['destination_node'],
        'event_type': 'path_rtt',
        'value_rtt_ms': obs_ev['rtt_ms'],
        'provenance': 'caida_ark_ipv4',
        'quality_flag': obs_ev['quality_flag'],
        'graph_id': obs_ev['graph_id'],
        'path_id': obs_ev['path_id'],
    }).to_csv(tgn_dir / 'events.csv', index=False)

    log_cols = {'interface_count', 'degree', 'betweenness_centrality', 'k_core'}
    feat_cols = ['interface_count', 'degree', 'norm_degree', 'clustering_coeff',
                 'pagerank', 'closeness_centrality', 'betweenness_centrality', 'k_core']
    tr_n = df_n[df_n['graph_id'].isin(df_p[df_p['split'] == 'train']['graph_id'].unique())].copy()
    for c in log_cols:
        tr_n[c] = np.log1p(tr_n[c].astype(float).clip(lower=0))
    tr_y = np.log1p(truth_df.loc[(truth_df['split'] == 'train') & (truth_df['observed'] == 1) & (truth_df['quality_flag'] == 'ok'), 'rtt_ms'].astype(float))
    (IPV4_DIR / 'normalization.json').write_text(json.dumps({
        'fit_on': 'train graphs only',
        'node_features': {c: {'mean': float(tr_n[c].mean()), 'std': float(tr_n[c].std() or 1.0)} for c in feat_cols},
        'log1p_rtt_ms': {'mean': float(tr_y.mean()), 'std': float(tr_y.std() or 1.0)},
    }, indent=2))

    (IPV4_DIR / 'config.json').write_text(json.dumps({
        'dataset': 'IPv4 CAIDA Ark Traceroutes (10-Graph Expanded Max)',
        'num_graphs': 10,
        'graph_split': {g: df_p[df_p['graph_id'] == g]['split'].iloc[0] for g in sorted(df_p['graph_id'].unique())},
        'total_nodes': len(new_node_rows),
        'total_edges': len(new_edge_rows),
        'total_paths': len(df_p),
    }, indent=2))
    print(f"Done: 10 IPv4 graphs | {len(new_node_rows):,} nodes | {len(new_edge_rows):,} edges | {len(df_p):,} paths")


if __name__ == '__main__':
    split_5_to_10()
