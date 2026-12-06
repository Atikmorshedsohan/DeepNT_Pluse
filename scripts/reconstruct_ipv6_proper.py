r"""Proper flag-based CAIDA Scamper Warts IPv6 parser, 20-trace audit, and clean dataset reconstruction.

Fixes 3 critical bugs in Reconstruct_IPv6.ipynb:
1. Parses variable-length flag-based scamper trace & hop records instead of scanning for 0x10 0x02 + fixed offset (which read tx.tv_usec as RTT!).
2. Extracts src/dst from the trace header rather than duplicating header dst_ip as hop[1].
3. Extracts real UTC measurement timestamps and records rtt_source ('destination_reply' vs 'last_responsive_hop').
"""
import datetime
import ipaddress
import json
import struct
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATASET_DIR = Path(r'C:\Users\KINGDOM\Desktop\Thesis\DataSet')
OUT_DIR = Path(r'C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\reconstructed_dataset\ipv6_proper_test')

WARTS_CONFIG_V6 = [
    {'gid': 'graph_01', 'file': 'topology-ipv6-01.warts', 'monitor': 'scq-es', 'split': 'train'},
    {'gid': 'graph_02', 'file': 'topology-ipv6-02.warts', 'monitor': 'prg-cz', 'split': 'train'},
    {'gid': 'graph_03', 'file': 'topology-ipv6-03.warts', 'monitor': 'cdg4-fr', 'split': 'val'},
    {'gid': 'graph_04', 'file': 'topology-ipv6-04.warts', 'monitor': 'san-us', 'split': 'train'},
    {'gid': 'graph_05', 'file': 'topology-ipv6-05.warts', 'monitor': 'iad-us', 'split': 'test'},
]

HOP_PARAMS = [
    (1, 'u32'), (2, 'u8'), (3, 'u8'), (4, 'u8'), (5, 'u8'),
    (6, 'u32'), (7, 'u16'), (8, 'u16'), (9, 'u16'), (10, 'u16'),
    (11, 'u8'), (12, 'u8'), (13, 'u8'), (14, 'u8'), (15, 'u16'),
    (16, 'u16'), (17, 'u16'), (18, 'addr'), (19, 'tv'), (20, 'u32'),
]


def read_flags(buf: bytes, pos: int):
    flags = []
    while True:
        b = buf[pos]
        pos += 1
        flags.append(b & 0x7F)
        if not (b & 0x80):
            break
    bits = set()
    for i, byte in enumerate(flags):
        for bit in range(7):
            if byte & (1 << bit):
                bits.add(i * 7 + bit + 1)
    return bits, pos


def read_warts_addr(buf: bytes, pos: int, addr_table: dict):
    alen = buf[pos]
    pos += 1
    if alen == 0:
        aid = struct.unpack('>I', buf[pos:pos + 4])[0]
        pos += 4
        return addr_table.get(aid), pos
    atype = buf[pos]
    pos += 1
    raw = buf[pos:pos + alen]
    pos += alen
    if atype == 1 and alen == 4:
        ip = str(ipaddress.IPv4Address(raw))
    elif atype == 2 and alen == 16:
        ip = str(ipaddress.IPv6Address(raw))
    else:
        ip = raw.hex()
    addr_table[len(addr_table) + 1] = ip
    return ip, pos


def parse_trace_proper(payload: bytes):
    addr_table = {}
    bits, pos = read_flags(payload, 0)
    plen = struct.unpack('>H', payload[pos:pos + 2])[0]
    pos += 2
    p_end = pos + plen
    pbytes = payload[pos:p_end]

    # list_id (4), cycle_id (4), timeval (8)
    sec, usec = struct.unpack('>II', pbytes[8:16])
    # In scamper v6 allpref traces (plen=77), src & dst are the trailing two 18-byte IPv6 addresses
    src_ip, q = read_warts_addr(pbytes, plen - 36, addr_table)
    dst_ip, _ = read_warts_addr(pbytes, q, addr_table)

    pos = p_end
    nhops = struct.unpack('>H', payload[pos:pos + 2])[0]
    pos += 2
    hops = []
    for _ in range(nhops):
        hbits, pos = read_flags(payload, pos)
        hplen = struct.unpack('>H', payload[pos:pos + 2])[0]
        pos += 2
        h_end = pos + hplen
        hvals = {}
        hp = pos
        for fid, ftype in HOP_PARAMS:
            if fid not in hbits or hp >= h_end:
                continue
            if ftype == 'u8':
                hvals[fid] = payload[hp]
                hp += 1
            elif ftype == 'u16':
                hvals[fid] = struct.unpack('>H', payload[hp:hp + 2])[0]
                hp += 2
            elif ftype == 'u32':
                hvals[fid] = struct.unpack('>I', payload[hp:hp + 4])[0]
                hp += 4
            elif ftype == 'tv':
                s, u = struct.unpack('>II', payload[hp:hp + 8])
                hp += 8
                hvals[fid] = (s, u)
            elif ftype == 'addr':
                hvals[fid], hp = read_warts_addr(payload, hp, addr_table)
        pos = h_end
        hops.append(hvals)

    # Extract RTT: destination reply if dst_ip replied, else last responsive hop
    dst_rtts = [h[6] / 1000.0 for h in hops if 18 in h and h[18] == dst_ip and 6 in h]
    if dst_rtts:
        rtt_ms = float(dst_rtts[-1])
        rtt_source = 'destination_reply'
    else:
        all_rtts = [h[6] / 1000.0 for h in hops if 6 in h]
        if not all_rtts:
            return None
        rtt_ms = float(all_rtts[-1])
        rtt_source = 'last_responsive_hop'

    # Clean hop sequence: [src_ip] + responsive hop IPs (excluding link-local/unspecified, deduplicated)
    seq = [src_ip]
    for h in hops:
        ip = h.get(18)
        if not ip or ip.startswith('fe80:') or ip == '::':
            continue
        if ip != seq[-1]:
            seq.append(ip)
    if len(seq) < 2 or len(set(seq)) != len(seq):
        return None

    ts_utc = datetime.datetime.fromtimestamp(sec, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    return {
        'src_ip': src_ip,
        'dst_ip': dst_ip,
        'hops': seq,
        'rtt_ms': rtt_ms,
        'rtt_source': rtt_source,
        'timestamp': ts_utc,
        'buggy_tv_usec_ms': usec / 1000.0,
    }


def legacy_buggy_extract(payload: bytes):
    """Exact replica of Reconstruct_IPv6.ipynb's buggy extractor for side-by-side audit."""
    pos, n = 0, len(payload)
    hop_offsets = []
    while pos < n - 17:
        if payload[pos] == 0x10 and payload[pos + 1] == 0x02:
            hop_offsets.append(pos)
            pos += 18
            continue
        pos += 1
    hops, dst_rtt_ms = [], None
    for off in hop_offsets:
        try:
            ip_str = str(ipaddress.IPv6Address(payload[off + 2:off + 18]))
            if not (ip_str.startswith('fe80:') or ip_str == '::'):
                hops.append(ip_str)
        except Exception:
            pass
        if off + 26 <= n:
            val = struct.unpack('>I', payload[off + 22:off + 26])[0] / 1000.0
            if 0.05 <= val <= 2000.0:
                dst_rtt_ms = val
    return len(hops), dst_rtt_ms


def audit_20_traces():
    wfile = DATASET_DIR / 'topology-ipv6-01.warts'
    print('=== 20-TRACE PARSER AUDIT (topology-ipv6-01.warts) ===')
    with open(wfile, 'rb') as f:
        cnt = 0
        while cnt < 20:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            magic, otype, length = struct.unpack('>HHI', hdr)
            payload = f.read(length)
            if otype != 0x0006:
                continue
            rec = parse_trace_proper(payload)
            old_nhops, old_rtt = legacy_buggy_extract(payload)
            if rec:
                print(
                    f"#{cnt:02d} | proper_hops={len(rec['hops']):2d} (old={old_nhops:2d}) | "
                    f"proper_rtt={rec['rtt_ms']:8.3f} ms ({rec['rtt_source']:19s}) | "
                    f"old_buggy_rtt={old_rtt if old_rtt else -1:8.3f} ms"
                )
                cnt += 1


RTT_MIN_MS, RTT_MAX_MS = 0.05, 1000.0


def build_clean_ipv6_dataset(paths_per_graph=1500, obs_rate=0.45, seed=2026):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'tomography').mkdir(exist_ok=True)

    path_rows, truth_rows, node_rows, edge_rows = [], [], [], []
    A_blocks = []

    for cfg in WARTS_CONFIG_V6:
        gid, fname, monitor, split = cfg['gid'], cfg['file'], cfg['monitor'], cfg['split']
        wfile = DATASET_DIR / fname
        clean_items = []
        with open(wfile, 'rb') as f:
            while len(clean_items) < paths_per_graph:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                magic, otype, length = struct.unpack('>HHI', hdr)
                if magic != 0x1205:
                    break
                payload = f.read(length)
                if len(payload) < length:
                    break
                if otype == 0x0006:
                    rec = parse_trace_proper(payload)
                    if rec and rec['rtt_ms'] >= RTT_MIN_MS:
                        clean_items.append(rec)

        G = nx.Graph()
        for it in clean_items:
            hops = it['hops']
            for a, b in zip(hops[:-1], hops[1:]):
                u, v = (a, b) if a < b else (b, a)
                if not G.has_edge(u, v):
                    G.add_edge(u, v, edge_id=f'{u}-{v}', path_count=0)
                G[u][v]['path_count'] += 1

        n_obs = int(round(obs_rate * len(clean_items)))
        obs_mask = np.zeros(len(clean_items), dtype=int)
        g_num = int(gid.split('_')[1])
        obs_mask[np.random.default_rng(seed + g_num).choice(len(clean_items), n_obs, replace=False)] = 1

        edges_list = sorted(G.edges(), key=lambda e: (min(e), max(e)))
        edge_to_idx = {f'{min(u, v)}-{max(u, v)}': i for i, (u, v) in enumerate(edges_list)}
        A = np.zeros((len(clean_items), len(edges_list)), dtype=np.float32)

        for k, it in enumerate(clean_items):
            hops = it['hops']
            eids = [f'{min(a, b)}-{max(a, b)}' for a, b in zip(hops[:-1], hops[1:])]
            for eid in eids:
                A[k, edge_to_idx[eid]] = 1.0
            pid = f'{gid}_p{k:05d}'
            path_rows.append({
                'graph_id': gid, 'path_id': pid, 'split': split,
                'source_node': hops[0], 'destination_node': hops[-1],
                'path_nodes': '|'.join(hops), 'path_edges': '|'.join(eids), 'path_length': len(eids),
                'measurement_time': it['timestamp'], 'monitor_id': monitor,
                'measurement_method': 'caida_ark_scamper_warts_proper', 'observed': int(obs_mask[k]),
                'raw_measurement_id': f'{monitor}_tr_{k:05d}',
            })
            q_flag = 'ok' if RTT_MIN_MS <= it['rtt_ms'] <= RTT_MAX_MS else 'rtt_outlier_high'
            truth_rows.append({
                'path_id': pid, 'rtt_ms': it['rtt_ms'], 'rtt_raw': it['rtt_ms'], 'rtt_raw_unit': 'ms',
                'rtt_source': it['rtt_source'], 'packet_loss': np.nan, 'quality_flag': q_flag,
            })

        sp.save_npz(OUT_DIR / 'tomography' / f'A_{gid}.npz', sp.csr_matrix(A))
        A_blocks.append(sp.csr_matrix(A))

        # Structural node features (zero target leakage)
        n_nodes = G.number_of_nodes()
        deg = dict(G.degree())
        cc = nx.clustering(G)
        pr = nx.pagerank(G, max_iter=100)
        clos = nx.closeness_centrality(G)
        betw = nx.betweenness_centrality(G, k=min(200, n_nodes), seed=seed)
        kcore = nx.core_number(G)
        for nid in sorted(G.nodes()):
            d = deg[nid]
            node_rows.append({
                'graph_id': gid, 'node_id': nid,
                'interface_count': d, 'degree': d,
                'norm_degree': d / max(1, n_nodes - 1),
                'clustering_coeff': cc[nid], 'pagerank': pr[nid],
                'closeness_centrality': clos[nid], 'betweenness_centrality': betw[nid],
                'k_core': kcore[nid],
            })
        for u, v in edges_list:
            edge_rows.append({
                'graph_id': gid, 'edge_id': f'{u}-{v}', 'src': u, 'dst': v,
                'path_count_all': G[u][v]['path_count'],
            })

        rtts = np.array([it['rtt_ms'] for it in clean_items])
        src_counts = pd.Series([it['rtt_source'] for it in clean_items]).value_counts().to_dict()
        print(f"{gid} ({monitor}, {split}): {n_nodes} nodes, {len(edges_list)} edges, {len(clean_items)} paths | "
              f"median RTT={np.median(rtts):.2f} ms | sources={src_counts}")

    sp.save_npz(OUT_DIR / 'tomography' / 'A_matrix.npz', sp.block_diag(A_blocks, format='csr'))
    pd.DataFrame(node_rows).to_csv(OUT_DIR / 'node_features.csv', index=False)
    pd.DataFrame(edge_rows).to_csv(OUT_DIR / 'edge_features.csv', index=False)
    df_paths = pd.DataFrame(path_rows)
    df_paths.to_csv(OUT_DIR / 'paths_all.csv', index=False)
    df_paths[df_paths['observed'] == 1].to_csv(OUT_DIR / 'paths_observed.csv', index=False)
    df_paths[df_paths['observed'] == 0].to_csv(OUT_DIR / 'paths_unobserved.csv', index=False)
    df_truth = pd.DataFrame(truth_rows)
    df_truth.to_csv(OUT_DIR / 'path_ground_truth.csv', index=False)

    r = df_truth['rtt_ms'].to_numpy()
    hist, edges = np.histogram(r, bins=[0, 25, 50, 100, 150, 200, 300, 500, 1000, 2000])
    print('\n=== CLEAN IPv6 RTT HISTOGRAM (7,500 paths) ===')
    print('min:', round(r.min(), 2), 'median:', round(np.median(r), 2), 'mean:', round(r.mean(), 2), 'max:', round(r.max(), 2))
    print('bins:', list(zip([f'{edges[i]}-{edges[i+1]}' for i in range(len(hist))], hist.tolist())))
    (OUT_DIR / 'config.json').write_text(json.dumps({
        'dataset': 'IPv6 CAIDA Ark Traceroutes (Proper Flag-Based Warts Parser)',
        'num_graphs': 5, 'total_paths': len(df_paths),
        'total_nodes': len(node_rows), 'total_edges': len(edge_rows),
    }, indent=2))


if __name__ == '__main__':
    audit_20_traces()
    build_clean_ipv6_dataset()
