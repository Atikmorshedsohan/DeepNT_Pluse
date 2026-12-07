r"""
Build a Clean, Gap-Free, Loop-Free 10-Graph IPv4 Dataset from
C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\real_rtt\caida_real_rtt_supervised.csv.

Uses CAIDA ITDK router alias resolution (midar-iff-snmp.ifaces) and router-level
geolocation (midar-iff-snmp.nodes.geo, with GeoLite2 fallback for unmapped IPs),
and matches the schema of deepnt_plus/data.py:
- Rejects unresponsive_hop_gap / hop_parse_mismatch (contiguous hop_numbers 1..K required)
- Recovers destination_ip at end when destination_hop_number == len(nums) + 1; prepends source_ip
- Resolves IPs to ITDK router nodes N<n> via midar-iff-snmp.ifaces (with IP fallback)
- Rejects loop_in_path (no repeated nodes after router alias resolution)
- Deduplicates identical routes deterministically by earliest start_time
- QC thresholds: 0.05 <= rtt_ms <= 1000.0 ('ok'), else 'rtt_outlier_low' / 'rtt_outlier_high'
- interface_count = real ITDK interface count (1 for unmapped IPs), path_count_all = all-path count
- geo_distance_km = Haversine from ITDK nodes.geo (or GeoLite2 fallback), NaN if unavailable
- Measures cross-split node/edge Jaccard overlap and fits train-only normalization with LOG_COLUMNS
"""

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW_RTT_CSV = Path(r"C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\real_rtt\caida_real_rtt_supervised.csv")
ITDK_IFACES = Path(r"C:\Users\KINGDOM\Desktop\Thesis\DataSet\ipv4\midar-iff-snmp.ifaces")
ITDK_NODES_GEO = Path(r"C:\Users\KINGDOM\Desktop\Thesis\DataSet\ipv4\midar-iff-snmp.nodes.geo")
GEOLITE_MMDB = Path(r"C:\Users\KINGDOM\Desktop\Thesis\DataSet\GeoLite2-City.mmdb")
OUT_DIR = Path(r"C:\Users\KINGDOM\Desktop\Thesis\DeepNT_Output\reconstructed_dataset\ipv4_11k_clean_10graphs")

SEED = 2026
OBSERVATION_RATE = 0.45
EARTH_RADIUS_KM = 6371.0088

SPLIT_MAP = {
    "graph_01": "train",
    "graph_02": "train",
    "graph_03": "train",
    "graph_04": "train",
    "graph_05": "train",
    "graph_06": "train",
    "graph_07": "val",
    "graph_08": "val",
    "graph_09": "test",
    "graph_10": "test",
}
GRAPH_IDS = sorted(SPLIT_MAP.keys())

NODE_FEAT_COLS = [
    "interface_count",
    "degree",
    "norm_degree",
    "clustering_coeff",
    "pagerank",
    "closeness_centrality",
    "betweenness_centrality",
    "k_core",
]
LOG_COLUMNS = {"interface_count", "degree", "betweenness_centrality", "k_core"}


def haversine_km(lat1, lon1, lat2, lon2):
    if any(v is None or pd.isna(v) for v in (lat1, lon1, lat2, lon2)):
        return float("nan")
    r1, c1, r2, c2 = map(math.radians, (float(lat1), float(lon1), float(lat2), float(lon2)))
    dlat = r2 - r1
    dlon = c2 - c1
    a = math.sin(dlat / 2.0) ** 2 + math.cos(r1) * math.cos(r2) * math.sin(dlon / 2.0) ** 2
    return EARTH_RADIUS_KM * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def load_itdk_ifaces_and_geo(target_ips):
    """Map target_ips -> ITDK router node N<n>, count real ITDK interfaces, and load nodes.geo."""
    ip_to_node = {}
    node_iface_counts = Counter()
    node_coords = {}
    if not ITDK_IFACES.exists():
        return ip_to_node, node_iface_counts, node_coords

    print(f"Scanning {ITDK_IFACES.name} for {len(target_ips):,} IPs ...")
    with open(ITDK_IFACES, "r", errors="ignore") as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            p1 = line.find(" ")
            if p1 <= 0:
                continue
            ip = line[:p1]
            if ip in target_ips:
                p2 = line.find(" ", p1 + 1)
                nid = line[p1 + 1 : p2] if p2 > 0 else line[p1 + 1 :].strip()
                ip_to_node[ip] = nid

    matched_nodes = set(ip_to_node.values())
    print(f"ITDK resolved {len(ip_to_node):,} / {len(target_ips):,} IPs -> {len(matched_nodes):,} router nodes")

    if matched_nodes:
        print(f"Counting real ITDK interfaces across {ITDK_IFACES.name} ...")
        with open(ITDK_IFACES, "r", errors="ignore") as f:
            for line in f:
                if not line or line[0] == "#":
                    continue
                p1 = line.find(" ")
                if p1 <= 0:
                    continue
                p2 = line.find(" ", p1 + 1)
                nid = line[p1 + 1 : p2] if p2 > 0 else line[p1 + 1 :].strip()
                if nid in matched_nodes:
                    node_iface_counts[nid] += 1

    if ITDK_NODES_GEO.exists() and matched_nodes:
        with open(ITDK_NODES_GEO, "r", errors="ignore") as f:
            for line in f:
                if not line.startswith("node.geo "):
                    continue
                colon = line.find(":")
                if colon <= 9:
                    continue
                nid = line[9:colon]
                if nid not in matched_nodes:
                    continue
                parts = line[colon + 1 :].split("\t")
                if len(parts) >= 7:
                    try:
                        lat, lon = float(parts[5]), float(parts[6])
                        if not (math.isnan(lat) or math.isnan(lon)):
                            node_coords[nid] = (lat, lon)
                    except ValueError:
                        continue
        print(f"ITDK nodes.geo resolved {len(node_coords):,} / {len(matched_nodes):,} router nodes")
    return ip_to_node, node_iface_counts, node_coords


def load_geo_lookup(ips):
    coords = {}
    if not GEOLITE_MMDB.exists():
        return coords
    try:
        import geoip2.database
        with geoip2.database.Reader(str(GEOLITE_MMDB)) as reader:
            for ip in ips:
                try:
                    resp = reader.city(ip)
                    if resp.location.latitude is not None and resp.location.longitude is not None:
                        coords[ip] = (float(resp.location.latitude), float(resp.location.longitude))
                except Exception:
                    continue
    except ImportError:
        pass
    return coords


def main():
    t0 = time.time()
    print("=" * 80)
    print("Building 10-Graph IPv4 Dataset (>50,000 Unique Paths)")
    print("=" * 80)

    df = pd.read_csv(RAW_RTT_CSV)
    print(f"Loaded raw traceroutes: {len(df):,}")

    # Filter valid RTT & build loop-free unique paths
    df = df[df["destination_responded"].fillna(False) & (df["destination_rtt_ms"] > 0)].copy()
    df["monitor_id"] = df["warts_file"].str.extract(r"^\.?([^.]+)\.")[0].fillna("unknown")

    # Unit check: caida_real_rtt_supervised.csv stores microseconds (median ~35,000 -> ~35 ms)
    raw_med = float(df["destination_rtt_ms"].median())
    unit_scale = 1000.0 if raw_med > 1000.0 else 1.0
    raw_unit = "microseconds" if unit_scale == 1000.0 else "ms"
    df["rtt_ms"] = df["destination_rtt_ms"].astype(float) / unit_scale
    print(f"RTT unit detected: {raw_unit} (raw median={raw_med:.1f} -> {df['rtt_ms'].median():.2f} ms)")

    # Sort chronologically so duplicate-route deduplication keeps the earliest measurement
    df["_ts_sort"] = pd.to_datetime(df["start_time"], errors="coerce", utc=True)
    df = df.sort_values("_ts_sort", kind="mergesort").reset_index(drop=True)

    # Build clean gap-free, loop-free, monitor-to-destination unique paths
    records = []
    seen_seqs = set()
    all_ips = set()
    reject_counts = Counter()
    for row in df.itertuples(index=False):
        if pd.isna(row.hop_count_reported):
            reject_counts["hop_count_nan"] += 1
            continue
        ips = str(row.path_ips).split()
        nums = [int(x) for x in re.findall(r"\d+", str(row.hop_numbers))]
        rep_cnt = int(row.hop_count_reported)
        if not ips or len(ips) != len(nums):
            reject_counts["hop_parse_or_gap"] += 1
            continue
        dst_ip = str(row.destination_ip)
        dst_hop = int(row.destination_hop_number) if not pd.isna(row.destination_hop_number) else None
        if ips[-1] != dst_ip:
            if dst_hop is not None and dst_hop == len(nums) + 1 and len(nums) + 1 == rep_cnt:
                ips.append(dst_ip)
                nums.append(dst_hop)
            else:
                reject_counts["destination_not_at_end"] += 1
                continue
        if len(ips) != rep_cnt or nums != list(range(1, len(nums) + 1)):
            reject_counts["unresponsive_hop_gap"] += 1
            continue
        src_ip = str(row.source_ip)
        hops = ([src_ip] + ips) if src_ip != ips[0] else ips
        if len(hops) < 2:
            reject_counts["too_short"] += 1
            continue
        if len(set(hops)) != len(hops):
            reject_counts["loop_in_path"] += 1
            continue
        seq_key = tuple(hops)
        if seq_key in seen_seqs:
            reject_counts["duplicate_path"] += 1
            continue
        seen_seqs.add(seq_key)
        all_ips.update(hops)
        if row.rtt_ms < 0.05:
            qflag = "rtt_outlier_low"
        elif row.rtt_ms > 1000.0:
            qflag = "rtt_outlier_high"
        else:
            qflag = "ok"
        records.append({
            "raw_measurement_id": str(row.measurement_id),
            "monitor_id": str(row.monitor_id),
            "measurement_time": str(row.start_time),
            "rtt_raw": float(row.destination_rtt_ms),
            "rtt_ms": float(row.rtt_ms),
            "quality_flag": qflag,
            "hops": hops,
        })

    n_paths = len(records)
    print(f"Rejection funnel: {dict(reject_counts)}")
    print(f"Clean gap-free/loop-free unique paths: {n_paths:,} | Unique IPs: {len(all_ips):,}")

    # Map IPs to ITDK router nodes (midar-iff-snmp.ifaces) + load ITDK nodes.geo + GeoLite2 fallback
    ip_to_node, node_iface_counts, node_coords = load_itdk_ifaces_and_geo(all_ips)
    unmapped_ips = [ip for ip in all_ips if ip not in ip_to_node or ip_to_node[ip] not in node_coords]
    ip_coords = load_geo_lookup(unmapped_ips)
    print(f"GeoLite2 fallback resolved {len(ip_coords):,} / {len(unmapped_ips):,} unmapped IPs")

    # Apply router alias resolution and re-check for router-level loops & duplicate router paths
    resolved_records = []
    seen_router_seqs = set()
    router_rejects = Counter()
    for r in records:
        mapped_hops = [ip_to_node.get(ip, ip) for ip in r["hops"]]
        if len(set(mapped_hops)) != len(mapped_hops):
            router_rejects["router_loop_after_alias"] += 1
            continue
        rkey = tuple(mapped_hops)
        if rkey in seen_router_seqs:
            router_rejects["duplicate_router_path"] += 1
            continue
        seen_router_seqs.add(rkey)
        r_new = dict(r)
        r_new["hops"] = mapped_hops
        resolved_records.append(r_new)
    if router_rejects:
        print(f"Post-alias router filtering: {dict(router_rejects)}")
    records = resolved_records
    n_paths = len(records)
    print(f"Final clean unique paths (after ITDK alias resolution): {n_paths:,}")

    def get_coord(nid):
        if nid in node_coords:
            return node_coords[nid]
        return ip_coords.get(nid)

    # Stratify paths across 10 graphs by monitor so all monitors appear in all 10 graphs
    rng = np.random.default_rng(SEED)
    by_mon = {}
    for i, r in enumerate(records):
        by_mon.setdefault(r["monitor_id"], []).append(i)
    for mon, idxs in by_mon.items():
        rng.shuffle(idxs)

    graph_buckets = {gid: [] for gid in GRAPH_IDS}
    cursor = 0
    for mon in sorted(by_mon.keys()):
        for idx in by_mon[mon]:
            gid = GRAPH_IDS[cursor % len(GRAPH_IDS)]
            graph_buckets[gid].append(idx)
            cursor += 1

    # Prepare output directories
    for sub in ["", "graphs", "tgn", "tomography"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    all_node_rows = []
    all_edge_rows = []
    all_path_rows = []
    all_gt_rows = []
    all_event_rows = []
    graph_stat_rows = []
    A_blocks = []
    A_row_meta = []
    A_col_meta = []

    global_path_idx = 0
    global_event_idx = 0

    for gid in GRAPH_IDS:
        split = SPLIT_MAP[gid]
        idxs = graph_buckets[gid]
        # Sort within graph by measurement_time for clean temporal ordering
        idxs.sort(key=lambda i: records[i]["measurement_time"])

        # Deterministic 45% observation mask stratified by monitor
        obs_flags = np.zeros(len(idxs), dtype=int)
        mon_pos = {}
        for pos, i in enumerate(idxs):
            mon_pos.setdefault(records[i]["monitor_id"], []).append(pos)
        for mon, plist in mon_pos.items():
            plist_arr = np.array(plist)
            rng.shuffle(plist_arr)
            n_obs = max(1, int(round(OBSERVATION_RATE * len(plist_arr))))
            obs_flags[plist_arr[:n_obs]] = 1

        # Build graph topology for this graph
        G = nx.Graph()
        edge_obs_counts = Counter()
        edge_all_counts = Counter()
        graph_paths_meta = []

        for pos, i in enumerate(idxs):
            r = records[i]
            hops = r["hops"]
            is_obs = int(obs_flags[pos])
            edges_in_path = []
            for u, v in zip(hops[:-1], hops[1:]):
                a, b = (u, v) if u <= v else (v, u)
                eid = f"{a}--{b}"
                G.add_edge(a, b, edge_id=eid)
                edge_all_counts[(a, b, eid)] += 1
                if is_obs:
                    edge_obs_counts[(a, b, eid)] += 1
                edges_in_path.append(eid)

            pid = f"{gid}_p{pos:05d}"
            graph_paths_meta.append((pid, r, hops, edges_in_path, is_obs))

        nodes_sorted = sorted(G.nodes())
        N = G.number_of_nodes()
        edges_sorted = sorted(edge_all_counts.keys(), key=lambda x: x[2])
        E = len(edges_sorted)
        eid_to_col = {eid: c for c, (_, _, eid) in enumerate(edges_sorted)}

        # Compute 8 structural node features
        deg_dict = dict(G.degree())
        clust_dict = nx.clustering(G)
        pr_dict = nx.pagerank(G, max_iter=100)
        # Fast landmark closeness centrality (exact on small graphs, 128-source BFS on large graphs)
        if N <= 500:
            close_dict = nx.closeness_centrality(G)
        else:
            landmarks = rng.choice(nodes_sorted, size=min(128, N), replace=False)
            dist_sum = Counter()
            reach_cnt = Counter()
            for lm in landmarks:
                for target, d_val in nx.single_source_shortest_path_length(G, lm).items():
                    if d_val > 0:
                        dist_sum[target] += d_val
                        reach_cnt[target] += 1
            close_dict = {
                nid: (reach_cnt[nid] / dist_sum[nid]) * (reach_cnt[nid] / max(1, len(landmarks) - 1))
                if dist_sum[nid] > 0 else 0.0
                for nid in nodes_sorted
            }
        betw_dict = nx.betweenness_centrality(G, k=min(128, N), seed=SEED)
        core_dict = nx.core_number(G)

        for nid in nodes_sorted:
            deg = int(deg_dict[nid])
            all_node_rows.append({
                "graph_id": gid,
                "node_id": nid,
                "interface_count": int(node_iface_counts.get(nid, 1)),
                "degree": deg,
                "norm_degree": float(deg / max(1, N - 1)),
                "clustering_coeff": float(clust_dict[nid]),
                "pagerank": float(pr_dict[nid]),
                "closeness_centrality": float(close_dict[nid]),
                "betweenness_centrality": float(betw_dict[nid]),
                "k_core": int(core_dict[nid]),
            })

        for (a, b, eid) in edges_sorted:
            c1 = get_coord(a)
            c2 = get_coord(b)
            dist_km = haversine_km(c1[0], c1[1], c2[0], c2[1]) if (c1 and c2) else float("nan")
            all_edge_rows.append({
                "graph_id": gid,
                "edge_id": eid,
                "src": a,
                "dst": b,
                "path_count_all": int(edge_all_counts[(a, b, eid)]),
                "geo_distance_km": float(dist_km),
            })
            A_col_meta.append({"graph_id": gid, "edge_id": eid})

        # Build sparse CSR tomography matrix A_graph_XX.npz
        row_ind, col_ind, data_vals = [], [], []
        g_path_rows = []
        for local_r, (pid, r, hops, edges_in_path, is_obs) in enumerate(graph_paths_meta):
            for eid in edges_in_path:
                row_ind.append(local_r)
                col_ind.append(eid_to_col[eid])
                data_vals.append(1.0)

            p_row = {
                "graph_id": gid,
                "path_id": pid,
                "split": split,
                "source_node": hops[0],
                "destination_node": hops[-1],
                "path_nodes": "|".join(hops),
                "path_edges": "|".join(edges_in_path),
                "path_length": len(edges_in_path),
                "measurement_time": r["measurement_time"],
                "monitor_id": r["monitor_id"],
                "measurement_method": "scamper_icmp_paris",
                "observed": is_obs,
                "raw_measurement_id": r["raw_measurement_id"],
                "rtt_source": "destination_reply",
                "quality_flag": r["quality_flag"],
            }
            all_path_rows.append(p_row)
            g_path_rows.append(p_row)

            all_gt_rows.append({
                "path_id": pid,
                "graph_id": gid,
                "split": split,
                "observed": is_obs,
                "rtt_ms": r["rtt_ms"],
                "rtt_raw": r["rtt_raw"],
                "rtt_raw_unit": raw_unit,
                "rtt_source": "destination_reply",
                "quality_flag": r["quality_flag"],
                "packet_loss": float("nan"),
                "loss_flag": "unavailable",
            })

            if is_obs == 1 and r["quality_flag"] == "ok":
                global_event_idx += 1
                all_event_rows.append({
                    "event_id": f"ev_{global_event_idx:06d}",
                    "timestamp": r["measurement_time"],
                    "source_node": hops[0],
                    "destination_node": hops[-1],
                    "event_type": "path_rtt",
                    "value_rtt_ms": r["rtt_ms"],
                    "provenance": "caida_ark_ipv4",
                    "quality_flag": r["quality_flag"],
                    "graph_id": gid,
                    "path_id": pid,
                })

            A_row_meta.append({"global_row": global_path_idx, "graph_id": gid, "path_id": pid})
            global_path_idx += 1

        A_g = sp.csr_matrix((data_vals, (row_ind, col_ind)), shape=(len(graph_paths_meta), E), dtype=np.float32)
        sp.save_npz(OUT_DIR / "tomography" / f"A_{gid}.npz", A_g)
        A_blocks.append(A_g)
        pd.DataFrame(g_path_rows).to_csv(OUT_DIR / "graphs" / f"{gid}.csv", index=False)

        comps = list(nx.connected_components(G))
        largest_c = max(len(c) for c in comps) if comps else 0
        degs = [d for _, d in G.degree()]
        graph_stat_rows.append({
            "graph_id": gid,
            "split": split,
            "nodes": N,
            "edges": E,
            "density": float(nx.density(G)),
            "components": len(comps),
            "largest_component": largest_c,
            "mean_degree": float(np.mean(degs)) if degs else 0.0,
            "max_degree": int(max(degs)) if degs else 0,
            "paths": len(graph_paths_meta),
            "observed_paths": int(obs_flags.sum()),
            "unobserved_paths": int(len(obs_flags) - obs_flags.sum()),
            "monitors": ";".join(sorted(mon_pos.keys())),
        })
        print(f"  {gid} ({split:5s}) | nodes={N:5d} | edges={E:5d} | paths={len(graph_paths_meta):5d} | obs={int(obs_flags.sum()):4d}")

    # Save unified tables & block-diagonal A_matrix.npz
    node_df = pd.DataFrame(all_node_rows)
    edge_df = pd.DataFrame(all_edge_rows)
    path_df = pd.DataFrame(all_path_rows)
    gt_df = pd.DataFrame(all_gt_rows)
    ev_df = pd.DataFrame(all_event_rows)
    stat_df = pd.DataFrame(graph_stat_rows)

    # Measure cross-split node/edge Jaccard overlap across graphs
    node_sets = {gid: set(node_df.loc[node_df["graph_id"] == gid, "node_id"]) for gid in GRAPH_IDS}
    edge_sets = {gid: set(edge_df.loc[edge_df["graph_id"] == gid, "edge_id"]) for gid in GRAPH_IDS}
    max_n_jac, max_e_jac = [], []
    for gid in GRAPH_IDS:
        sp_g = SPLIT_MAP[gid]
        other = [g2 for g2 in GRAPH_IDS if SPLIT_MAP[g2] != sp_g]
        nj = max((len(node_sets[gid] & node_sets[g2]) / max(1, len(node_sets[gid] | node_sets[g2])) for g2 in other), default=0.0)
        ej = max((len(edge_sets[gid] & edge_sets[g2]) / max(1, len(edge_sets[gid] | edge_sets[g2])) for g2 in other), default=0.0)
        max_n_jac.append(round(nj, 4))
        max_e_jac.append(round(ej, 4))
    stat_df["max_node_jaccard_other_split"] = max_n_jac
    stat_df["max_edge_jaccard_other_split"] = max_e_jac
    print(f"Cross-split overlap: max_node_jaccard={max(max_n_jac):.4f}, max_edge_jaccard={max(max_e_jac):.4f}")

    node_df.to_csv(OUT_DIR / "node_features.csv", index=False)
    edge_df.to_csv(OUT_DIR / "edge_features.csv", index=False)
    path_df.to_csv(OUT_DIR / "paths_all.csv", index=False)
    path_df[path_df["observed"] == 1].to_csv(OUT_DIR / "paths_observed.csv", index=False)
    path_df[path_df["observed"] == 0].to_csv(OUT_DIR / "paths_unobserved.csv", index=False)
    gt_df.to_csv(OUT_DIR / "path_ground_truth.csv", index=False)
    ev_df.to_csv(OUT_DIR / "tgn" / "events.csv", index=False)
    stat_df.to_csv(OUT_DIR / "graph_statistics.csv", index=False)

    A_full = sp.block_diag(A_blocks, format="csr")
    sp.save_npz(OUT_DIR / "tomography" / "A_matrix.npz", A_full)
    pd.DataFrame(A_row_meta).to_csv(OUT_DIR / "tomography" / "A_rows.csv", index=False)
    pd.DataFrame(A_col_meta).to_csv(OUT_DIR / "tomography" / "A_cols.csv", index=False)

    # Train-only normalization (applying log1p on LOG_COLUMNS to match deepnt_plus/data.py)
    train_gids = [g for g, s in SPLIT_MAP.items() if s == "train"]
    train_nodes = node_df[node_df["graph_id"].isin(train_gids)].copy()
    for c in LOG_COLUMNS:
        train_nodes[c] = np.log1p(train_nodes[c].astype(float).clip(lower=0))
    train_gt = gt_df[gt_df["graph_id"].isin(train_gids) & (gt_df["observed"] == 1) & (gt_df["quality_flag"] == "ok")]
    log_rtt = np.log1p(train_gt["rtt_ms"].to_numpy(dtype=float))

    norm = {
        "fit_on": "train graphs only (graphs 1..6)",
        "node_features": {
            col: {
                "mean": float(train_nodes[col].mean()),
                "std": float(max(1e-8, train_nodes[col].std(ddof=0))),
            }
            for col in NODE_FEAT_COLS
        },
        "log1p_rtt_ms": {
            "mean": float(log_rtt.mean()),
            "std": float(max(1e-8, log_rtt.std(ddof=0))),
        },
    }
    (OUT_DIR / "normalization.json").write_text(json.dumps(norm, indent=2))

    cfg = {
        "dataset": "IPv4 CAIDA Ark Traceroutes (10-Graph Clean Gap-Free/Loop-Free)",
        "num_graphs": len(GRAPH_IDS),
        "graph_split": SPLIT_MAP,
        "total_nodes": int(stat_df["nodes"].sum()),
        "total_edges": int(stat_df["edges"].sum()),
        "total_paths": int(stat_df["paths"].sum()),
        "unique_paths": int(n_paths),
        "has_real_timestamps": True,
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2))

    print(f"\nDone in {time.time() - t0:.1f}s!")
    print(f"Saved to: {OUT_DIR}")
    print(f"Totals: graphs={len(GRAPH_IDS)} | nodes={cfg['total_nodes']:,} | edges={cfg['total_edges']:,} | unique paths={cfg['total_paths']:,}")


if __name__ == "__main__":
    main()
