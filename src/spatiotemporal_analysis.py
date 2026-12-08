import pickle
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

GRAPH_PATH = "data/processed/maritime_graph_8dir.pkl"
ADAPTIVE_PATH = "data/processed/khanhhoa_adaptive_clusters.csv"
MONTHLY_PATH = "data/processed/ais_monthly_grid_2024.csv"
CLUSTER_PROFILE_OUT = "data/processed/khanhhoa_cluster_profiles.csv"
SEASONAL_OUT = "data/processed/khanhhoa_seasonal_dynamics.csv"

NE_MONTHS = [
    11,
    12,
    1,
    2,
    3,
    4,
]  # Thống nhất chuẩn T11-T4 với analyze_monsoon_shifts.py


def compute_fast_density_compactness(G, df_nodes, label_col, k=10):
    """Đo khoảng cách đường biển trung bình tới k láng giềng cùng cụm (đánh giá cụm phi lồi)."""
    node_list = list(G.nodes())
    node_to_gid = {n: idx for idx, n in enumerate(node_list)}
    adj_mat = nx.to_scipy_sparse_array(
        G, nodelist=node_list, weight="weight", format="csr"
    )

    source_gids = [
        node_to_gid[(int(r), int(c))]
        for r, c in zip(df_nodes["node_r"], df_nodes["node_c"])
    ]
    dist_mat = sp_dijkstra(csgraph=adj_mat, directed=False, indices=source_gids)[
        :, source_gids
    ]

    labels = df_nodes[label_col].to_numpy()
    intra_dists = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        idx = np.where(labels == cid)[0]
        if len(idx) <= k:
            continue
        sub_d = np.sort(dist_mat[np.ix_(idx, idx)], axis=1)[:, 1 : k + 1]
        intra_dists.append(float(sub_d.mean()))
    return float(np.mean(intra_dists))


def run_spatiotemporal_analysis():
    print(
        "1. Nạp kết quả 7 cụm Adaptive NS-DBSCAN và chuỗi dữ liệu 12 tháng năm 2024..."
    )
    t0 = time.time()
    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)["graph"]

    clusters_df = pd.read_csv(ADAPTIVE_PATH)
    monthly_df = pd.read_csv(MONTHLY_PATH)

    # Đánh giá độ gắn kết nội cụm (Intra-cluster Maritime k-NN Distance - càng nhỏ càng chặt)
    print("2. Tính chỉ số gắn kết nội cụm trên đồ thị đường biển (SciPy CSR)...")
    for name, col in [
        ("DBSCAN chuẩn", "cluster_std_dbscan"),
        ("NS-DBSCAN tĩnh", "cluster_ns_dbscan"),
        ("Adaptive NS-DBSCAN", "cluster_adaptive_ns"),
    ]:
        comp = compute_fast_density_compactness(G, clusters_df, col, k=10)
        print(f"   * {name}: Khoảng cách đường biển nội cụm TB (k=10) = {comp:.2f} km")

    # Hồ sơ đặc trưng không gian từng cụm (tâm tính theo trọng số giờ đánh bắt)
    valid_clusters = clusters_df[clusters_df["cluster_adaptive_ns"] != -1].copy()
    valid_clusters["w_lat"] = (
        valid_clusters["node_lat"] * valid_clusters["total_fishing_hours"]
    )
    valid_clusters["w_lon"] = (
        valid_clusters["node_lon"] * valid_clusters["total_fishing_hours"]
    )
    profiles = (
        valid_clusters.groupby("cluster_adaptive_ns", as_index=False)
        .agg(
            num_nodes=("node_r", "count"),
            w_lat_sum=("w_lat", "sum"),
            w_lon_sum=("w_lon", "sum"),
            total_hours=("total_fishing_hours", "sum"),
            mean_active_months=("active_months", "mean"),
            mean_adaptive_eps_km=("adaptive_eps_km", "mean"),
        )
        .sort_values("total_hours", ascending=False)
    )
    profiles["center_lat"] = profiles["w_lat_sum"] / profiles["total_hours"]
    profiles["center_lon"] = profiles["w_lon_sum"] / profiles["total_hours"]
    profiles = profiles.drop(columns=["w_lat_sum", "w_lon_sum"])
    profiles["hours_share_pct"] = (
        profiles["total_hours"] / clusters_df["total_fishing_hours"].sum() * 100.0
    ).round(2)
    profiles.to_csv(CLUSTER_PROFILE_OUT, index=False)

    print("\n3. Hồ sơ 7 cụm ngư trường lõi Khánh Hòa (Adaptive NS-DBSCAN):")
    for _, row in profiles.iterrows():
        print(
            f"   - Cụm #{int(row['cluster_adaptive_ns'])}: {int(row['num_nodes']):,} nút | "
            f"Tâm ({row['center_lat']:.2f}°N, {row['center_lon']:.2f}°E) | "
            f"{row['total_hours']:,.1f} giờ ({row['hours_share_pct']:.1f}%) | "
            f"Hoạt động TB {row['mean_active_months']:.1f} tháng/năm"
        )

    # Phân tích biến động theo tháng & mùa gió (Đông Bắc: T11-T4 vs Tây Nam: T5-T10)
    merged_m = monthly_df.merge(
        clusters_df[["node_r", "node_c", "cluster_adaptive_ns"]],
        on=["node_r", "node_c"],
        how="inner",
    )
    merged_m = merged_m[merged_m["cluster_adaptive_ns"] != -1].copy()
    merged_m["season"] = np.where(
        merged_m["month"].isin(NE_MONTHS),
        "Mùa gió Đông Bắc (T11-T4)",
        "Mùa gió Tây Nam (T5-T10)",
    )
    merged_m["cell_id"] = (
        merged_m["node_r"].astype(str) + "_" + merged_m["node_c"].astype(str)
    )

    seasonal_summary = merged_m.groupby(
        ["cluster_adaptive_ns", "season"], as_index=False
    ).agg(
        seasonal_hours=("fishing_hours", "sum"),
        active_cells=("cell_id", "nunique"),
    )
    seasonal_summary.to_csv(SEASONAL_OUT, index=False)

    # Tính trọng tâm khai thác dịch chuyển giữa 2 mùa gió
    print("\n4. Dịch chuyển tâm khai thác theo mùa gió (Đông Bắc vs. Tây Nam):")
    for season_name, grp in merged_m.groupby("season"):
        w_lat = np.average(grp["node_lat"], weights=grp["fishing_hours"])
        w_lon = np.average(grp["node_lon"], weights=grp["fishing_hours"])
        tot_h = grp["fishing_hours"].sum()
        print(
            f"   * {season_name}: {tot_h:,.1f} giờ | Tâm trọng số ({w_lat:.3f}°N, {w_lon:.3f}°E)"
        )

    print(f"\nHoàn tất trong {time.time() - t0:.2f}s! Đã lưu hồ sơ cụm & mùa vụ.")


if __name__ == "__main__":
    run_spatiotemporal_analysis()
