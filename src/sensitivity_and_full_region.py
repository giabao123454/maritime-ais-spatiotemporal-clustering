import pickle
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

from adaptive_ns_dbscan import compute_maritime_neighbor_lists, fit_adaptive_ns_dbscan

GRAPH_PATH = "data/processed/maritime_graph_8dir.pkl"
FEATURES_PATH = "data/processed/ais_grid_features_2024.csv"
SENSITIVITY_OUT = "data/processed/parameter_sensitivity_results.csv"
FULL_REGION_OUT = "data/processed/namtrungbo_full_clusters.csv"


def compute_fast_compactness(G, df_nodes, labels, k=10):
    """Tính khoảng cách đường biển nội cụm trung bình (km) bằng SciPy CSR."""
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

    intra_dists = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        idx = np.where(labels == cid)[0]
        if len(idx) <= k:
            continue
        sub_d = np.sort(dist_mat[np.ix_(idx, idx)], axis=1)[:, 1 : k + 1]
        intra_dists.append(float(sub_d.mean()))
    return float(np.mean(intra_dists)) if intra_dists else np.nan


def run_sensitivity_study(G, core_df):
    """Khảo sát độ nhạy tham số (k_nearest và scale_alpha) trên vùng lõi Khánh Hòa."""
    print("1. Đang chạy khảo sát độ nhạy tham số trên vùng lõi Khánh Hòa...")
    neighbors = compute_maritime_neighbor_lists(G, core_df, max_search_km=12.0)
    hours = core_df["total_fishing_hours"].to_numpy()
    total_h = hours.sum()

    param_grid = [
        (12, 1.05, 12),
        (15, 1.05, 15),
        (18, 0.90, 18),
        (18, 1.00, 18),
        (18, 1.05, 18),  # Cấu hình chuẩn đề xuất
        (18, 1.15, 18),
        (18, 1.25, 18),
        (22, 1.05, 22),
        (25, 1.05, 25),
    ]

    rows = []
    for k_nn, alpha, min_pts in param_grid:
        labels, eps_arr = fit_adaptive_ns_dbscan(
            neighbors=neighbors,
            fishing_hours=hours,
            k_nearest=k_nn,
            eps_min=2.5,
            eps_max=8.5,
            scale_alpha=alpha,
            min_samples=min_pts,
            min_cluster_hours=500.0,
        )
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_pct = float((labels == -1).mean() * 100.0)
        retained_pct = float(hours[labels != -1].sum() / total_h * 100.0)
        compactness = compute_fast_compactness(G, core_df, labels, k=10)

        rows.append(
            {
                "k_nearest": k_nn,
                "scale_alpha": alpha,
                "min_samples": min_pts,
                "median_eps_km": round(float(np.median(eps_arr)), 2),
                "clusters": n_clusters,
                "noise_pct": round(noise_pct, 2),
                "retained_hours_pct": round(retained_pct, 2),
                "compactness_km": round(compactness, 2),
            }
        )
        print(
            f"   * k={k_nn:2d}, alpha={alpha:.2f} -> Cụm={n_clusters} | "
            f"Nhiễu={noise_pct:5.2f}% | Giữ giờ={retained_pct:5.2f}% | Gắn kết={compactness:.2f} km"
        )

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(SENSITIVITY_OUT, index=False)
    print(f"   -> Đã lưu bảng khảo sát độ nhạy: {SENSITIVITY_OUT}")
    return sens_df


def run_full_region_clustering(G, full_df, min_fishing_hours=20.0):
    """Mở rộng phân cụm Adaptive NS-DBSCAN cho toàn vùng Khánh Hòa - Nam Trung Bộ."""
    print(
        "\n2. Mở rộng phân cụm Adaptive NS-DBSCAN cho toàn vùng Nam Trung Bộ (10.5°N–13.5°N)..."
    )
    t0 = time.time()
    sub_df = (
        full_df[full_df["total_fishing_hours"] >= min_fishing_hours]
        .copy()
        .reset_index(drop=True)
    )
    print(
        f"   -> Tổng nút cốt lõi toàn vùng (>= {min_fishing_hours}h): {len(sub_df):,} nút"
    )

    neighbors = compute_maritime_neighbor_lists(G, sub_df, max_search_km=12.0)
    labels, eps_arr = fit_adaptive_ns_dbscan(
        neighbors=neighbors,
        fishing_hours=sub_df["total_fishing_hours"].to_numpy(),
        k_nearest=18,
        eps_min=2.5,
        eps_max=8.5,
        scale_alpha=1.05,
        min_samples=18,
        min_cluster_hours=800.0,
    )

    sub_df["cluster_adaptive_ns"] = labels
    sub_df["adaptive_eps_km"] = np.round(eps_arr, 2)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_pct = float((labels == -1).mean() * 100.0)
    retained_pct = float(
        sub_df.loc[labels != -1, "total_fishing_hours"].sum()
        / sub_df["total_fishing_hours"].sum()
        * 100.0
    )

    print(
        f"   -> Kết quả toàn vùng ({time.time() - t0:.2f}s): Phát hiện {n_clusters} cụm ngư trường lớn | "
        f"Nhiễu = {noise_pct:.2f}% | Giữ lại {retained_pct:.2f}% giờ đánh bắt"
    )

    # Thống kê Top 5 cụm lớn nhất toàn vùng
    top_clusters = (
        sub_df[sub_df["cluster_adaptive_ns"] != -1]
        .groupby("cluster_adaptive_ns", as_index=False)
        .agg(
            nodes=("node_r", "count"),
            lat=("node_lat", "mean"),
            lon=("node_lon", "mean"),
            hours=("total_fishing_hours", "sum"),
        )
        .sort_values("hours", ascending=False)
        .head(5)
    )
    for _, r in top_clusters.iterrows():
        print(
            f"      - Cụm toàn vùng #{int(r['cluster_adaptive_ns'])}: {int(r['nodes']):,} nút | "
            f"Tâm ({r['lat']:.2f}°N, {r['lon']:.2f}°E) | {r['hours']:,.1f} giờ"
        )

    sub_df.to_csv(FULL_REGION_OUT, index=False)
    print(f"   -> Đã lưu kết quả toàn vùng: {FULL_REGION_OUT}")


if __name__ == "__main__":
    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)["graph"]

    full_df = pd.read_csv(FEATURES_PATH)
    core_df = (
        full_df[
            (full_df["is_khanhhoa_core"]) & (full_df["total_fishing_hours"] >= 20.0)
        ]
        .copy()
        .reset_index(drop=True)
    )

    run_sensitivity_study(G, core_df)
    run_full_region_clustering(G, full_df, min_fishing_hours=20.0)
