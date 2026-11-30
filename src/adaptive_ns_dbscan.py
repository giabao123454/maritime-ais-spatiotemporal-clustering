import pickle
import time
from collections import deque

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

GRAPH_PATH = "data/processed/maritime_graph_8dir.pkl"
FEATURES_PATH = "data/processed/ais_grid_features_2024.csv"
BASELINE_PATH = "data/processed/khanhhoa_baseline_clusters.csv"
ADAPTIVE_OUT = "data/processed/khanhhoa_adaptive_clusters.csv"
METRICS_OUT = "data/processed/week2_algorithm_benchmark.csv"


def compute_maritime_neighbor_lists(G, df_nodes, max_search_km=12.0):
    """Tính danh sách láng giềng trong bán kính max_search_km trên đồ thị đường biển 8 hướng."""
    n = len(df_nodes)
    node_tuples = list(zip(df_nodes["node_r"], df_nodes["node_c"]))
    node_to_idx = {node: idx for idx, node in enumerate(node_tuples)}

    neighbors = [[] for _ in range(n)]
    for i, src in enumerate(node_tuples):
        lengths = nx.single_source_dijkstra_path_length(
            G, src, cutoff=max_search_km, weight="weight"
        )
        # Sắp xếp láng giềng tăng dần theo khoảng cách đường biển
        nbrs = sorted(
            [
                (node_to_idx[tgt], float(d))
                for tgt, d in lengths.items()
                if tgt in node_to_idx
            ],
            key=lambda x: x[1],
        )
        neighbors[i] = nbrs
    return neighbors


def fit_adaptive_ns_dbscan(
    neighbors,
    fishing_hours,
    k_nearest=18,
    eps_min=2.5,
    eps_max=8.5,
    scale_alpha=1.05,
    min_samples=18,
    min_cluster_hours=500.0,
):
    """
    Thuật toán Adaptive NS-DBSCAN:
    - Tính bán kính thích nghi eps_i dựa trên khoảng cách đường biển k-NN.
    - Áp dụng điều kiện lân cận đối xứng d_sea(i, j) <= min(eps_i, eps_j) chống nối chuỗi.
    - Lọc các cụm giả có tổng giờ đánh bắt quá nhỏ (< min_cluster_hours).
    """
    n = len(neighbors)
    eps_arr = np.full(n, eps_max, dtype=np.float32)

    # 1. Ước lượng bán kính thích nghi eps_i cho từng nút biển
    for i in range(n):
        nbrs = neighbors[i]
        if len(nbrs) > k_nearest:
            dk = nbrs[k_nearest][1]
        elif len(nbrs) > 1:
            dk = nbrs[-1][1]
        else:
            dk = eps_max
        eps_arr[i] = float(np.clip(scale_alpha * dk, eps_min, eps_max))

    # 2. Xây dựng tập lân cận đối xứng (Mutual Reachability)
    adj = [[] for _ in range(n)]
    for i in range(n):
        ei = eps_arr[i]
        for j, d in neighbors[i]:
            if d > ei:
                break
            if i < j and d <= eps_arr[j]:
                adj[i].append(j)
                adj[j].append(i)

    # 3. Xác định điểm lõi (Core nodes) và lan truyền cụm theo BFS
    is_core = np.array([len(adj[i]) + 1 >= min_samples for i in range(n)], dtype=bool)
    labels = np.full(n, -1, dtype=int)
    cluster_id = 0

    for i in range(n):
        if not is_core[i] or labels[i] != -1:
            continue

        labels[i] = cluster_id
        queue = deque([i])
        while queue:
            curr = queue.popleft()
            for nxt in adj[curr]:
                if labels[nxt] == -1:
                    labels[nxt] = cluster_id
                    if is_core[nxt]:
                        queue.append(nxt)
                elif labels[nxt] == -2:
                    labels[nxt] = cluster_id
        cluster_id += 1

    # 4. Hậu xử lý: hợp nhất/loại bỏ vi cụm không đạt ngưỡng cường độ đánh bắt
    final_labels = np.full(n, -1, dtype=int)
    new_cid = 0
    for cid in range(cluster_id):
        mask = labels == cid
        if fishing_hours[mask].sum() >= min_cluster_hours:
            final_labels[mask] = new_cid
            new_cid += 1

    return final_labels, eps_arr


def compute_maritime_silhouette(G, df_nodes, labels):
    """Tính Maritime Silhouette Score trên tập điểm đã phân cụm dùng khoảng cách đường biển."""
    clustered_idx = np.where(labels != -1)[0]
    sub_labels = labels[clustered_idx]
    if len(set(sub_labels)) < 2:
        return np.nan

    sub_nodes = [
        (int(df_nodes.iloc[idx]["node_r"]), int(df_nodes.iloc[idx]["node_c"]))
        for idx in clustered_idx
    ]
    m = len(sub_nodes)
    node_to_sub = {node: idx for idx, node in enumerate(sub_nodes)}
    dist_mat = np.full((m, m), 250.0, dtype=np.float32)
    np.fill_diagonal(dist_mat, 0.0)

    for i, src in enumerate(sub_nodes):
        lengths = nx.single_source_dijkstra_path_length(
            G, src, cutoff=200.0, weight="weight"
        )
        for tgt, d in lengths.items():
            j = node_to_sub.get(tgt)
            if j is not None:
                dist_mat[i, j] = d

    return float(silhouette_score(dist_mat, sub_labels, metric="precomputed"))


def run_adaptive_experiment(min_fishing_hours=20.0):
    print("1. Nạp đồ thị đường biển 8 hướng và dữ liệu đối chứng Khánh Hòa...")
    t0 = time.time()
    with open(GRAPH_PATH, "rb") as f:
        G = pickle.load(f)["graph"]

    df = pd.read_csv(BASELINE_PATH)
    print(f"   -> Số nút lõi đưa vào thử nghiệm: {len(df):,} nút")

    print(
        "2. Tính toán danh sách láng giềng trên mạng đường biển (cutoff = 12.0 km)..."
    )
    t1 = time.time()
    neighbors = compute_maritime_neighbor_lists(G, df, max_search_km=12.0)
    print(f"   -> Hoàn tất truy vấn đồ thị trong {time.time() - t1:.2f}s")

    print("3. Chạy Adaptive NS-DBSCAN (bán kính thích nghi theo mật độ địa phương)...")
    t2 = time.time()
    labels_adapt, eps_arr = fit_adaptive_ns_dbscan(
        neighbors=neighbors,
        fishing_hours=df["total_fishing_hours"].to_numpy(),
        k_nearest=18,
        eps_min=2.5,
        eps_max=8.5,
        scale_alpha=1.05,
        min_samples=18,
        min_cluster_hours=500.0,
    )
    t_adapt = time.time() - t2
    df["cluster_adaptive_ns"] = labels_adapt
    df["adaptive_eps_km"] = np.round(eps_arr, 2)

    print(
        f"   -> Phân bố bán kính thích nghi eps_i: Min = {eps_arr.min():.2f} km | "
        f"Trung vị = {np.median(eps_arr):.2f} km | Max = {eps_arr.max():.2f} km"
    )

    print(
        "\n4. Đánh giá định lượng 3 thuật toán (bao gồm Maritime Silhouette Score)..."
    )
    summary_rows = []
    algo_specs = [
        ("DBSCAN chuẩn (Haversine, eps=3.5km)", "cluster_std_dbscan"),
        ("NS-DBSCAN tĩnh (Đường biển, eps=3.5km)", "cluster_ns_dbscan"),
        ("Adaptive NS-DBSCAN (Đề xuất)", "cluster_adaptive_ns"),
    ]

    total_hours = df["total_fishing_hours"].sum()
    for name, col in algo_specs:
        lbl = df[col].to_numpy()
        n_clusters = len(set(lbl)) - (1 if -1 in lbl else 0)
        n_noise = int((lbl == -1).sum())
        noise_pct = n_noise / len(df) * 100.0
        hours_pct = df.loc[lbl != -1, "total_fishing_hours"].sum() / total_hours * 100.0
        sil = compute_maritime_silhouette(G, df, lbl)

        summary_rows.append(
            {
                "Algorithm": name,
                "Clusters": n_clusters,
                "Clustered_Nodes": len(df) - n_noise,
                "Noise_Nodes": n_noise,
                "Noise_Pct": round(noise_pct, 2),
                "Retained_Hours_Pct": round(hours_pct, 2),
                "Maritime_Silhouette": round(sil, 4),
            }
        )
        print(
            f"   * {name}:\n"
            f"     Cụm = {n_clusters} | Nhiễu = {n_noise} ({noise_pct:.2f}%) | "
            f"Giờ đánh bắt giữ lại = {hours_pct:.2f}% | Maritime Silhouette = {sil:.4f}"
        )

    df.to_csv(ADAPTIVE_OUT, index=False)
    pd.DataFrame(summary_rows).to_csv(METRICS_OUT, index=False)
    print(
        f"\nHoàn tất! Thời gian chạy Adaptive NS-DBSCAN: {t_adapt:.2f}s (Tổng: {time.time() - t0:.2f}s)"
    )
    print(f"Đã lưu kết quả tại: {ADAPTIVE_OUT} và {METRICS_OUT}")


if __name__ == "__main__":
    run_adaptive_experiment()
