"""
Bước 1 (Tuần 3): Phân tích dịch chuyển ngư trường theo mùa gió (Đông Bắc vs. Tây Nam)
tái sử dụng trực tiếp src/adaptive_ns_dbscan.py (k = 18, alpha = 1.05, eps in [2.5, 8.5] km).

Đầu vào:
- data/processed/KhanhHoa_NamTrungBo_2024.csv
- data/processed/ais_grid_features_2024.csv
- data/processed/maritime_graph_8dir.pkl
- data/processed/khanhhoa_namtrungbo_land.gpkg

Đầu ra:
- data/processed/monsoon_cluster_summary.csv
- data/processed/monsoon_clustered_cells.csv
- docs/figures/fig7_monsoon_seasonal_shifts.png
"""

from pathlib import Path
import pickle
import sys
import time
import warnings

import geopandas as gpd
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from adaptive_ns_dbscan import compute_maritime_neighbor_lists, fit_adaptive_ns_dbscan

# ==============================================================================
# 1. CẤU HÌNH THAM SỐ & ĐƯỜNG DẪN
# ==============================================================================
DATA_CSV = ROOT_DIR / "data" / "processed" / "KhanhHoa_NamTrungBo_2024.csv"
FEATURES_CSV = ROOT_DIR / "data" / "processed" / "ais_grid_features_2024.csv"
GRAPH_PKL = ROOT_DIR / "data" / "processed" / "maritime_graph_8dir.pkl"
LAND_GPKG = ROOT_DIR / "data" / "processed" / "khanhhoa_namtrungbo_land.gpkg"

OUT_SUMMARY = ROOT_DIR / "data" / "processed" / "monsoon_cluster_summary.csv"
OUT_CELLS = ROOT_DIR / "data" / "processed" / "monsoon_clustered_cells.csv"
OUT_FIG = ROOT_DIR / "docs" / "figures" / "fig7_monsoon_seasonal_shifts.png"

# Tham số không gian chuẩn của Adaptive NS-DBSCAN (tỷ lệ 1/2 năm cho ngưỡng giờ đánh bắt)
K_NEIGHBORS = 18
ALPHA = 1.05
MIN_SAMPLES = 18
EPS_MIN_KM = 2.5
EPS_MAX_KM = 8.5
MAX_SEARCH_KM = 12.0
MIN_FISHING_HOURS_SEASON = 10.0  # 1/2 của ngưỡng 20.0h cả năm
MIN_CLUSTER_HOURS_SEASON = 400.0  # 1/2 của ngưỡng 800.0h cả năm

NE_MONTHS = {11, 12, 1, 2, 3, 4}  # Gió mùa Đông Bắc (Tháng 11 – Tháng 4)
SW_MONTHS = {5, 6, 7, 8, 9, 10}  # Gió mùa Tây Nam (Tháng 5 – Tháng 10)


# ==============================================================================
# 2. ĐỌC DỮ LIỆU & ĐỒ THỊ BIỂN
# ==============================================================================
def load_ais_data(csv_path: Path) -> pd.DataFrame:
    print(f"[1/5] Đang đọc dữ liệu AIS từ: {csv_path}")
    df = pd.read_csv(csv_path)

    lat_col = next(c for c in ["lat", "cell_ll_lat", "latitude"] if c in df.columns)
    lon_col = next(c for c in ["lon", "cell_ll_lon", "longitude"] if c in df.columns)
    fh_col = next(
        c for c in ["fishing_hours", "hours", "fishing_effort"] if c in df.columns
    )
    date_col = next(
        c for c in ["date", "timestamp", "time_range", "day"] if c in df.columns
    )

    df = df.rename(
        columns={
            lat_col: "node_lat",
            lon_col: "node_lon",
            fh_col: "fishing_hours",
            date_col: "date",
        }
    )
    df["node_lat"] = df["node_lat"].round(2)
    df["node_lon"] = df["node_lon"].round(2)
    df["fishing_hours"] = pd.to_numeric(df["fishing_hours"], errors="coerce").fillna(
        0.0
    )
    df = df[df["fishing_hours"] > 0].copy()

    dt = pd.to_datetime(df["date"], errors="coerce")
    df["season"] = np.where(dt.dt.month.isin(NE_MONTHS), "NE_Monsoon", "SW_Monsoon")
    print(
        f"      Tổng bản ghi: {len(df):,} | "
        f"Đông Bắc: {(df['season'] == 'NE_Monsoon').sum():,} | "
        f"Tây Nam: {(df['season'] == 'SW_Monsoon').sum():,}"
    )
    return df


def build_coastal_tree(G) -> cKDTree:
    coastal_pts = []
    for n, deg in G.degree():
        if deg < 8:
            data = G.nodes[n]
            if "lat" in data and "lon" in data:
                coastal_pts.append((float(data["lat"]), float(data["lon"])))
            elif isinstance(n, tuple) and len(n) == 2:
                coastal_pts.append((10.50 + n[0] * 0.01, 108.50 + n[1] * 0.01))
    return cKDTree(np.array(coastal_pts, dtype=np.float64))


# ==============================================================================
# 3. CHẠY ADAPTIVE NS-DBSCAN THEO TỪNG MÙA GIÓ
# ==============================================================================
def run_season_clustering(
    season_df: pd.DataFrame,
    grid_meta: pd.DataFrame,
    G,
    coastal_tree: cKDTree,
    season_label: str,
) -> pd.DataFrame:
    t0 = time.time()
    agg = season_df.groupby(["node_lat", "node_lon"], as_index=False).agg(
        total_fishing_hours=("fishing_hours", "sum"),
        active_days=("date", "nunique"),
        record_count=("fishing_hours", "count"),
    )

    # Khớp tọa độ vào bảng đặc trưng lưới chuẩn (có sẵn node_r, node_c)
    sub_df = agg.merge(grid_meta, on=["node_lat", "node_lon"], how="inner")
    sub_df = (
        sub_df[sub_df["total_fishing_hours"] >= MIN_FISHING_HOURS_SEASON]
        .copy()
        .reset_index(drop=True)
    )
    assert not sub_df.empty, f"Không còn nút cốt lõi nào cho {season_label}."

    print(
        f"\n[3/5] Chạy Adaptive NS-DBSCAN cho {season_label} "
        f"({len(sub_df):,} nút cốt lõi >= {MIN_FISHING_HOURS_SEASON}h)..."
    )

    neighbors = compute_maritime_neighbor_lists(G, sub_df, max_search_km=MAX_SEARCH_KM)
    labels, eps_arr = fit_adaptive_ns_dbscan(
        neighbors=neighbors,
        fishing_hours=sub_df["total_fishing_hours"].to_numpy(),
        k_nearest=K_NEIGHBORS,
        eps_min=EPS_MIN_KM,
        eps_max=EPS_MAX_KM,
        scale_alpha=ALPHA,
        min_samples=MIN_SAMPLES,
        min_cluster_hours=MIN_CLUSTER_HOURS_SEASON,
    )

    sub_df["cluster_adaptive_ns"] = labels
    sub_df["adaptive_eps_km"] = np.round(eps_arr, 2)
    sub_df["season"] = season_label

    coast_deg, _ = coastal_tree.query(sub_df[["node_lat", "node_lon"]].to_numpy(), k=1)
    sub_df["dist_to_coast_km"] = np.round(coast_deg * 111.0, 2)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_pct = float((labels == -1).mean() * 100.0)
    retained_pct = float(
        sub_df.loc[labels != -1, "total_fishing_hours"].sum()
        / sub_df["total_fishing_hours"].sum()
        * 100.0
    )
    print(
        f"      Hoàn tất sau {time.time() - t0:.2f}s | Số cụm: {n_clusters} | "
        f"Nhiễu: {noise_pct:.2f}% | Giữ giờ đánh bắt: {retained_pct:.2f}%"
    )
    return sub_df


# ==============================================================================
# 4. TỔNG HỢP THỐNG KÊ & VẼ BIỂU ĐỒ DỊCH CHUYỂN
# ==============================================================================
def summarize_clusters(clustered_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, sdf in clustered_df.groupby("season"):
        total_fh_season = sdf["total_fishing_hours"].sum()
        for cid, cdf in sdf[sdf["cluster_adaptive_ns"] != -1].groupby(
            "cluster_adaptive_ns"
        ):
            w = cdf["total_fishing_hours"].to_numpy()
            rows.append(
                {
                    "season": season,
                    "cluster_id": int(cid),
                    "n_cells": int(len(cdf)),
                    "total_fishing_hours": round(float(w.sum()), 2),
                    "share_of_season_fh_pct": round(
                        float(w.sum() / total_fh_season * 100.0), 2
                    ),
                    "centroid_lat": round(
                        float(np.average(cdf["node_lat"], weights=w)), 4
                    ),
                    "centroid_lon": round(
                        float(np.average(cdf["node_lon"], weights=w)), 4
                    ),
                    "mean_dist_to_coast_km": round(
                        float(np.average(cdf["dist_to_coast_km"], weights=w)), 2
                    ),
                    "mean_adaptive_eps_km": round(
                        float(cdf["adaptive_eps_km"].mean()), 2
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_monsoon_comparison(
    clustered_df: pd.DataFrame, summary_df: pd.DataFrame, out_fig: Path
):
    if summary_df.empty or "season" not in summary_df.columns:
        print("[4/5] Cảnh báo: Không có cụm hợp lệ để vẽ biểu đồ.")
        return

    print(f"[4/5] Đang vẽ biểu đồ so sánh dịch chuyển theo mùa gió: {out_fig}")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    land = gpd.read_file(LAND_GPKG) if LAND_GPKG.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(19, 7.2), dpi=300)
    seasons_info = [
        ("NE_Monsoon", "A. Gió mùa Đông Bắc (Tháng 11 – Tháng 4)"),
        ("SW_Monsoon", "B. Gió mùa Tây Nam (Tháng 5 – Tháng 10)"),
    ]

    for ax, (season_key, title) in zip(axes[:2], seasons_info):
        if land is not None:
            land.plot(
                ax=ax, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2
            )

        sdf = clustered_df[clustered_df["season"] == season_key]
        noise = sdf[sdf["cluster_adaptive_ns"] == -1]
        clust = sdf[sdf["cluster_adaptive_ns"] != -1]
        noise_pct = (len(noise) / len(sdf)) * 100.0 if len(sdf) > 0 else 0.0

        cids = np.sort(clust["cluster_adaptive_ns"].unique())
        n_c = len(cids)
        base_cmap = plt.get_cmap("tab10" if n_c <= 10 else "tab20")
        cmap = ListedColormap([base_cmap(i % base_cmap.N) for i in range(max(n_c, 1))])
        norm = BoundaryNorm(np.arange(n_c + 1) - 0.5, cmap.N) if n_c > 0 else None
        c_idx = (
            clust["cluster_adaptive_ns"].map({cid: i for i, cid in enumerate(cids)})
            if n_c > 0
            else []
        )

        ax.scatter(
            noise["node_lon"] + 0.005,
            noise["node_lat"] + 0.005,
            s=3,
            c="#bbbbbb",
            alpha=0.5,
            label=f"Nhiễu ({len(noise):,} nút - {noise_pct:.1f}%)",
            zorder=1,
        )
        ax.scatter(
            clust["node_lon"] + 0.005,
            clust["node_lat"] + 0.005,
            s=7,
            c=c_idx,
            cmap=cmap,
            norm=norm,
            alpha=0.88,
            label=f"Đã phân cụm ({n_c} cụm, {len(clust):,} nút)",
            zorder=3,
        )

        sub_sum = summary_df[summary_df["season"] == season_key]
        for r in sub_sum.itertuples():
            ax.scatter(
                r.centroid_lon,
                r.centroid_lat,
                s=130,
                marker="*",
                facecolor="yellow",
                edgecolor="black",
                linewidth=1.1,
                zorder=10,
            )
            ax.text(
                r.centroid_lon + 0.04,
                r.centroid_lat,
                f"C{r.cluster_id} ({r.share_of_season_fh_pct:.1f}%)",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="none",
                ),
                zorder=11,
            )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel("Kinh độ (°E)")
        ax.set_ylabel("Vĩ độ (°N)")
        ax.set_xlim(108.5, 111.0)
        ax.set_ylim(10.5, 13.5)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    ax3 = axes[2]
    if land is not None:
        land.plot(ax=ax3, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2)

    ne_sum = summary_df[summary_df["season"] == "NE_Monsoon"].sort_values(
        "centroid_lat"
    )
    sw_sum = summary_df[summary_df["season"] == "SW_Monsoon"].sort_values(
        "centroid_lat"
    )

    ax3.scatter(
        ne_sum["centroid_lon"],
        ne_sum["centroid_lat"],
        s=ne_sum["total_fishing_hours"] / 150,
        c="#1D4ED8",
        alpha=0.85,
        edgecolor="black",
        label="Trọng tâm Đông Bắc",
        zorder=4,
    )
    ax3.scatter(
        sw_sum["centroid_lon"],
        sw_sum["centroid_lat"],
        s=sw_sum["total_fishing_hours"] / 150,
        c="#DC2626",
        alpha=0.85,
        marker="D",
        edgecolor="black",
        label="Trọng tâm Tây Nam",
        zorder=4,
    )

    for r in ne_sum.itertuples():
        ax3.annotate(
            f"NE-C{r.cluster_id} ({r.mean_dist_to_coast_km:.0f}km)",
            (r.centroid_lon, r.centroid_lat),
            textcoords="offset points",
            xytext=(6, -10),
            fontsize=8,
            color="#1E3A8A",
            zorder=5,
        )
    for r in sw_sum.itertuples():
        ax3.annotate(
            f"SW-C{r.cluster_id} ({r.mean_dist_to_coast_km:.0f}km)",
            (r.centroid_lon, r.centroid_lat),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color="#991B1B",
            zorder=5,
        )

    ax3.set_title(
        "C. Dịch chuyển trọng tâm & Khoảng cách ra bờ",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax3.set_xlabel("Kinh độ (°E)")
    ax3.set_ylabel("Vĩ độ (°N)")
    ax3.set_xlim(108.5, 111.0)
    ax3.set_ylim(10.5, 13.5)
    ax3.grid(True, linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    fig.suptitle(
        "Phân tích dịch chuyển ngư trường theo mùa gió (Khánh Hòa – Nam Trung Bộ, 2024)\n"
        f"Adaptive NS-DBSCAN (k = {K_NEIGHBORS}, α = {ALPHA}, ε ∈ [{EPS_MIN_KM}, {EPS_MAX_KM}] km)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)


def main():
    df = load_ais_data(DATA_CSV)

    print(f"[2/5] Đang nạp đồ thị & metadata lưới từ: {GRAPH_PKL}")
    with open(GRAPH_PKL, "rb") as f:
        G = pickle.load(f)["graph"]
    coastal_tree = build_coastal_tree(G)

    feat_df = pd.read_csv(FEATURES_CSV)
    feat_df["node_lat"] = feat_df["node_lat"].round(2)
    feat_df["node_lon"] = feat_df["node_lon"].round(2)
    grid_meta = feat_df[
        ["node_r", "node_c", "node_lat", "node_lon", "is_khanhhoa_core"]
    ].drop_duplicates(subset=["node_lat", "node_lon"])

    ne_grid = run_season_clustering(
        df[df["season"] == "NE_Monsoon"], grid_meta, G, coastal_tree, "NE_Monsoon"
    )
    sw_grid = run_season_clustering(
        df[df["season"] == "SW_Monsoon"], grid_meta, G, coastal_tree, "SW_Monsoon"
    )

    clustered_all = pd.concat([ne_grid, sw_grid], ignore_index=True)
    summary_df = summarize_clusters(clustered_all)

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    clustered_all.to_csv(OUT_CELLS, index=False, encoding="utf-8-sig")
    plot_monsoon_comparison(clustered_all, summary_df, OUT_FIG)

    print("\n[5/5] BẢNG TỔNG HỢP DỊCH CHUYỂN NGƯ TRƯỜNG THEO MÙA GIÓ:")
    print(summary_df.to_string(index=False))
    print(f"\nĐã lưu thống kê tại: {OUT_SUMMARY}")
    print(f"Đã lưu biểu đồ tại: {OUT_FIG}")


if __name__ == "__main__":
    main()
