import os

import geopandas as gpd
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAND_PATH = "data/processed/khanhhoa_namtrungbo_land.gpkg"
SENS_PATH = "data/processed/parameter_sensitivity_results.csv"
FULL_PATH = "data/processed/namtrungbo_full_clusters.csv"
FIG_OUT = "docs/figures/fig6_sensitivity_and_full_region.png"


def plot_sensitivity_and_full_region():
    land = gpd.read_file(LAND_PATH)
    sens = pd.read_csv(SENS_PATH)
    full_df = pd.read_csv(FULL_PATH)

    assert not full_df.empty, f"Dữ liệu rỗng: {FULL_PATH}"

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.5), dpi=300)

    # Bảng A: Khảo sát độ nhạy hệ số co giãn alpha (tại k = 18)
    ax0 = axes[0]
    sub_alpha = sens[sens["k_nearest"] == 18].sort_values("scale_alpha")
    ax0_twin = ax0.twinx()

    l1 = ax0.plot(
        sub_alpha["scale_alpha"],
        sub_alpha["retained_hours_pct"],
        marker="o",
        color="#1f77b4",
        linewidth=2.2,
        label="Giờ đánh bắt giữ lại (%)",
    )
    l2 = ax0_twin.plot(
        sub_alpha["scale_alpha"],
        sub_alpha["clusters"],
        marker="s",
        linestyle="--",
        color="#d62728",
        linewidth=2.0,
        label="Số cụm phát hiện",
    )
    ax0.axvline(
        1.05,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.8,
        label="Ngưỡng tối ưu (α = 1.05)",
    )

    ax0.set_title(
        "A. Độ nhạy theo hệ số bán kính thích nghi α (k = 18)",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_xlabel("Hệ số co giãn bán kính α")
    ax0.set_ylabel("Giờ đánh bắt giữ lại (%)", color="#1f77b4")
    ax0_twin.set_ylabel("Số cụm ngư trường", color="#d62728")
    ax0.grid(True, linestyle="--", alpha=0.35)

    lines = l1 + l2 + [ax0.lines[-1]]
    labels = [l.get_label() for l in lines]
    ax0.legend(lines, labels, loc="center right", framealpha=0.95, fontsize=9)

    # Bảng B: Bản đồ phân cụm ngư trường toàn vùng Khánh Hòa - Nam Trung Bộ
    ax1 = axes[1]
    land.plot(ax=ax1, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2)

    total_nodes = len(full_df)
    noise = full_df[full_df["cluster_adaptive_ns"] == -1]
    clustered = full_df[full_df["cluster_adaptive_ns"] != -1]
    noise_pct = (len(noise) / total_nodes) * 100

    cluster_ids = np.sort(clustered["cluster_adaptive_ns"].unique())
    n_clusters = len(cluster_ids)
    base_cmap = plt.get_cmap("tab10" if n_clusters <= 10 else "tab20")
    discrete_cmap = ListedColormap(
        [base_cmap(i % base_cmap.N) for i in range(max(n_clusters, 1))]
    )
    norm = (
        BoundaryNorm(np.arange(n_clusters + 1) - 0.5, discrete_cmap.N)
        if n_clusters > 0
        else None
    )
    cluster_idx = (
        clustered["cluster_adaptive_ns"].map(
            {cid: i for i, cid in enumerate(cluster_ids)}
        )
        if n_clusters > 0
        else []
    )

    ax1.scatter(
        noise["node_lon"] + 0.005,
        noise["node_lat"] + 0.005,
        s=3,
        c="#bbbbbb",
        alpha=0.5,
        label=f"Nhiễu ({len(noise):,} nút - {noise_pct:.2f}%)",
        zorder=1,
    )
    ax1.scatter(
        clustered["node_lon"] + 0.005,
        clustered["node_lat"] + 0.005,
        s=7,
        c=cluster_idx,
        cmap=discrete_cmap,
        norm=norm,
        alpha=0.88,
        label=f"Đã phân cụm ({n_clusters} cụm, {len(clustered):,} nút)",
        zorder=3,
    )
    ax1.set_xlim(108.5, 111.0)
    ax1.set_ylim(10.5, 13.5)
    ax1.set_title(
        "B. Mở rộng Adaptive NS-DBSCAN toàn vùng Nam Trung Bộ",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Kinh độ (°E)")
    ax1.set_ylabel("Vĩ độ (°N)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", framealpha=0.95, fontsize=9)

    total_nodes_vi = f"{total_nodes:,}".replace(",", ".")
    plt.suptitle(
        f"Kiểm chứng độ ổn định tham số & Khả năng mở rộng không gian (GFW 2024, {total_nodes_vi} nút cốt lõi)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)
    plt.savefig(FIG_OUT, bbox_inches="tight")
    plt.close()
    print(f"Đã xuất: {FIG_OUT}")


if __name__ == "__main__":
    plot_sensitivity_and_full_region()
