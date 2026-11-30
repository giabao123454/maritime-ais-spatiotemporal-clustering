import os

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

LAND_PATH = "data/processed/khanhhoa_namtrungbo_land.gpkg"
SENS_PATH = "data/processed/parameter_sensitivity_results.csv"
FULL_PATH = "data/processed/namtrungbo_full_clusters.csv"
FIG_OUT = "docs/figures/fig6_sensitivity_and_full_region.png"


def plot_sensitivity_and_full_region():
    land = gpd.read_file(LAND_PATH)
    sens = pd.read_csv(SENS_PATH)
    full_df = pd.read_csv(FULL_PATH)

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

    # Bảng B: Bản đồ 6 cụm ngư trường toàn vùng Khánh Hòa - Nam Trung Bộ
    ax1 = axes[1]
    land.plot(ax=ax1, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2)

    noise = full_df[full_df["cluster_adaptive_ns"] == -1]
    clustered = full_df[full_df["cluster_adaptive_ns"] != -1]
    n_clusters = clustered["cluster_adaptive_ns"].nunique()

    ax1.scatter(
        noise["node_lon"] + 0.005,
        noise["node_lat"] + 0.005,
        s=3,
        c="#bbbbbb",
        alpha=0.5,
        label=f"Nhiễu ({len(noise):,} nút - 7.00%)",
        zorder=1,
    )
    ax1.scatter(
        clustered["node_lon"] + 0.005,
        clustered["node_lat"] + 0.005,
        s=7,
        c=clustered["cluster_adaptive_ns"],
        cmap="tab10",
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

    plt.suptitle(
        "Kiểm chứng độ ổn định tham số & Khả năng mở rộng không gian (GFW 2024, 9.993 nút cốt lõi)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)
    plt.savefig(FIG_OUT)
    plt.close()
    print(f"Đã xuất: {FIG_OUT}")


if __name__ == "__main__":
    plot_sensitivity_and_full_region()
