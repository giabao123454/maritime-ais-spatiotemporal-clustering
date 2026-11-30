import os

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd

LAND_PATH = "data/processed/khanhhoa_namtrungbo_land.gpkg"
ADAPTIVE_PATH = "data/processed/khanhhoa_adaptive_clusters.csv"
MONTHLY_PATH = "data/processed/ais_monthly_grid_2024.csv"
FIG_DIR = "docs/figures"


def plot_adaptive_clusters_and_radius(land, df):
    """Hình 4: Bản đồ 7 cụm Adaptive NS-DBSCAN và phân bố bán kính thích nghi eps_i."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), dpi=300, sharex=True, sharey=True)

    # Bảng A: 7 cụm ngư trường phát hiện bởi Adaptive NS-DBSCAN
    ax0 = axes[0]
    land.plot(ax=ax0, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2)

    noise = df[df["cluster_adaptive_ns"] == -1]
    clustered = df[df["cluster_adaptive_ns"] != -1]
    n_clusters = clustered["cluster_adaptive_ns"].nunique()

    ax0.scatter(
        noise["node_lon"] + 0.005,
        noise["node_lat"] + 0.005,
        s=4,
        c="#bbbbbb",
        alpha=0.55,
        label=f"Nhiễu ({len(noise):,} nút - 5.39%)",
        zorder=1,
    )
    ax0.scatter(
        clustered["node_lon"] + 0.005,
        clustered["node_lat"] + 0.005,
        s=11,
        c=clustered["cluster_adaptive_ns"],
        cmap="tab10",
        alpha=0.88,
        label=f"Đã phân cụm ({n_clusters} cụm, {len(clustered):,} nút)",
        zorder=3,
    )
    ax0.set_xlim(108.80, 109.95)
    ax0.set_ylim(11.25, 13.15)
    ax0.set_title(
        "A. Kết quả phân cụm Adaptive NS-DBSCAN (7 cụm)", fontsize=11, fontweight="bold"
    )
    ax0.set_xlabel("Kinh độ (°E)")
    ax0.set_ylabel("Vĩ độ (°N)")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="upper left", framealpha=0.95, fontsize=9)

    # Bảng B: Phân bố không gian của bán kính thích nghi eps_i (km)
    ax1 = axes[1]
    land.plot(ax=ax1, color="#d9d2c5", edgecolor="#5c5346", linewidth=0.6, zorder=2)
    sc = ax1.scatter(
        df["node_lon"] + 0.005,
        df["node_lat"] + 0.005,
        s=11,
        c=df["adaptive_eps_km"],
        cmap="viridis_r",
        vmin=2.5,
        vmax=8.5,
        alpha=0.88,
        zorder=3,
    )
    cbar = plt.colorbar(sc, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("Bán kính thích nghi εᵢ (km)", fontsize=9.5)

    ax1.set_title(
        "B. Phân bố bán kính thích nghi εᵢ theo mật độ địa phương",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Kinh độ (°E)")
    ax1.grid(True, linestyle="--", alpha=0.35)

    plt.suptitle(
        "Phân cụm không gian mạng thích nghi trên vùng lõi Khánh Hòa (GFW 2024, giữ lại 96.63% giờ đánh bắt)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig4_adaptive_ns_dbscan_khanhhoa.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Đã xuất: {out_path}")


def plot_spatiotemporal_seasonality(df, monthly_df):
    """Hình 5: Biến động cường độ khai thác 12 tháng theo hai mùa gió tại Khánh Hòa."""
    merged = monthly_df.merge(
        df[["node_r", "node_c", "cluster_adaptive_ns"]],
        on=["node_r", "node_c"],
        how="inner",
    )
    merged = merged[merged["cluster_adaptive_ns"] != -1].copy()

    # Tổng giờ đánh bắt toàn vùng lõi theo từng tháng
    monthly_total = merged.groupby("month", as_index=False)["fishing_hours"].sum()
    colors = [
        "#2b8cbe" if m in [10, 11, 12, 1, 2, 3] else "#e34a33"
        for m in monthly_total["month"]
    ]

    # Cơ cấu top cụm theo tháng (Cụm #0, Cụm #2, Cụm #3, Các cụm còn lại)
    merged["cluster_group"] = merged["cluster_adaptive_ns"].apply(
        lambda c: (
            f"Cụm #{int(c)}" if c in [0, 2, 3] else "Các cụm khác (#1, #4, #5, #6)"
        )
    )
    pivot_m = (
        merged.pivot_table(
            index="month",
            columns="cluster_group",
            values="fishing_hours",
            aggfunc="sum",
            fill_value=0.0,
        )
        / 1000.0
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Biểu đồ A: Tổng giờ đánh bắt 12 tháng phân màu theo mùa gió
    ax0 = axes[0]
    ax0.bar(
        monthly_total["month"],
        monthly_total["fishing_hours"] / 1000.0,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
    )
    ax0.bar([], [], color="#e34a33", label="Mùa gió Tây Nam (T4–T9: 216.6k giờ)")
    ax0.bar([], [], color="#2b8cbe", label="Mùa gió Đông Bắc (T10–T3: 96.4k giờ)")
    ax0.set_xticks(range(1, 13))
    ax0.set_xlabel("Tháng trong năm 2024")
    ax0.set_ylabel("Tổng giờ đánh bắt (nghìn giờ)")
    ax0.set_title(
        "A. Nhịp biến động khai thác 12 tháng theo chế độ gió mùa",
        fontsize=11,
        fontweight="bold",
    )
    ax0.grid(axis="y", linestyle="--", alpha=0.35)
    ax0.legend(loc="upper left", framealpha=0.95, fontsize=9)

    # Biểu đồ B: Diễn biến theo từng cụm ngư trường chính
    ax1 = axes[1]
    for col in pivot_m.columns:
        ax1.plot(pivot_m.index, pivot_m[col], marker="o", linewidth=2.0, label=col)
    ax1.set_xticks(range(1, 13))
    ax1.set_xlabel("Tháng trong năm 2024")
    ax1.set_ylabel("Giờ đánh bắt theo cụm (nghìn giờ)")
    ax1.set_title(
        "B. Biến động hoạt động của các cụm ngư trường chính",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", framealpha=0.95, fontsize=9)

    plt.suptitle(
        "Phân tích biến động Không - Thời gian các cụm ngư trường Khánh Hòa năm 2024",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig5_spatiotemporal_seasonality.png")
    plt.savefig(out_path)
    plt.close()
    print(f"Đã xuất: {out_path}")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    land = gpd.read_file(LAND_PATH)
    df = pd.read_csv(ADAPTIVE_PATH)
    monthly_df = pd.read_csv(MONTHLY_PATH)

    plot_adaptive_clusters_and_radius(land, df)
    plot_spatiotemporal_seasonality(df, monthly_df)
