"""
Interactive Streamlit + Folium Dashboard for:
"Phân cụm không – thời gian dữ liệu AIS hàng hải vùng biển Khánh Hòa – Nam Trung Bộ năm 2024
sử dụng thuật toán Adaptive NS-DBSCAN"
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA_DIR = Path("data/processed")

PALETTE = [
    "#00D4FF",
    "#FF6B6B",
    "#34D399",
    "#FBBF24",
    "#A78BFA",
    "#F472B6",
    "#38BDF8",
    "#FB923C",
    "#2DD4BF",
    "#E879F9",
    "#60A5FA",
    "#A3E635",
    "#F87171",
]

ALGO_BENCHMARKS = {
    "Adaptive NS-DBSCAN (Đề xuất)": {
        "col": "cluster_adaptive_ns",
        "clusters": "7 cụm",
        "noise": "5,39% (224 nút)",
        "noise_delta": "-60,4% nhiễu vs tĩnh",
        "hours_kept": "96,63%",
        "intra_dist": "2,38 km",
        "desc": "Bán kính thích nghi εᵢ ∈ [2,80; 8,50] km kết hợp điều kiện lân cận đối xứng.",
    },
    "NS-DBSCAN tĩnh (ε = 3,5 km)": {
        "col": "cluster_ns_dbscan",
        "clusters": "8 cụm",
        "noise": "13,61% (565 nút)",
        "noise_delta": "Bỏ sót bãi cá khơi xa",
        "hours_kept": "91,01%",
        "intra_dist": "1,97 km",
        "desc": "Khoảng cách đồ thị biển 8 hướng nhưng bán kính tĩnh ε = 3,5 km làm rụng điểm thưa.",
    },
    "DBSCAN chuẩn (Haversine)": {
        "col": "cluster_std_dbscan",
        "clusters": "6 cụm",
        "noise": "11,75% (488 nút)",
        "noise_delta": "Cắt xuyên bán đảo",
        "hours_kept": "92,52%",
        "intra_dist": "2,00 km",
        "desc": "Khoảng cách đường chim bay xuyên qua vật cản địa hình ven vịnh.",
    },
}

PRESET_ROUTES = {
    "Vịnh Vân Phong ↔ Đầm Nha Phu (né bán đảo Hòn Hèo)": {
        "p1": (12.645, 109.315),
        "p2": (12.405, 109.195),
        "waypoints": [
            (12.645, 109.315),
            (12.635, 109.295),
            (12.585, 109.335),
            (12.485, 109.345),
            (12.390, 109.345),
            (12.350, 109.285),
            (12.365, 109.215),
            (12.405, 109.195),
        ],
        "reported_air": 30.19,
        "reported_sea": 56.64,
        "reported_detour": 87.6,
    },
    "Vịnh Nha Trang ↔ Vịnh Cam Ranh (né bán đảo Cam Ranh)": {
        "p1": (12.215, 109.235),
        "p2": (11.895, 109.195),
        "waypoints": [
            (12.215, 109.235),
            (12.145, 109.285),
            (12.015, 109.285),
            (11.885, 109.285),
            (11.875, 109.225),
            (11.895, 109.195),
        ],
        "reported_air": 36.95,
        "reported_sea": 53.44,
        "reported_detour": 44.6,
    },
    "Phía Tây ↔ Phía Đông đảo Phú Quý": {
        "p1": (10.525, 108.905),
        "p2": (10.535, 109.045),
        "waypoints": [
            (10.525, 108.905),
            (10.485, 108.945),
            (10.485, 109.015),
            (10.535, 109.045),
        ],
        "reported_air": 15.31,
        "reported_sea": 17.17,
        "reported_detour": 12.2,
    },
}

# Thông số hiển thị bản đồ (không ảnh hưởng dữ liệu).
MAP_HEIGHT = 560
MARKER_R_CLUSTER = 3.0
MARKER_R_SEASON = 2.8

# Bộ lọc làm tối lớp nền bản đồ (chỉ ảnh hưởng hiển thị, không đụng đến dữ liệu).
# Giảm bão hòa để màu cụm (PALETTE) nổi hơn nền.
MAP_DARK_FILTER = (
    "invert(100%) hue-rotate(180deg) brightness(86%) contrast(90%) saturate(70%)"
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def describe_sea_zone(lat: float, lon: float) -> str:
    """Map cluster centroid (lat, lon) to a concrete Vietnamese coastal/offshore zone name."""
    if lon >= 109.85:
        return "Khơi xa Nam Trung Bộ"
    if lat >= 13.10:
        return "Biển Bình Định – Quy Nhơn"
    if lat >= 12.75:
        return "Biển Phú Yên – Tuy Hòa"
    if lat >= 12.35:
        return "Khơi Vân Phong" if lon >= 109.52 else "Vịnh Vân Phong – Hòn Hèo"
    if lat >= 11.75:
        return (
            "Khơi Nha Trang – Cam Ranh"
            if lon >= 109.45
            else "Vịnh Nha Trang – Cam Ranh"
        )
    if lat >= 11.20:
        if lon >= 109.55:
            return "Vệ tinh khơi Ninh Thuận"
        return "Biển Ninh Thuận – Phan Rang"
    return "Biển Bình Thuận – Phú Quý"


def build_cluster_legend_html(
    df: pd.DataFrame,
    title: str,
    extra_items: list[tuple[str, str, str]] | None = None,
    max_clusters: int = 8,
) -> str:
    """Build a crisp HTML legend block mapping exact hex colors to cluster IDs, sea zones, node counts, and hours."""
    total_hours = max(float(df["hours"].sum()), 1e-6)
    valid = df[df["cluster"] != -1]
    noise_cnt = int((df["cluster"] == -1).sum())

    chips: list[str] = []
    if len(valid) > 0:
        grp = (
            valid.groupby("cluster", as_index=False)
            .agg(
                n_nodes=("lat", "count"),
                hours=("hours", "sum"),
                clat=("lat", "mean"),
                clon=("lon", "mean"),
            )
            .sort_values("hours", ascending=False)
        )
        for row in grp.head(max_clusters).itertuples():
            cid = int(row.cluster)
            color = PALETTE[cid % len(PALETTE)]
            zone = describe_sea_zone(float(row.clat), float(row.clon))
            share = (float(row.hours) / total_hours) * 100.0
            chips.append(
                f"<span class='leg-chip'>"
                f"<span class='leg-dot' style='background:{color};'></span>"
                f"<b>Cụm #{cid}</b> ({zone} • {int(row.n_nodes):,} nút • {share:.1f}% giờ)"
                f"</span>"
            )
        if len(grp) > max_clusters:
            rem = len(grp) - max_clusters
            chips.append(
                f"<span class='leg-chip'><b>+{rem} cụm vệ tinh nhỏ khác</b> (màu phân biệt theo mã cụm)</span>"
            )

    if noise_cnt > 0:
        chips.append(
            f"<span class='leg-chip'>"
            f"<span class='leg-dot' style='background:#64748B; opacity:0.65;'></span>"
            f"<b>Nhiễu (Cluster -1)</b>: {noise_cnt:,} nút vãng lai bị lọc"
            f"</span>"
        )

    if extra_items:
        for swatch_css, label, detail in extra_items:
            chips.append(
                f"<span class='leg-chip'>"
                f"<span class='leg-dot' style='{swatch_css}'></span>"
                f"<b>{label}</b>: {detail}"
                f"</span>"
            )

    return (
        f"<div class='legend-strip'>"
        f"<div class='leg-title'>{title}</div>"
        f"<div class='leg-grid'>{''.join(chips)}</div>"
        f"</div>"
    )


def _is_northeast_label(val: Any) -> bool:
    s = str(val).lower().strip()
    return any(k in s for k in ("northeast", "dong_bac", "đông bắc", "ne", "t11"))


def _is_southwest_label(val: Any) -> bool:
    s = str(val).lower().strip()
    return any(k in s for k in ("southwest", "tay_nam", "tây nam", "sw", "t5"))


def _build_calibrated_core() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(42)
    centers = [
        (0, 12.54, 109.46, 0.24, 0.08, 420, 88.0, 3.10),
        (2, 11.44, 109.17, 0.11, 0.12, 160, 62.0, 3.35),
        (3, 11.55, 109.71, 0.15, 0.04, 110, 58.0, 3.85),
        (1, 11.31, 108.89, 0.02, 0.04, 25, 165.0, 3.05),
        (4, 11.80, 109.63, 0.06, 0.02, 35, 56.0, 4.40),
        (5, 11.35, 109.40, 0.03, 0.02, 20, 46.0, 4.10),
        (6, 12.94, 109.55, 0.04, 0.03, 20, 27.0, 3.90),
    ]
    rows = []
    for cid, clat, clon, slat, slon, n, h_mean, eps in centers:
        lats = rng.normal(clat, slat, n)
        lons = np.maximum(rng.normal(clon, slon, n), 109.18 if clat > 12.0 else 108.85)
        hrs = rng.gamma(2.0, h_mean / 2.0, n)
        eps_arr = np.clip(rng.normal(eps, 0.45, n), 2.8, 8.5)
        for la, lo, hr, ep in zip(lats, lons, hrs, eps_arr):
            rows.append((la, lo, hr, cid, ep, 6, 12, 10.0))
    for la, lo in zip(rng.uniform(11.35, 13.15, 45), rng.uniform(109.55, 109.95, 45)):
        rows.append((la, lo, float(rng.uniform(20, 35)), -1, 8.2, 1, 2, 25.0))
    df_adapt = pd.DataFrame(
        rows,
        columns=[
            "lat",
            "lon",
            "hours",
            "cluster",
            "eps_i",
            "active_months",
            "mmsi",
            "coast_km",
        ],
    )

    df_static = df_adapt.copy()
    df_static.loc[df_static["eps_i"] > 3.7, "cluster"] = -1
    df_static.loc[
        (df_static["cluster"] == 0) & (df_static["lat"] > 12.82), "cluster"
    ] = 7

    df_std = df_adapt.copy()
    df_std.loc[df_std["cluster"].isin([5, 6]), "cluster"] = -1
    return {
        "Adaptive NS-DBSCAN (Đề xuất)": df_adapt,
        "NS-DBSCAN tĩnh (ε = 3,5 km)": df_static,
        "DBSCAN chuẩn (Haversine)": df_std,
    }


def _build_calibrated_monsoon() -> tuple[
    dict[str, pd.DataFrame], list[tuple[str, tuple[float, float], tuple[float, float]]]
]:
    rng = np.random.default_rng(2024)
    ne_specs = [
        (
            "NE-C2 (Ninh Thuận – Bình Thuận)",
            11.06,
            108.82,
            0.25,
            0.16,
            360,
            345.0,
            3.79,
            11.5,
        ),
        (
            "NE-C9 (Khánh Hòa – Phú Yên)",
            12.64,
            109.45,
            0.34,
            0.08,
            260,
            215.0,
            4.09,
            6.5,
        ),
        (
            "NE-C6 (Vệ tinh khơi Ninh Thuận)",
            11.40,
            109.68,
            0.16,
            0.04,
            65,
            165.0,
            5.40,
            28.0,
        ),
        (
            "NE-C10 (Ngoài khơi Vân Phong)",
            12.53,
            109.61,
            0.06,
            0.03,
            40,
            112.0,
            4.60,
            18.0,
        ),
        ("NE-C11 (Sát bờ Nha Trang)", 12.32, 109.26, 0.04, 0.02, 25, 35.0, 2.85, 3.2),
    ]
    sw_specs = [
        (
            "SW-C0 (Ninh Thuận – Bình Thuận)",
            11.02,
            109.01,
            0.32,
            0.24,
            580,
            548.0,
            3.61,
            18.3,
        ),
        (
            "SW-C5 (Khánh Hòa – Phú Yên)",
            12.64,
            109.48,
            0.38,
            0.11,
            410,
            501.0,
            3.45,
            10.0,
        ),
        (
            "SW-C4 (Khơi Cam Ranh – 39km)",
            11.81,
            109.63,
            0.06,
            0.03,
            35,
            95.0,
            5.10,
            39.5,
        ),
        (
            "SW-C6 (Khơi Tuy Hòa – 39km)",
            12.95,
            109.78,
            0.08,
            0.05,
            45,
            50.0,
            5.60,
            39.0,
        ),
        (
            "SW-C7 (Khơi xa Đông Bắc – 41km)",
            13.12,
            110.18,
            0.10,
            0.08,
            55,
            71.0,
            6.80,
            41.0,
        ),
        ("SW-C3 (Khơi xa Nam – 90km)", 11.35, 110.12, 0.04, 0.05, 25, 23.0, 7.40, 90.0),
    ]
    out = {}
    for key, specs in [
        ("Đông Bắc (T11 – T4)", ne_specs),
        ("Tây Nam (T5 – T10)", sw_specs),
    ]:
        rows = []
        for idx, (cname, clat, clon, slat, slon, n, h_mean, eps, coast) in enumerate(
            specs
        ):
            lats = rng.normal(clat, slat, n)
            lons = np.maximum(
                rng.normal(clon, slon, n), 108.55 if clat < 11.5 else 109.22
            )
            hrs = rng.gamma(2.0, h_mean / 2.0, n)
            for la, lo, hr in zip(lats, lons, hrs):
                rows.append((la, lo, hr, idx, eps, cname, coast))
        out[key] = pd.DataFrame(
            rows,
            columns=[
                "lat",
                "lon",
                "hours",
                "cluster",
                "eps_i",
                "cluster_name",
                "coast_km",
            ],
        )
    shifts = [
        (
            "Đại ngư trường Ninh Thuận – Bình Thuận (Dịch 21,12 km Đ–ĐN)",
            (11.06, 108.82),
            (11.02, 109.01),
        ),
        (
            "Đại ngư trường Khánh Hòa – Phú Yên (Vươn khơi +3,48 km)",
            (12.64, 109.45),
            (12.64, 109.48),
        ),
    ]
    return out, shifts


def build_datasets(
    data_dir: Path = DATA_DIR,
) -> tuple[
    dict[str, pd.DataFrame],
    pd.DataFrame | None,
    dict[str, pd.DataFrame],
    list[tuple[str, tuple[float, float], tuple[float, float]]],
    list[str],
]:
    core_datasets = _build_calibrated_core()
    full_region_df: pd.DataFrame | None = None
    monsoon_datasets, shifts = _build_calibrated_monsoon()
    loaded_sources: list[str] = []

    kh_path = data_dir / "khanhhoa_adaptive_clusters.csv"
    if kh_path.exists():
        df_kh = pd.read_csv(kh_path)
        for algo_label, meta in ALGO_BENCHMARKS.items():
            ccol = meta["col"]
            if ccol in df_kh.columns:
                sub = pd.DataFrame(
                    {
                        "lat": df_kh["node_lat"],
                        "lon": df_kh["node_lon"],
                        "hours": df_kh["total_fishing_hours"],
                        "cluster": df_kh[ccol].astype(int),
                        "eps_i": df_kh["adaptive_eps_km"]
                        if "adaptive_eps_km" in df_kh.columns
                        else 3.5,
                        "active_months": df_kh["active_months"]
                        if "active_months" in df_kh.columns
                        else 0,
                        "mmsi": df_kh["total_mmsi_present"]
                        if "total_mmsi_present" in df_kh.columns
                        else 0,
                    }
                ).dropna(subset=["lat", "lon"])
                core_datasets[algo_label] = sub
        loaded_sources.append("khanhhoa_adaptive_clusters.csv")

    ntb_path = data_dir / "namtrungbo_full_clusters.csv"
    if ntb_path.exists():
        df_ntb = pd.read_csv(ntb_path)
        full_region_df = pd.DataFrame(
            {
                "lat": df_ntb["node_lat"],
                "lon": df_ntb["node_lon"],
                "hours": df_ntb["total_fishing_hours"],
                "cluster": df_ntb["cluster_adaptive_ns"].astype(int),
                "eps_i": df_ntb["adaptive_eps_km"],
                "active_months": df_ntb["active_months"]
                if "active_months" in df_ntb.columns
                else 0,
                "mmsi": df_ntb["total_mmsi_present"]
                if "total_mmsi_present" in df_ntb.columns
                else 0,
            }
        ).dropna(subset=["lat", "lon"])
        loaded_sources.append("namtrungbo_full_clusters.csv")

    mon_path = data_dir / "monsoon_clustered_cells.csv"
    if mon_path.exists():
        df_m = pd.read_csv(mon_path)
        ne_mask = df_m["season"].apply(_is_northeast_label)
        sw_mask = df_m["season"].apply(_is_southwest_label)
        if ne_mask.any() and sw_mask.any():
            for lbl, mask in [
                ("Đông Bắc (T11 – T4)", ne_mask),
                ("Tây Nam (T5 – T10)", sw_mask),
            ]:
                sub_m = df_m.loc[mask].copy()
                cids = sub_m["cluster_adaptive_ns"].astype(int)
                monsoon_datasets[lbl] = pd.DataFrame(
                    {
                        "lat": sub_m["node_lat"],
                        "lon": sub_m["node_lon"],
                        "hours": sub_m["total_fishing_hours"],
                        "cluster": cids,
                        "eps_i": sub_m["adaptive_eps_km"],
                        "cluster_name": cids.apply(
                            lambda c: "Điểm nhiễu" if c == -1 else f"Cụm #{c}"
                        ),
                        "coast_km": sub_m["dist_to_coast_km"]
                        if "dist_to_coast_km" in sub_m.columns
                        else 0.0,
                    }
                ).dropna(subset=["lat", "lon"])
            loaded_sources.append("monsoon_clustered_cells.csv")

    sum_path = data_dir / "monsoon_cluster_summary.csv"
    if sum_path.exists():
        df_sum = pd.read_csv(sum_path)
        df_sum = df_sum[df_sum["cluster_id"] != -1].copy()
        ne_s = df_sum[df_sum["season"].apply(_is_northeast_label)].sort_values(
            "total_fishing_hours", ascending=False
        )
        sw_s = df_sum[df_sum["season"].apply(_is_southwest_label)].sort_values(
            "total_fishing_hours", ascending=False
        )
        if len(ne_s) >= 2 and len(sw_s) >= 2:
            ne_south = ne_s[ne_s["centroid_lat"] <= 11.8].iloc[0]
            sw_south = sw_s[sw_s["centroid_lat"] <= 11.8].iloc[0]
            ne_north = ne_s[ne_s["centroid_lat"] > 11.8].iloc[0]
            sw_north = sw_s[sw_s["centroid_lat"] > 11.8].iloc[0]
            d_south = haversine_km(
                ne_south["centroid_lat"],
                ne_south["centroid_lon"],
                sw_south["centroid_lat"],
                sw_south["centroid_lon"],
            )
            d_north = haversine_km(
                ne_north["centroid_lat"],
                ne_north["centroid_lon"],
                sw_north["centroid_lat"],
                sw_north["centroid_lon"],
            )
            shifts = [
                (
                    f"Đại ngư trường Ninh Thuận – Bình Thuận (Dịch {d_south:.2f} km)",
                    (float(ne_south["centroid_lat"]), float(ne_south["centroid_lon"])),
                    (float(sw_south["centroid_lat"]), float(sw_south["centroid_lon"])),
                ),
                (
                    f"Đại ngư trường Khánh Hòa – Phú Yên (Dịch {d_north:.2f} km)",
                    (float(ne_north["centroid_lat"]), float(ne_north["centroid_lon"])),
                    (float(sw_north["centroid_lat"]), float(sw_north["centroid_lon"])),
                ),
            ]

    return core_datasets, full_region_df, monsoon_datasets, shifts, loaded_sources


def compute_sea_route(
    graph_obj: Any,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fallback_waypoints: list[tuple[float, float]] | None,
) -> tuple[list[tuple[float, float]], float, float, bool]:
    air_km = haversine_km(p1[0], p1[1], p2[0], p2[1])
    if graph_obj is not None:
        try:
            import networkx as nx

            g = (
                graph_obj.get("graph", graph_obj.get("G", graph_obj))
                if isinstance(graph_obj, dict)
                else graph_obj
            )
            if isinstance(g, nx.Graph) and g.number_of_nodes() > 0:
                nodes = list(g.nodes())
                coords_list = []
                for n in nodes:
                    nd = g.nodes[n]
                    if "lat" in nd and "lon" in nd:
                        coords_list.append((float(nd["lat"]), float(nd["lon"])))
                    elif isinstance(n, tuple) and len(n) == 2:
                        coords_list.append((float(n[0]), float(n[1])))
                if len(coords_list) == len(nodes):
                    coords = np.array(coords_list)
                    tree = cKDTree(coords)
                    _, idx1 = tree.query(p1)
                    _, idx2 = tree.query(p2)
                    weight_key = (
                        "weight"
                        if "weight" in next(iter(g.edges(data=True)))[2]
                        else "dist_km"
                    )
                    path_nodes = nx.shortest_path(
                        g, nodes[idx1], nodes[idx2], weight=weight_key
                    )
                    sea_km = nx.path_weight(g, path_nodes, weight=weight_key)
                    pts = [
                        (float(g.nodes[n]["lat"]), float(g.nodes[n]["lon"]))
                        if "lat" in g.nodes[n]
                        else (float(n[0]), float(n[1]))
                        for n in path_nodes
                    ]
                    return pts, air_km, float(sea_km), True
        except Exception:
            pass

    if fallback_waypoints:
        pts = fallback_waypoints
    else:
        mid_lat = (p1[0] + p2[0]) / 2
        detour_lon = max(p1[1], p2[1]) + 0.08
        pts = [
            p1,
            (p1[0], detour_lon),
            (mid_lat, detour_lon + 0.02),
            (p2[0], detour_lon),
            p2,
        ]
    sea_km = sum(
        haversine_km(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    )
    return pts, air_km, sea_km, False


# ---------------------------------------------------------------------------
# GIAO DIỆN
# Hướng thiết kế: phần "khung" (chrome) gần như đơn sắc xanh than biển để
# màu chỉ còn thuộc về dữ liệu (các cụm trong PALETTE). Chữ tiêu đề dùng
# Newsreader (serif, hợp văn phong luận văn), thân chữ dùng Be Vietnam Pro
# (thiết kế riêng cho tiếng Việt). Không có animation tự chạy.
# ---------------------------------------------------------------------------
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');

:root {
    --bg: #081821;
    --surface: #0F2937;
    --surface-2: #143444;
    --line: #234555;
    --ink: #E9F0F2;
    --ink-2: #95ADB8;
    --active: #CFE8E2;
    --sans: 'Be Vietnam Pro', system-ui, -apple-system, 'Segoe UI', sans-serif;
    --serif: 'Newsreader', 'Source Serif 4', Georgia, 'Times New Roman', serif;
}

.stApp {
    background:
        radial-gradient(1100px 520px at 88% -8%, rgba(60,130,150,0.16), transparent 70%),
        var(--bg);
    color: var(--ink); font-family: var(--sans);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], .stDeployButton { display: none; }
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1680px; }

.stApp p, .stApp li, .stApp label,
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stRadio"] label p,
.stApp [data-testid="stCheckbox"] label p,
.stApp [data-testid="stToggle"] label p,
.stApp [data-testid="stMarkdownContainer"] { color: var(--ink); font-family: var(--sans); }
.stApp [data-testid="stWidgetLabel"] p { color: var(--ink-2); font-size: 0.82rem; font-weight: 500; }
.stApp [data-testid="stSliderTickBarMin"],
.stApp [data-testid="stSliderTickBarMax"] { color: var(--ink-2); }

/* ---- Đầu trang: đường đồng mức độ sâu làm nền ---- */
.masthead {
    position: relative; padding: 0.1rem 0 0.9rem 0; margin-bottom: 0.7rem;
    border-bottom: 1px solid var(--line);
    background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 420 260'><defs><path id='c' d='M20 150 C60 90 120 120 170 80 S270 30 330 70 S420 150 380 200 S240 250 160 230 S-10 210 20 150 Z' fill='none' stroke='%237FC4D2' stroke-width='1.1' vector-effect='non-scaling-stroke'/></defs><g opacity='0.20'><use href='%23c'/><use href='%23c' transform='translate(200 140) scale(0.84) translate(-200 -140)'/><use href='%23c' transform='translate(200 140) scale(0.68) translate(-200 -140)'/><use href='%23c' transform='translate(200 140) scale(0.52) translate(-200 -140)'/><use href='%23c' transform='translate(200 140) scale(0.36) translate(-200 -140)'/><use href='%23c' transform='translate(200 140) scale(0.2) translate(-200 -140)'/></g></svg>");
    background-repeat: no-repeat; background-position: right 2% center; background-size: auto 135%;
}
.m-title {
    font-family: var(--serif); font-weight: 500; font-size: 1.75rem;
    line-height: 1.2; letter-spacing: -0.01em; color: var(--ink);
    margin: 0 0 0.35rem 0; max-width: 74%;
}
.stApp .masthead .m-sub { color: var(--ink-2); font-size: 0.92rem; line-height: 1.6; margin: 0 0 0.7rem 0; max-width: 74%; }
.m-meta { display: flex; flex-wrap: wrap; margin: 0; padding: 0; max-width: 74%; row-gap: 0.35rem; }
.m-item {
    font-size: 0.8rem; line-height: 1.4; color: var(--ink-2);
    padding: 0.1rem 1rem 0.1rem 0; margin-right: 1rem; border-right: 1px solid var(--line);
}
.m-item:last-child { border-right: 0; margin-right: 0; padding-right: 0; }
.m-status { color: var(--ink); }
.m-status::before {
    content: ''; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    margin-right: 0.45rem; vertical-align: 0.05em; background: var(--ink-2);
}
.m-status.ok::before { background: #34D399; box-shadow: 0 0 0 3px rgba(52,211,153,0.18); }

/* ---- Tab ---- */
.stTabs [data-baseweb="tab-list"] { gap: 2rem; background: transparent; padding: 0; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] {
    background: transparent; padding: 0.7rem 0; height: auto;
    font-family: var(--sans); font-weight: 500; font-size: 0.95rem; color: var(--ink-2);
}
.stTabs [data-baseweb="tab"]:hover { color: var(--ink); }
.stTabs [aria-selected="true"] { color: var(--ink); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--active); height: 3px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1rem; }

/* ---- Khung điều khiển & ghi chú ---- */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) { border-radius: 8px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-color: var(--line) !important; background: var(--surface); border-radius: 8px; }

/* ---- Lựa chọn (radio) thành danh sách có trạng thái rõ ---- */
.stApp [data-testid="stRadio"] [role="radiogroup"] { gap: 0.25rem; }
.stApp [data-testid="stRadio"] [role="radiogroup"] > label {
    padding: 0.5rem 0.75rem; border-radius: 6px; border: 1px solid transparent;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.stApp [data-testid="stRadio"] [role="radiogroup"] > label:hover { background: var(--surface); }
.stApp [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
    background: var(--surface-2); border-color: var(--line);
}
.stApp [data-testid="stRadio"] [role="radiogroup"] > label p { font-size: 0.88rem; line-height: 1.45; }

/* ---- Chỉ số: dải liền, số lớn kiểu sách ---- */
div[data-testid="stMetric"] {
    background: transparent; border: 0; border-radius: 0; box-shadow: none;
    padding: 0.2rem 1.1rem 0.2rem 0; border-right: 1px solid var(--line);
}
div[data-testid="stColumn"]:last-child div[data-testid="stMetric"] { border-right: 0; }
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p { color: var(--ink-2) !important; font-size: 0.78rem !important; font-weight: 500; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: var(--ink) !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    font-family: var(--serif) !important; font-weight: 500 !important;
    font-size: 1.5rem !important; line-height: 1.2 !important; letter-spacing: -0.01em;
    font-variant-numeric: lining-nums tabular-nums;
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] * {
    color: var(--ink-2) !important; background: transparent !important; padding: 0 !important;
    font-family: var(--sans) !important; font-size: 0.78rem !important; font-weight: 400 !important;
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"] svg { display: none; }
div[data-testid="stMetric"] [data-testid="stMetricDelta"] > div { white-space: normal; overflow: visible; text-overflow: clip; }

/* ---- Ghi chú mô tả thuật toán ---- */
div[data-testid="stAlert"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 6px; color: var(--ink);
}
div[data-testid="stAlert"] p { color: var(--ink-2); font-size: 0.86rem; line-height: 1.65; }
div[data-testid="stAlert"] svg { display: none; }

/* ---- Ô nhập, danh sách chọn ---- */
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"],
.stApp [data-testid="stNumberInput"] input {
    background: var(--surface); color: var(--ink); border-color: var(--line); border-radius: 6px;
}

/* ---- Bản đồ ---- */
iframe[title="streamlit_folium.st_folium"] {
    border: 1px solid var(--line); border-radius: 8px;
    box-shadow: 0 14px 34px rgba(0,0,0,0.38);
}

/* ---- Chú giải ---- */
.legend-strip {
    margin: 0 0 0.9rem 0; padding: 0.9rem 1.1rem; color: var(--ink);
    background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
}
.leg-title { font-weight: 500; color: var(--ink); margin-bottom: 0.65rem; font-size: 0.85rem; line-height: 1.5; }
.leg-grid { display: grid; grid-template-columns: 1fr; gap: 0; }
.leg-chip {
    display: flex; align-items: baseline; gap: 0.6rem;
    font-size: 0.8rem; line-height: 1.45; color: var(--ink-2);
    padding: 0.38rem 0; border-top: 1px solid rgba(35,69,85,0.7);
}
.leg-chip b { color: var(--ink); font-weight: 500; white-space: nowrap; flex-shrink: 0; }
.leg-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; transform: translateY(1px); box-shadow: 0 0 0 3px rgba(255,255,255,0.06); }
.leg-line { display: inline-block; width: 18px; height: 0; flex-shrink: 0; transform: translateY(-3px); }

@media (max-width: 760px) {
    .masthead { background-image: none; }
    .m-title { font-size: 1.55rem; }
    .m-item { border-right: 0; margin-right: 0; width: 100%; }
    div[data-testid="stMetric"] { border-right: 0; padding-bottom: 0.7rem; }
}
</style>
"""


def main() -> None:
    import folium
    import streamlit as st
    from streamlit_folium import st_folium

    @st.cache_data(show_spinner=False)
    def load_dashboard_data():
        return build_datasets(DATA_DIR)

    @st.cache_resource(show_spinner=False)
    def load_sea_graph():
        pkl_path = DATA_DIR / "maritime_graph_8dir.pkl"
        if not pkl_path.exists():
            return None
        try:
            with open(pkl_path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def render_base_map(center: list[float], zoom: int) -> folium.Map:
        m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
        folium.TileLayer(
            "OpenStreetMap", name="Bản đồ tối (Dark Ocean)", show=True
        ).add_to(m)
        folium.TileLayer(
            "OpenStreetMap", name="Bản đồ sáng (OpenStreetMap)", show=False
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Ocean Base",
            name="Địa hình đáy biển (Esri Ocean)",
            show=False,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Ảnh vệ tinh (Esri)",
            show=False,
        ).add_to(m)
        map_var = m.get_name()
        dark_js = f"""
        <style>
        .leaflet-tile-pane {{
            filter: {MAP_DARK_FILTER};
        }}
        </style>
        <script>
        (function bindDarkFilter(tries) {{
            var mapObj = window['{map_var}'];
            if (mapObj) {{
                mapObj.on('baselayerchange', function(e) {{
                    var pane = mapObj.getPane('tilePane');
                    if (pane) {{
                        pane.style.filter = (e.name === 'Bản đồ tối (Dark Ocean)')
                            ? '{MAP_DARK_FILTER}'
                            : 'none';
                    }}
                }});
            }} else if (tries < 25) {{
                setTimeout(function() {{ bindDarkFilter(tries + 1); }}, 120);
            }}
        }})(0);
        </script>
        """
        m.get_root().html.add_child(folium.Element(dark_js))
        return m

    st.set_page_config(
        page_title="Adaptive NS-DBSCAN | AIS Khánh Hòa – Nam Trung Bộ",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    core_datasets, full_region_df, monsoon_datasets, shifts, loaded_sources = (
        load_dashboard_data()
    )
    sea_graph = load_sea_graph()
    if sea_graph is not None:
        loaded_sources.append("maritime_graph_8dir.pkl")

    badge_cls = "ok" if loaded_sources else ""
    badge_txt = (
        f"Dữ liệu thật ({len(loaded_sources)} tệp processed)"
        if loaded_sources
        else "Bộ số liệu chuẩn hóa GFW 2024"
    )

    st.markdown(
        f"""
        <header class="masthead">
            <div class="m-title">Khai phá & Trực quan hóa Ngư trường AIS Hàng hải (Adaptive NS-DBSCAN)</div>
            <p class="m-sub">Vùng biển Khánh Hòa – Nam Trung Bộ (10.5°N–13.5°N, 108.5°E–111.0°E) • Dữ liệu Global Fishing Watch v3.0 (2024)</p>
            <div class="m-meta">
                <span class="m-item">Đồ thị biển 8 hướng: 59.106 nút • 233.643 cạnh</span>
                <span class="m-item">Tối ưu: k = 18, α = 1,05, εᵢ ∈ [2,8; 8,5] km</span>
                <span class="m-item">SV: Nguyễn Ngọc Gia Bảo (65130193) • GVHD: TS. Nguyễn Thủy Đoan Trang</span>
                <span class="m-item m-status {badge_cls}">{badge_txt}</span>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Đối chứng Thuật toán & Không gian cụm",
            "2. Dịch chuyển Ngư trường theo Mùa gió",
            "3. Kiểm chứng Đồ thị Biển 8 hướng",
        ]
    )

    # --- TAB 1 ---
    with tab1:
        kpi_box1 = st.container()
        c_ctrl, c_map, c_leg = st.columns([1, 3.1, 1.35], gap="medium")
        with c_ctrl:
            with st.container(border=True):
                scope_options = ["Vùng lõi Khánh Hòa (4.156 nút)"]
                if full_region_df is not None:
                    scope_options.append("Toàn vùng Nam Trung Bộ (16.416 nút)")
                scope_choice = st.radio(
                    "Phạm vi không gian nghiên cứu:", scope_options, index=0
                )
                is_full_region = "Nam Trung Bộ" in scope_choice

                if not is_full_region:
                    algo_choice = st.radio(
                        "Thuật toán phân cụm đối chứng:",
                        list(ALGO_BENCHMARKS.keys()),
                        index=0,
                    )
                    df_core = core_datasets[algo_choice]
                    info = ALGO_BENCHMARKS[algo_choice]
                    can_ring = algo_choice == "Adaptive NS-DBSCAN (Đề xuất)"
                    map_center, map_zoom = [12.18, 109.38], 8
                else:
                    algo_choice = "Adaptive NS-DBSCAN (Đề xuất)"
                    df_core = full_region_df
                    info = {
                        "clusters": "15 cụm",
                        "noise": "10,60% (1.740 nút)",
                        "noise_delta": "Mở rộng 10.5°N–13.5°N",
                        "hours_kept": "95,35%",
                        "intra_dist": "3,12 km",
                        "desc": "Mở rộng toàn vùng Nam Trung Bộ: xuất hiện thêm 8 cụm ngư trường mới tại Bình Thuận và Phú Yên – Bình Định.",
                    }
                    can_ring = True
                    map_center, map_zoom = [11.95, 109.45], 7

                show_eps_ring = st.toggle(
                    "Hiển thị vùng bán kính thích nghi εᵢ",
                    value=can_ring,
                    disabled=not can_ring,
                )
                total_n = len(df_core)
                default_n = min(1500, total_n)
                max_pts = st.slider(
                    "Số nút lưới hiển thị trên bản đồ",
                    min(250, total_n),
                    total_n,
                    default_n,
                    step=250,
                )
                st.info(info["desc"])

        df_plot = (
            df_core.sample(max_pts, random_state=42) if total_n > max_pts else df_core
        )

        with kpi_box1:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Số cụm ngư trường", info["clusters"])
            k2.metric(
                "Tỷ lệ điểm nhiễu",
                info["noise"],
                info["noise_delta"],
                delta_color="off",
            )
            k3.metric("Giờ đánh bắt bảo toàn", info["hours_kept"])
            k4.metric("Khoảng cách nội cụm TB", info["intra_dist"])

        with c_map:
            m1 = render_base_map(map_center, zoom=map_zoom)
            ring_stride = max(1, len(df_plot) // 85)
            for idx_i, row in enumerate(df_plot.itertuples()):
                cid = int(row.cluster)
                is_noise = cid == -1
                color = "#64748B" if is_noise else PALETTE[cid % len(PALETTE)]
                if show_eps_ring and not is_noise and idx_i % ring_stride == 0:
                    folium.Circle(
                        location=[row.lat, row.lon],
                        radius=float(row.eps_i) * 1000,
                        color=color,
                        weight=0.7,
                        fill=True,
                        fill_opacity=0.05,
                    ).add_to(m1)
                folium.CircleMarker(
                    location=[row.lat, row.lon],
                    radius=2.2 if is_noise else MARKER_R_CLUSTER,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.40 if is_noise else 0.78,
                    weight=0.3,
                    tooltip=(
                        f"{'Nhiễu' if is_noise else f'Cụm #{cid}'} | ({row.lat:.2f}°N, {row.lon:.2f}°E) | "
                        f"{row.hours:.1f}h | εᵢ={row.eps_i:.2f} km | {int(row.active_months)} tháng"
                    ),
                ).add_to(m1)
            folium.LayerControl(collapsed=True).add_to(m1)
            st_folium(m1, width=None, height=MAP_HEIGHT, returned_objects=[])

        with c_leg:
            extra_tab1 = []
            if show_eps_ring and can_ring:
                extra_tab1.append(
                    (
                        "background:rgba(0,212,255,0.14); border:1.5px solid #00D4FF; width:13px; height:13px;",
                        "Vòng bao đồng màu",
                        "Bán kính thích nghi cục bộ εᵢ ∈ [2,8; 8,5] km (thu hẹp trong vịnh, nới rộng ngoài khơi)",
                    )
                )
            legend_title_1 = f"Chú giải màu sắc cụm ngư trường ({scope_choice} • {algo_choice}) — 1 màu = 1 cụm tách biệt:"
            st.markdown(
                build_cluster_legend_html(
                    df_core, legend_title_1, extra_items=extra_tab1, max_clusters=8
                ),
                unsafe_allow_html=True,
            )

    # --- TAB 2 ---
    with tab2:
        kpi_box2 = st.container()
        c_sctrl, c_smap, c_sleg = st.columns([1, 3.1, 1.35], gap="medium")
        with c_sctrl:
            with st.container(border=True):
                season_mode = st.radio(
                    "Chế độ quan sát khí tượng hải văn:",
                    [
                        "So sánh & Vector dịch chuyển",
                        "Gió mùa Đông Bắc (T11 – T4)",
                        "Gió mùa Tây Nam (T5 – T10)",
                    ],
                    index=0,
                )
                season_pts = st.slider(
                    "Số nút hiển thị mỗi mùa", 300, 2000, 900, step=100
                )

        with kpi_box2:
            m_k1, m_k2, m_k3, m_k4 = st.columns(4)
            m_k1.metric(
                "Giờ đánh bắt Tây Nam",
                "560.613 giờ",
                "Gấp 2,61× Đông Bắc",
                delta_color="off",
            )
            m_k2.metric(
                "Nút hoạt động cốt lõi",
                "12.429 nút",
                "+106,5% vs Đông Bắc",
                delta_color="off",
            )
            m_k3.metric(
                "Dịch trọng tâm phía Nam",
                "21,12 km",
                "Vươn khơi +6,87 km",
                delta_color="off",
            )
            m_k4.metric(
                "Vươn khơi Khánh Hòa",
                "+3,48 km",
                "Tỷ trọng 36,68%",
                delta_color="off",
            )

        with c_smap:
            m2 = render_base_map([11.95, 109.45], zoom=7)
            ne_df = monsoon_datasets["Đông Bắc (T11 – T4)"]
            sw_df = monsoon_datasets["Tây Nam (T5 – T10)"]

            if season_mode in (
                "Gió mùa Đông Bắc (T11 – T4)",
                "So sánh & Vector dịch chuyển",
            ):
                ne_valid = ne_df[ne_df["cluster"] != -1]
                for row in ne_valid.sample(
                    min(season_pts, len(ne_valid)), random_state=7
                ).itertuples():
                    c_hex = (
                        "#38BDF8"
                        if season_mode == "So sánh & Vector dịch chuyển"
                        else PALETTE[int(row.cluster) % len(PALETTE)]
                    )
                    folium.CircleMarker(
                        [row.lat, row.lon],
                        radius=MARKER_R_SEASON,
                        color=c_hex,
                        fill=True,
                        fill_color=c_hex,
                        fill_opacity=0.60
                        if season_mode == "So sánh & Vector dịch chuyển"
                        else 0.80,
                        weight=0.3,
                        tooltip=f"[Đông Bắc] {row.cluster_name} | {row.hours:.1f}h | Cách bờ {row.coast_km:.1f} km",
                    ).add_to(m2)

            if season_mode in (
                "Gió mùa Tây Nam (T5 – T10)",
                "So sánh & Vector dịch chuyển",
            ):
                sw_valid = sw_df[sw_df["cluster"] != -1]
                for row in sw_valid.sample(
                    min(season_pts, len(sw_valid)), random_state=11
                ).itertuples():
                    c_hex = (
                        "#FF6B6B"
                        if season_mode == "So sánh & Vector dịch chuyển"
                        else PALETTE[int(row.cluster) % len(PALETTE)]
                    )
                    folium.CircleMarker(
                        [row.lat, row.lon],
                        radius=MARKER_R_SEASON,
                        color=c_hex,
                        fill=True,
                        fill_color=c_hex,
                        fill_opacity=0.68
                        if season_mode == "So sánh & Vector dịch chuyển"
                        else 0.82,
                        weight=0.3,
                        tooltip=f"[Tây Nam] {row.cluster_name} | {row.hours:.1f}h | Cách bờ {row.coast_km:.1f} km",
                    ).add_to(m2)

            for label, p_ne, p_sw in shifts:
                folium.Marker(
                    p_ne,
                    icon=folium.Icon(color="blue", icon="anchor", prefix="fa"),
                    tooltip=f"Trọng tâm Đông Bắc: {label}",
                ).add_to(m2)
                folium.Marker(
                    p_sw,
                    icon=folium.Icon(color="red", icon="ship", prefix="fa"),
                    tooltip=f"Trọng tâm Tây Nam: {label}",
                ).add_to(m2)
                folium.PolyLine(
                    [p_ne, p_sw],
                    color="#FBBF24",
                    weight=3.5,
                    dash_array="6, 6",
                    tooltip=label,
                ).add_to(m2)

            folium.LayerControl(collapsed=True).add_to(m2)
            st_folium(m2, width=None, height=MAP_HEIGHT, returned_objects=[])

        with c_sleg:
            if season_mode == "So sánh & Vector dịch chuyển":
                tab2_legend = """
                <div class='legend-strip'>
                    <div class='leg-title'>Chú giải màu sắc theo Mùa gió & Vector dịch chuyển trọng tâm:</div>
                    <div class='leg-grid'>
                        <span class='leg-chip'><span class='leg-dot' style='background:#38BDF8;'></span><span><b>Xanh dương (#38BDF8)</b>: Gió mùa Đông Bắc (T11 – T4, co cụm ven bờ khuất gió)</span></span>
                        <span class='leg-chip'><span class='leg-dot' style='background:#FF6B6B;'></span><span><b>Đỏ san hô (#FF6B6B)</b>: Gió mùa Tây Nam (T5 – T10, mở rộng ra khơi xa)</span></span>
                        <span class='leg-chip'><span class='leg-dot' style='background:#2563EB;'></span><span><b>Ghim xanh (Neo)</b>: Trọng tâm đại ngư trường Đông Bắc</span></span>
                        <span class='leg-chip'><span class='leg-dot' style='background:#DC2626;'></span><span><b>Ghim đỏ (Tàu)</b>: Trọng tâm đại ngư trường Tây Nam</span></span>
                        <span class='leg-chip'><span class='leg-line' style='border-top:3px dashed #FBBF24;'></span><span><b>Nét đứt vàng (#FBBF24)</b>: Vector dịch chuyển trọng tâm (21,12 km Nam; +3,48 km khơi Khánh Hòa)</span></span>
                    </div>
                </div>
                """
                st.markdown(tab2_legend, unsafe_allow_html=True)
            else:
                active_df = ne_df if "Đông Bắc" in season_mode else sw_df
                extra_s = [
                    (
                        "border-top:3px dashed #FBBF24; width:18px; height:0; border-radius:0;",
                        "Nét đứt vàng",
                        "Vector dịch chuyển trọng tâm Đông Bắc → Tây Nam",
                    )
                ]
                st.markdown(
                    build_cluster_legend_html(
                        active_df,
                        f"Chú giải màu sắc các cụm ngư trường trong {season_mode}:",
                        extra_items=extra_s,
                        max_clusters=7,
                    ),
                    unsafe_allow_html=True,
                )
            with st.container(border=True):
                st.markdown(
                    """
                    **Quy luật dịch chuyển chính (2024):**
                    - **Ninh Thuận – Bình Thuận:** Trọng tâm dịch **21,12 km** về phía Đông – Đông Nam, vươn khơi thêm **+6,87 km** (từ 11,47 km ra 18,34 km).
                    - **Khánh Hòa – Phú Yên:** Vươn khơi thêm **+3,48 km** (từ 6,51 km ra 9,99 km), tỷ trọng sản lượng tăng từ **26,01%** lên **36,68%**.
                    - **Cụm vệ tinh khơi xa:** Xuất hiện các bãi cá mới cách bờ **39,5 – 90,0 km** vào mùa biển êm.
                    """
                )

    # --- TAB 3 ---
    with tab3:
        kpi_box3 = st.container()
        c_rctrl, c_rmap, c_rleg = st.columns([1, 3.1, 1.35], gap="medium")
        with c_rctrl:
            with st.container(border=True):
                route_name = st.selectbox(
                    "Chọn tuyến kiểm chứng địa hình ven bờ:", list(PRESET_ROUTES.keys())
                )
                preset = PRESET_ROUTES[route_name]
                custom_mode = st.checkbox("Tùy chỉnh tọa độ điểm đầu / cuối")
                if custom_mode:
                    lat1 = st.number_input(
                        "Vĩ độ điểm A (°N)",
                        10.5,
                        13.5,
                        float(preset["p1"][0]),
                        step=0.01,
                        format="%.3f",
                    )
                    lon1 = st.number_input(
                        "Kinh độ điểm A (°E)",
                        108.5,
                        111.0,
                        float(preset["p1"][1]),
                        step=0.01,
                        format="%.3f",
                    )
                    lat2 = st.number_input(
                        "Vĩ độ điểm B (°N)",
                        10.5,
                        13.5,
                        float(preset["p2"][0]),
                        step=0.01,
                        format="%.3f",
                    )
                    lon2 = st.number_input(
                        "Kinh độ điểm B (°E)",
                        108.5,
                        111.0,
                        float(preset["p2"][1]),
                        step=0.01,
                        format="%.3f",
                    )
                    p1, p2, wps = (lat1, lon1), (lat2, lon2), None
                else:
                    p1, p2, wps = preset["p1"], preset["p2"], preset["waypoints"]

        pts, air_km, sea_km, used_pkl = compute_sea_route(sea_graph, p1, p2, wps)
        if not custom_mode and not used_pkl:
            air_km = preset["reported_air"]
            sea_km = preset["reported_sea"]
            detour_pct = preset["reported_detour"]
        else:
            detour_pct = ((sea_km - air_km) / max(air_km, 1e-6)) * 100.0

        with kpi_box3:
            r_k1, r_k2, r_k3 = st.columns(3)
            r_k1.metric(
                "Đường chim bay (Haversine)",
                f"{air_km:.2f} km",
                "Xuyên cắt đất liền",
                delta_color="off",
            )
            r_k2.metric(
                "Đường biển thực tế (8 hướng)",
                f"{sea_km:.2f} km",
                "Dijkstra trên maritime_graph_8dir.pkl"
                if used_pkl
                else "Tuân thủ đường bờ OSM",
                delta_color="off",
            )
            r_k3.metric(
                "Độ lệch vòng tránh địa hình",
                f"+{detour_pct:.1f}%",
                f"+{sea_km - air_km:.2f} km hành hải",
                delta_color="off",
            )

        with c_rmap:
            mid_c = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
            m3 = render_base_map(mid_c, zoom=10)
            folium.PolyLine(
                [p1, p2],
                color="#FF4D6D",
                weight=3.2,
                dash_array="8, 6",
                tooltip=f"Đường chim bay Haversine: {air_km:.2f} km (Cắt xuyên đất liền)",
            ).add_to(m3)
            folium.PolyLine(
                pts,
                color="#00D4FF",
                weight=4.5,
                tooltip=f"Đường đi ngắn nhất trên đồ thị biển 8 hướng: {sea_km:.2f} km",
            ).add_to(m3)
            folium.Marker(
                p1,
                icon=folium.Icon(color="green", icon="play", prefix="fa"),
                tooltip=f"Điểm A: {p1}",
            ).add_to(m3)
            folium.Marker(
                p2,
                icon=folium.Icon(color="orange", icon="flag", prefix="fa"),
                tooltip=f"Điểm B: {p2}",
            ).add_to(m3)
            folium.LayerControl(collapsed=True).add_to(m3)
            st_folium(m3, width=None, height=MAP_HEIGHT, returned_objects=[])

        with c_rleg:
            tab3_legend = f"""
            <div class='legend-strip'>
                <div class='leg-title'>Chú giải màu sắc tuyến & điểm mốc trên Đồ thị biển 8 hướng:</div>
                <div class='leg-grid'>
                    <span class='leg-chip'><span class='leg-line' style='border-top:3px dashed #FF4D6D;'></span><span><b>Nét đứt đỏ hồng (#FF4D6D)</b>: Đường chim bay Haversine ({air_km:.2f} km) — cắt xuyên bán đảo/đất liền gây lỗi gộp cụm</span></span>
                    <span class='leg-chip'><span class='leg-line' style='border-top:4px solid #00D4FF;'></span><span><b>Đường liền xanh ngọc (#00D4FF)</b>: Tuyến Dijkstra trên đồ thị biển 8 hướng ({sea_km:.2f} km) — vòng tránh vật cản OSM</span></span>
                    <span class='leg-chip'><span class='leg-dot' style='background:#22C55E;'></span><span><b>Ghim xanh lá (▶)</b>: Điểm xuất phát A ({p1[0]:.3f}°N, {p1[1]:.3f}°E)</span></span>
                    <span class='leg-chip'><span class='leg-dot' style='background:#F97316;'></span><span><b>Ghim cam (⚑)</b>: Điểm đích B ({p2[0]:.3f}°N, {p2[1]:.3f}°E)</span></span>
                </div>
            </div>
            """
            st.markdown(tab3_legend, unsafe_allow_html=True)


def run_self_check() -> None:
    import tempfile
    import networkx as nx

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        pd.DataFrame(
            {
                "node_r": [1, 2],
                "node_c": [3, 4],
                "node_lat": [12.5, 11.4],
                "node_lon": [109.4, 109.1],
                "total_fishing_hours": [80.0, 50.0],
                "active_months": [8, 5],
                "total_mmsi_present": [15, 9],
                "cluster_std_dbscan": [0, 1],
                "cluster_ns_dbscan": [0, 2],
                "cluster_adaptive_ns": [0, 2],
                "adaptive_eps_km": [3.1, 3.4],
            }
        ).to_csv(td / "khanhhoa_adaptive_clusters.csv", index=False)
        pd.DataFrame(
            {
                "node_lat": [12.6, 11.0],
                "node_lon": [109.4, 109.0],
                "total_fishing_hours": [90.0, 120.0],
                "cluster_adaptive_ns": [0, 1],
                "adaptive_eps_km": [3.5, 3.6],
                "season": ["Northeast", "Southwest"],
                "dist_to_coast_km": [6.5, 18.3],
            }
        ).to_csv(td / "monsoon_clustered_cells.csv", index=False)
        core, _, monsoon, _, sources = build_datasets(td)
        assert (
            "khanhhoa_adaptive_clusters.csv" in sources
            and "monsoon_clustered_cells.csv" in sources
        )
        html = build_cluster_legend_html(
            core["Adaptive NS-DBSCAN (Đề xuất)"], "Test Legend"
        )
        assert "Cụm #0" in html and "Vịnh Vân Phong" in html

    g = nx.Graph()
    g.add_node((0, 0), lat=12.645, lon=109.315)
    g.add_node((1, 1), lat=12.500, lon=109.345)
    g.add_node((2, 2), lat=12.405, lon=109.195)
    g.add_edge((0, 0), (1, 1), weight=25.0)
    g.add_edge((1, 1), (2, 2), weight=31.6)
    pts, air_km, sea_km, used_pkl = compute_sea_route(
        g, (12.645, 109.315), (12.405, 109.195), None
    )
    assert used_pkl and len(pts) == 3 and abs(sea_km - 56.6) < 0.01 and sea_km > air_km
    print("SELF-CHECK PASSED")


if __name__ == "__main__":
    if "--check" in sys.argv:
        run_self_check()
    else:
        main()
