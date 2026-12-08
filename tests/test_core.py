import sys
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adaptive_ns_dbscan import compute_maritime_neighbor_lists, fit_adaptive_ns_dbscan
from maritime_graph import haversine_km


def test_haversine_km():
    assert abs(haversine_km(12.25, 109.20, 12.25, 109.20)) < 1e-9
    assert 111.0 < haversine_km(12.0, 109.0, 13.0, 109.0) < 111.4


def test_adaptive_ns_dbscan_separates_islands_and_filters_noise():
    G = nx.Graph()
    cluster_a = [(0, 0, 12.00, 109.00), (0, 1, 12.00, 109.01), (1, 0, 12.01, 109.00), (1, 1, 12.01, 109.01)]
    cluster_b = [(0, 5, 12.00, 109.05), (0, 6, 12.00, 109.06), (1, 5, 12.01, 109.05), (1, 6, 12.01, 109.06)]
    noise = [(5, 5, 12.10, 109.10)]
    nodes = cluster_a + cluster_b + noise

    for r, c, lat, lon in nodes:
        G.add_node((r, c), lat=lat, lon=lon)
    for grp in (cluster_a, cluster_b):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                G.add_edge((grp[i][0], grp[i][1]), (grp[j][0], grp[j][1]),
                           weight=haversine_km(grp[i][2], grp[i][3], grp[j][2], grp[j][3]))
    G.add_edge((0, 1), (0, 5), weight=10.0)
    G.add_edge((1, 6), (5, 5), weight=11.0)

    df = pd.DataFrame(nodes, columns=["node_r", "node_c", "node_lat", "node_lon"])
    nbrs = compute_maritime_neighbor_lists(G, df, max_search_km=12.0)
    labels, _ = fit_adaptive_ns_dbscan(
        nbrs, np.array([200.0] * 8 + [10.0]),
        k_nearest=3, eps_min=1.5, eps_max=8.5, scale_alpha=1.1, min_samples=4, min_cluster_hours=500.0,
    )
    assert len(set(labels[labels != -1])) == 2
    assert labels[-1] == -1
