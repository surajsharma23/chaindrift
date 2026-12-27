"""
Graph Structural and Topological Metrics for Baseline Drift Comparison.
"""
from typing import Dict, Any, Tuple
import numpy as np
import networkx as nx
from scipy.stats import wasserstein_distance
from chaindrift.data.temporal_graph import TemporalSnapshot


def compute_graph_topology_stats(snapshot: TemporalSnapshot) -> Dict[str, float]:
    """
    Computes key topological and structural summary statistics for a snapshot.
    """
    g = snapshot.to_networkx()
    num_nodes = g.number_of_nodes()
    num_edges = g.number_of_edges()

    if num_nodes == 0 or num_edges == 0:
        return {
            "density": 0.0,
            "mean_in_degree": 0.0,
            "var_in_degree": 0.0,
            "mean_out_degree": 0.0,
            "var_out_degree": 0.0,
            "reciprocity": 0.0,
            "clustering": 0.0
        }

    in_degrees = np.array([d for _, d in g.in_degree()], dtype=np.float32)
    out_degrees = np.array([d for _, d in g.out_degree()], dtype=np.float32)

    density = float(num_edges / (num_nodes * (num_nodes - 1) + 1e-8))
    reciprocity = float(nx.reciprocity(g)) if num_edges > 0 else 0.0
    
    # Fast clustering approximation or undirected conversion
    try:
        clustering = float(nx.average_clustering(g.to_undirected()))
    except Exception:
        clustering = 0.0

    return {
        "density": density,
        "mean_in_degree": float(np.mean(in_degrees)),
        "var_in_degree": float(np.var(in_degrees)),
        "mean_out_degree": float(np.mean(out_degrees)),
        "var_out_degree": float(np.var(out_degrees)),
        "reciprocity": reciprocity,
        "clustering": clustering
    }


def compute_topology_distance(stats_ref: Dict[str, float], stats_curr: Dict[str, float]) -> float:
    """
    Computes normalized Euclidean divergence between two topological summary profiles.
    """
    keys = ["density", "mean_in_degree", "var_in_degree", "mean_out_degree", "var_out_degree", "reciprocity", "clustering"]
    diffs = []
    for k in keys:
        v1 = stats_ref.get(k, 0.0)
        v2 = stats_curr.get(k, 0.0)
        norm = max(abs(v1), abs(v2), 1e-4)
        diffs.append(((v1 - v2) / norm) ** 2)
    return float(np.sqrt(np.mean(diffs)))
