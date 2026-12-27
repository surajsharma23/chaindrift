"""
Unit tests for explainers and explanation stability metrics.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import numpy as np
import torch
from chaindrift.models.gnn_backbones import BitcoinGCN
from chaindrift.explainers.gnn_explainer import BitcoinGNNExplainer
from chaindrift.explainers.gradient_explainer import IntegratedGradientsGraphExplainer
from chaindrift.metrics.explanation_stability import (
    compute_rbf_mmd,
    compute_wasserstein_distance,
    compute_temporal_explanation_alignment,
    ExplanationStabilityMetrics
)


def test_gnn_explainer():
    torch.manual_seed(42)
    model = BitcoinGCN(in_channels=8, hidden_channels=16, out_channels=2)
    explainer = BitcoinGNNExplainer(model, epochs=15, num_hops=2)

    x = torch.randn(20, 8)
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=torch.long)

    exp = explainer.explain_node(node_idx=2, x=x, edge_index=edge_index)
    assert exp.target_node == 2
    assert exp.feature_mask.shape == (8,)
    assert exp.edge_mask.shape[0] == exp.sub_edge_index.shape[1]
    assert 0.0 <= exp.edge_mask.min() and exp.edge_mask.max() <= 1.0

    summary_vec = exp.get_summary_vector()
    assert summary_vec.shape == (8 + 4,)


def test_integrated_gradients():
    model = BitcoinGCN(in_channels=6, hidden_channels=12, out_channels=2)
    ig_explainer = IntegratedGradientsGraphExplainer(model, steps=5)

    x = torch.randn(15, 6)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)

    exp = ig_explainer.explain_node(node_idx=1, x=x, edge_index=edge_index)
    assert exp.target_node == 1
    assert exp.feature_mask.shape == (6,)


def test_stability_metrics():
    rng = np.random.RandomState(42)
    X = rng.normal(loc=0.0, scale=1.0, size=(20, 10))
    Y_similar = rng.normal(loc=0.05, scale=1.0, size=(20, 10))
    Y_drifted = rng.normal(loc=3.0, scale=1.0, size=(20, 10))

    mmd_low, _ = compute_rbf_mmd(X, Y_similar)
    mmd_high, _ = compute_rbf_mmd(X, Y_drifted)
    assert mmd_high > mmd_low

    wass_low = compute_wasserstein_distance(X, Y_similar)
    wass_high = compute_wasserstein_distance(X, Y_drifted)
    assert wass_high > wass_low

    tea = compute_temporal_explanation_alignment(X, Y_drifted)
    assert "alignment_drift_score" in tea
    assert tea["alignment_drift_score"] >= 0.0


if __name__ == "__main__":
    test_gnn_explainer()
    test_integrated_gradients()
    test_stability_metrics()
    print("All explainer & stability metric tests passed successfully!")
