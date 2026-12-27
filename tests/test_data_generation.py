"""
Unit tests for data generation and temporal graph structures.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import torch
from chaindrift.data.temporal_graph import TemporalSnapshot, TemporalGraphStream
from chaindrift.data.synthetic_generator import DynamicBitcoinGraphGenerator


def test_synthetic_generator():
    generator = DynamicBitcoinGraphGenerator(
        num_timesteps=15,
        nodes_per_timestep=100,
        feature_dim=12,
        illicit_ratio=0.1,
        seed=123
    )
    stream, drift_events = generator.generate()

    assert len(stream) == 15
    assert len(drift_events) == 2

    # Check snapshot integrity
    s1 = stream[0]
    assert s1.num_nodes == 100
    assert s1.num_features == 12
    assert s1.edge_index.size(0) == 2
    assert s1.y is not None
    assert s1.num_illicit > 0
    assert s1.num_licit > 0
    assert (s1.num_illicit + s1.num_licit) == 100

    # Test PyG conversion
    pyg_data = s1.to_pyg_data()
    assert pyg_data.x.shape == (100, 12)
    assert pyg_data.edge_index.shape[0] == 2

    # Test NetworkX conversion
    nx_g = s1.to_networkx()
    assert nx_g.number_of_nodes() == 100


def test_ego_subgraph():
    generator = DynamicBitcoinGraphGenerator(
        num_timesteps=5,
        nodes_per_timestep=80,
        feature_dim=8,
        seed=42
    )
    stream, _ = generator.generate()
    s0 = stream[0]
    
    subset, sub_edge_index, edge_mask = s0.get_ego_subgraph(center_node=10, hops=2)
    assert len(subset) >= 1
    assert 10 in subset
    assert sub_edge_index.size(0) == 2
