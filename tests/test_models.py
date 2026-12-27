"""
Unit tests for GNN backbones and trainer.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import torch
from chaindrift.data.synthetic_generator import DynamicBitcoinGraphGenerator
from chaindrift.models.gnn_backbones import BitcoinGCN, BitcoinGAT, BitcoinGraphSAGE
from chaindrift.models.trainer import TemporalGNNTrainer


def test_models_forward():
    x = torch.randn(50, 10)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

    # Test GCN
    gcn = BitcoinGCN(in_channels=10, hidden_channels=16, out_channels=2)
    logits_gcn = gcn(x, edge_index)
    assert logits_gcn.shape == (50, 2)
    emb_gcn = gcn.get_embeddings(x, edge_index)
    assert emb_gcn.shape == (50, 16)

    # Test GAT
    gat = BitcoinGAT(in_channels=10, hidden_channels=8, heads=2, out_channels=2)
    logits_gat = gat(x, edge_index)
    assert logits_gat.shape == (50, 2)

    # Test GraphSAGE
    sage = BitcoinGraphSAGE(in_channels=10, hidden_channels=16, out_channels=2)
    logits_sage = sage(x, edge_index)
    assert logits_sage.shape == (50, 2)


def test_trainer_pipeline():
    generator = DynamicBitcoinGraphGenerator(
        num_timesteps=4,
        nodes_per_timestep=60,
        feature_dim=8,
        seed=42
    )
    stream, _ = generator.generate()

    model = BitcoinGCN(in_channels=8, hidden_channels=16, out_channels=2)
    trainer = TemporalGNNTrainer(model, lr=0.01)

    # Train on first 2 snapshots
    losses = trainer.train_on_snapshots([stream[0], stream[1]], epochs=5)
    assert len(losses) == 5

    # Evaluate snapshot
    metrics = trainer.evaluate_snapshot(stream[2])
    assert "accuracy" in metrics
    assert "f1_illicit" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


if __name__ == "__main__":
    test_models_forward()
    test_trainer_pipeline()
    print("All model tests passed successfully!")
