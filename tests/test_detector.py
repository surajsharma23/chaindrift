"""
Unit tests for ChainDrift detector and baselines.
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import unittest
import torch
from chaindrift.data.synthetic_generator import DynamicBitcoinGraphGenerator
from chaindrift.models.gnn_backbones import BitcoinGCN
from chaindrift.explainers.gnn_explainer import BitcoinGNNExplainer
from chaindrift.detector.alert_manager import AlertLevel, AlertManager
from chaindrift.detector.chaindrift_detector import ChainDriftDetector
from chaindrift.detector.baselines import (
    CovariateShiftDetector,
    PredictionEntropyDetector,
    TopologicalDriftDetector
)


def test_alert_manager():
    am = AlertManager(warning_sigma=2.0, alarm_sigma=3.0)
    # mean = 10, std = 2 -> warning at 14, alarm at 16
    a_norm = am.evaluate_score(1, score=11.0, baseline_mean=10.0, baseline_std=2.0, detector_name="Test")
    assert a_norm.level == AlertLevel.NORMAL

    a_warn = am.evaluate_score(2, score=14.5, baseline_mean=10.0, baseline_std=2.0, detector_name="Test")
    assert a_warn.level == AlertLevel.WARNING

    a_alarm = am.evaluate_score(3, score=17.0, baseline_mean=10.0, baseline_std=2.0, detector_name="Test")
    assert a_alarm.level == AlertLevel.DRIFT_ALARM


def test_chaindrift_and_baselines():
    torch.manual_seed(42)
    generator = DynamicBitcoinGraphGenerator(
        num_timesteps=6,
        nodes_per_timestep=50,
        feature_dim=6,
        seed=42
    )
    stream, _ = generator.generate()

    model = BitcoinGCN(in_channels=6, hidden_channels=12, out_channels=2)
    explainer = BitcoinGNNExplainer(model, epochs=10, num_hops=1)

    # 1. Test ChainDrift
    detector = ChainDriftDetector(model, explainer=explainer, sample_size_per_step=5)
    detector.fit_reference([stream[0], stream[1]])
    alert = detector.update(stream[2])
    assert alert.detector_name.startswith("ChainDrift")
    assert isinstance(alert.level, AlertLevel)

    # 2. Test Covariate Shift
    cov_det = CovariateShiftDetector()
    cov_det.fit_reference([stream[0], stream[1]])
    cov_alert = cov_det.update(stream[2])
    assert cov_alert.detector_name == "CovariateShift_Wasserstein"

    # 3. Test Entropy Detector
    ent_det = PredictionEntropyDetector(model)
    ent_det.fit_reference([stream[0], stream[1]])
    ent_alert = ent_det.update(stream[2])
    assert ent_alert.detector_name == "Prediction_Entropy"

    # 4. Test Topological Drift
    topo_det = TopologicalDriftDetector()
    topo_det.fit_reference([stream[0], stream[1]])
    topo_alert = topo_det.update(stream[2])
    assert topo_alert.detector_name == "Topological_Drift"


if __name__ == "__main__":
    test_alert_manager()
    test_chaindrift_and_baselines()
    print("All detector tests passed successfully!")
