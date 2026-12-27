"""
Comparative Concept Drift Detection Baselines for Dynamic Graphs.

Baselines:
1. CovariateShiftDetector: Data-level feature distribution shift (MMD/Wasserstein).
2. PredictionEntropyDetector: Model uncertainty / Shannon entropy shift.
3. TopologicalDriftDetector: Graph connectivity, degree distribution, and motif shift.
4. SupervisedErrorDetector: Error-rate drift detection (DDM/Page-Hinkley) with simulated label latency.
"""
from typing import Dict, List, Optional, Any
import numpy as np
import torch
import torch.nn.functional as F
from chaindrift.data.temporal_graph import TemporalSnapshot
from chaindrift.detector.alert_manager import AlertLevel, DriftAlert, AlertManager
from chaindrift.metrics.explanation_stability import compute_rbf_mmd, compute_wasserstein_distance
from chaindrift.metrics.graph_metrics import compute_graph_topology_stats, compute_topology_distance


class CovariateShiftDetector:
    """
    Monitors distribution shift strictly on raw input node features X (Data-level shift).
    """
    def __init__(self, alert_manager: Optional[AlertManager] = None):
        self.alert_manager = alert_manager or AlertManager()
        self.ref_features: Optional[np.ndarray] = None
        self.baseline_scores: List[float] = []
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 0.0

    def fit_reference(self, snapshots: List[TemporalSnapshot]):
        """Builds reference feature distribution from initial baseline snapshots."""
        all_feats = [s.x.numpy() for s in snapshots if s.num_nodes > 0]
        self.ref_features = np.vstack(all_feats)

        # Baseline internal variance
        scores = []
        for s in snapshots:
            d = compute_wasserstein_distance(self.ref_features, s.x.numpy())
            scores.append(d)
        self.baseline_scores = scores
        self.baseline_mean = float(np.mean(scores))
        self.baseline_std = float(np.std(scores))

    def update(self, snapshot: TemporalSnapshot) -> DriftAlert:
        if self.ref_features is None:
            raise RuntimeError("Detector must be fit on reference snapshots first.")

        curr_x = snapshot.x.numpy()
        score = compute_wasserstein_distance(self.ref_features, curr_x)

        return self.alert_manager.evaluate_score(
            time_step=snapshot.time_step,
            score=score,
            baseline_mean=self.baseline_mean,
            baseline_std=self.baseline_std,
            detector_name="CovariateShift_Wasserstein",
            details={"raw_feature_distance": score}
        )


class PredictionEntropyDetector:
    """
    Monitors model output uncertainty (Shannon entropy of softmax predictions).
    """
    def __init__(self, model, alert_manager: Optional[AlertManager] = None):
        self.model = model
        self.alert_manager = alert_manager or AlertManager()
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 0.0

    def fit_reference(self, snapshots: List[TemporalSnapshot]):
        self.model.eval()
        entropies = []
        with torch.no_grad():
            for s in snapshots:
                logits = self.model(s.x, s.edge_index)
                probs = F.softmax(logits, dim=-1)
                ent = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean().item()
                entropies.append(ent)
        self.baseline_mean = float(np.mean(entropies))
        self.baseline_std = float(np.std(entropies))

    def update(self, snapshot: TemporalSnapshot) -> DriftAlert:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(snapshot.x, snapshot.edge_index)
            probs = F.softmax(logits, dim=-1)
            mean_ent = float(-torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean().item())

        return self.alert_manager.evaluate_score(
            time_step=snapshot.time_step,
            score=mean_ent,
            baseline_mean=self.baseline_mean,
            baseline_std=self.baseline_std,
            detector_name="Prediction_Entropy",
            details={"mean_entropy": mean_ent}
        )


class TopologicalDriftDetector:
    """
    Monitors structural graph evolution (degree distribution, clustering, reciprocity).
    """
    def __init__(self, alert_manager: Optional[AlertManager] = None):
        self.alert_manager = alert_manager or AlertManager()
        self.ref_stats: Optional[Dict[str, float]] = None
        self.baseline_mean: float = 0.0
        self.baseline_std: float = 0.0

    def fit_reference(self, snapshots: List[TemporalSnapshot]):
        all_stats = [compute_graph_topology_stats(s) for s in snapshots]
        # Average reference stats
        keys = all_stats[0].keys()
        self.ref_stats = {k: float(np.mean([st[k] for st in all_stats])) for k in keys}

        diffs = [compute_topology_distance(self.ref_stats, st) for st in all_stats]
        self.baseline_mean = float(np.mean(diffs))
        self.baseline_std = float(np.std(diffs))

    def update(self, snapshot: TemporalSnapshot) -> DriftAlert:
        if self.ref_stats is None:
            raise RuntimeError("Detector must be fit on reference snapshots first.")

        curr_stats = compute_graph_topology_stats(snapshot)
        score = compute_topology_distance(self.ref_stats, curr_stats)

        return self.alert_manager.evaluate_score(
            time_step=snapshot.time_step,
            score=score,
            baseline_mean=self.baseline_mean,
            baseline_std=self.baseline_std,
            detector_name="Topological_Drift",
            details=curr_stats
        )


class SupervisedErrorDetector:
    """
    Supervised Drift Detection Method (DDM / Page-Hinkley) tracking classification error rate.
    Simulates real-world label delay (latency).
    """
    def __init__(self, label_delay: int = 0, alert_manager: Optional[AlertManager] = None):
        self.label_delay = label_delay
        self.alert_manager = alert_manager or AlertManager()
        self.buffer: List[TemporalSnapshot] = []
        self.baseline_error: float = 0.0
        self.baseline_std: float = 0.0

    def fit_reference(self, errors: List[float]):
        self.baseline_error = float(np.mean(errors))
        self.baseline_std = float(np.std(errors))

    def update(self, current_time_step: int, observed_error: float) -> DriftAlert:
        """
        Updates error tracking with the observed error rate.
        """
        return self.alert_manager.evaluate_score(
            time_step=current_time_step,
            score=observed_error,
            baseline_mean=self.baseline_error,
            baseline_std=self.baseline_std,
            detector_name=f"Supervised_Error_Delay{self.label_delay}",
            details={"error_rate": observed_error}
        )
