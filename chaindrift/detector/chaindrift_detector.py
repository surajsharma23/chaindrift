"""
ChainDrift: Concept Drift Detection in Graph-Based Bitcoin Analysis Using Explanation Stability.

Monitors unsupervised shifts in GNN subgraph explanation distributions (EDS)
and temporal explanation alignments (TEA) across streaming blockchain snapshots.
"""
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import torch
from chaindrift.data.temporal_graph import TemporalSnapshot
from chaindrift.explainers.gnn_explainer import BitcoinGNNExplainer, ExplanationResult
from chaindrift.explainers.explanation_cache import TemporalExplanationStore
from chaindrift.metrics.explanation_stability import ExplanationStabilityMetrics
from chaindrift.detector.alert_manager import AlertLevel, DriftAlert, AlertManager


class ChainDriftDetector:
    """
    Main ChainDrift concept drift detector.
    Tracks explanation stability to detect malicious topological evasion and market regime shifts.
    """
    def __init__(
        self,
        model,
        explainer: Optional[BitcoinGNNExplainer] = None,
        sample_size_per_step: int = 15,
        window_size: int = 3,
        alert_manager: Optional[AlertManager] = None
    ):
        self.model = model
        self.explainer = explainer or BitcoinGNNExplainer(model, epochs=25)
        self.sample_size = sample_size_per_step
        self.window_size = window_size
        self.alert_manager = alert_manager or AlertManager()
        self.explanation_store = TemporalExplanationStore()

        self.ref_timesteps: List[int] = []
        self.ref_embeddings: Optional[np.ndarray] = None
        self.ref_feature_masks: Optional[np.ndarray] = None

        self.baseline_mean: float = 0.0
        self.baseline_std: float = 0.0
        self.is_fitted: bool = False

    def fit_reference(self, reference_snapshots: List[TemporalSnapshot], verbose: bool = False):
        """
        Calibrates the baseline explanation distribution on historical reference snapshots.
        """
        if verbose:
            print(f"[ChainDrift] Calibrating reference explanation profile on {len(reference_snapshots)} snapshots...")

        for s in reference_snapshots:
            exps = self.explainer.explain_snapshot(s, sample_size=self.sample_size)
            self.explanation_store.add_timestep_explanations(s.time_step, exps)
            self.ref_timesteps.append(s.time_step)

        self.ref_embeddings = self.explanation_store.get_window_embeddings(self.ref_timesteps)
        self.ref_feature_masks = np.vstack([
            self.explanation_store.get_feature_attribution_matrix(t)
            for t in self.ref_timesteps
        ])

        feat_dim = reference_snapshots[0].num_features

        # Compute internal baseline variance across reference snapshots
        internal_scores = []
        for t in self.ref_timesteps:
            t_embs = self.explanation_store.get_explanation_embeddings(t)
            if t_embs.size > 0:
                drift_dict = ExplanationStabilityMetrics.evaluate_drift(
                    self.ref_embeddings, t_embs, feature_dim=feat_dim
                )
                internal_scores.append(drift_dict["composite_drift_score"])

        self.baseline_mean = float(np.mean(internal_scores)) if internal_scores else 0.1
        self.baseline_std = float(np.std(internal_scores)) if internal_scores else 0.05
        self.is_fitted = True

        if verbose:
            print(f"[ChainDrift] Calibrated: Baseline Mean={self.baseline_mean:.4f}, Std={self.baseline_std:.4f}")

    def update(self, snapshot: TemporalSnapshot) -> DriftAlert:
        """
        Processes a new streaming snapshot:
        1. Generates GNN explanations for key transaction nodes.
        2. Computes Explanation Distribution Shift (EDS) and Temporal Explanation Alignment (TEA).
        3. Generates root-cause attribution diagnostics.
        4. Triggers NORMAL / WARNING / DRIFT_ALARM.
        """
        if not self.is_fitted:
            raise RuntimeError("ChainDriftDetector must be fitted on reference snapshots first.")

        # 1. Compute explanations for the snapshot
        exps = self.explainer.explain_snapshot(snapshot, sample_size=self.sample_size)
        self.explanation_store.add_timestep_explanations(snapshot.time_step, exps)

        # 2. Extract explanation embeddings
        curr_embs = self.explanation_store.get_explanation_embeddings(snapshot.time_step)
        curr_feat_masks = self.explanation_store.get_feature_attribution_matrix(snapshot.time_step)

        if curr_embs.size == 0 or self.ref_embeddings.size == 0:
            return DriftAlert(
                time_step=snapshot.time_step,
                level=AlertLevel.NORMAL,
                score=0.0,
                warning_threshold=self.baseline_mean + 2 * self.baseline_std,
                alarm_threshold=self.baseline_mean + 3 * self.baseline_std,
                detector_name="ChainDrift",
                details={"empty_explanations": True}
            )

        # 3. Evaluate explanation stability metrics
        feat_dim = snapshot.num_features
        drift_metrics = ExplanationStabilityMetrics.evaluate_drift(
            self.ref_embeddings, curr_embs, feature_dim=feat_dim
        )
        score = drift_metrics["composite_drift_score"]

        # 4. Diagnose feature attribution shifts
        feature_shifts: Dict[str, float] = {}
        if curr_feat_masks.size > 0 and self.ref_feature_masks.size > 0:
            mean_ref = self.ref_feature_masks.mean(axis=0)
            mean_curr = curr_feat_masks.mean(axis=0)
            diff = mean_curr - mean_ref
            feature_shifts = {f"Feat_{i}": float(diff[i]) for i in range(len(diff))}

        # 5. Evaluate alert level
        alert = self.alert_manager.evaluate_score(
            time_step=snapshot.time_step,
            score=score,
            baseline_mean=self.baseline_mean,
            baseline_std=self.baseline_std,
            detector_name="ChainDrift_ExplanationStability",
            details=drift_metrics,
            feature_shifts=feature_shifts
        )

        return alert
