"""
Temporal Explanation Cache and Store for ChainDrift Monitoring.
"""
from typing import Dict, List, Optional
import numpy as np
import torch
from chaindrift.explainers.gnn_explainer import ExplanationResult


class TemporalExplanationStore:
    """
    Stores, indexes, and retrieves GNN explanations across consecutive time steps.
    Facilitates windowed explanation matrix extraction for drift detection.
    """
    def __init__(self):
        self._cache: Dict[int, List[ExplanationResult]] = {}

    def add_timestep_explanations(self, time_step: int, explanations: List[ExplanationResult]):
        """Caches explanations for a specific time step."""
        self._cache[time_step] = explanations

    def get_timestep_explanations(self, time_step: int) -> List[ExplanationResult]:
        """Retrieves explanations for a specific time step."""
        return self._cache.get(time_step, [])

    def get_feature_attribution_matrix(self, time_step: int) -> np.ndarray:
        """
        Returns an [N_exp, D] matrix of feature importance masks for the time step.
        """
        explanations = self.get_timestep_explanations(time_step)
        if not explanations:
            return np.empty((0, 0))
        return np.stack([exp.feature_mask.numpy() for exp in explanations])

    def get_explanation_embeddings(self, time_step: int) -> np.ndarray:
        """
        Returns an [N_exp, D + 4] matrix of combined structural & feature explanation embeddings.
        """
        explanations = self.get_timestep_explanations(time_step)
        if not explanations:
            return np.empty((0, 0))
        return np.stack([exp.get_summary_vector() for exp in explanations])

    def get_window_embeddings(self, timesteps: List[int]) -> np.ndarray:
        """
        Aggregates explanation embeddings across a window of timesteps.
        """
        all_vecs = []
        for t in timesteps:
            embs = self.get_explanation_embeddings(t)
            if embs.size > 0:
                all_vecs.append(embs)
        if not all_vecs:
            return np.empty((0, 0))
        return np.vstack(all_vecs)

    def clear(self):
        self._cache.clear()
