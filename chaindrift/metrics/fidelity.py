"""
Fidelity Metrics for Graph Neural Network Explanations.
"""
from typing import List, Dict
import numpy as np
from chaindrift.explainers.gnn_explainer import ExplanationResult


def compute_average_fidelity(explanations: List[ExplanationResult]) -> Dict[str, float]:
    """
    Computes average Fidelity+ (sufficiency/necessity drop) and Fidelity- (retention)
    across a batch of explanation results.
    """
    if not explanations:
        return {"avg_fidelity_plus": 0.0, "avg_fidelity_minus": 0.0, "sparsity": 0.0}

    f_plus = [exp.fidelity_plus for exp in explanations]
    f_minus = [exp.fidelity_minus for exp in explanations]
    
    sparsities = []
    for exp in explanations:
        if len(exp.edge_mask) > 0:
            sparsities.append(float((exp.edge_mask < 0.5).float().mean()))
        else:
            sparsities.append(1.0)

    return {
        "avg_fidelity_plus": float(np.mean(f_plus)),
        "avg_fidelity_minus": float(np.mean(f_minus)),
        "avg_sparsity": float(np.mean(sparsities))
    }
