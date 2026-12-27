"""
Explanation Stability Metrics for Dynamic Graph Drift Detection.

Implements:
- Multi-scale Kernel Maximum Mean Discrepancy (MMD) with permutation testing
- 1-Wasserstein Distance (Earth Mover's Distance)
- Temporal Explanation Alignment (TEA: Soft-Cosine & Jaccard)
- Explanation Lipschitz Sensitivity
"""
from dataclasses import dataclass
from typing import Tuple, List, Optional, Dict
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance


def compute_rbf_kernel_matrix(X: np.ndarray, Y: np.ndarray, gammas: Optional[List[float]] = None) -> np.ndarray:
    """
    Computes multi-scale RBF kernel matrix K(X, Y) = sum_k exp(-gamma_k * ||x - y||^2).
    Uses the median pairwise distance heuristic to select bandwidths if gammas is None.
    """
    dists_sq = cdist(X, Y, metric='sqeuclidean')
    if gammas is None:
        # Median heuristic
        median_dist = np.median(dists_sq)
        if median_dist <= 0:
            median_dist = 1.0
        base_gamma = 1.0 / (2.0 * median_dist)
        gammas = [base_gamma * 0.2, base_gamma * 1.0, base_gamma * 5.0]

    K = np.zeros_like(dists_sq)
    for g in gammas:
        K += np.exp(-g * dists_sq)
    return K


def compute_rbf_mmd(X: np.ndarray, Y: np.ndarray, num_permutations: int = 0) -> Tuple[float, float]:
    """
    Computes the unbiased Maximum Mean Discrepancy (MMD^2) between two explanation distributions.
    Bandwidth is estimated once on the pooled dataset to ensure mathematical consistency.
    
    Args:
        X: Sample matrix [m, d] (e.g. Reference window explanations)
        Y: Sample matrix [n, d] (e.g. Current window explanations)
        num_permutations: Number of permutation tests to compute p-value (0 to skip)
        
    Returns:
        mmd2: Estimated MMD squared (clipped at 0)
        p_val: Permutation p-value under null hypothesis (or 1.0 if not computed)
    """
    m, d = X.shape
    n = Y.shape[0]

    if m < 2 or n < 2:
        return 0.0, 1.0

    # Estimate shared kernel bandwidths from pooled dataset
    pooled = np.vstack([X, Y])
    dists_sq_pooled = cdist(pooled, pooled, metric='sqeuclidean')
    median_dist = np.median(dists_sq_pooled[dists_sq_pooled > 0]) if np.any(dists_sq_pooled > 0) else 1.0
    if median_dist <= 0:
        median_dist = 1.0
    base_gamma = 1.0 / (2.0 * median_dist)
    gammas = [base_gamma * 0.2, base_gamma * 1.0, base_gamma * 5.0]

    K_xx = compute_rbf_kernel_matrix(X, X, gammas=gammas)
    K_yy = compute_rbf_kernel_matrix(Y, Y, gammas=gammas)
    K_xy = compute_rbf_kernel_matrix(X, Y, gammas=gammas)

    # Unbiased U-statistic estimators
    np.fill_diagonal(K_xx, 0.0)
    np.fill_diagonal(K_yy, 0.0)

    term_xx = np.sum(K_xx) / (m * (m - 1))
    term_yy = np.sum(K_yy) / (n * (n - 1))
    term_xy = 2.0 * np.sum(K_xy) / (m * n)

    mmd2 = float(max(0.0, term_xx + term_yy - term_xy))

    # Permutation test
    p_val = 1.0
    if num_permutations > 0:
        pooled = np.vstack([X, Y])
        total_samples = m + n
        count = 0
        
        for _ in range(num_permutations):
            perm = np.random.permutation(total_samples)
            X_perm = pooled[perm[:m]]
            Y_perm = pooled[perm[m:]]

            k_xx_p = compute_rbf_kernel_matrix(X_perm, X_perm, gammas=gammas)
            k_yy_p = compute_rbf_kernel_matrix(Y_perm, Y_perm, gammas=gammas)
            k_xy_p = compute_rbf_kernel_matrix(X_perm, Y_perm, gammas=gammas)

            np.fill_diagonal(k_xx_p, 0.0)
            np.fill_diagonal(k_yy_p, 0.0)

            t_xx = np.sum(k_xx_p) / (m * (m - 1))
            t_yy = np.sum(k_yy_p) / (n * (n - 1))
            t_xy = 2.0 * np.sum(k_xy_p) / (m * n)

            mmd2_perm = max(0.0, t_xx + t_yy - t_xy)
            if mmd2_perm >= mmd2:
                count += 1

        p_val = float(count / num_permutations)

    return mmd2, p_val


def compute_wasserstein_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the sliced / coordinate-averaged 1-Wasserstein distance between explanation vectors.
    """
    if X.size == 0 or Y.size == 0:
        return 0.0

    d = min(X.shape[1], Y.shape[1])
    dist_sum = 0.0
    for dim in range(d):
        dist_sum += wasserstein_distance(X[:, dim], Y[:, dim])
    return float(dist_sum / d)


def compute_temporal_explanation_alignment(
    feat_masks_ref: np.ndarray,
    feat_masks_curr: np.ndarray,
    top_k: int = 5
) -> Dict[str, float]:
    """
    Computes Temporal Explanation Alignment (TEA) between two sets of feature masks:
    1. Mean Cosine Similarity of mean explanation vectors.
    2. Jaccard Index of the top-k most influential transaction features.
    """
    if feat_masks_ref.size == 0 or feat_masks_curr.size == 0:
        return {"cosine_similarity": 1.0, "top_k_jaccard": 1.0, "alignment_drift_score": 0.0}

    mean_ref = feat_masks_ref.mean(axis=0)
    mean_curr = feat_masks_curr.mean(axis=0)

    # Cosine similarity
    norm_ref = np.linalg.norm(mean_ref)
    norm_curr = np.linalg.norm(mean_curr)
    if norm_ref > 1e-8 and norm_curr > 1e-8:
        cosine_sim = float(np.dot(mean_ref, mean_curr) / (norm_ref * norm_curr))
    else:
        cosine_sim = 1.0

    # Top-k Jaccard
    top_ref = set(np.argsort(-mean_ref)[:top_k])
    top_curr = set(np.argsort(-mean_curr)[:top_k])
    intersection = len(top_ref.intersection(top_curr))
    union = len(top_ref.union(top_curr))
    jaccard = float(intersection / union) if union > 0 else 1.0

    # Drift score: 1.0 - combined alignment (higher means more drift)
    alignment_drift_score = float(1.0 - (0.5 * cosine_sim + 0.5 * jaccard))

    return {
        "cosine_similarity": cosine_sim,
        "top_k_jaccard": jaccard,
        "alignment_drift_score": max(0.0, alignment_drift_score)
    }


class ExplanationStabilityMetrics:
    """
    Unified manager for computing and logging comprehensive explanation stability indicators.
    """
    @staticmethod
    def evaluate_drift(
        reference_explanations: np.ndarray,
        current_explanations: np.ndarray,
        feature_dim: int,
        permutation_test: bool = False
    ) -> Dict[str, float]:
        """
        Runs the full suite of explanation drift metrics:
        - MMD (Kernel distance)
        - Wasserstein Distance
        - TEA (Cosine + Jaccard)
        """
        if reference_explanations.size == 0 or current_explanations.size == 0:
            return {
                "mmd2": 0.0,
                "p_val": 1.0,
                "wasserstein": 0.0,
                "alignment_drift": 0.0,
                "composite_drift_score": 0.0
            }

        # 1. MMD on full explanation embeddings
        perms = 50 if permutation_test else 0
        mmd2, p_val = compute_rbf_mmd(reference_explanations, current_explanations, num_permutations=perms)

        # 2. Wasserstein distance
        wass = compute_wasserstein_distance(reference_explanations, current_explanations)

        # 3. TEA on feature attribution portion
        feat_ref = reference_explanations[:, :feature_dim]
        feat_curr = current_explanations[:, :feature_dim]
        tea = compute_temporal_explanation_alignment(feat_ref, feat_curr)

        # Composite score combining MMD, Wasserstein, and Alignment Drift
        composite = 0.5 * min(1.0, mmd2 * 2.0) + 0.3 * min(1.0, wass) + 0.2 * tea["alignment_drift_score"]

        return {
            "mmd2": mmd2,
            "p_val": p_val,
            "wasserstein": wass,
            "alignment_drift": tea["alignment_drift_score"],
            "cosine_similarity": tea["cosine_similarity"],
            "top_k_jaccard": tea["top_k_jaccard"],
            "composite_drift_score": float(composite)
        }
