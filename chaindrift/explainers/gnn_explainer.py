"""
Bitcoin GNNExplainer: Subgraph Motifs and Feature Attribution for Cryptocurrency Forensics.

Reference:
Ying et al., 'GNNExplainer: Generating Explanations for Graph Neural Networks', NeurIPS 2019.
"""
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph


@dataclass
class ExplanationResult:
    """
    Container for the explanation of a single transaction node prediction.
    """
    target_node: int
    predicted_class: int
    confidence: float
    subgraph_nodes: torch.Tensor
    sub_edge_index: torch.Tensor
    edge_mask: torch.Tensor  # Float in [0, 1] for each edge in sub_edge_index
    feature_mask: torch.Tensor  # Float in [0, 1] for each node feature
    top_feature_indices: List[int]
    top_edge_tuples: List[Tuple[int, int, float]]
    fidelity_plus: float = 0.0  # Accuracy drop when explanation is removed
    fidelity_minus: float = 0.0  # Accuracy retained when only explanation is kept

    def get_summary_vector(self) -> np.ndarray:
        """
        Produces a fixed-length summary vector combining feature attributions
        and structural attribution statistics for temporal drift tracking.
        """
        feat_imp = self.feature_mask.detach().cpu().numpy()
        edge_imp = self.edge_mask.detach().cpu().numpy()
        
        edge_stats = np.array([
            float(edge_imp.mean()) if len(edge_imp) > 0 else 0.0,
            float(edge_imp.std()) if len(edge_imp) > 0 else 0.0,
            float(edge_imp.max()) if len(edge_imp) > 0 else 0.0,
            float((edge_imp > 0.5).sum()) if len(edge_imp) > 0 else 0.0
        ], dtype=np.float32)
        
        return np.concatenate([feat_imp, edge_stats])


class BitcoinGNNExplainer:
    """
    Learns compact subgraph structure (motifs) and node feature attributions
    that maximize mutual information with the GNN model's predictions.
    """
    def __init__(
        self,
        model: nn.Module,
        epochs: int = 80,
        lr: float = 0.02,
        num_hops: int = 2,
        loss_coef_edge_size: float = 0.005,
        loss_coef_edge_ent: float = 0.1,
        loss_coef_node_feat_size: float = 0.005,
        loss_coef_node_feat_ent: float = 0.1,
        device: str = "cpu"
    ):
        self.model = model
        self.epochs = epochs
        self.lr = lr
        self.num_hops = num_hops
        self.loss_coef_edge_size = loss_coef_edge_size
        self.loss_coef_edge_ent = loss_coef_edge_ent
        self.loss_coef_node_feat_size = loss_coef_node_feat_size
        self.loss_coef_node_feat_ent = loss_coef_node_feat_ent
        self.device = torch.device(device)

    def _entropy(self, mask: torch.Tensor) -> torch.Tensor:
        mask = torch.clamp(mask, 1e-6, 1.0 - 1e-6)
        return -torch.mean(mask * torch.log(mask) + (1.0 - mask) * torch.log(1.0 - mask))

    def explain_node(
        self,
        node_idx: int,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_class: Optional[int] = None
    ) -> ExplanationResult:
        """
        Generates an explanation for a single transaction node.
        """
        self.model.eval()
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        # 1. Extract k-hop computation subgraph around node_idx
        subset, sub_edge_index, mapping, edge_mask_bool = k_hop_subgraph(
            node_idx=node_idx,
            num_hops=self.num_hops,
            edge_index=edge_index,
            relabel_nodes=True,
            num_nodes=x.size(0)
        )
        
        sub_x = x[subset]
        center_idx = mapping.item()
        num_sub_edges = sub_edge_index.size(1)
        num_features = x.size(1)

        # Baseline prediction
        with torch.no_grad():
            orig_logits = self.model(sub_x, sub_edge_index)
            orig_probs = F.softmax(orig_logits, dim=-1)
            pred_class = int(orig_probs[center_idx].argmax().item()) if target_class is None else target_class
            confidence = float(orig_probs[center_idx, pred_class].item())

        if num_sub_edges == 0:
            # Degenerate isolated node
            dummy_edge_mask = torch.empty(0, device=self.device)
            dummy_feat_mask = torch.ones(num_features, device=self.device)
            return ExplanationResult(
                target_node=node_idx,
                predicted_class=pred_class,
                confidence=confidence,
                subgraph_nodes=subset,
                sub_edge_index=sub_edge_index,
                edge_mask=dummy_edge_mask,
                feature_mask=dummy_feat_mask,
                top_feature_indices=list(range(min(5, num_features))),
                top_edge_tuples=[],
                fidelity_plus=0.0,
                fidelity_minus=1.0
            )

        # 2. Learnable masks initialization
        # Initialize near 0.5 (logit 0.0)
        edge_mask_param = nn.Parameter(torch.randn(num_sub_edges, device=self.device) * 0.1)
        feat_mask_param = nn.Parameter(torch.randn(num_features, device=self.device) * 0.1)

        optimizer = torch.optim.Adam([edge_mask_param, feat_mask_param], lr=self.lr)

        # 3. Optimization Loop
        for epoch in range(self.epochs):
            optimizer.zero_grad()

            edge_mask = torch.sigmoid(edge_mask_param)
            feat_mask = torch.sigmoid(feat_mask_param)

            # Apply masks
            masked_x = sub_x * feat_mask.unsqueeze(0)
            
            # Forward pass with edge weights
            logits = self.model(masked_x, sub_edge_index, edge_weight=edge_mask)
            log_probs = F.log_softmax(logits[center_idx:center_idx+1], dim=-1)

            # Mutual information loss: maximize log P(Y = pred_class)
            loss_pred = -log_probs[0, pred_class]

            # Sparsity and entropy regularizers
            loss_edge_size = self.loss_coef_edge_size * edge_mask.mean()
            loss_edge_ent = self.loss_coef_edge_ent * self._entropy(edge_mask)
            loss_feat_size = self.loss_coef_node_feat_size * feat_mask.mean()
            loss_feat_ent = self.loss_coef_node_feat_ent * self._entropy(feat_mask)

            loss = loss_pred + loss_edge_size + loss_edge_ent + loss_feat_size + loss_feat_ent
            loss.backward()
            optimizer.step()

        # Final masks
        with torch.no_grad():
            final_edge_mask = torch.sigmoid(edge_mask_param).cpu()
            final_feat_mask = torch.sigmoid(feat_mask_param).cpu()

            # Compute Fidelity+ (drop when top explanation edges are masked out)
            top_edge_thresh = torch.quantile(final_edge_mask, 0.75) if len(final_edge_mask) > 4 else 0.5
            inv_edge_mask = (final_edge_mask < top_edge_thresh).float().to(self.device)
            pruned_logits = self.model(sub_x, sub_edge_index, edge_weight=inv_edge_mask)
            pruned_prob = F.softmax(pruned_logits, dim=-1)[center_idx, pred_class].item()
            fidelity_plus = max(0.0, confidence - pruned_prob)

            # Compute Fidelity- (prob retained with ONLY explanation edges)
            only_exp_mask = (final_edge_mask >= top_edge_thresh).float().to(self.device)
            only_exp_logits = self.model(sub_x, sub_edge_index, edge_weight=only_exp_mask)
            fidelity_minus = F.softmax(only_exp_logits, dim=-1)[center_idx, pred_class].item()

        # Extract top feature indices
        top_feat_indices = torch.argsort(final_feat_mask, descending=True)[:5].tolist()

        # Extract top edges
        edge_np = sub_edge_index.cpu().numpy()
        mask_np = final_edge_mask.numpy()
        top_edge_order = np.argsort(-mask_np)
        top_edges = [
            (int(subset[edge_np[0, idx]].item()), int(subset[edge_np[1, idx]].item()), float(mask_np[idx]))
            for idx in top_edge_order[:min(10, len(top_edge_order))]
        ]

        return ExplanationResult(
            target_node=node_idx,
            predicted_class=pred_class,
            confidence=confidence,
            subgraph_nodes=subset.cpu(),
            sub_edge_index=sub_edge_index.cpu(),
            edge_mask=final_edge_mask,
            feature_mask=final_feat_mask,
            top_feature_indices=top_feat_indices,
            top_edge_tuples=top_edges,
            fidelity_plus=float(fidelity_plus),
            fidelity_minus=float(fidelity_minus)
        )

    def explain_snapshot(
        self,
        snapshot,
        sample_size: int = 15,
        target_class: int = 1
    ) -> List[ExplanationResult]:
        """
        Explains a representative sample of nodes (default: predicted/actual illicit nodes)
        in a given temporal snapshot.
        """
        self.model.eval()
        x = snapshot.x.to(self.device)
        edge_index = snapshot.edge_index.to(self.device)

        with torch.no_grad():
            preds = self.model(x, edge_index).argmax(dim=-1).cpu()

        # Prioritize illicit transactions (actual or predicted)
        candidate_nodes = []
        if snapshot.y is not None:
            illicit_mask = (snapshot.y == target_class)
            candidate_nodes = torch.nonzero(illicit_mask).squeeze(-1).tolist()

        if len(candidate_nodes) < sample_size:
            pred_illicit = torch.nonzero(preds == target_class).squeeze(-1).tolist()
            candidate_nodes = list(set(candidate_nodes + pred_illicit))

        if len(candidate_nodes) == 0:
            # Fallback to random sample
            candidate_nodes = list(range(min(sample_size, snapshot.num_nodes)))

        # Sample up to sample_size nodes
        if len(candidate_nodes) > sample_size:
            rng = np.random.RandomState(42)
            selected_nodes = rng.choice(candidate_nodes, size=sample_size, replace=False).tolist()
        else:
            selected_nodes = candidate_nodes

        explanations = []
        for node in selected_nodes:
            exp = self.explain_node(node, x, edge_index, target_class=target_class)
            explanations.append(exp)

        return explanations
