"""
Integrated Gradients Explainer for Dynamic Transaction Graphs.

Computes path-integrated gradients across node features and edge adjacency weights
to generate attribution baselines for explanation stability.
"""
from typing import List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph
from chaindrift.explainers.gnn_explainer import ExplanationResult


class IntegratedGradientsGraphExplainer:
    """
    Computes Integrated Gradients attribution for GNN node classification:
    IG_i(x) = (x_i - x'_i) * int_0^1 [grad_f(x' + alpha*(x - x'))]_i d_alpha
    """
    def __init__(
        self,
        model: nn.Module,
        steps: int = 20,
        num_hops: int = 2,
        device: str = "cpu"
    ):
        self.model = model
        self.steps = steps
        self.num_hops = num_hops
        self.device = torch.device(device)

    def explain_node(
        self,
        node_idx: int,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        target_class: Optional[int] = None
    ) -> ExplanationResult:
        self.model.eval()
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)

        subset, sub_edge_index, mapping, _ = k_hop_subgraph(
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

        with torch.no_grad():
            orig_logits = self.model(sub_x, sub_edge_index)
            pred_class = int(orig_logits[center_idx].argmax().item()) if target_class is None else target_class
            confidence = float(F.softmax(orig_logits, dim=-1)[center_idx, pred_class].item())

        # Baseline: zero features and ones edge weights
        baseline_x = torch.zeros_like(sub_x)
        feat_diff = sub_x - baseline_x

        total_feat_grads = torch.zeros_like(sub_x)
        
        # Edge baseline: edge_weight = 1.0
        edge_weight = torch.ones(num_sub_edges, device=self.device, requires_grad=True)
        total_edge_grads = torch.zeros(num_sub_edges, device=self.device)

        # Riemann sum path integral
        for step in range(1, self.steps + 1):
            alpha = float(step) / self.steps
            interp_x = (baseline_x + alpha * feat_diff).clone().detach().requires_grad_(True)
            interp_edge_weight = (alpha * edge_weight).clone().detach().requires_grad_(True)

            logits = self.model(interp_x, sub_edge_index, edge_weight=interp_edge_weight)
            target_score = logits[center_idx, pred_class]

            grad_x, grad_e = torch.autograd.grad(target_score, [interp_x, interp_edge_weight])
            total_feat_grads += grad_x
            if grad_e is not None:
                total_edge_grads += grad_e

        avg_feat_grads = total_feat_grads / self.steps
        feat_attributions = (feat_diff * avg_feat_grads).abs().mean(dim=0)
        # Normalize to [0, 1]
        feat_max = feat_attributions.max()
        if feat_max > 0:
            feat_attributions = feat_attributions / feat_max

        avg_edge_grads = total_edge_grads / self.steps
        edge_attributions = (edge_weight * avg_edge_grads).abs()
        edge_max = edge_attributions.max()
        if edge_max > 0:
            edge_attributions = edge_attributions / edge_max

        top_feat_indices = torch.argsort(feat_attributions, descending=True)[:5].tolist()

        edge_np = sub_edge_index.cpu().numpy()
        mask_np = edge_attributions.detach().cpu().numpy()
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
            edge_mask=edge_attributions.detach().cpu(),
            feature_mask=feat_attributions.detach().cpu(),
            top_feature_indices=top_feat_indices,
            top_edge_tuples=top_edges
        )
