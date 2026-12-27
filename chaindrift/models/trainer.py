"""
Temporal GNN Trainer and Evaluator for Dynamic Bitcoin Graphs.
"""
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
from chaindrift.data.temporal_graph import TemporalSnapshot, TemporalGraphStream
from chaindrift.models.gnn_backbones import BaseBitcoinGNN, FocalLoss


class TemporalGNNTrainer:
    """
    Manages offline training on historical data and dynamic online evaluation
    across temporal graph snapshots.
    """
    def __init__(
        self,
        model: BaseBitcoinGNN,
        lr: float = 0.005,
        weight_decay: float = 1e-4,
        focal_loss_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
        device: str = "cpu"
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.lr = lr
        self.weight_decay = weight_decay

        # Loss function with imbalance handling
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = FocalLoss(alpha=class_weights, gamma=focal_loss_gamma)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

    def train_on_snapshots(
        self,
        snapshots: List[TemporalSnapshot],
        epochs: int = 40,
        verbose: bool = False
    ) -> List[float]:
        """
        Trains the GNN model across a sequence of training snapshots (e.g., initial baseline period).
        """
        self.model.train()
        loss_history = []

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            num_valid = 0

            for snap in snapshots:
                mask = snap.labeled_mask
                if not mask.any():
                    continue

                x = snap.x.to(self.device)
                edge_index = snap.edge_index.to(self.device)
                y = snap.y[mask].to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(x, edge_index)
                loss = self.criterion(logits[mask], y)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                num_valid += 1

            avg_loss = epoch_loss / max(num_valid, 1)
            loss_history.append(avg_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs):
                print(f"[Epoch {epoch:03d}/{epochs:03d}] Loss: {avg_loss:.4f}")

        return loss_history

    def evaluate_snapshot(self, snapshot: TemporalSnapshot) -> Dict[str, float]:
        """
        Evaluates model performance on a single snapshot without updating weights.
        Returns accuracy, macro F1, illicit class F1, precision, recall, and ROC-AUC.
        """
        self.model.eval()
        mask = snapshot.labeled_mask
        if not mask.any():
            return {"error": 1.0, "f1_illicit": 0.0, "f1_macro": 0.0}

        x = snapshot.x.to(self.device)
        edge_index = snapshot.edge_index.to(self.device)
        y_true = snapshot.y[mask].cpu().numpy()

        with torch.no_grad():
            logits = self.model(x, edge_index)[mask]
            probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            y_pred = torch.argmax(logits, dim=-1).cpu().numpy()

        acc = float((y_pred == y_true).mean())
        error_rate = 1.0 - acc

        # Zero-division safe metrics
        f1_macro = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
        f1_illicit = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
        prec_illicit = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
        rec_illicit = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))

        # ROC-AUC if both classes present
        if len(np.unique(y_true)) > 1:
            try:
                roc_auc = float(roc_auc_score(y_true, probs))
                pr_auc = float(average_precision_score(y_true, probs))
            except Exception:
                roc_auc = 0.5
                pr_auc = 0.0
        else:
            roc_auc = 0.5
            pr_auc = 0.0

        return {
            "time_step": snapshot.time_step,
            "accuracy": acc,
            "error_rate": error_rate,
            "f1_macro": f1_macro,
            "f1_illicit": f1_illicit,
            "precision_illicit": prec_illicit,
            "recall_illicit": rec_illicit,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        }

    def evaluate_stream(self, stream: TemporalGraphStream) -> List[Dict[str, float]]:
        """Evaluates across all snapshots in the stream."""
        return [self.evaluate_snapshot(snap) for snap in stream]
