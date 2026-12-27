"""
Graph Neural Network Backbones for Bitcoin Anomaly Detection and Forensics.

Includes:
- FocalLoss for heavy class imbalance (illicit vs licit)
- BitcoinGCN (Graph Convolutional Network)
- BitcoinGAT (Graph Attention Network)
- BitcoinGraphSAGE (Inductive Sample and Aggregate)
"""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss to counter extreme illicit/licit class imbalance in Bitcoin transaction networks.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets.data.view(-1))
            focal_loss = at * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class BaseBitcoinGNN(nn.Module):
    """Abstract base class providing embedding retrieval and probability prediction."""
    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError

    def predict_proba(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index, edge_weight=edge_weight)
            return F.softmax(logits, dim=-1)


class BitcoinGCN(BaseBitcoinGNN):
    """
    2-Layer Graph Convolutional Network with LayerNorm and Dropout.
    """
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(x, edge_index, edge_weight=edge_weight)
        h = self.ln1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, edge_weight=edge_weight)
        h = self.ln2(h)
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.get_embeddings(x, edge_index, edge_weight=edge_weight)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.classifier(h)
        return logits


class BitcoinGAT(BaseBitcoinGNN):
    """
    Multi-Head Graph Attention Network for dynamic cryptocurrency flow prioritization.
    """
    def __init__(self, in_channels: int, hidden_channels: int = 32, heads: int = 4, out_channels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.ln1 = nn.LayerNorm(hidden_channels * heads)
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=dropout)
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.ln1(h)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.ln2(h)
        h = F.elu(h)
        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.get_embeddings(x, edge_index, edge_weight=edge_weight)
        logits = self.classifier(h)
        return logits


class BitcoinGraphSAGE(BaseBitcoinGNN):
    """
    GraphSAGE (Sample and Aggregate) for inductive transaction classification.
    """
    def __init__(self, in_channels: int, hidden_channels: int = 64, out_channels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.ln2 = nn.LayerNorm(hidden_channels)
        self.classifier = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def get_embeddings(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.ln1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.ln2(h)
        h = F.relu(h)
        return h

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.get_embeddings(x, edge_index, edge_weight=edge_weight)
        h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.classifier(h)
        return logits
