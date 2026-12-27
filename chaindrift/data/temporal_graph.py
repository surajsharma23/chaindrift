"""
Temporal Graph Data Structures for Dynamic Bitcoin Transaction Analytics.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import torch
import networkx as nx
from torch_geometric.data import Data


@dataclass
class TemporalSnapshot:
    """
    Encapsulates a single temporal slice (e.g. 1 hour or 2-week window) of the Bitcoin transaction graph.
    
    Attributes:
        time_step: Integer index of the time window (e.g., 1 to 49 in Elliptic).
        x: Node feature matrix of shape [N, D] (transaction amounts, fee rates, in/out degree, etc.).
        edge_index: Graph connectivity in PyG COO format of shape [2, E].
        edge_attr: Edge feature matrix of shape [E, F] (optional: transfer amount, delay).
        y: Node labels of shape [N] where 0 = Licit, 1 = Illicit, -1 = Unlabeled/Unknown.
        node_ids: Optional list or array of original transaction IDs.
    """
    time_step: int
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: Optional[torch.Tensor] = None
    y: Optional[torch.Tensor] = None
    node_ids: Optional[List[Any]] = None

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1)

    @property
    def num_features(self) -> int:
        return self.x.size(1)

    @property
    def labeled_mask(self) -> torch.Tensor:
        if self.y is None:
            return torch.zeros(self.num_nodes, dtype=torch.bool)
        return self.y >= 0

    @property
    def num_illicit(self) -> int:
        if self.y is None:
            return 0
        return int((self.y == 1).sum().item())

    @property
    def num_licit(self) -> int:
        if self.y is None:
            return 0
        return int((self.y == 0).sum().item())

    def to_pyg_data(self) -> Data:
        """Converts the snapshot to a PyG Data object."""
        return Data(
            x=self.x,
            edge_index=self.edge_index,
            edge_attr=self.edge_attr,
            y=self.y,
            time_step=self.time_step
        )

    def to_networkx(self) -> nx.DiGraph:
        """Converts the snapshot to a directed NetworkX graph."""
        g = nx.DiGraph()
        num_nodes = self.num_nodes
        for i in range(num_nodes):
            label = int(self.y[i].item()) if self.y is not None else -1
            g.add_node(i, label=label, features=self.x[i].numpy())
            
        edge_np = self.edge_index.cpu().numpy()
        for i in range(self.num_edges):
            u, v = edge_np[0, i], edge_np[1, i]
            g.add_edge(u, v)
        return g

    def get_ego_subgraph(self, center_node: int, hops: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extracts the k-hop ego subgraph around a target node.
        
        Returns:
            subgraph_nodes: Indices of nodes in the subgraph.
            subgraph_edge_index: Remapped edge indices within the subgraph.
            edge_mask: Boolean mask indicating edges of the original graph belonging to the subgraph.
        """
        from torch_geometric.utils import k_hop_subgraph
        subset, sub_edge_index, mapping, edge_mask = k_hop_subgraph(
            node_idx=center_node,
            num_hops=hops,
            edge_index=self.edge_index,
            relabel_nodes=True,
            num_nodes=self.num_nodes
        )
        return subset, sub_edge_index, edge_mask


class TemporalGraphStream:
    """
    Manages an ordered sequence of TemporalSnapshots over time.
    Provides window slicing, stats tracking, and temporal batching.
    """
    def __init__(self, snapshots: List[TemporalSnapshot]):
        self.snapshots = sorted(snapshots, key=lambda s: s.time_step)

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, idx: int) -> TemporalSnapshot:
        return self.snapshots[idx]

    def __iter__(self):
        return iter(self.snapshots)

    def get_time_steps(self) -> List[int]:
        return [s.time_step for s in self.snapshots]

    def slice_window(self, start_idx: int, window_size: int) -> List[TemporalSnapshot]:
        """Returns a contiguous sliding window of snapshots."""
        return self.snapshots[start_idx : start_idx + window_size]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Returns aggregate statistics across all snapshots."""
        total_nodes = sum(s.num_nodes for s in self.snapshots)
        total_edges = sum(s.num_edges for s in self.snapshots)
        total_illicit = sum(s.num_illicit for s in self.snapshots)
        total_licit = sum(s.num_licit for s in self.snapshots)
        return {
            "num_snapshots": len(self.snapshots),
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "total_illicit": total_illicit,
            "total_licit": total_licit,
            "illicit_ratio": (total_illicit / (total_illicit + total_licit + 1e-8)),
            "feature_dim": self.snapshots[0].num_features if self.snapshots else 0
        }
