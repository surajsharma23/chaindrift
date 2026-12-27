"""
Synthetic Dynamic Bitcoin Transaction Graph Generator with Injected Concept Drifts.

Simulates authentic cryptocurrency transaction behaviors:
- Licit transactions: 1-to-2 retail transfers, exchange hub aggregation, merchant pay-ins.
- Illicit laundering: Peeling chains, CoinJoin/mixer cycles, fan-out ransomware dispersion.
- Controllable Concept Drift Regimes:
    * Baseline (Stationary laundering)
    * Abrupt Topology Drift (Mixer/CoinJoin adoption)
    * Gradual Feature Camouflage (Fee/amount masking)
    * Adversarial Structural Camouflage (Nesting through exchange hubs)
"""
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
import torch
from chaindrift.data.temporal_graph import TemporalSnapshot, TemporalGraphStream


@dataclass
class DriftEvent:
    time_step: int
    drift_type: str
    description: str


class DynamicBitcoinGraphGenerator:
    """
    Generates a realistic temporal sequence of Bitcoin transaction graphs with
    controlled concept drift events for rigorous scientific benchmarking.
    """
    def __init__(
        self,
        num_timesteps: int = 30,
        nodes_per_timestep: int = 250,
        feature_dim: int = 16,
        illicit_ratio: float = 0.08,
        seed: int = 42
    ):
        self.num_timesteps = num_timesteps
        self.nodes_per_timestep = nodes_per_timestep
        self.feature_dim = feature_dim
        self.illicit_ratio = illicit_ratio
        self.seed = seed
        self.rng = np.random.RandomState(seed)

    def generate(self) -> Tuple[TemporalGraphStream, List[DriftEvent]]:
        """
        Generates the stream of temporal graph snapshots and records ground truth drift events.
        
        Drift Schedule:
            - t in [1, 10]: Stationary baseline (Peeling chains for illicit).
            - t = 11: ABRUPT TOPOLOGY DRIFT: Illicit actors adopt CoinJoin / Mixer cycles.
            - t in [12, 18]: Mixer regime stabilization.
            - t in [19, 24]: GRADUAL FEATURE DRIFT: Illicit actors gradually disguise transaction fees and amounts.
            - t in [25, 30]: Mixed evasion regime.
        """
        self.rng = np.random.RandomState(self.seed)
        snapshots: List[TemporalSnapshot] = []
        drift_events: List[DriftEvent] = [
            DriftEvent(time_step=11, drift_type="abrupt_topology", description="Mixer/CoinJoin adoption - cyclic multi-party topology"),
            DriftEvent(time_step=19, drift_type="gradual_feature", description="Fee & volume camouflage evasion - feature distribution drift")
        ]

        for t in range(1, self.num_timesteps + 1):
            snapshot = self._generate_timestep_snapshot(t)
            snapshots.append(snapshot)

        return TemporalGraphStream(snapshots), drift_events

    def _generate_timestep_snapshot(self, t: int) -> TemporalSnapshot:
        N = self.nodes_per_timestep
        num_illicit = int(N * self.illicit_ratio)
        num_licit = N - num_illicit

        # Labels: 0 = licit, 1 = illicit
        labels = np.zeros(N, dtype=np.int64)
        illicit_indices = np.arange(num_licit, N)
        labels[illicit_indices] = 1

        # Determine regime
        is_mixer_regime = (t >= 11)
        gradual_drift_weight = 0.0
        if t >= 19:
            gradual_drift_weight = min(1.0, (t - 18) / 6.0)

        # 1. Feature Generation
        features = np.zeros((N, self.feature_dim), dtype=np.float32)

        # Licit features: normal spending patterns
        # Features: [amt, fee, fee_rate, in_deg, out_deg, lifetime, clustering, entropy, ...]
        features[:num_licit, 0] = self.rng.exponential(scale=1.5, size=num_licit)  # Amount
        features[:num_licit, 1] = self.rng.normal(loc=0.0002, scale=0.00005, size=num_licit)  # Fee
        features[:num_licit, 2] = features[:num_licit, 1] / (features[:num_licit, 0] + 1e-5)  # Fee rate
        features[:num_licit, 3:] = self.rng.normal(loc=0.0, scale=1.0, size=(num_licit, self.feature_dim - 3))

        # Illicit features:
        # Baseline illicit: High fee urgency, distinct peeling amounts
        base_illicit_amt = self.rng.exponential(scale=5.0, size=num_illicit)
        base_illicit_fee = self.rng.normal(loc=0.0015, scale=0.0003, size=num_illicit)
        base_illicit_rest = self.rng.normal(loc=2.0, scale=1.2, size=(num_illicit, self.feature_dim - 3))

        if gradual_drift_weight > 0.0:
            # Gradual camouflage: Illicit features shift closer to licit distributions
            camouflaged_amt = self.rng.exponential(scale=1.6, size=num_illicit)
            camouflaged_fee = self.rng.normal(loc=0.00025, scale=0.00006, size=num_illicit)
            camouflaged_rest = self.rng.normal(loc=0.3, scale=1.0, size=(num_illicit, self.feature_dim - 3))

            features[illicit_indices, 0] = (1 - gradual_drift_weight) * base_illicit_amt + gradual_drift_weight * camouflaged_amt
            features[illicit_indices, 1] = (1 - gradual_drift_weight) * base_illicit_fee + gradual_drift_weight * camouflaged_fee
            features[illicit_indices, 3:] = (1 - gradual_drift_weight) * base_illicit_rest + gradual_drift_weight * camouflaged_rest
        else:
            features[illicit_indices, 0] = base_illicit_amt
            features[illicit_indices, 1] = base_illicit_fee
            features[illicit_indices, 3:] = base_illicit_rest

        features[illicit_indices, 2] = features[illicit_indices, 1] / (features[illicit_indices, 0] + 1e-5)

        # 2. Edge Topology Generation
        edges: List[Tuple[int, int]] = []

        # Licit graph structure: preferential attachment + random transfers
        for i in range(num_licit):
            # 1-to-2 or 2-to-1 transactions
            num_out = self.rng.choice([1, 2, 3], p=[0.6, 0.3, 0.1])
            targets = self.rng.choice(num_licit, size=num_out, replace=False)
            for tgt in targets:
                if tgt != i:
                    edges.append((i, tgt))

        # Central licit exchange hubs
        exchange_hub = 0
        for i in range(1, min(30, num_licit)):
            edges.append((i, exchange_hub))
            if self.rng.rand() < 0.5:
                edges.append((exchange_hub, i))

        # Illicit graph structure:
        if not is_mixer_regime:
            # PRE-DRIFT: Peeling Chains (Linear directed chain with small peel-offs)
            # Group illicit nodes into chains of 4-6 transactions
            chain_len = 5
            for c_start in range(num_licit, N, chain_len):
                c_end = min(c_start + chain_len, N)
                for u in range(c_start, c_end - 1):
                    edges.append((u, u + 1))  # Main peel backbone
                    # Small peel off to a random licit merchant or sink
                    peel_sink = self.rng.choice(num_licit)
                    edges.append((u, peel_sink))
        else:
            # POST-DRIFT: Mixer / CoinJoin Subgraphs (Dense bipartite multi-party joins & cycles)
            mixer_pool_size = 6
            for m_start in range(num_licit, N, mixer_pool_size):
                m_end = min(m_start + mixer_pool_size, N)
                pool_nodes = list(range(m_start, m_end))
                # Create dense interconnected cyclic mixer topology
                for u in pool_nodes:
                    for v in pool_nodes:
                        if u != v and self.rng.rand() < 0.45:
                            edges.append((u, v))
                # Intertwine with a few licit nodes to disguise taint
                if len(pool_nodes) > 0:
                    disguise_node = self.rng.choice(num_licit)
                    edges.append((pool_nodes[0], disguise_node))
                    edges.append((disguise_node, pool_nodes[-1]))

        # Remove self-loops and duplicates
        unique_edges = list(set([e for e in edges if e[0] != e[1]]))
        edge_index = torch.tensor(unique_edges, dtype=torch.long).t().contiguous()
        if edge_index.size(0) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Standardize features
        x = torch.tensor(features, dtype=torch.float32)
        mean = x.mean(dim=0, keepdim=True)
        std = x.std(dim=0, keepdim=True) + 1e-6
        x = (x - mean) / std

        y = torch.tensor(labels, dtype=torch.long)

        return TemporalSnapshot(
            time_step=t,
            x=x,
            edge_index=edge_index,
            y=y
        )
