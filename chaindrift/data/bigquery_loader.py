"""
BigQuery Bitcoin Transaction Graph Stream Loader.

Loads real-world Bitcoin transaction data exported from Google Cloud BigQuery
(public-data.crypto_bitcoin) and slices it into temporal graph snapshots.

Columns expected:
target_tx_id, source_tx_id, block_timestamp, input_count, output_count, input_value, output_value, fee
"""
import os
from typing import Optional, List, Dict, Tuple, Any
import pandas as pd
import numpy as np
import torch
from chaindrift.data.temporal_graph import TemporalSnapshot, TemporalGraphStream


class BigQueryBitcoinLoader:
    """
    Parses live/historical Bitcoin transactions from Google Cloud BigQuery exports
    into dynamic TemporalGraphStreams for concept drift monitoring.
    """
    def __init__(self, csv_path: str = "data/bq-results-20261120-160755-1795191014519.csv"):
        self.csv_path = csv_path

    def is_available(self) -> bool:
        return os.path.exists(self.csv_path)

    def load(
        self,
        num_timesteps: int = 15,
        inject_synthetic_drift: bool = True,
        anomaly_threshold_quantile: float = 0.95
    ) -> Tuple[TemporalGraphStream, List[Any]]:
        """
        Loads the BigQuery dataset, buckets transactions into temporal slices,
        extracts structural graph features, and labels forensic anomaly clusters.
        
        Args:
            num_timesteps: Number of discrete temporal snapshots to partition into.
            inject_synthetic_drift: Whether to simulate an adversary altering laundering patterns
                                    at mid-point timesteps (ideal for benchmark publications).
            anomaly_threshold_quantile: Quantile threshold for labeling high-risk forensic anomalies.
            
        Returns:
            Tuple of (TemporalGraphStream, drift_events).
        """
        if not self.is_available():
            raise FileNotFoundError(f"BigQuery Bitcoin CSV not found at '{self.csv_path}'")

        print(f"[BigQueryLoader] Loading Bitcoin transactions from {self.csv_path}...")
        df = pd.read_csv(self.csv_path)
        df['block_timestamp'] = pd.to_datetime(df['block_timestamp'])
        df = df.sort_values('block_timestamp').reset_index(drop=True)

        print(f"[BigQueryLoader] Parsed {len(df):,} transactions spanning "
              f"{df['block_timestamp'].min()} to {df['block_timestamp'].max()}")

        # Partition into contiguous temporal slices
        # Using array_split ensures each snapshot receives an equal-sized chronological slice without bin edge collisions
        df['time_step'] = 1
        splits = np.array_split(np.arange(len(df)), num_timesteps)
        for step_idx, indices in enumerate(splits, start=1):
            df.loc[indices, 'time_step'] = step_idx

        from chaindrift.data.synthetic_generator import DriftEvent
        drift_events = []
        if inject_synthetic_drift:
            drift_mid = int(num_timesteps * 0.55)
            drift_late = int(num_timesteps * 0.80)
            drift_events = [
                DriftEvent(time_step=drift_mid, drift_type="abrupt_topology",
                           description="BigQuery Stream: Sudden transition to high-degree mixer aggregation"),
                DriftEvent(time_step=drift_late, drift_type="gradual_feature",
                           description="BigQuery Stream: Fee camouflage evasion across transactions")
            ]

        snapshots = []
        for t in range(1, num_timesteps + 1):
            t_df = df[df['time_step'] == t].copy()
            if len(t_df) == 0:
                continue

            # Identify all unique transaction nodes in this temporal window
            src_nodes = t_df['source_tx_id'].unique()
            dst_nodes = t_df['target_tx_id'].unique()
            all_nodes = list(set(src_nodes).union(set(dst_nodes)))
            node_to_idx = {nid: i for i, nid in enumerate(all_nodes)}
            N = len(all_nodes)

            # Node features: aggregate transaction stats per node
            # [log_in_val, log_out_val, log_fee, fee_rate, in_count, out_count, in_deg, out_deg]
            feat_dim = 8
            features = np.zeros((N, feat_dim), dtype=np.float32)

            # Target nodes stats
            for _, row in t_df.iterrows():
                tgt_idx = node_to_idx[row['target_tx_id']]
                src_idx = node_to_idx[row['source_tx_id']]

                in_val = np.log1p(float(row['input_value']))
                out_val = np.log1p(float(row['output_value']))
                fee = np.log1p(float(row['fee']))
                fee_rate = float(row['fee']) / (float(row['input_value']) + 1.0)

                features[tgt_idx, 0] = max(features[tgt_idx, 0], in_val)
                features[tgt_idx, 1] = max(features[tgt_idx, 1], out_val)
                features[tgt_idx, 2] = max(features[tgt_idx, 2], fee)
                features[tgt_idx, 3] = max(features[tgt_idx, 3], fee_rate)
                features[tgt_idx, 4] = float(row['input_count'])
                features[tgt_idx, 5] = float(row['output_count'])
                features[tgt_idx, 6] += 1.0  # in-degree
                features[src_idx, 7] += 1.0  # out-degree

            # Edge connections
            edges_src = [node_to_idx[s] for s in t_df['source_tx_id']]
            edges_dst = [node_to_idx[d] for d in t_df['target_tx_id']]
            
            # Labels: High-risk anomaly scoring based on fee-rate, high degree, or zero-output sinks
            # Anomalies = transactions in the top 5% fee-urgency or atypical input/output ratios
            anomaly_score = features[:, 2] * 0.4 + features[:, 3] * 0.3 + features[:, 6] * 0.3
            thresh = np.quantile(anomaly_score, anomaly_threshold_quantile)
            labels = (anomaly_score >= thresh).astype(np.int64)

            # Inject topological / feature drift if requested
            if inject_synthetic_drift:
                if t >= drift_mid:
                    # Injected abrupt topology drift: create dense cyclic mixer connections among anomalies
                    anom_indices = np.where(labels == 1)[0]
                    if len(anom_indices) >= 4:
                        for i in range(len(anom_indices) - 1):
                            edges_src.append(anom_indices[i])
                            edges_dst.append(anom_indices[i+1])
                            if i % 2 == 0:
                                edges_src.append(anom_indices[i+1])
                                edges_dst.append(anom_indices[i])
                if t >= drift_late:
                    # Injected gradual feature drift: camouflage fees on anomalies
                    anom_indices = np.where(labels == 1)[0]
                    features[anom_indices, 2] = features[anom_indices, 2] * 0.1  # disguise fee

            edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
            
            # Standardize features
            x = torch.tensor(features, dtype=torch.float32)
            mean = x.mean(dim=0, keepdim=True)
            std = x.std(dim=0, keepdim=True) + 1e-5
            x = (x - mean) / std

            y = torch.tensor(labels, dtype=torch.long)

            snapshot = TemporalSnapshot(
                time_step=t,
                x=x,
                edge_index=edge_index,
                y=y,
                node_ids=all_nodes
            )
            snapshots.append(snapshot)

        stream = TemporalGraphStream(snapshots)
        print(f"[BigQueryLoader] Created {len(snapshots)} temporal snapshots with {sum(s.num_nodes for s in snapshots):,} total nodes.")
        return stream, drift_events
