"""
Data Loader and Preprocessor for the Benchmark Elliptic Bitcoin Dataset.

Paper Reference:
Weber et al., 'Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional
Networks for Financial Forensics', KDD Workshop on Anomaly Detection in Finance, 2019.
"""
import os
from typing import Optional, Dict, Tuple
import pandas as pd
import numpy as np
import torch
from chaindrift.data.temporal_graph import TemporalSnapshot, TemporalGraphStream


class EllipticDataLoader:
    """
    Parses and loads the Elliptic Bitcoin dataset into a TemporalGraphStream.
    Supports temporal slicing across all 49 timesteps.
    """
    def __init__(self, data_dir: str = "data/elliptic"):
        self.data_dir = data_dir
        self.features_path = os.path.join(data_dir, "elliptic_txs_features.csv")
        self.edges_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")
        self.classes_path = os.path.join(data_dir, "elliptic_txs_classes.csv")

    def is_available(self) -> bool:
        """Checks whether the raw CSV files are present in the directory."""
        return (
            os.path.exists(self.features_path) and
            os.path.exists(self.edges_path) and
            os.path.exists(self.classes_path)
        )

    def load(self, max_timesteps: Optional[int] = None) -> TemporalGraphStream:
        """
        Loads the dataset into a TemporalGraphStream.
        
        Args:
            max_timesteps: Optional upper bound on the number of timesteps to load.
            
        Returns:
            TemporalGraphStream of loaded snapshots.
        """
        if not self.is_available():
            raise FileNotFoundError(
                f"Elliptic dataset CSV files not found in '{self.data_dir}'.\n"
                f"Expected files: \n"
                f"  - {self.features_path}\n"
                f"  - {self.edges_path}\n"
                f"  - {self.classes_path}\n"
                f"Please download the dataset from Kaggle: "
                f"https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
                f"and place the extracted CSVs in '{self.data_dir}'."
            )

        print(f"[EllipticDataLoader] Loading classes from {self.classes_path}...")
        classes_df = pd.read_csv(self.classes_path)
        # Class mapping: '1' -> 1 (illicit), '2' -> 0 (licit), 'unknown' -> -1
        class_map = {'1': 1, '2': 0, 'unknown': -1, 1: 1, 2: 0}
        classes_df['class'] = classes_df['class'].map(class_map).fillna(-1).astype(int)
        class_dict = dict(zip(classes_df['txId'], classes_df['class']))

        print(f"[EllipticDataLoader] Loading features from {self.features_path}...")
        # features CSV has no header: column 0 = txId, column 1 = time_step, columns 2..167 = features
        features_df = pd.read_csv(self.features_path, header=None)
        features_df.rename(columns={0: 'txId', 1: 'time_step'}, inplace=True)

        print(f"[EllipticDataLoader] Loading edgelist from {self.edges_path}...")
        edges_df = pd.read_csv(self.edges_path)

        # Unique timesteps sorted
        timesteps = sorted(features_df['time_step'].unique())
        if max_timesteps is not None:
            timesteps = timesteps[:max_timesteps]

        snapshots = []
        for t in timesteps:
            t_df = features_df[features_df['time_step'] == t].copy()
            tx_ids = t_df['txId'].values
            id_to_idx = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}

            # Feature matrix
            feat_cols = [c for c in t_df.columns if c not in ('txId', 'time_step')]
            x = torch.tensor(t_df[feat_cols].values, dtype=torch.float32)

            # Labels
            y_vals = [class_dict.get(tx_id, -1) for tx_id in tx_ids]
            y = torch.tensor(y_vals, dtype=torch.long)

            # Filter edges within this timestep
            t_edges = edges_df[
                edges_df['txId1'].isin(id_to_idx) & edges_df['txId2'].isin(id_to_idx)
            ]
            
            src = [id_to_idx[tx] for tx in t_edges['txId1']]
            dst = [id_to_idx[tx] for tx in t_edges['txId2']]
            
            if len(src) > 0:
                edge_index = torch.tensor([src, dst], dtype=torch.long)
            else:
                edge_index = torch.zeros((2, 0), dtype=torch.long)

            snapshot = TemporalSnapshot(
                time_step=int(t),
                x=x,
                edge_index=edge_index,
                y=y,
                node_ids=list(tx_ids)
            )
            snapshots.append(snapshot)

        print(f"[EllipticDataLoader] Successfully parsed {len(snapshots)} temporal graph snapshots.")
        return TemporalGraphStream(snapshots)
