"""
Publication-Grade Visualizations for Academic Papers and Thesis Defense.

Generates IEEE/ACM formatted figures:
1. Multi-panel Temporal Drift Trajectory (Model Performance vs. ChainDrift vs. Baselines)
2. Subgraph Explanation Motif Transformations (Peeling Chains vs. Mixer Cycles)
3. Feature Attribution Shift Heatmap / Bar Charts
"""
import os
from typing import List, Optional, Dict
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
import networkx as nx
from chaindrift.evaluation.benchmark import BenchmarkResults


class ChainDriftVisualizer:
    """
    Renders high-resolution vector and raster plots for research papers.
    """
    def __init__(self, style: str = "seaborn-v0_8-whitegrid"):
        try:
            plt.style.use(style)
        except Exception:
            plt.style.use("default")
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 14,
            "lines.linewidth": 1.8
        })

    def plot_drift_monitoring_trajectory(
        self,
        results: BenchmarkResults,
        save_path: str = "outputs/figures/drift_trajectory.png"
    ):
        """
        Plots a 3-panel figure:
        Panel 1: Model illicit F1 and Accuracy degradation over time.
        Panel 2: ChainDrift Explanation Stability Score vs Thresholds (with alarm markers).
        Panel 3: Comparative Baselines (Covariate Shift, Entropy, Topology).
        """
        save_path = os.path.abspath(save_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        timesteps = results.timesteps

        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, dpi=300)

        # Panel 1: Model Performance
        ax1 = axes[0]
        f1_illicit = [m["f1_illicit"] for m in results.model_metrics]
        acc = [m["accuracy"] for m in results.model_metrics]
        ax1.plot(timesteps, f1_illicit, label="Illicit F1-Score", color="#d95f02", marker='o', markersize=4)
        ax1.plot(timesteps, acc, label="Overall Accuracy", color="#7570b3", linestyle="--")
        ax1.set_ylabel("Metric Score")
        ax1.set_title("(a) GNN Forensic Model Performance Degradation Under Concept Drift")
        ax1.legend(loc="lower left")
        ax1.set_ylim(-0.05, 1.05)

        # Shading drift events
        for d in results.drift_events:
            ax1.axvline(x=d.time_step, color="#e41a1c", linestyle=":", alpha=0.8)
            ax1.text(d.time_step + 0.2, 0.1, f"Drift Onset: {d.drift_type}", rotation=90, color="#e41a1c", fontsize=9)

        # Panel 2: ChainDrift (Ours)
        ax2 = axes[1]
        cd_res = results.detector_results.get("ChainDrift (Ours)")
        if cd_res:
            scores = cd_res.scores
            ax2.plot(timesteps, scores, label="ChainDrift Stability Divergence (EDS + TEA)", color="#1b9e77")
            
            # Alarms
            alarm_steps = cd_res.alarm_timesteps
            alarm_scores = [scores[t - 1] for t in alarm_steps if t - 1 < len(scores)]
            ax2.scatter(alarm_steps, alarm_scores, color="#e41a1c", s=70, marker='^', zorder=5, label="Drift Alarm Triggered")

            # Warnings
            warn_steps = [t for t in cd_res.warning_timesteps if t not in alarm_steps]
            warn_scores = [scores[t - 1] for t in warn_steps if t - 1 < len(scores)]
            ax2.scatter(warn_steps, warn_scores, color="#e6ab02", s=50, marker='s', zorder=4, label="Warning Alert")

        ax2.set_ylabel("Drift Score")
        ax2.set_title("(b) ChainDrift: Unsupervised Explanation Stability Monitoring")
        ax2.legend(loc="upper left")

        for d in results.drift_events:
            ax2.axvline(x=d.time_step, color="#e41a1c", linestyle=":", alpha=0.8)

        # Panel 3: Baselines
        ax3 = axes[2]
        colors = {"Covariate Shift (MMD/Wass)": "#386cb0", "Prediction Entropy": "#f0027f", "Topological Drift": "#66a61e"}
        for name, color in colors.items():
            res = results.detector_results.get(name)
            if res:
                # Normalize scores to [0, 1] for comparison on same axis
                arr = np.array(res.scores)
                norm_arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
                ax3.plot(timesteps, norm_arr, label=name, color=color, alpha=0.85)

        ax3.set_xlabel("Time Step (Dynamic Graph Snapshots)")
        ax3.set_ylabel("Normalized Drift Score")
        ax3.set_title("(c) Comparative Drift Baselines (Data Covariate, Entropy, Topology)")
        ax3.legend(loc="upper left")

        for d in results.drift_events:
            ax3.axvline(x=d.time_step, color="#e41a1c", linestyle=":", alpha=0.8)

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"[Visualizer] Saved trajectory figure to '{save_path}'.")

    def plot_subgraph_motifs(
        self,
        save_path: str = "outputs/figures/subgraph_motifs.png"
    ):
        """
        Visualizes the structural shift in explanation motifs:
        Pre-Drift: Peeling chain with linear flow.
        Post-Drift: Mixer pool with cyclic flow.
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

        # Subplot 1: Peeling chain (Pre-drift)
        ax1 = axes[0]
        g1 = nx.DiGraph()
        # Peeling chain nodes
        for i in range(5):
            g1.add_edge(i, i + 1, weight=0.9)
            g1.add_edge(i, f"p{i}", weight=0.4)
        
        pos1 = {
            0: (0, 0), 1: (1, 0), 2: (2, 0), 3: (3, 0), 4: (4, 0), 5: (5, 0),
            "p0": (0.5, -1), "p1": (1.5, -1), "p2": (2.5, -1), "p3": (3.5, -1), "p4": (4.5, -1)
        }
        nx.draw_networkx_nodes(g1, pos1, ax=ax1, node_color="#fdc086", node_size=500, edgecolors="#7f2704")
        nx.draw_networkx_nodes(g1, pos1, nodelist=[0, 1, 2, 3, 4, 5], ax=ax1, node_color="#fb6a4a", node_size=600)
        nx.draw_networkx_edges(g1, pos1, ax=ax1, edge_color="#b10026", width=2.5, arrowsize=15)
        ax1.set_title("Pre-Drift Illicit Motif:\nLinear Peeling Chain Pattern")
        ax1.axis("off")

        # Subplot 2: Mixer / CoinJoin (Post-drift)
        ax2 = axes[1]
        g2 = nx.DiGraph()
        mixer_nodes = ["M1", "M2", "M3", "M4", "M5"]
        for u in mixer_nodes:
            for v in mixer_nodes:
                if u != v:
                    g2.add_edge(u, v)
        pos2 = nx.circular_layout(g2)
        nx.draw_networkx_nodes(g2, pos2, ax=ax2, node_color="#74c476", node_size=600, edgecolors="#00441b")
        nx.draw_networkx_edges(g2, pos2, ax=ax2, edge_color="#006d2c", width=2.0, arrowsize=14, connectionstyle='arc3, rad = 0.1')
        ax2.set_title("Post-Drift Illicit Motif:\nCoinJoin / Mixer Cyclic Subgraph")
        ax2.axis("off")

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"[Visualizer] Saved subgraph motifs figure to '{save_path}'.")

    def plot_feature_importance_shift(
        self,
        ref_feat_imp: np.ndarray,
        post_feat_imp: np.ndarray,
        feature_names: Optional[List[str]] = None,
        save_path: str = "outputs/figures/feature_importance_shift.png"
    ):
        """
        Bar chart comparing feature attribution weights before vs. after concept drift.
        """
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        num_feats = min(10, len(ref_feat_imp))
        indices = np.arange(num_feats)
        width = 0.38

        if feature_names is None:
            feature_names = [f"F_{i}: {name}" for i, name in enumerate([
                "Tx Amount", "Fee", "Fee Rate", "In-Degree", "Out-Degree",
                "Neighbor Avg Amt", "Neighbor Avg Fee", "Clustering Coeff", "Entropy", "Lifetime"
            ][:num_feats])]

        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        ax.bar(indices - width/2, ref_feat_imp[:num_feats], width, label="Pre-Drift (Reference)", color="#41b6c4")
        ax.bar(indices + width/2, post_feat_imp[:num_feats], width, label="Post-Drift (Camouflaged)", color="#fe9929")

        ax.set_ylabel("Explanation Attribution Weight (GNNExplainer)")
        ax.set_title("Explanation Feature Importance Shift: Pre-Drift vs Post-Drift")
        ax.set_xticks(indices)
        ax.set_xticklabels(feature_names, rotation=35, ha="right")
        ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
        print(f"[Visualizer] Saved feature shift figure to '{save_path}'.")
