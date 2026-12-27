"""
Generates high-resolution academic diagram PNGs:
1. Figure 3.1: Architecture Diagram (architecture_diagram.png)
2. Figure 3.2: System Flow Diagram (system_flow_diagram.png)
3. Figure 3.3: Use Case Diagram (use_case_diagram.png)
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = r"C:\Users\suraj\.gemini\antigravity\scratch\ChainDrift\outputs\figures"
os.makedirs(OUT_DIR, exist_ok=True)

def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 13), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 130)
    ax.axis('off')

    # Colors
    c_header = "#003366"
    c_blue = "#E6F0FA"
    c_border_blue = "#004080"
    c_green = "#EAF7EE"
    c_border_green = "#1E7E34"
    c_orange = "#FFF3E0"
    c_border_orange = "#E65100"
    c_purple = "#F3E5F5"
    c_border_purple = "#6A1B9A"

    # Title
    ax.text(50, 126, "ChainDrift: System Architecture", ha='center', va='center',
            fontsize=18, fontweight='bold', color=c_header, family='sans-serif')
    ax.text(50, 122, "Concept Drift Monitoring in Dynamic Graph-Based Bitcoin Analysis Using Explanation Stability",
            ha='center', va='center', fontsize=10, style='italic', color="#444444")

    # Layer 1: Input Data Layer
    rect1 = patches.FancyBboxPatch((5, 103), 90, 15, boxstyle="round,pad=1", ec=c_border_blue, fc=c_blue, lw=1.8)
    ax.add_patch(rect1)
    ax.text(50, 115, "1. HETEROGENEOUS BLOCKCHAIN DATA INGESTION LAYER", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_border_blue)
    
    # Sub-boxes in Layer 1
    sub_data = [
        ("Synthetic Bitcoin Graph\n(Peeling Chains & Mixers)", 7, 104, 26, 8),
        ("Elliptic Benchmark\n(203k Nodes, 49 Timesteps)", 37, 104, 26, 8),
        ("Google BigQuery Stream\n(50k Transactions, 63k Nodes)", 67, 104, 26, 8)
    ]
    for title, x, y, w, h in sub_data:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#888888", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color="#222222")

    # Arrow 1 -> 2
    ax.annotate('', xy=(50, 97), xytext=(50, 102), arrowprops=dict(facecolor='#003366', edgecolor='#003366', width=2, headwidth=8))

    # Layer 2: Preprocessing & Graph Slicing
    rect2 = patches.FancyBboxPatch((5, 83), 90, 14, boxstyle="round,pad=1", ec="#555555", fc="#F8F9FA", lw=1.8)
    ax.add_patch(rect2)
    ax.text(50, 94, "2. TEMPORAL GRAPH STREAMING & PREPROCESSING", ha='center', va='center',
            fontsize=12, fontweight='bold', color="#333333")
    
    sub_proc = [
        ("Chronological Block Slicing\nS = {G_1, G_2, ..., G_T}", 7, 84, 26, 7.5),
        ("Node Attribute Normalization\n(Amounts, Fees, Rates, Degrees)", 37, 84, 26, 7.5),
        ("Focal Loss Imbalance Scaling\n(FL: alpha=0.25, gamma=2.0)", 67, 84, 26, 7.5)
    ]
    for title, x, y, w, h in sub_proc:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#AAAAAA", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, color="#222222")

    # Arrow 2 -> 3
    ax.annotate('', xy=(50, 77), xytext=(50, 82), arrowprops=dict(facecolor='#003366', edgecolor='#003366', width=2, headwidth=8))

    # Layer 3: Dynamic GNN Classifier
    rect3 = patches.FancyBboxPatch((5, 63), 90, 14, boxstyle="round,pad=1", ec=c_border_green, fc=c_green, lw=1.8)
    ax.add_patch(rect3)
    ax.text(50, 74, "3. DYNAMIC GNN FORENSIC CLASSIFICATION ENGINE", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_border_green)
    
    sub_gnn = [
        ("BitcoinGCN\n(2-Layer GCN + LayerNorm)", 7, 64, 26, 7.5),
        ("BitcoinGAT\n(Multi-Head Attention)", 37, 64, 26, 7.5),
        ("BitcoinGraphSAGE\n(Inductive Aggregation)", 67, 64, 26, 7.5)
    ]
    for title, x, y, w, h in sub_gnn:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#888888", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, fontweight='bold', color="#111111")

    # Arrow 3 -> 4
    ax.annotate('', xy=(50, 57), xytext=(50, 62), arrowprops=dict(facecolor='#003366', edgecolor='#003366', width=2, headwidth=8))

    # Layer 4: XGNN Explanation Layer
    rect4 = patches.FancyBboxPatch((5, 43), 90, 14, boxstyle="round,pad=1", ec=c_border_purple, fc=c_purple, lw=1.8)
    ax.add_patch(rect4)
    ax.text(50, 54, "4. EXPLAINABLE GRAPH AI (XGNN) EXTRACTION LAYER", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_border_purple)
    
    sub_xai = [
        ("Subgraph Ego-Net Extractor\n(2-Hop Computation Graph)", 7, 44, 26, 7.5),
        ("GNNExplainer Optimizer\n(Edge Mask M_E + Feature M_X)", 37, 44, 26, 7.5),
        ("Explanation Embedder\ne_v = [M_X, mean, std, max, sparse]", 67, 44, 26, 7.5)
    ]
    for title, x, y, w, h in sub_xai:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#888888", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, color="#111111")

    # Arrow 4 -> 5
    ax.annotate('', xy=(50, 37), xytext=(50, 42), arrowprops=dict(facecolor='#003366', edgecolor='#003366', width=2, headwidth=8))

    # Layer 5: Explanation Stability Engine
    rect5 = patches.FancyBboxPatch((5, 22), 90, 15, boxstyle="round,pad=1", ec=c_border_orange, fc=c_orange, lw=1.8)
    ax.add_patch(rect5)
    ax.text(50, 34, "5. EXPLANATION STABILITY MONITORING & DETECTION ENGINE", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_border_orange)
    
    sub_stab = [
        ("Explanation Dist. Shift (EDS)\n- Multi-scale Pooled RBF MMD\n- 1-Wasserstein Distance", 7, 23, 40, 8.5),
        ("Temporal Expl. Alignment (TEA)\n- Soft-Cosine Feature Mask Sim.\n- Top-k Jaccard Motif Overlap", 53, 23, 40, 8.5)
    ]
    for title, x, y, w, h in sub_stab:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#888888", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, color="#111111")

    # Arrow 5 -> 6
    ax.annotate('', xy=(50, 16), xytext=(50, 21), arrowprops=dict(facecolor='#003366', edgecolor='#003366', width=2, headwidth=8))

    # Layer 6: Alerting & Root-Cause Reporting
    rect6 = patches.FancyBboxPatch((5, 2), 90, 14, boxstyle="round,pad=1", ec=c_border_blue, fc=c_blue, lw=1.8)
    ax.add_patch(rect6)
    ax.text(50, 13, "6. ADAPTIVE ALERTING & ROOT-CAUSE ATTRIBUTION REPORTING", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_border_blue)
    
    sub_alert = [
        ("Adaptive Threshold Engine\nT = mu_0 + max(3*sigma_0, delta*mu_0)", 7, 3, 40, 7.5),
        ("Forensic Diagnostics & Export\n(Peeling->Mixer Motifs & LaTeX Tables)", 53, 3, 40, 7.5)
    ]
    for title, x, y, w, h in sub_alert:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", ec="#888888", fc="#FFFFFF", lw=1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, title, ha='center', va='center', fontsize=8.5, color="#111111")

    out_file = os.path.join(OUT_DIR, "architecture_diagram.png")
    plt.tight_layout()
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Generated {out_file}")

def generate_system_flow_diagram():
    fig, ax = plt.subplots(figsize=(9, 12), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 120)
    ax.axis('off')

    c_main = "#003366"
    
    # Title
    ax.text(50, 116, "ChainDrift: System Flow Diagram", ha='center', va='center',
            fontsize=17, fontweight='bold', color=c_main)

    steps = [
        ("Start: Streaming Blockchain Transaction Data Ingestion", 108, "#E6F0FA", 8, "round"),
        ("Chronological Snapshot Partitioning (S_1, S_2, ..., S_T)", 97, "#FFFFFF", 6.5, "square"),
        ("Feature Standardization & Graph Adjacency Construction", 87, "#FFFFFF", 6.5, "square"),
        ("Is Current Snapshot within Reference Training Period (t <= T_ref)?", 75, "#FFF3E0", 7.5, "diamond"),
        ("Train GNN with Focal Loss & Calibrate Baseline (mu_0, sigma_0)", 63, "#EAF7EE", 6.5, "square"),
        ("Online GNN Inference: Predict Node Class (Licit vs. Illicit)", 52, "#FFFFFF", 6.5, "square"),
        ("GNNExplainer Subgraph Optimization: Extract Edge & Feature Masks", 41, "#F3E5F5", 6.5, "square"),
        ("Compute Explanation Stability Metrics: EDS (MMD) & TEA (Cosine/Jaccard)", 30, "#FFF3E0", 6.5, "square"),
        ("Does Composite Drift Score exceed Threshold: mu_0 + max(3*sigma_0, delta*mu_0)?", 18, "#FFEBEE", 7.5, "diamond"),
        ("Trigger DRIFT ALARM with Root-Cause Motif & Feature Diagnostics", 5, "#FFCDD2", 6.5, "round"),
        ("Emit NORMAL Status (Stationary Environment)", 18, "#EAF7EE", 6.5, "round") # side box
    ]

    # Draw nodes
    # 0. Start
    b0 = patches.FancyBboxPatch((15, 105), 70, 6, boxstyle="round,pad=1", ec=c_main, fc="#E6F0FA", lw=1.5)
    ax.add_patch(b0)
    ax.text(50, 108, "Start: Streaming Blockchain Transaction Data Ingestion", ha='center', va='center', fontsize=9.5, fontweight='bold')

    ax.annotate('', xy=(50, 100), xytext=(50, 104), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 1. Snapshot Partitioning
    b1 = patches.Rectangle((15, 93), 70, 7, ec=c_main, fc="#FFFFFF", lw=1.5)
    ax.add_patch(b1)
    ax.text(50, 96.5, "Chronological Snapshot Partitioning: G_t = (V_t, E_t, X_t)", ha='center', va='center', fontsize=9.5)

    ax.annotate('', xy=(50, 89), xytext=(50, 93), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 2. Preprocessing
    b2 = patches.Rectangle((15, 82), 70, 7, ec=c_main, fc="#FFFFFF", lw=1.5)
    ax.add_patch(b2)
    ax.text(50, 85.5, "Feature Standardization & Graph Adjacency Construction", ha='center', va='center', fontsize=9.5)

    ax.annotate('', xy=(50, 77), xytext=(50, 82), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 3. Decision 1
    # Diamond
    d1 = patches.Polygon([[50, 77], [85, 71], [50, 65], [15, 71]], closed=True, ec="#E65100", fc="#FFF3E0", lw=1.5)
    ax.add_patch(d1)
    ax.text(50, 71, "Is Current Snapshot in Reference Period (t <= T_ref)?", ha='center', va='center', fontsize=9, fontweight='bold')

    # Yes branch -> Train Baseline
    ax.annotate('YES', xy=(50, 58), xytext=(50, 65), arrowprops=dict(facecolor="#1E7E34", edgecolor="#1E7E34", width=1.5, headwidth=6))
    b_yes = patches.Rectangle((15, 52), 70, 6, ec="#1E7E34", fc="#EAF7EE", lw=1.5)
    ax.add_patch(b_yes)
    ax.text(50, 55, "Train GNN (Focal Loss) & Calibrate Baseline Distribution (mu_0, sigma_0)", ha='center', va='center', fontsize=8.5, fontweight='bold', color="#1E7E34")

    # Connect back from baseline to next snapshot
    ax.annotate('Next Snapshot', xy=(15, 96.5), xytext=(10, 55),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.4", lw=1.5, color="#1E7E34"))

    # No branch (Streaming evaluation)
    ax.annotate('NO (Streaming Phase)', xy=(50, 48), xytext=(85, 71),
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.3", lw=1.5, color=c_main))

    # 4. GNN Inference
    b3 = patches.Rectangle((15, 43), 70, 6, ec=c_main, fc="#FFFFFF", lw=1.5)
    ax.add_patch(b3)
    ax.text(50, 46, "GNN Forward Pass: Predict Illicit Probabilities P(Y_v | G_t, X_t)", ha='center', va='center', fontsize=9.5)

    ax.annotate('', xy=(50, 39), xytext=(50, 43), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 5. Explainer
    b4 = patches.Rectangle((15, 33), 70, 6, ec="#6A1B9A", fc="#F3E5F5", lw=1.5)
    ax.add_patch(b4)
    ax.text(50, 36, "XGNN Optimization: Extract Edge Mask M_E & Feature Mask M_X", ha='center', va='center', fontsize=9.5, fontweight='bold', color="#6A1B9A")

    ax.annotate('', xy=(50, 29), xytext=(50, 33), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 6. Stability Metrics
    b5 = patches.Rectangle((15, 23), 70, 6, ec="#E65100", fc="#FFF3E0", lw=1.5)
    ax.add_patch(b5)
    ax.text(50, 26, "Compute Explanation Stability: EDS (Pooled MMD) + TEA (Cosine/Jaccard)", ha='center', va='center', fontsize=9, fontweight='bold', color="#E65100")

    ax.annotate('', xy=(50, 19), xytext=(50, 23), arrowprops=dict(facecolor=c_main, width=1.5, headwidth=6))

    # 7. Decision 2 (Drift Threshold)
    d2 = patches.Polygon([[50, 19], [85, 13], [50, 7], [15, 13]], closed=True, ec="#B71C1C", fc="#FFEBEE", lw=1.5)
    ax.add_patch(d2)
    ax.text(50, 13, "Score >= Threshold: mu_0 + max(3*sigma_0, delta*mu_0)?", ha='center', va='center', fontsize=8.5, fontweight='bold')

    # Alarm branch (YES)
    ax.annotate('YES (Drift Detected)', xy=(50, 0), xytext=(50, 7), arrowprops=dict(facecolor="#B71C1C", edgecolor="#B71C1C", width=1.5, headwidth=6))
    b_alarm = patches.FancyBboxPatch((15, -6), 70, 6, boxstyle="round,pad=1", ec="#B71C1C", fc="#FFCDD2", lw=1.8)
    ax.add_patch(b_alarm)
    ax.text(50, -3, "TRIGGER DRIFT ALARM: Emit Root-Cause Diagnostic Report", ha='center', va='center', fontsize=9.5, fontweight='bold', color="#B71C1C")

    # Normal branch (NO)
    ax.annotate('NO (Stationary)', xy=(92, 23), xytext=(85, 13), arrowprops=dict(arrowstyle="->", lw=1.5, color="#1E7E34"))
    b_norm = patches.FancyBboxPatch((86, 23), 12, 10, boxstyle="round,pad=0.5", ec="#1E7E34", fc="#EAF7EE", lw=1.2)
    ax.add_patch(b_norm)
    ax.text(92, 28, "NORMAL\nStatus", ha='center', va='center', fontsize=8.5, fontweight='bold', color="#1E7E34")

    out_file = os.path.join(OUT_DIR, "system_flow_diagram.png")
    plt.tight_layout()
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Generated {out_file}")

def generate_use_case_diagram():
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off')

    c_main = "#003366"

    # Title
    ax.text(50, 96, "ChainDrift: UML Use Case Diagram", ha='center', va='center',
            fontsize=17, fontweight='bold', color=c_main)

    # Actor: Forensic Analyst / Compliance Officer (Stick Figure on left)
    # Head
    circle = patches.Circle((12, 58), 3.5, ec=c_main, fc="#E6F0FA", lw=2)
    ax.add_patch(circle)
    # Body
    ax.plot([12, 12], [54.5, 42], color=c_main, lw=2)
    # Arms
    ax.plot([4, 20], [50, 50], color=c_main, lw=2)
    # Legs
    ax.plot([12, 5], [42, 28], color=c_main, lw=2)
    ax.plot([12, 19], [42, 28], color=c_main, lw=2)
    # Label
    ax.text(12, 23, "Compliance Officer /\nForensic Analyst", ha='center', va='center',
            fontsize=10, fontweight='bold', color=c_main)

    # System Boundary Box
    system_box = patches.Rectangle((28, 6), 68, 84, ec=c_main, fc="#FAFAFA", lw=2, linestyle='-')
    ax.add_patch(system_box)
    ax.text(62, 87, "ChainDrift Prediction & Monitoring System", ha='center', va='center',
            fontsize=12, fontweight='bold', color=c_main)

    # Use Cases (Ovals)
    use_cases = [
        ("Ingest Streaming Bitcoin Graphs\n(BigQuery / Elliptic / Synthetic)", 78),
        ("Train Dynamic Forensic GNN Model\n(GCN / GAT / GraphSAGE with Focal Loss)", 66),
        ("Extract Subgraph Decision Motifs\n(GNNExplainer Mask Optimization)", 54),
        ("Monitor Explanation Stability in Real-Time\n(Pooled Kernel MMD & TEA Metrics)", 42),
        ("Review Adaptive Concept Drift Alarms\n(Zero-Label Forensic Alerts)", 30),
        ("Inspect Visual Root-Cause Diagnostics\n(Peeling Chains vs. Mixer Cyclic Pools)", 18)
    ]

    for text, y in use_cases:
        ellipse = patches.Ellipse((62, y), 50, 8.5, ec="#004080", fc="#E6F0FA", lw=1.5)
        ax.add_patch(ellipse)
        ax.text(62, y, text, ha='center', va='center', fontsize=9, fontweight='bold', color="#002244")

        # Association line from actor to use case
        ax.plot([18, 37], [48, y], color="#666666", lw=1.2, linestyle='--')

    out_file = os.path.join(OUT_DIR, "use_case_diagram.png")
    plt.tight_layout()
    plt.savefig(out_file, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Generated {out_file}")

if __name__ == '__main__':
    generate_architecture_diagram()
    generate_system_flow_diagram()
    generate_use_case_diagram()
