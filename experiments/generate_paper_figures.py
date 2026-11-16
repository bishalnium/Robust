"""Generate all 8 high-resolution (300 DPI) publication figures for the ROBUST Research Paper."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = Path(r"C:\Users\bisha\.gemini\antigravity\brain\0b15d032-9fa3-4e70-a6d4-99374e757845")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})


def make_fig_arch_pipeline() -> Path:
    """Figure 1: End-to-End ROBUST 5-Branch Multi-Modal MoE + DECT v3 + Bouncer Architecture Diagram."""
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    # Title banner
    ax.text(
        50, 47.8,
        "ROBUST: End-to-End 5-Branch Multi-Modal MoE, Conformal Triage (DECT v3) & Active Guard Architecture",
        ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a"
    )

    def draw_box(x, y, w, h, title, subtitle, bg="#f8fafc", border="#334155", title_color="#0f172a"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            linewidth=1.6, edgecolor=border, facecolor=bg
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=7.8, color="#334155")

    # Stage 1: Data & Client Telemetry Ingestion
    draw_box(
        2, 16, 17, 25,
        "1. Telemetry & Datasets",
        "• CIC-IDS2017 Improved (2.1M)\n• CSE-CIC-IDS2018 (AWS)\n• 4x UQ NetFlow-v2 (320K)\n• Live Client Backend SDK\n  & 77-Feature Packet Sensor\n• Strict Anti-Leakage Hygiene",
        bg="#eff6ff", border="#2563eb", title_color="#1e40af"
    )

    # Stage 2: 5-Branch Multi-Modal Ensemble
    branches = [
        ("Branch 1: Hardened GBDT", "XGBoost + LightGBM (w=0.364)", 38.5, "#dbeafe", "#1d4ed8"),
        ("Branch 2: FT-Transformer", "Feature Tokenizer + Self-Attn (w=0.284)", 31.2, "#e0e7ff", "#4338ca"),
        ("Branch 3: BiGRU-Temporal", "Bidirectional Sequence GRU (w=0.203)", 23.9, "#f3e8ff", "#6d28d9"),
        ("Branch 4: GATv2-EGraphSAGE", "Label-Free Host Topology GNN (w=0.149)", 16.6, "#fae8ff", "#a21caf"),
        ("Branch 5: MAE-SSCL Encoder", "Self-Supervised Masked Autoencoder", 9.3, "#fce7f3", "#be185d"),
    ]
    for title, sub, y_pos, bg, bdr in branches:
        draw_box(24, y_pos, 23, 5.6, title, sub, bg=bg, border=bdr, title_color=bdr)

    # Stage 3: Gated MoE Router + Calibrated Threshold
    draw_box(
        52, 24, 18, 17,
        "3. Gated MoE Router",
        "• Softmax Gating Network\n• 15-Class + Binary Logits\n• Calibrated Threshold\n  τ* = 0.6800 (Cal Split)\n• ROC-AUC = 0.9892\n• Precision = 99.47%",
        bg="#ecfdf5", border="#059669", title_color="#065f46"
    )

    # Stage 4: DECT v3 Conformal Triage
    draw_box(
        52, 7, 18, 14,
        "4. DECT v3 Triage",
        "• Mondrian p_clf (Boundary)\n• FAISS k-NN p_nov (Novelty)\n• Graph p_gnn + SSCL p_ssl\n• Vovk-Wang Valid Fusion\n• Budget B% Analyst Queue",
        bg="#fffbeb", border="#d97706", title_color="#92400e"
    )

    # Stage 5: XAI, MITRE Copilot & Active Bouncer Guard
    draw_box(
        75, 25, 23, 16,
        "5A. Explainable SOC & Copilot",
        "• TreeSHAP Local Attributions\n• 3-kNN Training Exemplars\n• Grounded MITRE ATT&CK\n  RAG Analyst Copilot\n• Active Analyst Feedback",
        bg="#f0fdfa", border="#0d9488", title_color="#115e59"
    )

    draw_box(
        75, 7, 23, 15,
        "5B. Real-Time Bouncer Guard",
        "• CrowdSec/Datadog Stream\n  (/api/v1/guard/decisions)\n• Auto-Bans Verified Threats\n• 0.09 ms HTTP 403 Drop at\n  Client Backend Edge",
        bg="#fef2f2", border="#dc2626", title_color="#991b1b"
    )

    # Arrows
    arrow_kw = dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.6, color="#475569")
    for _, _, y_pos, _, _ in branches:
        ax.annotate("", xy=(24, y_pos + 2.8), xytext=(19.2, 28.5), arrowprops=arrow_kw)
        ax.annotate("", xy=(52, 32.5), xytext=(47.2, y_pos + 2.8), arrowprops=arrow_kw)

    ax.annotate("", xy=(61, 21.2), xytext=(61, 24.0), arrowprops=arrow_kw)
    ax.annotate("", xy=(75, 33.0), xytext=(70.2, 32.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(75, 14.5), xytext=(70.2, 14.5), arrowprops=arrow_kw)

    out_path = FIG_DIR / "fig_arch_pipeline.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_v2_netflow_and_adv() -> Path:
    """Figure 5: ROBUST v2 Cross-Network LODO Recall & Constrained Problem-Space Adversarial Evasion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Panel A: P3-LODO Cross-Network Recall
    datasets = ["NF-UNSW-NB15\n(Unseen)", "NF-ToN-IoT\n(Unseen)", "NF-CIC-IDS2018\n(Unseen)", "NF-BoT-IoT\n(Unseen)"]
    gbdt_rec = [18.41, 49.86, 31.78, 21.59]
    gnn_rec = [47.97, 53.30, 92.68, 99.95]
    x = np.arange(len(datasets))
    w = 0.35
    b1 = ax1.bar(x - w / 2, gbdt_rec, w, label="Tabular GBDT Only (Zero-Shot)", color="#94a3b8", edgecolor="#334155")
    b2 = ax1.bar(x + w / 2, gnn_rec, w, label="E-GraphSAGE Host GNN (Zero-Shot)", color="#2563eb", edgecolor="#1e3a8a")
    ax1.set_title("(a) Protocol P3-LODO: Zero-Shot Cross-Network Attack Recall")
    ax1.set_ylabel("Attack Recall (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: P4-ADV Constrained Problem-Space Evasion Error-Recall@2%
    scenarios = [
        "CSE-CIC-2018\nMod (2.5x Delay+128B)",
        "CSE-CIC-2018\nHeavy (5x Delay+512B)",
        "UNSW-NB15\nMod (2.5x Delay+128B)",
        "UNSW-NB15\nHeavy (5x Delay+512B)",
    ]
    d5_clf = [12.71, 46.15, 25.32, 32.05]
    d8_dect1 = [80.93, 97.44, 26.58, 26.92]
    d10_dect2 = [97.88, 98.29, 48.65, 52.56]
    x2 = np.arange(len(scenarios))
    w2 = 0.26
    ax2.bar(x2 - w2, d5_clf, w2, label="D5: Classifier-Only Conformal", color="#cbd5e1", edgecolor="#475569")
    ax2.bar(x2, d8_dect1, w2, label="D8: DECT v1 (2-Evidence)", color="#38bdf8", edgecolor="#0369a1")
    b3 = ax2.bar(x2 + w2, d10_dect2, w2, label="D10: DECT v2 (4-Evidence Graph+SSCL)", color="#059669", edgecolor="#064e3b")
    ax2.set_title("(b) Protocol P4-ADV: Constrained Evasion Error-Recall")
    ax2.set_ylabel("Evasion Errors Captured (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(scenarios)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right")
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#065f46")

    out_path = FIG_DIR / "fig4_v2_netflow_lodo_and_adv.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_v3_figures() -> list[Path]:
    """Generate Figures 6, 7, and 8 from models/v3_final/model_card.json."""
    card = json.loads(Path("models/v3_final/model_card.json").read_text(encoding="utf-8"))
    out_paths: list[Path] = []

    # Figure 6: Clean Multi-Corpus 15-Class & Binary Model Comparison
    models_dict = card["clean_multicorpus_15class_and_binary"]
    labels = [
        "Logistic\nRegression",
        "GATv2\nEGraphSAGE",
        "FT-\nTransformer",
        "BiGRU-\nTemporal",
        "Standard\nGBDT",
        "Random\nForest",
        "Hardened\nGBDT (v3)",
        "ROBUST v3\n5-Branch MoE",
    ]
    keys = [
        "Logistic_Regression",
        "GATv2_EGraphSAGE_GPU",
        "FT_Transformer_GPU",
        "BiGRU_Temporal_GPU",
        "Standard_GBDT_XGB",
        "Random_Forest",
        "Hardened_GBDT_Expert",
        "ROBUST_v3_5Branch_MoE",
    ]
    acc_15 = [models_dict[k]["acc_15class"] * 100 for k in keys]
    f1_macro = [models_dict[k]["macro_f1_15class"] * 100 for k in keys]
    f1_bin = [models_dict[k]["binary_f1"] * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, acc_15, w, label="15-Class Accuracy (%)", color="#3b82f6", edgecolor="#1d4ed8")
    ax.bar(x, f1_macro, w, label="15-Class Macro-F1 (%)", color="#8b5cf6", edgecolor="#5b21b6")
    b_bin = ax.bar(x + w, f1_bin, w, label="Binary Detection F1 (%)", color="#10b981", edgecolor="#047857")
    ax.set_title("ROBUST v3 Multi-Corpus Evaluation Across 8 Architectures (N = 23,112 Held-Out Test Flows)")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(50, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    for bar in b_bin:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    p6 = FIG_DIR / "fig5_v3_clean_15class_comparison.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out_paths.append(p6)

    # Figure 7: Normalized 15x15 Confusion Matrix Heatmap
    cm = np.array(card["confusion_matrix_15x15"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1.0)) * 100.0
    class_names = card["dataset_summary"]["class_names"]

    fig, ax = plt.subplots(figsize=(10.5, 8.6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_title("ROBUST v3 Normalized 15×15 Multi-Class Confusion Matrix (% Row Recall, N = 23,112)")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted Traffic Class")
    ax.set_ylabel("True Ground-Truth Class")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            if val >= 1.0 or i == j:
                color = "white" if val > 50 else "#0f172a"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6.8, color=color, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (%)")
    p7 = FIG_DIR / "fig6_v3_confusion_matrix_15x15.png"
    fig.tight_layout()
    fig.savefig(p7, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out_paths.append(p7)

    # Figure 8: Coupled Bidirectional Red-Team C1-C8 & Top-15 Feature Importances
    rt = card["coupled_bidirectional_redteam_scenarios"]
    scen_keys = list(rt.keys())
    scen_labels = [f"C{i+1}" for i in range(len(scen_keys))]
    rf_rec = [rt[k]["Random_Forest"]["recall"] * 100 for k in scen_keys]
    gbdt_rec = [rt[k]["Standard_GBDT"]["recall"] * 100 for k in scen_keys]
    gat_rec = [rt[k]["GATv2_EGraphSAGE"]["recall"] * 100 for k in scen_keys]
    gru_rec = [rt[k]["BiGRU_Temporal"]["recall"] * 100 for k in scen_keys]
    ft_rec = [rt[k]["FT_Transformer"]["recall"] * 100 for k in scen_keys]
    moe_triage = [rt[k]["ROBUST_v3_5Branch_MoE"]["post_triage_f1_at_10pct"] * 100 for k in scen_keys]

    fig, (ax_rt, ax_fi) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    x_rt = np.arange(len(scen_labels))
    ax_rt.plot(x_rt, rf_rec, "o--", color="#ef4444", label="Random Forest (0.9%–4.7%)")
    ax_rt.plot(x_rt, gbdt_rec, "s--", color="#f97316", label="Standard GBDT (0.0%–6.3%)")
    ax_rt.plot(x_rt, gat_rec, "^-", color="#a855f7", label="Label-Free GATv2-GNN (44%–59%)")
    ax_rt.plot(x_rt, gru_rec, "d-", color="#3b82f6", label="BiGRU-Temporal (50%–68%)")
    ax_rt.plot(x_rt, ft_rec, "v-", color="#0ea5e9", label="FT-Transformer (68%–77%)")
    ax_rt.plot(x_rt, moe_triage, "*-", lw=2.5, markersize=9, color="#059669", label="ROBUST v3 + DECT v3 F1 (78%–85%)")
    ax_rt.set_title("(a) Coupled Bidirectional Red-Team Suite (C1–C8)")
    ax_rt.set_xlabel("Pre-Registered Coupled Evasion Scenario (C1–C8)")
    ax_rt.set_ylabel("Recall / Post-Triage F1 (%)")
    ax_rt.set_xticks(x_rt)
    ax_rt.set_xticklabels(scen_labels)
    ax_rt.set_ylim(-3, 96)
    ax_rt.grid(True, linestyle="--", alpha=0.4)
    ax_rt.legend(loc="center right", fontsize=7.8)

    top15 = card["top_25_global_feature_importances"][:15][::-1]
    f_names = [item["feature"] for item in top15]
    f_vals = [item["importance"] * 100 for item in top15]
    ax_fi.barh(f_names, f_vals, color="#2563eb", edgecolor="#1e3a8a")
    ax_fi.set_title("(b) Top-15 Global Network Flow Feature Importances")
    ax_fi.set_xlabel("Relative Importance (%)")
    ax_fi.grid(axis="x", linestyle="--", alpha=0.4)

    p8 = FIG_DIR / "fig7_v3_coupled_redteam_and_shap.png"
    fig.tight_layout()
    fig.savefig(p8, dpi=300, bbox_inches="tight")
    plt.close(fig)
    out_paths.append(p8)

    return out_paths


def main() -> None:
    created = [
        make_fig_arch_pipeline(),
        make_fig4_v2_netflow_and_adv(),
        *make_v3_figures(),
    ]
    all_pngs = list(FIG_DIR.glob("*.png"))
    for p in all_pngs:
        shutil.copy2(p, ARTIFACT_DIR / p.name)
    print(f"Generated {len(created)} new figures; synced {len(all_pngs)} total PNGs to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
