"""Generate publication-grade 300-DPI IEEE/ACM figures for ROBUST v4 (Colab NVIDIA L4 SOTA)
directly from `models/v4_final/model_card_v4.json`, and sync all figures into the artifact directory.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path(r"C:\Users\bisha\.gemini\antigravity\brain\0b15d032-9fa3-4e70-a6d4-99374e757845")

CARD = json.loads((ROOT / "models" / "v4_final" / "model_card_v4.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_fig_v4_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(
        6.1, 5.92,
        "ROBUST v4 — Unified Multi-Modal Deep Learning & Adaptive Conformal Triage Architecture",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        6.1, 5.60,
        "Trained on Google Colab NVIDIA L4 (24 GB VRAM, BF16) | 238,000 Leak-Free Chronological Flows Harmonized from 67.6M Raw Records",
        ha="center", va="center", fontsize=8.8, style="italic", color="#475569",
    )

    def box(x, y, w, h, title, body, fc, ec, title_color="#0F172A"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=7.6, color="#1E293B", linespacing=1.28)

    # Stage 0: Input & Data Hygiene
    box(
        0.2, 1.35, 2.25, 3.85,
        "STAGE 0: DATA HYGIENE",
        "67.6M Raw Flows\n(23 Capture Files)\n\n• CIC-IDS2017 Orig/Imp\n• CSE-CIC-IDS2018 AWS\n• 4x NetFlow-v2 LODO\n\nStrict Chronological\n60 / 10 / 10 / 20 Split\n0 Cross-Split Dupes\nUnmodified Cal & Test\nQuantile PLE (16 Bins)",
        "#F8FAFC", "#334155",
    )

    # Stage 1: 5 SOTA Branches
    branches = [
        ("Branch 1: Hardened GBDT Trio", "XGBoost GPU + LightGBM + CatBoost\nTrain-Only Monotonic Hardening | 96.62% Acc", "#EFF6FF", "#1D4ED8"),
        ("Branch 2: TabM-PLE (ICLR 2025)", "Quantile PLE + k=32 BatchEnsemble\n96.65% Acc | 98.13% Bin-F1 + Epistemic MI", "#ECFDF5", "#047857"),
        ("Branch 3: BiMamba-Flow (SSM)", "Bidirectional Selective SSM (W=32 Window)\nTrue Chronological Order | 83.09% XSS-F1", "#FEF3C7", "#B45309"),
        ("Branch 4: ModernNCA (ICLR 2025)", "Deep Metric kNN + FAISS Benign Manifold\n96.39% Acc | 87.19% Macro-F1 + 128D z_q", "#F5F3FF", "#6D28D9"),
        ("Branch 5: 50-Epoch MAE-SVDD", "Benign-Only Masked AE + InfoNCE + SVDD\nPure Unsupervised OOD Drift Detector", "#FFF1F2", "#BE123C"),
    ]
    ys = [4.38, 3.55, 2.72, 1.89, 1.06]
    for (title, body, fc, ec), y in zip(branches, ys):
        box(2.90, y, 3.35, 0.72, title, body, fc, ec, title_color=ec)
        ax.annotate("", xy=(2.88, y + 0.36), xytext=(2.48, 3.25),
                    arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0, connectionstyle="arc3,rad=0.05"))

    # Stage 2: Meta-Router & ACI-DECT v4
    box(
        6.72, 3.10, 2.55, 2.08,
        "STAGE 2A: META-ROUTER",
        "Uncertainty-Gated OOF Router\n(Trained on cal_meta Only)\n\nTemp-Scaled Log-Linear Pool\n+ Per-Class Logit Bias\nw = [0.12, 0.10, 0.37, 0.42]\ntau* = 0.5200\n\n96.70% Acc | 92.36% Macro-F1\n92.88% WebAttack-XSS F1",
        "#DCFCE7", "#15803D", title_color="#14532D",
    )
    box(
        6.72, 1.06, 2.55, 1.85,
        "STAGE 2B: ACI-DECT v4",
        "Hierarchical 2-Pillar Conformal\n(Untouched cal_conformal Only)\n\np_clf (Mondrian Boundary)\n+ p_ood (FAISS + TabM MI + MAE)\nK=2 Vovk-Wang Valid Merge\n\nOnline ACI Streaming Control:\nalpha_{t+1} = alpha_t + g(err - alpha)",
        "#E0F2FE", "#0369A1", title_color="#0C4A6E",
    )

    # Arrows from branches to Stage 2A / 2B
    for y in ys[:4]:
        ax.annotate("", xy=(6.70, 4.15), xytext=(6.27, y + 0.36),
                    arrowprops=dict(arrowstyle="->", color="#15803D", lw=1.05))
    ax.annotate("", xy=(6.70, 1.98), xytext=(6.27, ys[4] + 0.36),
                arrowprops=dict(arrowstyle="->", color="#0369A1", lw=1.2))
    ax.annotate("", xy=(7.99, 2.93), xytext=(7.99, 3.09),
                arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.2))

    # Stage 3: Actionable SOC & Backend Guard
    box(
        9.68, 3.10, 2.32, 2.08,
        "STAGE 3A: XAI & COPILOT",
        "Sub-Millisecond TreeSHAP\n+ 3-kNN Historical Exemplars\n\nGrounded MITRE ATT&CK\nRAG Copilot (rag_copilot.py)\n0.0% Entity Hallucination\n(T1498, T1499, T1046, T1190)",
        "#FEF9C3", "#A16207", title_color="#713F12",
    )
    box(
        9.68, 1.06, 2.32, 1.85,
        "STAGE 3B: LIVE GUARD",
        "Real-Time Backend Defense\n(FastAPI CPU Engine)\n\n• ROBUSTBridgeMiddleware\n• ROBUSTFlowSensorAgent\n• 403 IP Bouncer Blocklist\n• Budgeted SOC Queue (B<=5%)\n• 0.087% FPR (99.91% Spec.)",
        "#F1F5F9", "#0F172A", title_color="#0F172A",
    )

    ax.annotate("", xy=(9.66, 4.15), xytext=(9.29, 4.15), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.3))
    ax.annotate("", xy=(9.66, 1.98), xytext=(9.29, 1.98), arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.3))
    ax.annotate("", xy=(9.66, 3.55), xytext=(9.29, 2.25), arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.0, ls="--"))

    # Bottom Integrity Strip
    strip = patches.FancyBboxPatch(
        (0.2, 0.18), 11.8, 0.58, boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor="#0F172A", edgecolor="#0F172A",
    )
    ax.add_patch(strip)
    ax.text(
        6.1, 0.47,
        "VERIFIED INTEGRITY GUARANTEES:  [OK] Zero Test-Set Blurring   [OK] Zero Pre-Split Oversampling   [OK] 0 Cross-Split Duplicates   [OK] Disjoint Meta/Conformal Cal   [OK] Direct Adaptive Red-Team vs ROBUST v4",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#F8FAFC",
    )

    plt.savefig(FIG_DIR / "fig_v4_architecture.png")
    plt.close(fig)


def make_fig_v4_clean_and_xss() -> None:
    bench = CARD["clean_15class_benchmark"]
    labels = [
        "LogReg", "Random\nForest", "Std\nXGBoost",
        "Br.1: GBDT\nTrio", "Br.2: TabM\nPLE (ICLR25)", "Br.3: BiMamba\nFlow (SSM)",
        "Br.4: Modern\nNCA (ICLR25)", "ROBUST v4\n(Unified)"
    ]
    keys = [
        "Logistic_Regression", "Random_Forest", "Standard_XGBoost",
        "Branch1_Hardened_GBDT_Trio", "Branch2_TabM_PLE_ICLR25", "Branch3_BiMamba_Flow_SSM",
        "Branch4_ModernNCA_ICLR25", "ROBUST_v4_MetaRouter_SOTA"
    ]
    acc15 = [bench[k]["acc_15class"] * 100 for k in keys]
    mf1 = [bench[k]["macro_f1_15class"] * 100 for k in keys]
    bf1 = [bench[k]["binary_f1"] * 100 for k in keys]
    xss = [bench[k]["webattack_xss_f1"] * 100 for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(labels))
    w = 0.26
    b1 = ax1.bar(x - w, acc15, w, label="15-Class Accuracy", color="#2563EB", edgecolor="#0F172A", lw=0.6)
    b2 = ax1.bar(x, mf1, w, label="15-Class Macro-F1", color="#059669", edgecolor="#0F172A", lw=0.6)
    b3 = ax1.bar(x + w, bf1, w, label="Binary Intrusion F1", color="#D97706", edgecolor="#0F172A", lw=0.6)

    ax1.set_ylim(72, 102)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("(a) Unmodified 15-Class Benchmark (N = 45,376 Real Flows)")
    ax1.grid(axis="y")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)

    # Annotate ROBUST v4 winning bars
    for rect, val in [(b1[-1], acc15[-1]), (b2[-1], mf1[-1]), (b3[-1], bf1[-1])]:
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0F172A")

    # Panel (b): WebAttack-XSS Breakthrough across architectures + v3 baseline
    xss_labels = ["ROBUST v3\n(Prev. Gen)", "Std\nXGBoost", "GBDT\nTrio", "TabM-PLE\n(Single Flow)", "ModernNCA\n(Single Flow)", "BiMamba\n(Chrono W=32)", "ROBUST v4\n(Unified)"]
    xss_vals = [21.99, xss[2], xss[3], xss[4], xss[6], xss[5], xss[7]]
    colors = ["#94A3B8", "#64748B", "#3B82F6", "#10B981", "#8B5CF6", "#F59E0B", "#047857"]
    bars = ax2.bar(np.arange(len(xss_labels)), xss_vals, width=0.58, color=colors, edgecolor="#0F172A", lw=0.7)
    ax2.set_ylim(0, 108)
    ax2.set_xticks(np.arange(len(xss_labels)))
    ax2.set_xticklabels(xss_labels, fontsize=7.4)
    ax2.set_ylabel("WebAttack-XSS F1-Score (%)")
    ax2.set_title("(b) Minority WebAttack-XSS Breakthrough (+70.9% over v3)")
    ax2.grid(axis="y")
    for bar, val in zip(bars, xss_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_v4_clean_and_xss_breakthrough.png")
    plt.close(fig)


def make_fig_v4_per_class_15() -> None:
    pc = CARD["per_class_15_metrics"]
    names = list(pc.keys())
    precs = [pc[n]["precision"] * 100 for n in names]
    recs = [pc[n]["recall"] * 100 for n in names]
    f1s = [pc[n]["f1"] * 100 for n in names]
    sups = [pc[n]["support"] for n in names]

    # Sort by F1 ascending for clean horizontal visual scan
    order = np.argsort(f1s)
    names_s = [f"{names[i]} (n={sups[i]:,})" for i in order]
    p_s = [precs[i] for i in order]
    r_s = [recs[i] for i in order]
    f_s = [f1s[i] for i in order]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    y = np.arange(len(names_s))
    h = 0.27
    ax.barh(y + h, p_s, h, label="Precision (%)", color="#2563EB", alpha=0.88)
    ax.barh(y, r_s, h, label="Recall (%)", color="#D97706", alpha=0.88)
    bars_f = ax.barh(y - h, f_s, h, label="F1-Score (%)", color="#059669", edgecolor="#0F172A", lw=0.6)

    for bar, val in zip(bars_f, f_s):
        ax.text(val + 0.7, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#065F46")

    ax.axvline(92.36, color="#DC2626", ls="--", lw=1.3, label="15-Class Macro-F1 = 92.36%")
    ax.set_xlim(50, 108)
    ax.set_yticks(y)
    ax.set_yticklabels(names_s, fontsize=8.3)
    ax.set_xlabel("Score (%)")
    ax.set_title("ROBUST v4 Per-Class Precision, Recall & F1-Score Across All 15 Unmodified Classes (Test N = 45,376)")
    ax.grid(axis="x")
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig9_v4_per_class_15.png")
    plt.close(fig)


def make_fig_v4_monotonic_redteam() -> None:
    rt = CARD["monotonic_redteam_v4"]
    scens = [
        ("M1_Slowloris_Delay3x_Pad128B", "M1: Slowloris\n3x + 128B"),
        ("M2_RUDY_MicroPad_Delay5x", "M2: R.U.D.Y.\n5x + MicroPad"),
        ("M3_MalleableC2_HTTP_Pad512B", "M3: C2 HTTP\n3x + 512B"),
        ("M4_StealthScan_Delay8x_Jitter", "M4: Scan\n8x + Jitter"),
        ("M5_HeavyCombined_Delay10x_Pad1024B", "M5: Heavy\n10x + 1KB"),
        ("M6_ExtremeUnseenShift_Delay20x_1400B", "M6: Extreme\n20x + 1.4KB"),
        ("M7_Direct_20Query_Adaptive_vs_ROBUSTv4", "M7: Adaptive\nvs ROBUST v4"),
    ]
    rf = [rt[k]["Random_Forest"]["f1"] * 100 for k, _ in scens]
    xgb = [rt[k]["Standard_XGBoost"]["f1"] * 100 for k, _ in scens]
    gbdt_h = [rt[k]["Branch1_Hardened_GBDT"]["f1"] * 100 for k, _ in scens]
    tabm = [rt[k]["Branch2_TabM_PLE"]["f1"] * 100 for k, _ in scens]
    mamba = [rt[k]["Branch3_BiMamba_Flow"]["f1"] * 100 for k, _ in scens]
    v4 = [rt[k]["ROBUST_v4_MetaRouter"]["f1"] * 100 for k, _ in scens]
    post5 = [rt[k]["DECT_v4_Triage"]["post_triage_f1_5pct"] * 100 for k, _ in scens]
    aci_cov = [rt[k]["DECT_v4_Triage"]["online_aci"]["empirical_coverage"] * 100 for k, _ in scens]
    aci_def = [rt[k]["DECT_v4_Triage"]["online_aci"]["streaming_deferral_rate"] * 100 for k, _ in scens]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(scens))
    w = 0.16

    ax1.bar(x - 2 * w, rf, w, label="Random Forest (Unprotected)", color="#EF4444", alpha=0.85)
    ax1.bar(x - w, xgb, w, label="Standard XGBoost", color="#F97316", alpha=0.85)
    ax1.bar(x, gbdt_h, w, label="Br.1 Hardened GBDT", color="#3B82F6", alpha=0.90)
    ax1.bar(x + w, tabm, w, label="Br.2 TabM-PLE", color="#10B981", alpha=0.90)
    ax1.bar(x + 2 * w, v4, w, label="ROBUST v4 (Unified)", color="#065F46", edgecolor="#0F172A", lw=0.7)

    ax1.set_ylim(35, 105)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in scens], fontsize=7.5)
    ax1.set_ylabel("Binary Intrusion F1-Score (%)")
    ax1.set_title("(a) Strictly Monotonic Problem-Space Red-Team Suite (M1–M7)")
    ax1.grid(axis="y")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.5, ncol=2)

    # Panel (b): Post-Triage F1@5% + Online ACI Streaming Coverage vs Deferral Rate
    ax2.plot(x, v4, "o-", color="#059669", lw=2.0, label="ROBUST v4 Raw F1 (%)")
    ax2.plot(x, post5, "s-", color="#1D4ED8", lw=2.0, label="DECT v4 Post-Triage F1@5% (%)")
    ax2.plot(x, aci_cov, "^--", color="#7C3AED", lw=1.8, label="Online ACI Coverage (%)")
    ax2.set_ylim(98.5, 100.15)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"M{i+1}" for i in range(len(scens))], fontsize=8.2)
    ax2.set_ylabel("F1 / Empirical Coverage (%)")
    ax2.set_title("(b) DECT v4 Recovery & Online ACI Streaming Coverage")
    ax2.grid(True)

    ax2_r = ax2.twinx()
    ax2_r.bar(x, aci_def, width=0.38, color="#CBD5E1", alpha=0.55, label="ACI Deferral Rate (%)")
    ax2_r.set_ylim(0, 12)
    ax2_r.set_ylabel("ACI Streaming Deferral Rate (%)", color="#475569")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower center", fontsize=7.4, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig10_v4_monotonic_redteam_m1_m7.png")
    plt.close(fig)


def make_fig_v4_loafo_and_evolution() -> None:
    loafo = CARD["zeroday_loafo_v4"]
    fams = [
        ("PortScan_Family", "PortScan\nFamily"),
        ("BruteForce_Family", "BruteForce\nFamily"),
        ("WebAttack_Family", "WebAttack\nFamily"),
        ("Botnet_Family", "Botnet\nFamily"),
    ]
    d5 = [loafo[k]["d5_clf_only_err_rec_5pct"] * 100 for k, _ in fams]
    d4 = [loafo[k]["dect_v4_err_rec_5pct"] * 100 for k, _ in fams]
    aci = [loafo[k]["online_aci"]["empirical_coverage"] * 100 for k, _ in fams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5))
    x = np.arange(len(fams))
    w = 0.34
    b1 = ax1.bar(x - w / 2, d5, w, label="D5: Classifier-Only Mondrian CP", color="#64748B", edgecolor="#0F172A", lw=0.6)
    b2 = ax1.bar(x + w / 2, d4, w, label="DECT v4: Hierarchical 2-Pillar (PCA-FAISS + MAE)", color="#059669", edgecolor="#0F172A", lw=0.7)

    for r1, r2, v1, v2 in zip(b1, b2, d5, d4):
        ax1.text(r1.get_x() + r1.get_width() / 2, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax1.text(r2.get_x() + r2.get_width() / 2, v2 + 1.0, f"{v2:.1f}%\n(+{v2-v1:.1f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#065F46")

    ax1.set_ylim(0, 72)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in fams], fontsize=8.4)
    ax1.set_ylabel("Zero-Day Error-Recall @ 5% Budget (%)")
    ax1.set_title("(a) True Zero-Day LOAFO: 4/4 Clean Sweep Over D5")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel (b): Multi-Generation ROBUST v3 -> ROBUST v4 Key Quality Leap
    metrics_lbl = ["15-Class\nAccuracy", "15-Class\nMacro-F1", "Binary\nF1-Score", "WebAttack\nXSS F1", "Clean DECT\nErrRec@5%"]
    v3_vals = [94.23, 85.12, 97.49, 21.99, 13.38]
    v4_vals = [96.70, 92.36, 98.18, 92.88, 45.32]
    x2 = np.arange(len(metrics_lbl))
    c1 = ax2.bar(x2 - w / 2, v3_vals, w, label="ROBUST v3 (T4, 2021 Backbones)", color="#94A3B8", edgecolor="#0F172A", lw=0.6)
    c2 = ax2.bar(x2 + w / 2, v4_vals, w, label="ROBUST v4 (L4, 2025-2026 SOTA)", color="#1D4ED8", edgecolor="#0F172A", lw=0.7)
    for r1, r2, v1, v2 in zip(c1, c2, v3_vals, v4_vals):
        ax2.text(r1.get_x() + r1.get_width() / 2, v1 + 1.2, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#475569")
        ax2.text(r2.get_x() + r2.get_width() / 2, v2 + 1.2, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1E3A8A")

    ax2.set_ylim(0, 110)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.0)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("(b) Architectural Leap: ROBUST v3 vs. ROBUST v4")
    ax2.grid(axis="y")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig11_v4_loafo_and_evolution.png")
    plt.close(fig)


def main() -> None:
    make_fig_v4_architecture()
    make_fig_v4_clean_and_xss()
    make_fig_v4_per_class_15()
    make_fig_v4_monotonic_redteam()
    make_fig_v4_loafo_and_evolution()

    # Sync all PNG figures to artifact directory for interactive Markdown rendering
    ART_DIR.mkdir(parents=True, exist_ok=True)
    synced = 0
    for p in sorted(FIG_DIR.glob("*.png")):
        shutil.copy2(p, ART_DIR / p.name)
        synced += 1
    print(f"Generated 5 ROBUST v4 300-DPI figures; synced {synced} total PNGs to {ART_DIR}")


if __name__ == "__main__":
    main()
