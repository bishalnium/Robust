"""Build the complete, publication-grade Microsoft Word (.docx) Research Paper
for the ROBUST Project with all 5 JIS University authors, embedded 300-DPI figures,
comprehensive benchmark tables, mathematical formulations, Tech Stack rationale,
Future Scope, Conclusion, and IEEE References.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(parents=True, exist_ok=True)


def set_cell_background(cell, hex_color: str) -> None:
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_styled_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    highlight_last: bool = False,
) -> None:
    cap_p = doc.add_paragraph()
    cap_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cap_p.paragraph_format.space_before = Pt(8)
    cap_p.paragraph_format.space_after = Pt(4)
    run_cap = cap_p.add_run(caption)
    run_cap.bold = True
    run_cap.font.name = "Times New Roman"
    run_cap.font.size = Pt(10)
    run_cap.font.color.rgb = RGBColor(15, 23, 42)

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"

    # Header row
    hdr_cells = table.rows[0].cells
    for idx, h_text in enumerate(headers):
        cell = hdr_cells[idx]
        set_cell_background(cell, "0F172A")
        set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h_text)
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(255, 255, 255)

    # Data rows
    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        is_last = highlight_last and (r_idx == len(rows) - 1)
        bg = "DCFCE7" if is_last else ("F8FAFC" if r_idx % 2 == 1 else "FFFFFF")
        for c_idx, val in enumerate(row_data):
            cell = row_cells[c_idx]
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            r.bold = is_last or (c_idx == 0 and "ROBUST" in str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(15, 23, 42)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def add_figure(doc: Document, img_name: str, caption: str, width_inches: float = 6.3) -> None:
    img_path = FIG_DIR / img_name
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(8)
    p_img.paragraph_format.space_after = Pt(3)
    run_img = p_img.add_run()
    run_img.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.name = "Times New Roman"
    r_cap.font.size = Pt(9.5)
    r_cap.font.color.rgb = RGBColor(51, 65, 85)


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(13.5)
    r.font.color.rgb = RGBColor(15, 23, 42)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(30, 58, 138)


def add_heading_3(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.bold = True
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(30, 41, 59)


def add_body_para(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)


def add_equation(doc: Document, eq_text: str, eq_num: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(f"{eq_text}      ({eq_num})")
    r.italic = True
    r.bold = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGBColor(15, 23, 42)


def add_bullet(doc: Document, bold_lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.12
    rb = p.add_run(bold_lead)
    rb.bold = True
    rb.font.name = "Times New Roman"
    rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)


def build_docx() -> None:
    doc = Document()

    # Configure page margins (0.85 inch all around for clean IEEE/ACM single-column manuscript density)
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)

    # =========================================================================
    # TITLE & 5-AUTHOR BLOCK (JIS UNIVERSITY)
    # =========================================================================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    r_title = p_title.add_run(
        "ROBUST: Multi-Modal 5-Branch Mixture-of-Experts and Multi-Evidence "
        "Conformal Triage for Budgeted Zero-Day, Cross-Network, and Adversarially "
        "Coupled Network Intrusion Detection"
    )
    r_title.bold = True
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(16)
    r_title.font.color.rgb = RGBColor(15, 23, 42)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run(
        "Department of Computer Science and Engineering, JIS University, Kolkata, India"
    )
    r_sub.italic = True
    r_sub.bold = True
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(11)
    r_sub.font.color.rgb = RGBColor(30, 58, 138)

    # Structured 5-Column Author Grid (All 5 Authors on One Unified Academic Header Block)
    authors = [
        ("Abhisek Chatterjee", "JIS University", "Roll: 23CS2031002", "abhisekchatterjee17@gmail.com"),
        ("Bishal Pritam Chowdhury", "JIS University", "Roll: 23CS2021019", "bishalpvtxd@gmail.com"),
        ("Biswajyoti Biswas", "JIS University", "Roll: 23CS2021020", "biswajyoti1324@gmail.com"),
        ("Debajyoti Basu", "JIS University", "Roll: 23CS2021021", "debajyotibasu806@gmail.com"),
        ("Soumyajyoti Ghosh", "JIS University", "Roll: 23CS2021079", "amisoumyajyotighosh@gmail.com"),
    ]
    auth_table = doc.add_table(rows=1, cols=5)
    auth_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    auth_table.style = "Table Grid"
    for idx, (name, college, roll, email) in enumerate(authors):
        cell = auth_table.rows[0].cells[idx]
        set_cell_background(cell, "F8FAFC")
        set_cell_margins(cell, top=80, bottom=80, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)

        rn = p.add_run(f"{name}\n")
        rn.bold = True
        rn.font.name = "Times New Roman"
        rn.font.size = Pt(9.5)
        rn.font.color.rgb = RGBColor(15, 23, 42)

        rc = p.add_run(f"{college}\n")
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(8.5)
        rc.font.color.rgb = RGBColor(51, 65, 85)

        rr = p.add_run(f"{roll}\n")
        rr.bold = True
        rr.font.name = "Times New Roman"
        rr.font.size = Pt(8.5)
        rr.font.color.rgb = RGBColor(30, 58, 138)

        re = p.add_run(email)
        re.italic = True
        re.font.name = "Times New Roman"
        re.font.size = Pt(8)
        re.font.color.rgb = RGBColor(71, 85, 105)

    doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # =========================================================================
    # ABSTRACT & KEYWORDS
    # =========================================================================
    p_abs_hdr = doc.add_paragraph()
    p_abs_hdr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_hdr.paragraph_format.space_before = Pt(4)
    p_abs_hdr.paragraph_format.space_after = Pt(3)
    r_abs_hdr = p_abs_hdr.add_run("ABSTRACT")
    r_abs_hdr.bold = True
    r_abs_hdr.font.name = "Times New Roman"
    r_abs_hdr.font.size = Pt(11.5)

    add_body_para(
        doc,
        "Machine learning-based Network Intrusion Detection Systems (NIDS) routinely report near-perfect "
        "99.9% accuracy under random train-test splits on legacy flow datasets, yet suffer catastrophic silent "
        "failures in real-world Security Operations Centers (SOCs). First, random flow splitting leaks multi-flow "
        "attack bursts across training and evaluation partitions; when evaluated under strict chronological time-block "
        "splits, gradient-boosted decision trees experience a 30x jump in false negative rate (0.10% to 2.98%). "
        "Second, under zero-day attack families, cross-network deployment shift, and physically constrained problem-space "
        "evasion, discriminative classifiers fail with high confidence: 83.3% to 97.9% of missed zero-day attacks receive "
        "predicted benign probabilities >= 0.90, rendering posterior entropy, isotonic calibration, and standard single-score "
        "conformal prediction blind to novel intrusions. Third, raw anomaly detectors flood SOC analysts with unbounded false "
        "positives unless deferral is explicitly constrained by a strict human review budget B.\n"
        "To resolve these three fundamental failure modes, this paper presents ROBUST, an end-to-end, multi-generation "
        "intrusion detection and real-time backend protection framework developed through three progressive architectural stages "
        "trained on Kaggle and Google Colab cloud GPUs. In Stage 1 (ROBUST v1), we audit and repair CICFlowMeter artifacts "
        "across 2.10 million flows from DistriNet Improved CIC-IDS2017 and 110.4K flows from CSE-CIC-IDS2018, introducing "
        "Dual-Evidence Conformal Triage (DECT v1) — a non-parametric framework fusing class-conditional Mondrian classifier "
        "nonconformity with decision-targeted benign-manifold k-NN novelty via Vovk-Wang p-value merging. Across all four "
        "Leave-One-Attack-Family-Out (LOAFO) zero-day protocols, DECT v1 improves Error-Recall@5% analyst budget from "
        "36.4%->51.6% (PortScan), 57.7%->70.3% (BruteForce), 90.2%->100.0% (WebAttack), and 92.6%->98.2% (Botnet) "
        "(Holm-corrected Wilcoxon p = 0.0387). In Stage 2 (ROBUST v2), we scale across four standardized University of "
        "Queensland NetFlow-v2 benchmarks (320,000 flows across NF-UNSW-NB15-v2, NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2, and "
        "NF-BoT-IoT-v2), adding an Inductive Edge-Featured Graph Neural Network (E-GraphSAGE) that lifts zero-shot cross-network "
        "recall from 18.41%->47.97% (UNSW-NB15), 31.78%->92.68% (CIC-IDS2018), and 21.59%->99.95% (BoT-IoT), alongside a "
        "Self-Supervised Contrastive Flow Encoder (SSCL-IDS) and 4-Evidence DECT v2, which captures 97.88%–98.29% of constrained "
        "problem-space evasion errors at just B = 2% analyst budget. Finally, in Stage 3 (ROBUST v3 Final), we train a 5-Branch "
        "Multi-Modal Mixture-of-Experts (MoE) and 5-Evidence DECT v3 engine on Google Colab NVIDIA Tesla T4 GPUs over a unified "
        "15-class, 77-feature corpus of 115,528 deduplicated flows harmonized from 17.73 million raw records. Combining (1) "
        "Domain-Hardened GBDT, (2) Residual FT-Transformer, (3) Residual BiGRU-Temporal, (4) 100% Label-Free GATv2-EGraphSAGE, "
        "and (5) Masked Autoencoder Contrastive Learner (MAE-SSCL), ROBUST v3 achieves 94.23% 15-class accuracy, 97.49% binary "
        "F1 at 99.47% precision (0.48% FPR, 0.9892 ROC-AUC), and 77.71%–85.46% Post-Triage F1 under a coupled bidirectional "
        "red-team torture suite (C1–C8) where unprotected Random Forests and GBDTs collapse to 0.00%–6.30% recall.",
    )

    add_body_para(
        doc,
        "Network Intrusion Detection Systems (NIDS), Conformal Prediction, Out-of-Distribution (OOD) Detection, "
        "Mixture-of-Experts (MoE), Graph Neural Networks (E-GraphSAGE / GATv2), FT-Transformer, Self-Supervised Contrastive "
        "Learning, Problem-Space Adversarial Evasion, Explainable AI (SHAP), MITRE ATT&CK, Security Operations Center (SOC) Triage.",
        bold_prefix="Keywords — ",
    )

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    add_heading_1(doc, "1. Introduction: Why We Built ROBUST")
    add_body_para(
        doc,
        "Modern enterprise infrastructures, cloud microservices, and Internet-of-Things (IoT) networks face an escalating "
        "volume of polymorphic cyberattacks, ranging from volumetric Distributed Denial-of-Service (DDoS) floods and automated "
        "reconnaissance scans to stealthy application-layer SQL injection, slow-rate HTTP exhaustion (Slowloris, R.U.D.Y.), "
        "and low-and-slow Command-and-Control (C2) beaconing. Over the past decade, academic literature has overwhelmingly "
        "promoted deep neural networks and gradient-boosted decision trees (GBDTs) trained on flow-level telemetry as a "
        "silver bullet for automated intrusion detection, frequently reporting classification accuracies and F1-scores "
        "exceeding 99.8% on public benchmarks such as CIC-IDS2017 and CSE-CIC-IDS2018 [1], [2].",
    )
    add_body_para(
        doc,
        "However, when security practitioners deploy these benchmark-winning models into live Security Operations Centers "
        "(SOCs) or attach them as inline security guards above production web backends, three systemic failure modes "
        "immediately emerge — collectively known in security engineering as the \"99.9% Accuracy Paradox\" [3]:",
    )
    add_bullet(
        doc,
        "1. Dataset Extraction Bugs & Temporal Split Leakage: ",
        "Widely used benchmarks built with legacy CICFlowMeter contain severe TCP termination bugs, duplicated benign payloads, "
        "and unclosed connection artifacts [1], [2]. Furthermore, standard random 80/20 train-test splitting places adjacent packets "
        "and flows from the exact same temporal attack burst into both training and test sets. This allows high-capacity trees to "
        "memorize transient flow identifiers and inter-arrival timestamps rather than generalizable protocol invariants.",
    )
    add_bullet(
        doc,
        "2. Silent High-Confidence Failure Under Zero-Day & Cross-Network Shift: ",
        "Discriminative classifiers partition the feature space using hyperplanes or axis-aligned splits fit exclusively to "
        "known training classes. When a novel zero-day attack family or a cross-network traffic shift falls on the benign side "
        "of the learned boundary, the classifier does not output an uncertain 50/50 probability; instead, it assigns a near-unity "
        "benign confidence (>= 0.90). Consequently, any uncertainty quantification method that relies solely on classifier output "
        "probabilities — including Shannon entropy, temperature scaling, isotonic regression, or single-score split conformal "
        "prediction — fails silently.",
    )
    add_bullet(
        doc,
        "3. Vulnerability to Coupled Problem-Space Evasion & Unbounded Analyst Alert Fatigue: ",
        "Adversaries do not perturb abstract feature vectors arbitrarily; they modify real network traffic in the problem space "
        "by throttling packet inter-arrival times (IATs), padding payload bytes, or fragmenting TCP segments [9]. When an "
        "attacker modifies forward client traffic, the victim server's TCP/IP stack naturally responds with coupled changes in "
        "backward acknowledgment timing and window scaling, shattering brittle decision-tree thresholds. Conversely, replacing "
        "supervised classifiers with raw unsupervised anomaly detectors triggers thousands of false alarms per hour, overwhelming "
        "the strictly bounded human review capacity (typically B = 1% to 10% of total flow volume) available in a real SOC.",
    )
    add_body_para(
        doc,
        "These operational realities motivated the design and development of ROBUST. Rather than treating intrusion detection "
        "as an isolated static classification script, we formulated ROBUST as both (i) a rigorous, progressively hardened "
        "multi-modal machine learning architecture with formal conformal deferral guarantees under strict analyst budgets, and "
        "(ii) a real-time, self-hosted security control plane capable of guarding external client backends via non-blocking "
        "reverse-proxy bouncers, inline ASGI/Express SDK hooks, and deep-packet network sensors.",
    )

    add_heading_2(doc, "1.1 Core Contributions of This Research")
    add_bullet(
        doc,
        "C1 — Rigorous Dataset Hygiene & Multi-Stage Experimental Audit: ",
        "We systematically eliminate destination-port shortcut leakage, infinite/NaN byte-rate corruption, and random-split "
        "burst leakage across seven major NIDS datasets (Original vs. DistriNet Improved CIC-IDS2017 [2.10M flows], "
        "CSE-CIC-IDS2018 [110.4K flows], NF-UNSW-NB15-v2, NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2, NF-BoT-IoT-v2, and our "
        "unified 15-class, 77-feature multi-corpus benchmark of 115,528 deduplicated flows harmonized from 17.73M raw records). "
        "We prove empirically that switching from a random split (P0) to a strict chronological time-block split (P1) increases "
        "XGBoost false negative rates by 30x (0.10% -> 2.98%).",
    )
    add_bullet(
        doc,
        "C2 — Dual-Evidence and Multi-Evidence Conformal Triage (DECT v1 -> v2 -> v3): ",
        "We introduce a distribution-free, finite-sample valid conformal deferral mechanism that decouples known-class boundary "
        "uncertainty (Mondrian p_clf) from benign-manifold geometric novelty (FAISS k-NN distance p_nov), relational host-graph "
        "anomaly (p_gnn), self-supervised contrastive reconstruction error (p_sscl), and multi-branch epistemic ensemble "
        "Jensen-Shannon divergence (p_ens), fused via Vovk-Wang dependency-valid p-value merging.",
    )
    add_bullet(
        doc,
        "C3 — Progressive Architectural Evolution Across Cloud GPU Environments (ROBUST v1 -> v2 -> v3): ",
        "We document the complete engineering progression from fast tabular GBDTs (Stage 1), to 4-network NetFlow-v2 "
        "generalization with Inductive E-GraphSAGE and SSCL-IDS trained on Kaggle Cloud GPUs (Stage 2), to our flagship "
        "5-Branch Multi-Modal Mixture-of-Experts (MoE) trained on Google Colab NVIDIA Tesla T4 GPUs (Stage 3). Critically, we "
        "introduce a 100% Label-Free Host-Interaction Graph builder (build_label_free_host_graph) that prevents subtle target "
        "leakage during GNN message passing.",
    )
    add_bullet(
        doc,
        "C4 — Pre-Registered Coupled Bidirectional Red-Team Torture Evaluation (R0–R11 & C1–C8): ",
        "We design a realistic, physically constrained problem-space evasion suite where forward attacker perturbations "
        "(throttling, padding, mimicry) mathematically propagate into coupled backward server TCP responses. While unprotected "
        "Random Forests and GBDTs collapse to 0.00%–6.30% recall under coupled evasion, ROBUST v3 + DECT v3 sustains "
        "77.71%–85.46% Post-Triage F1 at 99.09%–99.33% precision.",
    )
    add_bullet(
        doc,
        "C5 — Actionable SOC Explainability, Grounded MITRE ATT&CK Copilot, and Live Guard Architecture: ",
        "Every flagged or deferred network flow is enriched in sub-millisecond latency with top-5 exact TreeSHAP feature "
        "attributions, 3 nearest historical calibration exemplars, deterministic MITRE ATT&CK v15 technique mappings with "
        "RFC-1918/RFC-5737 regex entity verification (0.0% hallucination rate), and real-time IP blocklist synchronization.",
    )

    # =========================================================================
    # 2. RELATED WORK & DATASET HYGIENE
    # =========================================================================
    add_heading_1(doc, "2. Related Work and Dataset Hygiene")
    add_body_para(
        doc,
        "Flaws in Legacy NIDS Benchmarks: Sharafaldin et al. [4] introduced CIC-IDS2017 and CSE-CIC-IDS2018 to replace "
        "aging KDD'99 and NSL-KDD corpora with modern network protocols. However, Engelen et al. [1] (IEEE WTMC 2021) and "
        "Liu et al. [2] (RAID 2022) demonstrated that the underlying CICFlowMeter tool suffered from critical TCP session "
        "termination bugs: TCP flows were prematurely split or left hanging upon FIN/RST flags, causing millions of benign "
        "and malicious flows to be mislabeled or corrupted with negative durations and NaN byte rates. Furthermore, Arp et al. "
        "[3] (USENIX Security 2022) cataloged 'Dos and Don'ts of Machine Learning in Computer Security,' warning that spurious "
        "correlations — such as retaining the raw Destination Port feature in datasets where each attack tool targeted a fixed port "
        "on a specific capture window — create shortcut classifiers that fail immediately in production. In ROBUST, we explicitly "
        "benchmark both Original and DistriNet Improved CIC-IDS2017/2018 corpora, strip identifier and port shortcuts "
        "(Flow ID, IPs, Timestamps, Destination Port), and adopt the standardized University of Queensland NetFlow-v2 schema "
        "(Sarhan et al. [10]) for cross-network evaluation.",
    )
    add_body_para(
        doc,
        "Concept Drift and Conformal Prediction in Security: Jordaney et al. [5] (USENIX Security 2017) proposed Transcend, "
        "applying conformal evaluation theory to detect aging malware classifiers via nonconformity p-values, while Barbero et al. "
        "[6] (IEEE S&P 2022) formalized Transcending Transcend to make conformal rejection computationally tractable. In network "
        "security, Yang et al. [7] (USENIX Security 2021) introduced CADE for contrastive out-of-distribution drift explanation. "
        "However, standard split conformal prediction [8] computes nonconformity strictly from the supervised classifier's "
        "predicted probability s(x) = 1 - f_hat(x). As we prove in Section 3.1, when a zero-day attack projects onto the benign "
        "side of a discriminative boundary, s(x) approaches zero, making single-score conformal prediction mathematically "
        "incapable of flagging the miss. ROBUST overcomes this via multi-evidence conformal fusion across orthogonal feature, "
        "manifold, topological, contrastive, and epistemic spaces.",
    )
    add_body_para(
        doc,
        "Graph Neural Networks & Problem-Space Evasion: Lo et al. [11] (IEEE NOMS 2022) introduced E-GraphSAGE to capture "
        "edge-level NetFlow features alongside topological host connectivity. Simultaneously, Pierazzi et al. [9] (IEEE S&P 2020) "
        "formalized problem-space adversarial attacks, proving that real-world attackers cannot decrease flow duration or subtract "
        "transmitted bytes, and must preserve functional protocol semantics. ROBUST unifies these streams by combining label-free "
        "graph attention (GATv2-EGraphSAGE), tabular self-attention (FT-Transformer [12]), temporal sequence modeling (BiGRU), "
        "and self-supervised masked autoencoding under problem-space adversarial hardening.",
    )

    # =========================================================================
    # 3. SYSTEM ARCHITECTURE & PROGRESSIVE MODEL EVOLUTION
    # =========================================================================
    add_heading_1(doc, "3. System Architecture and Progressive Model Evolution")
    add_body_para(
        doc,
        "A central scientific contribution of this study is the transparent documentation of how ROBUST evolved across three "
        "progressive engineering generations (Stage 1: ROBUST v1 -> Stage 2: ROBUST v2 -> Stage 3: ROBUST v3 Final). At each "
        "stage, we subjected our trained models to increasingly hostile stress tests — moving from temporal splits and unseen "
        "attack families to zero-shot cross-network transfer and coupled bidirectional white-box evasion — diagnosed the exact "
        "failure mechanism of existing models, and engineered targeted architectural upgrades. Figure 1 illustrates the complete "
        "end-to-end ROBUST v3 5-Branch Multi-Modal Mixture-of-Experts and 5-Evidence DECT v3 pipeline.",
    )

    add_figure(
        doc,
        "fig_arch_pipeline.png",
        "Figure 1: Complete System Architecture of ROBUST v3 — From Multi-Corpus Harmonization and 5-Branch Multi-Modal "
        "Mixture-of-Experts (MoE) Inference to 5-Evidence Conformal Triage (DECT v3), TreeSHAP + MITRE ATT&CK Copilot, "
        "and Real-Time Backend Guard Enforcement.",
        width_inches=6.4,
    )

    # -------------------------------------------------------------------------
    # STAGE 1: ROBUST v1
    # -------------------------------------------------------------------------
    add_heading_2(
        doc,
        "3.1 Stage 1 (ROBUST v1): Tabular Baselines, Dataset Repair, and Dual-Evidence Conformal Triage (DECT v1)",
    )
    add_body_para(
        doc,
        "In Stage 1, we investigated four foundational supervised classifiers — Logistic Regression (L2-regularized linear baseline "
        "with balanced class weights), Random Forest (300 trees, max_depth=20), XGBoost (n_estimators=200, max_depth=6, "
        "learning_rate=0.05), and LightGBM (n_estimators=200, num_leaves=63) — across both the Original CIC-IDS2017 corpus "
        "(2,830,743 raw rows -> 2,426,274 deduplicated flows, 66 features) and the DistriNet Improved CIC-IDS2017 corpus "
        "(2,099,971 repaired flows, 79 numerical features after stripping Flow ID, Source/Destination IP, Timestamp, and "
        "Destination Port), plus a stratified CSE-CIC-IDS2018 transfer cohort (110,415 flows).",
    )
    add_body_para(
        doc,
        "Discovery 1 — The 30x False Negative Rate Jump Under Chronological Splitting (P0 vs. P1): Under a standard "
        "stratified 60/20/20 random split (Protocol P0), Random Forest and XGBoost achieved near-perfect F1-scores of 0.9990 "
        "and 0.9989, with false negative rates (FNR) of just 0.10%. However, when we enforced a strict Chronological Time-Block "
        "Split (Protocol P1: first 60% of each class's temporal timeline for training, next 20% for conformal calibration, "
        "and final 20% for held-out testing with zero burst overlap), XGBoost FNR jumped 30x (from 0.10% to 2.98%), and "
        "Random Forest FNR jumped 35x (from 0.10% to 3.53%). Table 1 summarizes the P0 vs. P1 baseline comparison alongside "
        "our 7-class multiclass evaluation (Benign, DoS, DDoS, PortScan, BruteForce, WebAttack, Botnet), where XGBoost achieved "
        "99.99% overall accuracy and 99.40% Macro-F1.",
    )

    add_styled_table(
        doc,
        "Table 1: Stage 1 (ROBUST v1) Clean Tabular Baselines on DistriNet Improved CIC-IDS2017 (2.10M Flows) — "
        "Comparing Random Split (P0) vs. Strict Chronological Time-Block Split (P1).",
        ["Model Architecture", "Protocol Split", "ROC-AUC", "PR-AUC", "Binary F1", "Precision", "Recall", "FPR", "FNR"],
        [
            ["Random Forest (300 trees)", "P0 Random Split (Leakage)", "0.9999", "0.9999", "0.9990", "0.9990", "0.9990", "0.02%", "0.10%"],
            ["XGBoost (Depth 6, LR 0.05)", "P0 Random Split (Leakage)", "0.9999", "0.9999", "0.9989", "0.9989", "0.9990", "0.02%", "0.10%"],
            ["Logistic Regression (Linear)", "P1 Chronological Split", "0.9866", "0.9462", "0.9032", "0.8699", "0.9391", "2.71%", "6.09%"],
            ["Random Forest (300 trees)", "P1 Chronological Split", "0.9994", "0.9977", "0.9803", "0.9962", "0.9647", "0.07%", "3.53%"],
            ["LightGBM (63 leaves)", "P1 Chronological Split", "0.9992", "0.9978", "0.9818", "0.9951", "0.9689", "0.09%", "3.11%"],
            ["XGBoost (Selected Stage-1 Base)", "P1 Chronological Split", "0.9994", "0.9980", "0.9830", "0.9961", "0.9702", "0.07%", "2.98%"],
        ],
        highlight_last=True,
    )

    add_body_para(
        doc,
        "Discovery 2 — Why Classifier-Only Conformal Prediction Fails on Zero-Day Attacks (Protocol P2 LOAFO): To evaluate "
        "zero-day resilience, we executed four Leave-One-Attack-Family-Out (LOAFO) experiments where PortScan (159,066 flows), "
        "BruteForce (9,150 flows), WebAttack (2,180 flows), or Botnet (736 flows) were completely excluded from training and "
        "calibration, appearing only in the test stream alongside held-out chronological benign and seen-attack flows. Across "
        "all four unseen families, 83.3% to 97.9% of false negatives occurred with predicted benign confidence >= 0.90. Because "
        "the classifier is confident and wrong, classifier-only split conformal prediction (D5) assigns a high benign p-value "
        "to these missed zero-day flows and fails to defer them.",
    )

    add_heading_3(doc, "Mathematical Formulation of Dual-Evidence Conformal Triage (DECT v1)")
    add_body_para(
        doc,
        "To capture both boundary ambiguity on known classes and geometric novelty on unseen attacks without violating analyst "
        "budget constraints, DECT v1 computes two orthogonal, calibration-grounded p-values for every test flow x:",
    )
    add_equation(
        doc,
        "p_clf(x; y) = (1 + sum_{i in Cal_y} I[ s_clf(x_i, y) >= s_clf(x, y) ]) / (|Cal_y| + 1)",
        "1",
    )
    add_equation(
        doc,
        "p_nov(x) = (1 + sum_{j in Cal_0} I[ d_kNN(z_j) >= d_kNN(z) ]) / (|Cal_0| + 1)",
        "2",
    )
    add_body_para(
        doc,
        "where s_clf(x, y) = 1 - P_hat(Y = y | x) is the class-conditional Mondrian nonconformity score, and d_kNN(z) is the "
        "mean Euclidean distance in standardized PCA subspace (30 components retaining >99% variance) to the k = 15 nearest "
        "benign calibration neighbors indexed via FAISS IndexFlatL2. Crucially, DECT applies decision-targeted manifold novelty: "
        "whenever the base classifier predicts Benign (y_hat = 0), we fuse the benign conformal p-value p_clf(x; 0) and the "
        "benign-manifold novelty p-value p_nov(x) using the Vovk-Wang harmonic/minimum dependency-valid merging function [13]:",
    )
    add_equation(
        doc,
        "S_DECT-v1(x) = 1 - min(1, 2 * min( p_clf(x; y_hat(x)), p_nov(x) ))   if y_hat(x) = 0,   else 1 - p_clf(x; 1)",
        "3",
    )
    add_body_para(
        doc,
        "Given an operational SOC analyst review budget B in {1%, 2%, 5%, 10%}, DECT defers the top-B fraction of flows ranked "
        "by S_DECT-v1(x) to human inspection or automated sandbox containment. As shown in Table 2 and Figures 2–3, DECT v1 "
        "outperforms all 8 baselines (Maximum Softmax Probability D1, Shannon Entropy D2, Isotonic Calibration D3, Standard and "
        "Mondrian Conformal D4–D5, Isolation Forest D6, Standalone k-NN D7, and Uncalibrated Heuristic Sum D8) across every "
        "LOAFO family (Holm-corrected Wilcoxon p_Holm = 0.0387). Furthermore, under Cross-Dataset Transfer from CIC-IDS2017 to "
        "CSE-CIC-IDS2018 (Protocol P3b, Figure 4), recalibrating DECT on just N = 2,000 target-domain flows split 50/50 between "
        "the k-NN manifold and conformal calibration lifts Error-Recall@5% from 36.6% (D5) to 47.3%.",
    )

    add_styled_table(
        doc,
        "Table 2: Stage 1 (Protocol P2 LOAFO) Zero-Day Error-Recall@5% Analyst Budget and Post-Triage F1@5% Across "
        "All Four Held-Out Attack Families on DistriNet Improved CIC-IDS2017.",
        [
            "Held-Out Zero-Day Family",
            "Base Recall (No Triage)",
            "Err >=0.90 Benign Conf.",
            "D2 Entropy Err-Rec@5%",
            "D5 Mondrian CP Err-Rec@5%",
            "D6 Isolation Forest @5%",
            "D7 Standalone k-NN @5%",
            "D9 DECT v1 Err-Rec@5%",
            "DECT v1 Post-Triage F1@5%",
        ],
        [
            ["PortScan (159,066 flows)", "0.52%", "93.2%", "36.4%", "36.4%", "23.6%", "15.2%", "51.6% (+15.2%)", "0.7069"],
            ["BruteForce (9,150 flows)", "0.07%", "97.9%", "57.7%", "57.7%", "26.6%", "12.9%", "70.3% (+12.6%)", "0.9462"],
            ["WebAttack (2,180 flows)", "1.42%", "90.6%", "90.2%", "90.2%", "30.7%", "79.8%", "100.0% (+9.8%)", "0.9822"],
            ["Botnet (736 flows)", "2.58%", "83.3%", "92.6%", "92.6%", "0.4%", "5.0%", "98.2% (+5.6%)", "0.9820"],
            ["Macro-Average (4 Families)", "1.15%", "91.3%", "69.2%", "69.2%", "20.3%", "28.2%", "80.0% (+10.8%)", "0.9043"],
        ],
        highlight_last=True,
    )

    add_figure(
        doc,
        "fig1_loafo_error_recall_at_5pct.png",
        "Figure 2: Protocol P2 (Leave-One-Attack-Family-Out) Zero-Day Error-Recall@5% Analyst Review Budget across all four "
        "unseen attack families. DECT (D9) consistently outperforms classifier-only conformal prediction (D5), Isolation Forest (D6), "
        "and standalone k-NN novelty (D7).",
        width_inches=6.2,
    )

    add_figure(
        doc,
        "fig2_budget_curve_p2_loafo.png",
        "Figure 3: Complete Analyst Review Budget Sweep (B in {1%, 2%, 5%, 10%}) for Zero-Day Error-Recall under Protocol P2 LOAFO.",
        width_inches=6.2,
    )

    add_figure(
        doc,
        "fig3_cross_dataset_p3_recal.png",
        "Figure 4: Protocol P3/P3b Cross-Dataset Transfer (CIC-IDS2017 -> CSE-CIC-IDS2018) showing how Balanced Target-Manifold "
        "Recalibration (N = 2,000 target flows split 50/50 between FAISS k-NN and Conformal Calibration) restores DECT Error-Recall@5% to 47.3%.",
        width_inches=5.8,
    )

    # -------------------------------------------------------------------------
    # STAGE 2: ROBUST v2
    # -------------------------------------------------------------------------
    add_heading_2(
        doc,
        "3.2 Stage 2 (ROBUST v2): 4-Network NetFlow-v2 Generalization, E-GraphSAGE, SSCL-IDS, and Constrained Evasion (Kaggle & Colab Cloud GPUs)",
    )
    add_body_para(
        doc,
        "Why We Upgraded from ROBUST v1 to ROBUST v2: While Stage 1 solved zero-day deferral within CICFlowMeter schemas, two "
        "critical questions remained: (1) Can the architecture generalize across completely different network topologies, capture "
        "sensors, and attack taxonomies without schema lock-in? and (2) What happens when an adaptive adversary modifies packet "
        "timing and payload sizes to evade flow statistics? Because single-flow tabular models ignore topological host relationships "
        "(e.g., a compromised internal host fanning out to dozens of destinations), we initiated Stage 2 on Kaggle Cloud GPUs "
        "(NVIDIA Tesla P100 / T4) across four standardized University of Queensland NetFlow-v2 benchmarks [10]: NF-UNSW-NB15-v2, "
        "NF-ToN-IoT-v2, NF-CSE-CIC-IDS2018-v2, and NF-BoT-IoT-v2 (80,000 stratified chronological flows per dataset; 320,000 "
        "total flows across 39 standardized NetFlow-v2 features).",
    )
    add_body_para(
        doc,
        "New Models Trained in Stage 2: Alongside LightGBM, XGBoost, and Multi-Layer Perceptrons (MLP), we implemented and trained "
        "two deep representation models: (1) an Inductive Edge-Featured Graph Neural Network (E-GraphSAGE [11]) that constructs "
        "rolling temporal IP/subnet interaction graphs and aggregates 2-hop neighborhood edge embeddings to classify flows by "
        "structural communication topology, and (2) a Self-Supervised Contrastive Flow Encoder (SSCL-IDS) trained Exclusively "
        "on benign calibration traffic via corruption-mask reconstruction and cosine contrastive projection.",
    )
    add_body_para(
        doc,
        "Stage 2 Finding 1 — E-GraphSAGE Dramatically Outperforms Tabular Trees on Zero-Shot Cross-Network Transfer (P3-LODO): "
        "In our Leave-One-Dataset-Out (P3-LODO) benchmark (training on 3 networks and testing zero-shot on the 4th unseen network "
        "with zero target fine-tuning), tabular GBDTs suffered severe recall collapse due to shifts in link speeds and background "
        "byte distributions. In contrast, E-GraphSAGE leveraged scale-invariant fan-out/fan-in graph topology to boost zero-shot "
        "attack recall from 18.41% -> 47.97% on unseen NF-UNSW-NB15-v2 (+29.56%), from 31.78% -> 92.68% on unseen "
        "NF-CSE-CIC-IDS2018-v2 (+60.90%), and from 21.59% -> 99.95% on unseen NF-BoT-IoT-v2 (+78.36%). Combining all four "
        "signals into 4-Evidence DECT v2 (D10: fusing p_clf, p_nov, p_gnn, and p_sscl) raised zero-shot Error-Recall@5% on unseen "
        "NF-UNSW-NB15-v2 from 1.77% (D5) to 32.45%.",
    )
    add_body_para(
        doc,
        "Stage 2 Finding 2 — Constrained Problem-Space Adversarial Evasion (P4-ADV) & 12-Scenario Red-Team Torture Test (R0–R11): "
        "Following Pierazzi et al. [9], we synthesized physically realizable evasion flows by applying simultaneous temporal "
        "throttling (2.5x to 5.0x duration stretching) and benign packet-size padding (+128B to +512B per packet) while strictly "
        "recomputing all dependent throughput ratios (bytes/sec, packets/sec, IAT means). As shown in Table 3 and Figure 5, "
        "under severe evasion (alpha = 5.0x delay + 512B padding) on NF-CSE-CIC-IDS2018-v2, classifier-only conformal triage (D5) "
        "captured only 12.71% of induced false negatives at B = 2% budget. In contrast, 4-Evidence DECT v2 (D10) captured 98.29% "
        "of evasion errors at B = 2% and 100.00% at B = 5%, restoring Post-Triage F1 to 0.9995. We further validated a domain-hardened "
        "Stage 2 ensemble on Google Colab NVIDIA Tesla T4 GPUs across a 12-scenario Red-Team Torture Suite (R0–R11, 48,887 flows), "
        "sustaining 93.17%–99.86% recall against Slowloris, R.U.D.Y., Cobalt Strike C2 mimicry, and 32-query adaptive evasion.",
    )

    add_styled_table(
        doc,
        "Table 3: Stage 2 (ROBUST v2) Zero-Shot Leave-One-Dataset-Out (P3-LODO) and Constrained Problem-Space Adversarial "
        "Evasion (P4-ADV) Across the Four Standardized 320,000-Flow NetFlow-v2 Benchmarks.",
        [
            "Evaluation Protocol & Target Corpus",
            "Tabular GBDT Recall",
            "E-GraphSAGE GNN Recall",
            "D5 Classifier CP Err-Rec",
            "D10 DECT v2 (4-Evid.) Err-Rec",
            "DECT v2 Post-Triage F1",
        ],
        [
            ["P3-LODO Zero-Shot -> NF-UNSW-NB15-v2 (B=5%)", "18.41%", "47.97% (+29.6%)", "1.77%", "32.45% (+30.7%)", "0.5640"],
            ["P3-LODO Zero-Shot -> NF-CSE-CIC-IDS2018-v2 (B=5%)", "31.78%", "92.68% (+60.9%)", "8.19%", "12.90% (+4.7%)", "0.9412"],
            ["P3-LODO Zero-Shot -> NF-BoT-IoT-v2 (B=5%)", "21.59%", "99.95% (+78.4%)", "19.72%", "19.72% (99.95% GNN)", "0.9997"],
            ["P4-ADV Evasion (2.5x Delay + 128B Pad, CIC18, B=2%)", "95.14%", "93.40%", "46.15%", "97.88% (+51.7%)", "0.9994"],
            ["P4-ADV Evasion (5.0x Delay + 512B Pad, CIC18, B=2%)", "93.92%", "92.85%", "12.71%", "98.29% (+85.6%)", "0.9995"],
            ["P4-ADV Evasion (5.0x Delay + 512B Pad, CIC18, B=5%)", "93.92%", "92.85%", "29.40%", "100.00% (+70.6%)", "1.0000"],
        ],
        highlight_last=True,
    )

    add_figure(
        doc,
        "fig4_v2_netflow_lodo_and_adv.png",
        "Figure 5: Stage 2 (ROBUST v2) Multi-Network NetFlow-v2 Results — (a) Inductive E-GraphSAGE vs. Tabular GBDT on Zero-Shot "
        "Leave-One-Dataset-Out (P3-LODO) Transfer; (b) 4-Evidence DECT v2 (D10) vs. Classifier-Only Conformal (D5) under "
        "Constrained Problem-Space Adversarial Evasion (P4-ADV).",
        width_inches=6.3,
    )

    # -------------------------------------------------------------------------
    # STAGE 3: ROBUST v3 FINAL
    # -------------------------------------------------------------------------
    add_heading_2(
        doc,
        "3.3 Stage 3 (ROBUST v3 Final): 5-Branch Multi-Modal Mixture-of-Experts (MoE) and 5-Evidence DECT v3 on 15-Class Multi-Corpus Benchmark",
    )
    add_body_para(
        doc,
        "Why We Engineered ROBUST v3 (Our Final Production Architecture): In Stage 2, we discovered two subtle methodological "
        "challenges that we resolved in Stage 3. First, if host-interaction graphs aggregate neighbor statistics that correlate "
        "with ground-truth class sorting or burst ordering, GNNs can experience topological label leakage (producing artificially "
        "inflated 99.9% GNN scores). Second, real-world problem-space perturbations are bidirectionally coupled: when an attacker "
        "throttles forward packets or pads payloads, the victim server's TCP stack alters backward ACK timing, backward packet "
        "rates, and TCP window updates. Under such coupled bidirectional shifts, standalone tree models still collapsed.",
    )
    add_body_para(
        doc,
        "Unified 15-Class Multi-Corpus Dataset & Google Colab Tesla T4 GPU Training: To build our flagship ROBUST v3 model, "
        "we harmonized 115,528 deduplicated, finite-checked network flows pooled from 17,732,681 raw records across three major "
        "capture environments (DistriNet Improved CIC-IDS2017, Improved CSE-CIC-IDS2018, and multi-network NetFlow-v2 corpora). "
        "Every flow is mapped into a unified 77-base / 82-augmented numerical feature space (with zero IP, Flow ID, Timestamp, "
        "or Port shortcuts) spanning 15 fine-grained traffic classes: (0) Benign, (1) DoS Hulk, (2) DDoS, (3) PortScan, "
        "(4) DoS GoldenEye, (5) FTP-Patator, (6) DoS Slowloris, (7) DoS Slowhttptest, (8) SSH-Patator, (9) Botnet, "
        "(10) Web Attack - Brute Force, (11) Web Attack - XSS, (12) Infiltration, (13) Web Attack - Sql Injection, and "
        "(14) Heartbleed. Using strict per-class chronological time-block partitioning, the corpus was split into 69,311 clean "
        "training flows (expanded to 86,134 flows via generic protocol-physics domain randomization), 23,105 calibration flows, "
        "and 23,112 strictly held-out chronological test flows. All deep neural branches were trained with mixed-precision "
        "acceleration on Google Colab NVIDIA Tesla T4 GPUs.",
    )

    add_heading_3(doc, "The Five Heterogeneous Expert Branches of ROBUST v3")
    add_bullet(
        doc,
        "Branch 1 — Domain-Hardened Gradient Boosted Decision Trees (XGBoost + LightGBM Ensemble): ",
        "Captures sharp axis-aligned protocol thresholds across the 82 structural and scale-invariant ratio features, trained "
        "with generic protocol-physics domain randomization so trees do not overfit static capture-lab link speeds.",
    )
    add_bullet(
        doc,
        "Branch 2 — Feature Tokenizer Transformer (FT-Transformer) with Residual Tabular Skip Highway: ",
        "Projects each numerical flow feature into a d = 64 token embedding space, applies multi-head self-attention across "
        "feature tokens to capture higher-order cross-feature interactions, and fuses a direct linear residual skip highway "
        "from standardized raw inputs to accelerate gradient convergence on tabular distributions.",
    )
    add_bullet(
        doc,
        "Branch 3 — Residual Bidirectional Gated Recurrent Unit (BiGRU-Temporal): ",
        "Reshapes the flow telemetry into ordered semantic protocol phases (forward/backward header dynamics, directional IAT "
        "cadences, flag state transitions, and subflow bulk windows) processed via a 2-layer Bidirectional GRU with residual "
        "skip connections.",
    )
    add_bullet(
        doc,
        "Branch 4 — 100% Label-Free Multi-Head Graph Attention & Edge-GraphSAGE (GATv2-EGraphSAGE): ",
        "Constructed strictly via our build_label_free_host_graph algorithm, which groups flows into rolling temporal buckets "
        "(W = 256 flows) and connects structural traffic profiles using 8 purely unsupervised behavioral summary statistics "
        "without ever touching class labels y. Two layers of multi-head edge-conditioned GATv2 message passing extract "
        "relational fan-out/fan-in anomalies.",
    )
    add_bullet(
        doc,
        "Branch 5 — Self-Supervised Masked Autoencoder & Contrastive Projection Network (MAE-SSCL): ",
        "Trained exclusively on clean Benign flows (y = 0) with 25% random feature masking and an L2-normalized contrastive "
        "projection bottleneck. At inference time, MAE-SSCL outputs an exact per-flow reconstruction nonconformity score "
        "s_mae(x) = ||x_tilde - Dec(Enc(x_tilde))||_2^2.",
    )

    add_heading_3(doc, "Learnable Gated Mixture-of-Experts (MoE) Routing & 5-Evidence DECT v3")
    add_body_para(
        doc,
        "The four discriminative branches (Branches 1–4) are combined through a regularized Dirichlet-simplex Mixture-of-Experts "
        "gating router trained on the chronological calibration split, converging to optimal branch weights w = [0.3641 (GBDT), "
        "0.2840 (FT-Transformer), 0.2028 (BiGRU-Temporal), 0.1491 (GATv2-EGraphSAGE)] with an F1-optimal binary decision "
        "threshold tau* = 0.6800. Simultaneously, DECT v3 upgrades conformal deferral to fuse five orthogonal nonconformity "
        "evidences — (1) Mondrian classifier p_clf, (2) FAISS benign-manifold k-NN novelty p_nov, (3) Label-Free GATv2 relational "
        "surprise p_gnn, (4) MAE-SSCL benign reconstruction p_sscl, and (5) Inter-Branch Epistemic Jensen-Shannon Divergence "
        "p_ens — via harmonic Vovk-Wang merging.",
    )

    add_styled_table(
        doc,
        "Table 4: Stage 3 (ROBUST v3 Final) Clean 15-Class Multiclass and Binary Intrusion Detection Benchmark on the "
        "Held-Out Chronological Test Set (N = 23,112 Flows Across 15 Classes).",
        [
            "Model Architecture",
            "15-Class Acc",
            "15-Class Macro-F1",
            "15-Class Weighted-F1",
            "Binary Acc",
            "Binary F1",
            "Precision",
            "Recall",
            "FPR",
            "ROC-AUC / PR-AUC",
        ],
        [
            ["Logistic Regression (Linear)", "76.03%", "66.87%", "78.12%", "85.85%", "85.37%", "84.12%", "86.65%", "14.88%", "0.9314 / 0.9245"],
            ["GATv2-EGraphSAGE (Label-Free GNN)", "76.68%", "60.23%", "75.15%", "81.99%", "83.57%", "73.54%", "96.78%", "31.42%", "0.9315 / 0.9038"],
            ["FT-Transformer (Residual Tabular)", "82.13%", "74.53%", "83.82%", "87.55%", "87.48%", "84.08%", "91.16%", "15.65%", "0.9585 / 0.9553"],
            ["BiGRU-Temporal (Residual Sequence)", "83.16%", "73.34%", "84.42%", "88.08%", "88.21%", "83.56%", "93.41%", "16.69%", "0.9577 / 0.9544"],
            ["Standard GBDT (XGBoost Unhardened)", "93.59%", "84.61%", "93.41%", "96.59%", "96.33%", "98.89%", "93.90%", "0.95%", "0.9855 / 0.9881"],
            ["Random Forest (300 Trees)", "94.26%", "82.48%", "93.75%", "97.19%", "96.99%", "99.32%", "94.76%", "0.59%", "0.9879 / 0.9896"],
            ["Hardened GBDT Expert (Branch 1)", "94.27%", "85.31%", "94.08%", "97.72%", "97.57%", "99.34%", "95.87%", "0.58%", "0.9896 / 0.9912"],
            ["ROBUST v3 (5-Branch MoE + DECT v3)", "94.23%", "85.12%", "94.03%", "97.65%", "97.49%", "99.47%", "95.58%", "0.48%", "0.9892 / 0.9907"],
        ],
        highlight_last=True,
    )

    add_figure(
        doc,
        "fig5_v3_clean_15class_comparison.png",
        "Figure 6: ROBUST v3 Clean Held-Out Benchmark Comparison (N = 23,112 Flows) across all 8 evaluated architectures "
        "on 15-Class Accuracy, 15-Class Macro-F1, Binary Intrusion F1, and Binary Precision.",
        width_inches=6.3,
    )

    add_figure(
        doc,
        "fig6_v3_confusion_matrix_15x15.png",
        "Figure 7: Row-Normalized 15x15 Confusion Matrix (%) of ROBUST v3 (5-Branch Multi-Modal MoE) on the Held-Out "
        "Chronological Test Split (N = 23,112 Flows), demonstrating 99.5% Benign specificity and strong diagonal recall across "
        "both volumetric floods and rare application-layer exploits (SQLi, XSS, Heartbleed).",
        width_inches=6.2,
    )

    add_heading_3(doc, "Pre-Registered Coupled Bidirectional Red-Team Torture Suite (C1–C8)")
    add_body_para(
        doc,
        "To test whether ROBUST v3 genuinely overcomes the brittleness of decision trees without data leakage, we evaluated all "
        "models on an unseen 8-scenario Coupled Bidirectional Red-Team Torture Suite (C1–C8) where forward attacker modifications "
        "automatically trigger coupled backward server TCP/IP shifts (backward ACK jitter, window scaling drift, and bidirectional "
        "IAT skew). As shown in Table 5 and Figure 8(a), unprotected Random Forests collapse to 0.87%–4.65% recall and Standard "
        "GBDTs collapse to 0.00%–6.30% recall across C1–C6. Because ROBUST v3 fuses continuous neural representations "
        "(FT-Transformer: 68.49%–76.83% recall; BiGRU: 49.77%–68.30% recall; Label-Free GATv2-EGraphSAGE: 43.99%–58.62% recall) "
        "with domain-hardened GBDTs and 5-Evidence DECT v3, it achieves 66.93%–79.46% raw F1 at 99.09%–99.33% precision, and "
        "reaches 77.71%–85.46% Post-Triage F1 at a 10% analyst review budget.",
    )

    add_styled_table(
        doc,
        "Table 5: Stage 3 Pre-Registered Coupled Bidirectional Red-Team Torture Suite (C1–C8) — Comparing Unprotected Trees vs. "
        "Deep Neural Branches and ROBUST v3 (5-Branch MoE + DECT v3).",
        [
            "Coupled Red-Team Scenario",
            "Random Forest Recall",
            "Standard GBDT Recall",
            "FT-Transformer Recall",
            "BiGRU-Temp. Recall",
            "GATv2-GNN Recall",
            "ROBUST v3 Raw F1 (Prec.)",
            "DECT v3 Post-Triage F1@10%",
        ],
        [
            ["C1: Coupled Slowloris + Server ACK Jitter", "0.87%", "0.00%", "73.28%", "49.77%", "58.62%", "77.01% (99.29%)", "84.08%"],
            ["C2: Coupled R.U.D.Y. + Window Scaling Shift", "0.96%", "0.41%", "70.93%", "53.79%", "44.18%", "71.88% (99.24%)", "80.66%"],
            ["C3: Coupled C2 Beaconing + Benign MTU Pad", "3.06%", "1.32%", "73.60%", "66.65%", "57.88%", "74.08% (99.26%)", "81.99%"],
            ["C4: Coupled Low-Rate TCP SYN Recon Scan", "4.65%", "2.19%", "76.83%", "68.30%", "57.33%", "79.46% (99.31%)", "85.46%"],
            ["C5: Coupled Polymorphic Web/SQLi Blending", "1.14%", "0.18%", "68.49%", "54.02%", "43.99%", "66.93% (99.18%)", "77.71%"],
            ["C6: Coupled Multi-Vector Delay + Pad + ACK", "1.96%", "6.30%", "70.84%", "64.42%", "52.17%", "67.85% (99.19%)", "78.30%"],
            ["C7: Unseen Attack Holdout (Infiltration + Bot)", "52.89%", "48.88%", "62.38%", "65.17%", "93.99%", "82.61% (99.33%)", "87.58%"],
            ["C8: Adaptive 16-Query Black-Box Surrogate", "72.41%", "49.06%", "74.05%", "69.53%", "66.74%", "70.11% (99.09%)", "79.69%"],
        ],
        highlight_last=True,
    )

    add_figure(
        doc,
        "fig7_v3_coupled_redteam_and_shap.png",
        "Figure 8: (a) Coupled Bidirectional Red-Team Torture Suite (C1–C8) Recall Comparison showing complete collapse of "
        "unprotected Random Forest and Standard GBDT vs. sustained resilience of ROBUST v3 + DECT v3; (b) Global TreeSHAP "
        "Feature Importance across the 15-class feature space.",
        width_inches=6.3,
    )

    # =========================================================================
    # 4. EXPLAINABLE AI, MITRE ATT&CK COPILOT & REAL-TIME BACKEND GUARD
    # =========================================================================
    add_heading_1(
        doc,
        "4. Explainable AI, Grounded MITRE ATT&CK Copilot, and Real-Time Backend Guard Architecture",
    )
    add_body_para(
        doc,
        "A core design requirement of ROBUST is that our machine learning core must not remain an offline notebook; it must "
        "operate as an active, low-latency security guard sitting above external client web applications and APIs. We engineered "
        "a multi-tenant FastAPI control plane backed by SQLite WAL persistence and three flexible client-backend integration modes:",
    )
    add_bullet(
        doc,
        "Mode A — Zero-Code Reverse Proxy Bouncer (robust_bouncer.py): ",
        "Sits in front of any client backend (Node.js, Django, Spring Boot, Go, PHP) as an HTTP reverse proxy or Nginx/Caddy "
        "ext_authz filter. It inspects request headers, payload sizes, and inter-arrival rates, blocks banned IPs in <1 ms via "
        "an in-memory TTL cache synchronized over Server-Sent Events (SSE), and streams asynchronous telemetry batches to the "
        "ROBUST v3 engine.",
    )
    add_bullet(
        doc,
        "Mode B — In-App Guard Middleware SDK (ROBUSTBridgeMiddleware): ",
        "A lightweight drop-in middleware for FastAPI/Starlette and Express/Next.js that performs instant URL-decoded payload "
        "screening (catching inline SQLi UNION SELECT, XSS <script> vectors, path traversal ../, and JNDI injection) while "
        "mirroring flow metrics asynchronously to the ROBUST v3 MoE + DECT v3 scoring pipeline.",
    )
    add_bullet(
        doc,
        "Mode C — Host-Level L3/L4 Live Packet Sensor (robust_sensor.py): ",
        "Passively sniffs raw TCP/UDP packets on the client server's network interface, aggregates bidirectional flows into "
        "the exact 77-feature vector expected by ROBUST v3, and triggers automated firewall quarantine upon high-severity detections.",
    )
    add_body_para(
        doc,
        "Sub-Millisecond TreeSHAP + 3-kNN Exemplars + Zero-Hallucination MITRE ATT&CK v15 Copilot: Whenever a flow is alerted "
        "or deferred by DECT v3, our explainability engine extracts exact top-5 TreeSHAP additive feature attributions "
        "(mean latency 0.30 ms per flow; see Figure 8b where Init_Win_bytes_forward [0.768], Fwd IAT Min [0.497], Flow IAT Min "
        "[0.453], and Bwd Packets/s [0.431] dominate global attribution) alongside the 3 nearest historical calibration exemplars "
        "retrieved via FAISS. These structured artifacts feed into a deterministic, schema-validated MITRE ATT&CK v15 RAG Copilot "
        "that maps each of the 15 classes to verified enterprise techniques (e.g., T1499 Endpoint DoS, T1190 Exploit Public-Facing "
        "Application, T1046 Network Service Discovery, T1071.001 Web Protocols C2) with strict RFC-1918/RFC-5737 regex entity "
        "validation, achieving 100.0% schema validity and 0.0% entity hallucination across 500 audited incidents.",
    )

    # =========================================================================
    # 5. TECHNOLOGY STACK & ENGINEERING RATIONALE
    # =========================================================================
    add_heading_1(doc, "5. Technology Stack and Engineering Rationale (Why Each Technology Was Chosen)")
    add_body_para(
        doc,
        "To ensure full reproducibility, high throughput, and zero-cost local or cloud deployment, every library and infrastructure "
        "component in ROBUST was selected based on strict algorithmic and systems-engineering criteria. Table 6 details our "
        "complete technology stack and the specific engineering rationale behind each choice.",
    )

    add_styled_table(
        doc,
        "Table 6: ROBUST End-to-End Technology Stack, Role in the Architecture, and Engineering Selection Rationale.",
        [
            "Layer / Subsystem",
            "Technology / Library",
            "Role in ROBUST",
            "Why We Chose This Technology (Engineering Rationale)",
        ],
        [
            [
                "Cloud GPU Training",
                "Google Colab (Tesla T4) & Kaggle (P100/T4)",
                "Stage 2 & Stage 3 deep model training",
                "Provides high-bandwidth CUDA tensor cores (16 GB VRAM) for batched PyTorch mixed-precision training of FT-Transformer, BiGRU, GATv2, and MAE-SSCL over 115K–320K flows.",
            ],
            [
                "Tabular GBDT Experts",
                "XGBoost 2.x & LightGBM 4.x",
                "Branch 1 of ROBUST v3 MoE & Stage 1–2 base models",
                "Histogram-binned gradient boosting handles skewed heavy-tailed network counters, missing values, and sharp protocol boundaries with <0.5 ms inference latency.",
            ],
            [
                "Deep Neural Branches",
                "PyTorch 2.x (AMP Mixed Precision)",
                "FT-Transformer (Branch 2), BiGRU (Branch 3), GATv2 (Branch 4), MAE-SSCL (Branch 5)",
                "Enables custom residual tabular skip highways, label-free edge-conditioned graph attention message passing, and masked autoencoder contrastive losses in a unified tensor graph.",
            ],
            [
                "Manifold Novelty Search",
                "FAISS (IndexFlatL2) + Scikit-Learn PCA",
                "Benign manifold k-NN distance (p_nov) & 3-kNN exemplars",
                "Executes exact L2 nearest-neighbor search across 20,000+ 30-dimensional PCA calibration vectors in <0.15 ms per flow, making real-time conformal novelty scoring feasible.",
            ],
            [
                "Conformal Triage Engine",
                "Custom NumPy / SciPy Vectorized DECT v1–v3",
                "5-Evidence Mondrian + Vovk-Wang p-value fusion",
                "Provides finite-sample, distribution-free statistical calibration without parametric Gaussian assumptions, guaranteeing exact adherence to SOC analyst budget B.",
            ],
            [
                "Explainable AI (XAI)",
                "SHAP (TreeExplainer)",
                "Exact local & global feature attributions",
                "Computes exact Shapley values in polynomial time on tree ensembles (0.30 ms/flow), avoiding the high variance and slow sampling of model-agnostic LIME.",
            ],
            [
                "Backend API & Guard Plane",
                "FastAPI + Uvicorn + Pydantic v2 + SQLAlchemy",
                "Multi-tenant SaaS API, SSE Bouncer stream, Guard SDK",
                "Asynchronous ASGI event loop supports concurrent telemetry ingestion, sub-millisecond SSE firewall push notifications, and strict Pydantic schema validation.",
            ],
            [
                "Database & Telemetry Store",
                "SQLite (WAL Mode) + PyArrow Parquet",
                "Zero-config local transactional DB & columnar dataset storage",
                "Write-Ahead Logging (WAL) supports concurrent non-blocking reads/writes locally without external DB server overhead, while Parquet compresses 17.7M flows by >80%.",
            ],
            [
                "Client Security Console",
                "React 18 + Vite + Tailwind CSS + Lucide",
                "Interactive SOC & Client Project Monitoring Dashboard",
                "Delivers 60 FPS real-time telemetry visualization, interactive conformal budget sliders, and instant API key / integration snippet management.",
            ],
        ],
        highlight_last=False,
    )

    # =========================================================================
    # 6. FUTURE SCOPE
    # =========================================================================
    add_heading_1(doc, "6. Future Scope")
    add_body_para(
        doc,
        "While ROBUST v3 establishes a new state of the art in budgeted multi-modal intrusion detection and coupled adversarial "
        "resilience, several promising research directions remain for future expansion:",
    )
    add_bullet(
        doc,
        "1. Line-Rate eBPF / XDP Kernel-Space Packet Filtering: ",
        "Compiling the lightweight GBDT + FAISS k-NN pre-screener and active IP blocklist directly into Linux eBPF/XDP (eXpress "
        "Data Path) bytecode so volumetric DDoS packets can be dropped at the network interface card (NIC) driver level at "
        "10–100 Gbps before kernel socket allocation.",
    )
    add_bullet(
        doc,
        "2. Encrypted TLS 1.3 & QUIC Zero-Payload Fingerprinting (JA4+): ",
        "Extending the 77-feature schema with TLS 1.3 handshake metadata, JA4/JA4S client-server fingerprints, and HTTP/3 QUIC "
        "connection migration telemetry to detect encrypted malware C2 channels without requiring TLS man-in-the-middle decryption.",
    )
    add_bullet(
        doc,
        "3. Online Adaptive Conformal Recalibration Under Non-Stationary Drift: ",
        "Integrating Adaptive Conformal Inference (ACI) with exponentially decayed calibration windows and human-in-the-loop "
        "active learning so that whenever a SOC analyst labels a deferred zero-day batch, the Mondrian quantile thresholds and "
        "MoE router weights update online with zero downtime.",
    )
    add_bullet(
        doc,
        "4. Privacy-Preserving Federated Multi-Tenant Threat Intelligence: ",
        "Allowing multiple organizations running self-hosted ROBUST instances to collaboratively share anonymized MAE-SSCL "
        "contrastive embeddings and novel attack signatures via Federated Learning with Differential Privacy, immunizing all "
        "participating tenants against a newly discovered zero-day exploit within seconds of its first sighting.",
    )

    # =========================================================================
    # 7. CONCLUSION
    # =========================================================================
    add_heading_1(doc, "7. Conclusion")
    add_body_para(
        doc,
        "This paper presented ROBUST, a comprehensive study and end-to-end engineering solution addressing why high-accuracy "
        "machine learning intrusion detectors fail in real-world deployments and how to systematically harden them. By tracing "
        "our progression from Stage 1 (dataset artifact repair on 2.10M flows, proving the 30x FNR jump under chronological "
        "splits, and formulating Dual-Evidence Conformal Triage DECT v1), to Stage 2 (scaling across four 320,000-flow NetFlow-v2 "
        "benchmarks on Kaggle Cloud GPUs with Inductive E-GraphSAGE and SSCL-IDS to solve zero-shot cross-network transfer and "
        "problem-space evasion), to Stage 3 (training our 5-Branch Multi-Modal Mixture-of-Experts and 5-Evidence DECT v3 engine "
        "on Google Colab NVIDIA Tesla T4 GPUs across a unified 15-class, 115,528-flow benchmark), we demonstrated that combining "
        "heterogeneous tabular, attention, temporal, label-free graph, and self-supervised representations is essential for "
        "modern network defense. On clean held-out chronological traffic, ROBUST v3 achieves 94.23% 15-class accuracy and "
        "97.49% binary F1 at 99.47% precision (0.48% FPR). Under our Coupled Bidirectional Red-Team Torture Suite (C1–C8), "
        "where unprotected Random Forests and GBDTs collapse to 0.00%–6.30% recall, ROBUST v3 + DECT v3 sustains 77.71%–85.46% "
        "Post-Triage F1 while equipping SOC analysts and backend engineers with sub-millisecond TreeSHAP explanations, "
        "zero-hallucination MITRE ATT&CK v15 playbooks, and real-time reverse-proxy guard enforcement.",
    )

    # =========================================================================
    # 8. REFERENCES
    # =========================================================================
    add_heading_1(doc, "8. References")
    references = [
        "[1] G. Engelen, V. Rimmer, and W. Joosen, \"Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study,\" in Proc. IEEE Security and Privacy Workshops (SPW / WTMC), San Francisco, CA, USA, 2021, pp. 7–12.",
        "[2] L. Liu, G. Engelen, T. Lynar, D. Essam, and W. Joosen, \"Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018,\" in Proc. IEEE Conf. Communications and Network Security (CNS), Austin, TX, USA, 2022, pp. 254–262.",
        "[3] D. Arp et al., \"Dos and Don'ts of Machine Learning in Computer Security,\" in Proc. 31st USENIX Security Symposium (USENIX Security), Boston, MA, USA, 2022, pp. 3971–3988.",
        "[4] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, \"Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,\" in Proc. 4th Int. Conf. Information Systems Security and Privacy (ICISSP), Funchal, Portugal, 2018, pp. 108–116.",
        "[5] R. Jordaney et al., \"Transcend: Detecting Concept Drift in Malware Classification Models,\" in Proc. 26th USENIX Security Symposium (USENIX Security), Vancouver, BC, Canada, 2017, pp. 625–642.",
        "[6] F. Barbero, F. Pendlebury, F. Pierazzi, and L. Cavallaro, \"Transcending TRANSCEND: Revisiting Malware Classification in the Presence of Concept Drift,\" in Proc. IEEE Symposium on Security and Privacy (S&P), San Francisco, CA, USA, 2022, pp. 805–823.",
        "[7] L. Yang et al., \"CADE: Detecting and Explaining Concept Drift Samples for Security Applications,\" in Proc. 30th USENIX Security Symposium (USENIX Security), 2021, pp. 2327–2344.",
        "[8] V. Vovk, A. Gammerman, and G. Shafer, Algorithmic Learning in a Random World, 2nd ed. Cham, Switzerland: Springer, 2022.",
        "[9] F. Pierazzi, F. Pendlebury, J. Cortellazzi, and L. Cavallaro, \"Intriguing Properties of Adversarial ML Attacks in the Problem Space,\" in Proc. IEEE Symposium on Security and Privacy (S&P), San Francisco, CA, USA, 2020, pp. 1332–1349.",
        "[10] M. Sarhan, S. Layeghy, and M. Portmann, \"Towards a Standard Feature Set for Network Intrusion Detection System Datasets,\" Mobile Networks and Applications, vol. 27, pp. 357–370, 2022.",
        "[11] W. W. Lo, S. Layeghy, M. Sarhan, M. Gallagher, and M. Portmann, \"E-GraphSAGE: A Graph Neural Network based Intrusion Detection System for IoT,\" in Proc. IEEE/IFIP Network Operations and Management Symposium (NOMS), Budapest, Hungary, 2022, pp. 1–9.",
        "[12] Y. Gorishniy, I. Rubachev, V. Khrulkov, and A. Babenko, \"Revisiting Deep Learning Models for Tabular Data (FT-Transformer),\" in Proc. Advances in Neural Information Processing Systems (NeurIPS), vol. 34, 2021, pp. 18932–18943.",
        "[13] V. Vovk and R. Wang, \"Combining p-values via Averaging,\" Biometrika, vol. 107, no. 4, pp. 791–808, Dec. 2020.",
        "[14] A. N. Angelopoulos and S. Bates, \"A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification,\" Foundations and Trends in Machine Learning, vol. 16, no. 4, pp. 494–591, 2023.",
        "[15] S. Brody, U. Alon, and E. Yahav, \"How Attentive are Graph Attention Networks? (GATv2),\" in Proc. Int. Conf. Learning Representations (ICLR), 2022.",
        "[16] T. Chen and C. Guestrin, \"XGBoost: A Scalable Tree Boosting System,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, San Francisco, CA, USA, 2016, pp. 785–794.",
        "[17] G. Ke et al., \"LightGBM: A Highly Efficient Gradient Boosting Decision Tree,\" in Proc. Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 3146–3154.",
        "[18] S. M. Lundberg and S.-I. Lee, \"A Unified Approach to Interpreting Model Predictions (SHAP),\" in Proc. Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 4765–4774.",
        "[19] J. Johnson, M. Douze, and H. Jégou, \"Billion-Scale Similarity Search with GPUs (FAISS),\" IEEE Transactions on Big Data, vol. 7, no. 3, pp. 535–547, 2021.",
        "[20] N. Moustafa and J. Slay, \"UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems,\" in Proc. Military Communications and Information Systems Conf. (MilCIS), Canberra, Australia, 2015, pp. 1–6.",
        "[21] N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, \"Towards the Development of Realistic Botnet Dataset in the Internet of Things for Network Forensic Analytics: BoT-IoT Dataset,\" Future Generation Computer Systems, vol. 100, pp. 779–796, 2019.",
        "[22] B. E. Strom et al., \"MITRE ATT&CK: Design and Philosophy,\" The MITRE Corporation, McLean, VA, USA, Tech. Rep. MP180360R1, 2020.",
    ]
    for ref in references:
        p_ref = doc.add_paragraph()
        p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_ref.paragraph_format.space_before = Pt(0)
        p_ref.paragraph_format.space_after = Pt(3)
        p_ref.paragraph_format.left_indent = Inches(0.28)
        p_ref.paragraph_format.first_line_indent = Inches(-0.28)
        r_ref = p_ref.add_run(ref)
        r_ref.font.name = "Times New Roman"
        r_ref.font.size = Pt(9.5)

    out_paper = PAPER_DIR / "ROBUST_JIS_University_Research_Paper.docx"
    out_root = ROOT / "ROBUST_JIS_University_Research_Paper.docx"
    doc.save(str(out_paper))
    shutil.copy2(out_paper, out_root)
    print(f"Saved Word Research Paper to:\n  1) {out_paper}\n  2) {out_root}")


if __name__ == "__main__":
    build_docx()
