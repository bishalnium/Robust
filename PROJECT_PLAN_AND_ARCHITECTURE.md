# ROBUST — Master Project Vision, Architecture, Scientific Findings & Full SaaS Product Plan

## 1. Executive Summary: What is ROBUST?

**ROBUST (AI-Powered Network Threat Detection, Novelty-Aware Conformal Triage, and Explainable SOC Platform)** is an enterprise and cloud cybersecurity platform that sits at the **network gateway / server backend entrance (OSI Layers 3 & 4)** to monitor incoming traffic flows, detect active cyber attacks, and help security engineers respond before servers or databases are compromised.

Unlike consumer antivirus software (which scans files on a personal Windows laptop) or simple static firewalls (which only check whether a port like `80` or `443` is open), **ROBUST inspects the behavioral geometry of network traffic entering open server ports**.

---

## 2. Why Does Standard ML Show "99.9% Accuracy" — And Why Is That a Trap?

A central question in modern cybersecurity AI research is:
> *"Why do hundreds of papers on CIC-IDS2017 report 99.9% accuracy, yet real-world Intrusion Detection Systems fail when deployed?"*

Based on recent IEEE/USENIX security audits (Engelen et al., 2021; Liu et al., 2022; Arp et al., 2022) and our own empirical experiments in this repository, **99.9% accuracy happens for three specific reasons**:

1. **Same-Session Random Split Leakage (`P0`):**
   - Benchmark datasets like CIC-IDS2017 were recorded over 5 days in a testbed. When a single attack tool (e.g., `DoS Hulk` or `PortScan`) runs for 30 minutes, it generates 150,000 almost identical flows.
   - If you shuffle the dataset randomly (80% train / 20% test), flows from minute `10:01:02.001` go into Training and flows from `10:01:02.005` go into Testing. The model memorizes the exact testbed session and scores **99.98% accuracy**.
2. **What Happens When We Test Honestly (Our Stress Tests):**
   - **Test A — Full-Dataset Chronological Out-of-Time Split (`P1`):** When we stop shuffling randomly and split by contiguous time blocks on the full 2.1M-row dataset, the missed-attack rate (False Negative Rate) of XGBoost jumps **$30\times$** (from $0.10\%$ to $2.98\%$).
   - **Test B — Unseen / Zero-Day Attack Families (`P2` Leave-One-Attack-Family-Out):** When an attacker launches an attack category that was **not** in the training set (e.g., training on `DoS` and `PortScan`, then getting hit by `BruteForce` or `Botnet`), base XGBoost detection on that new attack collapses to **$0.0\%\text{--}1.0\%$ recall**! Worse, **$83.3\%\text{--}97.9\%$ of those missed attacks are predicted as `BENIGN` with $\ge 90\%$ confidence**.
   - **Test C — Cross-Network Deployment (`P3`: 2017 Network $\rightarrow$ 2018 AWS Enterprise Network):** When a model trained on the 2017 network is deployed zero-shot onto the 2018 network, its F1-score collapses from **$99.9\%$ down to $17.6\%$** (and $0.9\%$ on the raw 2.1M Kaggle split).
   - **Test D — Adversarial Evasion Attacks (Attacker Perturbation, preliminary):** When attack flows' timing/length features are blended toward benign medians, XGBoost attack recall drops from 99.9% to 93.1% / 51.4% / 18.3% (blend α = 0.3 / 0.5 / 0.7). **DECT did NOT help here** — at a 5% budget it captured fewer errors than classifier-only conformal (73.2% vs 90.8% at α=0.3), because evasive flows are pushed *toward* the benign manifold, which defeats a distance-based novelty test. Adversarial training on the same perturbation recipe restored 100% recall, but this is **not** evidence of robustness: train and test used the identical synthetic perturbation, and the perturbation is not physically constrained. A realistic, constrained evaluation is planned in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).

---

## 3. Our Core Scientific Innovation: DECT (Dual-Evidence Conformal Triage)

Because no classifier is 99.9% accurate against unseen attacks, cross-network drift, or adversarial evasion, **ROBUST does not blindly trust the classifier's probability**. Instead, it wraps the classifier in **DECT**:

1. **Evidence A — Mondrian Classifier Conformal $p$-value ($p_{\text{clf}}$):**
   - Measures how close the flow is to the model's decision boundary, calibrated per predicted class.
2. **Evidence B — Decision-Targeted $k$-NN Novelty Conformal $p$-value ($p_{\text{nov}}$):**
   - Uses a FAISS $k$-nearest-neighbor index in `RobustScaler` log-feature space (`src/robust/triage/novelty.py`) to test whether a flow predicted as `BENIGN` actually looks like historical benign traffic, or whether it is a disguised zero-day/evasive attack.
3. **Vovk–Wang Dependency-Valid Fusion ($p_{\text{fuse}}$):**
   - Combines $p_{\text{clf}}$ and $p_{\text{nov}}$ mathematically (`src/robust/triage/merge.py`) and routes the top $B\%$ most suspicious flows to the human security analyst review queue.

---

## 4. Evolution of the Project (What We Built & Added Over Time)

| Stage | Component | Files / Location | Status |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Leakage-Free Data Hygiene & 2017/2018 Harmonization | `src/robust/data/cleaning.py`, `src/robust/data/splits.py` | Completed |
| **Stage 2** | Binary & 7-Class Multiclass Attack Classifiers (`LR`, `RF`, `XGB`, `LGBM`, `MLP`) | `src/robust/models/classifiers.py`, `experiments/stress_test_and_multiclass.py` | Completed |
| **Stage 3** | DECT Engine (`p_clf` + FAISS `p_nov` + Vovk–Wang Merge) | `src/robust/triage/` | Completed |
| **Stage 4** | Preliminary Adversarial Evasion Test & Cross-Dataset Target Recalibration (`P3b`) | `experiments/stress_test_and_multiclass.py`, `experiments/update_p3b.py` | Preliminary (realistic version planned) |
| **Stage 5** | Explainable AI (TreeSHAP + 3-$k$NN Training Exemplars + Risk Scoring) | `src/robust/explain/explainer.py`, `src/robust/risk/scoring.py` | Completed |
| **Stage 6** | Grounded MITRE ATT&CK RAG Analyst Copilot | `src/robust/copilot/rag_copilot.py` | Completed |
| **Stage 7** | Full-Stack SOC Workbench (FastAPI + SQLite/Postgres + React/Vite) | `api/main.py`, `dashboard/src/App.tsx` | Completed |

---

## 5. Full SaaS Product Architecture: How External Users Connect Their Backends ("The Bridge")

To allow real developers and companies to protect their hosted backends (on Render, AWS, Railway, DigitalOcean, or VPS) using **ROBUST**, the platform follows a **Multi-Tenant Cloud SaaS + Lightweight Telemetry Bridge** architecture:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│ Customer's Hosted Backend (e.g., FastAPI / Express / Node on Render or AWS) │
│                                                                             │
│   Incoming User/Attacker Requests (Port 443)                                │
│                 │                                                           │
│                 ▼                                                           │
│   [ ROBUST Bridge Middleware / Sidecar Agent ]                              │
│   - Tracks per-connection duration, packet/chunk counts, byte rates,        │
│     inter-arrival times (IAT), payload sizes, status codes, burst rates     │
│   - Batches flow vectors every 2 seconds and sends via HTTPS + X-API-Key    │
└─────────────────┬───────────────────────────────────────────────────────────┘
                  │  POST /api/v1/ingest (Header: X-ROBUST-Key: rbst_live_...)
                  ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ ROBUST Cloud Platform (Central Backend & SOC Console)                       │
│                                                                             │
│  1. Auth & Tenant Manager:                                                  │
│     - Google OAuth 2.0 Sign-In + Email/Password Sign-Up with OTP/Link       │
│     - Multi-Project Workspace (User -> Projects -> API Keys)                │
│                                                                             │
│  2. Real-Time Detection & DECT Triage Pipeline:                             │
│     - Binary & 7-Class Multiclass XGBoost Prediction                        │
│     - Mondrian Conformal (p_clf) + FAISS Novelty (p_nov) -> Fused Priority  │
│     - TreeSHAP Feature Attribution + MITRE ATT&CK Copilot Playbook          │
│                                                                             │
│  3. Multi-Project React Console (Vercel):                                   │
│     - Project Switcher, API Key Generator, One-Line SDK Integration Snippet │
│     - Live Traffic Stream, Budget-Constrained Triage Queue, Forensics Panel │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Step-by-Step User Journey on the ROBUST Platform
1. **Sign Up / Log In:**
   - A developer visits the ROBUST Web Console and signs in with **Google** or registers with **Email + Verification Code**.
2. **Create a Project:**
   - The user clicks **"New Project"** (e.g., *"My E-Commerce Render API"*), selects their stack (FastAPI / Express / Docker / Linux Gateway), and receives a unique **Project API Key** (`rbst_live_...`).
3. **Install the ROBUST Bridge (2 Lines of Code):**
   - For a hosted web backend (like Render where raw NIC packet capture is locked by the cloud provider), the developer drops in the **ROBUST Bridge Middleware**, which aggregates application-level flow telemetry (request inter-arrival times, header/body byte distributions, burst concurrency, error rates) and streams it to ROBUST.
   - For a dedicated VPS/Cloud VM (AWS EC2 / DigitalOcean), the developer runs the **ROBUST Flow Agent container**, which captures full Layer-3/4 flows directly from the network interface.
4. **Monitor, Triage & Respond:**
   - Each project has its own isolated dashboard showing live incoming flows, multiclass attack predictions (`DoS`, `DDoS`, `PortScan`, `BruteForce`, `WebAttack`, `Botnet`), **DECT Novelty Alerts**, **SHAP explanations**, and **MITRE ATT&CK mitigation commands**.
