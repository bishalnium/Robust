# ROBUST — Real-Time Zero-Day & Evasion-Resistant Network Intrusion Detection Platform

## 🎯 The Problem It Solves

Traditional AI/ML Network Intrusion Detection Systems (NIDS) look great in lab benchmarks—often claiming **99.9% accuracy**—but fail dangerously when deployed on real production networks and backend APIs:

1. **Benchmark Illusion & Split Leakage:** Lab models trained on random train-test splits memorize burst timing and port shortcuts. On strict chronological time-block splits, XGBoost false-negative rates jump **$30\times$** ($0.10\% \rightarrow 2.98\%$).
2. **Silent High-Confidence Zero-Day Failures:** When facing an unseen attack family (`LOAFO`) or traffic from a different network, supervised classifiers don't act "uncertain"—they misclassify **83.3%–97.9% of novel attacks as `BENIGN` with $\ge 90\%$ confidence**. Standard probability/entropy checks fail silently.
3. **Collapse Under Realistic Problem-Space Evasion:** Attackers slow packet rates, pad payloads, or mimic benign bursts (`Slowloris`, `R.U.D.Y.`, `C2` beaconing), causing coupled shifts in server TCP ACKs and windows. Under our Coupled Bidirectional Red-Team Suite (`C1–C8`), standard Random Forests and GBDTs collapse to **0.00%–6.30% recall**.
4. **Analyst Alert Fatigue & Zero Actionability:** Unsupervised anomaly detectors flood Security Operations Centers (SOCs) with false alarms (forcing **79%–99% deferral** under shift) without explaining *why* a flow was flagged or blocking attacks on live servers.

---

## 🛠️ How ROBUST Solves It

ROBUST replaces fragile single-model detectors with a **multi-modal AI defense + mathematically budgeted conformal triage + live backend guard**:

1. **5-Branch Multi-Modal Ensemble (`ROBUST v3`):** Combines five diverse architectures trained across harmonized multi-corpus traffic (15 attack & benign classes, 77 leak-free flow features) so evasion against one model family is caught by the others:
   - **Domain-Hardened GBDT (`XGBoost` + `LightGBM`)** for sharp protocol boundaries (`94.27%` 15-class accuracy).
   - **Residual `FT-Transformer`** for cross-feature tabular self-attention (`68.5%–76.8%` recall under coupled evasion).
   - **Residual `BiGRU-Temporal`** for packet cadence and directional phase dynamics.
   - **Label-Free `GATv2-EGraphSAGE`** for structural host communication fan-out/fan-in topology (zero label leakage; lifts cross-network zero-shot recall up to **99.95%** on `NF-BoT-IoT-v2`).
   - **Self-Supervised `MAE-SSCL`** trained purely on benign traffic to detect out-of-distribution reconstruction drift.
2. **Budget-Constrained Multi-Evidence Conformal Triage (`DECT`):** Fuses **classifier boundary nonconformity ($p_{\text{clf}}$)**, **FAISS $k$-NN benign-manifold novelty ($p_{\text{nov}}$)**, **graph surprise ($p_{\text{gnn}}$)**, **self-supervised drift ($p_{\text{sscl}}$)**, and **ensemble disagreement ($p_{\text{ens}}$)** using dependency-valid Vovk–Wang merging. Instead of flooding analysts, DECT guarantees deferral stays strictly within a fixed SOC budget **$B \in \{1\%, 2\%, 5\%, 10\%\}$**—capturing up to **98.29%–100%** of evasion errors at $2\text{--}5\%$ budget and sustaining **77.71%–85.46% Post-Triage F1** against coupled evasion (`C1–C8`).
3. **Sub-Millisecond Explainability & Grounded MITRE ATT&CK Copilot:** Pairs every alert with `TreeSHAP` feature drivers (`src/robust/explain/explainer.py`), nearest-neighbor calibration exemplars, and grounded MITRE ATT&CK playbooks (`src/robust/copilot/rag_copilot.py` covering `T1498`, `T1499`, `T1046`, etc.) that never override DECT triage dispositions.
4. **Drop-In Real-Time Backend Protection:** Connects directly to external client applications via the **Guard & Bouncer Middleware** (`ROBUSTBridgeMiddleware` in `src/robust/bridge/middleware.py`), **Live Flow Sensor Agent** (`ROBUSTFlowSensorAgent` in `src/robust/bridge/sensor_agent.py`), and standalone **Protected Client Backend Demo** (`demo_client_backend.py`) with `403 Forbidden` IP blocklist enforcement and HMAC-SHA256 telemetry streaming.

---

## 1. Research Overview & Technical Foundations

**Dual-Evidence Conformal Triage (`DECT v1 -> v3`)** guarantees finite-sample deferral control under a strict, fixed analyst review budget $B \in \{1\%, 2\%, 5\%, 10\%\}$:
- **Evidence A (`p_clf`):** Class-conditional (Mondrian by predicted class $\hat{y}$) classifier nonconformity $p$-value.
- **Evidence B (`p_nov`):** Class-conditional $k$-NN novelty conformal $p$-value in robust-scaled log-PCA subspace (FAISS `IndexFlatL2`), testing whether flow $x$ geometrically resembles historical training flows of class $\hat{y}$.
- **Dependency-Valid Merging (`p_fuse`):** Fuses `p_clf`, `p_nov`, and deep representation $p$-values via Vovk–Wang averaging / Bonferroni merging, which remains statistically valid under arbitrary dependency between signals.

---

## 2. Repository Structure

```text
robust/
├── api/                          # FastAPI backend + SQLite/PostgreSQL SOC persistence
├── dashboard/                    # React + Vite + TypeScript SOC Triage & Forensics UI
├── data/                         # Raw & Parquet-processed datasets (git-ignored)
├── experiments/                  # Master benchmark, ablation, figure & DB seeding scripts
├── kaggle_kernels/               # Remote Kaggle GPU/CPU kernel scripts & metadata
├── paper/                        # IEEE-format LaTeX research paper & bibliography
├── results/                      # Empirical JSON metrics, publication figures & LaTeX tables
├── src/robust/
│   ├── copilot/                  # Grounded Analyst Copilot (MITRE ATT&CK + DECT RAG)
│   ├── data/                     # Leak-free cleaning, deduplication & P0-P3 splitters
│   ├── eval/                     # Error-Recall@B, AURC, Budget-to-Safety & Wilcoxon-Holm tests
│   ├── explain/                  # TreeSHAP feature attribution + k-NN case-based evidence
│   ├── models/                   # LR, RF, XGBoost (CUDA), LightGBM, MLP baselines
│   ├── risk/                     # Operational risk prioritization heuristic
│   ├── triage/                   # DECT (conformal.py, novelty.py, merge.py, policies.py D0-D9)
│   └── utils/                    # Remote Kaggle kernel runner utility
├── tests/                        # Automated pytest suite (leakage + conformal validity + copilot)
├── docker-compose.yml            # Full-stack containerization (Postgres + FastAPI + React)
└── pyproject.toml
```

---

## 3. Quickstart

### Run Automated Unit & Leakage Tests
```powershell
pytest -v
```

### Reproduce All Benchmarks, Figures & Seed the SOC Database
```powershell
python experiments/run_benchmarks_and_seed_db.py
```

### Launch the Full-Stack ROBUST SOC Platform
```powershell
# Terminal 1: Start FastAPI Backend on http://127.0.0.1:8000
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Start React Dashboard on http://127.0.0.1:5173
cd dashboard
npm run dev
```
