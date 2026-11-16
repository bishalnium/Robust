# ROBUST — AI-Powered Network Threat Detection & Dual-Evidence Conformal Triage (DECT)

**Research Paper Title:** *When the Detector Is Confidently Wrong: Novelty-Aware, Budget-Constrained Triage for Flow-Based Intrusion Detection under Distribution Shift*

---

## 1. Overview & Research Contribution

Conventional machine-learning Network Intrusion Detection Systems (NIDS) achieve $>99\%$ accuracy on random splits of datasets like CIC-IDS2017, yet fail silently under **unseen attack families** and **cross-network distribution shift**. Worse, existing uncertainty-deferral methods (including Maximum Softmax Probability and classifier-score conformal deferral) rely solely on the **classifier's own probability score**, which means:
1. Under cross-dataset shift, unconstrained conformal deferral stays safe only by **deferring 79–99% of all traffic** to human analysts — an impossible workload for a real SOC.
2. Under unseen-attack shift, supervised tree ensembles frequently misclassify novel attack families as `BENIGN` **with $>90\%$ confidence**, rendering classifier-only uncertainty blind to these stealth false negatives.

**DECT (Dual-Evidence Conformal Triage)** solves this under a **strict, fixed analyst review budget $B \in \{1\%, 2\%, 5\%, 10\%\}$**:
- **Evidence A (`p_clf`):** Class-conditional (Mondrian by predicted class $\hat{y}$) classifier nonconformity $p$-value.
- **Evidence B (`p_nov`):** Class-conditional $k$-NN novelty conformal $p$-value in robust-scaled log-feature space (FAISS-accelerated), testing whether flow $x$ geometrically resembles historical training flows of class $\hat{y}$.
- **Dependency-Valid Merging (`p_fuse`):** Fuses `p_clf` and `p_nov` via Vovk–Wang averaging / Bonferroni merging, which remains statistically valid under arbitrary dependency between the two signals.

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
