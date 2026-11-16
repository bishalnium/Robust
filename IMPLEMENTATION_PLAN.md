# ROBUST v2 — Implementation Plan: A Stronger, Harder-to-Evade Detection Model

> Status: **DRAFT — awaiting approval.** Nothing in this plan has been executed yet.
> Companion docs: [`PROJECT_PLAN_AND_ARCHITECTURE.md`](PROJECT_PLAN_AND_ARCHITECTURE.md) (vision + SaaS product), `paper/robust_dect_paper.tex` (paper).

---

## 0. Honest starting point (what our own tests showed)

| Test | Result | What it means |
|---|---|---|
| Known attacks, same lab (CIC-IDS2017) | 99.9% accuracy | Easy case. The lab attack tools are very uniform. Not a sign of a strong model. |
| Unseen attack family (LOAFO) | 0–1% recall on the new family | The supervised model is blind to anything new. DECT recovers 51–100% of these errors at a 5% review budget. |
| New network (2017 → 2018) | F1 drops to 17.6% | The model learned the 2017 lab, not "attacks" in general. |
| Evasion (features blended toward benign) | Recall 93% → 51% → 18% | Easy to evade. DECT made this *worse*, because evasive flows move toward normal traffic. |
| "Adversarially trained" model | 100% recall | **Not trustworthy.** It was trained and tested on the same synthetic trick, and the trick isn't physically realistic. |

**Goal of v2:** not "never fail" (no detector achieves that; research and industry agree), but:
1. Detect well **across different networks**, not only one lab.
2. Catch **unseen** attacks better.
3. Resist **realistic** evasion attacks, measured honestly.
4. Keep the model compatible with what the product connector can actually collect.

---

## 1. What the research and industry say (sources checked)

| Source | Key finding | How we use it |
|---|---|---|
| Engelen et al. 2021; Liu et al. 2022 (CIC-IDS dataset audits) | CIC-IDS2017/2018 have labelling errors and artifacts; 99%+ scores are inflated. | Already using the corrected DistriNet versions. |
| Arp et al., USENIX Security 2022 ("Dos and Don'ts of ML in Security") | Random splits leak; you need time-based and cross-environment tests. | Already have P1/P2/P3. Extend to leave-one-dataset-out. |
| Sarhan, Layeghy, Portmann (Univ. of Queensland), **NetFlow V2/V3 datasets** | Converted UNSW-NB15, CSE-CIC-IDS2018, ToN-IoT and BoT-IoT into **one shared NetFlow feature schema** (v3 has 53 features including inter-arrival times). Models trained on one dataset can be tested on another. | **Main new data source.** Enables honest cross-network training and testing. |
| SSCL-IDS (IFIP Networking 2024) | Self-supervised contrastive learning on **benign-only** flows generalizes much better to unseen attacks and other datasets than supervised models (reported +27% vs supervised). | New "learned novelty" evidence for DECT. |
| E-GraphSAGE (Lo et al., IEEE NOMS 2022) and follow-ups | Treat hosts as nodes and flows as edges. Graph structure catches scans, botnets and DDoS that single-flow models miss. | Optional graph model (stretch goal). |
| Catillo et al., ARES 2024; Venturi et al. 2024; He & Kim, IEEE COMST 2023 | Most published "adversarial attacks" on NIDS are physically impossible. Realistic attackers can only *add* delay, padding or extra packets to their own traffic. | Rebuild our evasion test with real constraints. |
| Darktrace / Vectra AI (industry NDR) | Combine supervised detection of known tactics with **unsupervised per-entity behavioural baselines** ("pattern of life"), then correlate weak signals into incidents. | Mirrors our design: supervised model plus novelty plus per-host context. |
| Practitioner forums (Reddit r/cybersecurity, r/MachineLearning) | Consensus: CIC-IDS 99% models collapse in production; use macro-F1, time splits and anomaly detection. | Change of reporting metrics. |

---

## 2. Data plan: more datasets, one shared schema

### 2.1 New datasets (all verified to exist on Kaggle today)

| Dataset | Network type | Kaggle source (mirror) | Size |
|---|---|---|---|
| NF-UNSW-NB15-v3 | Mixed enterprise traffic, 9 attack types | `seyhed/nf-unsw-nb15-v3` | 117 MB |
| NF-CSE-CIC-IDS2018-v3 | AWS enterprise network | `seyhed/nf-cicids2018-v3` | 840 MB |
| NF-ToN-IoT-v3 | IoT / industrial IoT | `seyhed/nf-ton-iot-v3` | 454 MB |
| NF-BoT-IoT-v3 | IoT botnet | `seyhed/nf-bot-iot-v3` | 79 MB |
| Bundle of all four (backup) | — | `athena21/netflow-v3-datasets` | 1.5 GB |
| V2 versions (fallback, trusted uploader) | — | `dhoogla/nf*v2` | 0.05–1.9 GB |
| CIC-IoT-2023 (optional extra test set) | 105 IoT devices, 33 attacks | `dhoogla/ciciotdataset2023` | 0.7 GB |

> [!IMPORTANT]
> The v3 Kaggle copies are community mirrors. Step 1 checks row counts, label counts and the column list against the official University of Queensland release and paper before we trust them. If they don't match, we fall back to the V2 datasets from `dhoogla`, which we already rely on.

### 2.2 Why switch the main schema to NetFlow
1. **Cross-network testing becomes possible.** All four datasets share the same features, so we can train on three networks and test on the fourth.
2. **It matches the product.** NetFlow/IPFIX can be exported by routers, firewalls, software probes (softflowd, nProbe, Zeek) and partly by cloud VPC flow logs. The current 82 CICFlowMeter features are hard for a customer's connector to reproduce.
3. **The CIC-IDS2017 work is kept** as Part 1 of the paper (the leakage and DECT results).

### 2.3 Leakage rules carried over
IPs, ports and timestamps are never used as model features. For the graph model, IPs only define which nodes connect; they are not inputs. Deduplication across splits and train-only scaling stay in force.

---

## 3. Model plan: a stronger multi-evidence detector

```mermaid
flowchart LR
    F["NetFlow v3 flow (53 features)"] --> A["1. GBDT ensemble: XGBoost + LightGBM + CatBoost"]
    F --> B["2. FT-Transformer (deep tabular)"]
    F --> C["3. Benign-only contrastive encoder (SSCL-style)"]
    F --> D["4. k-NN novelty (existing)"]
    G["Host graph per time window"] --> E["5. E-GraphSAGE (stretch)"]
    A --> P1["p_clf"]
    B --> P1
    C --> P2["p_ssl"]
    D --> P3["p_nov"]
    E --> P4["p_graph"]
    P1 --> M["DECT v2: Vovk-Wang merge"]
    P2 --> M
    P3 --> M
    P4 --> M
    M --> Q["Alert and triage queue"]
```

| # | Component | Why | Where it runs |
|---|---|---|---|
| 1 | **GBDT ensemble** (XGBoost, LightGBM, CatBoost), tuned with Optuna using **leave-one-dataset-out validation** (not random CV) | Strongest model for known attacks; tuning rewards generalization rather than memorization | Local GPU or Kaggle |
| 2 | **FT-Transformer** (deep tabular model) | A different learning bias from trees, so their errors differ and the ensemble is stronger | Kaggle T4/P100 |
| 3 | **Self-supervised contrastive encoder** trained only on benign traffic | Learns "what normal looks like" without needing attack labels; best published method for unseen attacks | Kaggle |
| 4 | **k-NN novelty** (existing) | Already shown to help on unseen families | Local |
| 5 | **E-GraphSAGE** over the host communication graph (**core component**) | Catches coordinated attacks (scans, botnets, DDoS) that look normal flow by flow | Kaggle or Colab (needs more VRAM than our 4 GB) |
| 6 | **DECT v2**: merge all evidence p-values with Vovk–Wang rules (valid under dependence) | This is the paper's main novelty extension: more evidence types, same statistical guarantee | Local |

---

## 4. Realistic adversarial robustness (replaces the flawed test)

### 4.1 Threat model
The attacker controls only **their own packets**. Realistically they can:
- add delay between packets (inter-arrival time and duration go **up**);
- pad payloads (byte counts go **up**, never down);
- inject extra dummy packets (packet counts go **up**);
- spread an attack over more connections or a longer time (lower rate).

They **cannot** reduce bytes they must send, change the victim's responses, or edit features directly.

### 4.2 Implementation
1. **Constrained perturbation engine:** apply the actions above to primitive quantities, then *recompute* every derived feature (rates, means, standard deviations) so the flow stays physically consistent.
2. **Attack algorithms:**
   - greedy constrained search (cheap);
   - black-box query attack (genetic algorithm or HopSkipJump-style) against the full ensemble;
   - **adaptive attacker** that knows DECT and also tries to keep novelty scores low.
3. **Defense:** adversarial training on **some** perturbation families, then testing on **held-out** families and budgets. This prevents the "100% recall" artifact.
4. **Metrics:** attack success rate versus attacker budget (extra delay in ms, extra bytes, extra packets), plus the attacker's cost (how much slower the attack becomes). An evasion that turns a DDoS into a trickle counts as a partial defensive win.

---

## 5. Evaluation protocol (v2)

| Protocol | Train | Test |
|---|---|---|
| P1 | Earlier time blocks | Later time blocks (per dataset) |
| P2 | All attack families but one | The held-out family (LOAFO) |
| **P3-LODO (new, main)** | 3 of the 4 NetFlow datasets | The 4th dataset (rotate all 4) |
| **P4-ADV (new)** | Clean data plus some perturbation families | Held-out constrained attacks, including the adaptive attacker |

- **Metrics:** macro-F1, per-class recall, false alarms per 10k benign flows, Error-Recall@B, AURC, attack success rate.
- **Statistics:** 5 seeds; paired Wilcoxon tests with Holm correction; bootstrap 95% confidence intervals.
- **Rule:** every number in the paper or dashboard comes from a results JSON file. No hand-written numbers.

---

## 6. Compute plan

| Resource | Status | What I can do with it | Use for |
|---|---|---|---|
| **Kaggle** (CLI, user `bishalchowdhury01`) | **Verified working today.** Kernel push/pull worked, private kernels listed, all datasets above searchable. | Fully automated from here: push a kernel, mount datasets without downloading, run on a free GPU (T4×2 or P100, about 30 GPU-hours/week, 12-hour sessions), pull results back. | **Primary** for heavy runs: FT-Transformer, contrastive encoder, adversarial attacks, LODO grid. |
| **Local RTX 3050 (4 GB) + 16 GB RAM** | Working | Fully automated | Development, unit tests, GBDTs, DECT, small runs. |
| **Google Colab via Google AI Pro** | Google says AI Pro includes about **200 Colab compute units/month** plus faster GPUs (T4/L4); rollout varies by region. Check the Colab "Resources" panel. | **Not automatable from here.** No official Colab CLI or API. I write the notebook; you open it in Colab and click Run; results go to Google Drive and you share the file back. | Fallback if Kaggle quota runs out, and the graph model (L4 has more VRAM). |
| **Google Cloud credits** | `gcloud` CLI is **not installed** | Automatable **if** you install the Google Cloud CLI and log in: I could start a GPU VM or Vertex AI job, run, fetch results and shut it down. | Second fallback; fastest option for the full 5-seed grid. |

**Recommended order:** Kaggle (automatic) → Google Cloud via `gcloud` (automatic, spends credits) → Colab (manual clicks by you).

> [!NOTE]
> The Google AI Pro "research" features (Gemini Deep Research) run in the Gemini app, not in this workspace. You can use them to cross-check papers, but I can't call them from here.

---

## 7. Execution phases and tasks

| Phase | Tasks | Output | Est. time |
|---|---|---|---|
| **A. Data** | A1 download/mount the 4 NF-v3 datasets on Kaggle; A2 verify against the official UQ stats (fall back to V2 if needed); A3 harmonize labels into shared families; A4 dedupe and drop identifiers; A5 leakage tests | `data/processed/nf_v3_*.parquet` (or Kaggle-side), dataset manifest | 1–2 days |
| **B. Baselines on new data** | B1 GBDT ensemble on P1/P2/P3-LODO; B2 report the honest (lower) numbers | `results/metrics/v2_baselines.json` | 1 day |
| **C. Stronger models** | C1 Optuna tuning with LODO validation; C2 FT-Transformer; C3 benign-only contrastive encoder; C4 (stretch) E-GraphSAGE | Trained models and metrics | 3–5 days |
| **D. DECT v2** | D1 add `p_ssl` (and `p_graph`) evidence; D2 Vovk–Wang multi-evidence merge; D3 ablations (each evidence on/off) | `results/metrics/v2_dect.json` | 1–2 days |
| **E. Adversarial** | E1 constrained perturbation engine plus tests; E2 greedy, black-box and adaptive attacks; E3 adversarial training with held-out families; E4 robustness curves | `results/metrics/v2_adversarial.json`, figures | 3–4 days |
| **F. Paper + docs** | Update the paper with a v2 section and the honest results; update both MD files | `paper/`, `*.md` | 2 days |
| **G. Product (later)** | Google sign-in plus email sign-up with verification; multi-project console; API keys; NetFlow connector; per-project dashboards | SaaS features | After the model is final |

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Kaggle v3 mirrors are wrong or incomplete | Verify against UQ stats; fall back to `dhoogla` V2. |
| Cross-dataset scores are low | Expected, and that is a real finding. The paper reports it honestly with DECT's triage gains. |
| 4 GB local VRAM too small for deep models | Run deep and graph models on Kaggle or Colab. |
| Kaggle weekly GPU quota runs out | Switch to Google Cloud credits (needs `gcloud`) or Colab. |
| Adaptive attacker beats every defense | Report attacker cost versus success; it's still a valid and publishable result. |

---

## 9. Decisions (resolved by the user)
1. **NetFlow v3 is the main schema.** CIC-IDS2017 results stay as Part 1 of the paper.
2. **The graph model (E-GraphSAGE) is a CORE component, not a stretch goal.** The paper is written last and adapted to the final results.
3. **Google Cloud credits are a last resort only.** Primary compute is Kaggle (automated) plus Google Colab on 4 AI Pro accounts (manual runs).
4. **Keep all datasets, checkpoints and results** for later use.

### Compute strategy: Kaggle first, Colab as extra capacity
- Roughly 130 Kaggle GPU hours a month versus about 400–650 T4 hours a month across 4 Colab accounts (200 units each; actual balance to be confirmed by the user in each Colab Resources panel).
- Kaggle is automated end to end. Colab needs the user to click Run, so it takes the heaviest jobs (graph model, full multi-seed grid).
- **Resume rule:** every experiment is split into small independent jobs (model x seed x fold). Each job writes its own result file and saves periodic checkpoints. If one platform runs out, only the unfinished job restarts on the other. The same script runs unchanged on Kaggle, Colab and local.
