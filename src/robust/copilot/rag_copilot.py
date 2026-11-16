"""Grounded Analyst Copilot (RAG + Structured Telemetry) for ROBUST (Task 6.2).

Provides an explainable, citation-backed incident brief for flows deferred by DECT.
Guardrail: The Copilot NEVER overrides the classifier label or DECT triage disposition.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from robust.explain.explainer import FlowExplanation


KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "id": "MITRE-T1498",
        "family": "DDoS",
        "title": "Network Denial of Service (T1498) & Direct Flood (T1498.001)",
        "tactic": "Impact (TA0040)",
        "indicators": "High forward packets/sec, elevated Flow Bytes/s, uniform packet lengths, short inter-arrival times (IAT), SYN/ACK or UDP flood patterns (e.g., LOIC/HOIC).",
        "playbook": "1. Verify source IP cardinality (single source vs distributed botnet). 2. Inspect upstream router netflow for volumetric saturation. 3. Apply rate-limiting or sinkhole rules if confirmed.",
    },
    {
        "id": "MITRE-T1499",
        "family": "DoS",
        "title": "Endpoint Denial of Service (T1499) — Application/Service Exhaustion",
        "tactic": "Impact (TA0040)",
        "indicators": "Prolonged Flow Duration with high Idle Mean/Max (Slowloris, SlowHTTPTest) or rapid repetitive HTTP GET/POST bursts (DoS Hulk, GoldenEye) keeping sockets open.",
        "playbook": "1. Check web server connection pool utilization and keep-alive timeouts. 2. Inspect HTTP User-Agent and URI repetition. 3. Enforce reverse-proxy connection timeouts.",
    },
    {
        "id": "MITRE-T1046",
        "family": "PortScan",
        "title": "Network Service Discovery (T1046) & Reconnaissance Scanning",
        "tactic": "Discovery (TA0007)",
        "indicators": "Very short Flow Duration, 1-2 forward packets per flow, minimal payload bytes (Fwd Packet Length Max ~ 0-60), high RST Flag Count or SYN-only probes across sequential Dst Ports.",
        "playbook": "1. Aggregate flows by Src IP over a 5-minute window to count distinct destination ports contacted. 2. Check if any probed port subsequently accepted a full handshake.",
    },
    {
        "id": "MITRE-T1110",
        "family": "BruteForce",
        "title": "Brute Force Credential Access (T1110.001 Password Guessing)",
        "tactic": "Credential Access (TA0006)",
        "indicators": "Repeated short-to-medium TCP sessions targeting authentication services (SSH Port 22, FTP Port 21, HTTP login), consistent forward/backward packet ratios (Patator scripts).",
        "playbook": "1. Correlate flow timestamps with authentication logs (sshd / vsftpd / web auth). 2. Check whether any session transitioned to a longer interactive data transfer (successful login).",
    },
    {
        "id": "MITRE-T1190",
        "family": "WebAttack",
        "title": "Exploit Public-Facing Application (T1190) — SQLi, XSS, Web Brute Force",
        "tactic": "Initial Access (TA0001)",
        "indicators": "HTTP/HTTPS traffic with anomalous forward payload lengths (Subflow Fwd Bytes, Fwd Packet Length Std) and variable server response sizes indicative of error-based SQLi or script injection.",
        "playbook": "1. Inspect WAF / reverse-proxy URI query strings and POST bodies for the corresponding flow timestamp. 2. Check database or backend application error logs.",
    },
    {
        "id": "MITRE-T1071",
        "family": "Botnet",
        "title": "Application Layer Protocol C2 (T1071.001) — Botnet Ares / Periodic Beaconing",
        "tactic": "Command and Control (TA0011)",
        "indicators": "Periodic outbound flows with regular Flow IAT Mean and small, fixed-size command-and-control heartbeat payloads between internal hosts and external endpoints.",
        "playbook": "1. Isolate the internal host for endpoint EDR triage. 2. Check DNS query history prior to flow initiation. 3. Block outbound C2 destination IP/domain.",
    },
    {
        "id": "DECT-NOVELTY-SOP",
        "family": "Novelty",
        "title": "DECT Out-of-Distribution & High-Confidence Novelty Triage Protocol",
        "tactic": "SOC Triage Standard Operating Procedure",
        "indicators": "Low novelty conformal p-value (p_nov < 0.05) combined with high classifier confidence (p_clf > 0.20). Indicates traffic whose feature geometry deviates sharply from historical training flows of the assigned class.",
        "playbook": "1. DO NOT auto-close even if predicted BENIGN: supervised tree models frequently misclassify unseen attack families or shifted network traffic with >90% confidence. 2. Compare the flow's top SHAP features against the 3 nearest training neighbors shown in the Forensics panel.",
    },
]


@dataclass
class CopilotBrief:
    """Structured output from the ROBUST Analyst Copilot."""

    headline: str
    evidence_diagnosis: str
    mitre_matches: list[dict[str, str]]
    recommended_actions: list[str]
    narrative: str


class AnalystCopilot:
    """Retrieval-Augmented Analyst Copilot grounded in DECT outputs & MITRE ATT&CK."""

    def __init__(self) -> None:
        self.kb = KNOWLEDGE_BASE
        corpus = [
            f"{doc['family']} {doc['title']} {doc['tactic']} {doc['indicators']} {doc['playbook']}"
            for doc in self.kb
        ]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 2) -> list[dict[str, str]]:
        """Retrieve top_k relevant MITRE ATT&CK / DECT playbook entries."""
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.doc_matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [self.kb[int(i)] for i in top_idx]

    def generate_brief(
        self,
        explanation: FlowExplanation,
        predicted_family: str = "DoS",
    ) -> CopilotBrief:
        """Synthesize a strictly grounded analyst brief citing MITRE ATT&CK and DECT telemetry."""
        shap_str = ", ".join(
            f"{item['feature']}={item['value']:.2f} (SHAP {item['shap_contribution']:+.2f})"
            for item in explanation.top_shap_features[:4]
        )
        nn_fams = [ str(n["family"]) for n in explanation.nearest_neighbors ]
        nn_dist_mean = float(np.mean([float(n["distance"]) for n in explanation.nearest_neighbors])) if explanation.nearest_neighbors else 0.0

        query = f"{predicted_family} {explanation.deferral_reason} {shap_str}"
        retrieved = self.retrieve(query, top_k=2)

        # Always include DECT-NOVELTY-SOP if p_nov < 0.05
        if explanation.p_nov < 0.05 and all(d["id"] != "DECT-NOVELTY-SOP" for d in retrieved):
            retrieved.append(self.kb[-1])

        lbl_str = "ATTACK" if explanation.predicted_label == 1 else "BENIGN"
        headline = (
            f"[DECT Deferred | p_fuse={explanation.p_fuse:.3f}] Predicted {lbl_str} "
            f"({predicted_family}, P(attack)={explanation.prob_attack:.1%})"
        )

        diagnosis = (
            f"Classifier Conformal p_clf={explanation.p_clf:.3f} | "
            f"Feature-Space Novelty p_nov={explanation.p_nov:.3f} "
            f"(mean k-NN distance={nn_dist_mean:.2f} to {nn_fams}). "
            f"{explanation.deferral_reason}"
        )

        actions = []
        for doc in retrieved:
            actions.append(f"[{doc['id']}] {doc['playbook']}")

        narrative = (
            f"Summary: This flow was routed to the human review queue by DECT with fused p-value "
            f"{explanation.p_fuse:.4f}. The base model assigned '{lbl_str}' (attack probability "
            f"{explanation.prob_attack:.1%}), driven primarily by {shap_str} [DECT Telemetry]. "
            f"Conformal evaluation indicates p_clf={explanation.p_clf:.3f} and novelty p_nov={explanation.p_nov:.3f}. "
            f"Matched knowledge base context: {retrieved[0]['title']} [{retrieved[0]['id']}]."
        )

        return CopilotBrief(
            headline=headline,
            evidence_diagnosis=diagnosis,
            mitre_matches=retrieved,
            recommended_actions=actions,
            narrative=narrative,
        )
