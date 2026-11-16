"""Database persistence layer for ROBUST v3 (SQLite local default, PostgreSQL compatible).

Includes:
- users: SaaS authentication table supporting Google OAuth 2.0 and Email + 6-digit OTP verification.
- projects: Multi-project workspace table with unique `rbst_live_...` Bridge API keys and `protection_mode` (ENFORCE | MONITOR).
- guard_agents: Connected client backend Guard SDK middlewares, 77-feature Packet Sensors, and Gateway Bouncers with live heartbeats.
- flow_records: Evaluated network flows with ROBUST v3 5-branch multi-modal scores, DECT v3 conformal p-values, SHAP, and Copilot briefs.
- ip_blocklist: Per-project active IP blocklist / Bouncer decisions (`ban`, `captcha`, `rate_limit`) with TTL and blocked-hit telemetry.
- email_outbox: Local SMTP + Dev Outbox for 6-digit OTP verification emails and critical threat alerts.
"""

from __future__ import annotations

from email.message import EmailMessage
import hashlib
import json
import os
from pathlib import Path
import secrets
import smtplib
import sqlite3
from typing import Any

DB_PATH = Path(os.environ.get("ROBUST_DB_PATH", "results/robust_soc.db"))

DEFAULT_PROJECT_ID = "proj_default"
DEFAULT_API_KEY = "rbst_live_demo_9f8a7b6c5d4e3f2a1b0c"


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str) -> str:
    return hashlib.sha256(f"robust_salt_v2::{password}".encode("utf-8")).hexdigest()


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                auth_provider TEXT NOT NULL DEFAULT 'email',
                password_hash TEXT DEFAULT '',
                is_verified INTEGER NOT NULL DEFAULT 0,
                otp_code TEXT DEFAULT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS projects (
                project_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                stack TEXT NOT NULL DEFAULT 'FastAPI / Python',
                environment TEXT NOT NULL DEFAULT 'Production',
                api_key TEXT UNIQUE NOT NULL,
                webhook_url TEXT DEFAULT '',
                protection_mode TEXT NOT NULL DEFAULT 'ENFORCE',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS guard_agents (
                agent_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL DEFAULT 'proj_default',
                hostname TEXT NOT NULL,
                agent_type TEXT NOT NULL DEFAULT 'sdk_middleware',
                stack TEXT NOT NULL DEFAULT 'FastAPI / Starlette',
                version TEXT NOT NULL DEFAULT '3.0.0',
                protection_mode TEXT NOT NULL DEFAULT 'ENFORCE',
                rps REAL NOT NULL DEFAULT 42.5,
                latency_ms REAL NOT NULL DEFAULT 0.18,
                blocked_hits INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'ONLINE',
                last_heartbeat TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS flow_records (
                flow_id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL DEFAULT 'proj_default',
                src_ip TEXT NOT NULL DEFAULT '10.0.0.1',
                dst_port INTEGER NOT NULL DEFAULT 443,
                http_method TEXT NOT NULL DEFAULT 'POST',
                http_path TEXT NOT NULL DEFAULT '/api/v1/traffic',
                protocol_scenario TEXT NOT NULL,
                true_label INTEGER NOT NULL,
                true_family TEXT NOT NULL,
                predicted_label INTEGER NOT NULL,
                predicted_family TEXT NOT NULL,
                prob_attack REAL NOT NULL,
                p_clf REAL NOT NULL,
                p_nov REAL NOT NULL,
                p_fuse REAL NOT NULL,
                knn_dist REAL NOT NULL,
                risk_score REAL NOT NULL,
                evidence_badge TEXT NOT NULL,
                features_json TEXT NOT NULL,
                explanation_json TEXT NOT NULL,
                copilot_json TEXT NOT NULL,
                expert_probs_json TEXT DEFAULT '{}',
                analyst_disposition TEXT DEFAULT NULL,
                analyst_notes TEXT DEFAULT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS ip_blocklist (
                block_id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL DEFAULT 'proj_default',
                ip_address TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT 'Flagged by ROBUST v3 SOC Analyst',
                blocked_by TEXT NOT NULL DEFAULT 'ROBUST-AutoDefense',
                action TEXT NOT NULL DEFAULT 'ban',
                scope TEXT NOT NULL DEFAULT 'ip',
                confidence REAL NOT NULL DEFAULT 0.98,
                ttl_seconds INTEGER NOT NULL DEFAULT 14400,
                hits_blocked INTEGER NOT NULL DEFAULT 1,
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(project_id, ip_address)
            );

            CREATE TABLE IF NOT EXISTS email_outbox (
                email_id INTEGER PRIMARY KEY AUTOINCREMENT,
                recipient TEXT NOT NULL,
                subject TEXT NOT NULL,
                body TEXT NOT NULL,
                delivery_mode TEXT NOT NULL DEFAULT 'LOCAL_OUTBOX',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        # Seamless migration for existing SQLite databases
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(flow_records)").fetchall()]
        migrations = {
            "project_id": "ALTER TABLE flow_records ADD COLUMN project_id TEXT NOT NULL DEFAULT 'proj_default';",
            "src_ip": "ALTER TABLE flow_records ADD COLUMN src_ip TEXT NOT NULL DEFAULT '10.0.0.1';",
            "dst_port": "ALTER TABLE flow_records ADD COLUMN dst_port INTEGER NOT NULL DEFAULT 443;",
            "http_method": "ALTER TABLE flow_records ADD COLUMN http_method TEXT NOT NULL DEFAULT 'POST';",
            "http_path": "ALTER TABLE flow_records ADD COLUMN http_path TEXT NOT NULL DEFAULT '/api/v1/traffic';",
            "expert_probs_json": "ALTER TABLE flow_records ADD COLUMN expert_probs_json TEXT DEFAULT '{}';",
        }
        for col_name, sql_stmt in migrations.items():
            if col_name not in cols:
                conn.execute(sql_stmt)

        proj_cols = [r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()]
        if "webhook_url" not in proj_cols:
            conn.execute("ALTER TABLE projects ADD COLUMN webhook_url TEXT DEFAULT '';")
        if "protection_mode" not in proj_cols:
            conn.execute("ALTER TABLE projects ADD COLUMN protection_mode TEXT NOT NULL DEFAULT 'ENFORCE';")

        blk_cols = [r["name"] for r in conn.execute("PRAGMA table_info(ip_blocklist)").fetchall()]
        blk_migrations = {
            "action": "ALTER TABLE ip_blocklist ADD COLUMN action TEXT NOT NULL DEFAULT 'ban';",
            "scope": "ALTER TABLE ip_blocklist ADD COLUMN scope TEXT NOT NULL DEFAULT 'ip';",
            "confidence": "ALTER TABLE ip_blocklist ADD COLUMN confidence REAL NOT NULL DEFAULT 0.98;",
            "ttl_seconds": "ALTER TABLE ip_blocklist ADD COLUMN ttl_seconds INTEGER NOT NULL DEFAULT 14400;",
            "hits_blocked": "ALTER TABLE ip_blocklist ADD COLUMN hits_blocked INTEGER NOT NULL DEFAULT 1;",
        }
        for col_name, sql_stmt in blk_migrations.items():
            if col_name not in blk_cols:
                conn.execute(sql_stmt)

        # Seed default demo user & default project if not present
        conn.execute(
            """
            INSERT OR IGNORE INTO users (user_id, email, name, auth_provider, password_hash, is_verified)
            VALUES (?, ?, ?, ?, ?, 1)
            """,
            ("usr_demo", "bishal@robust-sec.ai", "Bishal Chowdhury (Lead Researcher)", "google", ""),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO projects (project_id, user_id, name, stack, environment, api_key, protection_mode)
            VALUES (?, ?, ?, ?, ?, ?, 'ENFORCE')
            """,
            (
                DEFAULT_PROJECT_ID,
                "usr_demo",
                "Core Production Gateway (CIC + NetFlow-v2)",
                "FastAPI + Envoy Bridge",
                "Production",
                DEFAULT_API_KEY,
            ),
        )

        # Seed default connected Guard Agents so the Guard Console has live hardware-cartridge telemetry out of the box
        default_agents = [
            (
                "agt_sdk_prod01",
                DEFAULT_PROJECT_ID,
                "acme-fintech-api-01.prod.local",
                "sdk_middleware",
                "FastAPI / Starlette In-App Guard SDK",
                "3.0.0",
                "ENFORCE",
                148.4,
                0.14,
                19,
                "ONLINE",
            ),
            (
                "agt_sensor_edge01",
                DEFAULT_PROJECT_ID,
                "edge-gw-sensor-01.prod.local",
                "packet_sensor",
                "eBPF / libpcap 77-Feature Flow Sensor",
                "3.0.0",
                "ENFORCE",
                612.0,
                0.38,
                47,
                "ONLINE",
            ),
            (
                "agt_bouncer_nginx01",
                DEFAULT_PROJECT_ID,
                "ingress-bouncer-nginx.prod.local",
                "gateway_bouncer",
                "NGINX / Envoy auth_request Bouncer",
                "3.0.0",
                "ENFORCE",
                890.2,
                0.09,
                84,
                "ONLINE",
            ),
        ]
        for ag in default_agents:
            conn.execute(
                """
                INSERT OR IGNORE INTO guard_agents (
                    agent_id, project_id, hostname, agent_type, stack, version,
                    protection_mode, rps, latency_ms, blocked_hits, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ag,
            )

        conn.commit()


def send_or_log_email(recipient: str, subject: str, body: str) -> str:
    """Send email via SMTP if configured in environment, and record in local email_outbox table."""
    init_db()
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    smtp_port = int(os.environ.get("SMTP_PORT", "587") or 587)
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_password = os.environ.get("SMTP_PASSWORD", "").strip()
    smtp_from = os.environ.get("SMTP_FROM", "ROBUST Security <noreply@robust-sec.local>")

    delivery_mode = "LOCAL_OUTBOX"
    if smtp_host and smtp_user and smtp_password:
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = smtp_from
            msg["To"] = recipient
            msg.set_content(body)
            with smtplib.SMTP(smtp_host, smtp_port, timeout=8) as server:
                server.starttls()
                server.login(smtp_user, smtp_password)
                server.send_message(msg)
            delivery_mode = "SMTP_SENT"
        except Exception:
            delivery_mode = "LOCAL_OUTBOX_FALLBACK"

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO email_outbox (recipient, subject, body, delivery_mode)
            VALUES (?, ?, ?, ?)
            """,
            (recipient, subject, body, delivery_mode),
        )
        conn.commit()
    return delivery_mode


def get_project_protection_mode(project_id: str) -> str:
    init_db()
    with get_conn() as conn:
        row = conn.execute("SELECT protection_mode FROM projects WHERE project_id = ?", (project_id,)).fetchone()
        if row and row["protection_mode"]:
            return str(row["protection_mode"])
    return "ENFORCE"


def set_project_protection_mode(project_id: str, protection_mode: str) -> dict[str, Any]:
    init_db()
    mode = "MONITOR" if protection_mode.upper() == "MONITOR" else "ENFORCE"
    with get_conn() as conn:
        conn.execute("UPDATE projects SET protection_mode = ? WHERE project_id = ?", (mode, project_id))
        conn.execute("UPDATE guard_agents SET protection_mode = ? WHERE project_id = ?", (mode, project_id))
        conn.commit()
        row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    return dict(row) if row else {"project_id": project_id, "protection_mode": mode}


def upsert_guard_agent(
    *,
    project_id: str,
    hostname: str,
    agent_type: str = "sdk_middleware",
    stack: str = "FastAPI / Starlette",
    version: str = "3.0.0",
    rps: float = 25.0,
    latency_ms: float = 0.15,
    blocked_hits_delta: int = 0,
    agent_id: str | None = None,
) -> dict[str, Any]:
    init_db()
    aid = agent_id or f"agt_{hashlib.sha1(f'{project_id}:{hostname}:{agent_type}'.encode()).hexdigest()[:10]}"
    mode = get_project_protection_mode(project_id)
    with get_conn() as conn:
        existing = conn.execute("SELECT * FROM guard_agents WHERE agent_id = ?", (aid,)).fetchone()
        if existing:
            new_hits = int(existing["blocked_hits"]) + max(0, int(blocked_hits_delta))
            conn.execute(
                """
                UPDATE guard_agents
                SET hostname = ?, agent_type = ?, stack = ?, version = ?, protection_mode = ?,
                    rps = ?, latency_ms = ?, blocked_hits = ?, status = 'ONLINE',
                    last_heartbeat = CURRENT_TIMESTAMP
                WHERE agent_id = ?
                """,
                (hostname, agent_type, stack, version, mode, rps, latency_ms, new_hits, aid),
            )
        else:
            conn.execute(
                """
                INSERT INTO guard_agents (
                    agent_id, project_id, hostname, agent_type, stack, version,
                    protection_mode, rps, latency_ms, blocked_hits, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ONLINE')
                """,
                (aid, project_id, hostname, agent_type, stack, version, mode, rps, latency_ms, max(0, int(blocked_hits_delta))),
            )
        conn.commit()
        row = conn.execute("SELECT * FROM guard_agents WHERE agent_id = ?", (aid,)).fetchone()
    return dict(row) if row else {}


def list_guard_agents(project_id: str = "ALL") -> list[dict[str, Any]]:
    init_db()
    with get_conn() as conn:
        if project_id == "ALL":
            rows = conn.execute("SELECT * FROM guard_agents ORDER BY last_heartbeat DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM guard_agents WHERE project_id = ? ORDER BY last_heartbeat DESC",
                (project_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def add_blocked_ip(
    project_id: str,
    ip_address: str,
    reason: str = "Blocked via ROBUST v3 SOC Triage",
    blocked_by: str = "SOC Analyst",
    action: str = "ban",
    confidence: float = 0.98,
    ttl_seconds: int = 14400,
) -> dict[str, Any]:
    init_db()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO ip_blocklist (
                project_id, ip_address, reason, blocked_by, action, scope,
                confidence, ttl_seconds, hits_blocked, is_active
            )
            VALUES (?, ?, ?, ?, ?, 'ip', ?, ?, 1, 1)
            ON CONFLICT(project_id, ip_address) DO UPDATE SET
                reason = excluded.reason,
                blocked_by = excluded.blocked_by,
                action = excluded.action,
                confidence = excluded.confidence,
                ttl_seconds = excluded.ttl_seconds,
                hits_blocked = ip_blocklist.hits_blocked + 1,
                is_active = 1,
                created_at = CURRENT_TIMESTAMP
            """,
            (project_id, ip_address.strip(), reason, blocked_by, action, float(confidence), int(ttl_seconds)),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM ip_blocklist WHERE project_id = ? AND ip_address = ?",
            (project_id, ip_address.strip()),
        ).fetchone()
    return dict(row) if row else {}


def increment_blocked_hit(project_id: str, ip_address: str) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute(
            "UPDATE ip_blocklist SET hits_blocked = hits_blocked + 1 WHERE project_id = ? AND ip_address = ? AND is_active = 1",
            (project_id, ip_address.strip()),
        )
        conn.execute(
            "UPDATE guard_agents SET blocked_hits = blocked_hits + 1 WHERE project_id = ?",
            (project_id,),
        )
        conn.commit()


def remove_blocked_ip(project_id: str, ip_address: str) -> bool:
    init_db()
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE ip_blocklist SET is_active = 0 WHERE project_id = ? AND ip_address = ?",
            (project_id, ip_address.strip()),
        )
        conn.commit()
        return cur.rowcount > 0


def list_blocked_ips(project_id: str = "ALL") -> list[dict[str, Any]]:
    init_db()
    with get_conn() as conn:
        if project_id == "ALL":
            rows = conn.execute(
                "SELECT * FROM ip_blocklist WHERE is_active = 1 ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM ip_blocklist WHERE project_id = ? AND is_active = 1 ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def is_ip_blocked(project_id: str, ip_address: str) -> bool:
    init_db()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM ip_blocklist WHERE project_id = ? AND ip_address = ? AND is_active = 1",
            (project_id, ip_address.strip()),
        ).fetchone()
    return row is not None


def clear_and_seed_flows(records: list[dict[str, Any]], project_id: str = DEFAULT_PROJECT_ID) -> None:
    init_db()
    with get_conn() as conn:
        conn.execute("DELETE FROM flow_records WHERE project_id = ?;", (project_id,))
        for r in records:
            conn.execute(
                """
                INSERT INTO flow_records (
                    project_id, src_ip, dst_port, http_method, http_path,
                    protocol_scenario, true_label, true_family, predicted_label,
                    predicted_family, prob_attack, p_clf, p_nov, p_fuse, knn_dist,
                    risk_score, evidence_badge, features_json, explanation_json, copilot_json, expert_probs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    r.get("project_id", project_id),
                    r.get("src_ip", "10.0.0.1"),
                    int(r.get("dst_port", 443)),
                    r.get("http_method", "POST"),
                    r.get("http_path", "/api/v1/traffic"),
                    r["protocol_scenario"],
                    r["true_label"],
                    r["true_family"],
                    r["predicted_label"],
                    r["predicted_family"],
                    r["prob_attack"],
                    r["p_clf"],
                    r["p_nov"],
                    r["p_fuse"],
                    r["knn_dist"],
                    r["risk_score"],
                    r["evidence_badge"],
                    json.dumps(r["features"]),
                    json.dumps(r["explanation"]),
                    json.dumps(r["copilot"]),
                    json.dumps(r.get("expert_probs", {})),
                ),
            )
        conn.commit()


def insert_single_flow(r: dict[str, Any], project_id: str = DEFAULT_PROJECT_ID) -> int:
    init_db()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO flow_records (
                project_id, src_ip, dst_port, http_method, http_path,
                protocol_scenario, true_label, true_family, predicted_label,
                predicted_family, prob_attack, p_clf, p_nov, p_fuse, knn_dist,
                risk_score, evidence_badge, features_json, explanation_json, copilot_json, expert_probs_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                r.get("src_ip", "10.0.0.1"),
                int(r.get("dst_port", 443)),
                r.get("http_method", "POST"),
                r.get("http_path", "/api/v1/traffic"),
                r["protocol_scenario"],
                r["true_label"],
                r["true_family"],
                r["predicted_label"],
                r["predicted_family"],
                r["prob_attack"],
                r["p_clf"],
                r["p_nov"],
                r["p_fuse"],
                r["knn_dist"],
                r["risk_score"],
                r["evidence_badge"],
                json.dumps(r["features"]),
                json.dumps(r["explanation"]),
                json.dumps(r["copilot"]),
                json.dumps(r.get("expert_probs", {})),
            ),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def create_project_for_user(
    user_id: str,
    name: str,
    stack: str,
    environment: str = "Production",
    webhook_url: str = "",
) -> dict[str, Any]:
    init_db()
    project_id = f"proj_{secrets.token_hex(4)}"
    api_key = f"rbst_live_{secrets.token_hex(12)}"
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (project_id, user_id, name, stack, environment, api_key, webhook_url, protection_mode)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'ENFORCE')
            """,
            (project_id, user_id, name, stack, environment, api_key, webhook_url),
        )
        # Seed a default connected Guard SDK agent for the newly created project
        conn.execute(
            """
            INSERT INTO guard_agents (
                agent_id, project_id, hostname, agent_type, stack, version,
                protection_mode, rps, latency_ms, blocked_hits, status
            ) VALUES (?, ?, ?, 'sdk_middleware', ?, '3.0.0', 'ENFORCE', 34.2, 0.15, 0, 'ONLINE')
            """,
            (f"agt_{secrets.token_hex(4)}", project_id, f"{name.lower().replace(' ', '-')[:18]}-01.local", stack),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM projects WHERE project_id = ?", (project_id,)).fetchone()
    return dict(row) if row else {}
