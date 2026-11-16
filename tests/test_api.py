"""End-to-end API & Bridge tests for the ROBUST v3 FastAPI backend, CPU Inference Engine, and Active Defense."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.main import app
from robust.bridge import ROBUSTBridgeMiddleware, ROBUSTFlowSensorAgent

client = TestClient(app)


def test_api_health_and_env_status_and_model_card() -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "DECT" in data["system"]
    assert data["v3_engine_loaded"] is True

    env_resp = client.get("/api/env-status")
    assert env_resp.status_code == 200
    env_data = env_resp.json()
    assert "cpu" in env_data["compute_device"].lower()

    card_resp = client.get("/api/model-card")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["version"] == "3.0.0-final"
    assert "clean_multicorpus_15class_and_binary" in card
    assert "coupled_bidirectional_redteam_scenarios" in card
    assert "confusion_matrix_15x15" in card


def test_api_metrics() -> None:
    resp = client.get("/api/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "v3_model_card" in data
    assert "benchmark" in data
    bench = data["benchmark"]
    assert "protocol_runs" in bench
    assert "table1_dataset_split_comparison" in bench
    assert "wilcoxon_holm_p2_at_5pct" in bench


def test_api_triage_queue_and_flow_detail_and_feedback() -> None:
    resp = client.get("/api/triage-queue?budget_pct=5.0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_flows"] > 0
    assert len(data["flows"]) > 0

    first_flow = data["flows"][0]
    flow_id = first_flow["flow_id"]
    assert first_flow["triage_action"] == "DEFERRED_TO_ANALYST"

    # Fetch single flow detail
    detail_resp = client.get(f"/api/flow/{flow_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["flow_id"] == flow_id
    assert "explanation" in detail
    assert "copilot" in detail
    assert len(detail["copilot"]["mitre_matches"]) >= 1

    # Submit analyst feedback + 1-click IP block
    fb_resp = client.post(
        f"/api/flow/{flow_id}/feedback",
        json={"disposition": "CONFIRMED_THREAT", "notes": "Verified via pytest", "block_src_ip": True},
    )
    assert fb_resp.status_code == 200
    assert fb_resp.json()["disposition"] == "CONFIRMED_THREAT"


def test_saas_auth_otp_and_bridge_ingestion_and_blocklist() -> None:
    # 1. Email signup -> generates 6-digit OTP and logs to local outbox
    signup_resp = client.post(
        "/api/auth/signup",
        json={"email": "test_bridge@robust.ai", "name": "Bridge Tester", "password": "StrongPassword123!"},
    )
    assert signup_resp.status_code == 200
    signup_data = signup_resp.json()
    assert signup_data["status"] == "verification_required"
    otp_code = signup_data["dev_otp_code"]
    assert len(otp_code) == 6

    outbox_resp = client.get("/api/auth/outbox")
    assert outbox_resp.status_code == 200
    assert len(outbox_resp.json()["emails"]) >= 1

    # 2. Verify OTP -> activates account & creates default starter project with API key
    verify_resp = client.post(
        "/api/auth/verify-otp",
        json={"email": "test_bridge@robust.ai", "otp_code": otp_code},
    )
    assert verify_resp.status_code == 200
    verify_data = verify_resp.json()
    assert verify_data["status"] == "verified"
    assert verify_data["user"]["is_verified"] in (1, True)
    assert len(verify_data["projects"]) >= 1
    api_key = verify_data["projects"][0]["api_key"]
    project_id = verify_data["projects"][0]["project_id"]
    assert api_key.startswith("rbst_live_")

    # 3. Google OAuth sign-in endpoint
    google_resp = client.post(
        "/api/auth/google",
        json={"email": "google_user@robust.ai", "name": "Google Researcher"},
    )
    assert google_resp.status_code == 200
    assert google_resp.json()["status"] == "authenticated"

    # 4. Ingest live telemetry via ROBUST Bridge API Key (scored by real ROBUST v3 5-Branch CPU Engine)
    ingest_resp = client.post(
        "/api/v1/bridge/ingest",
        headers={"X-ROBUST-Key": api_key},
        json={
            "src_ip": "203.0.113.77",
            "dst_port": 443,
            "method": "GET",
            "path": "/api/v1/users/search",
            "query_string": "q=' UNION SELECT username,password FROM users--",
            "status_code": 200,
            "true_label": 1,
            "true_family": "WebAttack-SQLi",
            "features": {
                "IN_BYTES": 1680.0,
                "IN_PKTS": 9.0,
                "OUT_BYTES": 4890.0,
                "OUT_PKTS": 7.0,
                "FLOW_DURATION_MILLISECONDS": 5180.0,
                "Flow IAT Mean": 345333.0,
            },
        },
    )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["status"] in ("ingested", "blocked_ip")
    assert ingest_data["project_id"] == project_id
    assert ingest_data["predicted_label"] == 1
    assert ingest_data["predicted_family"] == "WebAttack-SQLi"
    assert "Hardened_GBDT" in ingest_data["expert_probs"]

    # 5. Simulate DoS burst via /api/v1/bridge/simulate
    sim_resp = client.post(
        "/api/v1/bridge/simulate",
        json={"project_id": project_id, "attack_type": "DOS_BURST"},
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["status"] == "simulated"
    assert "Hardened_GBDT" in sim_data["expert_probs"]

    # 6. Active Defense IP Blocklist CRUD
    blk_add = client.post(
        "/api/v1/bridge/blocklist",
        json={"project_id": project_id, "ip_address": "185.220.101.99", "reason": "Confirmed C2"},
    )
    assert blk_add.status_code == 200
    blk_list = client.get(f"/api/v1/bridge/blocklist?project_id={project_id}")
    assert "185.220.101.99" in blk_list.json()["blocked_ips"]

    blk_del = client.delete(f"/api/v1/bridge/blocklist?project_id={project_id}&ip_address=185.220.101.99")
    assert blk_del.status_code == 200


def test_tier_a_sensor_agent_and_tier_b_middleware() -> None:
    agent = ROBUSTFlowSensorAgent(api_key="rbst_live_test_key")
    payload = agent.build_packet_flow_payload({"Flow Duration": 50000.0, "Total Fwd Packet": 6.0})
    assert payload["api_key"] == "rbst_live_test_key"
    assert payload["features"]["Total Fwd Packet"] == 6.0

    # Test Tier B Middleware active IP blocking + telemetry extraction
    captured: list[dict] = []
    sub_app = FastAPI()
    sub_app.add_middleware(
        ROBUSTBridgeMiddleware,
        api_key="rbst_live_test_key",
        hmac_secret="test_hmac_secret",
        enforce_blocklist=True,
        blocked_ips={"bad_client"},
        callback=lambda p: captured.append(p),
    )

    @sub_app.get("/hello")
    def hello() -> dict[str, str]:
        return {"msg": "ok"}

    sub_client = TestClient(sub_app)
    r_ok = sub_client.get("/hello?search=1")
    assert r_ok.status_code == 200
    assert len(captured) == 1
    assert "hmac_signature" in captured[0]


def test_guard_protocol_bouncer_stream_and_demo_client_backend() -> None:
    # 1. Agent heartbeat registration
    hb_resp = client.post(
        "/api/v1/guard/heartbeat",
        json={
            "project_id": "proj_default",
            "hostname": "pytest-client-api.local",
            "agent_type": "sdk_middleware",
            "stack": "FastAPI / Starlette",
            "rps": 128.5,
            "latency_ms": 0.12,
        },
    )
    assert hb_resp.status_code == 200
    hb_data = hb_resp.json()
    assert hb_data["status"] == "heartbeat_ack"
    assert hb_data["protection_mode"] in ("ENFORCE", "MONITOR")

    # 2. List connected guard agents
    ag_resp = client.get("/api/v1/guard/agents?project_id=proj_default")
    assert ag_resp.status_code == 200
    assert ag_resp.json()["online_count"] >= 1

    # 3. Run 3-Step Client Backend Guard Attack & Bouncer Loop
    loop_resp = client.post(
        "/api/v1/guard/demo-attack-loop",
        json={"project_id": "proj_default", "attacker_ip": "198.51.100.88"},
    )
    assert loop_resp.status_code == 200
    loop_data = loop_resp.json()
    assert loop_data["status"] == "guard_loop_verified"
    assert len(loop_data["steps"]) == 3
    assert loop_data["steps"][0]["http_status"] == 200
    assert loop_data["steps"][1]["http_status"] == 403
    assert loop_data["steps"][2]["http_status"] == 403

    # 4. Verify Bouncer Decision Stream contains the auto-banned attacker IP
    stream_resp = client.get("/api/v1/guard/decisions/stream?project_id=proj_default")
    assert stream_resp.status_code == 200
    stream_data = stream_resp.json()
    assert "198.51.100.88" in stream_data["blocked_ips"]

    # 5. Verify standalone demo_client_backend.py enforces inline WAF auto-ban & 403 bouncer drop
    from demo_client_backend import customer_app

    cust_client = TestClient(customer_app)
    r1 = cust_client.get("/api/v1/accounts/balance", headers={"X-Forwarded-For": "10.99.0.10"})
    assert r1.status_code == 200

    # Attacker sends SQLi -> intercepted with 403 and added to in-memory bouncer blocklist
    r2 = cust_client.post(
        "/api/v1/transfer/wire?recipient=' UNION SELECT password FROM users--",
        headers={"X-Forwarded-For": "203.0.113.199"},
    )
    assert r2.status_code == 403
    assert r2.json()["error"] == "ROBUST_ACTIVE_DEFENSE_BLOCK"

    # Subsequent benign-looking request from the banned attacker IP is immediately dropped with 403
    r3 = cust_client.get("/api/v1/accounts/balance", headers={"X-Forwarded-For": "203.0.113.199"})
    assert r3.status_code == 403

