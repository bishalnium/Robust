"""Standalone Demo Customer Backend ("Acme FinTech Production API") Protected by ROBUST v3 Guard.

Demonstrates how any customer backend connects to ROBUST v3 in 3 lines of code:
1. Attaches `ROBUSTBridgeMiddleware` with the project's `rbst_live_...` Guard DSN key.
2. Streams HTTP & NetFlow telemetry to `/api/v1/guard/ingest` for 5-Branch AI scoring.
3. Pulls active ban decisions from `/api/v1/guard/decisions/stream` (CrowdSec/Datadog Bouncer pattern)
   and blocks repeat requests from banned attackers at the application edge with `403 Forbidden`.

Run standalone on port 9000:
    uvicorn demo_client_backend:customer_app --port 9000
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from fastapi import FastAPI
from robust.bridge import ROBUSTBridgeMiddleware

ROBUST_CONTROL_PLANE = os.environ.get("ROBUST_CONTROL_PLANE_URL", "http://127.0.0.1:8000")
ROBUST_API_KEY = os.environ.get("ROBUST_API_KEY", "rbst_live_demo_9f8a7b6c5d4e3f2a1b0c")
ROBUST_PROJECT_ID = os.environ.get("ROBUST_PROJECT_ID", "proj_default")


def _forward_telemetry_to_robust(payload: dict[str, Any]) -> None:
    """Non-blocking telemetry forwarder from customer backend to ROBUST v3 Control Plane."""
    try:
        req = urllib.request.Request(
            f"{ROBUST_CONTROL_PLANE}/api/v1/guard/ingest",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-ROBUST-Key": ROBUST_API_KEY,
            },
            method="POST",
        )
        urllib.request.urlopen(req, timeout=1.5).read()
    except Exception:
        # Fail-open if control plane is offline during local standalone testing
        pass


def _pull_active_bans_from_robust() -> set[str]:
    """Pull active IP ban decisions from ROBUST Bouncer Decision Stream."""
    try:
        req = urllib.request.Request(
            f"{ROBUST_CONTROL_PLANE}/api/v1/guard/decisions/stream?project_id={ROBUST_PROJECT_ID}",
            headers={"X-ROBUST-Key": ROBUST_API_KEY},
            method="GET",
        )
        raw = urllib.request.urlopen(req, timeout=1.0).read().decode("utf-8")
        data = json.loads(raw)
        return set(data.get("blocked_ips", []))
    except Exception:
        return set()


customer_app = FastAPI(
    title="Acme FinTech API (Protected by ROBUST v3 AI Backend Guard)",
    version="1.0.0",
)

customer_app.add_middleware(
    ROBUSTBridgeMiddleware,
    api_key=ROBUST_API_KEY,
    ingest_url=f"{ROBUST_CONTROL_PLANE}/api/v1/guard/ingest",
    decisions_url=f"{ROBUST_CONTROL_PLANE}/api/v1/guard/decisions/stream",
    enforce_blocklist=True,
    inline_waf_auto_ban=True,
    bouncer_sync_fn=_pull_active_bans_from_robust,
    callback=_forward_telemetry_to_robust,
)


@customer_app.get("/api/v1/accounts/balance")
def get_account_balance(currency: str = "USD") -> dict[str, Any]:
    return {
        "customer": "Acme Institutional Treasury",
        "currency": currency,
        "available_balance": 482910.50,
        "protected_by": "ROBUST_V3_AI_BACKEND_GUARD",
    }


@customer_app.post("/api/v1/transfer/wire")
def initiate_wire_transfer(amount: float = 100.0, recipient: str = "acct_verified_01") -> dict[str, Any]:
    return {
        "status": "transfer_queued",
        "amount": amount,
        "recipient": recipient,
        "protected_by": "ROBUST_V3_AI_BACKEND_GUARD",
    }
