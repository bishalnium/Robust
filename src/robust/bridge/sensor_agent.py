"""Tier A Website Integration: Network Flow Sensor Agent for ROBUST v3 (`robust-agent`).

Streams full 77-feature bidirectional TCP/UDP/HTTP flow records from a client server or PCAP/NPZ
bundle directly to the local ROBUST v3 ingestion endpoint (`/api/v1/bridge/ingest`).
"""

from __future__ import annotations

import json
from typing import Any
from urllib import request as urllib_request

from robust.bridge.middleware import compute_bridge_signature


class ROBUSTFlowSensorAgent:
    """Lightweight Network Flow Sensor Agent that ships 77-feature flow records to ROBUST v3."""

    def __init__(
        self,
        api_key: str,
        ingest_url: str = "http://localhost:8000/api/v1/bridge/ingest",
        hmac_secret: str = "",
    ) -> None:
        self.api_key = api_key
        self.ingest_url = ingest_url
        self.hmac_secret = hmac_secret

    def build_packet_flow_payload(
        self,
        features: dict[str, float],
        *,
        src_ip: str = "198.51.100.77",
        dst_port: int = 443,
        method: str = "TCP_FLOW",
        path: str = "/eth0/netflow",
        true_label: int = 0,
        true_family: str = "Live Sensor Flow",
    ) -> dict[str, Any]:
        return {
            "api_key": self.api_key,
            "src_ip": src_ip,
            "dst_port": dst_port,
            "method": method,
            "path": path,
            "query_string": "",
            "status_code": 200,
            "protocol_scenario": "LIVE_BRIDGE",
            "true_label": true_label,
            "true_family": true_family,
            "features": {str(k): float(v) for k, v in features.items()},
        }

    def send_flow(self, payload: dict[str, Any], timeout: float = 5.0) -> dict[str, Any]:
        """POST a flow telemetry payload to the local ROBUST v3 API server."""
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-ROBUST-Key": self.api_key,
        }
        if self.hmac_secret:
            headers["X-ROBUST-Signature"] = compute_bridge_signature(self.api_key, self.hmac_secret)

        req = urllib_request.Request(self.ingest_url, data=body, headers=headers, method="POST")
        with urllib_request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
