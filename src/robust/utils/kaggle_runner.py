"""Kaggle Remote Kernel Execution Utility for ROBUST.

Enables pushing Python scripts/notebooks to Kaggle GPU/CPU workers,
attaching datasets (e.g., ernie55ernie/improved-cicids2017-and-csecicids2018),
polling execution status, and downloading output artifacts to local results/.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Sequence


def get_kaggle_username() -> str:
    """Read Kaggle username from ~/.kaggle/kaggle.json without exposing the API key."""
    cred_path = Path.home() / ".kaggle" / "kaggle.json"
    if not cred_path.exists():
        raise FileNotFoundError(f"Kaggle credentials not found at {cred_path}")
    data = json.loads(cred_path.read_text(encoding="utf-8"))
    username = data.get("username")
    if not username:
        raise ValueError("No 'username' field found in ~/.kaggle/kaggle.json")
    return username


def create_kernel_metadata(
    kernel_dir: Path,
    slug: str,
    title: str,
    code_file: str,
    dataset_sources: Sequence[str],
    enable_gpu: bool = True,
    enable_internet: bool = True,
    kernel_type: str = "script",
) -> Path:
    """Generate kernel-metadata.json for `kaggle kernels push`."""
    username = get_kaggle_username()
    meta = {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_tpu": "false",
        "enable_internet": "true" if enable_internet else "false",
        "dataset_sources": list(dataset_sources),
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    kernel_dir.mkdir(parents=True, exist_ok=True)
    meta_path = kernel_dir / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def push_kernel(kernel_dir: Path) -> str:
    """Push a kernel directory to Kaggle and return stdout."""
    res = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(kernel_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def get_kernel_status(kernel_id: str) -> str:
    """Return current status string of a Kaggle kernel."""
    res = subprocess.run(
        ["kaggle", "kernels", "status", kernel_id],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def pull_kernel_output(kernel_id: str, output_dir: Path) -> str:
    """Download all output files and logs from a completed Kaggle kernel."""
    output_dir.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["kaggle", "kernels", "output", kernel_id, "-p", str(output_dir), "--force"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def wait_for_kernel(
    kernel_id: str,
    poll_interval_sec: int = 20,
    timeout_sec: int = 3600,
) -> str:
    """Poll Kaggle kernel status until completion or failure."""
    start = time.time()
    while time.time() - start < timeout_sec:
        status_out = get_kernel_status(kernel_id)
        lower = status_out.lower()
        if "complete" in lower:
            return status_out
        if "error" in lower or "cancel" in lower:
            raise RuntimeError(f"Kernel {kernel_id} failed: {status_out}")
        time.sleep(poll_interval_sec)
    raise TimeoutError(f"Kernel {kernel_id} timed out after {timeout_sec}s")
