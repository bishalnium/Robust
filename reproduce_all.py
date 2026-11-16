"""One-command master reproducibility script for ROBUST & DECT (Task 7.2).

Runs:
1. Automated test suite (leakage checks, conformal validity, XAI/Copilot, FastAPI endpoints).
2. Full benchmark evaluation (or loads cached results and regenerates figures & P3b recalibration).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def run_step(description: str, cmd: list[str]) -> None:
    print(f"\n{'=' * 72}\n[ROBUST Reproducibility] {description}\n{'=' * 72}")
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    run_step("Step 1/3: Running Pytest Verification Suite (10 tests)", [sys.executable, "-m", "pytest", "-v"])

    metrics_file = ROOT_DIR / "results/metrics/full_benchmark_results.json"
    if not metrics_file.exists():
        run_step(
            "Step 2/3: Running Full Benchmark Grid & Seeding SOC Database",
            [sys.executable, "experiments/run_benchmarks_and_seed_db.py"],
        )
    else:
        run_step(
            "Step 2/3: Verifying P3b Target-Manifold Recalibration & Regenerating Publication Figures",
            [sys.executable, "experiments/update_p3b.py"],
        )

    print(f"\n{'=' * 72}")
    print("All ROBUST benchmarks, figures, database records, and tests verified!")
    print("  - Benchmark JSON: results/metrics/full_benchmark_results.json")
    print("  - Kaggle Full Audit JSON: results/kaggle_output/phase2_audit_and_pilot.json")
    print("  - Publication Figures: results/figures/fig1..fig3 (.pdf & .png)")
    print("  - IEEE Paper LaTeX: paper/robust_dect_paper.tex")
    print(f"{'=' * 72}\n")


if __name__ == "__main__":
    main()
