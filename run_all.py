"""Single-command reproducible pipeline runner for the Bank Loan Approval scientific study."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import (
    CLEANED_DATA_DIR,
    EXCEL_DIR,
    FIGURES_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RAW_RESULTS_DIR,
    SPLITS_DIR,
    TABLES_DIR,
    load_seeds,
)
from src.s01_data_validation import compute_sha256, run_data_validation
from src.s02_data_preprocessing import generate_and_save_splits
from src.s03_exploratory_analysis import run_exploratory_analysis
from src.s05_hyperparameter_tuning import run_hyperparameter_tuning
from src.s06_nested_cross_validation import run_nested_cross_validation
from src.s07_model_evaluation import run_final_test_evaluation
from src.s08_statistical_analysis import run_statistical_analysis
from src.s09_feature_importance import run_feature_importance
from src.s10_ablation_study import run_ablation_study
from src.s11_smote_analysis import run_smote_analysis
from src.s12_group_level_analysis import run_group_level_analysis
from src.s13_computational_cost import run_cost_rules_and_sensitivity
from src.s14_uci_replication import run_uci_replication
from src.s15_generate_figures import generate_all_figures
from src.s16_generate_tables import generate_all_tables
from src.s17_build_excel_workbooks import build_all_excel_workbooks


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def generate_checksums_file() -> dict[str, str]:
    """Compute SHA-256 for all reproducible artifacts and write checksums.sha256."""
    tracked_dirs = [
        RAW_DATA_DIR,
        CLEANED_DATA_DIR,
        SPLITS_DIR,
        RAW_RESULTS_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        EXCEL_DIR,
    ]
    hashes: dict[str, str] = {}
    lines: list[str] = []

    root_files = [
        PROJECT_ROOT / "requirements.txt",
        PROJECT_ROOT / "environment.yml",
        PROJECT_ROOT / "hardware_information.txt",
        PROJECT_ROOT / "run_all.py",
    ]
    all_files: list[Path] = [p for p in root_files if p.exists()]
    for d in tracked_dirs:
        if d.exists():
            all_files.extend(sorted(p for p in d.rglob("*") if p.is_file()))

    for path in sorted(set(all_files)):
        rel = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        digest = compute_sha256(path)
        hashes[rel] = digest
        lines.append(f"{digest}  {rel}")

    (PROJECT_ROOT / "checksums.sha256").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete leak-free reproducible pipeline from project root."
    )
    parser.add_argument(
        "--skip-nested-cv",
        action="store_true",
        help="Skip 3x5x3 Nested CV if already generated (useful for quick re-verification).",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only run tests, checksums, and manifest generation over existing verified outputs.",
    )
    args = parser.parse_args()

    run_id = str(uuid.uuid4())[:8]
    start_utc = datetime.now(timezone.utc)
    t_start = time.perf_counter()
    log_lines: list[str] = [
        f"Run ID: {run_id}",
        f"Started UTC: {start_utc.isoformat()}",
        f"Git Commit: {_git_commit()}",
        f"Python: {sys.version.splitlines()[0]}",
        "-" * 72,
    ]

    def _run_step(name: str, fn) -> None:
        s0 = time.perf_counter()
        ts = datetime.now(timezone.utc).isoformat()
        print(f"\n>>> [{ts}] Running: {name}")
        try:
            fn()
            dt = time.perf_counter() - s0
            msg = f"[PASS] {name} ({dt:.2f}s)"
            print(msg)
            log_lines.append(msg)
        except Exception as exc:
            dt = time.perf_counter() - s0
            msg = f"[FAIL] {name} ({dt:.2f}s): {exc}"
            print(msg)
            log_lines.append(msg)
            (PROJECT_ROOT / "execution_log.txt").write_text(
                "\n".join(log_lines) + "\n", encoding="utf-8"
            )
            raise

    if not args.finalize_only:
        _run_step("01_data_validation", run_data_validation)
        _run_step("02_data_preprocessing_splits", generate_and_save_splits)
        _run_step("03_exploratory_analysis", run_exploratory_analysis)
        _run_step("04_05_hyperparameter_tuning", run_hyperparameter_tuning)
        if not args.skip_nested_cv:
            _run_step("06_nested_cross_validation", run_nested_cross_validation)
        else:
            log_lines.append("[SKIP] 06_nested_cross_validation (--skip-nested-cv)")
        _run_step("07_final_test_evaluation", run_final_test_evaluation)
        _run_step("14_uci_replication", run_uci_replication)
        _run_step("08_statistical_analysis", run_statistical_analysis)
        _run_step("09_feature_importance", run_feature_importance)
        _run_step("10_ablation_study", run_ablation_study)
        _run_step("11_smote_analysis", run_smote_analysis)
        _run_step("12_group_level_analysis", run_group_level_analysis)
        _run_step("13_cost_rules_sensitivity", run_cost_rules_and_sensitivity)
        _run_step("15_generate_figures", generate_all_figures)
        _run_step("16_generate_tables", generate_all_tables)
        _run_step("17_build_excel_workbooks", build_all_excel_workbooks)
    else:
        log_lines.append("[INFO] --finalize-only mode: verifying existing artifacts and running pytest.")

    def _run_pytest() -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-v"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        sanitized_out = proc.stdout.strip().replace(str(PROJECT_ROOT), "<PROJECT_ROOT>")
        log_lines.append(sanitized_out)
        if proc.returncode != 0:
            sanitized_err = proc.stderr.strip().replace(str(PROJECT_ROOT), "<PROJECT_ROOT>")
            log_lines.append(sanitized_err)
            raise RuntimeError(f"pytest failed with code {proc.returncode}")

    _run_step("18_automated_pytest_suite", _run_pytest)

    hashes = generate_checksums_file()
    total_sec = time.perf_counter() - t_start
    end_utc = datetime.now(timezone.utc)
    log_lines.append("-" * 72)
    log_lines.append(f"Completed UTC: {end_utc.isoformat()}")
    log_lines.append(f"Total Runtime: {total_sec:.2f}s | Status: SUCCESS")
    (PROJECT_ROOT / "execution_log.txt").write_text(
        "\n".join(log_lines) + "\n", encoding="utf-8"
    )

    manifest = {
        "run_id": run_id,
        "status": "SUCCESS",
        "started_utc": start_utc.isoformat(),
        "completed_utc": end_utc.isoformat(),
        "runtime_seconds": round(total_sec, 3),
        "git_commit": _git_commit(),
        "python_version": sys.version.splitlines()[0],
        "seeds": load_seeds(),
        "artifact_count": len(hashes),
        "artifact_sha256": hashes,
    }
    (PROJECT_ROOT / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nPipeline run {run_id} finished in {total_sec:.2f}s. Manifest & checksums written.")


if __name__ == "__main__":
    main()
