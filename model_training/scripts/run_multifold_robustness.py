"""Exploratory Robustness Stress Evaluation on Saved Multi-Fold Full TRACK-OT++ Checkpoints.

Runs `python -m track_ot robustness` in pure FP32 on CUDA using unchanged saved checkpoints,
frozen validation calibration, and original test cohorts across all 9 runs published in 13f1342,
ordered by seed (42 -> 43 -> 44) across folds 1, 2, 3.

Conditions evaluated:
- shift_minus15, shift_minus10, shift_minus5, shift_plus5, shift_plus10, shift_plus15
- missing_vision, missing_vibration
Zero-shift `evaluations/test_clean` is strictly preserved untouched.

All inspected folds and stress evaluations are labeled exploratory.
Failures (e.g., provenance mismatches) are recorded cleanly without refitting or bypassing checks.
Results remain local for review.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from railvivid.common import file_hash, read_json, utc_now, write_csv, write_json
from track_ot.config import load_config, source_fingerprint
from track_ot.runner import run_path

PLAN_DIR = root / "artifacts" / "plans" / "multifold_full"
REPORT_DIR = root / "reports" / "robustness_stress"
FAILURES_DIR = REPORT_DIR / "failures"

STRESS_CASES = [
    "shift_minus15",
    "shift_minus10",
    "shift_minus5",
    "shift_plus5",
    "shift_plus10",
    "shift_plus15",
    "missing_vision",
    "missing_vibration",
]

ORDERED_RUNS = [
    (fold, seed)
    for seed in (42, 43, 44)
    for fold in (1, 2, 3)
]


def git_head() -> str:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root.parent, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def verify_eval_dir(eval_dir: Path) -> bool:
    ready_file = eval_dir / "READY.json"
    if not ready_file.is_file():
        return False
    ready = read_json(ready_file)
    for name, digest in ready.get("artifacts", {}).items():
        if Path(name).name != name:
            return False
        target = eval_dir / name
        if not target.is_file() or file_hash(target) != digest:
            return False
    return True


def collect_metrics_rows(folder: Path, job_id: str, fold: int, seed: int) -> list[dict]:
    rows = []
    for cond in ["clean"] + STRESS_CASES:
        eval_dir = folder / "evaluations" / f"test_{cond}"
        if not verify_eval_dir(eval_dir):
            continue
        m = read_json(eval_dir / "metrics.json")
        prov = read_json(eval_dir / "provenance.json")
        ready = read_json(eval_dir / "READY.json")
        rows.append({
            "job_id": job_id,
            "fold": fold,
            "seed": seed,
            "condition": cond,
            "scope": "exploratory",
            "physical_alignment_validated": m.get("physical_alignment_validated", False),
            "observations": m["observations"],
            "positive": m["positive"],
            "average_precision": m["average_precision"],
            "roc_auc": m["roc_auc"],
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "brier": m["brier"],
            "threshold": m["threshold"],
            "event_recall": m["events"]["event_recall"],
            "true_positive_events": m["events"]["true_positive_events"],
            "false_positive_events": m["events"]["false_positive_events"],
            "false_negative_events": m["events"]["false_negative_events"],
            "false_alarms_per_km": m["events"]["false_alarms_per_km"],
            "inference_seconds": m.get("inference", {}).get("seconds_including_loader"),
            "experiment_fingerprint": prov["experiment_fingerprint"],
            "cohort_fingerprint": prov["cohort_fingerprint"],
            "checkpoint_sha256": prov["checkpoint_sha256"],
            "split_fingerprint": prov["split_fingerprint"],
            "ready_completed": ready["completed"],
            "ready_checksums_verified": True,
        })
    return rows


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FAILURES_DIR.mkdir(parents=True, exist_ok=True)

    head = git_head()
    src_hash = source_fingerprint()
    print(f"[{utc_now()}] Starting exploratory robustness evaluation campaign", flush=True)
    print(f"[{utc_now()}] HEAD={head} | track_ot_source_hash={src_hash}", flush=True)

    execution_records = []
    all_metric_rows = []
    first_completed_reported = False

    for idx, (fold, seed) in enumerate(ORDERED_RUNS, start=1):
        job_id = f"track_ot_pp_fold{fold}_full_s{seed}"
        cfg_rel = Path("artifacts") / "plans" / "multifold_full" / "configs" / f"{job_id}.json"
        c = load_config(root / cfg_rel)
        folder = run_path(c)

        clean_dir = folder / "evaluations" / "test_clean"
        clean_ok_before = verify_eval_dir(clean_dir)

        pending = [case for case in STRESS_CASES if not (folder / "evaluations" / f"test_{case}").exists()]
        already_ready = [case for case in STRESS_CASES if verify_eval_dir(folder / "evaluations" / f"test_{case}")]

        print(f"\n{'='*72}", flush=True)
        print(f"[{utc_now()}] [{idx}/{len(ORDERED_RUNS)}] {job_id} (Fold {fold}, Seed {seed})", flush=True)
        print(f"  test_clean_verified={clean_ok_before} | already_ready={len(already_ready)} | pending={pending}", flush=True)

        env_file = folder / "environment.json"
        train_src_hash = read_json(env_file).get("track_ot_source_hash") if env_file.is_file() else None

        rec = {
            "job_id": job_id,
            "fold": fold,
            "seed": seed,
            "scope": "exploratory",
            "head_commit": head,
            "current_track_ot_source_hash": src_hash,
            "training_track_ot_source_hash": train_src_hash,
            "test_clean_verified_before": clean_ok_before,
            "pending_cases": pending,
            "started": utc_now(),
        }

        if not pending and len(already_ready) == len(STRESS_CASES):
            rec["status"] = "SKIPPED_ALREADY_COMPLETED"
            rec["runtime_seconds"] = 0.0
            rec["command"] = None
            print(f"[{utc_now()}] All {len(STRESS_CASES)} stress conditions already completed and verified.", flush=True)
        else:
            cmd = [
                sys.executable,
                "-m",
                "track_ot",
                "robustness",
                "--config",
                str(cfg_rel),
                "--partition",
                "test",
                "--device",
                "cuda",
                "--cases",
                ",".join(pending),
            ]
            rec["command"] = " ".join(cmd)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            elapsed = time.perf_counter() - t0
            rec["finished"] = utc_now()
            rec["runtime_seconds"] = round(elapsed, 3)
            rec["returncode"] = proc.returncode

            if proc.returncode == 0:
                verified_cases = [case for case in STRESS_CASES if verify_eval_dir(folder / "evaluations" / f"test_{case}")]
                rec["status"] = "COMPLETED" if len(verified_cases) == len(STRESS_CASES) else "PARTIAL"
                rec["verified_stress_cases"] = verified_cases
                print(f"[{utc_now()}] COMPLETED {job_id} in {elapsed:.1f}s ({len(verified_cases)}/{len(STRESS_CASES)} READY verified)", flush=True)
            else:
                rec["status"] = "FAILED"
                rec["stdout_tail"] = proc.stdout[-2000:] if proc.stdout else ""
                rec["stderr_tail"] = proc.stderr[-2000:] if proc.stderr else ""
                failure_path = FAILURES_DIR / f"{job_id}.json"
                write_json(failure_path, {
                    **rec,
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                    "note": "Recorded failure without refitting or bypassing provenance checks.",
                })
                rec["failure_artifact"] = str(failure_path)
                print(f"[{utc_now()}] FAILED {job_id} (rc={proc.returncode}, {elapsed:.1f}s) -> saved {failure_path}", flush=True)
                if proc.stderr:
                    print(proc.stderr.strip(), flush=True)

        rec["test_clean_verified_after"] = verify_eval_dir(clean_dir)
        execution_records.append(rec)

        run_rows = collect_metrics_rows(folder, job_id, fold, seed)
        all_metric_rows.extend(run_rows)

        if not first_completed_reported and rec.get("status") == "COMPLETED":
            first_completed_reported = True
            write_json(REPORT_DIR / "first_completed_result.json", {
                "scope": "exploratory",
                "job": rec,
                "conditions": [r for r in run_rows],
            })
            print(f"[{utc_now()}] Saved first_completed_result.json for {job_id}", flush=True)

        write_json(REPORT_DIR / "execution_log.json", {
            "updated": utc_now(),
            "scope": "exploratory inspected folds and synthetic stresses; physical_alignment_validated=false",
            "head_commit": head,
            "track_ot_source_hash": src_hash,
            "runs": execution_records,
        })
        if all_metric_rows:
            write_csv(REPORT_DIR / "robustness_summary.csv", pd.DataFrame(all_metric_rows))

    print(f"\n[{utc_now()}] Campaign finished. Runs processed: {len(execution_records)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
