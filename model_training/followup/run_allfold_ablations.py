"""All-fold TRACK-OT++ ablation generator, resumable runner, and bounded/compute ledger.

Generates matched ablation configs from multifold_full (Folds 2-3 Seeds 42-44
plus Fold 1 Seeds 43-44; reusing verified Fold 1 Seed 42 and all 9 full runs
without refitting), runs jobs on CUDA with strict per-epoch checkpoint resume,
and summarizes comparable compute costs + bounded-chainage-v1 metrics.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import pandas as pd
import torch

FOLLOWUP = Path(__file__).resolve().parent
TRAINING = FOLLOWUP.parent
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str((FOLLOWUP / "bounded_source").resolve()))

from railvivid.common import file_hash, read_json, utc_now, write_json
from railvivid.metrics import classification_metrics as bounded_cls, select_threshold as bounded_select
from railvivid.events import EVENT_PROTOCOL, EventScorer
from railvivid.replay import OPERATING_RULE
from track_ot.config import load_config, source_fingerprint
from track_ot.runner import evaluate, run_path, train, verify_run


MULTIFOLD_CFG_DIR = TRAINING / "artifacts" / "plans" / "multifold_full" / "configs"
MULTIFOLD_OUT_DIR = TRAINING / "artifacts" / "track_ot_multifold"
CORE_FOLD1_OUT_DIR = TRAINING / "artifacts" / "track_ot"
ABLATION_OUT_DIR = TRAINING / "artifacts" / "track_ot_ablations_multifold"
PLAN_DIR = FOLLOWUP / "plans" / "allfold_ablations"
REPORT_DIR = FOLLOWUP / "ablation_multifold_evidence"

# Order variants fastest-first based on measured Fold 1 RTX 5070 epoch timings
VARIANTS = ("vibration", "no_cross_run", "generic_ot", "no_drift")


def mutate_variant(base_full: dict, variant: str, fold: int, seed: int) -> dict:
    c = copy.deepcopy(base_full)
    if variant == "vibration":
        c["encoder"]["patch_pooling"] = False
        c["transport"]["matching"] = "vibration"
        c["transport"]["learn_drift"] = False
        c["loss"]["crossing_weight"] = 0.0
        c["loss"]["equivariance_weight"] = 0.0
        c["loss"]["cycle_weight"] = 0.0
        c["loss"]["transport_weight"] = 0.0
        c["training"]["modality_dropout"] = 0.0
    elif variant == "generic_ot":
        c["encoder"]["position_features"] = False
        c["transport"]["geometry"] = False
        c["transport"]["physical_mask"] = False
        c["transport"]["learn_drift"] = False
        c["loss"]["crossing_weight"] = 0.0
        c["loss"]["equivariance_weight"] = 0.0
        c["loss"]["cycle_weight"] = 0.0
        c["loss"]["transport_weight"] = 0.0
    elif variant == "no_drift":
        c["transport"]["learn_drift"] = False
        c["loss"]["drift_regularization"] = 0.0
        c["loss"]["equivariance_weight"] = 0.0
    elif variant == "no_cross_run":
        c["loss"]["recurrence_weight"] = 0.0
        c["loss"]["cycle_weight"] = 0.0
    else:
        raise ValueError(f"Unknown variant: {variant}")

    c["base_config"] = str((MULTIFOLD_CFG_DIR / f"base_fold{fold}_s{seed}.json").resolve())
    c["experiment"]["name"] = f"track_ot_pp_fold{fold}_{variant}_s{seed}"
    c["experiment"]["output"] = str(ABLATION_OUT_DIR.resolve())
    c["experiment"]["notes"] = (
        f"Controlled all-fold ablation ({variant}, Fold {fold}, Seed {seed}) matching multifold_full "
        f"cohort and FP32 budget on RTX 5070."
    )
    return c


def build_jobs(folds=(2, 3, 1), seeds=(42, 43, 44)):
    cfg_dir = PLAN_DIR / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ABLATION_OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    # Seed 42 on Folds 2 & 3 prioritized first (since Fold 1 Seed 42 already exists)
    ordered_pairs = []
    for s in seeds:
        for v in VARIANTS:
            for f in folds:
                if f == 1 and s == 42:
                    continue
                ordered_pairs.append((f, s, v))

    for f, s, v in ordered_pairs:
        full_cfg = read_json(MULTIFOLD_CFG_DIR / f"track_ot_pp_fold{f}_full_s{s}.json")
        mut = mutate_variant(full_cfg, v, f, s)
        cfg_path = cfg_dir / f"track_ot_pp_fold{f}_{v}_s{s}.json"
        write_json(cfg_path, mut)
        jobs.append({
            "id": mut["experiment"]["name"],
            "fold": f,
            "seed": s,
            "variant": v,
            "config": str(cfg_path),
            "config_sha256": file_hash(cfg_path),
        })
    write_json(PLAN_DIR / "plan.json", {
        "created": utc_now(),
        "source_fingerprint": source_fingerprint(),
        "jobs": jobs,
    })
    return jobs


def inspect_run_record(job_id: str, fold: int, seed: int, variant: str, folder: Path, sites: pd.DataFrame) -> dict:
    done = (folder / "DONE.json").is_file()
    eval_ready = (folder / "evaluations" / "test_clean" / "READY.json").is_file()
    last_pt = (folder / "last.pt").is_file()
    fail_json = (folder / "FAILURE.json").is_file()
    epochs = sorted((folder / "epochs").glob("*.json")) if (folder / "epochs").is_dir() else []

    train_s = sum(read_json(e)["training_seconds"] for e in epochs) if epochs else 0.0
    total_s = sum(read_json(e)["epoch_seconds"] for e in epochs) if epochs else 0.0
    peak_gb = (
        max(read_json(e)["peak_cuda_allocated_bytes"] for e in epochs) / (1024 ** 3)
        if epochs else None
    )

    if done and eval_ready:
        status = "COMPLETED"
    elif done:
        status = "TRAINED_PENDING_EVAL"
    elif last_pt:
        status = f"IN_PROGRESS_RESUMABLE_EP{len(epochs)}"
    elif fail_json:
        status = "FAILED_RESUMABLE"
    elif folder.exists():
        status = "INITIALIZED"
    else:
        status = "QUEUED"

    row = {
        "job_id": job_id,
        "fold": fold,
        "seed": seed,
        "variant": variant,
        "status": status,
        "epochs_completed": len(epochs),
        "train_seconds": round(train_s, 2) if epochs else None,
        "total_epoch_seconds": round(total_s, 2) if epochs else None,
        "peak_cuda_gb": round(peak_gb, 3) if peak_gb is not None else None,
        "checkpoint_resumable": last_pt,
        "artifact_dir": str(folder.relative_to(TRAINING)),
        "test_ap": None,
        "test_roc_auc": None,
        "test_brier": None,
        "bounded_threshold": None,
        "bounded_hits": None,
        "bounded_false_alerts": None,
        "bounded_fa_per_km": None,
    }
    if status == "COMPLETED" and (folder / "validation_predictions.csv").is_file():
        val_df = pd.read_csv(folder / "validation_predictions.csv")
        test_df = pd.read_csv(folder / "evaluations" / "test_clean" / "predictions.csv")
        m_legacy = read_json(folder / "evaluations" / "test_clean" / "metrics.json")
        thresh = bounded_select(val_df, sites, OPERATING_RULE)
        ev, _ = EventScorer(test_df, sites).score(thresh)
        row.update({
            "test_ap": m_legacy["average_precision"],
            "test_roc_auc": m_legacy["roc_auc"],
            "test_brier": m_legacy["brier"],
            "bounded_threshold": thresh,
            "bounded_hits": ev["true_positive_events"],
            "bounded_false_alerts": ev["false_positive_events"],
            "bounded_fa_per_km": ev["false_alarms_per_km"],
        })
    return row


def atomic_write_csv(df: pd.DataFrame, target: Path):
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    for _ in range(5):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            time.sleep(0.2)
    os.replace(tmp, target)


def write_ledger(jobs: list[dict]):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plan_file = PLAN_DIR / "plan.json"
    all_jobs = read_json(plan_file)["jobs"] if plan_file.is_file() else jobs
    sites = pd.read_csv(TRAINING / "artifacts" / "railvivid_v1" / "sites.csv")
    rows = []
    # 1. Include all 9 published full runs
    for f in (1, 2, 3):
        for s in (42, 43, 44):
            rows.append(inspect_run_record(
                f"track_ot_pp_fold{f}_full_s{s}", f, s, "full",
                MULTIFOLD_OUT_DIR / f"track_ot_pp_fold{f}_full_s{s}", sites
            ))
    # 2. Include existing Fold 1 Seed 42 core ablations
    for v in VARIANTS:
        rows.append(inspect_run_record(
            f"track_ot_pp_fold1_{v}_s42", 1, 42, v,
            CORE_FOLD1_OUT_DIR / f"track_ot_pp_fold1_{v}_s42", sites
        ))
    # 3. Include all new multifold ablation jobs from complete plan
    for job in all_jobs:
        rows.append(inspect_run_record(
            job["id"], job["fold"], job["seed"], job["variant"],
            ABLATION_OUT_DIR / job["id"], sites
        ))
    df = pd.DataFrame(rows).sort_values(["fold", "seed", "variant"]).reset_index(drop=True)
    atomic_write_csv(df, REPORT_DIR / "ablation_status_and_compute.csv")
    comp = df[df["status"] == "COMPLETED"]
    if not comp.empty:
        summary = comp.groupby("variant", as_index=False)[
            ["epochs_completed", "train_seconds", "total_epoch_seconds", "peak_cuda_gb", "test_ap", "test_roc_auc", "test_brier", "bounded_hits", "bounded_fa_per_km"]
        ].mean()
        atomic_write_csv(summary, REPORT_DIR / "completed_summary.csv")
    write_json(REPORT_DIR / "protocol.json", {
        "updated": utc_now(),
        "scorer": EVENT_PROTOCOL,
        "operating_rule": OPERATING_RULE,
        "source_fingerprint": source_fingerprint(),
        "total_jobs": len(df),
        "completed_jobs": int((df["status"] == "COMPLETED").sum()),
    })
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--ledger-only", action="store_true")
    parser.add_argument("--no-rebuild-plan", action="store_true")
    parser.add_argument("--max-jobs", type=int, default=0, help="0 runs all queued jobs")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--folds", type=int, nargs="+", default=[2, 3, 1])
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS))
    args = parser.parse_args()

    if args.torch_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(args.torch_threads)
        os.environ["MKL_NUM_THREADS"] = str(args.torch_threads)
        torch.set_num_threads(args.torch_threads)

    if args.no_rebuild_plan and (PLAN_DIR / "plan.json").is_file():
        all_jobs = read_json(PLAN_DIR / "plan.json")["jobs"]
        by_key = {(j["fold"], j["seed"], j["variant"]): j for j in all_jobs}
        jobs = [by_key[(f, s, v)] for s in args.seeds for v in args.variants for f in args.folds if (f, s, v) in by_key]
    else:
        jobs = build_jobs(folds=tuple(args.folds), seeds=tuple(args.seeds))
    df = write_ledger(jobs)
    if args.prepare_only or args.ledger_only:
        print(df[["job_id", "status", "epochs_completed", "train_seconds", "test_ap"]].to_string(index=False))
        return

    ran = 0
    for job in jobs:
        if args.max_jobs and ran >= args.max_jobs:
            break
        c = load_config(Path(job["config"]))
        folder = run_path(c)
        done_file = folder / "DONE.json"
        eval_ready = folder / "evaluations" / "test_clean" / "READY.json"
        if (folder / "ACTIVE.lock").is_file():
            print(f"[{utc_now()}] Skipping {job['id']} (locked by another worker)", flush=True)
            continue
        if done_file.is_file() and eval_ready.is_file():
            verify_run(folder)
            continue
        print(f"\n[{utc_now()}] Running {job['id']}...", flush=True)
        t0 = time.perf_counter()
        if not done_file.is_file():
            resume = (folder / "last.pt").is_file() and (folder / "run.json").is_file()
            train(c, on_training_device=True, resume=resume)
        if not eval_ready.is_file():
            evaluate(c, partition="test", device="cuda")
        elapsed = time.perf_counter() - t0
        print(f"[{utc_now()}] Finished {job['id']} in {elapsed / 60:.2f} min", flush=True)
        ran += 1
        df = write_ledger(jobs)

    print("\n=== ALL-FOLD ABLATION LEDGER ===")
    print(df[["job_id", "status", "epochs_completed", "train_seconds", "test_ap", "bounded_hits"]].to_string(index=False))


if __name__ == "__main__":
    main()
