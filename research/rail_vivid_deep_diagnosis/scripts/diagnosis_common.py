"""Shared paths, lineage, evaluation, and resource-logging helpers for Rail-VIVID deep diagnosis."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
RAIL_CARE_DIR = REPO_ROOT / "model_training" / "rail_care"
BOUNDED_DIR = REPO_ROOT / "model_training" / "followup" / "bounded_source"
FOLLOWUP_DIR = REPO_ROOT / "model_training" / "followup"
MODEL_TRAINING_DIR = REPO_ROOT / "model_training"

for _p in reversed((RAIL_CARE_DIR, BOUNDED_DIR, FOLLOWUP_DIR, MODEL_TRAINING_DIR)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import railvivid as _rv  # noqa: E402

for _rv_sub in (BOUNDED_DIR / "railvivid", MODEL_TRAINING_DIR / "railvivid"):
    if _rv_sub.exists() and str(_rv_sub) not in _rv.__path__:
        _rv.__path__.append(str(_rv_sub))

DEFAULT_ARTIFACTS = Path(os.environ.get("RAILVIVID_ARTIFACTS", "E:/Mini-Project/code/worktrees/MINI_PROJECT_research_replays/model_training/artifacts"))
DEFAULT_WAVEFORMS = Path(os.environ.get("RAILVIVID_WAVEFORMS", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/railvivid_v1"))
DEFAULT_ORIG_CKPT = Path(os.environ.get("RAILVIVID_ORIG_CKPT", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/checkpoints_a8c998b"))
DEFAULT_REPAIR_CKPT = Path(os.environ.get("RAILVIVID_REPAIR_CKPT", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/temporal_repair_e866425/checkpoints"))
DEFAULT_CACHE_DIR = Path(os.environ.get("RAILVIVID_CACHE_DIR", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/deep_diagnosis/private_cache"))
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "research" / "rail_vivid_deep_diagnosis" / "evidence"
DEFAULT_FIGURES_DIR = REPO_ROOT / "research" / "rail_vivid_deep_diagnosis" / "figures"

FOLDS = (1, 2, 3)
SEEDS = (42, 43, 44)
DEFAULT_CHANNELS = (1, 2, 3, 4, 5, 6)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv_lf(path: Path, frame: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def write_json_lf(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def query_gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mib": int(parts[1]),
            "vram_free_mib": int(parts[2]),
            "vram_total_mib": int(parts[3]),
            "gpu_util_pct": int(parts[4]),
            "gpu_temp_c": int(parts[5]),
        }
    except Exception as exc:
        return {"gpu_query_error": str(exc)}


def start_timer() -> float:
    return time.perf_counter()


def stop_timer(t0: float) -> float:
    return round(time.perf_counter() - t0, 4)


def support_components(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Contiguous observed support interval components from sorted bounds."""
    if len(lower) == 0:
        return np.zeros(0, dtype=int)
    return np.r_[0, np.cumsum(lower[1:] > upper[:-1] + 1e-6)].astype(int)


def aggregate_segments(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    grid_m: float = 5.0,
    origin_m: float = 0.0,
    positive_radius_m: float = 6.0,
    buffer_radius_m: float = 18.0,
    aggregation: str = "mean",
) -> pd.DataFrame:
    """Project window predictions to discrete grid segments using canonical bounded_source logic."""
    from railvivid.repeated import segment_table
    from railvivid.spatial_consensus import score_passes

    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    segments = segment_table(scored, sites, grid_m, positive_radius_m, buffer_radius_m, origin_m=origin_m)
    rows = []
    for run_id in sorted(segments.run_id.unique()):
        rows.append(score_passes(segments, [run_id], aggregation).assign(run_id=run_id))
    if not rows:
        return segments.iloc[0:0].copy()
    return pd.concat(rows, ignore_index=True)


def select_referrals(
    score_df: pd.DataFrame,
    budget: int,
    *,
    mode: str = "greedy",
    min_spacing_m: float = 20.0,
    candidate_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Select constrained referrals matching fixed_referrals (greedy) or exact_additive (DP),
    preserving all support rows with 1.0 at selected rows and 0.0 elsewhere."""
    from railvivid.spatial_consensus import fixed_referrals
    from referral_selection import exact_additive

    ordered = score_df.sort_values("chainage_m", kind="mergesort").reset_index(drop=True)
    if len(ordered) == 0:
        return ordered
    if mode == "greedy" and abs(min_spacing_m - 20.0) < 1e-9 and candidate_mask is None:
        return fixed_referrals(ordered, budget)

    pool_idx = np.arange(len(ordered)) if candidate_mask is None else np.flatnonzero(np.asarray(candidate_mask, dtype=bool))
    if len(pool_idx) == 0:
        return ordered.assign(probability=0.0)

    if mode == "exact":
        sub_pos = ordered["chainage_m"].to_numpy(dtype=float)[pool_idx]
        sub_scr = ordered["probability"].to_numpy(dtype=float)[pool_idx]
        chosen_sub = exact_additive(sub_pos, sub_scr, budget, min_spacing_m)
        picked = pool_idx[list(chosen_sub)].tolist()
    elif mode == "greedy":
        sub_pool = ordered.iloc[pool_idx].sort_values("probability", ascending=False, kind="mergesort")
        picked = []
        picked_x: list[float] = []
        for idx_r, row in sub_pool.iterrows():
            rx = float(row["chainage_m"])
            if all(abs(rx - cx) > min_spacing_m for cx in picked_x):
                picked.append(int(idx_r))
                picked_x.append(rx)
                if len(picked) >= budget:
                    break
    else:
        raise ValueError(f"Unknown selector mode: {mode}")

    sel_mask = np.zeros(len(ordered), dtype=float)
    sel_mask[picked] = 1.0
    return ordered.assign(probability=sel_mask)


def evaluate_score_table(
    score_table: pd.DataFrame,
    sites: pd.DataFrame,
    *,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
    selectors: tuple[str, ...] = ("greedy", "exact"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate greedy and/or exact referral selectors on an already positioned/scored candidate table."""
    from railvivid.events import EventScorer

    run_col = "run_id" if "run_id" in score_table.columns else None
    groups = [(str(r), df.copy()) for r, df in score_table.groupby(run_col, sort=True)] if run_col else [("all", score_table.copy())]
    event_rows, site_rows = [], []
    for run_label, sub in groups:
        sub = sub.sort_values("chainage_m", kind="mergesort").reset_index(drop=True)
        for sel_name in selectors:
            refs = select_referrals(sub, budget, mode=sel_name, min_spacing_m=min_spacing_m)
            metrics, locations = EventScorer(refs, sites, tolerance_m=tolerance_m).score(1.0, details=True)
            covered = locations.loc[locations.site_id.notna()].copy()
            errs = covered.loc[covered.status.eq("true_positive"), "error_m"].dropna()
            matched_ids = sorted(covered.loc[covered.status.eq("true_positive"), "site_id"].astype(int).tolist())
            covered_ids = sorted(covered.site_id.astype(int).tolist())
            chosen_mask = refs["probability"].to_numpy(dtype=float) >= 1.0
            event_rows.append(
                dict(
                    run_id=run_label,
                    selector=sel_name,
                    matches=int(metrics["true_positive_events"]),
                    opportunities=int(metrics["covered_site_traversals"]),
                    referrals=int(metrics["true_positive_events"] + metrics["false_positive_events"]),
                    mae_m=float(errs.mean()) if len(errs) else np.nan,
                    covered_ids=covered_ids,
                    matched_ids=matched_ids,
                    referral_chainages=[round(float(x), 4) for x in sub.loc[chosen_mask, "chainage_m"].tolist()],
                    referral_scores=[round(float(x), 6) for x in sub.loc[chosen_mask, "probability"].tolist()],
                )
            )
            for row in covered.itertuples(index=False):
                site_rows.append(
                    dict(
                        run_id=run_label,
                        selector=sel_name,
                        site_id=int(row.site_id),
                        site_chainage_m=float(sites.set_index("id").loc[int(row.site_id), "chainage_m"]),
                        matched=int(row.status == "true_positive"),
                        nearest_ref_m=float(row.alert_start_m) if pd.notna(row.alert_start_m) else np.nan,
                        nearest_dist_m=float(row.error_m) if pd.notna(row.error_m) else np.nan,
                    )
                )
    return event_rows, site_rows
