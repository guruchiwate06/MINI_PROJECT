"""Core continuous scoring, candidate extraction, referral selection, and lineage helpers for CPRR."""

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

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO_ROOT = Path(__file__).resolve().parents[2]
RAIL_CARE_DIR = REPO_ROOT / "model_training" / "rail_care"
BOUNDED_DIR = REPO_ROOT / "model_training" / "followup" / "bounded_source"
FOLLOWUP_DIR = REPO_ROOT / "model_training" / "followup"
MODEL_TRAINING_DIR = REPO_ROOT / "model_training"

for _p in reversed((RAIL_CARE_DIR, BOUNDED_DIR, FOLLOWUP_DIR, MODEL_TRAINING_DIR)):
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import railvivid as _rv  # noqa: E402

for _rv_sub in (BOUNDED_DIR / "railvivid", MODEL_TRAINING_DIR / "railvivid"):
    if _rv_sub.exists() and str(_rv_sub) not in _rv.__path__:
        _rv.__path__.append(str(_rv_sub))

DEFAULT_ARTIFACTS = Path(
    os.environ.get("RAILVIVID_ARTIFACTS", "E:/Mini-Project/code/worktrees/MINI_PROJECT_research_replays/model_training/artifacts")
)
DEFAULT_WAVEFORMS = Path(os.environ.get("RAILVIVID_WAVEFORMS", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/railvivid_v1"))
DEFAULT_ORIG_CKPT = Path(os.environ.get("RAILVIVID_ORIG_CKPT", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/checkpoints_a8c998b"))
DEFAULT_REPAIR_CKPT = Path(
    os.environ.get("RAILVIVID_REPAIR_CKPT", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/temporal_repair_e866425/checkpoints")
)
DEFAULT_CACHE_DIR = Path(
    os.environ.get("RAILVIVID_CACHE_DIR", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/deep_diagnosis/private_cache")
)
DEFAULT_CPRR_PRIVATE = Path(
    os.environ.get("CPRR_PRIVATE_DIR", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/cprr_private")
)

FOLDS = (1, 2, 3)
SEEDS = (42, 43, 44)
ROBUST18_SUFFIXES = ("iqr", "mad", "entropy")
ROBUST18_COLS = [f"channel{ch}_{suf}" for ch in range(1, 7) for suf in ROBUST18_SUFFIXES]
ROBUST18_COLS_ORDERED = [f"channel{ch}_iqr" for ch in range(1, 7)] + [f"channel{ch}_mad" for ch in range(1, 7)] + [
    f"channel{ch}_entropy" for ch in range(1, 7)
]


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
    if len(lower) == 0:
        return np.zeros(0, dtype=int)
    return np.r_[0, np.cumsum(lower[1:] > upper[:-1] + 1e-6)].astype(int)


def load_cached_split(fold: int, seed: int, part: str, *, cache_dir: Path = DEFAULT_CACHE_DIR) -> pd.DataFrame:
    df = pd.read_pickle(cache_dir / f"fold{fold}_seed{seed}_{part}.pkl")
    if part == "train_oof" and "inner_fold" in df.columns:
        df = df.loc[df["inner_fold"] >= 0].reset_index(drop=True)
    return df


def fit_rf18_softambig(sub_tr: pd.DataFrame, seed: int, fcols: list[str] | None = None, *, ambig_max_m: float = 10.0, ambig_weight: float = 0.5):
    """Fit RF with exact 6-10m soft ambiguity weighting strictly on provided training rows."""
    from v2_models import make_rf

    cols = list(fcols) if fcols is not None else [c for c in sub_tr.columns if c.startswith("channel")]
    dx = sub_tr["site_distance_m"].to_numpy(dtype=float)
    y_o = sub_tr["label"].to_numpy(dtype=int)
    elig = sub_tr["eligible_supervised"].to_numpy(dtype=bool) & np.isin(y_o, (0, 1))
    amb = (dx > 6.0) & (dx <= ambig_max_m)
    # Guard: soft ambiguity promotion applies ONLY when site_id is valid in this training frame
    if "site_id" in sub_tr.columns:
        valid_sites = set(sub_tr.loc[elig & (y_o == 1), "site_id"].dropna().astype(int).tolist())
        if valid_sites:
            amb = amb & sub_tr["site_id"].isin(valid_sites).to_numpy(dtype=bool)

    w = np.ones(len(sub_tr), dtype=float)
    w[amb] = ambig_weight
    ny = y_o.copy()
    ny[amb] = 1
    nel = elig | amb
    model = make_rf(seed)
    model.fit(sub_tr.loc[nel, cols], ny[nel], sample_weight=w[nel])
    return model


def build_continuous_map(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    kernel: str = "box",
    radius_m: float = 10.0,
    step_m: float = 0.5,
    support_origin_m: float = 0.0,
    raw_weight: float = 0.5,
) -> pd.DataFrame:
    """Target-free unquantized continuous spatial scorer strictly inside common observed 5m support bounds."""
    from railvivid.repeated import segment_table
    from railvivid.spatial_consensus import _local_scores

    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    base_segs = segment_table(scored, sites, 5.0, 6.0, 18.0, origin_m=support_origin_m)
    run_ids = sorted(base_segs.run_id.unique())
    out_rows = []
    for run_id in run_ids:
        sub_w = scored.loc[scored.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        sub_s = base_segs.loc[base_segs.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        low_s = sub_s["support_min_m"].to_numpy(dtype=float)
        up_s = sub_s["support_max_m"].to_numpy(dtype=float)
        comp_s = support_components(low_s, up_s)
        if len(comp_s) == 0:
            continue

        grid_pts, g_low_pts, g_high_pts = [], [], []
        for c_id in np.unique(comp_s):
            cmask = comp_s == c_id
            cmin, cmax = float(low_s[cmask].min()), float(up_s[cmask].max())
            n_bins = max(1, int(round((cmax - cmin) / step_m)))
            edges = np.linspace(cmin, cmax, n_bins + 1)
            grid_pts.append(0.5 * (edges[:-1] + edges[1:]))
            g_low_pts.append(edges[:-1])
            g_high_pts.append(edges[1:])
        gx = np.concatenate(grid_pts)
        g_low = np.concatenate(g_low_pts)
        g_high = np.concatenate(g_high_pts)

        pos_w = sub_w["chainage_m"].to_numpy(dtype=float)
        prob_w = sub_w["probability"].to_numpy(dtype=float)
        comp_w = support_components(sub_w["support_min_m"].to_numpy(float), sub_w["support_max_m"].to_numpy(float))
        w_local = _local_scores(prob_w[None, :], pos_w, comp_w, raw_weight=raw_weight)[0]

        dx = gx[:, None] - pos_w[None, :]
        adx = np.abs(dx)
        if radius_m <= 0.0:
            # Nearest-window continuous sampling (zero spatial smoothing)
            nn_idx = np.argmin(adx, axis=1)
            cscore = w_local[nn_idx]
        else:
            inside = adx <= radius_m
            if kernel == "box":
                K = inside.astype(float)
            elif kernel == "triangle":
                K = np.where(inside, np.maximum(0.0, 1.0 - adx / radius_m), 0.0)
            elif kernel == "epanechnikov":
                u = np.clip(adx / radius_m, 0.0, 1.0)
                K = np.where(inside, 1.0 - u * u, 0.0)
            elif kernel == "cosine":
                u = np.clip(adx / radius_m, 0.0, 1.0)
                K = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * u)), 0.0)
            elif kernel == "gaussian":
                sig = 0.5 * radius_m
                K = np.where(adx <= 3.0 * sig, np.exp(-0.5 * (dx / sig) ** 2), 0.0)
            else:
                raise ValueError(f"Unknown kernel: {kernel}")
            denom = K.sum(axis=1)
            cscore = np.divide(K @ w_local, denom, out=np.zeros(len(gx)), where=denom > 1e-12)

        cscore = np.clip(np.nan_to_num(cscore, nan=0.0), 0.0, 1.0)
        out_rows.append(
            pd.DataFrame(
                dict(
                    run_id=run_id,
                    chainage_m=gx,
                    probability=cscore,
                    support_min_m=g_low,
                    support_max_m=g_high,
                )
            )
        )
    return pd.concat(out_rows, ignore_index=True) if out_rows else base_segs.iloc[0:0].copy()


def compute_multiscale_maps(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    radii: tuple[float, ...] = (0.0, 3.0, 5.0, 10.0, 15.0),
    kernel: str = "box",
    step_m: float = 0.5,
) -> dict[float, pd.DataFrame]:
    """Compute aligned continuous score tables at multiple spatial scales over exact common 0.5m grid."""
    return {
        r: build_continuous_map(frame, scores, sites, kernel=kernel, radius_m=r, step_m=step_m)
        for r in radii
    }


def peak_filter_mask(score_table: pd.DataFrame) -> np.ndarray:
    """Boolean mask picking strict local maxima (>= left and >= right) within contiguous components."""
    mask = np.zeros(len(score_table), dtype=bool)
    ordered = score_table.reset_index()
    for _, sub in ordered.groupby("run_id", sort=False):
        sub_s = sub.sort_values("chainage_m")
        orig_idx = sub_s["index"].to_numpy(int)
        p = sub_s["probability"].to_numpy(float)
        comp = support_components(sub_s["support_min_m"].to_numpy(float), sub_s["support_max_m"].to_numpy(float))
        for i in range(len(p)):
            l_ok = (i == 0) or (comp[i - 1] != comp[i]) or (p[i] >= p[i - 1])
            r_ok = (i == len(p) - 1) or (comp[i + 1] != comp[i]) or (p[i] >= p[i + 1])
            if l_ok and r_ok:
                mask[orig_idx[i]] = True
    return mask


def extract_continuous_peaks(
    score_df: pd.DataFrame,
    *,
    mode: str = "local_max",
    min_peak_dist_m: float = 3.0,
    min_prominence: float = 0.0,
    step_m: float = 0.5,
    refine_centroid_m: float = 0.0,
) -> pd.DataFrame:
    """Extract deduplicated peak candidates from one run or multi-run continuous score table without targets."""
    rows = []
    for run_id, sub in score_df.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m").reset_index(drop=True)
        x = sub["chainage_m"].to_numpy(dtype=float)
        p = sub["probability"].to_numpy(dtype=float)
        lo = sub["support_min_m"].to_numpy(dtype=float)
        hi = sub["support_max_m"].to_numpy(dtype=float)
        comp = support_components(lo, hi)
        dist_bins = max(1, int(round(min_peak_dist_m / step_m)))

        for c_id in np.unique(comp):
            idx_c = np.flatnonzero(comp == c_id)
            if len(idx_c) == 0:
                continue
            xc = x[idx_c]
            pc = p[idx_c]
            loc_min, loc_max = float(lo[idx_c].min()), float(hi[idx_c].max())

            if mode == "all_grid":
                sel = np.arange(len(pc))
            elif mode == "local_max":
                pks = []
                i = 0
                while i < len(pc):
                    j = i
                    while j + 1 < len(pc) and abs(pc[j + 1] - pc[i]) <= 1e-12:
                        j += 1
                    l_ok = (i == 0) or (pc[i] > pc[i - 1])
                    r_ok = (j == len(pc) - 1) or (pc[j] > pc[j + 1])
                    if l_ok and r_ok:
                        pks.append((i + j) // 2)
                    i = j + 1
                sel = np.asarray(pks, dtype=int)
            elif mode in ("prominence", "min_dist", "plateau_aware"):
                pks, props = find_peaks(
                    pc,
                    distance=dist_bins if mode != "plateau_aware" else max(1, int(round(2.0 / step_m))),
                    prominence=min_prominence if mode == "prominence" else 1e-5,
                    plateau_size=(1, 100),
                )
                # Include strong boundary endpoints if strictly descending/ascending
                cand_list = list(pks)
                if len(pc) >= 2 and pc[0] > pc[1] + 1e-4:
                    if not cand_list or xc[cand_list[0]] - xc[0] >= min_peak_dist_m:
                        cand_list.insert(0, 0)
                if len(pc) >= 2 and pc[-1] > pc[-2] + 1e-4:
                    if not cand_list or xc[-1] - xc[cand_list[-1]] >= min_peak_dist_m:
                        cand_list.append(len(pc) - 1)
                sel = np.asarray(sorted(set(cand_list)), dtype=int)
            else:
                raise ValueError(f"Unknown extraction mode: {mode}")

            for k_idx in sel:
                cx = float(xc[k_idx])
                if refine_centroid_m > 0.0:
                    m = np.abs(xc - cx) <= refine_centroid_m
                    w = np.maximum(0.0, pc[m] - np.min(pc[m])) ** 2
                    if w.sum() > 1e-12:
                        cx = float(np.clip(np.sum(xc[m] * w) / w.sum(), loc_min + 0.05, loc_max - 0.05))
                rows.append(
                    dict(
                        run_id=str(run_id),
                        chainage_m=cx,
                        raw_grid_x_m=float(xc[k_idx]),
                        probability=float(pc[k_idx]),
                        support_min_m=float(min(cx, lo[idx_c[k_idx]])),
                        support_max_m=float(max(cx, hi[idx_c[k_idx]])),
                        comp_min_m=loc_min,
                        comp_max_m=loc_max,
                        comp_id=int(c_id),
                        grid_idx=int(idx_c[k_idx]),
                    )
                )
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["run_id", "chainage_m"], kind="mergesort").reset_index(drop=True)
    return out


def select_referrals(
    score_df: pd.DataFrame,
    budget: int,
    *,
    mode: str = "greedy",
    min_spacing_m: float = 20.0,
    candidate_mask: np.ndarray | None = None,
) -> pd.DataFrame:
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


def evaluate_referrals(
    score_table: pd.DataFrame,
    sites: pd.DataFrame,
    *,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
    peaks_only: bool = False,
    selectors: tuple[str, ...] = ("greedy", "exact"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from railvivid.events import EventScorer

    event_rows, site_rows = [], []
    site_meta = sites.set_index("id")
    for run_id, sub in score_table.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m", kind="mergesort").reset_index(drop=True)
        cand_mask = peak_filter_mask(sub) if peaks_only else None
        for sel in selectors:
            refs = select_referrals(sub, budget, mode=sel, min_spacing_m=min_spacing_m, candidate_mask=cand_mask)
            metrics, locs = EventScorer(refs, sites, tolerance_m=tolerance_m).score(1.0, details=True)
            cov = locs.loc[locs.site_id.notna()]
            errs = cov.loc[cov.status.eq("true_positive"), "error_m"].dropna()
            chosen = refs.loc[refs["probability"] >= 1.0]
            event_rows.append(
                dict(
                    run_id=str(run_id),
                    selector=sel,
                    matches=int(metrics["true_positive_events"]),
                    opportunities=int(metrics["covered_site_traversals"]),
                    referrals=int(len(chosen)),
                    mae_m=float(errs.mean()) if len(errs) else np.nan,
                    referral_chainages=[round(float(x), 4) for x in chosen["chainage_m"].tolist()],
                    referral_scores=[round(float(x), 6) for x in sub.loc[refs["probability"] >= 1.0, "probability"].tolist()],
                )
            )
            for row in cov.itertuples(index=False):
                site_rows.append(
                    dict(
                        run_id=str(run_id),
                        selector=sel,
                        site_id=int(row.site_id),
                        site_chainage_m=float(site_meta.loc[int(row.site_id), "chainage_m"]),
                        matched=int(row.status == "true_positive"),
                        nearest_ref_m=float(row.alert_start_m) if pd.notna(row.alert_start_m) else np.nan,
                        error_m=float(row.error_m) if pd.notna(row.error_m) else np.nan,
                    )
                )
    return event_rows, site_rows
