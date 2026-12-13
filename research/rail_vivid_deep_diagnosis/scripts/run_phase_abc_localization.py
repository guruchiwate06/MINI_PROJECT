"""Phases A, B, and C: End-to-End Failure Decomposition, Grid Aliasing, Sub-Grid Localization,
Coordinate Uncertainty Audit, and 9-Site Auditable Error Taxonomy."""

from __future__ import annotations

import os
import sys
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnosis_common import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_EVIDENCE_DIR,
    FOLDS,
    SEEDS,
    aggregate_segments,
    evaluate_score_table,
    start_timer,
    stop_timer,
    support_components,
    write_csv_lf,
    write_json_lf,
)
from railvivid.events import EventScorer
from railvivid.repeated import segment_table
from railvivid.spatial_consensus import _local_scores, fixed_referrals
from referral_selection import exact_additive
from run_track_ot_v2 import configure, spatial_scores


def load_cached(fold: int, seed: int, part: str) -> pd.DataFrame:
    df = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_{part}.pkl")
    if part == "train_oof" and "inner_fold" in df.columns:
        df = df.loc[df["inner_fold"] >= 0].reset_index(drop=True)
    return df


def build_spatial_table(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    method: str,
    grid_m: float = 5.0,
    origin_m: float = 0.0,
) -> pd.DataFrame:
    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    segments = segment_table(scored, sites, grid_m, 6.0, 18.0, origin_m=origin_m)
    proc_parts = []
    for run_id in sorted(segments.run_id.unique()):
        proc = spatial_scores(segments, [run_id], method).assign(run_id=run_id)
        proc_parts.append(proc)
    return pd.concat(proc_parts, ignore_index=True) if proc_parts else segments


def eval_spatial_arm(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    method: str,
    grid_m: float = 5.0,
    origin_m: float = 0.0,
    budget: int = 3,
    tolerance_m: float = 5.0,
    selectors: tuple[str, ...] = ("greedy", "exact"),
) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """Run exact pipeline projection + spatial_scores + greedy/exact selection."""
    proc_all = build_spatial_table(frame, scores, sites, method=method, grid_m=grid_m, origin_m=origin_m)
    ev, sr = evaluate_score_table(proc_all, sites, budget=budget, tolerance_m=tolerance_m, selectors=selectors)
    return ev, sr, proc_all


def common_support_mask_for_runs(frames: list[pd.DataFrame], grid_m: float, origin_m: float) -> set[int]:
    """Return segment indices supported by EVERY frame/run in a pool (no label usage)."""
    sets = []
    for f in frames:
        segs = np.floor((f["chainage_m"].to_numpy(dtype=float) - origin_m) / grid_m).astype(int)
        sets.append(set(segs.tolist()))
    return set.intersection(*sets) if sets else set()


def continuous_subgrid_scores(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    method: str,
    step_m: float = 0.5,
    sigma_m: float = 3.5,
    local_radius_m: float = 5.0,
    power: float = 2.0,
    grid_m: float = 5.0,
    origin_m: float = 0.0,
    min_spacing_m: float = 20.0,
) -> pd.DataFrame:
    """Strictly target-free continuous / sub-grid refinement within common observed support."""
    # Intersect observed contiguous [support_min_m, support_max_m] intervals across runs via common 5m segments
    # OR strictly common continuous intervals across runs in this split.
    from railvivid.events import coverage_intervals
    from railvivid.repeated import segment_table

    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    base_segs = segment_table(scored, sites, grid_m, 6.0, 18.0, origin_m=origin_m)
    run_ids = sorted(base_segs.run_id.unique())

    out_rows = []
    for run_id in run_ids:
        sub_w = scored.loc[scored.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        sub_s = base_segs.loc[base_segs.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        pos_s = sub_s["chainage_m"].to_numpy(dtype=float)
        low_s = sub_s["support_min_m"].to_numpy(dtype=float)
        up_s = sub_s["support_max_m"].to_numpy(dtype=float)
        comp_s = support_components(low_s, up_s)

        if method.startswith("discrete_"):
            # First get standard discrete local_then_smooth scores on 5m grid
            proc = spatial_scores(base_segs, [run_id], "local_then_smooth").assign(run_id=run_id)
            pos_s = proc["chainage_m"].to_numpy(dtype=float)
            low_s = proc["support_min_m"].to_numpy(dtype=float)
            up_s = proc["support_max_m"].to_numpy(dtype=float)
            comp_s = support_components(low_s, up_s)
            p_arr = proc["probability"].to_numpy(dtype=float)
            pos_w = sub_w["chainage_m"].to_numpy(dtype=float)
            prob_w = sub_w["probability"].to_numpy(dtype=float)
            comp_w = support_components(sub_w["support_min_m"].to_numpy(float), sub_w["support_max_m"].to_numpy(float))

            if method == "discrete_parabolic_5m":
                # Refine each local maximum bin using 3-point quadratic fit within same component
                refined_pos = pos_s.copy()
                for i in range(1, len(p_arr) - 1):
                    if comp_s[i - 1] == comp_s[i] == comp_s[i + 1] and (pos_s[i + 1] - pos_s[i - 1]) <= 2.1 * grid_m:
                        if p_arr[i] >= p_arr[i - 1] and p_arr[i] >= p_arr[i + 1]:
                            denom = p_arr[i - 1] - 2.0 * p_arr[i] + p_arr[i + 1]
                            if denom < -1e-9:
                                delta = 0.5 * (p_arr[i - 1] - p_arr[i + 1]) / denom
                                delta = float(np.clip(delta, -0.5, 0.5))
                                cand = pos_s[i] + delta * grid_m
                                margin = min(0.05, 0.1 * max(0.0, up_s[i] - low_s[i]))
                                refined_pos[i] = float(np.clip(cand, low_s[i] + margin, up_s[i] - margin))
                proc = proc.assign(chainage_m=refined_pos)
                out_rows.append(proc)
            elif method in ("discrete_centroid_r5", "discrete_centroid_r7_5"):
                rad = 5.0 if method.endswith("r5") else 7.5
                # Find discrete local contrast on native windows within support
                w_local = _local_scores(prob_w[None, :], pos_w, comp_w, raw_weight=0.5)[0]
                refined_pos = pos_s.copy()
                for i in range(len(proc)):
                    mask = (np.abs(pos_w - pos_s[i]) <= rad) & (pos_w >= low_s[i] - grid_m) & (pos_w <= up_s[i] + grid_m)
                    if mask.sum() >= 2:
                        loc_x = pos_w[mask]
                        loc_s = np.maximum(0.0, w_local[mask] - np.median(w_local[mask])) ** power
                        w_sum = loc_s.sum()
                        if w_sum > 1e-12:
                            cx = float(np.sum(loc_x * loc_s) / w_sum)
                            margin = min(0.05, 0.1 * max(0.0, up_s[i] - low_s[i]))
                            refined_pos[i] = float(np.clip(cx, low_s[i] + margin, up_s[i] - margin))
                proc = proc.assign(chainage_m=refined_pos)
                out_rows.append(proc)
            elif method == "discrete_no_snap_rms_center":
                # Keep standard local_then_smooth score per bin, but place candidate at local-contrast centroid inside bin!
                refined_pos = pos_s.copy()
                w_local = _local_scores(prob_w[None, :], pos_w, support_components(
                    sub_w["support_min_m"].to_numpy(float), sub_w["support_max_m"].to_numpy(float)), raw_weight=0.5)[0]
                seg_idx_w = np.floor((pos_w - origin_m) / grid_m).astype(int)
                seg_idx_s = np.floor((pos_s - origin_m) / grid_m).astype(int)
                for i, sg in enumerate(seg_idx_s):
                    m = seg_idx_w == sg
                    if m.sum() >= 1:
                        ww = np.maximum(w_local[m], 1e-6) ** power
                        cx = float(np.sum(pos_w[m] * ww) / np.sum(ww))
                        margin = min(0.05, 0.1 * max(0.0, up_s[i] - low_s[i]))
                        refined_pos[i] = float(np.clip(cx, low_s[i] + margin, up_s[i] - margin))
                proc = proc.assign(chainage_m=refined_pos)
                out_rows.append(proc)
        else:
            # Purely continuous density on native windows sampled inside exact common support intervals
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
            w_local = _local_scores(prob_w[None, :], pos_w, comp_w, raw_weight=0.5)[0]

            # Nadaraya-Watson kernel smoothing with bounded radius over local-normalized window scores
            dx = gx[:, None] - pos_w[None, :]
            if method.startswith("cont_gauss_sig"):
                K = np.exp(-0.5 * (dx / sigma_m) ** 2)
                K *= np.abs(dx) <= 3.0 * sigma_m
                denom = K.sum(axis=1)
                cscore = np.divide(K @ w_local, denom, out=np.zeros(len(gx)), where=denom > 1e-12)
            elif method == "cont_multiscale_coarse5_fine1_5":
                Kc = np.exp(-0.5 * (dx / 5.0) ** 2) * (np.abs(dx) <= 15.0)
                dc = Kc.sum(axis=1)
                sc_coarse = np.divide(Kc @ w_local, dc, out=np.zeros(len(gx)), where=dc > 1e-12)
                Kf = np.exp(-0.5 * (dx / 1.5) ** 2) * (np.abs(dx) <= 4.5)
                df = Kf.sum(axis=1)
                sc_fine = np.divide(Kf @ w_local, df, out=np.zeros(len(gx)), where=df > 1e-12)
                cscore = 0.70 * sc_coarse + 0.30 * sc_fine
            elif method == "cont_box10_unquantized":
                Kb = (np.abs(dx) <= 10.0).astype(float)
                db = Kb.sum(axis=1)
                cscore = np.divide(Kb @ w_local, db, out=np.zeros(len(gx)), where=db > 1e-12)
            elif method == "cont_peak_prominence_sig3_5":
                K = np.exp(-0.5 * (dx / sigma_m) ** 2) * (np.abs(dx) <= 3.0 * sigma_m)
                denom = K.sum(axis=1)
                base_s = np.divide(K @ w_local, denom, out=np.zeros(len(gx)), where=denom > 1e-12)
                pks, _ = find_peaks(base_s, distance=int(max(1, round(5.0 / step_m))))
                cscore = base_s.copy()
                if len(pks):
                    cscore[pks] += 0.05
            else:
                raise ValueError(method)

            cscore = np.clip(np.nan_to_num(cscore, nan=0.0), 0.0, 1.0)
            rows_df = pd.DataFrame(
                dict(
                    run_id=run_id,
                    chainage_m=gx,
                    probability=cscore,
                    support_min_m=g_low,
                    support_max_m=g_high,
                )
            )
            out_rows.append(rows_df)
    return pd.concat(out_rows, ignore_index=True)


def run_phase_b1_grid_aliasing(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify resolution & origin aliasing and separate coverage vs discretization."""
    rows = []
    # Exact geometric center error floor per site for every (grid_m, origin_m)
    geom_rows = []
    configs = (
        [(1.0, 0.0), (2.0, 0.0), (2.5, 0.0), (2.5, 1.25), (10.0, 0.0)]
        + [(5.0, round(0.5 * i, 2)) for i in range(10)]
    )
    for grid_m, origin_m in configs:
        for s in sites.itertuples(index=False):
            sx = float(s.chainage_m)
            seg = int(np.floor((sx - origin_m) / grid_m))
            # Check center of containing bin and adjacent bins
            c_dists = sorted(abs((origin_m + (seg + k + 0.5) * grid_m) - sx) for k in (-1, 0, 1))
            geom_rows.append(
                dict(
                    grid_m=grid_m,
                    origin_m=origin_m,
                    site_id=int(s.id),
                    site_chainage_m=sx,
                    nearest_bin_center_err_m=c_dists[0],
                    second_bin_center_err_m=c_dists[1],
                    containing_within_5m=int(c_dists[0] <= 5.0),
                    second_bin_within_5m=int(c_dists[1] <= 5.0),
                )
            )

    # Evaluate across folds & seeds on TEST (exposed grid benchmark comparison) and VALIDATION (dev)
    arm_specs = [
        ("rf18", "local_then_smooth", "p_rf18"),
        ("blend25_narrow", "local_then_smooth", "p_blend25_narrow"),
        ("rf18_local_mean", "local_mean", "p_rf18"),
        ("rf18_mean", "mean", "p_rf18"),
        ("archive_local_then_smooth", "local_then_smooth", "p_archive_blend"),
    ]
    for part_label, cache_key, budgets in (("test", "test", (3,)), ("validation", "valid", (1, 3))):
        cache = {(f, s): load_cached(f, s, cache_key) for f in FOLDS for s in SEEDS}
        for grid_m, origin_m in configs:
            for arm_name, spatial_m, prob_col in arm_specs:
                acc = {
                    (b, sel): [0, 0, [], {}, {}]
                    for b in budgets
                    for sel in ("greedy", "exact")
                }
                for fold, seed in product(FOLDS, SEEDS):
                    df = cache[(fold, seed)]
                    proc_all = build_spatial_table(
                        df, df[prob_col].to_numpy(), sites, method=spatial_m, grid_m=grid_m, origin_m=origin_m
                    )
                    for budget in budgets:
                        ev, sr = evaluate_score_table(proc_all, sites, budget=budget, tolerance_m=5.0)
                        for r in ev:
                            sel = r["selector"]
                            box = acc[(budget, sel)]
                            box[0] += r["matches"]
                            box[1] += r["opportunities"]
                            if np.isfinite(r["mae_m"]):
                                box[2].append(r["mae_m"])
                        for srow in sr:
                            box = acc[(budget, srow["selector"])]
                            sid = srow["site_id"]
                            box[3][sid] = box[3].get(sid, 0) + srow["matched"]
                            box[4][sid] = box[4].get(sid, 0) + 1
                for budget in budgets:
                    for sel_name in ("greedy", "exact"):
                        hits, opps, errs, sh, so = acc[(budget, sel_name)]
                        rows.append(
                            dict(
                                part=part_label,
                                arm=arm_name,
                                spatial_method=spatial_m,
                                selector=sel_name,
                                grid_m=grid_m,
                                origin_m=origin_m,
                                budget=budget,
                                tolerance_m=5.0,
                                hits=hits,
                                opportunities=opps,
                                hit_rate=round(hits / opps, 6) if opps else np.nan,
                                mae_m=round(float(np.mean(errs)), 4) if errs else np.nan,
                                per_site_hits=";".join(f"{k}:{sh[k]}/{so[k]}" for k in sorted(so)),
                            )
                        )
    return pd.DataFrame(rows), pd.DataFrame(geom_rows)


def run_phase_b2_subgrid_validation(sites: pd.DataFrame) -> pd.DataFrame:
    """Evaluate strictly target-free continuous/sub-grid localization on DEVELOPMENT (validation + train inner-OOF) ONLY."""
    subgrid_methods = [
        "baseline_discrete_5m",
        "discrete_parabolic_5m",
        "discrete_centroid_r5",
        "discrete_centroid_r7_5",
        "discrete_no_snap_rms_center",
        "cont_box10_unquantized",
        "cont_gauss_sig2_0",
        "cont_gauss_sig3_5",
        "cont_gauss_sig5_0",
        "cont_multiscale_coarse5_fine1_5",
        "cont_peak_prominence_sig3_5",
    ]
    rows = []
    # Two legitimate development datasets:
    # 1) outer validation (3 folds x 3 seeds = 27 lists; evaluate BOTH budget=1 [hard ranking!] and budget=3, plus exact)
    # 2) inner train OOF (all 13 runs per fold, multi-site K=3 and K=5 across 5 sites x 13 runs x 3 folds x 3 seeds!)
    for dev_source, part_name, budgets in (
        ("outer_val", "valid", (1, 3)),
        ("train_inner_oof", "train_oof", (3, 5)),
    ):
        cache = {(f, s): load_cached(f, s, part_name) for f in FOLDS for s in SEEDS}
        for model_col, model_label in (("p_rf18" if part_name == "valid" else "p_rf18_oof", "rf18"),
                                       ("p_blend25_narrow" if part_name == "valid" else "p_blend25_narrow_oof", "blend25_narrow")):
            for sm in subgrid_methods:
                acc = {(b, sel): [0, 0, []] for b in budgets for sel in ("greedy", "exact")}
                site_hits_b = {b: {} for b in budgets}
                for fold, seed in product(FOLDS, SEEDS):
                    df = cache[(fold, seed)]
                    probs = df[model_col].to_numpy(dtype=float)
                    if sm == "baseline_discrete_5m":
                        score_tbl = build_spatial_table(df, probs, sites, method="local_then_smooth")
                    else:
                        sig = 2.0 if "sig2_0" in sm else (5.0 if "sig5_0" in sm else 3.5)
                        score_tbl = continuous_subgrid_scores(df, probs, sites, method=sm, step_m=0.5, sigma_m=sig)
                    for budget in budgets:
                        ev, sr = evaluate_score_table(score_tbl, sites, budget=budget, tolerance_m=5.0)
                        for r in ev:
                            sel = r["selector"]
                            acc[(budget, sel)][0] += r["matches"]
                            acc[(budget, sel)][1] += r["opportunities"]
                            if np.isfinite(r["mae_m"]):
                                acc[(budget, sel)][2].append(r["mae_m"])
                        for srow in sr:
                            if srow["selector"] == "greedy":
                                sid = srow["site_id"]
                                site_hits_b[budget].setdefault(sid, [0, 0])
                                site_hits_b[budget][sid][0] += srow["matched"]
                                site_hits_b[budget][sid][1] += 1
                for budget in budgets:
                    for sel in ("greedy", "exact"):
                        h, opp, errs = acc[(budget, sel)]
                        rows.append(
                            dict(
                                dev_source=dev_source,
                                model=model_label,
                                localization_method=sm,
                                budget=budget,
                                tolerance_m=5.0,
                                selector=sel,
                                hits=h,
                                opportunities=opp,
                                hit_rate=round(h / opp, 6) if opp else np.nan,
                                mae_m=round(float(np.mean(errs)), 4) if errs else np.nan,
                                per_site_greedy=";".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(site_hits_b[budget].items())),
                            )
                        )
    return pd.DataFrame(rows)


def run_phase_b3_uncertainty_audit(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Empirical directional/run peak scatter + hypothetical GPS jitter & directional lag experiments."""
    # Empirical scatter across all 20 runs near each site using raw scalar cache
    all_runs_df = pd.concat(
        [pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{f}_seed42_{part}.pkl") for f in FOLDS for part in ("train_oof", "valid", "test")],
        ignore_index=True,
    )
    # Deduplicate (run_id, window_id) keeping window metadata + scalars
    win_phys = all_runs_df.drop_duplicates(subset=["run_id", "window_id"]).copy()

    emp_rows = []
    for s in sites.itertuples(index=False):
        sid = int(s.id)
        sx = float(s.chainage_m)
        sub = win_phys.loc[(win_phys["chainage_m"] - sx).abs() <= 10.0].copy()
        atob_peaks, btoa_peaks, all_peaks = [], [], []
        kurt_peaks = []
        for run_id, grp in sub.groupby("run_id"):
            idx_max_e = grp["energy_concentration"].idxmax()
            # Estimate instantaneous peak chainage = window midpoint + energy_peak_offset_chainage_m
            row_p = grp.loc[idx_max_e]
            peak_c = float(row_p["chainage_m"] + row_p["energy_peak_offset_chainage_m"])
            d_err = peak_c - sx
            all_peaks.append(d_err)
            kurt_peaks.append(float(row_p["raw_kurt_max"]))
            if str(row_p["direction"]) == "AtoB":
                atob_peaks.append(d_err)
            else:
                btoa_peaks.append(d_err)
        emp_rows.append(
            dict(
                site_id=sid,
                site_type=str(s.type),
                site_chainage_m=sx,
                reference_distance_m=float(s.reference_distance_m),
                n_runs=len(all_peaks),
                mean_peak_err_m=round(float(np.mean(all_peaks)), 4) if all_peaks else np.nan,
                std_peak_err_m=round(float(np.std(all_peaks)), 4) if all_peaks else np.nan,
                atob_mean_err_m=round(float(np.mean(atob_peaks)), 4) if atob_peaks else np.nan,
                btoa_mean_err_m=round(float(np.mean(btoa_peaks)), 4) if btoa_peaks else np.nan,
                dir_asymmetry_m=round(float(np.mean(atob_peaks) - np.mean(btoa_peaks)), 4)
                if (atob_peaks and btoa_peaks)
                else np.nan,
                mean_peak_kurtosis=round(float(np.mean(kurt_peaks)), 3) if kurt_peaks else np.nan,
            )
        )

    # Hypothetical coordinate perturbation experiments on VALIDATION & exposed TEST (explicitly marked hypothetical)
    pert_rows = []
    sigmas = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
    biases = (-2.0, -1.0, 0.0, 1.0, 2.0)
    rng = np.random.default_rng(2026)

    for part, budget in (("validation", 1), ("test", 3)):
        pname = "valid" if part == "validation" else "test"
        cache = {(f, s): load_cached(f, s, pname) for f in FOLDS for s in SEEDS}
        for pert_type, pvals in (("gaussian_jitter_sigma_m", sigmas), ("directional_bias_m", biases)):
            n_mc = 15 if pert_type == "gaussian_jitter_sigma_m" else 1
            for pval in pvals:
                for loc_m in ("discrete_5m_local_then_smooth", "continuous_gauss_3_5m"):
                    tot_h, tot_opp, all_mae = 0, 0, []
                    reps = 1 if pval == 0.0 else n_mc
                    for rep in range(reps):
                        for fold, seed in product(FOLDS, SEEDS):
                            df = cache[(fold, seed)].copy()
                            if pert_type == "gaussian_jitter_sigma_m" and pval > 0:
                                # Apply coherent per-run shift + local jitter (simulating GPS drift)
                                run_jitter = {r: rng.normal(0.0, pval) for r in df["run_id"].unique()}
                                shift = df["run_id"].map(run_jitter).to_numpy(dtype=float)
                            elif pert_type == "directional_bias_m" and pval != 0:
                                sign = np.where(df["direction"].eq("AtoB"), 1.0, -1.0)
                                shift = sign * pval
                            else:
                                shift = np.zeros(len(df), dtype=float)
                            df["chainage_m"] = df["chainage_m"] + shift
                            df["support_min_m"] = df["support_min_m"] + shift
                            df["support_max_m"] = df["support_max_m"] + shift
                            probs = df["p_rf18"].to_numpy(dtype=float)
                            if loc_m == "discrete_5m_local_then_smooth":
                                ev, _, _ = eval_spatial_arm(df, probs, sites, method="local_then_smooth", budget=budget, selectors=("greedy",))
                            else:
                                ctbl = continuous_subgrid_scores(df, probs, sites, method="cont_gauss_sig3_5", sigma_m=3.5)
                                ev, _ = evaluate_score_table(ctbl, sites, budget=budget, tolerance_m=5.0, selectors=("greedy",))
                            for r in ev:
                                if r["selector"] == "greedy":
                                    tot_h += r["matches"]
                                    tot_opp += r["opportunities"]
                                    if np.isfinite(r["mae_m"]):
                                        all_mae.append(r["mae_m"])
                    pert_rows.append(
                        dict(
                            part=part,
                            budget=budget,
                            perturbation_type=pert_type,
                            magnitude_m=pval,
                            mc_trials=reps,
                            method=loc_m,
                            mean_hits_per_trial=round(tot_h / reps, 3),
                            opportunities_per_trial=tot_opp // reps,
                            hit_rate=round(tot_h / tot_opp, 6) if tot_opp else np.nan,
                            mean_mae_m=round(float(np.mean(all_mae)), 4) if all_mae else np.nan,
                        )
                    )
    return pd.DataFrame(emp_rows), pd.DataFrame(pert_rows)


def run_phase_c_site_taxonomy(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit all 9 sites x 27 held-out lists + 9 development sites x inner/val runs with causal diagnostic labels."""
    test_cache = {(f, s): load_cached(f, s, "test") for f in FOLDS for s in SEEDS}
    val_cache = {(f, s): load_cached(f, s, "valid") for f in FOLDS for s in SEEDS}

    # First collect per-opportunity diagnostics across all models on held-out test (9 sites x 9 opps = 81)
    opp_rows = []
    arms = (
        ("rf18_lts", "p_rf18", "local_then_smooth"),
        ("blend25_lts", "p_blend25_narrow", "local_then_smooth"),
        ("tcn_narrow_lts", "p_tcn_narrow_e8", "local_then_smooth"),
        ("archive_lts", "p_archive_blend", "local_then_smooth"),
        ("rf18_local_mean", "p_rf18", "local_mean"),
        ("rf18_mean", "p_rf18", "mean"),
        ("rf18_stl", "p_rf18", "smooth_then_local"),
        ("archive_full", "p_archive_full", "mean"),
    )

    for fold, seed in product(FOLDS, SEEDS):
        df = test_cache[(fold, seed)]
        # Precompute continuous peak and discrete intermediate stages for rf18 and blend25
        arm_outputs: dict[str, tuple[pd.DataFrame, list[dict], list[dict]]] = {}
        for aname, pcol, smethod in arms:
            ev, sr, proc = eval_spatial_arm(df, df[pcol].to_numpy(), sites, method=smethod, budget=3, tolerance_m=5.0)
            # Keep greedy site outcomes & top-3 referrals + top-5 peaks
            arm_outputs[aname] = (proc, ev, sr)

        # Also run continuous gauss sigma=3.5m for rf18 and tolerance=10m diagnostic
        proc_cont = continuous_subgrid_scores(df, df["p_rf18"].to_numpy(), sites, method="cont_gauss_sig3_5", sigma_m=3.5)
        ev_cont, sr_cont = evaluate_score_table(proc_cont, sites, budget=3, tolerance_m=5.0)
        ev_t10, sr_t10 = evaluate_score_table(arm_outputs["rf18_lts"][0], sites, budget=3, tolerance_m=10.0)

        # Evaluate each covered site in this fold/seed/run
        base_sr = [x for x in arm_outputs["rf18_lts"][2] if x["selector"] == "greedy"]
        for srow in base_sr:
            run_id = srow["run_id"]
            sid = int(srow["site_id"])
            sx = float(srow["site_chainage_m"])
            sub_w = df.loc[df["run_id"].eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
            near_mask = (sub_w["chainage_m"] - sx).abs() <= 6.0
            bg_mask = ((sub_w["chainage_m"] - sx).abs() >= 10.0) & ((sub_w["chainage_m"] - sx).abs() <= 40.0)

            near_rms = float(sub_w.loc[near_mask, "raw_rms_mean"].max()) if near_mask.any() else np.nan
            bg_rms = float(sub_w.loc[bg_mask, "raw_rms_mean"].median()) if bg_mask.any() else np.nan
            near_kurt = float(sub_w.loc[near_mask, "raw_kurt_max"].max()) if near_mask.any() else np.nan
            bg_kurt = float(sub_w.loc[bg_mask, "raw_kurt_max"].median()) if bg_mask.any() else np.nan

            # Score ranks & peak behavior in 5m rf18
            proc_rf = arm_outputs["rf18_lts"][0]
            sub_p = proc_rf.loc[proc_rf["run_id"].eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
            sub_loc = arm_outputs["rf18_local_mean"][0].loc[
                arm_outputs["rf18_local_mean"][0]["run_id"].eq(run_id)
            ].sort_values("chainage_m").reset_index(drop=True)
            sub_raw = arm_outputs["rf18_mean"][0].loc[
                arm_outputs["rf18_mean"][0]["run_id"].eq(run_id)
            ].sort_values("chainage_m").reset_index(drop=True)

            # Closest segment and all segments within <=5m and <=10m
            seg_dist = (sub_p["chainage_m"] - sx).abs().to_numpy()
            within5 = seg_dist <= 5.0
            within10 = seg_dist <= 10.0

            best_smooth_within5 = float(sub_p.loc[within5, "probability"].max()) if within5.any() else np.nan
            best_loc_within5 = float(sub_loc.loc[within5, "probability"].max()) if within5.any() else np.nan
            best_raw_within5 = float(sub_raw.loc[within5, "probability"].max()) if within5.any() else np.nan
            best_smooth_within10 = float(sub_p.loc[within10, "probability"].max()) if within10.any() else np.nan
            best_smooth_pos10 = float(sub_p.loc[within10].sort_values("probability", ascending=False)["chainage_m"].iloc[0]) if within10.any() else np.nan

            # How many discrete segments in the WHOLE run beat `best_smooth_within5`?
            n_higher_outside10 = int(((sub_p["probability"] > best_smooth_within5) & (~within10)).sum()) if np.isfinite(best_smooth_within5) else -1
            # Nearest bin rank among all local maxima (distance >=1 bin)
            all_vals = sub_p["probability"].to_numpy()
            local_max_mask = np.zeros(len(all_vals), dtype=bool)
            for idx_m in range(len(all_vals)):
                l_ok = (idx_m == 0) or (all_vals[idx_m] >= all_vals[idx_m - 1])
                r_ok = (idx_m == len(all_vals) - 1) or (all_vals[idx_m] >= all_vals[idx_m + 1])
                if l_ok and r_ok:
                    local_max_mask[idx_m] = True
            site_rank_in_all_segs = int((sub_p["probability"] > best_smooth_within5).sum() + 1) if np.isfinite(best_smooth_within5) else -1

            # Check if within5 peak loses to a 20m spaced referral chosen in rf18_lts
            ev_rf = [x for x in arm_outputs["rf18_lts"][1] if x["selector"] == "greedy" and x["run_id"] == run_id][0]
            refs_x = ev_rf["referral_chainages"]
            refs_s = ev_rf["referral_scores"]
            nearest_chosen_dist = min(abs(rx - sx) for rx in refs_x)
            # Check spacing conflict: is there a chosen referral in (5.0, 20.0] m?
            blocked_by_20m_spacing = int((not srow["matched"]) and any(5.0 < abs(rx - sx) <= 20.0 for rx in refs_x))

            row_dict = dict(
                fold=fold,
                seed=seed,
                run_id=run_id,
                direction=str(sub_w["direction"].iloc[0]),
                speed_kmh=float(sub_w["target_speed_kmh"].iloc[0]),
                site_id=sid,
                site_chainage_m=sx,
                raw_rms_ratio=round(near_rms / bg_rms, 3) if (bg_rms and np.isfinite(near_rms)) else np.nan,
                raw_kurt_max=round(near_kurt, 3) if np.isfinite(near_kurt) else np.nan,
                bg_kurt_med=round(bg_kurt, 3) if np.isfinite(bg_kurt) else np.nan,
                raw_within5_prob=round(best_raw_within5, 4),
                local_within5_prob=round(best_loc_within5, 4),
                smooth_within5_prob=round(best_smooth_within5, 4),
                smooth_within10_prob=round(best_smooth_within10, 4),
                peak_within10_err_m=round(abs(best_smooth_pos10 - sx), 4) if np.isfinite(best_smooth_pos10) else np.nan,
                segs_beating_site_outside10=n_higher_outside10,
                site_seg_rank=site_rank_in_all_segs,
                min_grid_center_dist_m=round(float(seg_dist.min()), 4),
                nearest_referral_dist_m=round(float(nearest_chosen_dist), 4),
                blocked_by_20m_spacing=blocked_by_20m_spacing,
            )
            # Outcomes across models
            for aname in [a[0] for a in arms]:
                m_sr = [x for x in arm_outputs[aname][2] if x["selector"] == "greedy" and x["run_id"] == run_id and x["site_id"] == sid][0]
                row_dict[f"hit_{aname}"] = int(m_sr["matched"])
                e_sr = [x for x in arm_outputs[aname][2] if x["selector"] == "exact" and x["run_id"] == run_id and x["site_id"] == sid][0]
                row_dict[f"exact_{aname}"] = int(e_sr["matched"])
            m_cont = [x for x in sr_cont if x["selector"] == "greedy" and x["run_id"] == run_id and x["site_id"] == sid][0]
            m_t10 = [x for x in sr_t10 if x["selector"] == "greedy" and x["run_id"] == run_id and x["site_id"] == sid][0]
            row_dict["hit_rf18_cont35"] = int(m_cont["matched"])
            row_dict["hit_rf18_tol10"] = int(m_t10["matched"])

            # Auditable causal failure taxonomy for rf18_lts vs blend25_lts:
            if row_dict["hit_rf18_lts"] == 1:
                cause = "recovered_rf18" if row_dict["hit_blend25_lts"] == 1 else "suppressed_by_fusion"
            else:
                if row_dict["hit_rf18_cont35"] == 1 and (row_dict["min_grid_center_dist_m"] > 2.0 or abs(row_dict["peak_within10_err_m"]) > 5.0):
                    cause = "wrong_candidate_grid_or_plateau"
                elif blocked_by_20m_spacing == 1:
                    cause = "excluded_by_spacing"
                elif row_dict["hit_rf18_local_mean"] == 1 or row_dict["hit_rf18_mean"] == 1:
                    cause = "suppressed_by_smoothing"
                elif row_dict["hit_rf18_tol10"] == 1:
                    cause = "wrong_candidate_grid_or_plateau"
                elif best_raw_within5 < 0.25 and (row_dict["raw_rms_ratio"] < 1.3 and near_kurt < 5.0):
                    cause = "no_discriminative_vibration"
                elif best_raw_within5 < 0.30:
                    cause = "useful_response_poor_score"
                else:
                    cause = "lost_workload_budget_competition"
            row_dict["rf18_failure_cause"] = cause
            opp_rows.append(row_dict)

    opp_df = pd.DataFrame(opp_rows)

    # Aggregate per-site auditable summary across all 9 sites
    site_meta = sites.set_index("id")
    summary_rows = []
    for sid, grp in opp_df.groupby("site_id", sort=True):
        sinfo = site_meta.loc[int(sid)]
        cause_counts = grp["rf18_failure_cause"].value_counts().to_dict()
        dom_cause = grp.loc[grp["hit_rf18_lts"].eq(0), "rf18_failure_cause"].value_counts()
        primary_failure = dom_cause.index[0] if len(dom_cause) else "all_recovered"
        summary_rows.append(
            dict(
                site_id=int(sid),
                fold=int(grp["fold"].iloc[0]),
                feature_type=str(sinfo["type"]),
                size_cm=float(sinfo["size_cm"]) if pd.notna(sinfo["size_cm"]) else np.nan,
                chainage_m=float(sinfo["chainage_m"]),
                reference_distance_m=float(sinfo["reference_distance_m"]),
                opportunities=int(len(grp)),
                min_grid5_center_err_m=round(float(grp["min_grid_center_dist_m"].mean()), 4),
                mean_raw_rms_ratio=round(float(grp["raw_rms_ratio"].mean()), 3),
                mean_raw_kurt_max=round(float(grp["raw_kurt_max"].mean()), 2),
                mean_raw_within5=round(float(grp["raw_within5_prob"].mean()), 4),
                mean_local_within5=round(float(grp["local_within5_prob"].mean()), 4),
                mean_smooth_within5=round(float(grp["smooth_within5_prob"].mean()), 4),
                median_segs_beating=float(grp["segs_beating_site_outside10"].median()),
                hits_rf18_lts=int(grp["hit_rf18_lts"].sum()),
                hits_blend25_lts=int(grp["hit_blend25_lts"].sum()),
                hits_tcn_narrow_lts=int(grp["hit_tcn_narrow_lts"].sum()),
                hits_archive_lts=int(grp["hit_archive_lts"].sum()),
                hits_rf18_local_mean=int(grp["hit_rf18_local_mean"].sum()),
                hits_rf18_mean=int(grp["hit_rf18_mean"].sum()),
                hits_rf18_stl=int(grp["hit_rf18_stl"].sum()),
                hits_archive_full=int(grp["hit_archive_full"].sum()),
                hits_rf18_cont35=int(grp["hit_rf18_cont35"].sum()),
                hits_rf18_tol10=int(grp["hit_rf18_tol10"].sum()),
                fusion_delta_hits=int(grp["hit_blend25_lts"].sum() - grp["hit_rf18_lts"].sum()),
                primary_failure_mode=primary_failure,
                cause_breakdown=";".join(f"{k}:{v}" for k, v in sorted(cause_counts.items())),
            )
        )
    return opp_df, pd.DataFrame(summary_rows)


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)

    print("Running Phase B1: Grid aliasing & discretization vs coverage audit...", flush=True)
    b1_path = DEFAULT_EVIDENCE_DIR / "grid_aliasing.csv"
    geom_path = DEFAULT_EVIDENCE_DIR / "site_grid_geometry.csv"
    if "--force-b1" not in sys.argv and b1_path.exists() and geom_path.exists():
        print("Reusing completed grid_aliasing.csv & site_grid_geometry.csv (pass --force-b1 to recompute).", flush=True)
        b1_df = pd.read_csv(b1_path)
    else:
        b1_df, geom_df = run_phase_b1_grid_aliasing(sites)
        write_csv_lf(b1_path, b1_df)
        write_csv_lf(geom_path, geom_df)

    print("Running Phase B2: Target-free sub-grid localization on DEVELOPMENT (val + inner OOF)...", flush=True)
    b2_df = run_phase_b2_subgrid_validation(sites)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "subgrid_validation.csv", b2_df)

    print("Running Phase B3: Coordinate uncertainty & directional scatter audit...", flush=True)
    emp_df, pert_df = run_phase_b3_uncertainty_audit(sites)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "coordinate_uncertainty_empirical.csv", emp_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "coordinate_uncertainty_perturbations.csv", pert_df)

    print("Running Phase C: 9-site x 27-list auditable error taxonomy...", flush=True)
    opp_df, site_sum_df = run_phase_c_site_taxonomy(sites)
    # Note: opp_df contains per-run/site diagnostics; save summary to git evidence, opp_df to local private cache
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "site_error_taxonomy.csv", site_sum_df)
    opp_df.to_pickle(DEFAULT_CACHE_DIR / "phase_c_opportunity_audit.pkl")

    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "phase_abc_summary.json",
        {
            "elapsed_seconds": stop_timer(t0),
            "site_taxonomy_rows": int(len(site_sum_df)),
            "grid_aliasing_rows": int(len(b1_df)),
            "subgrid_dev_rows": int(len(b2_df)),
            "rf18_total_hits_check": int(site_sum_df["hits_rf18_lts"].sum()),
            "blend25_total_hits_check": int(site_sum_df["hits_blend25_lts"].sum()),
            "archive_lts_total_hits_check": int(site_sum_df["hits_archive_lts"].sum()),
        },
    )
    print(f"Phases A-C completed in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
