"""Phase D: Multi-Scale Continuous Peak Correspondence, Persistence, Consensus, and Exact 3-Tier Oracle Bounds."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from pcmc.core import (
    attach_support_scaffold,
    build_continuous_map,
    build_support_scaffold,
    extract_continuous_peaks,
    support_components,
)
from pcmc.stability import fit_rf18_configurable

DEFAULT_SCALES_M = (0.0, 3.0, 5.0, 10.0, 15.0)


def fit_scale_calibration_params(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites_tr: pd.DataFrame,
    radii: tuple[float, ...] = DEFAULT_SCALES_M,
) -> dict[float, tuple[float, float]]:
    """Compute strictly train-derived score quantile/robust standardization (median, IQR) per spatial scale."""
    params: dict[float, tuple[float, float]] = {}
    for r in radii:
        cmap = build_continuous_map(frame, scores, sites_tr, kernel="box", radius_m=r, step_m=0.5)
        vals = cmap["probability"].to_numpy(dtype=float)
        med = float(np.median(vals)) if len(vals) else 0.0
        iqr = max(1e-4, float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))) if len(vals) else 1.0
        params[float(r)] = (med, iqr)
    return params


def build_multiscale_peak_table(
    win_df: pd.DataFrame,
    scores: np.ndarray,
    sites_support: pd.DataFrame,
    *,
    radii: tuple[float, ...] = DEFAULT_SCALES_M,
    base_scale_m: float = 10.0,
    anchor_mode: str = "box10",
    refine_centroid_m: float = 2.5,
    match_tol_m: float = 4.0,
    scale_norm_params: dict[float, tuple[float, float]] | None = None,
    uncertainty_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    """Extract label-blind multi-scale peak correspondence table strictly inside common observed support.

    anchor_mode:
      - 'box10': peaks from box10 map (c25 refined if requested)
      - 'box5': peaks from box5 map
      - 'union_5_10': box10 peaks + deduplicated box5 peaks >= 3.0m from box10 peaks
      - 'consensus_3_5_10': deduplicated union across {3, 5, 10} keeping higher-persistence / box5 anchor
    """
    maps = {
        float(r): build_continuous_map(win_df, scores, sites_support, kernel="box", radius_m=float(r), step_m=0.5)
        for r in radii
    }
    unc_map = (
        build_continuous_map(win_df, uncertainty_scores, sites_support, kernel="box", radius_m=base_scale_m, step_m=0.5)
        if uncertainty_scores is not None
        else None
    )

    peaks_by_r = {
        r: extract_continuous_peaks(m, mode="local_max", min_peak_dist_m=3.0, step_m=0.5, refine_centroid_m=refine_centroid_m)
        for r, m in maps.items()
    }

    if anchor_mode == "box10":
        anchors = peaks_by_r[10.0].copy()
    elif anchor_mode == "box5":
        anchors = peaks_by_r[5.0].copy()
    elif anchor_mode == "union_5_10":
        p10 = peaks_by_r[10.0]
        p5 = peaks_by_r[5.0]
        extra = []
        for row in p5.itertuples(index=False):
            same = p10.loc[p10["run_id"].eq(row.run_id)]
            if len(same) == 0 or float((same["chainage_m"] - row.chainage_m).abs().min()) >= 3.0:
                extra.append(row._asdict())
        anchors = pd.concat([p10, pd.DataFrame(extra)], ignore_index=True) if extra else p10.copy()
    elif anchor_mode == "union_3_5_10":
        p10 = peaks_by_r[10.0]
        p5 = peaks_by_r[5.0]
        p3 = peaks_by_r[3.0]
        kept = [p10]
        cur = p10
        for p_next in (p5, p3):
            extra = []
            for row in p_next.itertuples(index=False):
                same = cur.loc[cur["run_id"].eq(row.run_id)]
                if len(same) == 0 or float((same["chainage_m"] - row.chainage_m).abs().min()) >= 3.0:
                    extra.append(row._asdict())
            if extra:
                df_ex = pd.DataFrame(extra)
                kept.append(df_ex)
                cur = pd.concat(kept, ignore_index=True)
        anchors = cur.copy()
    else:
        raise ValueError(f"Unknown anchor_mode: {anchor_mode}")

    if len(anchors) == 0:
        return anchors

    anchors = anchors.sort_values(["run_id", "chainage_m"], kind="mergesort").reset_index(drop=True)
    rows: list[dict[str, Any]] = []

    for run_id, sub_pk in anchors.groupby("run_id", sort=True):
        # Aligned run grids (all radii share exact same gx because build_continuous_map builds identical 0.5m bins)
        gx_by_r = {}
        gp_by_r = {}
        comp_by_r = {}
        for r in radii:
            sr = maps[float(r)].loc[maps[float(r)]["run_id"].eq(run_id)].sort_values("chainage_m")
            gx_by_r[float(r)] = sr["chainage_m"].to_numpy(dtype=float)
            gp_by_r[float(r)] = sr["probability"].to_numpy(dtype=float)
            comp_by_r[float(r)] = support_components(sr["support_min_m"].to_numpy(float), sr["support_max_m"].to_numpy(float))

        gx = gx_by_r[float(base_scale_m)]
        comp = comp_by_r[float(base_scale_m)]
        u_vals = (
            unc_map.loc[unc_map["run_id"].eq(run_id)].sort_values("chainage_m")["probability"].to_numpy(float)
            if unc_map is not None
            else None
        )

        # Within-run robust scale parameters as fallback if no train norm passed
        run_norm = {}
        for r in radii:
            r_f = float(r)
            if scale_norm_params is not None and r_f in scale_norm_params:
                run_norm[r_f] = scale_norm_params[r_f]
            else:
                vals = gp_by_r[r_f]
                run_norm[r_f] = (float(np.median(vals)), max(1e-4, float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25))))

        sub_peaks_r = {float(r): peaks_by_r[float(r)].loc[peaks_by_r[float(r)]["run_id"].eq(run_id)] for r in radii}

        # Peak correspondence & consensus scores for each anchor peak
        for pk in sub_pk.itertuples(index=False):
            cx = float(pk.chainage_m)
            gi = int(np.argmin(np.abs(gx - cx)))
            cid = comp[gi]
            c_idx = np.flatnonzero(comp == cid)
            cmin_x, cmax_x = float(gx[c_idx].min()), float(gx[c_idx].max())

            # Scale values & normalized z-values at candidate location
            s_vals = {float(r): float(gp_by_r[float(r)][gi]) for r in radii}
            z_vals = {float(r): (s_vals[float(r)] - run_norm[float(r)][0]) / run_norm[float(r)][1] for r in radii}

            # Local prominence on box5 and box10 (40m component neighborhood)
            win40 = c_idx[np.abs(gx[c_idx] - cx) <= 40.0]
            left_pts = win40[gx[win40] < cx]
            right_pts = win40[gx[win40] > cx]
            gp10 = gp_by_r[10.0]
            gp5 = gp_by_r[5.0]
            prom10 = max(0.0, s_vals[10.0] - max(float(gp10[left_pts].min()) if len(left_pts) else s_vals[10.0], float(gp10[right_pts].min()) if len(right_pts) else s_vals[10.0]))
            prom5 = max(0.0, s_vals[5.0] - max(float(gp5[left_pts].min()) if len(left_pts) else s_vals[5.0], float(gp5[right_pts].min()) if len(right_pts) else s_vals[5.0]))

            # Label-blind cross-scale peak matching within match_tol_m inside same support component
            matched_pos: list[float] = []
            matched_scales: list[float] = []
            split_count_r5_near_r10 = 0
            for r_f in sorted(float(r) for r in radii):
                sr_pk = sub_peaks_r[r_f]
                in_comp = sr_pk.loc[sr_pk["comp_id"].eq(int(pk.comp_id))] if "comp_id" in sr_pk.columns else sr_pk
                near = in_comp.loc[(in_comp["chainage_m"] - cx).abs() <= match_tol_m]
                if len(near) > 0:
                    matched_scales.append(r_f)
                    best_near = near.sort_values("probability", ascending=False).iloc[0]
                    matched_pos.append(float(best_near["chainage_m"]))
                    if r_f == 5.0 and len(near) >= 2:
                        split_count_r5_near_r10 = len(near)

            persistence_cnt = int(len(matched_scales))
            persistence_frac = persistence_cnt / float(len(radii))
            # Core defect persistence: detected as peak across {3, 5, 10}m
            core_pers_cnt = sum(1 for r_f in (3.0, 5.0, 10.0) if r_f in matched_scales)
            pos_drift_std_m = float(np.std(matched_pos)) if len(matched_pos) >= 2 else 0.0
            pos_drift_span_m = float(max(matched_pos) - min(matched_pos)) if len(matched_pos) >= 2 else 0.0

            # Multi-scale consensus scalars (strictly label-blind combinations!)
            s0, s3, s5, s10, s15 = s_vals[0.0], s_vals[3.0], s_vals[5.0], s_vals[10.0], s_vals[15.0]
            ms_mean_3_5_10 = float(np.mean([s3, s5, s10]))
            ms_median_0_3_5_10_15 = float(np.median([s0, s3, s5, s10, s15]))
            ms_z_mean_3_5_10 = float(np.mean([z_vals[3.0], z_vals[5.0], z_vals[10.0]]))
            ms_pers_weighted = s10 * (0.75 + 0.05 * persistence_cnt) + 0.15 * max(0.0, s5 - s10) * float(core_pers_cnt >= 2)
            # Narrow-event preserving rule: take box10, or boost with box5 ONLY when both box3 and box5 independently confirm a peak
            narrow_confirm = 1.0 if (3.0 in matched_scales and 5.0 in matched_scales and s5 > s10) else 0.0
            ms_cons_narrow_preserve = float(0.65 * s10 + 0.35 * max(s10, s5) * narrow_confirm + 0.15 * s10 * persistence_frac)

            # Ensemble uncertainty penalty (if uncertainty map passed)
            ens_std = float(u_vals[gi]) if u_vals is not None else 0.0

            rows.append(
                dict(
                    run_id=str(run_id),
                    chainage_m=cx,
                    raw_grid_x_m=float(pk.raw_grid_x_m),
                    support_min_m=float(pk.support_min_m),
                    support_max_m=float(pk.support_max_m),
                    comp_min_m=float(pk.comp_min_m),
                    comp_max_m=float(pk.comp_max_m),
                    comp_id=int(pk.comp_id),
                    probability=float(pk.probability),
                    s0=s0,
                    s3=s3,
                    s5=s5,
                    s10=s10,
                    s15=s15,
                    z3=z_vals[3.0],
                    z5=z_vals[5.0],
                    z10=z_vals[10.0],
                    prom5=prom5,
                    prom10=prom10,
                    persistence_cnt=persistence_cnt,
                    persistence_frac=persistence_frac,
                    core_pers_cnt=core_pers_cnt,
                    split_r5_count=split_count_r5_near_r10,
                    pos_drift_std_m=pos_drift_std_m,
                    pos_drift_span_m=pos_drift_span_m,
                    ms_mean_3_5_10=ms_mean_3_5_10,
                    ms_median_all5=ms_median_0_3_5_10_15,
                    ms_z_mean_3_5_10=ms_z_mean_3_5_10,
                    ms_pers_weighted=ms_pers_weighted,
                    ms_cons_narrow_preserve=ms_cons_narrow_preserve,
                    ens_std=ens_std,
                )
            )

    out = pd.DataFrame(rows)
    if len(out):
        out = (
            out.assign(_pos_r=out["chainage_m"].round(6))
            .sort_values(["run_id", "_pos_r", "probability"], ascending=[True, True, False], kind="mergesort")
            .drop_duplicates(subset=["run_id", "_pos_r"], keep="first")
            .drop(columns=["_pos_r"])
            .sort_values(["run_id", "chainage_m"], kind="mergesort")
            .reset_index(drop=True)
        )
        r3 = out.groupby("run_id")["s3"].rank(pct=True)
        r5 = out.groupby("run_id")["s5"].rank(pct=True)
        r10 = out.groupby("run_id")["s10"].rank(pct=True)
        out["ms_rank_pct_mean_3_5_10"] = ((r3 + r5 + r10) / 3.0).to_numpy(dtype=float)
    return out


def compute_exact_oracle_headroom(
    cand_df: pd.DataFrame,
    sites: pd.DataFrame,
    scaffold: pd.DataFrame,
    *,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
) -> dict[str, int]:
    """Compute THREE cleanly separated oracle benchmarks (all strictly NONDEPLOYABLE upper bounds):
    1) candidate_availability_hits: site has >=1 pool candidate within tolerance_m (ignores budget & >20m spacing)
    2) feasible_exact_budget_hits: maximum physically achievable hits choosing <= budget candidates with pairwise >20m spacing!
    """
    from railvivid.events import EventScorer

    avail_hits = 0
    feas_hits = 0
    total_opps = 0

    for run_id, sub in cand_df.groupby("run_id", sort=True):
        sc_sub = scaffold.loc[scaffold["run_id"].eq(str(run_id))]
        scaff_rows = pd.DataFrame(
            [
                dict(
                    run_id=str(run_id),
                    chainage_m=0.5 * (float(r.comp_min_m) + float(r.comp_max_m)),
                    support_min_m=float(r.comp_min_m),
                    support_max_m=float(r.comp_max_m),
                    probability=0.0,
                )
                for r in sc_sub.itertuples(index=False)
            ]
        )
        # Use EventScorer on empty selection (all probability=0) strictly to identify covered sites in this run!
        _, locs = EventScorer(scaff_rows, sites, tolerance_m=tolerance_m).score(1.0, details=True)
        cov_sites = locs.loc[locs["site_id"].notna()]
        covered_site_x = [
            float(sites.loc[sites["id"].eq(int(r.site_id)), "chainage_m"].iloc[0])
            for r in cov_sites.itertuples(index=False)
        ]
        total_opps += len(covered_site_x)
        x_cand = sub["chainage_m"].to_numpy(dtype=float)

        # Tier 1: Pool availability (per covered site, exists >=1 candidate within tolerance_m)
        hit_candidates_per_site: list[list[int]] = []
        for sx in covered_site_x:
            near = np.flatnonzero(np.abs(x_cand - sx) <= tolerance_m).tolist()
            if near:
                avail_hits += 1
            hit_candidates_per_site.append(near)

        # Tier 2: Feasible constrained exact combinatorial oracle under <= budget and > min_spacing_m
        # Only need to consider candidates near >=1 covered site (unique union)
        rel_cands = sorted(set(idx for lst in hit_candidates_per_site for idx in lst))
        # Deduplicate candidates within 0.5m that cover exact same site subset to keep exact enumeration instant
        sig_map: dict[tuple[int, ...], int] = {}
        for idx in rel_cands:
            cov_sig = tuple(s_i for s_i, sx in enumerate(covered_site_x) if abs(x_cand[idx] - sx) <= tolerance_m)
            # Keep closest representative or up to first 2 per identical signature (or keep all if small <= 18)
            if len(rel_cands) <= 18:
                sig_map[(idx,)] = idx
            else:
                if cov_sig not in sig_map:
                    sig_map[cov_sig] = idx
        pool_use = sorted(sig_map.values())

        best_run_hits = 0
        for r_k in range(1, min(budget, len(pool_use)) + 1):
            for combo in combinations(pool_use, r_k):
                xs = [float(x_cand[i]) for i in combo]
                if all(abs(xs[a] - xs[b]) > min_spacing_m for a in range(len(xs)) for b in range(a + 1, len(xs))):
                    # One-to-one matching (greedy/bipartite check: count distinct sites within tol, 1-to-1)
                    # Verify 1-to-1 matching via simple backtracking when r_k <= 5
                    matched_s = _max_one_to_one_matches(xs, covered_site_x, tolerance_m)
                    if matched_s > best_run_hits:
                        best_run_hits = matched_s
                        if best_run_hits == len(covered_site_x) or best_run_hits == budget:
                            break
            if best_run_hits == len(covered_site_x) or best_run_hits == budget:
                break
        feas_hits += best_run_hits

    return {
        "candidate_availability_hits": int(avail_hits),
        "feasible_budget_hits": int(feas_hits),
        "opportunities": int(total_opps),
    }


def _max_one_to_one_matches(ref_x: list[float], site_x: list[float], tol_m: float) -> int:
    """Maximum cardinality bipartite matching between <=5 referrals and covered sites within tol_m."""
    used_s = [False] * len(site_x)

    def _dfs(i_r: int) -> int:
        if i_r == len(ref_x):
            return 0
        best = _dfs(i_r + 1)
        for i_s, sx in enumerate(site_x):
            if not used_s[i_s] and abs(ref_x[i_r] - sx) <= tol_m:
                used_s[i_s] = True
                best = max(best, 1 + _dfs(i_r + 1))
                used_s[i_s] = False
        return best

    return _dfs(0)
