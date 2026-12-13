"""Candidate extraction, morphology, physics, contextual features, and zero-leakage supervision for CPRR."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .core import (
    build_continuous_map,
    extract_continuous_peaks,
    support_components,
)

# Strictly target-free feature groups (NEVER includes GPS coords, site_id, label, or test distances)
DETECTOR_FEATURES = [
    "det_soft_box10",
    "det_soft_box5",
    "det_soft_box3",
    "det_soft_box15",
    "det_soft_raw_r0",
    "det_rf18_box10",
    "det_tcn_box10",
    "det_tcn_box3",
    "det_rf_tcn_diff",
    "det_rf_tcn_min",
    "det_corridor_rank_pct",
    "det_score_z_run",
]

MORPHOLOGY_FEATURES = [
    "morph_prominence_40m",
    "morph_width_half_max_m",
    "morph_area_20m",
    "morph_left_slope",
    "morph_right_slope",
    "morph_curvature",
    "morph_asymmetry",
    "morph_plateau_len_m",
    "morph_multiscale_std",
    "morph_narrow_to_broad",
    "morph_prominence_to_height",
]

PHYSICS_FEATURES = [
    "phys_iqr_no_ch2_mean",
    "phys_mad_mean",
    "phys_entropy_mean",
    "phys_ch1_mad",
    "phys_ch3_mad",
    "phys_ch1_entropy",
    "phys_ch2_iqr",
    "phys_mad_contrast_ratio",
    "phys_entropy_drop",
    "phys_rms_ratio",
    "phys_kurt_max",
    "phys_ch_agreement",
]

CONTEXT_FEATURES = [
    "ctx_dist_nearest_cand_m",
    "ctx_dist_stronger_cand_m",
    "ctx_stronger_within_25m",
    "ctx_n_peaks_within_35m",
    "ctx_rival_ratio_40m",
    "ctx_perturb_retention_2_5m",
]

RELIABILITY_FEATURES = [
    "rel_support_completeness_20m",
    "rel_near_boundary",
    "rel_speed_kmh",
    "rel_mad_speed_residual",
    "rel_mad_within_run_z",
]

ALL_CANDIDATE_FEATURES = (
    DETECTOR_FEATURES + MORPHOLOGY_FEATURES + PHYSICS_FEATURES + CONTEXT_FEATURES + RELIABILITY_FEATURES
)

# Subset strictly omitting TCN features (for causal ablation testing temporal redundancy)
PHYSICS_ONLY_CANDIDATE_FEATURES = [
    f for f in ALL_CANDIDATE_FEATURES if f not in ("det_tcn_box10", "det_tcn_box3", "det_rf_tcn_diff", "det_rf_tcn_min")
]
# Subset omitting full-traversal statistics (causal streaming subset)
STREAMING_SAFE_FEATURES = [f for f in PHYSICS_ONLY_CANDIDATE_FEATURES if f not in ("det_corridor_rank_pct", "det_score_z_run", "rel_mad_within_run_z")]


def fit_speed_nuisance_model(train_win_df: pd.DataFrame) -> tuple[float, float]:
    """Fit linear speed -> mean MAD background slope strictly on training negative windows."""
    neg = train_win_df.loc[train_win_df["eligible_supervised"] & train_win_df["label"].eq(0)]
    mad_cols = [f"channel{ch}_mad" for ch in range(1, 7)]
    y = neg[mad_cols].mean(axis=1).to_numpy(float)
    s = neg["target_speed_kmh"].to_numpy(float)
    if np.std(s) < 1e-6:
        return 0.0, float(np.median(y))
    slope, intercept = np.polyfit(s, y, 1)
    return float(slope), float(intercept)


def _lookup_curve_at(gx: np.ndarray, gp: np.ndarray, target_x: float) -> float:
    if len(gx) == 0:
        return 0.0
    idx = int(np.argmin(np.abs(gx - target_x)))
    return float(gp[idx])


def extract_candidate_features(
    win_df: pd.DataFrame,
    sites_support: pd.DataFrame,
    *,
    is_oof: bool = False,
    extract_source: str = "box10",
    extract_mode: str = "local_max",
    min_peak_dist_m: float = 3.0,
    refine_centroid_m: float = 0.0,
    speed_reg_params: tuple[float, float] = (0.0, 0.0),
) -> pd.DataFrame:
    """Build complete zero-leakage candidate feature table per run from window predictions and scalars."""
    c_soft = "p_rf18_softambig_oof" if is_oof else "p_rf18_softambig"
    c_rf18 = "p_rf18_oof" if is_oof else "p_rf18"
    c_tcn = "p_tcn_narrow_e8_oof" if is_oof else "p_tcn_narrow_e8"

    p_soft = win_df[c_soft].to_numpy(float)
    p_rf18 = win_df[c_rf18].to_numpy(float)
    p_tcn = win_df[c_tcn].to_numpy(float)

    # Precompute multi-scale continuous maps over identical 0.5m observed grid
    m_b10 = build_continuous_map(win_df, p_soft, sites_support, kernel="box", radius_m=10.0, step_m=0.5)
    m_b5 = build_continuous_map(win_df, p_soft, sites_support, kernel="box", radius_m=5.0, step_m=0.5)
    m_b3 = build_continuous_map(win_df, p_soft, sites_support, kernel="box", radius_m=3.0, step_m=0.5)
    m_b15 = build_continuous_map(win_df, p_soft, sites_support, kernel="box", radius_m=15.0, step_m=0.5)
    m_b0 = build_continuous_map(win_df, p_soft, sites_support, kernel="box", radius_m=0.0, step_m=0.5)
    m_rf18_10 = build_continuous_map(win_df, p_rf18, sites_support, kernel="box", radius_m=10.0, step_m=0.5)
    m_tcn10 = build_continuous_map(win_df, p_tcn, sites_support, kernel="box", radius_m=10.0, step_m=0.5)
    m_tcn3 = build_continuous_map(win_df, p_tcn, sites_support, kernel="box", radius_m=3.0, step_m=0.5)

    # Multi-scale extraction option for union or box5 exploration
    if extract_source == "box10":
        pks_all = extract_continuous_peaks(m_b10, mode=extract_mode, min_peak_dist_m=min_peak_dist_m, refine_centroid_m=refine_centroid_m)
    elif extract_source == "box5":
        pks_all = extract_continuous_peaks(m_b5, mode=extract_mode, min_peak_dist_m=min_peak_dist_m, refine_centroid_m=refine_centroid_m)
    elif extract_source == "multiscale_union":
        p10 = extract_continuous_peaks(m_b10, mode=extract_mode, min_peak_dist_m=min_peak_dist_m, refine_centroid_m=refine_centroid_m)
        p5 = extract_continuous_peaks(m_b5, mode=extract_mode, min_peak_dist_m=min_peak_dist_m, refine_centroid_m=refine_centroid_m)
        # Keep box10 peaks plus box5 peaks >= 3.0m away from every box10 peak in same run
        kept_extra = []
        for row in p5.itertuples(index=False):
            same = p10.loc[p10["run_id"].eq(row.run_id)]
            if len(same) == 0 or float((same["chainage_m"] - row.chainage_m).abs().min()) >= 3.0:
                kept_extra.append(row._asdict())
        extra_df = pd.DataFrame(kept_extra) if kept_extra else p10.iloc[0:0]
        pks_all = pd.concat([p10, extra_df], ignore_index=True).sort_values(["run_id", "chainage_m"]).reset_index(drop=True)
    else:
        raise ValueError(extract_source)

    mad_cols = [f"channel{ch}_mad" for ch in range(1, 7)]
    iqr_noch2_cols = [f"channel{ch}_iqr" for ch in (1, 3, 4, 5, 6)]
    ent_cols = [f"channel{ch}_entropy" for ch in range(1, 7)]
    slope_spd, inter_spd = speed_reg_params

    cand_rows = []
    for run_id, pk_run in pks_all.groupby("run_id", sort=True):
        pk_run = pk_run.sort_values("chainage_m").reset_index(drop=True)
        # Curves for this run
        def _arr(tbl):
            s = tbl.loc[tbl["run_id"].eq(run_id)].sort_values("chainage_m")
            return s["chainage_m"].to_numpy(float), s["probability"].to_numpy(float), s["support_min_m"].to_numpy(float), s["support_max_m"].to_numpy(float)

        gx, gp10, glo, ghi = _arr(m_b10)
        _, gp5, _, _ = _arr(m_b5)
        _, gp3, _, _ = _arr(m_b3)
        _, gp15, _, _ = _arr(m_b15)
        _, gp0, _, _ = _arr(m_b0)
        _, gp_rf18, _, _ = _arr(m_rf18_10)
        _, gp_tcn10, _, _ = _arr(m_tcn10)
        _, gp_tcn3, _, _ = _arr(m_tcn3)
        comp_g = support_components(glo, ghi)

        w_sub = win_df.loc[win_df["run_id"].eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        wx = w_sub["chainage_m"].to_numpy(float)
        run_speed = float(w_sub["target_speed_kmh"].iloc[0])
        run_dir = str(w_sub["direction"].iloc[0])

        # Precompute run-wide statistics strictly within this run
        w_mad_vec = w_sub[mad_cols].to_numpy(float)
        w_mad_mean = w_mad_vec.mean(axis=1)
        run_mad_med = float(np.median(w_mad_mean))
        run_mad_iqr = max(1e-4, float(np.quantile(w_mad_mean, 0.75) - np.quantile(w_mad_mean, 0.25)))

        w_iqr_no2 = w_sub[iqr_noch2_cols].mean(axis=1).to_numpy(float)
        w_ent_mean = w_sub[ent_cols].mean(axis=1).to_numpy(float)
        w_rms = w_sub["raw_rms_mean"].to_numpy(float)
        w_kurt = w_sub["raw_kurt_max"].to_numpy(float)

        # Evaluate box10 scores at all peak positions for contextual & ranking computations
        cx_arr = pk_run["chainage_m"].to_numpy(float)
        pk_s10 = np.array([_lookup_curve_at(gx, gp10, x) for x in cx_arr], dtype=float)
        run_s10_med = float(np.median(gp10))
        run_s10_iqr = max(1e-4, float(np.quantile(gp10, 0.75) - np.quantile(gp10, 0.25)))
        corr_ranks = pd.Series(pk_s10).rank(pct=True, method="average").to_numpy(float)

        for idx_c, cx in enumerate(cx_arr):
            gi = int(np.argmin(np.abs(gx - cx)))
            cid = comp_g[gi]
            c_idx = np.flatnonzero(comp_g == cid)
            cmin_x, cmax_x = float(glo[c_idx].min()), float(ghi[c_idx].max())

            # Curves at this point
            s10 = float(pk_s10[idx_c])
            s5 = float(gp5[gi])
            s3 = float(gp3[gi])
            s15 = float(gp15[gi])
            s0 = float(gp0[gi])
            srf18 = float(gp_rf18[gi])
            stcn10 = float(gp_tcn10[gi])
            stcn3 = float(gp_tcn3[gi])

            # Morphology on gp10 inside same component
            win40 = c_idx[np.abs(gx[c_idx] - cx) <= 40.0]
            left_pts = win40[gx[win40] < cx]
            right_pts = win40[gx[win40] > cx]
            l_min = float(gp10[left_pts].min()) if len(left_pts) else s10
            r_min = float(gp10[right_pts].min()) if len(right_pts) else s10
            prom = max(0.0, s10 - max(l_min, r_min))

            bg_local = float(np.median(gp10[win40])) if len(win40) else s10
            half_lvl = 0.5 * (s10 + bg_local)
            # Continuous contiguous width above half_lvl
            above = gp10[win40] >= half_lvl
            width_hm = float(above.sum() * 0.5)

            win20 = c_idx[np.abs(gx[c_idx] - cx) <= 10.0]
            area20 = float(np.maximum(0.0, gp10[win20] - bg_local).sum() * 0.5)

            # 2m finite differences inside component
            i_l = c_idx[np.argmin(np.abs(gx[c_idx] - (cx - 2.0)))]
            i_r = c_idx[np.argmin(np.abs(gx[c_idx] - (cx + 2.0)))]
            dx_l = max(0.5, cx - float(gx[i_l]))
            dx_r = max(0.5, float(gx[i_r]) - cx)
            sl_l = (s10 - float(gp10[i_l])) / dx_l
            sl_r = (s10 - float(gp10[i_r])) / dx_r
            curv = 2.0 * s10 - float(gp10[i_l]) - float(gp10[i_r])
            asym = abs(sl_l - sl_r) / (abs(sl_l) + abs(sl_r) + 1e-4)
            plat = float((gp10[win20] >= 0.98 * s10).sum() * 0.5)

            ms_std = float(np.std([s0, s3, s5, s10, s15]))
            n2b = (s3 + 0.02) / (s10 + 0.02)
            p2h = prom / (s10 + 1e-4)

            # Perturbation retention at +-2.5m
            s_m25 = _lookup_curve_at(gx[c_idx], gp10[c_idx], max(cmin_x, cx - 2.5))
            s_p25 = _lookup_curve_at(gx[c_idx], gp10[c_idx], min(cmax_x, cx + 2.5))
            pert_ret = min(s_m25, s_p25) / (s10 + 1e-4)

            # Window physics in +-5m vs [15, 45]m annulus
            m_loc = np.abs(wx - cx) <= 5.0
            if not m_loc.any():
                m_loc[int(np.argmin(np.abs(wx - cx)))] = True
            m_ann = (np.abs(wx - cx) >= 15.0) & (np.abs(wx - cx) <= 45.0)
            if not m_ann.any():
                m_ann = np.abs(wx - cx) > 10.0

            loc_mad = float(w_mad_mean[m_loc].mean())
            ann_mad_arr = w_mad_vec[m_ann]
            ann_mad_med_all = float(np.median(w_mad_mean[m_ann]))
            loc_mad_contrast = (loc_mad + 1e-4) / (ann_mad_med_all + 1e-4)

            loc_ent_mean = float(w_ent_mean[m_loc].mean())
            loc_ent_min = float(w_ent_mean[m_loc].min())
            ann_ent_med = float(np.median(w_ent_mean[m_ann]))
            ent_drop = ann_ent_med - loc_ent_min

            loc_rms_max = float(w_rms[m_loc].max())
            ann_rms_med = float(np.median(w_rms[m_ann]))
            rms_ratio = loc_rms_max / (ann_rms_med + 1e-4)
            kurt_max = float(w_kurt[m_loc].max())

            # Per-channel agreement: fraction of 6 channels with local max MAD > ann_med + 1.5 * ann_iqr
            ch_hit = 0
            loc_ch_mads = w_mad_vec[m_loc].max(axis=0)
            for j in range(6):
                med_j = float(np.median(ann_mad_arr[:, j]))
                mad_j = max(1e-4, float(np.median(np.abs(ann_mad_arr[:, j] - med_j))))
                if loc_ch_mads[j] > med_j + 1.5 * 1.4826 * mad_j:
                    ch_hit += 1
            ch_agree = ch_hit / 6.0

            # Context & competition
            dists = np.abs(cx_arr - cx)
            others = dists > 0.1
            d_nearest = float(dists[others].min()) if others.any() else 100.0
            stronger = others & (pk_s10 > s10)
            d_stronger = float(dists[stronger].min()) if stronger.any() else 200.0
            stronger_25 = 1.0 if (stronger & (dists <= 25.0)).any() else 0.0
            n_peaks_35 = float((others & (dists <= 35.0)).sum())
            rival_40 = float(pk_s10[others & (dists >= 5.0) & (dists <= 40.0)].max()) if (others & (dists >= 5.0) & (dists <= 40.0)).any() else 0.0
            rival_ratio = rival_40 / (s10 + 1e-4)

            # Support completeness in [cx-10, cx+10]
            exp_pts = np.linspace(cx - 10.0, cx + 10.0, 21)
            covered = sum(1 for ep in exp_pts if cmin_x - 0.1 <= ep <= cmax_x + 0.1) / 21.0
            near_bnd = 1.0 if ((cx - cmin_x) < 12.0 or (cmax_x - cx) < 12.0) else 0.0

            cand_rows.append(
                dict(
                    run_id=str(run_id),
                    chainage_m=float(cx),
                    probability=s10,
                    support_min_m=float(pk_run.iloc[idx_c]["support_min_m"]),
                    support_max_m=float(pk_run.iloc[idx_c]["support_max_m"]),
                    direction=run_dir,
                    # Detector
                    det_soft_box10=s10,
                    det_soft_box5=s5,
                    det_soft_box3=s3,
                    det_soft_box15=s15,
                    det_soft_raw_r0=s0,
                    det_rf18_box10=srf18,
                    det_tcn_box10=stcn10,
                    det_tcn_box3=stcn3,
                    det_rf_tcn_diff=s10 - stcn10,
                    det_rf_tcn_min=min(s10, stcn10),
                    det_corridor_rank_pct=float(corr_ranks[idx_c]),
                    det_score_z_run=(s10 - run_s10_med) / run_s10_iqr,
                    # Morphology
                    morph_prominence_40m=prom,
                    morph_width_half_max_m=width_hm,
                    morph_area_20m=area20,
                    morph_left_slope=sl_l,
                    morph_right_slope=sl_r,
                    morph_curvature=curv,
                    morph_asymmetry=asym,
                    morph_plateau_len_m=plat,
                    morph_multiscale_std=ms_std,
                    morph_narrow_to_broad=n2b,
                    morph_prominence_to_height=p2h,
                    # Physics
                    phys_iqr_no_ch2_mean=float(w_iqr_no2[m_loc].mean()),
                    phys_mad_mean=loc_mad,
                    phys_entropy_mean=loc_ent_mean,
                    phys_ch1_mad=float(w_mad_vec[m_loc, 0].mean()),
                    phys_ch3_mad=float(w_mad_vec[m_loc, 2].mean()),
                    phys_ch1_entropy=float(w_sub["channel1_entropy"].to_numpy(float)[m_loc].mean()),
                    phys_ch2_iqr=float(w_sub["channel2_iqr"].to_numpy(float)[m_loc].mean()),
                    phys_mad_contrast_ratio=loc_mad_contrast,
                    phys_entropy_drop=ent_drop,
                    phys_rms_ratio=rms_ratio,
                    phys_kurt_max=kurt_max,
                    phys_ch_agreement=ch_agree,
                    # Context
                    ctx_dist_nearest_cand_m=min(100.0, d_nearest),
                    ctx_dist_stronger_cand_m=min(200.0, d_stronger),
                    ctx_stronger_within_25m=stronger_25,
                    ctx_n_peaks_within_35m=n_peaks_35,
                    ctx_rival_ratio_40m=rival_ratio,
                    ctx_perturb_retention_2_5m=pert_ret,
                    # Reliability
                    rel_support_completeness_20m=covered,
                    rel_near_boundary=near_bnd,
                    rel_speed_kmh=run_speed,
                    rel_mad_speed_residual=loc_mad - (slope_spd * run_speed + inter_spd),
                    rel_mad_within_run_z=(loc_mad - run_mad_med) / run_mad_iqr,
                )
            )
    return pd.DataFrame(cand_rows)


def label_candidates_strict_train_only(
    cand_df: pd.DataFrame, sites: pd.DataFrame, *, train_site_ids: set[int], pos_tol_m: float = 5.0, ambig_m: float = 18.0
) -> pd.DataFrame:
    """Attach supervision labels STRICTLY against allowed training sites (zero held-out info)."""
    sub_sites = sites.loc[sites["id"].isin(train_site_ids)].sort_values("id")
    sx = sub_sites["chainage_m"].to_numpy(float)
    sids = sub_sites["id"].to_numpy(int)
    cx = cand_df["chainage_m"].to_numpy(float)
    dmat = np.abs(cx[:, None] - sx[None, :])
    j = np.argmin(dmat, axis=1)
    min_d = dmat[np.arange(len(cx)), j]
    nearest_sid = sids[j]
    # y_cand = 1 (<=5m to train site), -1 (5..18m ambiguity buffer), 0 (>18m background)
    y_cand = np.where(min_d <= pos_tol_m, 1, np.where(min_d <= ambig_m, -1, 0))
    return cand_df.assign(cand_label=y_cand, cand_nearest_site=nearest_sid, cand_site_dist_m=min_d)
