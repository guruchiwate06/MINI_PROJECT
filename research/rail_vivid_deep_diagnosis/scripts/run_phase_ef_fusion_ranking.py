"""Phases E and F: Temporal Fusion Interference, Conservative Fusion (Dev-Selected),
Redundancy Tests, Stage-by-Stage Loss Decomposition, and Nondeployable Oracle Upper Bounds."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.utils.extmath import softmax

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
    select_referrals,
    start_timer,
    stop_timer,
    support_components,
    write_csv_lf,
    write_json_lf,
)
from railvivid.events import EventScorer
from railvivid.spatial_consensus import _local_scores
from run_phase_abc_localization import build_spatial_table, eval_spatial_arm, load_cached
from run_track_ot_v2 import configure, spatial_scores


def logit_safe(p: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(c / (1.0 - c))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def per_run_rank(frame: pd.DataFrame, vals: np.ndarray) -> np.ndarray:
    out = np.zeros(len(frame), dtype=float)
    for _, idx in frame.groupby("run_id").groups.items():
        pos = np.asarray(list(idx), dtype=int)
        # Percentile rank in (0, 1]
        out[pos] = pd.Series(vals[pos]).rank(pct=True, method="average").to_numpy(dtype=float)
    return out


def spatial_process_post_local_blend(
    frame: pd.DataFrame, rf_p: np.ndarray, tcn_p: np.ndarray, w_rf: float, sites: pd.DataFrame
) -> pd.DataFrame:
    """Compute local_mean separately on RF & TCN, blend linearly, then smooth (avoids logit Jensen distortion)."""
    from railvivid.spatial_consensus import _nearby
    from run_spatial_benchmark import SMOOTH_RADIUS_M

    s_rf = aggregate_segments(frame, rf_p, sites, aggregation="local_mean")
    s_tcn = aggregate_segments(frame, tcn_p, sites, aggregation="local_mean")
    blended = s_rf.copy()
    blended["probability"] = w_rf * s_rf["probability"].to_numpy() + (1.0 - w_rf) * s_tcn["probability"].to_numpy()
    parts = []
    for run_id in sorted(blended.run_id.unique()):
        sub = blended.loc[blended.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        pos = sub["chainage_m"].to_numpy(dtype=float)
        comp = support_components(sub["support_min_m"].to_numpy(float), sub["support_max_m"].to_numpy(float))
        p = sub["probability"].to_numpy(dtype=float)
        sm = np.array([p[_nearby(pos, comp, i, SMOOTH_RADIUS_M)].mean() for i in range(len(sub))], dtype=float)
        parts.append(sub.assign(probability=sm))
    return pd.concat(parts, ignore_index=True)


def extract_all_local_peaks(sub: pd.DataFrame, min_dist_bins: int = 1) -> pd.DataFrame:
    """Extract strictly local maxima (including boundary maxima) from sorted run segment table."""
    sub = sub.sort_values("chainage_m").reset_index(drop=True)
    p = sub["probability"].to_numpy(dtype=float)
    if len(p) == 0:
        return sub
    comp = support_components(sub["support_min_m"].to_numpy(float), sub["support_max_m"].to_numpy(float))
    keep = []
    for i in range(len(p)):
        left_ok = (i == 0) or (comp[i - 1] != comp[i]) or (p[i] >= p[i - 1])
        right_ok = (i == len(p) - 1) or (comp[i + 1] != comp[i]) or (p[i] >= p[i + 1])
        if left_ok and right_ok:
            keep.append(i)
    peaks = sub.iloc[keep].sort_values("probability", ascending=False).reset_index(drop=True)
    return peaks


def run_phase_e1_interference(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Locate every destroyed vs gained referral across RF-only vs TCN fusion pairs."""
    pairs = [
        ("rf18_vs_blend25_narrow", "p_rf18", "p_blend25_narrow", "p_tcn_narrow_e8"),
        ("rf18_vs_blend25_hist", "p_rf18", None, "p_tcn_hist_e8"),
        ("rf18_vs_blend25_compact_bce", "p_rf18", None, "p_tcn_compact_bce_e8"),
        ("archive_rf_vs_archive_blend", "p_archive_rf", "p_archive_blend", "p_archive_tcn"),
    ]
    site_meta = sites.set_index("id")
    pair_rows = []
    site_summary_rows = []
    test_cache = {(f, s): load_cached(f, s, "test") for f in FOLDS for s in SEEDS}

    for pname, col_rf, col_blend, col_tcn in pairs:
        for fold, seed in product(FOLDS, SEEDS):
            df = test_cache[(fold, seed)]
            if col_tcn not in df.columns:
                continue
            rf_p = df[col_rf].to_numpy(float)
            tcn_p = df[col_tcn].to_numpy(float)
            blend_p = df[col_blend].to_numpy(float) if col_blend else (0.75 * rf_p + 0.25 * tcn_p)

            ev_rf, sr_rf, proc_rf = eval_spatial_arm(df, rf_p, sites, method="local_then_smooth")
            ev_bl, sr_bl, proc_bl = eval_spatial_arm(df, blend_p, sites, method="local_then_smooth")
            _, _, proc_tcn = eval_spatial_arm(df, tcn_p, sites, method="local_then_smooth")
            _, _, loc_rf = eval_spatial_arm(df, rf_p, sites, method="local_mean")
            _, _, loc_tcn = eval_spatial_arm(df, tcn_p, sites, method="local_mean")
            _, _, loc_bl = eval_spatial_arm(df, blend_p, sites, method="local_mean")

            rf_g = {(r["run_id"], r["site_id"]): r for r in sr_rf if r["selector"] == "greedy"}
            bl_g = {(r["run_id"], r["site_id"]): r for r in sr_bl if r["selector"] == "greedy"}
            ev_rf_map = {r["run_id"]: r for r in ev_rf if r["selector"] == "greedy"}
            ev_bl_map = {r["run_id"]: r for r in ev_bl if r["selector"] == "greedy"}

            for (run_id, sid), r_rf in sorted(rf_g.items()):
                r_bl = bl_g[(run_id, sid)]
                sx = float(r_rf["site_chainage_m"])
                hit_rf = int(r_rf["matched"])
                hit_bl = int(r_bl["matched"])
                delta = hit_bl - hit_rf

                sub_rf = proc_rf.loc[proc_rf["run_id"].eq(run_id)].reset_index(drop=True)
                sub_bl = proc_bl.loc[proc_bl["run_id"].eq(run_id)].reset_index(drop=True)
                sub_tcn = proc_tcn.loc[proc_tcn["run_id"].eq(run_id)].reset_index(drop=True)
                sub_l_rf = loc_rf.loc[loc_rf["run_id"].eq(run_id)].reset_index(drop=True)
                sub_l_tcn = loc_tcn.loc[loc_tcn["run_id"].eq(run_id)].reset_index(drop=True)
                sub_l_bl = loc_bl.loc[loc_bl["run_id"].eq(run_id)].reset_index(drop=True)

                w5 = (sub_rf["chainage_m"] - sx).abs() <= 5.0
                w10 = (sub_rf["chainage_m"] - sx).abs() <= 10.0

                rf_w5 = float(sub_rf.loc[w5, "probability"].max()) if w5.any() else np.nan
                bl_w5 = float(sub_bl.loc[w5, "probability"].max()) if w5.any() else np.nan
                tcn_w5 = float(sub_tcn.loc[w5, "probability"].max()) if w5.any() else np.nan
                l_rf_w5 = float(sub_l_rf.loc[w5, "probability"].max()) if w5.any() else np.nan
                l_tcn_w5 = float(sub_l_tcn.loc[w5, "probability"].max()) if w5.any() else np.nan

                # Rank of site peak among >20m separated candidates
                rank_rf = int((sub_rf["probability"] > rf_w5).sum() + 1) if np.isfinite(rf_w5) else -1
                rank_bl = int((sub_bl["probability"] > bl_w5).sum() + 1) if np.isfinite(bl_w5) else -1

                # Competing referrals in blend vs RF
                refs_rf_x = ev_rf_map[run_id]["referral_chainages"]
                refs_bl_x = ev_bl_map[run_id]["referral_chainages"]
                rival_bl_scores = [s for x, s in zip(refs_bl_x, ev_bl_map[run_id]["referral_scores"]) if abs(x - sx) > 5.0]
                max_rival_bl = max(rival_bl_scores) if rival_bl_scores else np.nan

                # Attribution if hit_rf==1 and hit_bl==0
                if delta == -1:
                    if bl_w5 < rf_w5 - 0.05 and (np.isfinite(max_rival_bl) and max_rival_bl > bl_w5):
                        # Did TCN dilute site OR inflate rival?
                        rf_at_rival = [
                            float(sub_rf.loc[(sub_rf["chainage_m"] - rx).abs() < 0.1, "probability"].max())
                            for rx in refs_bl_x if abs(rx - sx) > 5.0
                        ]
                        tcn_at_rival = [
                            float(sub_tcn.loc[(sub_tcn["chainage_m"] - rx).abs() < 0.1, "probability"].max())
                            for rx in refs_bl_x if abs(rx - sx) > 5.0
                        ]
                        if tcn_at_rival and max(tcn_at_rival) > tcn_w5 + 0.1:
                            cause = "rival_inflated_and_site_diluted"
                        else:
                            cause = "site_peak_diluted_below_rival"
                    elif w10.any() and float(sub_bl.loc[w10, "probability"].max()) >= float(max_rival_bl if np.isfinite(max_rival_bl) else 0):
                        cause = "peak_shifted_outside_5m"
                    elif any(5.0 < abs(rx - sx) <= 20.0 for rx in refs_bl_x):
                        cause = "excluded_by_promoted_20m_neighbor"
                    else:
                        cause = "rank_order_inversion"
                elif delta == +1:
                    cause = "fusion_rescued_site"
                else:
                    cause = "unchanged_hit" if hit_rf == 1 else "unchanged_miss"

                pair_rows.append(
                    dict(
                        pair=pname,
                        fold=fold,
                        seed=seed,
                        run_id=run_id,
                        site_id=sid,
                        hit_rf=hit_rf,
                        hit_blend=hit_bl,
                        delta=delta,
                        rf_smooth_w5=round(rf_w5, 4),
                        blend_smooth_w5=round(bl_w5, 4),
                        tcn_smooth_w5=round(tcn_w5, 4),
                        rf_local_w5=round(l_rf_w5, 4),
                        tcn_local_w5=round(l_tcn_w5, 4),
                        seg_rank_rf=rank_rf,
                        seg_rank_blend=rank_bl,
                        err_rf_m=round(r_rf["nearest_dist_m"], 4) if np.isfinite(r_rf["nearest_dist_m"]) else np.nan,
                        err_blend_m=round(r_bl["nearest_dist_m"], 4) if np.isfinite(r_bl["nearest_dist_m"]) else np.nan,
                        attribution=cause,
                    )
                )

    pair_df = pd.DataFrame(pair_rows)
    for (pname, sid), grp in pair_df.groupby(["pair", "site_id"], sort=True):
        lost_causes = grp.loc[grp["delta"].eq(-1), "attribution"].value_counts().to_dict()
        gain_causes = grp.loc[grp["delta"].eq(1), "attribution"].value_counts().to_dict()
        site_summary_rows.append(
            dict(
                pair=pname,
                site_id=int(sid),
                fold=int(grp["fold"].iloc[0]),
                rf_hits=int(grp["hit_rf"].sum()),
                blend_hits=int(grp["hit_blend"].sum()),
                net_delta=int(grp["delta"].sum()),
                destroyed_count=int(grp["delta"].eq(-1).sum()),
                gained_count=int(grp["delta"].eq(1).sum()),
                mean_rf_w5=round(float(grp["rf_smooth_w5"].mean()), 4),
                mean_tcn_w5=round(float(grp["tcn_smooth_w5"].mean()), 4),
                mean_blend_w5=round(float(grp["blend_smooth_w5"].mean()), 4),
                mean_seg_rank_rf=round(float(grp["seg_rank_rf"].mean()), 2),
                mean_seg_rank_blend=round(float(grp["seg_rank_blend"].mean()), 2),
                destroyed_causes=";".join(f"{k}:{v}" for k, v in sorted(lost_causes.items())),
                gained_causes=";".join(f"{k}:{v}" for k, v in sorted(gain_causes.items())),
            )
        )
    return pair_df, pd.DataFrame(site_summary_rows)


def run_phase_e2_e3_e4_dev_and_redundancy(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze probability/logit distortion, evaluate conservative fusion strictly on DEV, and quantify TCN redundancy."""
    val_cache = {(f, s): load_cached(f, s, "valid") for f in FOLDS for s in SEEDS}
    oof_cache = {(f, s): load_cached(f, s, "train_oof") for f in FOLDS for s in SEEDS}

    # E4: Redundancy & Jensen-distortion analysis across VALIDATION and TRAIN OOF
    red_rows = []
    for dev_name, cache, rf_c, tcn_c, tcn_lc in (
        ("outer_val", val_cache, "p_rf18", "p_tcn_narrow_e8", "logit_tcn_narrow_e8"),
        ("train_inner_oof", oof_cache, "p_rf18_oof", "p_tcn_narrow_e8_oof", "logit_tcn_narrow_e8_oof"),
    ):
        for fold in FOLDS:
            df = pd.concat([cache[(fold, s)] for s in SEEDS], ignore_index=True)
            elig = df["eligible_supervised"].to_numpy(bool) & df["label"].isin((0, 1)).to_numpy()
            sub = df.loc[elig].copy()
            y = sub["label"].to_numpy(int)
            rf = sub[rf_c].to_numpy(float)
            tcn = sub[tcn_c].to_numpy(float)
            bl = 0.75 * rf + 0.25 * tcn
            lr_rf = logit_safe(rf)
            lr_tcn = logit_safe(tcn)
            # Fit simple logistic models on logit scores across seed=42 oof only for deviance / pseudo-R2
            c_df = cache[(fold, 42)]
            ce = c_df["eligible_supervised"].to_numpy(bool) & c_df["label"].isin((0, 1)).to_numpy()
            yc = c_df.loc[ce, "label"].to_numpy(int)
            x1 = logit_safe(c_df.loc[ce, rf_c].to_numpy(float))[:, None]
            x2 = logit_safe(c_df.loc[ce, tcn_c].to_numpy(float))[:, None]
            x12 = np.column_stack((x1, x2))
            ll_null = log_loss(yc, np.full_like(yc, yc.mean(), dtype=float))
            m1 = LogisticRegression(C=1.0).fit(x1, yc)
            m2 = LogisticRegression(C=1.0).fit(x2, yc)
            m12 = LogisticRegression(C=1.0).fit(x12, yc)
            ll1 = log_loss(yc, m1.predict_proba(x1)[:, 1])
            ll2 = log_loss(yc, m2.predict_proba(x2)[:, 1])
            ll12 = log_loss(yc, m12.predict_proba(x12)[:, 1])

            # Positives & negatives where TCN rescues vs dilutes
            pos_mask = yc == 1
            neg_mask = yc == 0
            x_rf_p = c_df.loc[ce, rf_c].to_numpy(float)
            x_tc_p = c_df.loc[ce, tcn_c].to_numpy(float)
            rescued_pos = int(((x_rf_p[pos_mask] < 0.30) & (x_tc_p[pos_mask] >= 0.40)).sum())
            diluted_pos = int(((x_rf_p[pos_mask] >= 0.50) & (x_tc_p[pos_mask] < 0.15)).sum())
            false_tcn_neg = int(((x_rf_p[neg_mask] < 0.15) & (x_tc_p[neg_mask] >= 0.40)).sum())

            red_rows.append(
                dict(
                    dev_split=dev_name,
                    fold=fold,
                    n_eligible_all_seeds=int(len(sub)),
                    pos_rate=round(float(y.mean()), 4),
                    rf_auc=round(float(roc_auc_score(y, rf)), 4),
                    tcn_auc=round(float(roc_auc_score(y, tcn)), 4),
                    blend25_auc=round(float(roc_auc_score(y, bl)), 4),
                    rf_ap=round(float(average_precision_score(y, rf)), 4),
                    tcn_ap=round(float(average_precision_score(y, tcn)), 4),
                    blend25_ap=round(float(average_precision_score(y, bl)), 4),
                    rf_brier=round(float(brier_score_loss(y, rf)), 5),
                    tcn_brier=round(float(brier_score_loss(y, tcn)), 5),
                    blend25_brier=round(float(brier_score_loss(y, bl)), 5),
                    spearman_rf_tcn_pos=round(float(pd.Series(x_rf_p[pos_mask]).corr(pd.Series(x_tc_p[pos_mask]), method="spearman")), 4),
                    spearman_rf_tcn_neg=round(float(pd.Series(x_rf_p[neg_mask]).corr(pd.Series(x_tc_p[neg_mask]), method="spearman")), 4),
                    mcfadden_r2_rf=round(1.0 - ll1 / ll_null, 4),
                    mcfadden_r2_tcn=round(1.0 - ll2 / ll_null, 4),
                    mcfadden_r2_joint=round(1.0 - ll12 / ll_null, 4),
                    incremental_r2_tcn_over_rf=round((1.0 - ll12 / ll_null) - (1.0 - ll1 / ll_null), 4),
                    joint_tcn_logit_coef=round(float(m12.coef_[0, 1]), 4),
                    tcn_rescued_weak_rf_pos=rescued_pos,
                    tcn_diluted_strong_rf_pos=diluted_pos,
                    tcn_false_spike_on_low_rf_neg=false_tcn_neg,
                )
            )

    # E3: Strictly DEV-evaluated conservative fusion candidates on outer_val (K=1 & K=3) and train_inner_oof (K=3)
    fusion_rows = []
    for dev_name, cache, rf_c, tcn_c, budgets in (
        ("outer_val", val_cache, "p_rf18", "p_tcn_narrow_e8", (1, 3)),
        ("train_inner_oof", oof_cache, "p_rf18_oof", "p_tcn_narrow_e8_oof", (3, 5)),
    ):
        rules = [
            "rf_only",
            "blend25_prob",
            "rf90_prob10",
            "logit_blend25",
            "post_local_blend25",
            "rank_blend25",
            "upward_only_blend25",
            "disagreement_damped_residual25",
            "geometric_blend25",
        ]
        for rule in rules:
            acc = {(b, sel): [0, 0, []] for b in budgets for sel in ("greedy", "exact")}
            for fold, seed in product(FOLDS, SEEDS):
                df = cache[(fold, seed)]
                rf = df[rf_c].to_numpy(float)
                tcn = df[tcn_c].to_numpy(float)
                if rule == "rf_only":
                    proc = build_spatial_table(df, rf, sites, method="local_then_smooth")
                elif rule == "blend25_prob":
                    proc = build_spatial_table(df, 0.75 * rf + 0.25 * tcn, sites, method="local_then_smooth")
                elif rule == "rf90_prob10":
                    proc = build_spatial_table(df, 0.90 * rf + 0.10 * tcn, sites, method="local_then_smooth")
                elif rule == "logit_blend25":
                    p = sigmoid(0.75 * logit_safe(rf) + 0.25 * logit_safe(tcn))
                    proc = build_spatial_table(df, p, sites, method="local_then_smooth")
                elif rule == "post_local_blend25":
                    proc = spatial_process_post_local_blend(df, rf, tcn, 0.75, sites)
                elif rule == "rank_blend25":
                    r_rf = per_run_rank(df, rf)
                    r_tc = per_run_rank(df, tcn)
                    proc = build_spatial_table(df, 0.75 * r_rf + 0.25 * r_tc, sites, method="local_then_smooth")
                elif rule == "upward_only_blend25":
                    p = np.maximum(rf, 0.75 * rf + 0.25 * tcn)
                    proc = build_spatial_table(df, p, sites, method="local_then_smooth")
                elif rule == "disagreement_damped_residual25":
                    p = np.clip(rf + 0.25 * (1.0 - np.abs(rf - tcn)) * (tcn - rf), 0.0, 1.0)
                    proc = build_spatial_table(df, p, sites, method="local_then_smooth")
                elif rule == "geometric_blend25":
                    p = (np.clip(rf, 1e-6, 1.0) ** 0.75) * (np.clip(tcn, 1e-6, 1.0) ** 0.25)
                    proc = build_spatial_table(df, p, sites, method="local_then_smooth")
                else:
                    raise ValueError(rule)
                for budget in budgets:
                    ev, _ = evaluate_score_table(proc, sites, budget=budget, tolerance_m=5.0)
                    for r in ev:
                        sel = r["selector"]
                        acc[(budget, sel)][0] += r["matches"]
                        acc[(budget, sel)][1] += r["opportunities"]
                        if np.isfinite(r["mae_m"]):
                            acc[(budget, sel)][2].append(r["mae_m"])
            for budget in budgets:
                for sel in ("greedy", "exact"):
                    h, opp, errs = acc[(budget, sel)]
                    fusion_rows.append(
                        dict(
                            dev_split=dev_name,
                            fusion_rule=rule,
                            budget=budget,
                            selector=sel,
                            hits=h,
                            opportunities=opp,
                            hit_rate=round(h / opp, 6) if opp else np.nan,
                            mae_m=round(float(np.mean(errs)), 4) if errs else np.nan,
                        )
                    )
    return pd.DataFrame(red_rows), pd.DataFrame(fusion_rows)


def run_phase_f_stage_loss_and_oracles(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify Stage 0..5 loss decomposition & NON-DEPLOYABLE oracle upper bounds + Peak-NMS referral policies."""
    test_cache = {(f, s): load_cached(f, s, "test") for f in FOLDS for s in SEEDS}
    val_cache = {(f, s): load_cached(f, s, "valid") for f in FOLDS for s in SEEDS}

    # Oracle 1: Non-deployable Upper Bounds on test (81 opps) & outer_val (27 opps)
    oracle_rows = []
    for part_name, cache, arm_specs in (
        (
            "test_exposed",
            test_cache,
            [
                ("rf18_lts", "p_rf18", "local_then_smooth"),
                ("rf18_local_mean", "p_rf18", "local_mean"),
                ("rf18_mean", "p_rf18", "mean"),
                ("blend25_lts", "p_blend25_narrow", "local_then_smooth"),
                ("archive_lts", "p_archive_blend", "local_then_smooth"),
                ("archive_full", "p_archive_full", "mean"),
            ],
        ),
        (
            "validation_dev",
            val_cache,
            [
                ("rf18_lts", "p_rf18", "local_then_smooth"),
                ("rf18_mean", "p_rf18", "mean"),
                ("blend25_lts", "p_blend25_narrow", "local_then_smooth"),
            ],
        ),
    ):
        for aname, col, sm in arm_specs:
            stage_counts = {
                "total_opportunities": 0,
                "stage0_grid5_oracle_max_hits_nondeployable": 0,
                "stage1_raw_any_bin_within5_gt0": 0,
                "stage2_local_peak_any_within5": 0,
                "stage3_oracle_rerank_top10_peaks_nondeployable": 0,
                "stage3_oracle_rerank_top5_peaks_nondeployable": 0,
                "stage4_unconstrained_top3_bins_nonspaced_within5": 0,
                "stage5_actual_greedy_k3_tol5": 0,
                "stage5_actual_exact_k3_tol5": 0,
                "stage6_oracle_tol10_fixed_greedy_k3_nondeployable": 0,
                "stage6_oracle_tol15_fixed_greedy_k3_nondeployable": 0,
            }
            for fold, seed in product(FOLDS, SEEDS):
                df = cache[(fold, seed)]
                ev, sr, proc = eval_spatial_arm(df, df[col].to_numpy(float), sites, method=sm, budget=3, tolerance_m=5.0)
                ev10, _ = evaluate_score_table(proc, sites, budget=3, tolerance_m=10.0)
                ev15, _ = evaluate_score_table(proc, sites, budget=3, tolerance_m=15.0)

                for r in ev:
                    if r["selector"] == "greedy":
                        stage_counts["total_opportunities"] += r["opportunities"]
                        stage_counts["stage5_actual_greedy_k3_tol5"] += r["matches"]
                    else:
                        stage_counts["stage5_actual_exact_k3_tol5"] += r["matches"]
                for r in ev10:
                    if r["selector"] == "greedy":
                        stage_counts["stage6_oracle_tol10_fixed_greedy_k3_nondeployable"] += r["matches"]
                for r in ev15:
                    if r["selector"] == "greedy":
                        stage_counts["stage6_oracle_tol15_fixed_greedy_k3_nondeployable"] += r["matches"]

                # Compute per-run non-deployable oracles knowing target positions
                fold_sites = sites
                for run_id, sub in proc.groupby("run_id"):
                    sub = sub.sort_values("chainage_m").reset_index(drop=True)
                    # Determine covered sites for this run using exact EventScorer coverage
                    ev_run = [x for x in ev if x["run_id"] == run_id and x["selector"] == "greedy"][0]
                    cov_sids = ev_run["covered_ids"]
                    cov_sx = sites.set_index("id").loc[cov_sids, "chainage_m"].to_numpy(float)

                    # Oracle grid upper bound (knowing targets, choose best >20m spaced bins maximizing hits)
                    # Since grid=5m and tol=5m, assign bin value = 1 if min|x - cov_sx| <= 5 else 0
                    oracle_vals = np.array([1.0 if np.any(np.abs(cov_sx - bx) <= 5.0) else 0.0 for bx in sub["chainage_m"]])
                    or_df = sub.assign(probability=oracle_vals)
                    # Note: with greedy/exact on binary 0/1 utilities, EventScorer measures max recoverable!
                    best_refs = select_referrals(or_df, 3, mode="exact", min_spacing_m=20.0)
                    m_or, _ = EventScorer(best_refs, sites, tolerance_m=5.0).score(1.0, details=True)
                    stage_counts["stage0_grid5_oracle_max_hits_nondeployable"] += int(m_or["true_positive_events"])

                    # Stage 2: Does ANY local peak in processed score map fall within <= 5m of each covered site?
                    pks = extract_all_local_peaks(sub)
                    pk_x = pks["chainage_m"].to_numpy(float)
                    for sx in cov_sx:
                        if np.any(np.abs(sub["chainage_m"].to_numpy(float) - sx) <= 5.0):
                            # Count if smoothed top local peak exists near site
                            if len(pk_x) and np.any(np.abs(pk_x - sx) <= 5.0):
                                stage_counts["stage2_local_peak_any_within5"] += 1
                            stage_counts["stage1_raw_any_bin_within5_gt0"] += 1

                    # Stage 3: Oracle rerank of top-M >20m spaced detector peaks (nondeployable)
                    cand_nms = select_referrals(sub, min(len(sub), 25), mode="greedy", min_spacing_m=20.0)
                    chosen_all_nms = cand_nms.loc[cand_nms["probability"] >= 1.0].copy()
                    # Sort top-M by original detector scores
                    chosen_all_nms = chosen_all_nms.assign(probability=sub.loc[chosen_all_nms.index, "probability"]).sort_values("probability", ascending=False)
                    for m_top, skey in ((5, "stage3_oracle_rerank_top5_peaks_nondeployable"),
                                        (10, "stage3_oracle_rerank_top10_peaks_nondeployable")):
                        sub_top = chosen_all_nms.iloc[:m_top]
                        cand_mask = np.zeros(len(sub), dtype=bool)
                        cand_mask[sub_top.index.to_numpy()] = True
                        hit_mask = np.array([1.0 if np.any(np.abs(cov_sx - bx) <= 5.0) else 0.0 for bx in sub["chainage_m"]], dtype=float)
                        chosen = select_referrals(sub.assign(probability=hit_mask), 3, mode="exact", min_spacing_m=20.0, candidate_mask=cand_mask)
                        mm, _ = EventScorer(chosen, sites, tolerance_m=5.0).score(1.0, details=True)
                        stage_counts[skey] += int(mm["true_positive_events"])

                    # Stage 4: Unconstrained top-3 raw bins (no 20m NMS)
                    top3_idx = sub.sort_values("probability", ascending=False).iloc[:3].index.to_numpy()
                    u_mask = np.zeros(len(sub), dtype=float)
                    u_mask[top3_idx] = 1.0
                    m_u, _ = EventScorer(sub.assign(probability=u_mask), sites, tolerance_m=5.0).score(1.0, details=True)
                    stage_counts["stage4_unconstrained_top3_bins_nonspaced_within5"] += int(m_u["true_positive_events"])

            row_o = dict(part=part_name, arm=aname, note="NONDEPLOYABLE_ORACLE_EXCEPT_STAGE5", **stage_counts)
            oracle_rows.append(row_o)

    # Deployable Referral Policy comparison strictly evaluated on DEVELOPMENT (outer_val K=1,3 + train_inner_oof K=3)
    pol_rows = []
    oof_cache = {(f, s): load_cached(f, s, "train_oof") for f in FOLDS for s in SEEDS}
    policies = [
        ("standard_greedy_min20", "greedy", 20.0, False),
        ("standard_exact_min20", "exact", 20.0, False),
        ("peak_only_nms_min20", "greedy", 20.0, True),
        ("peak_only_exact_min20", "exact", 20.0, True),
        ("standard_greedy_min10", "greedy", 10.0, False),
        ("standard_greedy_min30", "greedy", 30.0, False),
        ("prominence_peak_min20", "prominence", 20.0, True),
    ]
    for dev_name, cache, col, budgets in (
        ("outer_val", val_cache, "p_rf18", (1, 3)),
        ("train_inner_oof", oof_cache, "p_rf18_oof", (3, 5)),
    ):
        for pol_name, mode, min_sp, peaks_only in policies:
            for budget in budgets:
                h, opp, errs = 0, 0, []
                for fold, seed in product(FOLDS, SEEDS):
                    df = cache[(fold, seed)]
                    proc = build_spatial_table(df, df[col].to_numpy(float), sites, method="local_then_smooth")
                    for run_id, sub in proc.groupby("run_id"):
                        sub = sub.sort_values("chainage_m").reset_index(drop=True)
                        if mode == "prominence":
                            # Rank local maxima by (score + 0.5*prominence) above local valley
                            p_arr = sub["probability"].to_numpy(float)
                            pks, props = find_peaks(np.r_[p_arr.min(), p_arr, p_arr.min()], prominence=0.0)
                            idx = pks - 1
                            prom = props["prominences"]
                            cand_mask = np.zeros(len(sub), dtype=bool)
                            cand_mask[idx] = True
                            scored_sub = sub.copy()
                            scored_sub.iloc[idx, scored_sub.columns.get_loc("probability")] = p_arr[idx] + 0.5 * prom
                            refs = select_referrals(scored_sub, budget, mode="greedy", min_spacing_m=min_sp, candidate_mask=cand_mask)
                        else:
                            if peaks_only:
                                pks_df = extract_all_local_peaks(sub)
                                peak_pos = set(pks_df["chainage_m"].tolist())
                                cand_mask = sub["chainage_m"].isin(peak_pos).to_numpy()
                            else:
                                cand_mask = None
                            refs = select_referrals(sub, budget, mode=mode, min_spacing_m=min_sp, candidate_mask=cand_mask)
                        metrics, locs = EventScorer(refs, sites, tolerance_m=5.0).score(1.0, details=True)
                        h += int(metrics["true_positive_events"])
                        opp += int(metrics["covered_site_traversals"])
                        tp_e = locs.loc[locs.status.eq("true_positive"), "error_m"].dropna()
                        if len(tp_e):
                            errs.append(float(tp_e.mean()))
                pol_rows.append(
                    dict(
                        dev_split=dev_name,
                        model="rf18",
                        policy=pol_name,
                        budget=budget,
                        min_spacing_m=min_sp,
                        peaks_only=peaks_only,
                        hits=h,
                        opportunities=opp,
                        hit_rate=round(h / opp, 6) if opp else np.nan,
                        mae_m=round(float(np.mean(errs)), 4) if errs else np.nan,
                    )
                )

    return pd.DataFrame(oracle_rows), pd.DataFrame(pol_rows)


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)

    print("Running Phase E1: Locating destroyed & gained referrals...", flush=True)
    pair_df, site_sum_df = run_phase_e1_interference(sites)
    pair_df.to_pickle(DEFAULT_CACHE_DIR / "phase_e1_paired_opportunities.pkl")
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "fusion_interference_by_site.csv", site_sum_df)

    print("Running Phase E2-E4: Probability/logit distortion, conservative fusion (dev), and redundancy...", flush=True)
    red_df, fusion_dev_df = run_phase_e2_e3_e4_dev_and_redundancy(sites)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "fusion_redundancy_and_calibration.csv", red_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "fusion_conservative_dev.csv", fusion_dev_df)

    print("Running Phase F: Stage loss decomposition, nondeployable oracles, and dev referral policies...", flush=True)
    oracle_df, pol_dev_df = run_phase_f_stage_loss_and_oracles(sites)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "oracle_upper_bounds.csv", oracle_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "referral_policy_dev.csv", pol_dev_df)

    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "phase_ef_summary.json",
        {
            "elapsed_seconds": stop_timer(t0),
            "paired_summary_rows": int(len(site_sum_df)),
            "redundancy_rows": int(len(red_df)),
            "fusion_dev_rows": int(len(fusion_dev_df)),
            "oracle_rows": int(len(oracle_df)),
            "policy_dev_rows": int(len(pol_dev_df)),
        },
    )
    print(f"Phases E-F completed in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
