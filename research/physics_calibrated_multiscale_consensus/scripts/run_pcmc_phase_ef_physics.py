"""PCMC Phases E & F: Vehicle Dynamics Signal Physics, Cross-Channel Consistency, Nuisance Diagnostics & Transparent Ranking (Parallel)."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "model_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model_training"))

from cprr.candidates import label_candidates_strict_train_only
from cprr.ranking import PairwiseLogisticRanker, evaluate_candidate_referrals
from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_PCMC_PRIVATE,
    DEFAULT_WAVEFORMS,
    FOLDS,
    PCMC_EVIDENCE_DIR,
    SEEDS,
    build_support_scaffold,
    load_pcmc_window_splits,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from pcmc.physics import (
    compute_window_physics_features,
    enrich_candidates_with_physics,
    fit_quantile_feature_bounds,
    fit_speed_baseline_models,
    score_transparent_physics_rule,
)
from run_track_ot_v2 import configure

RULE_NAMES = [
    "F0_s10_only",
    "F1_ms_pers_weighted",
    "F2_ms_plus_coincidence",
    "F3_ms_plus_hf_bogie_calib",
    "F4_s10_plus_hf_bogie_calib",
    "F5_narrow_plus_hf_calib",
]
PAIR4_COLS = ["ms_pers_weighted", "cphys_b250_max", "cphys_mad_spd_ratio", "cphys_active_clean_ch_count"]
BOUND_COLS = [
    "cphys_mad_spd_ratio",
    "cphys_bogie_rms_contrast",
    "cphys_b250_max",
    "cphys_hf_bogie_contrast",
    "cphys_bogie_to_body_contrast",
]


def _eval_and_acc(
    d: dict,
    pk_va: pd.DataFrame,
    pk_oo: pd.DataFrame,
    sites_va: pd.DataFrame,
    sites_tr: pd.DataFrame,
    scaff_va: pd.DataFrame,
    scaff_oo: pd.DataFrame,
) -> None:
    ev_v1, _ = evaluate_candidate_referrals(pk_va, "_sc", sites_va, budget=1, tolerance_m=5.0, selectors=("greedy",), support_scaffold=scaff_va)
    ev_v3, _ = evaluate_candidate_referrals(pk_va, "_sc", sites_va, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_va)
    ev_o3, _ = evaluate_candidate_referrals(pk_oo, "_sc", sites_tr, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_oo)
    d["v1_h"] += sum(r["matches"] for r in ev_v1); d["v1_o"] += sum(r["opportunities"] for r in ev_v1)
    d["v1_maes"].extend([r["mae_m"] for r in ev_v1 if np.isfinite(r["mae_m"])])
    d["v3_g"] += sum(r["matches"] for r in ev_v3 if r["selector"] == "greedy")
    d["v3_e"] += sum(r["matches"] for r in ev_v3 if r["selector"] == "exact")
    d["o3_g"] += sum(r["matches"] for r in ev_o3 if r["selector"] == "greedy")
    d["o3_e"] += sum(r["matches"] for r in ev_o3 if r["selector"] == "exact")
    d["o3_o"] += sum(r["opportunities"] for r in ev_o3 if r["selector"] == "greedy")
    d["o3_maes"].extend([r["mae_m"] for r in ev_o3 if r["selector"] == "greedy" and np.isfinite(r["mae_m"])])


def _worker_ef_slot(args: tuple) -> dict:
    pool_tag, fold, seed, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    sites = pd.DataFrame(sites_records)
    phys_indexed = pd.read_pickle(DEFAULT_PCMC_PRIVATE / "window_physics_features.pkl").set_index("window_id")
    oo, va, _ = load_pcmc_window_splits(fold, seed)
    tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    va_sids = set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    sites_tr = sites.loc[sites["id"].isin(tr_sids)].copy()
    sites_va = sites.loc[sites["id"].isin(va_sids)].copy()

    oo_j = oo.join(phys_indexed, on="window_id")
    va_j = va.join(phys_indexed, on="window_id")
    spd_models = fit_speed_baseline_models(oo_j, ["phys_mad_no2", "phys_rms_bogie"])

    pk_oo = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_oof_{pool_tag}_ens9.pkl")
    pk_va = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_va_{pool_tag}_ens9.pkl")
    pk_oo = enrich_candidates_with_physics(pk_oo, oo_j, speed_models=spd_models)
    pk_va = enrich_candidates_with_physics(pk_va, va_j, speed_models=spd_models)

    pk_oo_lbl = label_candidates_strict_train_only(pk_oo, sites_tr, train_site_ids=tr_sids)
    pk_oo_lbl["det_soft_box10"] = pk_oo_lbl["s10"]
    # Assign exact inner_fold from nearest window in oo (inner folds are sector-split spatially, not whole-run)
    oo_by_run = {
        str(rid): (sub["chainage_m"].to_numpy(float), sub["inner_fold"].to_numpy(int))
        for rid, sub in oo.groupby("run_id", sort=False)
    }
    in_folds = []
    for row in pk_oo_lbl.itertuples(index=False):
        wx, wif = oo_by_run[str(row.run_id)]
        in_folds.append(int(wif[int(np.argmin(np.abs(wx - float(row.chainage_m))))]))
    pk_oo_lbl["inner_fold"] = np.asarray(in_folds, dtype=int)

    low_hi_phys = low_lo_phys = 0
    if pool_tag == "box10":
        pos_c = pk_oo_lbl.loc[pk_oo_lbl["cand_label"] == 1]
        low_s = pos_c.loc[pos_c["s10"] < 0.35]
        low_hi_phys = int((low_s["cphys_mad_spd_ratio"] >= 1.25).sum())
        low_lo_phys = int((low_s["cphys_mad_spd_ratio"] < 1.25).sum())

    scaff_oo = build_support_scaffold(oo, sites_tr, step_m=0.5)
    scaff_va = build_support_scaffold(va, sites_va, step_m=0.5)
    bounds_outer = fit_quantile_feature_bounds(pk_oo_lbl, BOUND_COLS)

    acc = {
        rn: {"v1_h": 0, "v1_o": 0, "v1_maes": [], "v3_g": 0, "v3_e": 0, "o3_g": 0, "o3_e": 0, "o3_o": 0, "o3_maes": []}
        for rn in (RULE_NAMES + ["F6_pair4_linear_res15", "F7_pair4_linear_res25"])
    }

    for rn in RULE_NAMES:
        sc_va = score_transparent_physics_rule(pk_va, bounds_outer, rn)
        sc_oo = np.zeros(len(pk_oo_lbl), dtype=float)
        for k in (0, 1, 2, 3):
            m_te = pk_oo_lbl["inner_fold"].to_numpy(int) == k
            m_tr = pk_oo_lbl["inner_fold"].to_numpy(int) == (3 - k)
            if not m_tr.any():
                m_tr = ~m_te
            if m_te.any():
                b_in = fit_quantile_feature_bounds(pk_oo_lbl.loc[m_tr], BOUND_COLS)
                sc_oo[m_te] = score_transparent_physics_rule(pk_oo_lbl.loc[m_te], b_in, rn)
        _eval_and_acc(acc[rn], pk_va.assign(_sc=sc_va), pk_oo_lbl.assign(_sc=sc_oo), sites_va, sites_tr, scaff_va, scaff_oo)

    rk_va = PairwiseLogisticRanker(PAIR4_COLS, c_reg=0.25, seed=seed).fit(pk_oo_lbl).score(pk_va)
    rk_oo = np.zeros(len(pk_oo_lbl), dtype=float)
    for k in (0, 1, 2, 3):
        m_te = pk_oo_lbl["inner_fold"].to_numpy(int) == k
        m_tr = pk_oo_lbl["inner_fold"].to_numpy(int) == (3 - k)
        if not m_tr.any():
            m_tr = ~m_te
        if m_te.any():
            rk_oo[m_te] = PairwiseLogisticRanker(PAIR4_COLS, c_reg=0.25, seed=seed).fit(pk_oo_lbl.loc[m_tr]).score(pk_oo_lbl.loc[m_te])

    for alpha, rn in ((0.15, "F6_pair4_linear_res15"), (0.25, "F7_pair4_linear_res25")):
        sc_va = (1.0 - alpha) * pk_va["ms_pers_weighted"].to_numpy(float) + alpha * rk_va
        sc_oo = (1.0 - alpha) * pk_oo_lbl["ms_pers_weighted"].to_numpy(float) + alpha * rk_oo
        _eval_and_acc(acc[rn], pk_va.assign(_sc=sc_va), pk_oo_lbl.assign(_sc=sc_oo), sites_va, sites_tr, scaff_va, scaff_oo)

    pk_oo_lbl.to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_oof_{pool_tag}_phys.pkl")
    pk_va.to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_va_{pool_tag}_phys.pkl")

    return {"pool": pool_tag, "acc": acc, "low_hi": low_hi_phys, "low_lo": low_lo_phys}


def main() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    sites_records = sites.to_dict(orient="records")
    windows_df = pd.read_csv(DEFAULT_ARTIFACTS / "railvivid_v1" / "windows.csv")

    phys_cache = DEFAULT_PCMC_PRIVATE / "window_physics_features.pkl"
    if phys_cache.exists():
        win_phys_all = pd.read_pickle(phys_cache)
    else:
        win_phys_all = compute_window_physics_features(windows_df, waveforms_dir=DEFAULT_WAVEFORMS)
        win_phys_all.to_pickle(phys_cache)

    phys_indexed = win_phys_all.set_index("window_id")
    oo1, _, _ = load_pcmc_window_splits(1, 42)
    oo1_j = oo1.join(phys_indexed, on="window_id")
    pos_tr = oo1_j.loc[oo1_j["eligible_supervised"] & oo1_j["label"].eq(1)]
    neg_tr = oo1_j.loc[oo1_j["eligible_supervised"] & oo1_j["label"].eq(0)]

    audit_cols = [
        "phys_rms_bogie", "phys_rms_ch1_fbogie", "phys_rms_ch2_faxle", "phys_rms_ch3_bbogie",
        "phys_rms_ch4_baxle", "phys_rms_body", "phys_mad_no2", "phys_crest_no2",
        "phys_impulse_bogie", "phys_kurt_no2_max", "phys_rise_decay_abs_bogie",
        "phys_b5_30_bogie", "phys_b30_100_bogie", "phys_b100_250_bogie", "phys_b250_450_bogie",
        "phys_ent_no2", "phys_centroid_hz_bogie", "phys_centroid_wl_m_bogie", "phys_wl_short_frac",
        "phys_bogie_to_body_rms", "phys_front_back_bogie_sym", "phys_ch2_excess_over_ch4",
        "phys_front_axle_to_bogie", "phys_back_axle_to_bogie",
    ]
    e_rows = []
    for col in audit_cols:
        p_vals = pos_tr[col].to_numpy(float)
        n_vals = neg_tr[col].to_numpy(float)
        y_bin = np.r_[np.ones(len(p_vals), dtype=int), np.zeros(len(n_vals), dtype=int)]
        auc = float(roc_auc_score(y_bin, np.r_[p_vals, n_vals]))
        e_rows.append(
            dict(
                feature=col,
                train_pos_median=round(float(np.median(p_vals)), 5),
                train_neg_median=round(float(np.median(n_vals)), 5),
                pos_to_neg_ratio=round(float(np.median(p_vals) / max(1e-6, np.median(n_vals))), 4),
                fold1_dev_window_auc=round(max(auc, 1.0 - auc), 4),
                direction_sign="+" if auc >= 0.5 else "-",
            )
        )
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_e_physics_response_dev.csv", pd.DataFrame(e_rows))

    spd_cols = ["phys_mad_no2", "phys_rms_bogie", "phys_rms_ch2_faxle", "phys_ch2_excess_over_ch4", "phys_hf_frac_bogie_baxle", "phys_kurt_no2_max"]
    n_rows = []
    for spd_val, sub_n in neg_tr.groupby("target_speed_kmh", sort=True):
        row = dict(speed_kmh=float(spd_val), n_neg_windows=int(len(sub_n)))
        for c in spd_cols:
            row[f"{c}_med"] = round(float(sub_n[c].median()), 5)
        n_rows.append(row)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_e_nuisance_speed_dev.csv", pd.DataFrame(n_rows))

    # Parallelize 18 (pool_tag, fold, seed) jobs across up to 18 CPU cores!
    jobs = [(pt, f, s, sites_records) for pt in ("box10", "union_5_10") for f, s in product(FOLDS, SEEDS)]
    with ProcessPoolExecutor(max_workers=min(18, os.cpu_count() or 8)) as ex:
        slot_res = list(ex.map(_worker_ef_slot, jobs))

    f_rows = []
    low_det_high_phys = sum(r["low_hi"] for r in slot_res)
    low_det_low_phys = sum(r["low_lo"] for r in slot_res)
    for pool_tag in ("box10", "union_5_10"):
        merged = {
            rn: {"v1_h": 0, "v1_o": 0, "v1_maes": [], "v3_g": 0, "v3_e": 0, "o3_g": 0, "o3_e": 0, "o3_o": 0, "o3_maes": []}
            for rn in (RULE_NAMES + ["F6_pair4_linear_res15", "F7_pair4_linear_res25"])
        }
        for sr in slot_res:
            if sr["pool"] != pool_tag:
                continue
            for rn, dd in sr["acc"].items():
                for k in ("v1_h", "v1_o", "v3_g", "v3_e", "o3_g", "o3_e", "o3_o"):
                    merged[rn][k] += dd[k]
                merged[rn]["v1_maes"].extend(dd["v1_maes"])
                merged[rn]["o3_maes"].extend(dd["o3_maes"])
        for rn, d in merged.items():
            f_rows.append(
                dict(
                    pool=pool_tag,
                    rule=rn,
                    val_k1_hits=d["v1_h"],
                    val_k1_opps=d["v1_o"],
                    val_k1_mae_m=round(float(np.mean(d["v1_maes"])), 4) if d["v1_maes"] else np.nan,
                    val_k3_greedy=d["v3_g"],
                    val_k3_exact=d["v3_e"],
                    oof_k3_greedy=d["o3_g"],
                    oof_k3_exact=d["o3_e"],
                    oof_k3_opps=d["o3_o"],
                    oof_k3_rate=round(d["o3_g"] / max(1, d["o3_o"]), 6),
                    oof_k3_mae_m=round(float(np.mean(d["o3_maes"])), 4) if d["o3_maes"] else np.nan,
                )
            )

    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_f_transparent_rules_dev.csv", pd.DataFrame(f_rows))
    write_json_lf(
        PCMC_EVIDENCE_DIR / "phase_ef_summary.json",
        {
            "low_det_high_phys_oof_pos_peaks": low_det_high_phys,
            "low_det_low_phys_oof_pos_peaks": low_det_low_phys,
            "elapsed_seconds": stop_timer(t0),
        },
    )
    print(f"Phases E-F (18-core parallel) done in {stop_timer(t0):.2f}s")
    print(pd.DataFrame(f_rows).to_string(index=False))


if __name__ == "__main__":
    main()
