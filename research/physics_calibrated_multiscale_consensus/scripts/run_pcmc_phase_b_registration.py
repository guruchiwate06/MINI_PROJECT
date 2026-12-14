"""PCMC Phase B: Deep Physical Sensor Registration Audit, GPS/Timestamp Lineage, 6-Channel Timing & DEV Interventions."""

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

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "model_training"))

from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_PCMC_PRIVATE,
    DEFAULT_RAW_DATA,
    DEFAULT_WAVEFORMS,
    FOLDS,
    PCMC_EVIDENCE_DIR,
    SEEDS,
    build_continuous_map,
    evaluate_score_table_modes,
    load_pcmc_window_splits,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from pcmc.registration import (
    apply_directional_chainage_shift,
    audit_raw_csv_timestamps_and_gps,
    estimate_unlabeled_atob_btoa_lag,
    fit_train_site_temporal_offset,
    measure_multichannel_timing,
    synthetic_timestamp_offset_test,
)
from run_track_ot_v2 import configure


def main() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    runs_df = pd.read_csv(DEFAULT_ARTIFACTS / "railvivid_v1" / "runs.csv")
    windows_df = pd.read_csv(DEFAULT_ARTIFACTS / "railvivid_v1" / "windows.csv")

    # 1) Synthetic timestamp offset verification
    syn_res = synthetic_timestamp_offset_test()

    # 2) Raw 2 kHz CSV timestamp + GPS cadence audit across all 20 runs
    gps_df = audit_raw_csv_timestamps_and_gps(runs_df, windows_df, DEFAULT_RAW_DATA)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_gps_timestamp_audit.csv", gps_df)

    # 3) Multi-channel 6-axis timing audit across documented train sites (fold 1 train sites) + unlabeled transients
    oo1, _, _ = load_pcmc_window_splits(1, 42)
    fold1_train_sites = set(oo1.loc[oo1["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    # Measure strictly unlabeled transients on ALL 20 runs (>30m away from ANY site -> zero site target leakage!)
    # AND measure site passes on fold 1 train sites for comparison
    ev_lags_df, pair_summary_df = measure_multichannel_timing(
        windows_df, sites, train_site_ids=fold1_train_sites, waveforms_dir=DEFAULT_WAVEFORMS
    )
    ev_lags_df.to_pickle(DEFAULT_PCMC_PRIVATE / "phase_b_multichannel_lags_raw.pkl")
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_multichannel_timing_summary.csv", pair_summary_df)

    # Speed-strata lag summary for front bogie -> back bogie & front axle -> back axle (physical wheelbase check!)
    bogie_lags = ev_lags_df.loc[
        ev_lags_df["pair"].isin(["Ch1_FBogie_to_Ch3_BBogie", "Ch2_FAxle_to_Ch4_BAxle"])
        & (ev_lags_df["corr"] >= 0.35)
    ].copy()
    if len(bogie_lags):
        spd_tab = (
            bogie_lags.groupby(["pair", "direction", "speed_kmh"], as_index=False)
            .agg(
                n=("lag_ms", "count"),
                median_lag_ms=("lag_ms", "median"),
                median_abs_lag_ms=("lag_ms", lambda s: float(np.median(np.abs(s)))),
                median_implied_dist_m=("implied_dist_m", "median"),
                mean_corr=("corr", "mean"),
            )
        )
        write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_wheelbase_speed_lags.csv", spd_tab)
    else:
        write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_wheelbase_speed_lags.csv", pd.DataFrame())

    # 4) Unlabeled AtoB vs BtoA score-map lag on DEV (OOF + Val) AND DEV-only registration interventions
    lag_rows = []
    interv_acc: dict[str, dict] = {}
    modes = [
        ("B0_unshifted", "none"),
        ("B1_unlabeled_sym_halfshift", "unlabeled_sym"),
        ("B2_train_const_dx", "train_dx"),
        ("B3_train_speed_dt", "train_dt"),
    ]
    for m_name, _ in modes:
        interv_acc[m_name] = {
            "val_k1_h": 0, "val_k1_o": 0, "val_k1_maes": [],
            "val_k3_g": 0, "val_k3_e": 0,
            "oof_k3_g": 0, "oof_k3_e": 0, "oof_k3_o": 0, "oof_k3_maes": [],
        }

    for fold, seed in product(FOLDS, SEEDS):
        oo, va, _ = load_pcmc_window_splits(fold, seed)
        tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        va_sids = set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        sites_tr = sites.loc[sites["id"].isin(tr_sids)].copy()
        sites_va = sites.loc[sites["id"].isin(va_sids)].copy()

        # Check unlabeled AtoB vs BtoA score map offset on outer train runs
        ulag = estimate_unlabeled_atob_btoa_lag(oo, oo["p_rf18_softambig_oof"].to_numpy(), sites_tr)
        tr_fit = fit_train_site_temporal_offset(oo, oo["p_rf18_softambig_oof"].to_numpy(), sites_tr, radius_m=5.0)
        lag_rows.append(
            dict(
                fold=fold,
                seed=seed,
                unlabeled_ab_minus_ba_m=ulag["best_ab_minus_ba_m"],
                unlabeled_sym_shift_m=ulag.get("symmetric_half_shift_m", 0.0),
                unlabeled_peak_corr=ulag["peak_corr"],
                train_n_obs=tr_fit["n_obs"],
                train_median_dx_m=tr_fit["median_signed_dx_m"],
                train_median_dt_s=tr_fit["median_signed_dt_s"],
            )
        )

        # Evaluate DEV registration interventions strictly on OOF (using bitwise inner-fold complement fit) & Val (using oo fit)
        sym_dx = float(ulag.get("symmetric_half_shift_m", 0.0))
        dx_fit = -float(tr_fit["median_signed_dx_m"])  # negate measured forward error
        dt_fit = -float(tr_fit["median_signed_dt_s"])

        for m_name, m_kind in modes:
            if m_kind == "none":
                va_s = va
                oo_s = oo
            elif m_kind == "unlabeled_sym":
                va_s = apply_directional_chainage_shift(va, dx_const_m=sym_dx)
                oo_s = apply_directional_chainage_shift(oo, dx_const_m=sym_dx)
            elif m_kind == "train_dx":
                va_s = apply_directional_chainage_shift(va, dx_const_m=dx_fit)
                # Inner-fold strict fit on complementary 3-k fold for OOF
                oo_parts = []
                for k in (0, 1, 2, 3):
                    m_te = oo["inner_fold"].to_numpy(int) == k
                    m_tr = oo["inner_fold"].to_numpy(int) == (3 - k)
                    sub_tr = oo.loc[m_tr]
                    sub_te = oo.loc[m_te]
                    if len(sub_te):
                        f_in = fit_train_site_temporal_offset(sub_tr, sub_tr["p_rf18_softambig_oof"].to_numpy(), sites_tr)
                        oo_parts.append(apply_directional_chainage_shift(sub_te, dx_const_m=-f_in["median_signed_dx_m"]))
                oo_s = pd.concat(oo_parts, ignore_index=True) if oo_parts else oo
            elif m_kind == "train_dt":
                va_s = apply_directional_chainage_shift(va, dt_shift_s=dt_fit)
                oo_parts = []
                for k in (0, 1, 2, 3):
                    m_te = oo["inner_fold"].to_numpy(int) == k
                    m_tr = oo["inner_fold"].to_numpy(int) == (3 - k)
                    sub_tr = oo.loc[m_tr]
                    sub_te = oo.loc[m_te]
                    if len(sub_te):
                        f_in = fit_train_site_temporal_offset(sub_tr, sub_tr["p_rf18_softambig_oof"].to_numpy(), sites_tr)
                        oo_parts.append(apply_directional_chainage_shift(sub_te, dt_shift_s=-f_in["median_signed_dt_s"]))
                oo_s = pd.concat(oo_parts, ignore_index=True) if oo_parts else oo

            r_v1 = evaluate_score_table_modes(va_s, va_s["p_rf18_softambig"].to_numpy(), sites_va, radius_m=10.0, refine_centroid_m=2.5, budget=1)
            r_v3 = evaluate_score_table_modes(va_s, va_s["p_rf18_softambig"].to_numpy(), sites_va, radius_m=10.0, refine_centroid_m=2.5, budget=3)
            r_o3 = evaluate_score_table_modes(oo_s, oo_s["p_rf18_softambig_oof"].to_numpy(), sites_tr, radius_m=10.0, refine_centroid_m=2.5, budget=3)
            d = interv_acc[m_name]
            d["val_k1_h"] += r_v1["peak_scaff_greedy"]; d["val_k1_o"] += r_v1["peak_scaff_opps"]
            d["val_k1_maes"].extend(r_v1["peak_scaff_maes_greedy"])
            d["val_k3_g"] += r_v3["peak_scaff_greedy"]; d["val_k3_e"] += r_v3["peak_scaff_exact"]
            d["oof_k3_g"] += r_o3["peak_scaff_greedy"]; d["oof_k3_e"] += r_o3["peak_scaff_exact"]; d["oof_k3_o"] += r_o3["peak_scaff_opps"]
            d["oof_k3_maes"].extend(r_o3["peak_scaff_maes_greedy"])

    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_directional_lag_estimates.csv", pd.DataFrame(lag_rows))
    int_rows = [
        dict(
            intervention=m_name,
            val_k1_hits=d["val_k1_h"],
            val_k1_opps=d["val_k1_o"],
            val_k1_mae_m=round(float(np.mean(d["val_k1_maes"])), 4) if d["val_k1_maes"] else np.nan,
            val_k3_greedy=d["val_k3_g"],
            val_k3_exact=d["val_k3_e"],
            oof_k3_greedy=d["oof_k3_g"],
            oof_k3_exact=d["oof_k3_e"],
            oof_k3_opps=d["oof_k3_o"],
            oof_k3_mae_m=round(float(np.mean(d["oof_k3_maes"])), 4) if d["oof_k3_maes"] else np.nan,
        )
        for m_name, d in interv_acc.items()
    ]
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_b_registration_interventions_dev.csv", pd.DataFrame(int_rows))
    write_json_lf(
        PCMC_EVIDENCE_DIR / "phase_b_summary.json",
        {
            "synthetic_offset_test": syn_res,
            "elapsed_seconds": stop_timer(t0),
        },
    )
    print("Phase B done in", stop_timer(t0), "s")
    print(pd.DataFrame(int_rows).to_string(index=False))


if __name__ == "__main__":
    main()
