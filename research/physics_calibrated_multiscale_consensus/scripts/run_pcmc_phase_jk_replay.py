"""PCMC Phases J & K: Pre-Registered DEV Ladder (--part dev) & Single Locked Held-Out Replay (--part test)."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "model_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model_training"))

from cprr.ranking import evaluate_candidate_referrals
from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_CPRR_PRIVATE,
    DEFAULT_PCMC_PRIVATE,
    FOLDS,
    PCMC_CONFIGS_DIR,
    PCMC_EVIDENCE_DIR,
    ROBUST18_COLS_ORDERED,
    SEEDS,
    attach_support_scaffold,
    build_continuous_map,
    build_support_scaffold,
    eval_multipass_grid_or_peaks,
    extract_continuous_peaks,
    load_pcmc_window_splits,
    query_gpu_telemetry,
    read_json,
    sha256_file,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from pcmc.multiscale import (
    build_multiscale_peak_table,
    compute_exact_oracle_headroom,
    fit_scale_calibration_params,
)
from pcmc.physics import (
    enrich_candidates_with_physics,
    fit_quantile_feature_bounds,
    fit_speed_baseline_models,
    _norm_01,
)
from pcmc.registration import apply_directional_chainage_shift, estimate_unlabeled_atob_btoa_lag
from pcmc.stability import fit_rf18_configurable, generate_column_permutations
from run_track_ot_v2 import configure
from v2_models import inner_partitions

BOUND_COLS = [
    "cphys_mad_spd_ratio",
    "cphys_bogie_rms_contrast",
    "cphys_b250_max",
    "cphys_hf_bogie_contrast",
    "cphys_bogie_to_body_contrast",
]


def _get_peak_rss_mib() -> float:
    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    for dll_fn in (getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None), getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None)):
        if dll_fn is not None and dll_fn(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    return 0.0


def _score_pcmc_rule(cand_df: pd.DataFrame, bounds: dict[str, tuple[float, float]], rule: str) -> np.ndarray:
    """Compute candidate utility anchored at unattenuated peak height (probability) with verified physics calibration."""
    p_peak = cand_df["probability"].to_numpy(dtype=float)
    s5 = cand_df["s5"].to_numpy(dtype=float)
    s10 = cand_df["s10"].to_numpy(dtype=float)
    pers = cand_df["persistence_cnt"].to_numpy(dtype=float)
    core_p = cand_df["core_pers_cnt"].to_numpy(dtype=float)

    ms_pers_peak = p_peak * (0.75 + 0.05 * pers) + 0.15 * np.maximum(0.0, s5 - s10) * (core_p >= 2).astype(float)
    mad_s = _norm_01(cand_df["cphys_mad_spd_ratio"].to_numpy(float), bounds["cphys_mad_spd_ratio"])
    rms_s = _norm_01(cand_df["cphys_bogie_rms_contrast"].to_numpy(float), bounds["cphys_bogie_rms_contrast"])
    b250_s = _norm_01(cand_df["cphys_b250_max"].to_numpy(float), bounds["cphys_b250_max"])
    hf_s = _norm_01(cand_df["cphys_hf_bogie_contrast"].to_numpy(float), bounds["cphys_hf_bogie_contrast"])
    ch_coinc = np.clip(cand_df["cphys_active_clean_ch_count"].to_numpy(float) / 4.0, 0.0, 1.0)
    nuisance_pen = np.clip(cand_df["cphys_ch2_excess_rel"].to_numpy(float) - 1.35, 0.0, 1.0) * (1.0 - ch_coinc)

    if rule == "raw_peak":
        return p_peak
    if rule == "ms_pers_peak":
        return ms_pers_peak
    if rule == "ms_plus_coinc":
        return ms_pers_peak + 0.08 * (0.5 * mad_s + 0.5 * ch_coinc)
    if rule == "raw_plus_coinc":
        return p_peak + 0.08 * (0.5 * mad_s + 0.5 * ch_coinc)
    if rule == "ms_plus_hf_coinc":
        return ms_pers_peak + 0.12 * (0.40 * b250_s + 0.25 * hf_s + 0.20 * mad_s + 0.15 * ch_coinc) - 0.05 * nuisance_pen
    raise ValueError(f"Unknown rule: {rule}")


def _build_ladder_specs() -> list[dict[str, Any]]:
    """Pre-registered PCMC candidate ladder specs (fixed before Phase K test access)."""
    return [
        dict(name="PCMC-0_ref50_c0", base="ref50", pool="box10", rcent=0.0, shift_mode="none", rule="raw_peak", desc="Unmodified CPRR-0 baseline (box10, raw peak, rcent=0)"),
        dict(name="PCMC-0b_ref50_c25", base="ref50", pool="box10", rcent=2.5, shift_mode="none", rule="raw_peak", desc="CPRR-1 centroid baseline (box10, raw peak, rcent=2.5)"),
        dict(name="PCMC-1_ens9_base", base="ens9", pool="box10", rcent=2.5, shift_mode="none", rule="raw_peak", desc="9-seed stabilized RF18 ensemble (eliminates single-seed variance)"),
        dict(name="PCMC-2_perm5_base", base="perm5", pool="box10", rcent=2.5, shift_mode="none", rule="raw_peak", desc="5-permutation symmetric RF18 ensemble (zero column-order bias)"),
        dict(name="PCMC-3_ens9_reg_b1", base="ens9", pool="box10", rcent=2.5, shift_mode="unlabeled_sym", rule="raw_peak", desc="ens9 + unlabeled AtoB/BtoA half-shift alignment"),
        dict(name="PCMC-4_ens9_ms_pers", base="ens9", pool="box10", rcent=2.5, shift_mode="none", rule="ms_pers_peak", desc="ens9 + label-blind multi-scale peak persistence"),
        dict(name="PCMC-5_ens9_ms_coinc", base="ens9", pool="box10", rcent=2.5, shift_mode="none", rule="ms_plus_coinc", desc="ens9 + persistence + speed-MAD & clean-channel coincidence"),
        dict(name="PCMC-6_perm5_raw_coinc", base="perm5", pool="box10", rcent=2.5, shift_mode="none", rule="raw_plus_coinc", desc="perm5 + speed-MAD & clean-channel coincidence"),
        dict(name="PCMC-6b_perm5_ms_coinc", base="perm5", pool="box10", rcent=2.5, shift_mode="none", rule="ms_plus_coinc", desc="perm5 + persistence + speed-MAD & clean-channel coincidence"),
        dict(name="PCMC-6c_perm5_union_coinc", base="perm5", pool="union_5_10", rcent=2.5, shift_mode="none", rule="ms_plus_coinc", desc="perm5 + union_5_10 multi-scale pool + coincidence"),
        dict(name="PCMC-7_ens9_ms_hf_coinc", base="ens9", pool="box10", rcent=2.5, shift_mode="none", rule="ms_plus_hf_coinc", desc="ens9 + persistence + 250-450Hz bogie PSD & Ch2 penalty"),
    ]


def _worker_prep_dev_slot(args: tuple) -> tuple[int, int]:
    """Prepare strictly DEV (OOF + Val) stabilized window predictions (zero test access!)."""
    fold, base_seed = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    out_p = DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_dev_perm5.pkl"
    out_v = DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_va_perm5.pkl"
    if out_p.exists() and out_v.exists():
        return fold, base_seed

    tr_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{base_seed}_train_oof.pkl")
    oo, va, _ = load_pcmc_window_splits(fold, base_seed)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    str_df = sites.loc[sites["id"].isin(tr_sids)].copy()

    col_orders = generate_column_permutations(ROBUST18_COLS_ORDERED, n_perms=10, seed=2026)
    perm5_cols = [col_orders[k] for k in ("ordered_by_stat", "interleaved_by_ch", "reversed_by_stat", "perm_01", "perm_02")]
    oof_mask = tr_full["inner_fold"].to_numpy(int) >= 0
    parts = list(inner_partitions(tr_full, str_df))

    m_oo = np.zeros((int(oof_mask.sum()), len(perm5_cols)), dtype=float)
    m_va = np.zeros((len(va), len(perm5_cols)), dtype=float)
    for j, fcols in enumerate(perm5_cols):
        m_full = fit_rf18_configurable(tr_full.reset_index(drop=True), base_seed, fcols, n_estimators=128, max_features="sqrt", n_jobs=2)
        m_va[:, j] = m_full.predict_proba(va[fcols])[:, 1]
        p_full = np.full(len(tr_full), np.nan, dtype=float)
        for _, (itr, iva) in enumerate(parts):
            m_in = fit_rf18_configurable(tr_full.iloc[itr].reset_index(drop=True), base_seed, fcols, n_estimators=128, max_features="sqrt", n_jobs=2)
            p_full[iva] = m_in.predict_proba(tr_full.iloc[iva][fcols])[:, 1]
        m_oo[:, j] = p_full[oof_mask]

    pd.DataFrame({"p_perm5_mean": np.mean(m_oo, axis=1)}).to_pickle(out_p)
    pd.DataFrame({"p_perm5_mean": np.mean(m_va, axis=1)}).to_pickle(out_v)
    return fold, base_seed


def _worker_eval_dev_arm(args: tuple) -> dict:
    spec, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    sites = pd.DataFrame(sites_records)
    phys_indexed = pd.read_pickle(DEFAULT_PCMC_PRIVATE / "window_physics_features.pkl").set_index("window_id")

    v1_h = v1_o = v3_g = v3_e = o3_g = o3_e = o3_o = 0
    v1_maes, o3_maes, oof_rates = [], [], []
    oof_site_h = {i: 0 for i in range(1, 10)}
    oof_site_o = {i: 0 for i in range(1, 10)}
    t_inf_all = []

    for fold, base_seed in product(FOLDS, SEEDS):
        oo, va, _ = load_pcmc_window_splits(fold, base_seed)
        tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        va_sids = set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        sites_tr = sites.loc[sites["id"].isin(tr_sids)].copy()
        sites_va = sites.loc[sites["id"].isin(va_sids)].copy()

        if spec["base"] == "ref50":
            p_oo = oo["p_rf18_softambig_oof"].to_numpy(float)
            p_va = va["p_rf18_softambig"].to_numpy(float)
        elif spec["base"] == "ens9":
            p_oo = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_oof_stab.pkl")["p_ens9_mean"].to_numpy(float)
            p_va = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_va_stab.pkl")["p_ens9_mean"].to_numpy(float)
        elif spec["base"] == "perm5":
            p_oo = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_dev_perm5.pkl")["p_perm5_mean"].to_numpy(float)
            p_va = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_va_perm5.pkl")["p_perm5_mean"].to_numpy(float)
        else:
            raise ValueError(spec["base"])

        oo_j = oo.join(phys_indexed, on="window_id")
        va_j = va.join(phys_indexed, on="window_id")

        if spec["shift_mode"] == "unlabeled_sym":
            ulag = estimate_unlabeled_atob_btoa_lag(oo, p_oo, sites_tr)
            sdx = float(ulag.get("symmetric_half_shift_m", 0.0))
            oo_j = apply_directional_chainage_shift(oo_j, dx_const_m=sdx)
            va_j = apply_directional_chainage_shift(va_j, dx_const_m=sdx)

        t_s0 = time.perf_counter()
        spd_models = fit_speed_baseline_models(oo_j, ["phys_mad_no2", "phys_rms_bogie"])
        scaff_oo = build_support_scaffold(oo_j, sites_tr, step_m=0.5)
        scaff_va = build_support_scaffold(va_j, sites_va, step_m=0.5)
        sc_norm = fit_scale_calibration_params(oo_j, p_oo, sites_tr)

        pk_oo = attach_support_scaffold(
            build_multiscale_peak_table(oo_j, p_oo, sites_tr, anchor_mode=spec["pool"], refine_centroid_m=float(spec["rcent"]), scale_norm_params=sc_norm),
            scaff_oo,
        )
        pk_va = attach_support_scaffold(
            build_multiscale_peak_table(va_j, p_va, sites_va, anchor_mode=spec["pool"], refine_centroid_m=float(spec["rcent"]), scale_norm_params=sc_norm),
            scaff_va,
        )
        pk_oo = enrich_candidates_with_physics(pk_oo, oo_j, speed_models=spd_models)
        pk_va = enrich_candidates_with_physics(pk_va, va_j, speed_models=spd_models)

        bounds = fit_quantile_feature_bounds(pk_oo, BOUND_COLS)
        pk_va["_sc"] = _score_pcmc_rule(pk_va, bounds, spec["rule"])
        t_inf_all.append((time.perf_counter() - t_s0) / max(1, len(va["run_id"].unique())))

        # Strict complementary inner-fold normalization on OOF
        oo_by_run = {
            str(rid): (sub["chainage_m"].to_numpy(float), sub["inner_fold"].to_numpy(int))
            for rid, sub in oo_j.groupby("run_id", sort=False)
        }
        in_folds = np.asarray(
            [int(oo_by_run[str(r.run_id)][1][int(np.argmin(np.abs(oo_by_run[str(r.run_id)][0] - float(r.chainage_m))))]) for r in pk_oo.itertuples(index=False)],
            dtype=int,
        )
        oo_sc = np.zeros(len(pk_oo), dtype=float)
        for k in (0, 1, 2, 3):
            m_te = in_folds == k
            m_tr = in_folds == (3 - k)
            if not m_tr.any():
                m_tr = ~m_te
            if m_te.any():
                b_in = fit_quantile_feature_bounds(pk_oo.loc[m_tr], BOUND_COLS)
                oo_sc[m_te] = _score_pcmc_rule(pk_oo.loc[m_te], b_in, spec["rule"])
        pk_oo["_sc"] = oo_sc

        ev_v1, _ = evaluate_candidate_referrals(pk_va, "_sc", sites_va, budget=1, tolerance_m=5.0, selectors=("greedy",), support_scaffold=scaff_va)
        ev_v3, _ = evaluate_candidate_referrals(pk_va, "_sc", sites_va, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_va)
        ev_o3, sr_o3 = evaluate_candidate_referrals(pk_oo, "_sc", sites_tr, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_oo)

        v1_h += sum(r["matches"] for r in ev_v1); v1_o += sum(r["opportunities"] for r in ev_v1)
        v1_maes.extend([r["mae_m"] for r in ev_v1 if np.isfinite(r["mae_m"])])
        v3_g += sum(r["matches"] for r in ev_v3 if r["selector"] == "greedy")
        v3_e += sum(r["matches"] for r in ev_v3 if r["selector"] == "exact")
        fg = sum(r["matches"] for r in ev_o3 if r["selector"] == "greedy")
        fe = sum(r["matches"] for r in ev_o3 if r["selector"] == "exact")
        fo = sum(r["opportunities"] for r in ev_o3 if r["selector"] == "greedy")
        o3_g += fg; o3_e += fe; o3_o += fo
        oof_rates.append(fg / max(1, fo))
        o3_maes.extend([r["mae_m"] for r in ev_o3 if r["selector"] == "greedy" and np.isfinite(r["mae_m"])])
        for r in sr_o3:
            if r["selector"] == "greedy":
                sid = int(r["site_id"])
                oof_site_h[sid] += int(r["matched"]); oof_site_o[sid] += 1

    return dict(
        arm=spec["name"],
        base=spec["base"],
        pool=spec["pool"],
        rcent=spec["rcent"],
        shift_mode=spec["shift_mode"],
        rule=spec["rule"],
        uses_ssl=0,
        val_k1_hits=v1_h,
        val_k1_opps=v1_o,
        val_k1_mae_m=round(float(np.mean(v1_maes)), 4) if v1_maes else np.nan,
        val_k3_greedy=v3_g,
        val_k3_exact=v3_e,
        oof_k3_greedy=o3_g,
        oof_k3_exact=o3_e,
        oof_k3_opps=o3_o,
        oof_k3_rate=round(o3_g / max(1, o3_o), 6),
        oof_fold_seed_std=round(float(np.std(oof_rates)), 5),
        oof_k3_mae_m=round(float(np.mean(o3_maes)), 4) if o3_maes else np.nan,
        oof_per_site=";".join(f"{s}:{oof_site_h[s]}/{oof_site_o[s]}" for s in range(1, 10) if oof_site_o[s] > 0),
        ms_per_run=round(float(np.mean(t_inf_all)) * 1000.0, 2),
        description=spec["desc"],
    )


def _worker_prep_test_slot(args: tuple) -> dict:
    """Strictly OUTER-TRAIN fit -> held-out TEST predictions & pre-enriched candidate bundles for ONE Phase K replay."""
    fold, base_seed, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    sites = pd.DataFrame(sites_records)
    phys_indexed = pd.read_pickle(DEFAULT_PCMC_PRIVATE / "window_physics_features.pkl").set_index("window_id")
    tr_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{base_seed}_train_oof.pkl").reset_index(drop=True)
    oo, _, te = load_pcmc_window_splits(fold, base_seed)
    tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    sites_tr = sites.loc[sites["id"].isin(tr_sids)].copy()

    # Fit ens9 & perm5 models strictly on OUTER TRAIN (never sees test!)
    p_te_ens9_mat = np.zeros((len(te), 9), dtype=float)
    for k in range(9):
        m = fit_rf18_configurable(tr_full, base_seed + 100 * k, ROBUST18_COLS_ORDERED, n_estimators=128, max_features="sqrt", n_jobs=2)
        p_te_ens9_mat[:, k] = m.predict_proba(te[ROBUST18_COLS_ORDERED])[:, 1]
    p_te_ens9 = np.mean(p_te_ens9_mat, axis=1)

    col_orders = generate_column_permutations(ROBUST18_COLS_ORDERED, n_perms=10, seed=2026)
    perm5_cols = [col_orders[k] for k in ("ordered_by_stat", "interleaved_by_ch", "reversed_by_stat", "perm_01", "perm_02")]
    p_te_perm5_mat = np.zeros((len(te), len(perm5_cols)), dtype=float)
    for j, fcols in enumerate(perm5_cols):
        m = fit_rf18_configurable(tr_full, base_seed, fcols, n_estimators=128, max_features="sqrt", n_jobs=2)
        p_te_perm5_mat[:, j] = m.predict_proba(te[fcols])[:, 1]
    p_te_perm5 = np.mean(p_te_perm5_mat, axis=1)

    # Compute unlabeled sym shift from outer OOF if needed
    p_oo_ens9 = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_oof_stab.pkl")["p_ens9_mean"].to_numpy(float)
    p_oo_perm5 = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_dev_perm5.pkl")["p_perm5_mean"].to_numpy(float)

    oo_j = oo.join(phys_indexed, on="window_id")
    te_j = te.join(phys_indexed, on="window_id")
    spd_models = fit_speed_baseline_models(oo_j, ["phys_mad_no2", "phys_rms_bogie"])
    ulag_ens9 = estimate_unlabeled_atob_btoa_lag(oo, p_oo_ens9, sites_tr)

    out_bundle = {
        "fold": fold,
        "seed": base_seed,
        "te_j": te_j,
        "oo_j": oo_j,
        "sites_tr": sites_tr,
        "spd_models": spd_models,
        "sym_dx_ens9": float(ulag_ens9.get("symmetric_half_shift_m", 0.0)),
        "probs": {
            "ref50": (oo["p_rf18_softambig_oof"].to_numpy(float), te["p_rf18_softambig"].to_numpy(float)),
            "ens9": (p_oo_ens9, p_te_ens9),
            "perm5": (p_oo_perm5, p_te_perm5),
        },
        "te_scaff": build_support_scaffold(te_j, sites, step_m=0.5),
    }
    p_out = DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_test_locked_bundle.pkl"
    pd.to_pickle(out_bundle, p_out)
    return {"fold": fold, "seed": base_seed}


def run_dev() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    sites_records = sites.to_dict(orient="records")

    slots = list(product(FOLDS, SEEDS))
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 8)) as ex:
        list(ex.map(_worker_prep_dev_slot, slots))

    specs = _build_ladder_specs()
    with ProcessPoolExecutor(max_workers=min(len(specs), os.cpu_count() or 8)) as ex:
        dev_rows = list(ex.map(_worker_eval_dev_arm, [(sp, sites_records) for sp in specs]))

    j_df = pd.DataFrame(dev_rows)
    eligible = j_df.loc[
        (j_df["uses_ssl"] == 0)
        & (j_df["val_k1_hits"] >= 21)
        & (j_df["val_k3_greedy"] == 27)
        & (j_df["oof_fold_seed_std"] <= 0.046)
    ].sort_values(
        by=["oof_k3_greedy", "val_k1_hits", "val_k3_exact", "oof_k3_mae_m"],
        ascending=[False, False, False, True],
        kind="mergesort",
    )
    winner_name = str(eligible.iloc[0]["arm"])
    j_df["selected_frozen"] = (j_df["arm"] == winner_name).astype(int)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_j_dev_ladder.csv", j_df)

    winner_spec = [s for s in specs if s["name"] == winner_name][0]
    frozen_cfg = {
        "campaign": "Physics-Calibrated Multi-Scale Consensus (PCMC)",
        "frozen_model_name": winner_name,
        "selection_rule": "uses_ssl==0 & val_k1_hits>=21 & val_k3_greedy==27 & oof_fold_seed_std<=0.046 -> max(oof_k3_greedy, val_k1_hits, val_k3_exact, -oof_k3_mae_m)",
        "winner_spec": winner_spec,
        "dev_metrics": eligible.iloc[0].to_dict(),
        "reference_freeze_sha256": sha256_file(PCMC_CONFIGS_DIR / "pcmc_reference_freeze.json"),
        "dev_elapsed_seconds": stop_timer(t0),
    }
    write_json_lf(PCMC_CONFIGS_DIR / "pcmc_frozen_model.json", frozen_cfg)
    print(f"Phase J DEV ladder completed in {stop_timer(t0):.2f}s | Locked Winner: {winner_name}")
    print(j_df[["arm", "val_k1_hits", "val_k1_mae_m", "val_k3_greedy", "val_k3_exact", "oof_k3_greedy", "oof_k3_mae_m", "oof_fold_seed_std", "selected_frozen"]].to_string(index=False))


def _worker_replay_arm(args: tuple) -> dict:
    spec, frozen_name, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    sites = pd.DataFrame(sites_records)
    slots = list(product(FOLDS, SEEDS))

    # Build held-out candidate tables per (fold, seed) strictly from outer_train parameters
    cand_by_fs: dict[tuple[int, int], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]] = {}
    inf_ts = []
    for fold, base_seed in slots:
        b = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_test_locked_bundle.pkl")
        p_oo, p_te = b["probs"][spec["base"]]
        oo_j = b["oo_j"]
        te_j = b["te_j"]
        if spec["shift_mode"] == "unlabeled_sym":
            oo_j = apply_directional_chainage_shift(oo_j, dx_const_m=b["sym_dx_ens9"])
            te_j = apply_directional_chainage_shift(te_j, dx_const_m=b["sym_dx_ens9"])

        t_inf0 = time.perf_counter()
        scaff_oo = build_support_scaffold(oo_j, b["sites_tr"], step_m=0.5)
        scaff_te = build_support_scaffold(te_j, sites, step_m=0.5) if spec["shift_mode"] != "none" else b["te_scaff"]
        sc_norm = fit_scale_calibration_params(oo_j, p_oo, b["sites_tr"])

        pk_oo = attach_support_scaffold(
            build_multiscale_peak_table(oo_j, p_oo, b["sites_tr"], anchor_mode=spec["pool"], refine_centroid_m=float(spec["rcent"]), scale_norm_params=sc_norm),
            scaff_oo,
        )
        pk_te = attach_support_scaffold(
            build_multiscale_peak_table(te_j, p_te, sites, anchor_mode=spec["pool"], refine_centroid_m=float(spec["rcent"]), scale_norm_params=sc_norm),
            scaff_te,
        )
        pk_oo = enrich_candidates_with_physics(pk_oo, oo_j, speed_models=b["spd_models"])
        pk_te = enrich_candidates_with_physics(pk_te, te_j, speed_models=b["spd_models"])
        bounds = fit_quantile_feature_bounds(pk_oo, BOUND_COLS)
        pk_te["_sc"] = _score_pcmc_rule(pk_te, bounds, spec["rule"])
        inf_ts.append((time.perf_counter() - t_inf0) / max(1, len(te_j["run_id"].unique())))
        cand_by_fs[(fold, base_seed)] = (pk_te, scaff_te, te_j, bounds, p_te)

    replay_rows = []
    primary_site_records = []

    for wk_label, budget, tol in (
        ("primary_1pass_k3_t5", 3, 5.0),
        ("secondary_1pass_k3_t10", 3, 10.0),
        ("secondary_1pass_k3_t15", 3, 15.0),
        ("secondary_1pass_k1_t5", 1, 5.0),
        ("secondary_1pass_k5_t5", 5, 5.0),
    ):
        hg = he = op = 0
        own_errs = []
        s_hits = {i: 0 for i in range(1, 10)}
        s_opps = {i: 0 for i in range(1, 10)}
        for fold, base_seed in slots:
            pk_te, scaff_te, te_j, _, _ = cand_by_fs[(fold, base_seed)]
            ev, sr = evaluate_candidate_referrals(
                pk_te, "_sc", sites, budget=budget, tolerance_m=tol, min_spacing_m=20.0,
                selectors=("greedy", "exact"), support_scaffold=scaff_te,
            )
            hg += sum(r["matches"] for r in ev if r["selector"] == "greedy")
            he += sum(r["matches"] for r in ev if r["selector"] == "exact")
            op += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
            for r in ev:
                if r["selector"] == "greedy" and np.isfinite(r["mae_m"]):
                    own_errs.append(r["mae_m"])
            meta_r = te_j[["run_id", "target_speed_kmh", "direction"]].drop_duplicates("run_id").set_index("run_id")
            for r in sr:
                if r["selector"] == "greedy":
                    sid = int(r["site_id"])
                    s_hits[sid] += int(r["matched"]); s_opps[sid] += 1
                    if wk_label == "primary_1pass_k3_t5":
                        primary_site_records.append({
                            "arm": spec["name"],
                            "fold": fold,
                            "seed": base_seed,
                            "run_id": r["run_id"],
                            "site_id": sid,
                            "matched": int(r["matched"]),
                            "error_m": r["error_m"],
                            "speed": float(meta_r.loc[r["run_id"], "target_speed_kmh"]),
                            "direction": str(meta_r.loc[r["run_id"], "direction"]),
                        })
        replay_rows.append(
            dict(
                arm=spec["name"],
                is_frozen_winner=int(spec["name"] == frozen_name),
                workload=wk_label,
                passes=1,
                budget=budget,
                tolerance_m=tol,
                greedy_hits=hg,
                exact_hits=he,
                opportunities=op,
                greedy_rate=round(hg / max(1, op), 6),
                own_matched_mae_m=round(float(np.mean(own_errs)), 4) if own_errs else np.nan,
                per_site_greedy=";".join(f"{i}:{s_hits[i]}/{s_opps[i]}" for i in range(1, 10)),
                ms_per_run=round(float(np.mean(inf_ts)) * 1000.0, 3),
            )
        )

    # 2-pass & 3-pass consensus strictly matching evaluated rules on intersected maps
    for npass in (2, 3):
        hg = he = op = 0
        for fold, base_seed in slots:
            pk_te, _, te_j, bounds, p_te = cand_by_fs[(fold, base_seed)]
            # Average multi-run raw peak maps identically inside support intersection, then attach physics on merged candidates
            from railvivid.repeated import segment_table
            base_segs = segment_table(te_j.assign(probability=p_te), sites, 5.0, 6.0, 18.0, origin_m=0.0)
            run_ids = sorted(base_segs.run_id.unique())
            for grp in combinations(run_ids, npass):
                m = te_j["run_id"].isin(grp).to_numpy()
                cmap = build_continuous_map(te_j.loc[m], p_te[m], sites, kernel="box", radius_m=10.0, step_m=0.5)
                cmap = cmap.assign(pos_key=cmap["chainage_m"].round(3))
                piv = cmap.groupby("pos_key").filter(lambda g: len(g) == npass)
                if len(piv) == 0:
                    continue
                agg = piv.groupby("pos_key", as_index=False).agg(
                    chainage_m=("chainage_m", "mean"),
                    probability=("probability", "mean"),
                    support_min_m=("support_min_m", "max"),
                    support_max_m=("support_max_m", "min"),
                ).assign(run_id="+".join(grp))
                from pcmc.core import build_support_scaffold_from_map
                sc_mp = build_support_scaffold_from_map(agg)
                pks_mp = attach_support_scaffold(
                    extract_continuous_peaks(agg, mode="local_max", min_peak_dist_m=3.0, step_m=0.5, refine_centroid_m=float(spec["rcent"])),
                    sc_mp,
                )
                # Interpolate candidate scores cleanly from averaged single-run peak tables near each merged peak!
                sub_c = pk_te.loc[pk_te["run_id"].isin(grp)]
                scores_mp = []
                for rx in pks_mp["chainage_m"].to_numpy(float):
                    near = sub_c.loc[(sub_c["chainage_m"] - rx).abs() <= 5.0]
                    scores_mp.append(float(near["_sc"].mean()) if len(near) else float(pks_mp.loc[pks_mp["chainage_m"] == rx, "probability"].iloc[0]))
                pks_mp["_sc"] = scores_mp
                ev, _ = evaluate_candidate_referrals(pks_mp, "_sc", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy", "exact"), support_scaffold=sc_mp)
                hg += sum(r["matches"] for r in ev if r["selector"] == "greedy")
                he += sum(r["matches"] for r in ev if r["selector"] == "exact")
                op += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
        replay_rows.append(
            dict(
                arm=spec["name"],
                is_frozen_winner=int(spec["name"] == frozen_name),
                workload=f"multipass_{npass}passes_k3_t5",
                passes=npass,
                budget=3,
                tolerance_m=5.0,
                greedy_hits=hg,
                exact_hits=he,
                opportunities=op,
                greedy_rate=round(hg / max(1, op), 6),
                own_matched_mae_m=np.nan,
                per_site_greedy="multipass",
                ms_per_run=round(float(np.mean(inf_ts)) * 1000.0, 3),
            )
        )

    # Perturbations (shift + origin) strictly at primary workload
    pert_rows = []
    for pname, dshift, orig_m in (
        ("unperturbed", 0.0, 0.0),
        ("shift_-2.5m", -2.5, 0.0),
        ("shift_+2.5m", +2.5, 0.0),
        ("shift_-1.0m", -1.0, 0.0),
        ("shift_+1.0m", +1.0, 0.0),
    ):
        ph = pe = po = 0
        for fold, base_seed in slots:
            pk_te, scaff_te, _, _, _ = cand_by_fs[(fold, base_seed)]
            pk_p = pk_te.copy()
            pk_p["chainage_m"] = np.clip(pk_p["chainage_m"].to_numpy(float) + dshift, pk_p["comp_min_m"].to_numpy(float) + 0.05, pk_p["comp_max_m"].to_numpy(float) - 0.05)
            pk_p = pk_p.assign(_pr=pk_p["chainage_m"].round(6)).sort_values(["run_id", "_pr", "_sc"], ascending=[True, True, False]).drop_duplicates(["run_id", "_pr"], keep="first").drop(columns=["_pr"]).sort_values(["run_id", "chainage_m"]).reset_index(drop=True)
            ev, _ = evaluate_candidate_referrals(pk_p, "_sc", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy", "exact"), support_scaffold=scaff_te)
            ph += sum(r["matches"] for r in ev if r["selector"] == "greedy")
            pe += sum(r["matches"] for r in ev if r["selector"] == "exact")
            po += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
        pert_rows.append(dict(arm=spec["name"], perturbation=pname, greedy_hits=ph, exact_hits=pe, opportunities=po, greedy_rate=round(ph / max(1, po), 6)))

    return {
        "arm": spec["name"],
        "replay_rows": replay_rows,
        "site_records": primary_site_records,
        "pert_rows": pert_rows,
    }


def run_test_locked() -> None:
    t0 = start_timer()
    cfg_path = PCMC_CONFIGS_DIR / "pcmc_frozen_model.json"
    if not cfg_path.exists():
        raise FileNotFoundError("Must run --part dev first to freeze configs/pcmc_frozen_model.json!")
    frozen_cfg = read_json(cfg_path)
    frozen_name = str(frozen_cfg["frozen_model_name"])
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    sites_records = sites.to_dict(orient="records")
    slots = list(product(FOLDS, SEEDS))

    print(f"Phase K: ONE LOCKED retrospective test replay for frozen winner [{frozen_name}]...", flush=True)
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 8)) as ex:
        list(ex.map(_worker_prep_test_slot, [(f, s, sites_records) for f, s in slots]))

    specs = _build_ladder_specs()
    # Evaluate ALL ladder arms cleanly alongside frozen winner in parallel across cores
    with ProcessPoolExecutor(max_workers=min(len(specs), os.cpu_count() or 8)) as ex:
        arm_results = list(ex.map(_worker_replay_arm, [(sp, frozen_name, sites_records) for sp in specs]))

    # Compute common-matched MAE paired against PCMC-0_ref50 on shared primary_1pass_k3_t5 matched opportunities!
    site_recs_all = [r for res in arm_results for r in res["site_records"]]
    srec_df = pd.DataFrame(site_recs_all)
    ref_df = srec_df.loc[srec_df["arm"] == "PCMC-0_ref50", ["fold", "seed", "run_id", "site_id", "matched", "error_m"]].rename(
        columns={"matched": "ref_matched", "error_m": "ref_error_m"}
    )
    common_mae_map: dict[str, tuple[float, float, int]] = {}
    for arm_name, sub_a in srec_df.groupby("arm", sort=False):
        j = sub_a.merge(ref_df, on=["fold", "seed", "run_id", "site_id"], how="inner")
        both = j.loc[(j["matched"] == 1) & (j["ref_matched"] == 1)]
        common_mae_map[str(arm_name)] = (
            round(float(both["error_m"].mean()), 4) if len(both) else np.nan,
            round(float(both["ref_error_m"].mean()), 4) if len(both) else np.nan,
            int(len(both)),
        )

    replay_rows = []
    for res in arm_results:
        for rr in res["replay_rows"]:
            if rr["workload"] == "primary_1pass_k3_t5":
                cm, ref_cm, n_cm = common_mae_map[rr["arm"]]
                rr["common_matched_mae_m"] = cm
                rr["ref50_common_mae_m"] = ref_cm
                rr["common_matched_n"] = n_cm
            else:
                rr["common_matched_mae_m"] = np.nan
                rr["ref50_common_mae_m"] = np.nan
                rr["common_matched_n"] = np.nan
            replay_rows.append(rr)
    replay_df = pd.DataFrame(replay_rows)
    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_replay.csv", replay_df)

    # Site-level, LOSO, and Strata tables
    by_site_rows = []
    loso_rows = []
    strata_rows = []
    for arm_name, sub_a in srec_df.groupby("arm", sort=False):
        tot_h = int(sub_a["matched"].sum())
        tot_o = int(len(sub_a))
        for sid in range(1, 10):
            ss = sub_a.loc[sub_a["site_id"] == sid]
            sh = int(ss["matched"].sum()); so = int(len(ss))
            by_site_rows.append(dict(arm=arm_name, site_id=sid, greedy_hits=sh, opportunities=so, rate=round(sh / max(1, so), 6)))
            loso_rows.append(dict(arm=arm_name, omitted_site=sid, remaining_hits=tot_h - sh, remaining_opps=tot_o - so, remaining_rate=round((tot_h - sh) / max(1, tot_o - so), 6)))
        for st_type, col_st in (("speed", "speed"), ("direction", "direction"), ("fold", "fold"), ("seed", "seed")):
            for sv, g in sub_a.groupby(col_st, sort=True):
                strata_rows.append(dict(arm=arm_name, stratum_type=st_type, stratum_val=str(sv), greedy_hits=int(g["matched"].sum()), opportunities=int(len(g)), rate=round(float(g["matched"].mean()), 6)))

    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_by_site.csv", pd.DataFrame(by_site_rows))
    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_loso.csv", pd.DataFrame(loso_rows))
    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_strata.csv", pd.DataFrame(strata_rows))
    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_perturbations.csv", pd.DataFrame([r for res in arm_results for r in res["pert_rows"]]))

    # Compute held-out TEST 3-tier NONDEPLOYABLE oracle bounds cleanly ONCE here in Phase K!
    winner_spec = frozen_cfg["winner_spec"]
    ora_rows = []
    for pool_tag in ("box10", "box5", "union_5_10", "union_3_5_10"):
        for base_tag in ("ref50", winner_spec["base"]):
            av_t = fe_t = op_t = ach_t = 0
            for fold, base_seed in slots:
                b = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_test_locked_bundle.pkl")
                p_oo, p_te = b["probs"][base_tag]
                pk_te = attach_support_scaffold(
                    build_multiscale_peak_table(b["te_j"], p_te, sites, anchor_mode=pool_tag, refine_centroid_m=2.5),
                    b["te_scaff"],
                )
                ora = compute_exact_oracle_headroom(pk_te, sites, b["te_scaff"], budget=3, tolerance_m=5.0, min_spacing_m=20.0)
                av_t += ora["candidate_availability_hits"]; fe_t += ora["feasible_budget_hits"]; op_t += ora["opportunities"]
                # Operational hits under probability peak height for comparison
                ev, _ = evaluate_candidate_referrals(pk_te, "probability", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy",), support_scaffold=b["te_scaff"])
                ach_t += sum(r["matches"] for r in ev)
            ora_rows.append(
                dict(
                    split="heldout_test",
                    base=base_tag,
                    pool=pool_tag,
                    opportunities=op_t,
                    tier1_availability_NONDEPLOYABLE=av_t,
                    tier2_feasible_k3_exact_NONDEPLOYABLE=fe_t,
                    tier3_operational_raw_peak=ach_t,
                )
            )
    write_csv_lf(PCMC_EVIDENCE_DIR / "frozen_pcmc_oracle_bounds.csv", pd.DataFrame(ora_rows))

    telem = {
        "test_exposure_count": 1,
        "frozen_model_name": frozen_name,
        "pcmc_frozen_model_sha256": sha256_file(cfg_path),
        "elapsed_seconds": stop_timer(t0),
        "peak_rss_mib": _get_peak_rss_mib(),
        "gpu_telemetry": query_gpu_telemetry(),
    }
    write_json_lf(PCMC_EVIDENCE_DIR / "phase_k_replay_telemetry.json", telem)
    print(f"Phase K single locked replay done in {stop_timer(t0):.2f}s | Peak RSS {telem['peak_rss_mib']} MiB")
    prim = replay_df.loc[replay_df["workload"] == "primary_1pass_k3_t5", ["arm", "greedy_hits", "exact_hits", "opportunities", "own_matched_mae_m", "common_matched_mae_m", "ref50_common_mae_m", "common_matched_n"]]
    print(prim.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "test"), required=True)
    args = parser.parse_args()
    if args.part == "dev":
        run_dev()
    else:
        run_test_locked()


if __name__ == "__main__":
    main()
