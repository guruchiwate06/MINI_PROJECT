"""PCMC Phase A: Reproduce CPRR-0_ref50 & CPRR-1_c25, reconcile full-grid vs peak-scaffold exact selection,
and resolve train_inner_oof 274/585 vs 276/585 differences."""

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
    DEFAULT_CPRR_PRIVATE,
    DEFAULT_WAVEFORMS,
    FOLDS,
    PCMC_CONFIGS_DIR,
    PCMC_EVIDENCE_DIR,
    ROBUST18_COLS_ORDERED,
    SEEDS,
    build_continuous_map,
    eval_multipass_grid_or_peaks,
    evaluate_score_table_modes,
    extract_continuous_peaks,
    load_pcmc_window_splits,
    query_gpu_telemetry,
    read_json,
    start_timer,
    stop_timer,
    verify_and_freeze_lineage,
    write_csv_lf,
    write_json_lf,
)
from run_track_ot_v2 import configure


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    lineage = verify_and_freeze_lineage(DEFAULT_ARTIFACTS, DEFAULT_WAVEFORMS, check_waveforms=True)

    cprr_ref_50_json = read_json(
        REPO_ROOT / "research" / "continuous_physics_referral_ranking" / "configs" / "cprr_reference_50.json"
    )
    assert cprr_ref_50_json["lineage"] == lineage, "PCMC lineage mismatch with frozen CPRR_REFERENCE_50!"

    rows = []
    acc: dict[tuple[str, str], dict] = {}

    def _init(key: tuple[str, str]) -> dict:
        if key not in acc:
            acc[key] = {
                "fg_g": 0, "fg_e": 0, "fg_o": 0, "fg_maes": [],
                "pk_ns_g": 0, "pk_ns_e": 0, "pk_ns_o": 0,
                "pk_sc_g": 0, "pk_sc_e": 0, "pk_sc_o": 0, "pk_sc_maes": [],
                "n_peaks": 0,
            }
        return acc[key]

    cand_dir = DEFAULT_CPRR_PRIVATE / "candidates"
    peak_coord_max_diff = 0.0
    test_2p_c0 = [0, 0, 0]
    test_2p_c25 = [0, 0, 0]

    for fold, seed in product(FOLDS, SEEDS):
        oo, va, te = load_pcmc_window_splits(fold, seed)
        assert all(c in oo.columns for c in ROBUST18_COLS_ORDERED)

        tr_pos = oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).unique().tolist()
        va_pos = va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).unique().tolist()
        sites_tr = sites.loc[sites["id"].isin(tr_pos)].copy()
        sites_va = sites.loc[sites["id"].isin(va_pos)].copy()

        for p_short, exp_sids in (("oof", set(tr_pos)), ("val", set(va_pos))):
            c_pkl = pd.read_pickle(cand_dir / f"f{fold}_s{seed}_{p_short}_box10_local_max.pkl")
            sids_pkl = set(c_pkl.loc[c_pkl["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int).tolist())
            assert sids_pkl == exp_sids, f"Site scope mismatch in {fold}/{seed}/{p_short}: {sids_pkl} vs {exp_sids}"

        for arm_name, rcent in (("CPRR-0_ref50", 0.0), ("CPRR-1_c25", 2.5)):
            for bdg, scope_name, eval_sites in (
                (1, "outer_val_k1", sites_va),
                (3, "outer_val_k3", sites_va),
            ):
                res = evaluate_score_table_modes(
                    va, va["p_rf18_softambig"].to_numpy(), eval_sites,
                    radius_m=10.0, refine_centroid_m=rcent, budget=bdg, tolerance_m=5.0, min_spacing_m=20.0,
                )
                d = _init((arm_name, scope_name))
                d["fg_g"] += res["full_grid_greedy"]; d["fg_e"] += res["full_grid_exact"]; d["fg_o"] += res["full_grid_opps"]
                d["fg_maes"].extend(res["full_grid_maes_greedy"])
                d["pk_ns_g"] += res["peak_noscaff_greedy"]; d["pk_ns_e"] += res["peak_noscaff_exact"]; d["pk_ns_o"] += res["peak_noscaff_opps"]
                d["pk_sc_g"] += res["peak_scaff_greedy"]; d["pk_sc_e"] += res["peak_scaff_exact"]; d["pk_sc_o"] += res["peak_scaff_opps"]
                d["pk_sc_maes"].extend(res["peak_scaff_maes_greedy"])
                d["n_peaks"] += res["n_peaks"]

            for bdg, scope_name, eval_sites in (
                (3, "train_inner_oof_k3_sites_tr", sites_tr),
                (3, "train_inner_oof_k3_all_sites", sites),
                (5, "train_inner_oof_k5_sites_tr", sites_tr),
                (5, "train_inner_oof_k5_all_sites", sites),
            ):
                res = evaluate_score_table_modes(
                    oo, oo["p_rf18_softambig_oof"].to_numpy(), eval_sites,
                    radius_m=10.0, refine_centroid_m=rcent, budget=bdg, tolerance_m=5.0, min_spacing_m=20.0,
                )
                d = _init((arm_name, scope_name))
                d["fg_g"] += res["full_grid_greedy"]; d["fg_e"] += res["full_grid_exact"]; d["fg_o"] += res["full_grid_opps"]
                d["fg_maes"].extend(res["full_grid_maes_greedy"])
                d["pk_ns_g"] += res["peak_noscaff_greedy"]; d["pk_ns_e"] += res["peak_noscaff_exact"]; d["pk_ns_o"] += res["peak_noscaff_opps"]
                d["pk_sc_g"] += res["peak_scaff_greedy"]; d["pk_sc_e"] += res["peak_scaff_exact"]; d["pk_sc_o"] += res["peak_scaff_opps"]
                d["pk_sc_maes"].extend(res["peak_scaff_maes_greedy"])
                d["n_peaks"] += res["n_peaks"]

            for bdg, tol, scope_name in (
                (3, 5.0, "test_primary_1pass_k3_t5"),
                (1, 5.0, "test_1pass_k1_t5"),
                (5, 5.0, "test_1pass_k5_t5"),
                (3, 10.0, "test_1pass_k3_t10"),
                (3, 15.0, "test_1pass_k3_t15"),
            ):
                res = evaluate_score_table_modes(
                    te, te["p_rf18_softambig"].to_numpy(), sites,
                    radius_m=10.0, refine_centroid_m=rcent, budget=bdg, tolerance_m=tol, min_spacing_m=20.0,
                )
                d = _init((arm_name, scope_name))
                d["fg_g"] += res["full_grid_greedy"]; d["fg_e"] += res["full_grid_exact"]; d["fg_o"] += res["full_grid_opps"]
                d["fg_maes"].extend(res["full_grid_maes_greedy"])
                d["pk_ns_g"] += res["peak_noscaff_greedy"]; d["pk_ns_e"] += res["peak_noscaff_exact"]; d["pk_ns_o"] += res["peak_noscaff_opps"]
                d["pk_sc_g"] += res["peak_scaff_greedy"]; d["pk_sc_e"] += res["peak_scaff_exact"]; d["pk_sc_o"] += res["peak_scaff_opps"]
                d["pk_sc_maes"].extend(res["peak_scaff_maes_greedy"])
                d["n_peaks"] += res["n_peaks"]

        g0, e0, o0 = eval_multipass_grid_or_peaks(te, te["p_rf18_softambig"].to_numpy(), sites, passes=2, refine_centroid_m=0.0, use_peak_pool=True)
        g25, e25, o25 = eval_multipass_grid_or_peaks(te, te["p_rf18_softambig"].to_numpy(), sites, passes=2, refine_centroid_m=2.5, use_peak_pool=True)
        test_2p_c0[0] += g0; test_2p_c0[1] += e0; test_2p_c0[2] += o0
        test_2p_c25[0] += g25; test_2p_c25[1] += e25; test_2p_c25[2] += o25

        te_pkl_c25 = pd.read_pickle(cand_dir / f"f{fold}_s{seed}_test_box10_local_max_c25.pkl")
        cmap = build_continuous_map(te, te["p_rf18_softambig"].to_numpy(), sites, kernel="box", radius_m=10.0, step_m=0.5)
        fresh_c25 = extract_continuous_peaks(cmap, mode="local_max", min_peak_dist_m=3.0, step_m=0.5, refine_centroid_m=2.5)
        assert len(fresh_c25) == len(te_pkl_c25), f"Peak count mismatch: {len(fresh_c25)} vs {len(te_pkl_c25)}"
        peak_coord_max_diff = max(
            peak_coord_max_diff,
            float(np.max(np.abs(fresh_c25["chainage_m"].to_numpy() - te_pkl_c25["chainage_m"].to_numpy()))),
        )

    for (arm_name, scope_name), d in sorted(acc.items()):
        rows.append(
            dict(
                arm=arm_name,
                scope=scope_name,
                full_grid_greedy=d["fg_g"],
                full_grid_exact=d["fg_e"],
                full_grid_opps=d["fg_o"],
                full_grid_mae_m=round(float(np.mean(d["fg_maes"])), 4) if d["fg_maes"] else np.nan,
                peak_noscaff_greedy=d["pk_ns_g"],
                peak_noscaff_exact=d["pk_ns_e"],
                peak_noscaff_opps=d["pk_ns_o"],
                peak_scaff_greedy=d["pk_sc_g"],
                peak_scaff_exact=d["pk_sc_e"],
                peak_scaff_opps=d["pk_sc_o"],
                peak_scaff_mae_m=round(float(np.mean(d["pk_sc_maes"])), 4) if d["pk_sc_maes"] else np.nan,
                total_peaks=d["n_peaks"],
            )
        )

    rep_df = pd.DataFrame(rows)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_a_reproduction.csv", rep_df)

    r0_test = rep_df.loc[(rep_df["arm"] == "CPRR-0_ref50") & (rep_df["scope"] == "test_primary_1pass_k3_t5")].iloc[0]
    r1_test = rep_df.loc[(rep_df["arm"] == "CPRR-1_c25") & (rep_df["scope"] == "test_primary_1pass_k3_t5")].iloc[0]
    r0_oof_tr = rep_df.loc[(rep_df["arm"] == "CPRR-0_ref50") & (rep_df["scope"] == "train_inner_oof_k3_sites_tr")].iloc[0]
    r0_oof_all = rep_df.loc[(rep_df["arm"] == "CPRR-0_ref50") & (rep_df["scope"] == "train_inner_oof_k3_all_sites")].iloc[0]
    assert int(r0_test["peak_scaff_greedy"]) == 50 and int(r0_test["peak_scaff_exact"]) == 50
    assert int(r1_test["peak_scaff_greedy"]) == 50 and int(r1_test["peak_scaff_exact"]) == 50

    # Also verify exact CPRR-1_c25 det_soft_box10 lookup value from cached candidate tables
    from pcmc.core import attach_support_scaffold, build_support_scaffold
    from cprr.ranking import evaluate_candidate_referrals
    c25_det_hits = c25_det_opps = 0
    c25_det_maes = []
    for fold, seed in product(FOLDS, SEEDS):
        _, _, te = load_pcmc_window_splits(fold, seed)
        scaff = build_support_scaffold(te, sites, step_m=0.5)
        tc_c25 = attach_support_scaffold(pd.read_pickle(cand_dir / f"f{fold}_s{seed}_test_box10_local_max_c25.pkl"), scaff)
        ev, _ = evaluate_candidate_referrals(tc_c25, "det_soft_box10", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy",), support_scaffold=scaff)
        c25_det_hits += sum(r["matches"] for r in ev)
        c25_det_opps += sum(r["opportunities"] for r in ev)
        c25_det_maes.extend([r["mae_m"] for r in ev if np.isfinite(r["mae_m"])])
    assert c25_det_hits == 50 and abs(float(np.mean(c25_det_maes)) - 2.4511) < 1e-3, f"Unexpected det_soft_box10 MAE: {np.mean(c25_det_maes)}"

    freeze_cfg = {
        "freeze_id": "PCMC_REFERENCE_FREEZE",
        "parent_commit": "769d57594e555cac303e57a99b82e06346dc332d",
        "lineage": lineage,
        "robust18_cols_ordered": ROBUST18_COLS_ORDERED,
        "folds": list(FOLDS),
        "seeds": list(SEEDS),
        "rf_params": {
            "n_estimators": 128,
            "min_samples_leaf": 4,
            "max_depth": 12,
            "class_weight": "balanced_subsample",
            "max_features": "sqrt",
            "soft_ambiguity_band_m": [6.0, 10.0],
            "soft_ambiguity_weight": 0.5,
        },
        "spatial_params": {
            "local_raw_weight": 0.5,
            "kernel": "box",
            "radius_m": 10.0,
            "step_m": 0.5,
            "min_spacing_m": 20.0,
            "tolerance_m": 5.0,
            "budget": 3,
        },
        "reconciled_references": {
            "cprr0_test_peak_scaff": f"{int(r0_test['peak_scaff_greedy'])}/{int(r0_test['peak_scaff_opps'])} (exact {int(r0_test['peak_scaff_exact'])}, MAE {float(r0_test['peak_scaff_mae_m']):.4f} m)",
            "cprr0_test_full_grid": f"{int(r0_test['full_grid_greedy'])}/{int(r0_test['full_grid_opps'])} (exact {int(r0_test['full_grid_exact'])})",
            "cprr1_test_peak_scaff": f"{int(r1_test['peak_scaff_greedy'])}/{int(r1_test['peak_scaff_opps'])} (exact {int(r1_test['peak_scaff_exact'])}, peak_prob MAE {float(r1_test['peak_scaff_mae_m']):.4f} m, det_soft_box10_at_centroid MAE {float(np.mean(c25_det_maes)):.4f} m)",
            "cprr0_oof_full_grid_all_sites": f"{int(r0_oof_all['full_grid_greedy'])}/{int(r0_oof_all['full_grid_opps'])} (exact {int(r0_oof_all['full_grid_exact'])})",
            "cprr0_oof_peak_scaff_sites_tr": f"{int(r0_oof_tr['peak_scaff_greedy'])}/{int(r0_oof_tr['peak_scaff_opps'])} (exact {int(r0_oof_tr['peak_scaff_exact'])})",
            "test_2passes_peak_scaff_c0": f"{test_2p_c0[0]}/{test_2p_c0[2]} (exact {test_2p_c0[1]})",
            "test_2passes_peak_scaff_c25": f"{test_2p_c25[0]}/{test_2p_c25[2]} (exact {test_2p_c25[1]})",
            "peak_coord_max_diff_m": peak_coord_max_diff,
        },
        "elapsed_seconds": stop_timer(t0),
        "gpu_telemetry": query_gpu_telemetry(),
    }
    write_json_lf(PCMC_CONFIGS_DIR / "pcmc_reference_freeze.json", freeze_cfg)
    print(rep_df.to_string(index=False))
    print(f"Peak coord max diff vs cached pkl: {peak_coord_max_diff:.6g} m | Elapsed: {stop_timer(t0):.2f}s")


if __name__ == "__main__":
    main()
