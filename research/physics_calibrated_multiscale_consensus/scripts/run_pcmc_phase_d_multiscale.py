"""PCMC Phase D: Multi-Scale Physical Peak Correspondence, Persistence, Consensus & Constrained Oracle Headroom (DEV, Multi-Core)."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "model_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model_training"))

from cprr.ranking import evaluate_candidate_referrals
from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_PCMC_PRIVATE,
    FOLDS,
    PCMC_EVIDENCE_DIR,
    SEEDS,
    attach_support_scaffold,
    build_support_scaffold,
    load_pcmc_window_splits,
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
from run_track_ot_v2 import configure

CONSENSUS_COLS = [
    "s10",
    "s5",
    "s3",
    "ms_mean_3_5_10",
    "ms_median_all5",
    "ms_z_mean_3_5_10",
    "ms_rank_pct_mean_3_5_10",
    "ms_pers_weighted",
    "ms_cons_narrow_preserve",
]


def _worker_phase_d_combo(args: tuple) -> tuple[dict, dict, list[dict]]:
    src_name, src_kind, anchor_mode, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sites = pd.DataFrame(sites_records)

    av_oo = fe_oo = av_va = fe_va = op_oo = op_va = 0
    n_cand_oo = n_cand_va = 0
    pers_pos_vals, pers_neg_vals, drift_pos_vals, split_pos_cnt, pos_total_cnt = [], [], [], 0, 0
    c_acc = {
        col: {"v1_h": 0, "v1_o": 0, "v1_maes": [], "v3_g": 0, "v3_e": 0, "o3_g": 0, "o3_e": 0, "o3_o": 0, "o3_maes": []}
        for col in CONSENSUS_COLS
    }

    for fold, seed in product(FOLDS, SEEDS):
        oo, va, _ = load_pcmc_window_splits(fold, seed)
        tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        va_sids = set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist())
        sites_tr = sites.loc[sites["id"].isin(tr_sids)].copy()
        sites_va = sites.loc[sites["id"].isin(va_sids)].copy()

        if src_kind == "single":
            p_oo = oo["p_rf18_softambig_oof"].to_numpy(float)
            p_va = va["p_rf18_softambig"].to_numpy(float)
            u_oo = u_va = None
        else:
            s_oo_df = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_oof_stab.pkl")
            s_va_df = pd.read_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_va_stab.pkl")
            p_oo = s_oo_df["p_ens9_mean"].to_numpy(float)
            p_va = s_va_df["p_ens9_mean"].to_numpy(float)
            u_oo = s_oo_df["p_ens9_std"].to_numpy(float)
            u_va = s_va_df["p_ens9_std"].to_numpy(float)

        sc_norm = fit_scale_calibration_params(oo, p_oo, sites_tr)
        scaff_oo = build_support_scaffold(oo, sites_tr, step_m=0.5)
        scaff_va = build_support_scaffold(va, sites_va, step_m=0.5)

        pk_oo = attach_support_scaffold(
            build_multiscale_peak_table(
                oo, p_oo, sites_tr, anchor_mode=anchor_mode, refine_centroid_m=2.5, scale_norm_params=sc_norm, uncertainty_scores=u_oo
            ),
            scaff_oo,
        )
        pk_va = attach_support_scaffold(
            build_multiscale_peak_table(
                va, p_va, sites_va, anchor_mode=anchor_mode, refine_centroid_m=2.5, scale_norm_params=sc_norm, uncertainty_scores=u_va
            ),
            scaff_va,
        )

        n_cand_oo += len(pk_oo)
        n_cand_va += len(pk_va)

        if len(pk_oo):
            sx_tr = sites_tr["chainage_m"].to_numpy(float)
            d_near = np.min(np.abs(pk_oo["chainage_m"].to_numpy()[:, None] - sx_tr[None, :]), axis=1)
            is_pos = d_near <= 5.0
            is_neg = d_near > 18.0
            pers_pos_vals.extend(pk_oo.loc[is_pos, "persistence_cnt"].tolist())
            pers_neg_vals.extend(pk_oo.loc[is_neg, "persistence_cnt"].tolist())
            drift_pos_vals.extend(pk_oo.loc[is_pos, "pos_drift_span_m"].tolist())
            split_pos_cnt += int((pk_oo.loc[is_pos, "split_r5_count"] >= 2).sum())
            pos_total_cnt += int(is_pos.sum())

        ora_o = compute_exact_oracle_headroom(pk_oo, sites_tr, scaff_oo, budget=3, tolerance_m=5.0, min_spacing_m=20.0)
        ora_v = compute_exact_oracle_headroom(pk_va, sites_va, scaff_va, budget=3, tolerance_m=5.0, min_spacing_m=20.0)
        av_oo += ora_o["candidate_availability_hits"]; fe_oo += ora_o["feasible_budget_hits"]; op_oo += ora_o["opportunities"]
        av_va += ora_v["candidate_availability_hits"]; fe_va += ora_v["feasible_budget_hits"]; op_va += ora_v["opportunities"]

        if src_kind == "ens9" and anchor_mode in ("box10", "union_5_10", "box5"):
            pk_oo.to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_oof_{anchor_mode}_ens9.pkl")
            pk_va.to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{seed}_va_{anchor_mode}_ens9.pkl")

        for col in CONSENSUS_COLS:
            ev_v1, _ = evaluate_candidate_referrals(pk_va, col, sites_va, budget=1, tolerance_m=5.0, selectors=("greedy",), support_scaffold=scaff_va)
            ev_v3, _ = evaluate_candidate_referrals(pk_va, col, sites_va, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_va)
            ev_o3, _ = evaluate_candidate_referrals(pk_oo, col, sites_tr, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"), support_scaffold=scaff_oo)
            d = c_acc[col]
            d["v1_h"] += sum(r["matches"] for r in ev_v1); d["v1_o"] += sum(r["opportunities"] for r in ev_v1)
            d["v1_maes"].extend([r["mae_m"] for r in ev_v1 if np.isfinite(r["mae_m"])])
            d["v3_g"] += sum(r["matches"] for r in ev_v3 if r["selector"] == "greedy")
            d["v3_e"] += sum(r["matches"] for r in ev_v3 if r["selector"] == "exact")
            d["o3_g"] += sum(r["matches"] for r in ev_o3 if r["selector"] == "greedy")
            d["o3_e"] += sum(r["matches"] for r in ev_o3 if r["selector"] == "exact")
            d["o3_o"] += sum(r["opportunities"] for r in ev_o3 if r["selector"] == "greedy")
            d["o3_maes"].extend([r["mae_m"] for r in ev_o3 if r["selector"] == "greedy" and np.isfinite(r["mae_m"])])

    best_op_oo = max(d["o3_g"] for d in c_acc.values())
    best_op_va = max(d["v3_g"] for d in c_acc.values())
    ora_row = dict(
        source=src_name,
        pool=anchor_mode,
        oof_candidates=n_cand_oo,
        val_candidates=n_cand_va,
        oof_opps=op_oo,
        oof_avail_oracle_NONDEPLOYABLE=av_oo,
        oof_feasible_k3_oracle_NONDEPLOYABLE=fe_oo,
        oof_operational_best_achieved=best_op_oo,
        val_opps=op_va,
        val_avail_oracle_NONDEPLOYABLE=av_va,
        val_feasible_k3_oracle_NONDEPLOYABLE=fe_va,
        val_operational_best_achieved=best_op_va,
    )
    corr_row = dict(
        source=src_name,
        pool=anchor_mode,
        pos_peaks=pos_total_cnt,
        pos_mean_persistence=round(float(np.mean(pers_pos_vals)), 3) if pers_pos_vals else np.nan,
        neg_mean_persistence=round(float(np.mean(pers_neg_vals)), 3) if pers_neg_vals else np.nan,
        pos_mean_drift_span_m=round(float(np.mean(drift_pos_vals)), 3) if drift_pos_vals else np.nan,
        pos_split_r5_frac=round(split_pos_cnt / max(1, pos_total_cnt), 4),
    )
    cons_rows = [
        dict(
            source=src_name,
            pool=anchor_mode,
            consensus_rule=col,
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
        for col, d in c_acc.items()
    ]
    return ora_row, corr_row, cons_rows


def main() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    sites_records = sites.to_dict(orient="records")

    pools_eval = ("box10", "box5", "union_5_10", "union_3_5_10")
    score_sources = [("rf18_softambig", "single")]
    if (DEFAULT_PCMC_PRIVATE / "f1_s42_oof_stab.pkl").exists():
        score_sources.append(("rf18_ens9", "ens9"))

    jobs = [(sn, sk, am, sites_records) for sn, sk in score_sources for am in pools_eval]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 8)) as ex:
        results = list(ex.map(_worker_phase_d_combo, jobs))

    oracle_rows = [r[0] for r in results]
    corr_stats_rows = [r[1] for r in results]
    consensus_rows = [row for r in results for row in r[2]]

    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_d_oracle_headroom_dev.csv", pd.DataFrame(oracle_rows))
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_d_correspondence_stats_dev.csv", pd.DataFrame(corr_stats_rows))
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_d_consensus_dev.csv", pd.DataFrame(consensus_rows))
    write_json_lf(PCMC_EVIDENCE_DIR / "phase_d_summary.json", {"elapsed_seconds": stop_timer(t0)})
    print(f"Phase D (8-way parallel) done in {stop_timer(t0):.2f}s")
    print(pd.DataFrame(oracle_rows).to_string(index=False))


if __name__ == "__main__":
    main()
