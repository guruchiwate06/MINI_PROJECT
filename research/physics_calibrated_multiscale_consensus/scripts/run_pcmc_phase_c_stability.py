"""PCMC Phase C: RF Column-Order Forensics, Matched-Tree Ensembles, Convergence, and Disagreement on DEV (24-Core Parallel)."""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "model_training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "model_training"))

from pcmc.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_PCMC_PRIVATE,
    FOLDS,
    PCMC_EVIDENCE_DIR,
    ROBUST18_COLS_ORDERED,
    SEEDS,
    evaluate_score_table_modes,
    load_pcmc_window_splits,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from pcmc.stability import (
    fit_rf18_configurable,
    generate_column_permutations,
    summarize_prob_spread,
)
from run_track_ot_v2 import configure
from v2_models import inner_partitions


def _build_configs(col_orders: dict[str, list[str]]) -> tuple[list[dict], list[dict]]:
    configs_perm: list[dict] = []
    for mf in ("sqrt", 0.5, 1.0):
        for cname, fcols in col_orders.items():
            if mf != "sqrt" and cname not in ("ordered_by_stat", "interleaved_by_ch", "reversed_by_stat", "perm_01"):
                continue
            configs_perm.append(
                dict(name=f"rf_mf{mf}__{cname}", fcols=fcols, seed=None, n_estimators=128, max_features=mf, estimator_type="rf")
            )

    configs_ens: list[dict] = []
    for k in range(15):
        configs_ens.append(
            dict(name=f"rf128_seedoff_{k}", fcols=ROBUST18_COLS_ORDERED, seed_off=100 * k, n_estimators=128, max_features="sqrt", estimator_type="rf")
        )
    for nt in (640, 1152, 1920):
        configs_ens.append(
            dict(name=f"rf_single_{nt}", fcols=ROBUST18_COLS_ORDERED, seed_off=0, n_estimators=nt, max_features="sqrt", estimator_type="rf")
        )
    for nt in (128, 1152):
        configs_ens.append(
            dict(name=f"et_single_{nt}", fcols=ROBUST18_COLS_ORDERED, seed_off=0, n_estimators=nt, max_features="sqrt", estimator_type="et")
        )
    configs_ens.append(
        dict(name="rf_single_1152_mf05", fcols=ROBUST18_COLS_ORDERED, seed_off=0, n_estimators=1152, max_features=0.5, estimator_type="rf")
    )
    return configs_perm, configs_ens


def _worker_fit_slot(args: tuple) -> dict:
    fold, base_seed, col_orders, sites_records = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    sites = pd.DataFrame(sites_records)
    configs_perm, configs_ens = _build_configs(col_orders)
    tr_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{base_seed}_train_oof.pkl")
    oo, va, _ = load_pcmc_window_splits(fold, base_seed)
    tr_sids = set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist())
    str_df = sites.loc[sites["id"].isin(tr_sids)].copy()

    oof_mask = tr_full["inner_fold"].to_numpy(dtype=int) >= 0
    parts = list(inner_partitions(tr_full, str_df))

    def _run_batch(cfgs: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
        m_oo = np.zeros((int(oof_mask.sum()), len(cfgs)), dtype=float)
        m_va = np.zeros((len(va), len(cfgs)), dtype=float)
        names = [str(c["name"]) for c in cfgs]
        for j, cfg in enumerate(cfgs):
            fcols = list(cfg["fcols"])
            sd = int(base_seed + int(cfg.get("seed_off", 0))) if cfg.get("seed") is None else int(cfg["seed"])
            nt = int(cfg["n_estimators"])
            mf = cfg["max_features"]
            et = str(cfg["estimator_type"])
            # Outer full fit -> Val (use n_jobs=2 inside each of 9 parallel slots -> 18 threads total)
            m_full = fit_rf18_configurable(tr_full.reset_index(drop=True), sd, fcols, n_estimators=nt, max_features=mf, estimator_type=et, n_jobs=2)
            m_va[:, j] = m_full.predict_proba(va[fcols])[:, 1]
            # Inner folds -> OOF
            p_full = np.full(len(tr_full), np.nan, dtype=float)
            for _, (itr, iva) in enumerate(parts):
                m_in = fit_rf18_configurable(tr_full.iloc[itr].reset_index(drop=True), sd, fcols, n_estimators=nt, max_features=mf, estimator_type=et, n_jobs=2)
                p_full[iva] = m_in.predict_proba(tr_full.iloc[iva][fcols])[:, 1]
            m_oo[:, j] = p_full[oof_mask]
        return m_oo, m_va, names

    cfgs_p = [{**c, "seed": base_seed} for c in configs_perm]
    m_oo_p, m_va_p, names_p = _run_batch(cfgs_p)
    m_oo_e, m_va_e, names_e = _run_batch(configs_ens)

    bit_diff = max(
        float(np.max(np.abs(m_oo_p[:, 0] - oo["p_rf18_softambig_oof"].to_numpy()))),
        float(np.max(np.abs(m_va_p[:, 0] - va["p_rf18_softambig"].to_numpy()))),
    )
    sqrt_idx = [i for i, n in enumerate(names_p) if n.startswith("rf_mfsqrt__")]
    # Persist intermediate probability matrices cleanly in private cache so evaluation workers can load or share memory
    pd.DataFrame(
        {
            "p_ens5_mean": np.mean(m_oo_e[:, :5], axis=1),
            "p_ens5_std": np.std(m_oo_e[:, :5], axis=1),
            "p_ens9_mean": np.mean(m_oo_e[:, :9], axis=1),
            "p_ens9_std": np.std(m_oo_e[:, :9], axis=1),
            "p_ens15_mean": np.mean(m_oo_e[:, :15], axis=1),
            "p_ens15_std": np.std(m_oo_e[:, :15], axis=1),
            "p_perm9_mean": np.mean(m_oo_p[:, sqrt_idx[:9]], axis=1),
            "p_perm9_std": np.std(m_oo_p[:, sqrt_idx[:9]], axis=1),
            "p_rf1152": m_oo_e[:, 16],
            "p_et1152": m_oo_e[:, 19],
        }
    ).to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_oof_stab.pkl")
    pd.DataFrame(
        {
            "p_ens5_mean": np.mean(m_va_e[:, :5], axis=1),
            "p_ens5_std": np.std(m_va_e[:, :5], axis=1),
            "p_ens9_mean": np.mean(m_va_e[:, :9], axis=1),
            "p_ens9_std": np.std(m_va_e[:, :9], axis=1),
            "p_ens15_mean": np.mean(m_va_e[:, :15], axis=1),
            "p_ens15_std": np.std(m_va_e[:, :15], axis=1),
            "p_perm9_mean": np.mean(m_va_p[:, sqrt_idx[:9]], axis=1),
            "p_perm9_std": np.std(m_va_p[:, sqrt_idx[:9]], axis=1),
            "p_rf1152": m_va_e[:, 16],
            "p_et1152": m_va_e[:, 19],
        }
    ).to_pickle(DEFAULT_PCMC_PRIVATE / f"f{fold}_s{base_seed}_va_stab.pkl")

    return {
        "fold": fold,
        "seed": base_seed,
        "m_oo_p": m_oo_p,
        "m_va_p": m_va_p,
        "names_p": names_p,
        "m_oo_e": m_oo_e,
        "m_va_e": m_va_e,
        "names_e": names_e,
        "bit_diff": bit_diff,
    }


def _worker_eval_spec(args: tuple) -> dict:
    spec_name, oo_scores_list, va_scores_list, sites_records, meta = args
    sites = pd.DataFrame(sites_records)
    v1_h = v1_o = v3_g = v3_e = o3_g = o3_e = o3_o = 0
    v1_maes, o3_maes, oof_rates = [], [], []
    for (fold, base_seed), p_oo, p_va in zip(product(FOLDS, SEEDS), oo_scores_list, va_scores_list):
        oo, va, _ = load_pcmc_window_splits(fold, base_seed)
        str_df = sites.loc[sites["id"].isin(set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist()))].copy()
        sva_df = sites.loc[sites["id"].isin(set(va.loc[va["label"].eq(1), "site_id"].dropna().astype(int).tolist()))].copy()

        r_v1 = evaluate_score_table_modes(va, p_va, sva_df, radius_m=10.0, refine_centroid_m=2.5, budget=1)
        r_v3 = evaluate_score_table_modes(va, p_va, sva_df, radius_m=10.0, refine_centroid_m=2.5, budget=3)
        r_o3 = evaluate_score_table_modes(oo, p_oo, str_df, radius_m=10.0, refine_centroid_m=2.5, budget=3)
        v1_h += r_v1["peak_scaff_greedy"]; v1_o += r_v1["peak_scaff_opps"]; v1_maes.extend(r_v1["peak_scaff_maes_greedy"])
        v3_g += r_v3["peak_scaff_greedy"]; v3_e += r_v3["peak_scaff_exact"]
        o3_g += r_o3["peak_scaff_greedy"]; o3_e += r_o3["peak_scaff_exact"]; o3_o += r_o3["peak_scaff_opps"]
        o3_maes.extend(r_o3["peak_scaff_maes_greedy"])
        oof_rates.append(r_o3["peak_scaff_greedy"] / max(1, r_o3["peak_scaff_opps"]))

    out = dict(
        spec=spec_name,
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
    )
    out.update(meta)
    return out


def main() -> None:
    t0 = start_timer()
    DEFAULT_PCMC_PRIVATE.mkdir(parents=True, exist_ok=True)
    _, _, _, sites, _, _, _ = configure(DEFAULT_ARTIFACTS)
    sites_records = sites.to_dict(orient="records")
    col_orders = generate_column_permutations(ROBUST18_COLS_ORDERED, n_perms=10, seed=2026)

    slots = list(product(FOLDS, SEEDS))
    slot_results: dict[tuple[int, int], dict] = {}
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 8)) as ex:
        futs = {ex.submit(_worker_fit_slot, (f, s, col_orders, sites_records)): (f, s) for f, s in slots}
        for fut in as_completed(futs):
            res = fut.result()
            slot_results[(res["fold"], res["seed"])] = res
            print(f"Slot f{res['fold']}_s{res['seed']} fit done | bit_diff={res['bit_diff']:.2e}", flush=True)

    ordered_res = [slot_results[k] for k in slots]
    oo_mats_perm = [r["m_oo_p"] for r in ordered_res]
    va_mats_perm = [r["m_va_p"] for r in ordered_res]
    oo_mats_ens = [r["m_oo_e"] for r in ordered_res]
    va_mats_ens = [r["m_va_e"] for r in ordered_res]
    names_p = ordered_res[0]["names_p"]
    names_e = ordered_res[0]["names_e"]
    max_bit_diff = max(r["bit_diff"] for r in ordered_res)

    sqrt_idx = [i for i, n in enumerate(names_p) if n.startswith("rf_mfsqrt__")]
    mf05_idx = [i for i, n in enumerate(names_p) if n.startswith("rf_mf0.5__")]
    mf10_idx = [i for i, n in enumerate(names_p) if n.startswith("rf_mf1.0__")]

    # Parallel evaluation across all permutation & ensemble specs using up to 20 CPU workers!
    eval_jobs_perm = []
    for j, cname in enumerate(names_p):
        diff_vs_ref = round(float(np.mean([float(np.mean(np.abs(m[:, j] - m[:, 0]))) for m in oo_mats_perm])), 5)
        eval_jobs_perm.append((cname, [m[:, j] for m in oo_mats_perm], [m[:, j] for m in va_mats_perm], sites_records, {"mean_abs_prob_diff_vs_ref": diff_vs_ref}))

    eval_jobs_ens = []
    for m_cnt in (1, 3, 5, 9, 15):
        pstd = round(float(np.mean([np.std(m[:, :m_cnt], axis=1).mean() for m in oo_mats_ens])), 5) if m_cnt > 1 else 0.0
        eval_jobs_ens.append((
            f"ens_seed_mean_M{m_cnt}",
            [np.mean(m[:, :m_cnt], axis=1) for m in oo_mats_ens],
            [np.mean(m[:, :m_cnt], axis=1) for m in va_mats_ens],
            sites_records,
            {"total_trees": 128 * m_cnt, "prob_std_mean": pstd},
        ))
        if m_cnt in (5, 9):
            eps = 1e-4
            eval_jobs_ens.append((
                f"ens_seed_logit_M{m_cnt}",
                [1.0 / (1.0 + np.exp(-np.mean(np.log(np.clip(m[:, :m_cnt], eps, 1 - eps) / (1 - np.clip(m[:, :m_cnt], eps, 1 - eps))), axis=1))) for m in oo_mats_ens],
                [1.0 / (1.0 + np.exp(-np.mean(np.log(np.clip(m[:, :m_cnt], eps, 1 - eps) / (1 - np.clip(m[:, :m_cnt], eps, 1 - eps))), axis=1))) for m in va_mats_ens],
                sites_records,
                {"total_trees": 128 * m_cnt, "prob_std_mean": pstd},
            ))
    for m_cnt in (3, 5, 9, 13):
        sel = sqrt_idx[:m_cnt]
        pstd = round(float(np.mean([np.std(m[:, sel], axis=1).mean() for m in oo_mats_perm])), 5)
        eval_jobs_ens.append((
            f"ens_perm_mean_M{m_cnt}",
            [np.mean(m[:, sel], axis=1) for m in oo_mats_perm],
            [np.mean(m[:, sel], axis=1) for m in va_mats_perm],
            sites_records,
            {"total_trees": 128 * m_cnt, "prob_std_mean": pstd},
        ))
    for idx_offset, lbl, nt in (
        (15, "single_rf_640", 640),
        (16, "single_rf_1152", 1152),
        (17, "single_rf_1920", 1920),
        (18, "single_et_128", 128),
        (19, "single_et_1152", 1152),
        (20, "single_rf_1152_mf05", 1152),
    ):
        eval_jobs_ens.append((
            lbl,
            [m[:, idx_offset] for m in oo_mats_ens],
            [m[:, idx_offset] for m in va_mats_ens],
            sites_records,
            {"total_trees": nt, "prob_std_mean": 0.0},
        ))
    eval_jobs_ens.append((
        "ens_seed_M9_plus_et1152",
        [0.5 * np.mean(m[:, :9], axis=1) + 0.5 * m[:, 19] for m in oo_mats_ens],
        [0.5 * np.mean(m[:, :9], axis=1) + 0.5 * m[:, 19] for m in va_mats_ens],
        sites_records,
        {"total_trees": 2304, "prob_std_mean": np.nan},
    ))

    with ProcessPoolExecutor(max_workers=min(20, os.cpu_count() or 8)) as ex:
        perm_rows = list(ex.map(_worker_eval_spec, eval_jobs_perm))
        ens_rows = list(ex.map(_worker_eval_spec, eval_jobs_ens))

    spread_summary = {
        "max_features_sqrt_13orders": summarize_prob_spread(np.vstack([m[:, sqrt_idx] for m in oo_mats_perm])),
        "max_features_0.5_4orders": summarize_prob_spread(np.vstack([m[:, mf05_idx] for m in oo_mats_perm])),
        "max_features_1.0_4orders": summarize_prob_spread(np.vstack([m[:, mf10_idx] for m in oo_mats_perm])),
        "bitwise_parity_max_diff": max_bit_diff,
    }
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_c_feature_order_dev.csv", pd.DataFrame(perm_rows))
    ens_df = pd.DataFrame(ens_rows)
    write_csv_lf(PCMC_EVIDENCE_DIR / "phase_c_ensemble_convergence_dev.csv", ens_df)

    # Uncertainty correlation analysis
    unc_rows = []
    from pcmc.core import build_continuous_map, extract_continuous_peaks
    for idx_slot, (fold, base_seed) in enumerate(slots):
        oo, _, _ = load_pcmc_window_splits(fold, base_seed)
        str_df = sites.loc[sites["id"].isin(set(oo.loc[oo["label"].eq(1), "site_id"].dropna().astype(int).tolist()))].copy()
        p_mean = np.mean(oo_mats_ens[idx_slot][:, :9], axis=1)
        p_std = np.std(oo_mats_ens[idx_slot][:, :9], axis=1)
        cmap = build_continuous_map(oo, p_mean, str_df, kernel="box", radius_m=10.0, step_m=0.5)
        cmap_std = build_continuous_map(oo, p_std, str_df, kernel="box", radius_m=10.0, step_m=0.5)
        pks = extract_continuous_peaks(cmap, mode="local_max", refine_centroid_m=2.5)
        pks["ens_std"] = np.interp(pks["raw_grid_x_m"].to_numpy(), cmap_std["chainage_m"].to_numpy(), cmap_std["probability"].to_numpy()) if len(pks) else 0.0
        for row in pks.itertuples(index=False):
            dmin = float(np.min(np.abs(str_df["chainage_m"].to_numpy(float) - float(row.chainage_m))))
            unc_rows.append(dict(is_hit_within5=int(dmin <= 5.0), prob=float(row.probability), ens_std=float(row.ens_std)))
    udf = pd.DataFrame(unc_rows)
    spread_summary["oof_peak_ens_std_hit_mean"] = round(float(udf.loc[udf["is_hit_within5"] == 1, "ens_std"].mean()), 5)
    spread_summary["oof_peak_ens_std_miss_mean"] = round(float(udf.loc[udf["is_hit_within5"] == 0, "ens_std"].mean()), 5)
    spread_summary["elapsed_seconds"] = stop_timer(t0)

    write_json_lf(PCMC_EVIDENCE_DIR / "phase_c_summary.json", spread_summary)
    print(f"Phase C (24-core parallel) done in {stop_timer(t0):.2f}s | Bit parity max diff: {max_bit_diff:.2e}")
    print(ens_df.to_string(index=False))


if __name__ == "__main__":
    main()
