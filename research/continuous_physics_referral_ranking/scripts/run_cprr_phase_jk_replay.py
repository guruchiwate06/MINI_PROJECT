"""CPRR Phases J & K: Pre-Registered Dev Ladder, Locked Single Retrospective Replay,
LOSO Sensitivity, Perturbations, Multi-Pass, Strata, and Compute Telemetry."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from itertools import combinations, product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
CPRR_DIR = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = CPRR_DIR / "evidence"
CONFIGS_DIR = CPRR_DIR / "configs"
sys.path.insert(0, str(REPO_ROOT / "model_training"))

from cprr.candidates import (
    ALL_CANDIDATE_FEATURES,
    DETECTOR_FEATURES,
    MORPHOLOGY_FEATURES,
    PHYSICS_ONLY_CANDIDATE_FEATURES,
    STREAMING_SAFE_FEATURES,
    extract_candidate_features,
    fit_speed_nuisance_model,
)
from cprr.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CPRR_PRIVATE,
    FOLDS,
    SEEDS,
    build_continuous_map,
    evaluate_referrals,
    query_gpu_telemetry,
    read_json,
    sha256_file,
    start_timer,
    stop_timer,
    support_components,
    write_csv_lf,
    write_json_lf,
)
from cprr.ranking import (
    ClassifierCandidateRanker,
    compute_candidate_ranking_metrics,
    evaluate_candidate_referrals,
    residual_blend_score,
)
from run_track_ot_v2 import configure


def _load_or_build_pools(sites: pd.DataFrame) -> dict[tuple[int, int], dict[str, pd.DataFrame]]:
    pool_dir = DEFAULT_CPRR_PRIVATE / "candidates"
    pools: dict[tuple[int, int], dict[str, pd.DataFrame]] = {}
    for fold, seed in product(FOLDS, SEEDS):
        oo = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
        spd_params = fit_speed_nuisance_model(oo)
        bundle = {}
        for part, tag, rcent in (
            ("oof", "box10_local_max", 0.0),
            ("val", "box10_local_max", 0.0),
            ("test", "box10_local_max", 0.0),
            ("oof", "box10_local_max_c25", 2.5),
            ("val", "box10_local_max_c25", 2.5),
            ("test", "box10_local_max_c25", 2.5),
        ):
            p_file = pool_dir / f"f{fold}_s{seed}_{part}_{tag}.pkl"
            if p_file.exists():
                bundle[f"{part}__{tag}"] = pd.read_pickle(p_file)
            else:
                assert part == "test" and rcent == 2.5
                te = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")
                cdf = extract_candidate_features(
                    te, sites, is_oof=False, extract_source="box10",
                    extract_mode="local_max", min_peak_dist_m=3.0, refine_centroid_m=rcent, speed_reg_params=spd_params,
                )
                cdf.to_pickle(p_file)
                bundle[f"{part}__{tag}"] = cdf
        bundle["raw_test"] = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")
        # Compute exact full observed corridor component scaffold per run_id (prevents peak-only tail truncation)
        cmap = build_continuous_map(bundle["raw_test"], np.zeros(len(bundle["raw_test"])), sites, kernel="box", radius_m=10.0, step_m=0.5)
        sc_rows = []
        for rid, sub in cmap.groupby("run_id", sort=True):
            sub = sub.sort_values("chainage_m").reset_index(drop=True)
            lo = sub["support_min_m"].to_numpy(float)
            hi = sub["support_max_m"].to_numpy(float)
            cid = support_components(lo, hi)
            for c in np.unique(cid):
                m = cid == c
                sc_rows.append(dict(run_id=str(rid), comp_min_m=float(lo[m].min()), comp_max_m=float(hi[m].max())))
        scaff = pd.DataFrame(sc_rows)
        bundle["test_scaffold"] = scaff
        for tag_c in ("box10_local_max", "box10_local_max_c25"):
            cdf = bundle[f"test__{tag_c}"]
            cmins, cmaxs = [], []
            for row in cdf.itertuples(index=False):
                m_sc = scaff.loc[scaff["run_id"].eq(str(row.run_id))]
                inside = m_sc.loc[(m_sc["comp_min_m"] <= row.chainage_m + 0.5) & (row.chainage_m - 0.5 <= m_sc["comp_max_m"])]
                if len(inside) > 0:
                    cmins.append(float(inside["comp_min_m"].iloc[0])); cmaxs.append(float(inside["comp_max_m"].iloc[0]))
                else:
                    cmins.append(float(m_sc["comp_min_m"].min())); cmaxs.append(float(m_sc["comp_max_m"].max()))
            bundle[f"test__{tag_c}"] = cdf.assign(comp_min_m=cmins, comp_max_m=cmaxs)
        pools[(fold, seed)] = bundle
    return pools


def _morph_adaptive_score(tr: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
    pos = tr.loc[tr["cand_label"] == 1, "morph_narrow_to_broad"]
    tau = float(np.quantile(pos, 0.75)) if len(pos) > 4 else 1.25
    n2b = te["morph_narrow_to_broad"].to_numpy(float)
    w5 = 0.5 / (1.0 + np.exp(-np.clip((n2b - tau) / 0.15, -20.0, 20.0)))
    return (1.0 - w5) * te["det_soft_box10"].to_numpy(float) + w5 * te["det_soft_box5"].to_numpy(float)


def _eval_dev_spec(pools: dict, sites: pd.DataFrame, tag: str, score_fn) -> dict:
    v1_h = v1_o = v3g_h = v3e_h = 0
    o3g_h = o3e_h = o3_o = o5g_h = 0
    v1_maes, o3_maes = [], []
    oof_site_h = {i: 0 for i in range(1, 10)}
    oof_site_o = {i: 0 for i in range(1, 10)}
    spd_hits = {"slow_20": 0, "slow_20_o": 0, "fast_gt20": 0, "fast_gt20_o": 0}
    dir_hits = {"AtoB": 0, "AtoB_o": 0, "BtoA": 0, "BtoA_o": 0}
    t_fit_all, t_inf_all = [], []

    for (fold, seed), bundle in pools.items():
        oc = bundle[f"oof__{tag}"].copy()
        vc = bundle[f"val__{tag}"].copy()
        train_sids = set(oc.loc[oc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int).tolist())
        val_sids = set(vc.loc[vc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int).tolist())
        sites_tr = sites.loc[sites["id"].isin(train_sids)].copy()
        sites_va = sites.loc[sites["id"].isin(val_sids)].copy()

        t0 = time.perf_counter()
        va_sc = score_fn(oc, vc, seed)
        t_inf_all.append(time.perf_counter() - t0)
        vc["_score"] = va_sc

        oo_sc = np.zeros(len(oc), dtype=float)
        for k in (0, 1, 2, 3):
            m_te = oc["inner_fold"].to_numpy(int) == k
            m_tr = oc["inner_fold"].to_numpy(int) == (3 - k)
            if m_te.any():
                t1 = time.perf_counter()
                oo_sc[m_te] = score_fn(oc.loc[m_tr].reset_index(drop=True), oc.loc[m_te].reset_index(drop=True), seed)
                t_fit_all.append(time.perf_counter() - t1)
        oc["_score"] = oo_sc

        m1 = compute_candidate_ranking_metrics(vc, "_score", sites_va, budget=1)
        m3 = compute_candidate_ranking_metrics(vc, "_score", sites_va, budget=3)
        mo3 = compute_candidate_ranking_metrics(oc, "_score", sites_tr, budget=3)
        mo5 = compute_candidate_ranking_metrics(oc, "_score", sites_tr, budget=5)
        v1_h += m1["greedy_hits"]; v1_o += m1["opportunities"]
        v3g_h += m3["greedy_hits"]; v3e_h += m3["exact_hits"]
        o3g_h += mo3["greedy_hits"]; o3e_h += mo3["exact_hits"]; o3_o += mo3["opportunities"]
        o5g_h += mo5["greedy_hits"]
        if np.isfinite(m1["mae_m"]): v1_maes.append(m1["mae_m"])
        if np.isfinite(mo3["mae_m"]): o3_maes.append(mo3["mae_m"])

        _, srows = evaluate_candidate_referrals(oc, "_score", sites_tr, budget=3, tolerance_m=5.0, selectors=("greedy",))
        run_meta = oc.drop_duplicates("run_id").set_index("run_id")
        for r in srows:
            sid = int(r["site_id"])
            oof_site_h[sid] += int(r["matched"]); oof_site_o[sid] += 1
            rm = run_meta.loc[r["run_id"]]
            sk = "slow_20" if float(rm["rel_speed_kmh"]) <= 20.5 else "fast_gt20"
            spd_hits[sk] += int(r["matched"]); spd_hits[sk + "_o"] += 1
            dk = str(rm["direction"])
            dir_hits[dk] += int(r["matched"]); dir_hits[dk + "_o"] += 1

    return dict(
        val_k1_hits=v1_h, val_k1_opps=v1_o,
        val_k1_mae_m=round(float(np.mean(v1_maes)), 4) if v1_maes else np.nan,
        val_k3_greedy=v3g_h, val_k3_exact=v3e_h,
        oof_k3_greedy=o3g_h, oof_k3_exact=o3e_h, oof_k3_opps=o3_o,
        oof_k3_mae_m=round(float(np.mean(o3_maes)), 4) if o3_maes else np.nan,
        oof_k5_greedy=o5g_h,
        oof_slow_rate=round(spd_hits["slow_20"] / max(1, spd_hits["slow_20_o"]), 4),
        oof_fast_rate=round(spd_hits["fast_gt20"] / max(1, spd_hits["fast_gt20_o"]), 4),
        oof_atob_rate=round(dir_hits["AtoB"] / max(1, dir_hits["AtoB_o"]), 4),
        oof_btoa_rate=round(dir_hits["BtoA"] / max(1, dir_hits["BtoA_o"]), 4),
        oof_per_site=";".join(f"{s}:{oof_site_h[s]}/{oof_site_o[s]}" for s in range(1, 10) if oof_site_o[s] > 0),
        mean_fold_fit_inf_s=round(float(np.mean(t_fit_all)), 4),
    )


def _get_peak_rss_mib() -> float:
    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    h = ctypes.windll.kernel32.GetCurrentProcess()
    for dll_fn in (
        getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None),
        getattr(ctypes.windll.psapi, "GetProcessMemoryInfo", None),
    ):
        if dll_fn is not None and dll_fn(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    return 0.0


_RANKER_PROB_CACHE: dict[tuple, np.ndarray] = {}


def _cached_ranker_probs(kind: str, cols: list[str], tr: pd.DataFrame, te: pd.DataFrame, seed: int) -> np.ndarray:
    key = (
        kind,
        len(cols),
        cols[0],
        cols[-1],
        len(tr),
        round(float(tr["det_soft_box10"].sum()), 5),
        len(te),
        round(float(te["det_soft_box10"].sum()), 5),
        seed,
    )
    if key not in _RANKER_PROB_CACHE:
        _RANKER_PROB_CACHE[key] = ClassifierCandidateRanker(cols, kind=kind, c_reg=0.25, seed=seed).fit(tr).score(te)
    return _RANKER_PROB_CACHE[key]


def _build_dev_ladder_specs():
    feats_no_ch2 = [f for f in PHYSICS_ONLY_CANDIDATE_FEATURES if f != "phys_ch2_iqr"]
    feats_morph_det = [f for f in DETECTOR_FEATURES if "tcn" not in f] + MORPHOLOGY_FEATURES

    def _hgb_res(alpha: float, cols: list[str], adaptive: bool = False):
        def _fn(tr, te, s):
            base = _morph_adaptive_score(tr, te) if adaptive else te["det_soft_box10"].to_numpy(float)
            rank_s = _cached_ranker_probs("hgb", cols, tr, te, s)
            return residual_blend_score(base, rank_s, alpha=alpha)
        return _fn

    def _logreg_res(alpha: float, cols: list[str], adaptive: bool = False):
        def _fn(tr, te, s):
            base = _morph_adaptive_score(tr, te) if adaptive else te["det_soft_box10"].to_numpy(float)
            rank_s = _cached_ranker_probs("logreg", cols, tr, te, s)
            return residual_blend_score(base, rank_s, alpha=alpha)
        return _fn

    return [
        ("CPRR-0_ref50", "box10_local_max", False, "Baseline continuous ref50", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("CPRR-1_c25", "box10_local_max_c25", False, "Sub-grid centroid +-2.5m refinement", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("CPRR-2_adaptive", "box10_local_max", False, "Morphology-gated box5/box10 blending", lambda tr, te, s: _morph_adaptive_score(tr, te)),
        ("CPRR-2b_c25_adaptive", "box10_local_max_c25", False, "Centroid c25 + morph-gated box5/box10", lambda tr, te, s: _morph_adaptive_score(tr, te)),
        ("CPRR-3a_res15_hgb_phys42", "box10_local_max", False, "Residual alpha=0.15 HGB (no TCN)", _hgb_res(0.15, PHYSICS_ONLY_CANDIDATE_FEATURES, False)),
        ("CPRR-3b_res25_hgb_phys42", "box10_local_max", False, "Residual alpha=0.25 HGB (no TCN)", _hgb_res(0.25, PHYSICS_ONLY_CANDIDATE_FEATURES, False)),
        ("CPRR-3c_res35_hgb_phys42", "box10_local_max", False, "Residual alpha=0.35 HGB (no TCN)", _hgb_res(0.35, PHYSICS_ONLY_CANDIDATE_FEATURES, False)),
        ("CPRR-3d_res25_hgb_drop_ch2", "box10_local_max", False, "Residual alpha=0.25 HGB dropping ch2 IQR", _hgb_res(0.25, feats_no_ch2, False)),
        ("CPRR-3e_res25_hgb_stream39", "box10_local_max", False, "Residual alpha=0.25 HGB causal streaming-safe", _hgb_res(0.25, STREAMING_SAFE_FEATURES, False)),
        ("CPRR-3f_res25_hgb_morph_det", "box10_local_max", False, "Residual alpha=0.25 HGB morph+detector only", _hgb_res(0.25, feats_morph_det, False)),
        ("CPRR-4a_adaptive_res15_hgb", "box10_local_max", False, "Adaptive scale + residual alpha=0.15 HGB (no TCN)", _hgb_res(0.15, PHYSICS_ONLY_CANDIDATE_FEATURES, True)),
        ("CPRR-4b_adaptive_res25_hgb", "box10_local_max", False, "Adaptive scale + residual alpha=0.25 HGB (no TCN)", _hgb_res(0.25, PHYSICS_ONLY_CANDIDATE_FEATURES, True)),
        ("CPRR-4c_c25_adaptive_res25_hgb", "box10_local_max_c25", False, "Centroid c25 + adaptive scale + res25 HGB (no TCN)", _hgb_res(0.25, PHYSICS_ONLY_CANDIDATE_FEATURES, True)),
        ("CPRR-4d_c25_adaptive_res15_hgb", "box10_local_max_c25", False, "Centroid c25 + adaptive scale + res15 HGB (no TCN)", _hgb_res(0.15, PHYSICS_ONLY_CANDIDATE_FEATURES, True)),
        ("CPRR-5_c25_adaptive_res25_hgb_tcn", "box10_local_max_c25", True, "Ablation adding TCN features to CPRR-4c", _hgb_res(0.25, ALL_CANDIDATE_FEATURES, True)),
        ("CPRR-6_c25_adaptive_res25_logreg", "box10_local_max_c25", False, "Linear LogReg residual alternative on c25+adaptive", _logreg_res(0.25, PHYSICS_ONLY_CANDIDATE_FEATURES, True)),
    ]


def _eval_multipass_candidates(pools: dict, sites: pd.DataFrame, tag: str, te_scores_by_fs: dict, n_passes: int) -> tuple[int, int, int]:
    """Evaluate 2-pass and 3-pass consensus by projecting candidate scores smoothly (sigma=2.5m) onto common 0.5m map."""
    hits_g = hits_e = opps = 0
    for (fold, seed), bundle in pools.items():
        te_win = bundle["raw_test"]
        te_c = bundle[f"test__{tag}"]
        sc_arr = te_scores_by_fs[(fold, seed)]
        run_ids = sorted(te_win["run_id"].unique())
        # Build per-run 0.5m map initialized by box10_soft plus localized candidate adjustment delta
        cmap = build_continuous_map(te_win, te_win["p_rf18_softambig"].to_numpy(), sites, kernel="box", radius_m=10.0, step_m=0.5)
        run_maps = {}
        for rid in run_ids:
            cm_r = cmap.loc[cmap["run_id"].eq(rid)].sort_values("chainage_m").reset_index(drop=True)
            c_r = te_c.loc[te_c["run_id"].eq(rid)].copy()
            c_sc = sc_arr[te_c["run_id"].to_numpy() == rid]
            gx = cm_r["chainage_m"].to_numpy(float)
            gp = cm_r["probability"].to_numpy(float).copy()
            if len(c_r) > 0:
                delta = c_sc - c_r["det_soft_box10"].to_numpy(float)
                cx = c_r["chainage_m"].to_numpy(float)
                # Localized Gaussian kernel (sigma=2.5m) adds only bounded candidate score deltas at peak neighborhoods
                w = np.exp(-0.5 * ((gx[:, None] - cx[None, :]) / 2.5) ** 2)
                w = np.where(np.abs(gx[:, None] - cx[None, :]) <= 5.0, w, 0.0)
                w_sum = np.maximum(1.0, w.sum(axis=1))
                gp = np.clip(gp + (w @ delta) / w_sum, 0.0, 1.0)
            run_maps[rid] = cm_r.assign(probability=gp, pos_key=cm_r["chainage_m"].round(3))

        for grp in combinations(run_ids, n_passes):
            cat = pd.concat([run_maps[r] for r in grp], ignore_index=True)
            piv = cat.groupby("pos_key").filter(lambda g: len(g) == n_passes)
            agg = piv.groupby("pos_key", as_index=False).agg(
                chainage_m=("chainage_m", "mean"),
                probability=("probability", "mean"),
                support_min_m=("support_min_m", "max"),
                support_max_m=("support_max_m", "min"),
            ).assign(run_id="+".join(grp))
            ev, _ = evaluate_referrals(agg, sites, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"))
            hits_g += sum(r["matches"] for r in ev if r["selector"] == "greedy")
            hits_e += sum(r["matches"] for r in ev if r["selector"] == "exact")
            opps += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
    return hits_g, hits_e, opps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true", help="Reuse locked Phase J DEV winner and run fixed Phase K replay only.")
    args = parser.parse_args()

    t0_all = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    pools = _load_or_build_pools(sites)
    specs = _build_dev_ladder_specs()
    fn_by_name = {name: fn for name, _, _, _, fn in specs}
    tag_by_name = {name: tag for name, tag, _, _, _ in specs}

    if args.replay_only and (CONFIGS_DIR / "cprr_frozen_model.json").exists():
        winner_name = str(read_json(CONFIGS_DIR / "cprr_frozen_model.json")["frozen_model_name"])
        print(f"Reusing pre-locked DEV winner from cprr_frozen_model.json: {winner_name}", flush=True)
    else:
        # ============================================================
        # PHASE J: DEVELOPMENT-ONLY LADDER & PRE-REGISTERED SELECTION
        # ============================================================
        print("Phase J: Evaluating CPRR ablation ladder strictly on DEV...", flush=True)
        j_rows = []
        for idx_s, (name, tag, uses_tcn, desc, fn) in enumerate(specs, start=1):
            t_sp = time.perf_counter()
            res = _eval_dev_spec(pools, sites, tag, fn)
            res.update(model_name=name, extractor_tag=tag, uses_tcn=int(uses_tcn), description=desc)
            j_rows.append(res)
            print(f"  [Phase J {idx_s}/{len(specs)}] {name}: OOF={res['oof_k3_greedy']}/{res['oof_k3_opps']} valK1={res['val_k1_hits']}/{res['val_k1_opps']} ({time.perf_counter()-t_sp:.1f}s)", flush=True)

        j_df = pd.DataFrame(j_rows)
        # Apply explicit pre-registered selection rule BEFORE touching test rows
        eligible = j_df.loc[
            (j_df["uses_tcn"] == 0)
            & (j_df["val_k1_hits"] >= 21)
            & (j_df["oof_slow_rate"] >= 0.48)
            & (j_df["oof_fast_rate"] >= 0.44)
        ].sort_values(
            by=["oof_k3_greedy", "oof_k3_mae_m", "val_k1_mae_m"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        winner_name = str(eligible.iloc[0]["model_name"])
        j_df["selected_frozen"] = (j_df["model_name"] == winner_name).astype(int)
        write_csv_lf(EVIDENCE_DIR / "phase_j_dev_ladder.csv", j_df)
        print(f"Phase J pre-registered DEV winner locked: {winner_name}", flush=True)

        # Freeze exact model specification BEFORE running Phase K once
        frozen_spec = {
            "campaign": "Continuous Physics-Aware Referral Ranking (CPRR)",
            "frozen_model_name": winner_name,
            "selection_rule": "uses_tcn==0 & val_k1_hits>=21 & oof_slow>=0.48 & oof_fast>=0.44 -> max(oof_k3_greedy, -oof_k3_mae_m, -val_k1_mae_m)",
            "dev_metrics": eligible.iloc[0].to_dict(),
            "extractor_tag": tag_by_name[winner_name],
            "reference_baseline": "CPRR_REFERENCE_50 (dev_winner_p_rf18_softambig_cont_box10)",
            "lineage": read_json(CONFIGS_DIR / "cprr_reference_50.json")["lineage"],
        }
        write_json_lf(CONFIGS_DIR / "cprr_frozen_model.json", frozen_spec)

    # ============================================================
    # PHASE K: SINGLE LOCKED RETROSPECTIVE REPLAY (NO TUNING AFTER)
    # ============================================================
    print("Phase K: Running ONE locked retrospective replay on test across arms...", flush=True)
    replay_arms = [
        "CPRR-0_ref50",
        "CPRR-1_c25",
        "CPRR-2_adaptive",
        "CPRR-3b_res25_hgb_phys42",
        "CPRR-4b_adaptive_res25_hgb",
        "CPRR-4c_c25_adaptive_res25_hgb",
        "CPRR-5_c25_adaptive_res25_hgb_tcn",
        "CPRR-6_c25_adaptive_res25_logreg",
    ]
    if winner_name not in replay_arms:
        replay_arms.append(winner_name)

    replay_rows = []
    site_rows = []
    loso_rows = []
    strata_rows = []
    perturb_rows = []
    te_scores_cache: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    te_inf_times: dict[str, list[float]] = {}

    for arm in replay_arms:
        tag = tag_by_name[arm]
        fn = fn_by_name[arm]
        scores_fs: dict[tuple[int, int], np.ndarray] = {}
        inf_ts = []

        # Compute held-out scores once per fold-seed using outer_train ONLY
        all_site_rows_1p = []
        seed_hits = {s: 0 for s in SEEDS}
        seed_opps = {s: 0 for s in SEEDS}
        fold_hits = {f: 0 for f in FOLDS}
        fold_opps = {f: 0 for f in FOLDS}

        for (fold, seed), bundle in pools.items():
            oc = bundle[f"oof__{tag}"].copy()
            tc = bundle[f"test__{tag}"].copy()
            t_inf0 = time.perf_counter()
            sc = fn(oc, tc, seed)
            inf_ts.append((time.perf_counter() - t_inf0) / max(1, len(tc["run_id"].unique())))
            scores_fs[(fold, seed)] = sc

        te_scores_cache[arm] = scores_fs
        te_inf_times[arm] = inf_ts

        # Evaluate 1-pass workloads: K=3 tol=5/10/15, K=1 tol=5, K=5 tol=5
        for wk_label, budget, tol in (
            ("primary_1pass_k3_t5", 3, 5.0),
            ("secondary_1pass_k3_t10", 3, 10.0),
            ("secondary_1pass_k3_t15", 3, 15.0),
            ("secondary_1pass_k1_t5", 1, 5.0),
            ("secondary_1pass_k5_t5", 5, 5.0),
        ):
            hg = he = op = 0
            maes = []
            s_hits = {i: 0 for i in range(1, 10)}
            s_opps = {i: 0 for i in range(1, 10)}
            for (fold, seed), bundle in pools.items():
                tc = bundle[f"test__{tag}"].assign(_score=scores_fs[(fold, seed)])
                ev, sr = evaluate_candidate_referrals(
                    tc, "_score", sites, budget=budget, tolerance_m=tol, min_spacing_m=20.0,
                    selectors=("greedy", "exact"), support_scaffold=bundle["test_scaffold"],
                )
                hg += sum(r["matches"] for r in ev if r["selector"] == "greedy")
                he += sum(r["matches"] for r in ev if r["selector"] == "exact")
                op += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
                for r in ev:
                    if r["selector"] == "greedy" and np.isfinite(r["mae_m"]):
                        maes.append(r["mae_m"])
                run_meta = tc.drop_duplicates("run_id").set_index("run_id")
                for r in sr:
                    if r["selector"] == "greedy":
                        sid = int(r["site_id"])
                        s_hits[sid] += int(r["matched"]); s_opps[sid] += 1
                        if wk_label == "primary_1pass_k3_t5":
                            all_site_rows_1p.append({**r, "fold": fold, "seed": seed, "speed": float(run_meta.loc[r["run_id"], "rel_speed_kmh"]), "direction": str(run_meta.loc[r["run_id"], "direction"])})
                            seed_hits[seed] += int(r["matched"]); seed_opps[seed] += 1
                            fold_hits[fold] += int(r["matched"]); fold_opps[fold] += 1

            replay_rows.append(
                dict(
                    arm=arm, is_frozen_winner=int(arm == winner_name), extractor=tag, workload=wk_label,
                    passes=1, budget=budget, tolerance_m=tol, greedy_hits=hg, exact_hits=he, opportunities=op,
                    greedy_rate=round(hg / max(1, op), 6), mae_m=round(float(np.mean(maes)), 4) if maes else np.nan,
                    per_site_greedy=";".join(f"{i}:{s_hits[i]}/{s_opps[i]}" for i in range(1, 10)),
                    ms_per_run=round(float(np.mean(inf_ts)) * 1000.0, 3),
                )
            )

        # Multi-pass (2-pass & 3-pass) candidate consensus
        for npass in (2, 3):
            hg, he, op = _eval_multipass_candidates(pools, sites, tag, scores_fs, n_passes=npass)
            replay_rows.append(
                dict(
                    arm=arm, is_frozen_winner=int(arm == winner_name), extractor=tag, workload=f"multipass_{npass}passes_k3_t5",
                    passes=npass, budget=3, tolerance_m=5.0, greedy_hits=hg, exact_hits=he, opportunities=op,
                    greedy_rate=round(hg / max(1, op), 6), mae_m=np.nan, per_site_greedy="multipass",
                    ms_per_run=round(float(np.mean(inf_ts)) * 1000.0, 3),
                )
            )

        # Per-site table & LOSO & seed/fold/speed/dir strata
        sdf_1p = pd.DataFrame(all_site_rows_1p)
        for sid, sg in sdf_1p.groupby("site_id", sort=True):
            errs = sg.loc[sg["matched"] == 1, "error_m"].dropna()
            site_rows.append(
                dict(
                    arm=arm, site_id=int(sid), site_chainage_m=float(sg["site_chainage_m"].iloc[0]),
                    hits=int(sg["matched"].sum()), opportunities=int(len(sg)),
                    hit_rate=round(float(sg["matched"].mean()), 4),
                    mae_m=round(float(errs.mean()), 4) if len(errs) else np.nan,
                )
            )
        for leave_sid in range(1, 10):
            sub_lo = sdf_1p.loc[sdf_1p["site_id"] != leave_sid]
            loso_rows.append(
                dict(
                    arm=arm, left_out_site=leave_sid, remaining_hits=int(sub_lo["matched"].sum()),
                    remaining_opps=int(len(sub_lo)), remaining_rate=round(float(sub_lo["matched"].mean()), 6),
                )
            )
        for grp_type, grp_col, vals in (
            ("seed", "seed", SEEDS),
            ("fold", "fold", FOLDS),
            ("direction", "direction", ("AtoB", "BtoA")),
        ):
            for v in vals:
                sub = sdf_1p.loc[sdf_1p[grp_col] == v]
                strata_rows.append(dict(arm=arm, stratum_type=grp_type, stratum=str(v), hits=int(sub["matched"].sum()), opps=int(len(sub)), rate=round(float(sub["matched"].mean()), 4)))
        for sp_lbl, m_sp in (("slow_20", sdf_1p["speed"] <= 20.5), ("fast_gt20", sdf_1p["speed"] > 20.5)):
            sub = sdf_1p.loc[m_sp]
            strata_rows.append(dict(arm=arm, stratum_type="speed", stratum=sp_lbl, hits=int(sub["matched"].sum()), opps=int(len(sub)), rate=round(float(sub["matched"].mean()), 4)))

    # Compute LOSO delta relative to CPRR-0_ref50
    loso_df = pd.DataFrame(loso_rows)
    ref_loso = loso_df.loc[loso_df["arm"] == "CPRR-0_ref50"].set_index("left_out_site")["remaining_hits"].to_dict()
    loso_df["delta_vs_ref50"] = [int(r.remaining_hits - ref_loso[r.left_out_site]) for r in loso_df.itertuples(index=False)]

    # Coordinate shift & stochastic GPS/localization perturbation check on CPRR-0_ref50 vs Winner (+ best runner-up)
    rng_p = np.random.default_rng(2026)
    p_arms = list(dict.fromkeys(["CPRR-0_ref50", winner_name, "CPRR-2_adaptive", "CPRR-3b_res25_hgb_phys42"]))
    for arm in p_arms:
        tag = tag_by_name[arm]
        for shift_m in (-2.5, -1.0, 0.0, 1.0, 2.5):
            hg = op = 0
            for (fold, seed), bundle in pools.items():
                tc = bundle[f"test__{tag}"].assign(_score=te_scores_cache[arm][(fold, seed)])
                cx_pert = np.clip(tc["chainage_m"].to_numpy(float) + shift_m, tc["comp_min_m"].to_numpy(float), tc["comp_max_m"].to_numpy(float))
                ev, _ = evaluate_candidate_referrals(
                    tc.assign(chainage_m=cx_pert, support_min_m=tc["comp_min_m"], support_max_m=tc["comp_max_m"]),
                    "_score", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy",),
                    support_scaffold=bundle["test_scaffold"],
                )
                hg += sum(r["matches"] for r in ev); op += sum(r["opportunities"] for r in ev)
            perturb_rows.append(dict(arm=arm, perturb_type="constant_shift_m", param=shift_m, draws=1, mean_hits=float(hg), min_hits=hg, max_hits=hg, opps=op))
        for sigma_m in (0.5, 1.0, 2.0, 3.0):
            draw_hits = []
            op_g = 0
            for _ in range(20):
                hg = 0
                op_d = 0
                for (fold, seed), bundle in pools.items():
                    tc = bundle[f"test__{tag}"].assign(_score=te_scores_cache[arm][(fold, seed)])
                    noise = rng_p.normal(0.0, sigma_m, size=len(tc))
                    cx_pert = np.clip(tc["chainage_m"].to_numpy(float) + noise, tc["comp_min_m"].to_numpy(float), tc["comp_max_m"].to_numpy(float))
                    ev, _ = evaluate_candidate_referrals(
                        tc.assign(chainage_m=cx_pert, support_min_m=tc["comp_min_m"], support_max_m=tc["comp_max_m"]),
                        "_score", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0, selectors=("greedy",),
                        support_scaffold=bundle["test_scaffold"],
                    )
                    hg += sum(r["matches"] for r in ev); op_d += sum(r["opportunities"] for r in ev)
                op_g = op_d
                draw_hits.append(hg)
            perturb_rows.append(dict(arm=arm, perturb_type="gaussian_sigma_m", param=sigma_m, draws=20, mean_hits=round(float(np.mean(draw_hits)), 2), min_hits=int(min(draw_hits)), max_hits=int(max(draw_hits)), opps=op_g))

    write_csv_lf(EVIDENCE_DIR / "frozen_cprr_replay.csv", pd.DataFrame(replay_rows))
    write_csv_lf(EVIDENCE_DIR / "frozen_cprr_by_site.csv", pd.DataFrame(site_rows))
    write_csv_lf(EVIDENCE_DIR / "frozen_cprr_loso.csv", loso_df)
    write_csv_lf(EVIDENCE_DIR / "frozen_cprr_strata.csv", pd.DataFrame(strata_rows))
    write_csv_lf(EVIDENCE_DIR / "frozen_cprr_perturbations.csv", pd.DataFrame(perturb_rows))

    peak_rss = _get_peak_rss_mib()
    telem = {
        "elapsed_seconds": stop_timer(t0_all),
        "frozen_winner": winner_name,
        "peak_process_rss_mib": peak_rss,
        "gpu_telemetry": query_gpu_telemetry(),
        "test_exposure_count": 1,
        "frozen_model_config_sha256": sha256_file(CONFIGS_DIR / "cprr_frozen_model.json"),
    }
    write_json_lf(EVIDENCE_DIR / "phase_k_replay_telemetry.json", telem)
    print(f"CPRR Phases J-K finished cleanly in {telem['elapsed_seconds']}s. Winner={winner_name}", flush=True)


if __name__ == "__main__":
    main()
