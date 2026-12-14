"""CPRR Phases C-I: Candidate Dataset Construction (Zero Leakage), Learning-to-Rank,
Adaptive Spatial Preservation, Physics Nuisance Controls, Candidate Fusion, and Referral Utility Selection (DEV ONLY)."""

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
CPRR_DIR = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = CPRR_DIR / "evidence"
sys.path.insert(0, str(REPO_ROOT / "model_training"))

from cprr.candidates import (
    ALL_CANDIDATE_FEATURES,
    CONTEXT_FEATURES,
    DETECTOR_FEATURES,
    MORPHOLOGY_FEATURES,
    PHYSICS_FEATURES,
    PHYSICS_ONLY_CANDIDATE_FEATURES,
    RELIABILITY_FEATURES,
    STREAMING_SAFE_FEATURES,
    extract_candidate_features,
    fit_speed_nuisance_model,
    label_candidates_strict_train_only,
)
from cprr.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CPRR_PRIVATE,
    FOLDS,
    SEEDS,
    evaluate_referrals,
    query_gpu_telemetry,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from cprr.ranking import (
    ClassifierCandidateRanker,
    ListwiseLinearRanker,
    PairwiseLogisticRanker,
    compute_candidate_ranking_metrics,
    evaluate_candidate_referrals,
    residual_blend_score,
)
from run_track_ot_v2 import configure


def build_and_cache_candidate_pools(sites: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Construct zero-leakage candidate tables for box10 and multiscale_union across all 9 fold-seeds."""
    pool_dir = DEFAULT_CPRR_PRIVATE / "candidates"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pools: dict[tuple[int, int], dict[str, pd.DataFrame]] = {}
    extract_rows = []

    print("Building zero-leakage candidate pools (box10 & multiscale_union) across 9 fold-seeds...", flush=True)
    for fold, seed in product(FOLDS, SEEDS):
        oo = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
        va = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
        te = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")

        train_site_ids = set(oo.loc[oo["label"].eq(1) & oo["eligible_supervised"], "site_id"].dropna().astype(int).tolist())
        val_site_ids = set(va.loc[va["label"].eq(1) & va["eligible_supervised"], "site_id"].dropna().astype(int).tolist())
        # Verify zero overlap between train and val/test site inventories
        assert not (train_site_ids & val_site_ids)
        spd_params = fit_speed_nuisance_model(oo)

        bundle = {}
        for part_name, df_src, is_oof, label_sids in (
            ("oof", oo, True, train_site_ids),
            ("val", va, False, val_site_ids),
            ("test", te, False, None),  # Note: test candidates carry NO ground-truth labels in cache!
        ):
            for esrc, emode, rcent in (
                ("box10", "local_max", 0.0),
                ("box10", "prominence", 0.0),
                ("box10", "local_max", 2.5),
                ("multiscale_union", "local_max", 0.0),
            ):
                if part_name == "test" and emode != "local_max":
                    continue
                if part_name == "test" and rcent > 0:
                    continue
                tag = f"{esrc}_{emode}{'_c25' if rcent > 0 else ''}"
                p_file = pool_dir / f"f{fold}_s{seed}_{part_name}_{tag}.pkl"
                if p_file.exists():
                    cdf = pd.read_pickle(p_file)
                else:
                    cdf = extract_candidate_features(
                        df_src, sites, is_oof=is_oof, extract_source=esrc,
                        extract_mode=emode, min_peak_dist_m=3.0, refine_centroid_m=rcent, speed_reg_params=spd_params,
                    )
                    if part_name == "oof":
                        # Attach inner_fold index from source windows cleanly (nearest window in run)
                        in_map = []
                        for row in cdf.itertuples(index=False):
                            w_r = df_src.loc[df_src["run_id"].eq(row.run_id)]
                            wi = int(np.argmin(np.abs(w_r["chainage_m"].to_numpy(float) - row.chainage_m)))
                            in_map.append(int(w_r["inner_fold"].iloc[wi]))
                        cdf["inner_fold"] = in_map
                    if label_sids is not None:
                        cdf = label_candidates_strict_train_only(cdf, sites, train_site_ids=label_sids)
                    cdf.to_pickle(p_file)
                bundle[f"{part_name}__{tag}"] = cdf
        pools[(fold, seed)] = bundle

    # Phase C1 comparison across extraction configs strictly on DEV (val + oof)
    for tag, src_lbl, mode_lbl in (
        ("box10_local_max", "box10", "local_max"),
        ("box10_prominence", "box10", "prominence"),
        ("box10_local_max_c25", "box10", "local_max_centroid2.5m"),
        ("multiscale_union_local_max", "multiscale_union", "local_max"),
    ):
        v_k1, v_k3e, v_o, oo_k3, oo_k5, oo_o, c_v, c_oo = 0, 0, 0, 0, 0, 0, 0, 0
        for (fold, seed), b in pools.items():
            oo_src = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
            va_src = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
            sites_tr = sites.loc[sites["id"].isin(set(oo_src.loc[oo_src["label"].eq(1) & oo_src["eligible_supervised"], "site_id"].dropna().astype(int)))].copy()
            sites_va = sites.loc[sites["id"].isin(set(va_src.loc[va_src["label"].eq(1) & va_src["eligible_supervised"], "site_id"].dropna().astype(int)))].copy()
            vc = b[f"val__{tag}"]
            oc = b[f"oof__{tag}"]
            c_v += len(vc); c_oo += len(oc)
            m1 = compute_candidate_ranking_metrics(vc, "det_soft_box10", sites_va, budget=1)
            m3 = compute_candidate_ranking_metrics(vc, "det_soft_box10", sites_va, budget=3)
            mo3 = compute_candidate_ranking_metrics(oc, "det_soft_box10", sites_tr, budget=3)
            mo5 = compute_candidate_ranking_metrics(oc, "det_soft_box10", sites_tr, budget=5)
            v_k1 += m1["greedy_hits"]; v_o += m1["opportunities"]
            v_k3e += m3["exact_hits"]
            oo_k3 += mo3["greedy_hits"]; oo_o += mo3["opportunities"]
            oo_k5 += mo5["greedy_hits"]
        extract_rows.append(
            dict(
                extractor=tag,
                source=src_lbl,
                mode=mode_lbl,
                val_candidates=c_v,
                oof_candidates=c_oo,
                val_k1_hits=v_k1,
                val_k1_opps=v_o,
                val_k3_exact=v_k3e,
                oof_k3_greedy=oo_k3,
                oof_k3_opps=oo_o,
                oof_k5_greedy=oo_k5,
            )
        )

    # Dataset statistics (oof & val summary across seed=42 deduplicated runs)
    stat_rows = []
    for f in FOLDS:
        oc = pools[(f, 42)]["oof__box10_local_max"]
        vc = pools[(f, 42)]["val__box10_local_max"]
        stat_rows.append(
            dict(
                fold=f,
                oof_runs=int(oc["run_id"].nunique()),
                oof_candidates=int(len(oc)),
                oof_pos_le5m=int((oc["cand_label"] == 1).sum()),
                oof_ambig_5_18m=int((oc["cand_label"] == -1).sum()),
                oof_bg_gt18m=int((oc["cand_label"] == 0).sum()),
                val_runs=int(vc["run_id"].nunique()),
                val_candidates=int(len(vc)),
                val_pos_le5m=int((vc["cand_label"] == 1).sum()),
            )
        )
    return pools, pd.DataFrame(extract_rows), pd.DataFrame(stat_rows)


def run_double_disjoint_dev_eval(
    pools: dict,
    sites: pd.DataFrame,
    *,
    tag: str,
    score_fn,
) -> dict[str, float]:
    """Evaluate a scoring / fitting pipeline using 100% double-disjoint inner OOF + outer_val (ZERO test access)."""
    v1_h = v1_o = v3g_h = v3e_h = 0
    o3g_h = o3e_h = o3_o = o5g_h = 0
    v1_maes, o3_maes, r3s, r5s, r10s, mrrs = [], [], [], [], [], []
    oof_site_h = {i: 0 for i in range(1, 10)}
    oof_site_o = {i: 0 for i in range(1, 10)}
    spd_hits = {"slow_20": 0, "slow_20_o": 0, "fast_gt20": 0, "fast_gt20_o": 0}
    dir_hits = {"AtoB": 0, "AtoB_o": 0, "BtoA": 0, "BtoA_o": 0}

    for (fold, seed), b in pools.items():
        oc = b[f"oof__{tag}"].copy()
        vc = b[f"val__{tag}"].copy()
        train_sids = set(oc.loc[oc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int))
        val_sids = set(vc.loc[vc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int))
        sites_tr = sites.loc[sites["id"].isin(train_sids)].copy()
        sites_va = sites.loc[sites["id"].isin(val_sids)].copy()

        # Score outer_val strictly using outer_train candidates (zero val/test exposure)
        va_scores = score_fn(oc, vc, seed)
        vc["_score"] = va_scores

        # Score inner_oof candidates via STRICT complement double-disjoint fold (3 - k):
        # inner_fold 0=(r0,s0) <-> 3=(r1,s1), 1=(r0,s1) <-> 2=(r1,s0): ZERO shared runs AND ZERO shared sites!
        oo_scores = np.zeros(len(oc), dtype=float)
        for k in (0, 1, 2, 3):
            comp = 3 - k
            m_te = oc["inner_fold"].to_numpy(int) == k
            m_tr = oc["inner_fold"].to_numpy(int) == comp
            if m_te.any():
                oo_scores[m_te] = score_fn(oc.loc[m_tr].reset_index(drop=True), oc.loc[m_te].reset_index(drop=True), seed)
        oc["_score"] = oo_scores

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
        for lst, key in ((r3s, "recall_at_3"), (r5s, "recall_at_5"), (r10s, "recall_at_10"), (mrrs, "mrr")):
            if np.isfinite(mo3[key]): lst.append(mo3[key])

        # Speed/dir strata and site breakdown on inner OOF K=3 (strictly train sites only!)
        _, srows = evaluate_candidate_referrals(oc.assign(_eval_sc=oo_scores), "_eval_sc", sites_tr, budget=3, tolerance_m=5.0, selectors=("greedy",))
        run_meta = oc.drop_duplicates("run_id").set_index("run_id")
        for r in srows:
            sid = int(r["site_id"])
            oof_site_h[sid] += int(r["matched"])
            oof_site_o[sid] += 1
            rm = run_meta.loc[r["run_id"]]
            sk = "slow_20" if float(rm["rel_speed_kmh"]) <= 20.5 else "fast_gt20"
            spd_hits[sk] += int(r["matched"]); spd_hits[sk + "_o"] += 1
            dk = str(rm["direction"])
            dir_hits[dk] += int(r["matched"]); dir_hits[dk + "_o"] += 1

    return dict(
        val_k1_hits=v1_h,
        val_k1_opps=v1_o,
        val_k1_mae_m=round(float(np.mean(v1_maes)), 4) if v1_maes else np.nan,
        val_k3_greedy=v3g_h,
        val_k3_exact=v3e_h,
        oof_k3_greedy=o3g_h,
        oof_k3_exact=o3e_h,
        oof_k3_opps=o3_o,
        oof_k3_mae_m=round(float(np.mean(o3_maes)), 4) if o3_maes else np.nan,
        oof_k5_greedy=o5g_h,
        oof_recall_at_3=round(float(np.mean(r3s)), 4) if r3s else np.nan,
        oof_recall_at_5=round(float(np.mean(r5s)), 4) if r5s else np.nan,
        oof_recall_at_10=round(float(np.mean(r10s)), 4) if r10s else np.nan,
        oof_mrr=round(float(np.mean(mrrs)), 4) if mrrs else np.nan,
        oof_slow_rate=round(spd_hits["slow_20"] / max(1, spd_hits["slow_20_o"]), 4),
        oof_fast_rate=round(spd_hits["fast_gt20"] / max(1, spd_hits["fast_gt20_o"]), 4),
        oof_atob_rate=round(dir_hits["AtoB"] / max(1, dir_hits["AtoB_o"]), 4),
        oof_btoa_rate=round(dir_hits["BtoA"] / max(1, dir_hits["BtoA_o"]), 4),
        oof_per_site=";".join(f"{s}:{oof_site_h[s]}/{oof_site_o[s]}" for s in range(1, 10) if oof_site_o[s] > 0),
    )


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    pools, c1_df, cstats_df = build_and_cache_candidate_pools(sites)
    write_csv_lf(EVIDENCE_DIR / "phase_c_extraction_dev.csv", c1_df)
    write_csv_lf(EVIDENCE_DIR / "phase_c_dataset_stats.csv", cstats_df)

    # Phase D: Nonlearned Controls vs Learned Candidate Rankers on PHYSICS_ONLY_CANDIDATE_FEATURES (double-disjoint!)
    print("Running Phase D: Nonlearned & Learned Candidate Ranking (DEV double-disjoint)...", flush=True)
    d_specs = [
        ("D1_nonlearned", "ref50_det_soft_box10", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("D1_nonlearned", "prominence_only", lambda tr, te, s: te["morph_prominence_40m"].to_numpy(float)),
        ("D1_nonlearned", "local_raw_r0_only", lambda tr, te, s: te["det_soft_raw_r0"].to_numpy(float)),
        ("D1_nonlearned", "peak_area_20m_only", lambda tr, te, s: te["morph_area_20m"].to_numpy(float)),
        (
            "D1_nonlearned",
            "rank_blend_det_prom_phys",
            lambda tr, te, s: (
                0.50 * te.groupby("run_id")["det_soft_box10"].rank(pct=True).to_numpy(float)
                + 0.25 * te.groupby("run_id")["morph_prominence_40m"].rank(pct=True).to_numpy(float)
                + 0.25 * te.groupby("run_id")["phys_mad_contrast_ratio"].rank(pct=True).to_numpy(float)
            ),
        ),
        ("D2_learned", "logreg_l2_cand_phys", lambda tr, te, s: ClassifierCandidateRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, kind="logreg", c_reg=0.25, seed=s).fit(tr).score(te)),
        ("D2_learned", "pairwise_linear_ranker", lambda tr, te, s: PairwiseLogisticRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, c_reg=0.25, seed=s).fit(tr).score(te)),
        ("D2_learned", "listwise_linear_ranker", lambda tr, te, s: ListwiseLinearRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, lr=0.05, l2=0.05, epochs=100, seed=s).fit(tr).score(te)),
        ("D2_learned", "hgb_shallow_cand_cls", lambda tr, te, s: ClassifierCandidateRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, kind="hgb", seed=s).fit(tr).score(te)),
        (
            "D4_residual",
            "res25_pairwise_linear",
            lambda tr, te, s: residual_blend_score(
                te["det_soft_box10"].to_numpy(float),
                PairwiseLogisticRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, c_reg=0.25, seed=s).fit(tr).score(te),
                alpha=0.25,
            ),
        ),
        (
            "D4_residual",
            "res25_listwise_linear",
            lambda tr, te, s: residual_blend_score(
                te["det_soft_box10"].to_numpy(float),
                ListwiseLinearRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, lr=0.05, l2=0.05, epochs=100, seed=s).fit(tr).score(te),
                alpha=0.25,
            ),
        ),
        (
            "D4_residual",
            "res25_hgb_shallow",
            lambda tr, te, s: residual_blend_score(
                te["det_soft_box10"].to_numpy(float),
                ClassifierCandidateRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, kind="hgb", seed=s).fit(tr).score(te),
                alpha=0.25,
            ),
        ),
    ]
    d_rows = []
    for stage, name, fn in d_specs:
        res = run_double_disjoint_dev_eval(pools, sites, tag="box10_local_max", score_fn=fn)
        res.update(stage=stage, model_name=name)
        d_rows.append(res)
    write_csv_lf(EVIDENCE_DIR / "phase_d_ranking_dev.csv", pd.DataFrame(d_rows))

    # Phase E: Adaptive Peak-Preserving Spatial Scales (DEV only)
    print("Running Phase E: Adaptive Peak-Preserving Spatial Scales (DEV)...", flush=True)
    def _adaptive_sharp_blend(tr, te, s):
        # Train threshold on narrow_to_broad ratio to upweight box5 toward sharp peaks without heldout peeking
        pos = tr.loc[tr["cand_label"] == 1, "morph_narrow_to_broad"]
        tau = float(np.quantile(pos, 0.75)) if len(pos) > 4 else 1.25
        n2b = te["morph_narrow_to_broad"].to_numpy(float)
        w5 = 1.0 / (1.0 + np.exp(-np.clip((n2b - tau) / 0.15, -20.0, 20.0)))
        w5 = 0.5 * w5
        return (1.0 - w5) * te["det_soft_box10"].to_numpy(float) + w5 * te["det_soft_box5"].to_numpy(float)

    e_specs = [
        ("scale_r0_raw", "box10_local_max", lambda tr, te, s: te["det_soft_raw_r0"].to_numpy(float)),
        ("scale_r3_narrow", "box10_local_max", lambda tr, te, s: te["det_soft_box3"].to_numpy(float)),
        ("scale_r5_interm", "box10_local_max", lambda tr, te, s: te["det_soft_box5"].to_numpy(float)),
        ("scale_r10_ref50", "box10_local_max", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("scale_r15_broad", "box10_local_max", lambda tr, te, s: te["det_soft_box15"].to_numpy(float)),
        ("multiscale_max_5_10", "box10_local_max", lambda tr, te, s: np.maximum(te["det_soft_box5"].to_numpy(float), te["det_soft_box10"].to_numpy(float))),
        ("morph_adaptive_box5_10", "box10_local_max", _adaptive_sharp_blend),
        ("multiscale_union_det10", "multiscale_union_local_max", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("multiscale_union_max5_10", "multiscale_union_local_max", lambda tr, te, s: np.maximum(te["det_soft_box5"].to_numpy(float), te["det_soft_box10"].to_numpy(float))),
        (
            "multiscale_union_res25_pairwise",
            "multiscale_union_local_max",
            lambda tr, te, s: residual_blend_score(
                te["det_soft_box10"].to_numpy(float),
                PairwiseLogisticRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, c_reg=0.25, seed=s).fit(tr).score(te),
                alpha=0.25,
            ),
        ),
    ]
    e_rows = []
    for ename, tname, fn in e_specs:
        res = run_double_disjoint_dev_eval(pools, sites, tag=tname, score_fn=fn)
        res.update(spatial_method=ename, extractor=tname)
        e_rows.append(res)
    write_csv_lf(EVIDENCE_DIR / "phase_e_adaptive_spatial_dev.csv", pd.DataFrame(e_rows))

    # Phase F: Nuisance Rejection Feature Families (on PairwiseLogisticRanker + res25 blend)
    print("Running Phase F: Physics Nuisance Rejection Controls (DEV)...", flush=True)
    f_no_ch2 = [f for f in PHYSICS_ONLY_CANDIDATE_FEATURES if f != "phys_ch2_iqr"]
    f_speed_clean = [f for f in f_no_ch2 if f not in ("phys_iqr_no_ch2_mean", "phys_mad_mean", "rel_speed_kmh")]
    f_groups = [
        ("physics_all_41", PHYSICS_ONLY_CANDIDATE_FEATURES),
        ("drop_ch2_iqr_40", f_no_ch2),
        ("speed_residual_invariant_37", f_speed_clean),
        ("streaming_safe_38", STREAMING_SAFE_FEATURES),
        ("morphology_plus_detector_only", DETECTOR_FEATURES[:6] + DETECTOR_FEATURES[10:] + MORPHOLOGY_FEATURES),
    ]
    f_rows = []
    for fname, fcols in f_groups:
        res_pure = run_double_disjoint_dev_eval(
            pools, sites, tag="box10_local_max",
            score_fn=lambda tr, te, s, fc=fcols: PairwiseLogisticRanker(fc, c_reg=0.25, seed=s).fit(tr).score(te),
        )
        res_pure.update(feature_family=fname, scoring="pure_ranker", n_features=len(fcols))
        f_rows.append(res_pure)
        res_res = run_double_disjoint_dev_eval(
            pools, sites, tag="box10_local_max",
            score_fn=lambda tr, te, s, fc=fcols: residual_blend_score(
                te["det_soft_box10"].to_numpy(float),
                PairwiseLogisticRanker(fc, c_reg=0.25, seed=s).fit(tr).score(te),
                alpha=0.25,
            ),
        )
        res_res.update(feature_family=fname, scoring="res25_blend", n_features=len(fcols))
        f_rows.append(res_res)
    write_csv_lf(EVIDENCE_DIR / "phase_f_nuisance_rejection_dev.csv", pd.DataFrame(f_rows))

    # Phase G: Candidate-Level Fusion (RF-only vs +TCN candidate features)
    print("Running Phase G: Conservative Candidate-Level TCN Fusion (DEV)...", flush=True)
    g_rows = []
    for fname, fcols in (("no_tcn_41", PHYSICS_ONLY_CANDIDATE_FEATURES), ("with_tcn_45", ALL_CANDIDATE_FEATURES)):
        for rname, cls_k in (("pairwise", "pair"), ("listwise", "list"), ("logreg", "log")):
            def _fn(tr, te, s, fc=fcols, rk=cls_k):
                if rk == "pair":
                    m = PairwiseLogisticRanker(fc, c_reg=0.25, seed=s).fit(tr)
                elif rk == "list":
                    m = ListwiseLinearRanker(fc, lr=0.05, l2=0.05, epochs=100, seed=s).fit(tr)
                else:
                    m = ClassifierCandidateRanker(fc, kind="logreg", c_reg=0.25, seed=s).fit(tr)
                return residual_blend_score(te["det_soft_box10"].to_numpy(float), m.score(te), alpha=0.25)

            res = run_double_disjoint_dev_eval(pools, sites, tag="box10_local_max", score_fn=_fn)
            res.update(fusion_arm=f"{rname}_{fname}")
            g_rows.append(res)
    write_csv_lf(EVIDENCE_DIR / "phase_g_candidate_fusion_dev.csv", pd.DataFrame(g_rows))

    # Phase H: Constrained Selection & Utility Selector Controls (DEV)
    print("Running Phase H: Referral Optimization & Diversity Controls (DEV)...", flush=True)
    h_rows = []
    for base_lbl, s_fn in (
        ("det_soft_box10", lambda tr, te, s: te["det_soft_box10"].to_numpy(float)),
        ("res25_pairwise_phys", lambda tr, te, s: residual_blend_score(
            te["det_soft_box10"].to_numpy(float),
            PairwiseLogisticRanker(PHYSICS_ONLY_CANDIDATE_FEATURES, c_reg=0.25, seed=s).fit(tr).score(te),
            alpha=0.25,
        )),
    ):
        for sel_mode in ("greedy_20m", "exact_20m", "density_damped_greedy_20m"):
            v1_h = v1_o = v3_h = v3_o = o3_h = o3_o = 0
            for (fold, seed), b in pools.items():
                oc = b["oof__box10_local_max"].copy()
                vc = b["val__box10_local_max"].copy()
                sites_tr = sites.loc[sites["id"].isin(set(oc.loc[oc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int)))].copy()
                sites_va = sites.loc[sites["id"].isin(set(vc.loc[vc["cand_label"].eq(1), "cand_nearest_site"].dropna().astype(int)))].copy()
                vs = s_fn(oc, vc, seed)
                os_arr = np.zeros(len(oc), dtype=float)
                for k in range(4):
                    m_te = oc["inner_fold"].to_numpy(int) == k
                    m_tr = oc["inner_fold"].to_numpy(int) == (3 - k)
                    os_arr[m_te] = s_fn(oc.loc[m_tr].reset_index(drop=True), oc.loc[m_te].reset_index(drop=True), seed)

                if sel_mode == "density_damped_greedy_20m":
                    # Downweight congested clutter slightly using cluster count within 35m
                    vs = vs / (1.0 + 0.03 * vc["ctx_n_peaks_within_35m"].to_numpy(float))
                    os_arr = os_arr / (1.0 + 0.03 * oc["ctx_n_peaks_within_35m"].to_numpy(float))
                    use_sel = "greedy"
                elif sel_mode == "exact_20m":
                    use_sel = "exact"
                else:
                    use_sel = "greedy"

                ev1, _ = evaluate_candidate_referrals(vc.assign(_sel_sc=vs), "_sel_sc", sites_va, budget=1, selectors=(use_sel,))
                ev3, _ = evaluate_candidate_referrals(vc.assign(_sel_sc=vs), "_sel_sc", sites_va, budget=3, selectors=(use_sel,))
                eo3, _ = evaluate_candidate_referrals(oc.assign(_sel_sc=os_arr), "_sel_sc", sites_tr, budget=3, selectors=(use_sel,))
                v1_h += sum(r["matches"] for r in ev1); v1_o += sum(r["opportunities"] for r in ev1)
                v3_h += sum(r["matches"] for r in ev3); v3_o += sum(r["opportunities"] for r in ev3)
                o3_h += sum(r["matches"] for r in eo3); o3_o += sum(r["opportunities"] for r in eo3)
            h_rows.append(
                dict(
                    base_scorer=base_lbl,
                    selector_policy=sel_mode,
                    val_k1_hits=v1_h,
                    val_k1_opps=v1_o,
                    val_k3_hits=v3_h,
                    val_k3_opps=v3_o,
                    oof_k3_hits=o3_h,
                    oof_k3_opps=o3_o,
                )
            )
    write_csv_lf(EVIDENCE_DIR / "phase_h_selector_utility_dev.csv", pd.DataFrame(h_rows))

    write_json_lf(
        EVIDENCE_DIR / "phase_ch_dev_summary.json",
        {
            "elapsed_seconds": stop_timer(t0),
            "gpu_telemetry": query_gpu_telemetry(),
            "c1_rows": int(len(c1_df)),
            "d_rows": int(len(d_rows)),
            "e_rows": int(len(e_rows)),
            "f_rows": int(len(f_rows)),
            "g_rows": int(len(g_rows)),
            "h_rows": int(len(h_rows)),
        },
    )
    print(f"CPRR Phases C-H completed cleanly in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
