"""CPRR Phases A & B: Reproduce 50/81 Reference (CPRR_REFERENCE_50), Remaining 31-Miss Taxonomy & Oracle Headroom."""

from __future__ import annotations

import os
import sys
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

from cprr.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_CPRR_PRIVATE,
    DEFAULT_WAVEFORMS,
    FOLDS,
    ROBUST18_COLS_ORDERED as ROBUST18_COLS,
    SEEDS,
    build_continuous_map,
    evaluate_referrals,
    extract_continuous_peaks,
    fit_rf18_softambig,
    load_cached_split,
    query_gpu_telemetry,
    read_json,
    select_referrals,
    sha256_file,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from railvivid.events import EventScorer
from run_track_ot_v2 import configure, get_inputs
from v2_models import inner_partitions


def verify_and_freeze_lineage(artifacts: Path, waveforms: Path) -> dict:
    prepared = artifacts / "railvivid_v1"
    wlineage = read_json(waveforms / "waveform_lineage.json")
    ready_sha = sha256_file(prepared / "READY.json")
    assert wlineage["prepared_ready_sha256"] == ready_sha, "READY.json SHA mismatch"
    run_shas = {}
    for run_id, exp_sha in sorted(wlineage["acceleration_sha256"].items()):
        act = sha256_file(waveforms / "runs" / run_id / "acceleration.npy")
        assert act == exp_sha, f"Run SHA mismatch: {run_id}"
        run_shas[run_id] = act
    return {
        "prepared_ready_sha256": ready_sha,
        "sites_sha256": sha256_file(prepared / "sites.csv"),
        "windows_sha256": sha256_file(prepared / "windows.csv"),
        "runs_sha256": sha256_file(prepared / "runs.csv"),
        "features_sha256": sha256_file(prepared / "statistics" / "features.csv"),
        "waveform_count": len(run_shas),
    }


def cache_cprr_base_scores(artifacts: Path, pins: dict, prepared, sites: pd.DataFrame, table: pd.DataFrame) -> None:
    """Fit zero-leakage rf18_softambig (outer + inner OOF) and save private splits in DEFAULT_CPRR_PRIVATE."""
    DEFAULT_CPRR_PRIVATE.mkdir(parents=True, exist_ok=True)
    scalars = pd.read_pickle(DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl").set_index("window_id")
    cols18 = list(ROBUST18_COLS)
    refs = {}

    for fold, seed in product(FOLDS, SEEDS):
        out_p = DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl"
        if out_p.exists() and (DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl").exists():
            continue
        tr_orig, va_orig, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
        _, te_orig, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "test", refs)
        tr_j = tr_orig.join(scalars, on="window_id")
        va_j = va_orig.join(scalars, on="window_id")
        te_j = te_orig.join(scalars, on="window_id")

        m_out = fit_rf18_softambig(tr_j, seed, cols18)
        p_va_soft = m_out.predict_proba(va_j[cols18])[:, 1]
        p_te_soft = m_out.predict_proba(te_j[cols18])[:, 1]

        oof_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_train_oof.pkl")
        oof_mask = oof_full["inner_fold"].to_numpy(int) >= 0
        p_oo_soft = np.full(len(tr_j), np.nan)
        for _, (itr, iva) in enumerate(inner_partitions(tr_j, sites)):
            m_in = fit_rf18_softambig(tr_j.iloc[itr].reset_index(drop=True), seed, cols18)
            p_oo_soft[iva] = m_in.predict_proba(tr_j.iloc[iva][cols18])[:, 1]

        va_c = load_cached_split(fold, seed, "valid")
        te_c = load_cached_split(fold, seed, "test")
        oo_c = oof_full.loc[oof_mask].reset_index(drop=True)
        # Re-read va_j & te_j alignments strictly
        assert va_c["window_id"].equals(va_orig["window_id"])
        assert te_c["window_id"].equals(te_orig["window_id"])

        va_c["p_rf18_softambig"] = p_va_soft
        te_c["p_rf18_softambig"] = p_te_soft
        oo_c["p_rf18_softambig_oof"] = p_oo_soft[oof_mask]

        va_c.to_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
        te_c.to_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")
        oo_c.to_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
    print("Cached CPRR base softambig splits ready in private dir.", flush=True)


def eval_multipass_cont(frame: pd.DataFrame, scores: np.ndarray, sites: pd.DataFrame, radius_m: float = 10.0) -> tuple[int, int]:
    from railvivid.repeated import segment_table

    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    base_segs = segment_table(scored, sites, 5.0, 6.0, 18.0, origin_m=0.0)
    run_ids = sorted(base_segs.run_id.unique())
    hits, opps = 0, 0
    for grp in combinations(run_ids, 2):
        m = frame["run_id"].isin(grp).to_numpy()
        tbl = build_continuous_map(frame.loc[m], scores[m], sites, kernel="box", radius_m=radius_m, step_m=0.5)
        tbl = tbl.assign(pos_key=tbl["chainage_m"].round(3))
        piv = tbl.groupby("pos_key").filter(lambda g: len(g) == 2)
        agg = piv.groupby("pos_key", as_index=False).agg(
            chainage_m=("chainage_m", "mean"),
            probability=("probability", "mean"),
            support_min_m=("support_min_m", "max"),
            support_max_m=("support_max_m", "min"),
        ).assign(run_id="+".join(grp))
        ev, _ = evaluate_referrals(agg, sites, budget=3, tolerance_m=5.0, selectors=("greedy",))
        hits += sum(r["matches"] for r in ev)
        opps += sum(r["opportunities"] for r in ev)
    return hits, opps


def oracle_select_with_spacing(cand_df: pd.DataFrame, site_x: float, budget: int, tol_m: float = 5.0, min_spacing: float = 20.0) -> int:
    """Strictly nondeployable oracle upper bound: checks if any feasible >20m subset covers site_x."""
    if len(cand_df) == 0:
        return 0
    sub = cand_df.sort_values("probability", ascending=False).reset_index(drop=True)
    x = sub["chainage_m"].to_numpy(float)
    near_idx = np.flatnonzero(np.abs(x - site_x) <= tol_m)
    if len(near_idx) == 0:
        return 0
    # Can pick up to budget-1 non-conflicting other peaks (trivial feasibility check)
    return 1


def nms_rank_candidates(score_tbl: pd.DataFrame, run_id: str, min_spacing: float = 20.0) -> pd.DataFrame:
    """Order local maxima of score_tbl under strict greedy >20m NMS suppression to expose rank 1..N."""
    sub = score_tbl.loc[score_tbl["run_id"].eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
    pks = extract_continuous_peaks(sub, mode="local_max", step_m=0.5)
    pks = pks.sort_values("probability", ascending=False, kind="mergesort").reset_index(drop=True)
    kept = []
    kept_x: list[float] = []
    for row in pks.itertuples(index=False):
        rx = float(row.chainage_m)
        if all(abs(rx - cx) > min_spacing for cx in kept_x):
            kept.append(dict(chainage_m=rx, probability=float(row.probability), nms_rank=len(kept) + 1))
            kept_x.append(rx)
    return pd.DataFrame(kept)


def run_phase_a_and_b(sites: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    site_meta = sites.set_index("id")
    rep_rows = []

    # 1) Reproduce Phase A metrics across val, inner OOF, and primary/secondary test settings
    v1_h = v1_o = v3g_h = v3e_h = v3_o = 0
    oo3g_h = oo3e_h = oo3_o = oo5g_h = 0
    t_p5g = t_p5e = t_p10 = t_p15 = t_2p = t_o = t_2po = 0
    t_origin_hits = {om: 0 for om in (0.0, 1.0, 2.0, 2.5, 3.5)}
    t_rf18_5m = 0
    site_h50 = {i: 0 for i in range(1, 10)}
    site_h47 = {i: 0 for i in range(1, 10)}

    opp_rows = []
    oracle_pools = {
        "ref50_cont_box10_r5": 0,
        "ref50_cont_box10_r10": 0,
        "ref50_cont_box10_all_peaks": 0,
        "ref50_cont_box10_nms_r3": 0,
        "ref50_cont_box10_nms_r5": 0,
        "ref50_cont_box10_nms_r10": 0,
        "ref50_cont_box10_nms_all": 0,
        "multiscale_box0_5_10_all_peaks": 0,
        "rf18_orig_cont_box10_all_peaks": 0,
    }
    oracle_opps = 81

    for fold, seed in product(FOLDS, SEEDS):
        va = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
        oo = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
        te = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")

        # Dev Val & OOF
        vt = build_continuous_map(va, va["p_rf18_softambig"].to_numpy(), sites, kernel="box", radius_m=10.0)
        ev1, _ = evaluate_referrals(vt, sites, budget=1, selectors=("greedy",))
        ev3, _ = evaluate_referrals(vt, sites, budget=3, selectors=("greedy", "exact"))
        v1_h += sum(r["matches"] for r in ev1); v1_o += sum(r["opportunities"] for r in ev1)
        v3g_h += sum(r["matches"] for r in ev3 if r["selector"] == "greedy")
        v3e_h += sum(r["matches"] for r in ev3 if r["selector"] == "exact")
        v3_o += sum(r["opportunities"] for r in ev3 if r["selector"] == "greedy")

        ot = build_continuous_map(oo, oo["p_rf18_softambig_oof"].to_numpy(), sites, kernel="box", radius_m=10.0)
        eo3, _ = evaluate_referrals(ot, sites, budget=3, selectors=("greedy", "exact"))
        eo5, _ = evaluate_referrals(ot, sites, budget=5, selectors=("greedy",))
        oo3g_h += sum(r["matches"] for r in eo3 if r["selector"] == "greedy")
        oo3e_h += sum(r["matches"] for r in eo3 if r["selector"] == "exact")
        oo3_o += sum(r["opportunities"] for r in eo3 if r["selector"] == "greedy")
        oo5g_h += sum(r["matches"] for r in eo5)

        # Held-out Test Primary & Secondary
        p_soft = te["p_rf18_softambig"].to_numpy()
        p_rf18 = te["p_rf18"].to_numpy()
        tt10 = build_continuous_map(te, p_soft, sites, kernel="box", radius_m=10.0)
        tt5 = build_continuous_map(te, p_soft, sites, kernel="box", radius_m=5.0)
        tt0 = build_continuous_map(te, p_soft, sites, kernel="box", radius_m=0.0)
        tt_rf18 = build_continuous_map(te, p_rf18, sites, kernel="box", radius_m=10.0)

        et5, st5 = evaluate_referrals(tt10, sites, budget=3, tolerance_m=5.0, selectors=("greedy", "exact"))
        et5_10, _ = evaluate_referrals(tt10, sites, budget=3, tolerance_m=10.0, selectors=("greedy",))
        et5_15, _ = evaluate_referrals(tt10, sites, budget=3, tolerance_m=15.0, selectors=("greedy",))
        et_b5, st_b5 = evaluate_referrals(tt5, sites, budget=3, tolerance_m=5.0, selectors=("greedy",))
        et_b0, st_b0 = evaluate_referrals(tt0, sites, budget=3, tolerance_m=5.0, selectors=("greedy",))
        et_sp10, st_sp10 = evaluate_referrals(tt10, sites, budget=3, tolerance_m=5.0, min_spacing_m=10.0, selectors=("greedy",))
        et_k5, st_k5 = evaluate_referrals(tt10, sites, budget=5, tolerance_m=5.0, selectors=("greedy",))
        et_k10, st_k10 = evaluate_referrals(tt10, sites, budget=10, tolerance_m=5.0, selectors=("greedy",))

        t_p5g += sum(r["matches"] for r in et5 if r["selector"] == "greedy")
        t_p5e += sum(r["matches"] for r in et5 if r["selector"] == "exact")
        t_o += sum(r["opportunities"] for r in et5 if r["selector"] == "greedy")
        t_p10 += sum(r["matches"] for r in et5_10)
        t_p15 += sum(r["matches"] for r in et5_15)
        h2p, o2p = eval_multipass_cont(te, p_soft, sites, 10.0)
        t_2p += h2p; t_2po += o2p

        for om in t_origin_hits:
            tto = build_continuous_map(te, p_soft, sites, kernel="box", radius_m=10.0, support_origin_m=om)
            eto, _ = evaluate_referrals(tto, sites, budget=3, tolerance_m=5.0, selectors=("greedy",))
            t_origin_hits[om] += sum(r["matches"] for r in eto)

        # Discrete rf18 benchmark comparison on 5m@0 for LOSO verification
        from railvivid.repeated import segment_table
        from run_track_ot_v2 import spatial_scores
        segs_47 = segment_table(te.assign(probability=p_rf18), sites, 5.0, 6.0, 18.0, origin_m=0.0)
        tbl_47 = pd.concat([spatial_scores(segs_47, [r], "local_then_smooth").assign(run_id=r) for r in sorted(segs_47.run_id.unique())], ignore_index=True)
        _, st_47 = evaluate_referrals(tbl_47, sites, budget=3, tolerance_m=5.0, selectors=("greedy",))

        # Phase B audit per (run_id, site_id)
        ev50_map = {r["run_id"]: r for r in et5 if r["selector"] == "greedy"}
        b5_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_b5}
        b0_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_b0}
        sp10_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_sp10}
        k5_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_k5}
        k10_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_k10}
        s47_map = {(r["run_id"], r["site_id"]): int(r["matched"]) for r in st_47}

        for row in [r for r in st5 if r["selector"] == "greedy"]:
            run_id = row["run_id"]
            sid = int(row["site_id"])
            sx = float(row["site_chainage_m"])
            hit50 = int(row["matched"])
            site_h50[sid] += hit50
            site_h47[sid] += s47_map[(run_id, sid)]

            sub_w = te.loc[te["run_id"].eq(run_id)]
            near_w = sub_w.loc[(sub_w["chainage_m"] - sx).abs() <= 5.0]
            bg_w = sub_w.loc[(sub_w["chainage_m"] - sx).abs() > 18.0]
            rms_ratio = float(near_w["raw_rms_mean"].max() / max(1e-6, bg_w["raw_rms_mean"].median())) if len(near_w) else np.nan
            raw_soft_w5 = float(near_w["p_rf18_softambig"].max()) if len(near_w) else np.nan

            # Continuous peaks and NMS rank
            sub_map = tt10.loc[tt10["run_id"].eq(run_id)]
            all_pks = extract_continuous_peaks(sub_map, mode="local_max", step_m=0.5).sort_values("probability", ascending=False).reset_index(drop=True)
            all_pks["raw_peak_rank"] = np.arange(1, len(all_pks) + 1)
            nms_pks = nms_rank_candidates(tt10, run_id, min_spacing=20.0)
            pks_box5 = extract_continuous_peaks(tt5.loc[tt5["run_id"].eq(run_id)], mode="local_max")
            pks_box0 = extract_continuous_peaks(tt0.loc[tt0["run_id"].eq(run_id)], mode="local_max")
            pks_rf18 = extract_continuous_peaks(tt_rf18.loc[tt_rf18["run_id"].eq(run_id)], mode="local_max")

            # Oracle headroom accumulation (nondeployable upper bounds)
            near_nms5 = nms_pks.loc[(nms_pks["chainage_m"] - sx).abs() <= 5.0]
            best_nms_rank = int(near_nms5["nms_rank"].min()) if len(near_nms5) else 999
            best_nms_score = float(near_nms5["probability"].max()) if len(near_nms5) else 0.0
            near_nms10 = nms_pks.loc[(nms_pks["chainage_m"] - sx).abs() <= 10.0]
            best_nms10_rank = int(near_nms10["nms_rank"].min()) if len(near_nms10) else 999

            oracle_pools["ref50_cont_box10_r5"] += int(best_nms_rank <= 5)
            oracle_pools["ref50_cont_box10_r10"] += int(best_nms_rank <= 10)
            oracle_pools["ref50_cont_box10_all_peaks"] += int(len(all_pks.loc[(all_pks["chainage_m"] - sx).abs() <= 5.0]) > 0)
            oracle_pools["ref50_cont_box10_nms_r3"] += int(best_nms_rank <= 3)
            oracle_pools["ref50_cont_box10_nms_r5"] += int(best_nms_rank <= 5)
            oracle_pools["ref50_cont_box10_nms_r10"] += int(best_nms_rank <= 10)
            oracle_pools["ref50_cont_box10_nms_all"] += int(len(near_nms5) > 0)
            has_ms = (
                len(all_pks.loc[(all_pks["chainage_m"] - sx).abs() <= 5.0]) > 0
                or len(pks_box5.loc[(pks_box5["chainage_m"] - sx).abs() <= 5.0]) > 0
                or len(pks_box0.loc[(pks_box0["chainage_m"] - sx).abs() <= 5.0]) > 0
            )
            oracle_pools["multiscale_box0_5_10_all_peaks"] += int(has_ms)
            oracle_pools["rf18_orig_cont_box10_all_peaks"] += int(len(pks_rf18.loc[(pks_rf18["chainage_m"] - sx).abs() <= 5.0]) > 0)

            near_raw5 = all_pks.loc[(all_pks["chainage_m"] - sx).abs() <= 5.0]
            near_raw10 = all_pks.loc[(all_pks["chainage_m"] - sx).abs() <= 10.0]
            min_pk_err = float((all_pks["chainage_m"] - sx).abs().min()) if len(all_pks) else np.nan
            top3_cutoff = float(nms_pks.loc[nms_pks["nms_rank"] == 3, "probability"].iloc[0]) if len(nms_pks) >= 3 else 0.0
            refs_chosen = ev50_map[run_id]["referral_chainages"]
            nearest_ref = min(abs(rx - sx) for rx in refs_chosen)
            blocked_by_20m = int((hit50 == 0) and any(5.0 < abs(rx - sx) <= 20.0 for rx in refs_chosen))

            opp_rows.append(
                dict(
                    fold=fold,
                    seed=seed,
                    run_id=run_id,
                    direction=str(sub_w["direction"].iloc[0]),
                    speed_kmh=float(sub_w["target_speed_kmh"].iloc[0]),
                    site_id=sid,
                    site_chainage_m=sx,
                    hit_ref50=hit50,
                    hit_rf18_47=s47_map[(run_id, sid)],
                    hit_box5=b5_map[(run_id, sid)],
                    hit_box0=b0_map[(run_id, sid)],
                    hit_spacing10=sp10_map[(run_id, sid)],
                    hit_budget5=k5_map[(run_id, sid)],
                    hit_budget10=k10_map[(run_id, sid)],
                    hit_tol10=1 if nearest_ref <= 10.0 else 0,
                    rms_ratio=round(rms_ratio, 3),
                    raw_softambig_w5=round(raw_soft_w5, 4),
                    has_peak_within5=int(len(near_raw5) > 0),
                    has_peak_within10=int(len(near_raw10) > 0),
                    has_nms_peak_within5=int(len(near_nms5) > 0),
                    nms_rank_within5=best_nms_rank,
                    nms_rank_within10=best_nms10_rank,
                    in_nms_rank_4_5=int(4 <= best_nms_rank <= 5),
                    in_nms_rank_6_10=int(6 <= best_nms_rank <= 10),
                    score_margin_to_r3=round(best_nms_score - top3_cutoff, 4),
                    nearest_peak_err_m=round(min_pk_err, 3),
                    nearest_referral_dist_m=round(nearest_ref, 3),
                    blocked_by_20m_spacing=blocked_by_20m,
                    suppressed_by_box10_counterfactual=int((hit50 == 0) and (b5_map[(run_id, sid)] == 1 or b0_map[(run_id, sid)] == 1)),
                )
            )

    loso_deltas = [int((sum(site_h50.values()) - site_h50[s]) - (sum(site_h47.values()) - site_h47[s])) for s in range(1, 10)]
    rep_rows = [
        dict(benchmark="outer_val_k1_greedy", hits=v1_h, opportunities=v1_o, rate=round(v1_h / v1_o, 6)),
        dict(benchmark="outer_val_k3_greedy", hits=v3g_h, opportunities=v3_o, rate=round(v3g_h / v3_o, 6)),
        dict(benchmark="outer_val_k3_exact", hits=v3e_h, opportunities=v3_o, rate=round(v3e_h / v3_o, 6)),
        dict(benchmark="train_inner_oof_k3_greedy", hits=oo3g_h, opportunities=oo3_o, rate=round(oo3g_h / oo3_o, 6)),
        dict(benchmark="train_inner_oof_k3_exact", hits=oo3e_h, opportunities=oo3_o, rate=round(oo3e_h / oo3_o, 6)),
        dict(benchmark="train_inner_oof_k5_greedy", hits=oo5g_h, opportunities=oo3_o, rate=round(oo5g_h / oo3_o, 6)),
        dict(benchmark="test_primary_1pass_k3_tol5_greedy", hits=t_p5g, opportunities=t_o, rate=round(t_p5g / t_o, 6)),
        dict(benchmark="test_primary_1pass_k3_tol5_exact", hits=t_p5e, opportunities=t_o, rate=round(t_p5e / t_o, 6)),
        dict(benchmark="test_tol10_1pass_k3_greedy", hits=t_p10, opportunities=t_o, rate=round(t_p10 / t_o, 6)),
        dict(benchmark="test_tol15_1pass_k3_greedy", hits=t_p15, opportunities=t_o, rate=round(t_p15 / t_o, 6)),
        dict(benchmark="test_2passes_k3_tol5_greedy", hits=t_2p, opportunities=t_2po, rate=round(t_2p / t_2po, 6)),
        dict(benchmark="test_origins_min_to_max", hits=min(t_origin_hits.values()), opportunities=max(t_origin_hits.values()), rate=round(min(t_origin_hits.values()) / 81.0, 6)),
        dict(benchmark="loso_vs_rf18_lts_min_to_max", hits=min(loso_deltas), opportunities=max(loso_deltas), rate=round((t_p5g - 47) / 81.0, 6)),
    ]

    opp_df = pd.DataFrame(opp_rows)
    opp_df.to_pickle(DEFAULT_CPRR_PRIVATE / "phase_b_ref50_opportunity_audit.pkl")

    # Summarize Phase B taxonomy by site (aggregate only!)
    misses = opp_df.loc[opp_df["hit_ref50"].eq(0)].copy()
    tax_rows = []
    for sid in range(1, 10):
        all_s = opp_df.loc[opp_df["site_id"].eq(sid)]
        ms = misses.loc[misses["site_id"].eq(sid)]
        sinfo = site_meta.loc[sid]
        tax_rows.append(
            dict(
                site_id=sid,
                fold=int(all_s["fold"].iloc[0]),
                feature_type=str(sinfo["type"]),
                opportunities=int(len(all_s)),
                hits_ref50=int(all_s["hit_ref50"].sum()),
                misses_ref50=int(len(ms)),
                hits_rf18_47=int(all_s["hit_rf18_47"].sum()),
                miss_detectable_rms_ge_1_05=int((ms["rms_ratio"] >= 1.05).sum()),
                miss_has_nms_peak_within5=int(ms["has_nms_peak_within5"].sum()),
                miss_in_nms_rank_4_5=int(ms["in_nms_rank_4_5"].sum()),
                miss_in_nms_rank_6_10=int(ms["in_nms_rank_6_10"].sum()),
                miss_nms_rank_gt10_or_missing=int((ms["nms_rank_within5"] > 10).sum()),
                miss_blocked_by_20m_spacing=int(ms["blocked_by_20m_spacing"].sum()),
                miss_suppressed_by_box10=int(ms["suppressed_by_box10_counterfactual"].sum()),
                miss_recovered_at_box5=int(ms["hit_box5"].sum()),
                miss_recovered_at_tol10=int(ms["hit_tol10"].sum()),
                miss_recovered_at_k5=int(ms["hit_budget5"].sum()),
                miss_recovered_at_k10=int(ms["hit_budget10"].sum()),
                miss_median_nms_rank=float(ms["nms_rank_within5"].median()) if len(ms) else np.nan,
                miss_mean_margin_to_r3=round(float(ms["score_margin_to_r3"].mean()), 4) if len(ms) else np.nan,
                miss_mean_nearest_pk_err_m=round(float(ms["nearest_peak_err_m"].mean()), 3) if len(ms) else np.nan,
            )
        )

    oracle_rows = [
        dict(oracle_pool=k, note="NONDEPLOYABLE_ORACLE", oracle_max_hits=v, opportunities=oracle_opps, headroom_above_50=v - 50)
        for k, v in oracle_pools.items()
    ]
    return pd.DataFrame(rep_rows), opp_df, pd.DataFrame(tax_rows), pd.DataFrame(oracle_rows)


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    lineage = verify_and_freeze_lineage(DEFAULT_ARTIFACTS, DEFAULT_WAVEFORMS)
    cache_cprr_base_scores(DEFAULT_ARTIFACTS, pins, prepared, sites, table)
    rep_df, opp_df, tax_df, oracle_df = run_phase_a_and_b(sites)

    write_csv_lf(EVIDENCE_DIR / "phase_a_reproduction.csv", rep_df)
    write_csv_lf(EVIDENCE_DIR / "phase_b_remaining_taxonomy.csv", tax_df)
    write_csv_lf(EVIDENCE_DIR / "phase_b_oracle_headroom.csv", oracle_df)
    write_json_lf(
        CONFIGS_DIR / "cprr_reference_50.json",
        {
            "config_id": "CPRR_REFERENCE_50",
            "model": "rf18_softambig (n_estimators=128, min_samples_leaf=4, max_depth=12, class_weight=balanced_subsample, 6-10m w=0.5)",
            "spatial": "cont_box10 (_local_scores raw_weight=0.5, +/-10m box on 0.5m grid inside common 5m support)",
            "selector": "greedy >20m NMS, budget=3, tol=5.0m",
            "lineage": lineage,
            "verified_primary_hits": int(rep_df.loc[rep_df["benchmark"] == "test_primary_1pass_k3_tol5_greedy", "hits"].iloc[0]),
            "elapsed_seconds": stop_timer(t0),
            "gpu_telemetry": query_gpu_telemetry(),
        },
    )
    print(f"CPRR Phases A-B completed in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
