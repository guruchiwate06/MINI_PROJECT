"""Shared core paths, lineage verification, and deterministic PCMC evaluation primitives."""

from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cprr.core import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_CPRR_PRIVATE,
    DEFAULT_WAVEFORMS,
    FOLDS,
    ROBUST18_COLS,
    ROBUST18_COLS_ORDERED,
    SEEDS,
    build_continuous_map,
    compute_multiscale_maps,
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
    support_components,
    write_csv_lf,
    write_json_lf,
)
from cprr.ranking import compute_candidate_ranking_metrics, evaluate_candidate_referrals

REPO_ROOT = Path(__file__).resolve().parents[2]
PCMC_RESEARCH_DIR = REPO_ROOT / "research" / "physics_calibrated_multiscale_consensus"
PCMC_EVIDENCE_DIR = PCMC_RESEARCH_DIR / "evidence"
PCMC_CONFIGS_DIR = PCMC_RESEARCH_DIR / "configs"
PCMC_FIGURES_DIR = PCMC_RESEARCH_DIR / "figures"

DEFAULT_RAW_DATA = Path(os.environ.get("RAILVIVID_RAW_DATA", "E:/Mini-Project/data/Rail-VIVID"))
DEFAULT_PCMC_PRIVATE = Path(
    os.environ.get("PCMC_PRIVATE_DIR", "E:/Mini-Project/data/Rail-VIVID_TrackOT_V2/pcmc_private")
)


def verify_and_freeze_lineage(
    artifacts: Path = DEFAULT_ARTIFACTS,
    waveforms: Path = DEFAULT_WAVEFORMS,
    *,
    check_waveforms: bool = True,
) -> dict[str, Any]:
    """Verify exact SHA-256 hashes of Rail-VIVID artifacts and prepared 2 kHz waveforms."""
    prepared = artifacts / "railvivid_v1"
    wlineage = read_json(waveforms / "waveform_lineage.json")
    ready_sha = sha256_file(prepared / "READY.json")
    if wlineage["prepared_ready_sha256"] != ready_sha:
        raise AssertionError(f"READY.json SHA mismatch: {ready_sha} != {wlineage['prepared_ready_sha256']}")

    waveform_count = len(wlineage["acceleration_sha256"])
    if check_waveforms:
        for run_id, exp_sha in sorted(wlineage["acceleration_sha256"].items()):
            act = sha256_file(waveforms / "runs" / run_id / "acceleration.npy")
            if act != exp_sha:
                raise AssertionError(f"Run waveform SHA mismatch: {run_id}: {act} != {exp_sha}")

    return {
        "prepared_ready_sha256": ready_sha,
        "sites_sha256": sha256_file(prepared / "sites.csv"),
        "windows_sha256": sha256_file(prepared / "windows.csv"),
        "runs_sha256": sha256_file(prepared / "runs.csv"),
        "features_sha256": sha256_file(prepared / "statistics" / "features.csv"),
        "waveform_count": waveform_count,
    }


def load_pcmc_window_splits(fold: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load cached fold/seed splits containing ROBUST18 features and baseline CPRR scores."""
    oo = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
    va = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
    te = pd.read_pickle(DEFAULT_CPRR_PRIVATE / f"fold{fold}_seed{seed}_test.pkl")
    return oo, va, te


def build_support_scaffold(frame: pd.DataFrame, sites: pd.DataFrame, step_m: float = 0.5) -> pd.DataFrame:
    """Build exact observed connected-component scaffold per run_id so EventScorer never undercounts opportunities."""
    cmap = build_continuous_map(frame, np.zeros(len(frame)), sites, kernel="box", radius_m=10.0, step_m=step_m)
    rows = []
    for rid, sub in cmap.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m").reset_index(drop=True)
        lo = sub["support_min_m"].to_numpy(float)
        hi = sub["support_max_m"].to_numpy(float)
        cid = support_components(lo, hi)
        for c in np.unique(cid):
            m = cid == c
            rows.append(dict(run_id=str(rid), comp_min_m=float(lo[m].min()), comp_max_m=float(hi[m].max())))
    return pd.DataFrame(rows)


def attach_support_scaffold(cand_df: pd.DataFrame, scaffold: pd.DataFrame) -> pd.DataFrame:
    """Attach exact connected-component [comp_min_m, comp_max_m] spans to discrete candidate peaks."""
    if len(cand_df) == 0 or len(scaffold) == 0:
        return cand_df.copy()
    cmins, cmaxs = [], []
    for row in cand_df.itertuples(index=False):
        m_sc = scaffold.loc[scaffold["run_id"].eq(str(row.run_id))]
        inside = m_sc.loc[(m_sc["comp_min_m"] <= row.chainage_m + 0.5) & (row.chainage_m - 0.5 <= m_sc["comp_max_m"])]
        if len(inside) > 0:
            cmins.append(float(inside["comp_min_m"].iloc[0]))
            cmaxs.append(float(inside["comp_max_m"].iloc[0]))
        elif len(m_sc) > 0:
            cmins.append(float(m_sc["comp_min_m"].min()))
            cmaxs.append(float(m_sc["comp_max_m"].max()))
        else:
            cmins.append(float(row.chainage_m))
            cmaxs.append(float(row.chainage_m))
    return cand_df.assign(comp_min_m=cmins, comp_max_m=cmaxs)


def evaluate_score_table_modes(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    radius_m: float = 10.0,
    refine_centroid_m: float = 0.0,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
) -> dict[str, Any]:
    """Evaluate continuous score table cleanly across full_grid, local_max peak pool, and peak pool + scaffold."""
    cmap = build_continuous_map(frame, scores, sites, kernel="box", radius_m=radius_m, step_m=0.5)
    scaffold = build_support_scaffold(frame, sites, step_m=0.5)

    # 1) Full 0.5 m grid evaluation (matching run_cprr_phase_ab.py)
    ev_fg, sr_fg = evaluate_referrals(
        cmap, sites, budget=budget, tolerance_m=tolerance_m, min_spacing_m=min_spacing_m, selectors=("greedy", "exact")
    )

    # 2) Peak-pool evaluation using extract_continuous_peaks (with optional centroid refinement)
    pks = extract_continuous_peaks(
        cmap, mode="local_max", min_peak_dist_m=3.0, step_m=0.5, refine_centroid_m=refine_centroid_m
    )
    # Guard against exact duplicate positions after centroid clipping at component edges
    if len(pks):
        pks = (
            pks.assign(_pos_r=pks["chainage_m"].round(6))
            .sort_values(["run_id", "_pos_r", "probability"], ascending=[True, True, False], kind="mergesort")
            .drop_duplicates(subset=["run_id", "_pos_r"], keep="first")
            .drop(columns=["_pos_r"])
            .sort_values(["run_id", "chainage_m"], kind="mergesort")
            .reset_index(drop=True)
        )
    pks_scaff = attach_support_scaffold(pks, scaffold)
    ev_nos, _ = evaluate_candidate_referrals(
        pks,
        "probability",
        sites,
        budget=budget,
        tolerance_m=tolerance_m,
        min_spacing_m=min_spacing_m,
        selectors=("greedy", "exact"),
        support_scaffold=None,
    )
    ev_pk, sr_pk = evaluate_candidate_referrals(
        pks_scaff,
        "probability",
        sites,
        budget=budget,
        tolerance_m=tolerance_m,
        min_spacing_m=min_spacing_m,
        selectors=("greedy", "exact"),
        support_scaffold=scaffold,
    )

    def _agg(ev_list: list[dict[str, Any]], sel: str) -> tuple[int, int, list[float]]:
        rows = [r for r in ev_list if r["selector"] == sel]
        hits = sum(r["matches"] for r in rows)
        opps = sum(r["opportunities"] for r in rows)
        maes = [r["mae_m"] for r in rows if np.isfinite(r["mae_m"])]
        return hits, opps, maes

    fg_g, fg_o, fg_maes_g = _agg(ev_fg, "greedy")
    fg_e, _, fg_maes_e = _agg(ev_fg, "exact")
    pk_ns_g, pk_ns_o, _ = _agg(ev_nos, "greedy")
    pk_ns_e, _, _ = _agg(ev_nos, "exact")
    pk_g, pk_o, pk_maes_g = _agg(ev_pk, "greedy")
    pk_e, _, pk_maes_e = _agg(ev_pk, "exact")

    return {
        "full_grid_greedy": fg_g,
        "full_grid_exact": fg_e,
        "full_grid_opps": fg_o,
        "full_grid_maes_greedy": fg_maes_g,
        "peak_noscaff_greedy": pk_ns_g,
        "peak_noscaff_exact": pk_ns_e,
        "peak_noscaff_opps": pk_ns_o,
        "peak_scaff_greedy": pk_g,
        "peak_scaff_exact": pk_e,
        "peak_scaff_opps": pk_o,
        "peak_scaff_maes_greedy": pk_maes_g,
        "site_rows_fg": sr_fg,
        "site_rows_pk": sr_pk,
        "n_peaks": int(len(pks)),
    }


def eval_multipass_grid_or_peaks(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    passes: int = 2,
    radius_m: float = 10.0,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
    refine_centroid_m: float = 0.0,
    use_peak_pool: bool = True,
) -> tuple[int, int, int]:
    """Evaluate 2-pass or 3-pass common-support mean fusion over either full grid or continuous peak scaffold."""
    from railvivid.repeated import segment_table

    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    base_segs = segment_table(scored, sites, 5.0, 6.0, 18.0, origin_m=0.0)
    run_ids = sorted(base_segs.run_id.unique())
    g_hits = e_hits = opps = 0

    for grp in combinations(run_ids, passes):
        m = frame["run_id"].isin(grp).to_numpy()
        cmap = build_continuous_map(frame.loc[m], np.asarray(scores, dtype=float)[m], sites, kernel="box", radius_m=radius_m, step_m=0.5)
        cmap = cmap.assign(pos_key=cmap["chainage_m"].round(3))
        piv = cmap.groupby("pos_key").filter(lambda g: len(g) == passes)
        if len(piv) == 0:
            continue
        agg = piv.groupby("pos_key", as_index=False).agg(
            chainage_m=("chainage_m", "mean"),
            probability=("probability", "mean"),
            support_min_m=("support_min_m", "max"),
            support_max_m=("support_max_m", "min"),
        ).assign(run_id="+".join(grp))
        if use_peak_pool:
            scaff = build_support_scaffold_from_map(agg)
            pks = extract_continuous_peaks(agg, mode="local_max", min_peak_dist_m=3.0, step_m=0.5, refine_centroid_m=refine_centroid_m)
            pks = attach_support_scaffold(pks, scaff)
            ev, _ = evaluate_candidate_referrals(
                pks, "probability", sites, budget=budget, tolerance_m=tolerance_m, min_spacing_m=min_spacing_m,
                selectors=("greedy", "exact"), support_scaffold=scaff,
            )
        else:
            ev, _ = evaluate_referrals(
                agg, sites, budget=budget, tolerance_m=tolerance_m, min_spacing_m=min_spacing_m, selectors=("greedy", "exact")
            )
        g_hits += sum(r["matches"] for r in ev if r["selector"] == "greedy")
        e_hits += sum(r["matches"] for r in ev if r["selector"] == "exact")
        opps += sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
    return g_hits, e_hits, opps


def build_support_scaffold_from_map(cmap: pd.DataFrame) -> pd.DataFrame:
    """Extract connected-component [comp_min_m, comp_max_m] spans directly from an aligned score map."""
    rows = []
    for rid, sub in cmap.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m").reset_index(drop=True)
        lo = sub["support_min_m"].to_numpy(float)
        hi = sub["support_max_m"].to_numpy(float)
        cid = support_components(lo, hi)
        for c in np.unique(cid):
            m = cid == c
            rows.append(dict(run_id=str(rid), comp_min_m=float(lo[m].min()), comp_max_m=float(hi[m].max())))
    return pd.DataFrame(rows)
