"""Phases J & K: Controlled Experiment Ladder (Dev Exps A-F) & Single Frozen Retrospective Replay (Exp G)."""

from __future__ import annotations

import os
import sys
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnosis_common import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_ORIG_CKPT,
    FOLDS,
    SEEDS,
    aggregate_segments,
    evaluate_score_table,
    query_gpu_telemetry,
    select_referrals,
    start_timer,
    stop_timer,
    support_components,
    write_csv_lf,
    write_json_lf,
)
from railvivid.repeated import segment_table
from railvivid.spatial_consensus import _local_scores
from run_phase_abc_localization import build_spatial_table, load_cached
from run_phase_ef_fusion_ranking import (
    extract_all_local_peaks,
    logit_safe,
    per_run_rank,
    sigmoid,
)
from run_track_ot_v2 import configure, fit_rf, get_inputs
from v2_models import inner_partitions


def build_continuous_scores_ext(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
    *,
    kernel: str = "box",
    radius_m: float = 10.0,
    step_m: float = 0.5,
    support_origin_m: float = 0.0,
) -> pd.DataFrame:
    """Strictly target-free unquantized continuous spatial scorer on common observed 5m support bounds."""
    scored = frame.assign(probability=np.asarray(scores, dtype=float))
    base_segs = segment_table(scored, sites, 5.0, 6.0, 18.0, origin_m=support_origin_m)
    run_ids = sorted(base_segs.run_id.unique())
    out_rows = []
    for run_id in run_ids:
        sub_w = scored.loc[scored.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        sub_s = base_segs.loc[base_segs.run_id.eq(run_id)].sort_values("chainage_m").reset_index(drop=True)
        low_s = sub_s["support_min_m"].to_numpy(dtype=float)
        up_s = sub_s["support_max_m"].to_numpy(dtype=float)
        comp_s = support_components(low_s, up_s)
        if len(comp_s) == 0:
            continue

        grid_pts, g_low_pts, g_high_pts = [], [], []
        for c_id in np.unique(comp_s):
            cmask = comp_s == c_id
            cmin, cmax = float(low_s[cmask].min()), float(up_s[cmask].max())
            n_bins = max(1, int(round((cmax - cmin) / step_m)))
            edges = np.linspace(cmin, cmax, n_bins + 1)
            grid_pts.append(0.5 * (edges[:-1] + edges[1:]))
            g_low_pts.append(edges[:-1])
            g_high_pts.append(edges[1:])
        gx = np.concatenate(grid_pts)
        g_low = np.concatenate(g_low_pts)
        g_high = np.concatenate(g_high_pts)

        pos_w = sub_w["chainage_m"].to_numpy(dtype=float)
        prob_w = sub_w["probability"].to_numpy(dtype=float)
        comp_w = support_components(sub_w["support_min_m"].to_numpy(float), sub_w["support_max_m"].to_numpy(float))
        w_local = _local_scores(prob_w[None, :], pos_w, comp_w, raw_weight=0.5)[0]

        dx = gx[:, None] - pos_w[None, :]
        adx = np.abs(dx)
        inside = adx <= radius_m
        if kernel == "box":
            K = inside.astype(float)
        elif kernel == "triangle":
            K = np.where(inside, np.maximum(0.0, 1.0 - adx / radius_m), 0.0)
        elif kernel == "epanechnikov":
            u = np.clip(adx / radius_m, 0.0, 1.0)
            K = np.where(inside, 1.0 - u * u, 0.0)
        elif kernel == "cosine":
            u = np.clip(adx / radius_m, 0.0, 1.0)
            K = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * u)), 0.0)
        elif kernel == "gaussian":
            sig = 0.5 * radius_m
            K = np.where(adx <= 3.0 * sig, np.exp(-0.5 * (dx / sig) ** 2), 0.0)
        else:
            raise ValueError(kernel)

        denom = K.sum(axis=1)
        cscore = np.divide(K @ w_local, denom, out=np.zeros(len(gx)), where=denom > 1e-12)
        cscore = np.clip(np.nan_to_num(cscore, nan=0.0), 0.0, 1.0)
        out_rows.append(
            pd.DataFrame(
                dict(
                    run_id=run_id,
                    chainage_m=gx,
                    probability=cscore,
                    support_min_m=g_low,
                    support_max_m=g_high,
                )
            )
        )
    return pd.concat(out_rows, ignore_index=True) if out_rows else base_segs.iloc[0:0].copy()


def peak_filter_table(score_table: pd.DataFrame) -> np.ndarray:
    """Boolean mask selecting strict local maxima (>= neighbors) within contiguous support per run."""
    mask = np.zeros(len(score_table), dtype=bool)
    ordered = score_table.reset_index()
    for _, sub in ordered.groupby("run_id", sort=False):
        sub_s = sub.sort_values("chainage_m")
        orig_idx = sub_s["index"].to_numpy(int)
        p = sub_s["probability"].to_numpy(float)
        comp = support_components(sub_s["support_min_m"].to_numpy(float), sub_s["support_max_m"].to_numpy(float))
        for i in range(len(p)):
            l_ok = (i == 0) or (comp[i - 1] != comp[i]) or (p[i] >= p[i - 1])
            r_ok = (i == len(p) - 1) or (comp[i + 1] != comp[i]) or (p[i] >= p[i + 1])
            if l_ok and r_ok:
                mask[orig_idx[i]] = True
    return mask


def eval_score_table_ext(
    score_table: pd.DataFrame,
    sites: pd.DataFrame,
    *,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
    peaks_only: bool = False,
    selectors: tuple[str, ...] = ("greedy", "exact"),
) -> tuple[list[dict], list[dict]]:
    from railvivid.events import EventScorer

    event_rows, site_rows = [], []
    site_meta = sites.set_index("id")
    for run_id, sub in score_table.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m", kind="mergesort").reset_index(drop=True)
        cand_mask = peak_filter_table(sub) if peaks_only else None
        for sel in selectors:
            refs = select_referrals(sub, budget, mode=sel, min_spacing_m=min_spacing_m, candidate_mask=cand_mask)
            metrics, locs = EventScorer(refs, sites, tolerance_m=tolerance_m).score(1.0, details=True)
            cov = locs.loc[locs.site_id.notna()]
            errs = cov.loc[cov.status.eq("true_positive"), "error_m"].dropna()
            event_rows.append(
                dict(
                    run_id=str(run_id),
                    selector=sel,
                    matches=int(metrics["true_positive_events"]),
                    opportunities=int(metrics["covered_site_traversals"]),
                    mae_m=float(errs.mean()) if len(errs) else np.nan,
                )
            )
            for row in cov.itertuples(index=False):
                site_rows.append(
                    dict(
                        run_id=str(run_id),
                        selector=sel,
                        site_id=int(row.site_id),
                        matched=int(row.status == "true_positive"),
                        dist_m=float(row.error_m) if pd.notna(row.error_m) else np.nan,
                    )
                )
    return event_rows, site_rows


def summarize_eval(evs: list[dict], srs: list[dict], sel: str) -> dict[str, float]:
    sub_e = [r for r in evs if r["selector"] == sel]
    sub_s = [r for r in srs if r["selector"] == sel]
    ms = [r["mae_m"] for r in sub_e if np.isfinite(r["mae_m"])]
    by_s = {}
    for r in sub_s:
        by_s.setdefault(r["site_id"], []).append(r["matched"])
    return dict(
        hits=sum(r["matches"] for r in sub_e),
        opps=sum(r["opportunities"] for r in sub_e),
        mae_m=float(np.mean(ms)) if ms else np.nan,
        per_site={sid: sum(v) for sid, v in sorted(by_s.items())},
        per_site_opps={sid: len(v) for sid, v in sorted(by_s.items())},
    )


def build_score_map(
    frame: pd.DataFrame,
    probs: np.ndarray,
    sites: pd.DataFrame,
    loc_spec: str,
    *,
    grid_m: float = 5.0,
    origin_m: float = 0.0,
) -> tuple[pd.DataFrame, bool]:
    """Return (score_table, peaks_only_flag) for any named localization spec."""
    if loc_spec == "discrete_5m_lts":
        return build_spatial_table(frame, probs, sites, method="local_then_smooth", grid_m=grid_m, origin_m=origin_m), False
    elif loc_spec == "discrete_5m_lts_peaks":
        return build_spatial_table(frame, probs, sites, method="local_then_smooth", grid_m=grid_m, origin_m=origin_m), True
    elif loc_spec == "cont_box7_5":
        return build_continuous_scores_ext(frame, probs, sites, kernel="box", radius_m=7.5, support_origin_m=origin_m), False
    elif loc_spec == "cont_box10":
        return build_continuous_scores_ext(frame, probs, sites, kernel="box", radius_m=10.0, support_origin_m=origin_m), False
    elif loc_spec == "cont_box10_peaks":
        return build_continuous_scores_ext(frame, probs, sites, kernel="box", radius_m=10.0, support_origin_m=origin_m), True
    elif loc_spec == "cont_box12_5":
        return build_continuous_scores_ext(frame, probs, sites, kernel="box", radius_m=12.5, support_origin_m=origin_m), False
    elif loc_spec == "cont_cosine10":
        return build_continuous_scores_ext(frame, probs, sites, kernel="cosine", radius_m=10.0, support_origin_m=origin_m), False
    elif loc_spec == "cont_cosine10_peaks":
        return build_continuous_scores_ext(frame, probs, sites, kernel="cosine", radius_m=10.0, support_origin_m=origin_m), True
    elif loc_spec == "cont_epanech10":
        return build_continuous_scores_ext(frame, probs, sites, kernel="epanechnikov", radius_m=10.0, support_origin_m=origin_m), False
    elif loc_spec == "cont_tri10":
        return build_continuous_scores_ext(frame, probs, sites, kernel="triangle", radius_m=10.0, support_origin_m=origin_m), False
    elif loc_spec == "cont_gauss10":
        return build_continuous_scores_ext(frame, probs, sites, kernel="gaussian", radius_m=10.0, support_origin_m=origin_m), False
    raise ValueError(loc_spec)


def fit_dev_models_once(artifacts: Path, pins: dict, prepared, sites: pd.DataFrame, table: pd.DataFrame, cols66: list[str]) -> dict:
    """Fit all candidate classical/weak-label models on outer train->(val,test) & inner OOF across 9 fold-seeds."""
    scalars = pd.read_pickle(DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl").set_index("window_id")
    cols18 = [c for c in scalars.columns if c.startswith("channel")]
    cols_mad_ent12 = [c for c in cols18 if c.endswith("_mad") or c.endswith("_entropy")]
    cols_high6 = [f"Channel{ch}_band_energy_high" for ch in range(1, 7)]
    cols_mad_ent_high18 = cols_mad_ent12 + cols_high6

    refs = {}
    bundles = {}
    print("Preparing cached dev/test score tables across 9 fold-seeds...", flush=True)
    for fold, seed in product(FOLDS, SEEDS):
        tr_orig, va_orig, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
        _, te_orig, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "test", refs)
        tr_j = tr_orig.join(scalars, on="window_id")
        va_j = va_orig.join(scalars, on="window_id")
        te_j = te_orig.join(scalars, on="window_id")

        va_cached = load_cached(fold, seed, "valid")
        te_cached = load_cached(fold, seed, "test")
        # Re-load full train_oof without filtering yet, or use inner_fold>=0 mask cleanly
        oof_full = pd.read_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_train_oof.pkl")
        oof_mask = oof_full["inner_fold"].to_numpy(int) >= 0

        def _fit_hgb(sub_tr, fcols, sd):
            elig = sub_tr["eligible_supervised"].to_numpy(bool) & sub_tr["label"].isin((0, 1)).to_numpy()
            clf = HistGradientBoostingClassifier(
                max_depth=5, min_samples_leaf=20, max_iter=100, learning_rate=0.05,
                l2_regularization=1.0, class_weight="balanced", random_state=sd,
            )
            clf.fit(sub_tr.loc[elig, fcols], sub_tr.loc[elig, "label"])
            return clf

        def _fit_rf_soft(sub_tr, fcols, sd):
            dx = sub_tr["site_distance_m"].to_numpy(float)
            y_o = sub_tr["label"].to_numpy(int)
            el = sub_tr["eligible_supervised"].to_numpy(bool) & np.isin(y_o, (0, 1))
            amb = (dx > 6.0) & (dx <= 10.0)
            w = np.ones(len(sub_tr), dtype=float)
            w[amb] = 0.5
            ny = y_o.copy()
            ny[amb] = 1
            nel = el | amb
            from v2_models import make_rf
            m = make_rf(sd)
            m.fit(sub_tr.loc[nel, fcols], ny[nel], sample_weight=w[nel])
            return m

        def _run_model(fitter, fcols):
            m_out = fitter(tr_j, fcols, seed)
            p_va = m_out.predict_proba(va_j[fcols])[:, 1]
            p_te = m_out.predict_proba(te_j[fcols])[:, 1]
            p_oo = np.full(len(tr_j), np.nan)
            for _, (itr, iva) in enumerate(inner_partitions(tr_j, sites)):
                m_in = fitter(tr_j.iloc[itr], fcols, seed)
                p_oo[iva] = m_in.predict_proba(tr_j.iloc[iva][fcols])[:, 1]
            return p_va, p_oo[oof_mask], p_te

        def _fit_rf_only(sub_tr, fcols, sd):
            return fit_rf(sub_tr, fcols, sd)[0]

        p_va_me12, p_oo_me12, p_te_me12 = _run_model(_fit_rf_only, cols_mad_ent12)
        p_va_meh18, p_oo_meh18, p_te_meh18 = _run_model(_fit_rf_only, cols_mad_ent_high18)
        p_va_hgb18, p_oo_hgb18, p_te_hgb18 = _run_model(_fit_hgb, cols18)
        p_va_hgb12, p_oo_hgb12, p_te_hgb12 = _run_model(_fit_hgb, cols_mad_ent12)
        p_va_rf18_soft, p_oo_rf18_soft, p_te_rf18_soft = _run_model(_fit_rf_soft, cols18)

        oof_sub = oof_full.loc[oof_mask].reset_index(drop=True)
        # Precompute exact conservative blends for cached predictions
        def _extra_cols(df_in, p_hgb18, p_me12, p_meh18, p_hgb12, p_soft):
            rf_col = "p_rf18_oof" if "p_rf18_oof" in df_in.columns else "p_rf18"
            tcn_col = "p_tcn_narrow_e8_oof" if "p_tcn_narrow_e8_oof" in df_in.columns else "p_tcn_narrow_e8"
            p_rf = df_in[rf_col].to_numpy(float)
            p_tcn = df_in[tcn_col].to_numpy(float)
            out = {
                "p_rf18": p_rf,
                "p_blend25_narrow": 0.75 * p_rf + 0.25 * p_tcn,
                "p_logit_blend25": sigmoid(0.75 * logit_safe(p_rf) + 0.25 * logit_safe(p_tcn)),
                "p_rank_blend25": 0.75 * per_run_rank(df_in, p_rf) + 0.25 * per_run_rank(df_in, p_tcn),
                "p_mad_ent12": p_me12,
                "p_mad_ent_high18": p_meh18,
                "p_hgb18": p_hgb18,
                "p_hgb12": p_hgb12,
                "p_rf18_hgb18_ens": 0.5 * p_rf + 0.5 * p_hgb18,
                "p_rf18_softambig": p_soft,
            }
            if "p_archive_blend" in df_in.columns:
                out["p_archive_blend"] = df_in["p_archive_blend"].to_numpy(float)
            return out

        bundles[(fold, seed)] = {
            "val_df": va_cached,
            "oof_df": oof_sub,
            "test_df": te_cached,
            "val_scores": _extra_cols(va_cached, p_va_hgb18, p_va_me12, p_va_meh18, p_va_hgb12, p_va_rf18_soft),
            "oof_scores": _extra_cols(oof_sub, p_oo_hgb18, p_oo_me12, p_oo_meh18, p_oo_hgb12, p_oo_rf18_soft),
            "test_scores": _extra_cols(te_cached, p_te_hgb18, p_te_me12, p_te_meh18, p_te_hgb12, p_te_rf18_soft),
        }
    return bundles


def eval_dev_arm(bundles: dict, sites: pd.DataFrame, model_key: str, loc_spec: str) -> dict:
    """Evaluate a (model_key, loc_spec) arm strictly on outer_val (K=1,3) and train_inner_oof (K=3,5)."""
    v_k1_h, v_k1_o, v_k1_m = 0, 0, []
    v_k3g_h, v_k3e_h, v_k3_o = 0, 0, 0
    o_k3g_h, o_k3e_h, o_k3_o, o_k3g_m = 0, 0, 0, []
    o_k5g_h, o_k5g_o = 0, 0
    oof_site_hits = {i: 0 for i in range(1, 10)}
    oof_site_opps = {i: 0 for i in range(1, 10)}

    for (fold, seed), b in bundles.items():
        va_df, oof_df = b["val_df"], b["oof_df"]
        p_va = b["val_scores"][model_key]
        p_oo = b["oof_scores"][model_key]

        vt, pk_only = build_score_map(va_df, p_va, sites, loc_spec)
        ot, _ = build_score_map(oof_df, p_oo, sites, loc_spec)

        ev1, _ = eval_score_table_ext(vt, sites, budget=1, peaks_only=pk_only, selectors=("greedy",))
        ev3, _ = eval_score_table_ext(vt, sites, budget=3, peaks_only=pk_only, selectors=("greedy", "exact"))
        s1 = summarize_eval(ev1, [], "greedy")
        s3g = summarize_eval(ev3, [], "greedy")
        s3e = summarize_eval(ev3, [], "exact")
        v_k1_h += s1["hits"]; v_k1_o += s1["opps"]
        if np.isfinite(s1["mae_m"]): v_k1_m.append(s1["mae_m"])
        v_k3g_h += s3g["hits"]; v_k3e_h += s3e["hits"]; v_k3_o += s3g["opps"]

        eo3, so3 = eval_score_table_ext(ot, sites, budget=3, peaks_only=pk_only, selectors=("greedy", "exact"))
        eo5, _ = eval_score_table_ext(ot, sites, budget=5, peaks_only=pk_only, selectors=("greedy",))
        so3g = summarize_eval(eo3, so3, "greedy")
        so3e = summarize_eval(eo3, [], "exact")
        so5g = summarize_eval(eo5, [], "greedy")
        o_k3g_h += so3g["hits"]; o_k3e_h += so3e["hits"]; o_k3_o += so3g["opps"]
        if np.isfinite(so3g["mae_m"]): o_k3g_m.append(so3g["mae_m"])
        o_k5g_h += so5g["hits"]; o_k5g_o += so5g["opps"]
        for sid, h in so3g["per_site"].items():
            oof_site_hits[sid] += h
            oof_site_opps[sid] += so3g["per_site_opps"][sid]

    return dict(
        model_key=model_key,
        localization=loc_spec,
        val_k1_hits=v_k1_h,
        val_k1_opps=v_k1_o,
        val_k1_mae_m=round(float(np.mean(v_k1_m)), 4) if v_k1_m else np.nan,
        val_k3_greedy=v_k3g_h,
        val_k3_exact=v_k3e_h,
        oof_k3_greedy=o_k3g_h,
        oof_k3_exact=o_k3e_h,
        oof_k3_opps=o_k3_o,
        oof_k3_mae_m=round(float(np.mean(o_k3g_m)), 4) if o_k3g_m else np.nan,
        oof_k5_greedy=o_k5g_h,
        oof_k3_per_site=";".join(f"{s}:{oof_site_hits[s]}/{oof_site_opps[s]}" for s in range(1, 10)),
        _oof_site_hits=oof_site_hits,
    )


def eval_multipass(
    frame: pd.DataFrame, probs: np.ndarray, sites: pd.DataFrame, loc_spec: str, n_passes: int = 2
) -> tuple[int, int]:
    """Evaluate all pass combinations (itertools.combinations(run_ids, n_passes)) on common support."""
    from itertools import combinations
    from run_track_ot_v2 import spatial_scores

    scored = frame.assign(probability=np.asarray(probs, dtype=float))
    base_segs = segment_table(scored, sites, 5.0, 6.0, 18.0, origin_m=0.0)
    run_ids = sorted(base_segs.run_id.unique())
    pairs = [list(c) for c in combinations(run_ids, n_passes)]
    pk_only = loc_spec.endswith("_peaks")
    hits, opps = 0, 0
    for grp in pairs:
        if not loc_spec.startswith("cont_"):
            agg = spatial_scores(base_segs, grp, "local_then_smooth").assign(run_id="+".join(grp))
        else:
            sub_f = frame.loc[frame["run_id"].isin(grp)].copy()
            sub_p = probs[frame["run_id"].isin(grp)]
            tbl, pk_only = build_score_map(sub_f, sub_p, sites, loc_spec)
            tbl = tbl.assign(pos_key=tbl["chainage_m"].round(3))
            piv = tbl.groupby("pos_key").filter(lambda g: len(g) == len(grp))
            agg = piv.groupby("pos_key", as_index=False).agg(
                chainage_m=("chainage_m", "mean"),
                probability=("probability", "mean"),
                support_min_m=("support_min_m", "max"),
                support_max_m=("support_max_m", "min"),
            ).assign(run_id="+".join(grp))
        ev, _ = eval_score_table_ext(agg, sites, budget=3, peaks_only=pk_only, selectors=("greedy",))
        hits += sum(r["matches"] for r in ev)
        opps += sum(r["opportunities"] for r in ev)
    return hits, opps


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    bundles = fit_dev_models_once(DEFAULT_ARTIFACTS, pins, prepared, sites, table, cols66)

    # Preregistered Experiments A-E on Development ONLY
    dev_candidates = [
        # Baseline comparators
        ("A_base", "p_rf18", "discrete_5m_lts"),
        ("A_base", "p_blend25_narrow", "discrete_5m_lts"),
        # Exp A: Continuous & Peak Localization on rf18
        ("A_loc", "p_rf18", "discrete_5m_lts_peaks"),
        ("A_loc", "p_rf18", "cont_box7_5"),
        ("A_loc", "p_rf18", "cont_box10"),
        ("A_loc", "p_rf18", "cont_box10_peaks"),
        ("A_loc", "p_rf18", "cont_box12_5"),
        ("A_loc", "p_rf18", "cont_cosine10"),
        ("A_loc", "p_rf18", "cont_cosine10_peaks"),
        ("A_loc", "p_rf18", "cont_epanech10"),
        ("A_loc", "p_rf18", "cont_tri10"),
        # Exp B: Feature & Classical Models (both 5m_lts and cont_cosine10/box10)
        ("B_feat_clf", "p_mad_ent12", "discrete_5m_lts"),
        ("B_feat_clf", "p_mad_ent12", "cont_box10"),
        ("B_feat_clf", "p_mad_ent_high18", "discrete_5m_lts"),
        ("B_feat_clf", "p_mad_ent_high18", "cont_box10"),
        ("B_feat_clf", "p_hgb18", "discrete_5m_lts"),
        ("B_feat_clf", "p_hgb18", "cont_box10"),
        ("B_feat_clf", "p_hgb12", "discrete_5m_lts"),
        ("B_feat_clf", "p_hgb12", "cont_box10"),
        ("B_feat_clf", "p_rf18_hgb18_ens", "discrete_5m_lts"),
        ("B_feat_clf", "p_rf18_hgb18_ens", "cont_box10"),
        ("B_feat_clf", "p_rf18_hgb18_ens", "cont_cosine10"),
        # Exp D: Conservative Fusion with cont_box10 / discrete_5m
        ("D_fusion", "p_logit_blend25", "discrete_5m_lts"),
        ("D_fusion", "p_logit_blend25", "cont_box10"),
        ("D_fusion", "p_rank_blend25", "discrete_5m_lts"),
        ("D_fusion", "p_rank_blend25", "cont_box10"),
        ("D_fusion", "p_blend25_narrow", "cont_box10"),
        # Exp E: Weak-label soft Gaussian ambiguity (rf18)
        ("E_weaklabel", "p_rf18_softambig", "discrete_5m_lts"),
        ("E_weaklabel", "p_rf18_softambig", "cont_box10"),
    ]

    print("Running Development Experiments A-E (ZERO test targets accessed)...", flush=True)
    dev_rows = []
    base_oof_sites = None
    for exp_stage, mkey, lspec in dev_candidates:
        res = eval_dev_arm(bundles, sites, mkey, lspec)
        res["experiment_stage"] = exp_stage
        if (mkey, lspec) == ("p_rf18", "discrete_5m_lts"):
            base_oof_sites = dict(res["_oof_site_hits"])
        dev_rows.append(res)

    for r in dev_rows:
        sh = r.pop("_oof_site_hits")
        r["oof_sites_ge_baseline"] = int(sum(sh[s] >= base_oof_sites[s] for s in range(1, 10)))
        r["oof_composite_score"] = round(
            0.35 * (r["val_k1_hits"] / 27.0)
            + 0.20 * (r["val_k3_exact"] / 27.0)
            + 0.35 * (r["oof_k3_greedy"] / 585.0)
            + 0.10 * (r["oof_k5_greedy"] / 585.0),
            5,
        )

    dev_df = pd.DataFrame(dev_rows).sort_values("oof_composite_score", ascending=False).reset_index(drop=True)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "experiment_ladder_dev.csv", dev_df)

    # Pre-registered Dev Gate Selection for Single Frozen Retrospective Replay (Exp G)
    # Lock top interventions covering each mechanistic question strictly from dev_df:
    eligible = dev_df.loc[
        (dev_df["val_k1_hits"] >= 19)
        & (dev_df["val_k3_exact"] >= 24)
        & (dev_df["oof_k3_greedy"] >= 265)
        & (dev_df["oof_sites_ge_baseline"] >= 6)
    ]
    frozen_queue = [
        ("baseline_rf18_lts", "p_rf18", "discrete_5m_lts"),
        ("baseline_blend25_narrow_lts", "p_blend25_narrow", "discrete_5m_lts"),
        ("baseline_archive_lts", "p_archive_blend", "discrete_5m_lts"),
        ("expA_rf18_cont_box10", "p_rf18", "cont_box10"),
        ("expB_hgb18_lts", "p_hgb18", "discrete_5m_lts"),
        ("expD_logit_blend25_cont_box10", "p_logit_blend25", "cont_box10"),
    ]
    # Add top eligible dev winner if not already in the locked comparison queue
    for row in eligible.head(2).itertuples(index=False):
        key = (row.model_key, row.localization)
        if key not in [(m, l) for _, m, l in frozen_queue]:
            frozen_queue.append((f"dev_winner_{row.model_key}_{row.localization}", row.model_key, row.localization))

    print(f"LOCKED Single Retrospective Replay Queue ({len(frozen_queue)} arms):", [x[0] for x in frozen_queue], flush=True)

    # Experiment G: ONE Frozen Multi-Workload & Origin/Tolerance Replay
    workloads = [
        ("primary_5m_o0_1pass_k3_t5", 5.0, 0.0, 3, 5.0, 1),
        ("origin_5m_o1_0_1pass_k3_t5", 5.0, 1.0, 3, 5.0, 1),
        ("origin_5m_o2_0_1pass_k3_t5", 5.0, 2.0, 3, 5.0, 1),
        ("origin_5m_o2_5_1pass_k3_t5", 5.0, 2.5, 3, 5.0, 1),
        ("origin_5m_o3_5_1pass_k3_t5", 5.0, 3.5, 3, 5.0, 1),
        ("grid_2_5m_o0_1pass_k3_t5", 2.5, 0.0, 3, 5.0, 1),
        ("grid_2_5m_o1_25_1pass_k3_t5", 2.5, 1.25, 3, 5.0, 1),
        ("grid_10m_o0_1pass_k3_t5", 10.0, 0.0, 3, 5.0, 1),
        ("tol10_5m_o0_1pass_k3_t10", 5.0, 0.0, 3, 10.0, 1),
        ("tol15_5m_o0_1pass_k3_t15", 5.0, 0.0, 3, 15.0, 1),
        ("multipass_2passes_t5", 5.0, 0.0, 3, 5.0, 2),
    ]

    rep_rows = []
    site_rep_rows = []
    for arm_name, mkey, lspec in frozen_queue:
        is_cont = lspec.startswith("cont_")
        for wname, gm, om, k_b, tol_m, npass in workloads:
            # Discrete arms sweep grid_m and origin_m; continuous arms vary support origin only (or skip irrelevant grid_m duplicates)
            if is_cont and npass == 1 and gm in (2.5, 10.0):
                # Continuous method is gridless; record same native score under tol=5 with common 5m@0 support
                continue
            gh, ge_h, opps, maes = 0, 0, 0, []
            site_h = {i: 0 for i in range(1, 10)}
            for (fold, seed), b in bundles.items():
                te_df = b["test_df"]
                p_te = b["test_scores"][mkey]
                if npass == 2:
                    h2, o2 = eval_multipass(te_df, p_te, sites, lspec, n_passes=2)
                    gh += h2; ge_h += h2; opps += o2
                else:
                    use_gm = 5.0 if is_cont else gm
                    tbl, pk_only = build_score_map(te_df, p_te, sites, lspec, grid_m=use_gm, origin_m=om)
                    ev, sr = eval_score_table_ext(tbl, sites, budget=k_b, tolerance_m=tol_m, peaks_only=pk_only)
                    sg = summarize_eval(ev, sr, "greedy")
                    se = summarize_eval(ev, sr, "exact")
                    gh += sg["hits"]; ge_h += se["hits"]; opps += sg["opps"]
                    if np.isfinite(sg["mae_m"]): maes.append(sg["mae_m"])
                    for sid, val in sg["per_site"].items():
                        site_h[sid] += val

            rep_rows.append(
                dict(
                    arm=arm_name,
                    model_key=mkey,
                    localization=lspec,
                    workload=wname,
                    grid_m=("continuous_0.5" if is_cont else gm),
                    origin_m=om,
                    tolerance_m=tol_m,
                    passes=npass,
                    greedy_hits=gh,
                    exact_hits=ge_h,
                    opportunities=opps,
                    greedy_rate=round(gh / max(1, opps), 6),
                    mae_m=round(float(np.mean(maes)), 4) if maes else np.nan,
                    per_site_greedy=";".join(f"{s}:{site_h[s]}/9" for s in range(1, 10)) if npass == 1 else "multipass",
                )
            )
            if wname == "primary_5m_o0_1pass_k3_t5":
                for sid in range(1, 10):
                    site_rep_rows.append(dict(arm=arm_name, site_id=sid, hits=site_h[sid], opportunities=9))

    rep_df = pd.DataFrame(rep_rows)
    site_rep_df = pd.DataFrame(site_rep_rows)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "frozen_replay_comparison.csv", rep_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "frozen_replay_by_site.csv", site_rep_df)

    # Full LOSO of frozen replay arms vs baseline_rf18_lts on primary workload
    base_s = site_rep_df.loc[site_rep_df["arm"].eq("baseline_rf18_lts")].set_index("site_id")["hits"]
    loso_rep = []
    for arm_name in site_rep_df["arm"].unique():
        cur_s = site_rep_df.loc[site_rep_df["arm"].eq(arm_name)].set_index("site_id")["hits"]
        full_d = int(cur_s.sum() - base_s.sum())
        drops = {sid: int((cur_s.sum() - cur_s[sid]) - (base_s.sum() - base_s[sid])) for sid in range(1, 10)}
        loso_rep.append(
            dict(
                arm=arm_name,
                primary_hits=int(cur_s.sum()),
                delta_vs_rf18=full_d,
                loso_min_delta=int(min(drops.values())),
                loso_max_delta=int(max(drops.values())),
                loso_by_dropped_site=";".join(f"S{s}:{d:+d}" for s, d in sorted(drops.items())),
            )
        )
    loso_rep_df = pd.DataFrame(loso_rep)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "frozen_replay_loso.csv", loso_rep_df)

    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "phase_jk_summary.json",
        {
            "elapsed_seconds": stop_timer(t0),
            "gpu_telemetry": query_gpu_telemetry(),
            "dev_candidates_tested": int(len(dev_df)),
            "frozen_arms_replayed": [x[0] for x in frozen_queue],
            "top_dev_row": dev_df.iloc[0].to_dict(),
        },
    )
    print(f"Phases J-K completed in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
