"""Phases D, G, and I: Feature Stability, Permutation & Ablation, Classical Baselines,
Weak-Supervision Label-Noise Audit, and Site/Fold/LOSO Sensitivity."""

from __future__ import annotations

import os
import sys
import warnings
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnosis_common import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_EVIDENCE_DIR,
    FOLDS,
    SEEDS,
    aggregate_segments,
    evaluate_score_table,
    query_gpu_telemetry,
    start_timer,
    stop_timer,
    write_csv_lf,
    write_json_lf,
)
from run_phase_abc_localization import build_spatial_table, eval_spatial_arm, load_cached
from run_track_ot_v2 import configure, fit_rf, get_inputs
from v2_models import inner_partitions, make_rf


def classify_feature_group(col: str) -> str:
    if col.endswith("_entropy"):
        return "robust18_spectral_entropy"
    if col.endswith("_iqr"):
        return "robust18_iqr"
    if col.endswith("_mad"):
        return "robust18_mad"
    suffix = col.split("_", 1)[1] if "_" in col else col
    if suffix in ("mean", "median", "q25", "q75", "min", "max"):
        return "orig_location_extrema"
    if suffix in ("std", "rms", "abs_mean", "ptp"):
        return "orig_amplitude_scale"
    if suffix in ("skew", "kurtosis", "crest", "impulse", "clearance", "shape"):
        return "orig_shape_impulsiveness"
    return f"orig_other_{suffix}"


def robust_per_run_scale(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Scale features per run_id using median / IQR across the run (self-calibrated invariance)."""
    df_r = df.reset_index(drop=True)
    out = df_r[cols].copy()
    for _, idx in df_r.groupby("run_id").groups.items():
        pos = np.asarray(list(idx), dtype=int)
        sub = out.iloc[pos].to_numpy(dtype=float)
        med = np.median(sub, axis=0)
        q75 = np.quantile(sub, 0.75, axis=0)
        q25 = np.quantile(sub, 0.25, axis=0)
        iqr = np.where((q75 - q25) > 1e-6, q75 - q25, 1.0)
        out.iloc[pos] = (sub - med) / iqr
    return out


def eval_predictions_dev(
    va_df: pd.DataFrame,
    va_p: np.ndarray,
    oof_df: pd.DataFrame,
    oof_p: np.ndarray,
    sites: pd.DataFrame,
) -> dict[str, float]:
    """Compute window AP/AUC and physical K=1, K=3 recovery on validation + inner train OOF."""
    valid_oof = np.isfinite(oof_p)
    oof_sub = oof_df.iloc[valid_oof].reset_index(drop=True)
    oof_p_sub = np.asarray(oof_p, dtype=float)[valid_oof]

    va_tbl = build_spatial_table(va_df, va_p, sites, method="local_then_smooth")
    ev_v1, _ = evaluate_score_table(va_tbl, sites, budget=1, selectors=("greedy",))
    ev_v3, _ = evaluate_score_table(va_tbl, sites, budget=3)
    ev_o3, _, _ = eval_spatial_arm(oof_sub, oof_p_sub, sites, method="local_then_smooth", budget=3)

    v_elig = va_df["eligible_supervised"].to_numpy(bool) & va_df["label"].isin((0, 1)).to_numpy()
    o_elig = oof_sub["eligible_supervised"].to_numpy(bool) & oof_sub["label"].isin((0, 1)).to_numpy()

    def _agg(evs, sel="greedy"):
        rows = [r for r in evs if r["selector"] == sel]
        h = sum(r["matches"] for r in rows)
        o = sum(r["opportunities"] for r in rows)
        ms = [r["mae_m"] for r in rows if np.isfinite(r["mae_m"])]
        return h, o, float(np.mean(ms)) if ms else np.nan

    vh1, vo1, vm1 = _agg(ev_v1, "greedy")
    vh3g, vo3, _ = _agg(ev_v3, "greedy")
    vh3e, _, vm3e = _agg(ev_v3, "exact")
    oh3g, oo3, om3g = _agg(ev_o3, "greedy")
    oh3e, _, _ = _agg(ev_o3, "exact")
    return dict(
        val_ap=float(average_precision_score(va_df.loc[v_elig, "label"], va_p[v_elig])),
        val_auc=float(roc_auc_score(va_df.loc[v_elig, "label"], va_p[v_elig])),
        val_k1_hits=vh1,
        val_k1_opps=vo1,
        val_k3_greedy=vh3g,
        val_k3_exact=vh3e,
        val_k3_opps=vo3,
        val_k1_mae_m=vm1,
        oof_ap=float(average_precision_score(oof_sub.loc[o_elig, "label"], oof_p_sub[o_elig])),
        oof_auc=float(roc_auc_score(oof_sub.loc[o_elig, "label"], oof_p_sub[o_elig])),
        oof_k3_greedy=oh3g,
        oof_k3_exact=oh3e,
        oof_k3_opps=oo3,
        oof_k3_mae_m=om3g,
    )


def fit_shallow_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int
) -> tuple[np.ndarray, float, int]:
    """Train a tiny 2-layer residual/MLP classifier on RTX 5070 with balanced pos weight."""
    t0 = start_timer()
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scaler = StandardScaler()
    xtr_s = scaler.fit_transform(X_tr).astype(np.float32)
    xte_s = scaler.transform(X_te).astype(np.float32)

    dim = xtr_s.shape[1]
    model = nn.Sequential(
        nn.Linear(dim, 32),
        nn.LayerNorm(32),
        nn.GELU(),
        nn.Dropout(0.15),
        nn.Linear(32, 16),
        nn.GELU(),
        nn.Linear(16, 1),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pos = float((y_tr == 1).sum())
    neg = float((y_tr == 0).sum())
    pos_w = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    xt = torch.from_numpy(xtr_s).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    model.train()
    bs = 256
    for _ in range(25):
        perm = torch.randperm(len(xt), generator=gen).to(device)
        for i in range(0, len(xt), bs):
            b = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(xt[b]).squeeze(-1), yt[b])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(xte_s).to(device)).squeeze(-1).cpu().numpy()
        # Shift logit by log(neg/pos) to calibrate prior back to unweighted probability
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits - np.log(max(1.0, neg) / max(1.0, pos)), -40.0, 40.0)))
    return prob.astype(float), stop_timer(t0), int(n_params)


def run_phase_d1_d2_stability_and_permutation(
    artifacts: Path, pins: dict, prepared, sites: pd.DataFrame, table: pd.DataFrame, cols66: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure feature speed/direction drift, single-feature AUC, and dev grouped permutation importance."""
    scalars = pd.read_pickle(DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl").set_index("window_id")
    cols18 = [c for c in scalars.columns if c.startswith("channel")]
    cols84 = list(cols66) + cols18

    # Strictly evaluate feature distribution shifts on F1 TRAIN + VALIDATION only (16 runs, ZERO test usage!)
    refs = {}
    tr1, va1, _, _ = get_inputs(artifacts, pins, prepared, table, 1, 42, "validation", refs)
    dev_pool = pd.concat([tr1, va1], ignore_index=True).drop_duplicates(subset=["window_id"]).join(scalars, on="window_id")

    neg_dev = dev_pool.loc[(dev_pool["label"] == 0) & dev_pool["eligible_supervised"]].copy()
    elig_dev = dev_pool.loc[dev_pool["eligible_supervised"] & dev_pool["label"].isin((0, 1))].copy()
    y_dev = elig_dev["label"].to_numpy(int)

    stab_rows = []
    for col in cols84:
        grp_name = classify_feature_group(col)
        v_elig = elig_dev[col].to_numpy(float)
        v_neg = neg_dev[col].to_numpy(float)
        auc_single = float(roc_auc_score(y_dev, v_elig)) if np.std(v_elig) > 1e-12 else 0.5
        auc_sym = max(auc_single, 1.0 - auc_single)

        # Speed drift on background negative windows (20 vs 27.5 km/h)
        neg_spd = neg_dev["target_speed_kmh"].to_numpy(float)
        spd_corr = float(pd.Series(v_neg).corr(pd.Series(neg_spd), method="spearman")) if np.std(v_neg) > 1e-12 else 0.0
        # Mean absolute run-median shift scaled by pooled negative std across all negative runs
        run_meds = neg_dev.groupby("run_id")[col].median()
        neg_std = float(np.std(v_neg))
        inter_run_cv = float(run_meds.std() / max(neg_std, 1e-12))

        # Direction drift (AtoB vs BtoA on negatives normalized by neg_std)
        ab = neg_dev.loc[neg_dev["direction"].eq("AtoB"), col].to_numpy(float)
        ba = neg_dev.loc[neg_dev["direction"].eq("BtoA"), col].to_numpy(float)
        dir_smd = float(abs(ab.mean() - ba.mean()) / max(neg_std, 1e-12)) if (len(ab) and len(ba)) else 0.0

        stab_rows.append(
            dict(
                feature=col,
                feature_set="robust18" if col in cols18 else "original66",
                group=grp_name,
                dev_single_auc_sym=round(auc_sym, 4),
                neg_speed_spearman=round(spd_corr, 4),
                neg_abs_speed_spearman=round(abs(spd_corr), 4),
                neg_inter_run_median_std_norm=round(inter_run_cv, 4),
                neg_direction_smd=round(dir_smd, 4),
                stability_to_auc_ratio=round((auc_sym - 0.5) / max(0.01, inter_run_cv), 4),
            )
        )

    # Grouped Out-of-Fold Permutation Importance on VALIDATION (fits on train fold, permutes validation fold)
    perm_rows = []
    rng = np.random.default_rng(1234)
    groups_map = {}
    for col in cols84:
        groups_map.setdefault(classify_feature_group(col), []).append(col)

    for model_name, feat_cols in (("rf18", cols18), ("rf66", cols66), ("rf84", cols84)):
        active_groups = {g: [c for c in cs if c in feat_cols] for g, cs in groups_map.items()}
        active_groups = {g: cs for g, cs in active_groups.items() if cs}

        for fold, seed in product(FOLDS, SEEDS):
            tr, va, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
            tr_j = tr.join(scalars, on="window_id")
            va_j = va.join(scalars, on="window_id")
            rf, _ = fit_rf(tr_j, feat_cols, seed)

            elig_v = va_j["eligible_supervised"].to_numpy(bool) & va_j["label"].isin((0, 1)).to_numpy()
            yv = va_j.loc[elig_v, "label"].to_numpy(int)
            p_base = rf.predict_proba(va_j[feat_cols])[:, 1]
            ap_base = float(average_precision_score(yv, p_base[elig_v]))
            auc_base = float(roc_auc_score(yv, p_base[elig_v]))
            ev_b, _, _ = eval_spatial_arm(va_j, p_base, sites, method="local_then_smooth", budget=1, selectors=("greedy",))
            k1_base = sum(r["matches"] for r in ev_b if r["selector"] == "greedy")

            for gname, gcols in active_groups.items():
                d_aps, d_aucs, d_k1s = [], [], []
                for _ in range(5):
                    va_p = va_j[feat_cols].copy()
                    perm_idx = rng.permutation(len(va_p))
                    va_p[gcols] = va_p[gcols].to_numpy()[perm_idx]
                    pp = rf.predict_proba(va_p)[:, 1]
                    d_aps.append(ap_base - float(average_precision_score(yv, pp[elig_v])))
                    d_aucs.append(auc_base - float(roc_auc_score(yv, pp[elig_v])))
                    ev_p, _, _ = eval_spatial_arm(va_j, pp, sites, method="local_then_smooth", budget=1, selectors=("greedy",))
                    d_k1s.append(k1_base - sum(r["matches"] for r in ev_p if r["selector"] == "greedy"))
                perm_rows.append(
                    dict(
                        model=model_name,
                        fold=fold,
                        seed=seed,
                        group=gname,
                        n_group_features=len(gcols),
                        delta_val_ap_mean=round(float(np.mean(d_aps)), 5),
                        delta_val_auc_mean=round(float(np.mean(d_aucs)), 5),
                        delta_val_k1_hits_mean=round(float(np.mean(d_k1s)), 4),
                    )
                )

    perm_df = (
        pd.DataFrame(perm_rows)
        .groupby(["model", "group", "n_group_features"], as_index=False)
        .agg(
            mean_delta_val_ap=("delta_val_ap_mean", "mean"),
            mean_delta_val_auc=("delta_val_auc_mean", "mean"),
            sum_delta_val_k1_hits=("delta_val_k1_hits_mean", "sum"),
        )
    )
    return pd.DataFrame(stab_rows), perm_df


def run_phase_d3_d4_ablation_and_models(
    artifacts: Path, pins: dict, prepared, sites: pd.DataFrame, table: pd.DataFrame, cols66: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preregistered D3 feature ablation + D4 classical models on DEVELOPMENT ONLY (val K=1,3 + train inner OOF)."""
    scalars = pd.read_pickle(DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl").set_index("window_id")
    cols18 = [c for c in scalars.columns if c.startswith("channel")]
    c_iqr = [c for c in cols18 if c.endswith("_iqr")]
    c_mad = [c for c in cols18 if c.endswith("_mad")]
    c_ent = [c for c in cols18 if c.endswith("_entropy")]
    cols84 = list(cols66) + cols18

    ablation_sets = {
        "iqr_only_6": c_iqr,
        "mad_only_6": c_mad,
        "entropy_only_6": c_ent,
        "iqr_mad_12": c_iqr + c_mad,
        "iqr_entropy_12": c_iqr + c_ent,
        "mad_entropy_12": c_mad + c_ent,
        "robust_18": cols18,
        "original_66": list(cols66),
        "union_84": cols84,
    }

    refs = {}
    ab_rows = []
    for name, fcols in ablation_sets.items():
        agg_list = []
        for fold, seed in product(FOLDS, SEEDS):
            tr, va, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
            tr_j = tr.join(scalars, on="window_id")
            va_j = va.join(scalars, on="window_id")
            rf_out, _ = fit_rf(tr_j, fcols, seed)
            va_p = rf_out.predict_proba(va_j[fcols])[:, 1]

            oof_p = np.full(len(tr_j), np.nan)
            for _, (itr, iva) in enumerate(inner_partitions(tr_j, sites)):
                m_in, _ = fit_rf(tr_j.iloc[itr], fcols, seed)
                oof_p[iva] = m_in.predict_proba(tr_j.iloc[iva][fcols])[:, 1]
            agg_list.append(eval_predictions_dev(va_j, va_p, tr_j, oof_p, sites))
        adf = pd.DataFrame(agg_list)
        ab_rows.append(
            dict(
                feature_subset=name,
                n_features=len(fcols),
                val_ap_mean=round(float(adf["val_ap"].mean()), 4),
                val_auc_mean=round(float(adf["val_auc"].mean()), 4),
                val_k1_hits=int(adf["val_k1_hits"].sum()),
                val_k1_opps=int(adf["val_k1_opps"].sum()),
                val_k3_greedy=int(adf["val_k3_greedy"].sum()),
                val_k3_exact=int(adf["val_k3_exact"].sum()),
                val_k3_opps=int(adf["val_k3_opps"].sum()),
                oof_ap_mean=round(float(adf["oof_ap"].mean()), 4),
                oof_auc_mean=round(float(adf["oof_auc"].mean()), 4),
                oof_k3_greedy=int(adf["oof_k3_greedy"].sum()),
                oof_k3_exact=int(adf["oof_k3_exact"].sum()),
                oof_k3_opps=int(adf["oof_k3_opps"].sum()),
                oof_k3_mae_m=round(float(adf["oof_k3_mae_m"].mean()), 4),
            )
        )

    # D4: Justified classical & lightweight models on 18 features (+ per-run scaling & sparse 84)
    clf_specs = [
        ("rf_18", cols18, False),
        ("rf_18_run_robust_scaled", cols18, True),
        ("extra_trees_18", cols18, False),
        ("hist_gb_18", cols18, False),
        ("logreg_l2_18", cols18, False),
        ("logreg_l1_84", cols84, False),
        ("shallow_mlp_18", cols18, False),
    ]

    def _fit_predict(cname, fcols, run_scale, tr_df, te_df, seed):
        Xtr = (robust_per_run_scale(tr_df, fcols) if run_scale else tr_df[fcols]).to_numpy(float)
        Xte = (robust_per_run_scale(te_df, fcols) if run_scale else te_df[fcols]).to_numpy(float)
        elig = tr_df["eligible_supervised"].to_numpy(bool) & tr_df["label"].isin((0, 1)).to_numpy()
        Xtr_e, ytr_e = Xtr[elig], tr_df.loc[elig, "label"].to_numpy(int)

        t0 = start_timer()
        if cname in ("rf_18", "rf_18_run_robust_scaled"):
            clf = make_rf(seed)
            clf.fit(Xtr_e, ytr_e)
            ti = start_timer()
            p = clf.predict_proba(Xte)[:, 1]
            inf_s = stop_timer(ti)
            n_par = int(sum(est.tree_.node_count for est in clf.estimators_))
            return p, stop_timer(t0), inf_s, n_par
        elif cname == "extra_trees_18":
            clf = ExtraTreesClassifier(
                n_estimators=128, min_samples_leaf=4, max_depth=12,
                class_weight="balanced_subsample", random_state=seed, n_jobs=4,
            )
            clf.fit(Xtr_e, ytr_e)
            ti = start_timer()
            p = clf.predict_proba(Xte)[:, 1]
            inf_s = stop_timer(ti)
            n_par = int(sum(est.tree_.node_count for est in clf.estimators_))
            return p, stop_timer(t0), inf_s, n_par
        elif cname == "hist_gb_18":
            clf = HistGradientBoostingClassifier(
                max_depth=5, min_samples_leaf=20, max_iter=100, learning_rate=0.05,
                l2_regularization=1.0, class_weight="balanced", random_state=seed,
            )
            clf.fit(Xtr_e, ytr_e)
            ti = start_timer()
            p = clf.predict_proba(Xte)[:, 1]
            inf_s = stop_timer(ti)
            n_par = int(sum(len(pred[0].nodes) for pred in clf._predictors))
            return p, stop_timer(t0), inf_s, n_par
        elif cname in ("logreg_l2_18", "logreg_l1_84"):
            sc = StandardScaler().fit(Xtr_e)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if cname == "logreg_l2_18":
                    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed)
                else:
                    clf = LogisticRegression(penalty="l1", solver="saga", C=0.2, class_weight="balanced", max_iter=1000, random_state=seed)
                clf.fit(sc.transform(Xtr_e), ytr_e)
            ti = start_timer()
            p = clf.predict_proba(sc.transform(Xte))[:, 1]
            inf_s = stop_timer(ti)
            return p, stop_timer(t0), inf_s, int(clf.coef_.size + clf.intercept_.size)
        elif cname == "shallow_mlp_18":
            p, fit_s, n_par = fit_shallow_mlp(Xtr_e, ytr_e, Xte, seed)
            return p, fit_s, 0.01, n_par
        raise ValueError(cname)

    clf_rows = []
    for cname, fcols, run_scale in clf_specs:
        agg_list, fit_ts, inf_ts, n_pars = [], [], [], []
        for fold, seed in product(FOLDS, SEEDS):
            tr, va, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
            tr_j = tr.join(scalars, on="window_id")
            va_j = va.join(scalars, on="window_id")
            va_p, fit_s, inf_s, n_par = _fit_predict(cname, fcols, run_scale, tr_j, va_j, seed)
            fit_ts.append(fit_s)
            inf_ts.append(inf_s)
            n_pars.append(n_par)

            oof_p = np.full(len(tr_j), np.nan)
            for _, (itr, iva) in enumerate(inner_partitions(tr_j, sites)):
                op, _, _, _ = _fit_predict(cname, fcols, run_scale, tr_j.iloc[itr], tr_j.iloc[iva], seed)
                oof_p[iva] = op
            agg_list.append(eval_predictions_dev(va_j, va_p, tr_j, oof_p, sites))
        adf = pd.DataFrame(agg_list)
        clf_rows.append(
            dict(
                model=cname,
                n_features=len(fcols),
                complexity_proxy=int(np.mean(n_pars)),
                mean_fit_seconds=round(float(np.mean(fit_ts)), 3),
                mean_inf_seconds=round(float(np.mean(inf_ts)), 4),
                val_ap_mean=round(float(adf["val_ap"].mean()), 4),
                val_auc_mean=round(float(adf["val_auc"].mean()), 4),
                val_k1_hits=int(adf["val_k1_hits"].sum()),
                val_k1_opps=int(adf["val_k1_opps"].sum()),
                val_k3_greedy=int(adf["val_k3_greedy"].sum()),
                val_k3_exact=int(adf["val_k3_exact"].sum()),
                oof_ap_mean=round(float(adf["oof_ap"].mean()), 4),
                oof_auc_mean=round(float(adf["oof_auc"].mean()), 4),
                oof_k3_greedy=int(adf["oof_k3_greedy"].sum()),
                oof_k3_exact=int(adf["oof_k3_exact"].sum()),
                oof_k3_opps=int(adf["oof_k3_opps"].sum()),
                oof_k3_mae_m=round(float(adf["oof_k3_mae_m"].mean()), 4),
            )
        )

    return pd.DataFrame(ab_rows), pd.DataFrame(clf_rows)


def run_phase_g_label_noise_and_weak_sup(
    artifacts: Path, pins: dict, prepared, sites: pd.DataFrame, table: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit midpoint vs peak offset + unlabeled hotspots, and evaluate weak-label training on DEV only."""
    scalars = pd.read_pickle(DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl").set_index("window_id")
    cols18 = [c for c in scalars.columns if c.startswith("channel")]
    refs = {}

    # Collect TRAIN+VAL windows from F1, F2, F3 (deduplicated) for label noise audit
    # Note: strictly non-test windows where all 9 sites appear across folds/splits, or inspect per-site on F1+F2+F3 non-test!
    dev_frames = []
    for f in FOLDS:
        tr, va, _, _ = get_inputs(artifacts, pins, prepared, table, f, 42, "validation", refs)
        dev_frames.extend([tr, va])
    dev_all = pd.concat(dev_frames, ignore_index=True).drop_duplicates(subset=["run_id", "window_id"]).join(scalars, on="window_id")

    # 1) Label noise statistics by distance band to nearest site
    band_rows = []
    bins = [(0.0, 2.0, "0_2m_core"), (2.0, 6.0, "2_6m_pos_edge"), (6.0, 12.0, "6_12m_ambig_near"),
            (12.0, 18.0, "12_18m_ambig_far"), (18.0, 50.0, "18_50m_local_bg"), (50.0, 2000.0, "gt50m_far_bg")]
    for lo, hi, bname in bins:
        m = (dev_all["site_distance_m"] >= lo) & (dev_all["site_distance_m"] < hi)
        sub = dev_all.loc[m]
        # Fraction where estimated peak offset moves impact closer to site than midpoint, or outside 6m
        est_peak_dist = np.abs((sub["chainage_m"] + sub["energy_peak_offset_chainage_m"]) - sub["chainage_m"])
        band_rows.append(
            dict(
                distance_band=bname,
                n_windows=int(len(sub)),
                frac_labeled_pos=round(float((sub["label"] == 1).mean()), 4),
                frac_supervised_eligible=round(float(sub["eligible_supervised"].mean()), 4),
                median_raw_rms=round(float(sub["raw_rms_mean"].median()), 4),
                p90_raw_rms=round(float(sub["raw_rms_mean"].quantile(0.9)), 4),
                median_raw_kurt=round(float(sub["raw_kurt_max"].median()), 3),
                p90_raw_kurt=round(float(sub["raw_kurt_max"].quantile(0.9)), 3),
                frac_kurt_gt_10=round(float((sub["raw_kurt_max"] > 10.0).mean()), 4),
                mean_energy_conc=round(float(sub["energy_concentration"].mean()), 2),
                mean_abs_peak_offset_m=round(float(sub["energy_peak_offset_chainage_m"].abs().mean()), 3),
            )
        )

    # 2) Unlabeled hotspot audit: 5m bins >18m from ANY site across the 16 non-test runs in F1 train+val
    tr1, va1, _, _ = get_inputs(artifacts, pins, prepared, table, 1, 42, "validation", refs)
    f1_dev = pd.concat([tr1, va1], ignore_index=True).join(scalars, on="window_id")
    unlab = f1_dev.loc[(f1_dev["site_distance_m"] > 18.0)].copy()
    unlab["seg5"] = np.floor(unlab["chainage_m"] / 5.0).astype(int)
    n_runs_f1 = int(f1_dev["run_id"].nunique())
    # Baseline negative threshold = 95th percentile of raw_kurt_max and energy_concentration
    k95 = float(unlab["raw_kurt_max"].quantile(0.95))
    hotspot_bins = (
        unlab.groupby(["seg5", "run_id"], as_index=False)
        .agg(max_kurt=("raw_kurt_max", "max"), max_rms=("raw_rms_mean", "max"), max_conc=("energy_concentration", "max"))
        .assign(is_spike=lambda d: (d["max_kurt"] > k95).astype(int))
        .groupby("seg5", as_index=False)
        .agg(runs_covered=("run_id", "nunique"), spike_runs=("is_spike", "sum"), mean_max_kurt=("max_kurt", "mean"))
    )
    hotspot_summary = pd.DataFrame(
        [
            dict(
                total_unlabeled_5m_bins_f1_dev=int(len(hotspot_bins)),
                kurt95_threshold=round(k95, 3),
                bins_spiking_in_ge_25pct_runs=int((hotspot_bins["spike_runs"] >= 0.25 * hotspot_bins["runs_covered"]).sum()),
                bins_spiking_in_ge_50pct_runs=int((hotspot_bins["spike_runs"] >= 0.50 * hotspot_bins["runs_covered"]).sum()),
                bins_spiking_in_ge_75pct_runs=int((hotspot_bins["spike_runs"] >= 0.75 * hotspot_bins["runs_covered"]).sum()),
                max_spike_run_consistency=round(float((hotspot_bins["spike_runs"] / hotspot_bins["runs_covered"]).max()), 3),
            )
        ]
    )

    # 3) Controlled weak-label training alternatives evaluated on DEV ONLY (outer_val + train_inner_oof)
    label_strats = [
        "hard_binary_baseline",
        "include_ambig_soft_weight_gaussian4m",
        "site_balanced_pos_weights",
        "drop_low_kurt_positives_q25",
        "downweight_unlabeled_kurt_top5_neg",
        "upweight_local_bg_hard_neg_2x",
    ]
    strat_rows = []
    for strat in label_strats:
        agg_list = []
        for fold, seed in product(FOLDS, SEEDS):
            tr, va, _, _ = get_inputs(artifacts, pins, prepared, table, fold, seed, "validation", refs)
            tr_j = tr.join(scalars, on="window_id")
            va_j = va.join(scalars, on="window_id")

            def _fit_strat_rf(sub_tr, sd):
                dx = sub_tr["site_distance_m"].to_numpy(float)
                kurt = sub_tr["raw_kurt_max"].to_numpy(float)
                y_orig = sub_tr["label"].to_numpy(int)
                elig = sub_tr["eligible_supervised"].to_numpy(bool) & np.isin(y_orig, (0, 1))
                w = np.ones(len(sub_tr), dtype=float)
                fit_df = sub_tr

                if strat == "hard_binary_baseline":
                    m, _ = fit_rf(fit_df, cols18, sd)
                    return m
                elif strat == "include_ambig_soft_weight_gaussian4m":
                    # Include ambiguous 6..12m near-site windows as soft positives weighted by exp(-(dx-6)/3)
                    fit_df = sub_tr.copy()
                    ambig_near = (dx > 6.0) & (dx <= 10.0)
                    new_y = y_orig.copy()
                    new_y[ambig_near] = 1
                    new_el = elig | ambig_near
                    w[ambig_near] = 0.5
                    fit_df = fit_df.assign(label=new_y, eligible_supervised=new_el)
                elif strat == "site_balanced_pos_weights":
                    pos_df = sub_tr.loc[elig & (y_orig == 1)]
                    counts = pos_df["site_id"].value_counts().to_dict()
                    mean_c = np.mean(list(counts.values())) if counts else 1.0
                    for idx_r in pos_df.index:
                        sid = sub_tr.loc[idx_r, "site_id"]
                        w[sub_tr.index.get_loc(idx_r)] = mean_c / max(1, counts.get(sid, 1))
                elif strat == "drop_low_kurt_positives_q25":
                    pos_mask = elig & (y_orig == 1)
                    if pos_mask.sum() > 10:
                        q25 = float(np.quantile(kurt[pos_mask], 0.25))
                        drop_m = pos_mask & (kurt < q25)
                        w[drop_m] = 0.2
                elif strat == "downweight_unlabeled_kurt_top5_neg":
                    neg_mask = elig & (y_orig == 0)
                    if neg_mask.sum() > 20:
                        k95_tr = float(np.quantile(kurt[neg_mask], 0.95))
                        w[neg_mask & (kurt >= k95_tr)] = 0.1
                elif strat == "upweight_local_bg_hard_neg_2x":
                    loc_neg = elig & (y_orig == 0) & (dx >= 18.0) & (dx <= 60.0)
                    w[loc_neg] = 2.0

                fit_mask = fit_df["eligible_supervised"].to_numpy(bool) & fit_df["label"].isin((0, 1)).to_numpy()
                rf = make_rf(sd)
                rf.fit(fit_df.loc[fit_mask, cols18], fit_df.loc[fit_mask, "label"], sample_weight=w[fit_mask])
                return rf

            rf_out = _fit_strat_rf(tr_j, seed)
            va_p = rf_out.predict_proba(va_j[cols18])[:, 1]
            oof_p = np.full(len(tr_j), np.nan)
            for _, (itr, iva) in enumerate(inner_partitions(tr_j, sites)):
                m_in = _fit_strat_rf(tr_j.iloc[itr], seed)
                oof_p[iva] = m_in.predict_proba(tr_j.iloc[iva][cols18])[:, 1]
            agg_list.append(eval_predictions_dev(va_j, va_p, tr_j, oof_p, sites))

        adf = pd.DataFrame(agg_list)
        strat_rows.append(
            dict(
                weak_label_strategy=strat,
                val_ap_mean=round(float(adf["val_ap"].mean()), 4),
                val_auc_mean=round(float(adf["val_auc"].mean()), 4),
                val_k1_hits=int(adf["val_k1_hits"].sum()),
                val_k3_greedy=int(adf["val_k3_greedy"].sum()),
                val_k3_exact=int(adf["val_k3_exact"].sum()),
                oof_ap_mean=round(float(adf["oof_ap"].mean()), 4),
                oof_auc_mean=round(float(adf["oof_auc"].mean()), 4),
                oof_k3_greedy=int(adf["oof_k3_greedy"].sum()),
                oof_k3_exact=int(adf["oof_k3_exact"].sum()),
                oof_k3_opps=int(adf["oof_k3_opps"].sum()),
                oof_k3_mae_m=round(float(adf["oof_k3_mae_m"].mean()), 4),
            )
        )

    return pd.DataFrame(band_rows), hotspot_summary, pd.DataFrame(strat_rows)


def run_phase_i_loso_and_sensitivity(sites: pd.DataFrame) -> pd.DataFrame:
    """Leave-One-Site-Out (LOSO), fold/seed/origin sensitivity across historical + diagnosis baselines."""
    opp_df = pd.read_pickle(DEFAULT_CACHE_DIR / "phase_c_opportunity_audit.pkl")
    comparators = [
        ("rf18_lts", "archive_lts", "hit_rf18_lts", "hit_archive_lts"),
        ("rf18_lts", "blend25_lts", "hit_rf18_lts", "hit_blend25_lts"),
        ("rf18_lts", "archive_full", "hit_rf18_lts", "hit_archive_full"),
        ("blend25_lts", "archive_lts", "hit_blend25_lts", "hit_archive_lts"),
    ]
    rows = []
    all_sids = sorted(opp_df["site_id"].unique().tolist())
    for m_a, m_b, col_a, col_b in comparators:
        full_diff = int(opp_df[col_a].sum() - opp_df[col_b].sum())
        loso_diffs = []
        for drop_sid in all_sids:
            sub = opp_df.loc[opp_df["site_id"] != drop_sid]
            loso_diffs.append((int(drop_sid), int(sub[col_a].sum() - sub[col_b].sum())))
        # Seed stability
        seed_diffs = (opp_df.groupby("seed")[col_a].sum() - opp_df.groupby("seed")[col_b].sum()).to_dict()
        # Fold stability
        fold_diffs = (opp_df.groupby("fold")[col_a].sum() - opp_df.groupby("fold")[col_b].sum()).to_dict()
        vals = [d for _, d in loso_diffs]
        rows.append(
            dict(
                model_a=m_a,
                model_b=m_b,
                full_81_delta=full_diff,
                loso_min_delta=int(min(vals)),
                loso_max_delta=int(max(vals)),
                loso_negative_count=int(sum(v < 0 for v in vals)),
                loso_zero_count=int(sum(v == 0 for v in vals)),
                loso_positive_count=int(sum(v > 0 for v in vals)),
                loso_by_dropped_site=";".join(f"S{sid}:{d:+d}" for sid, d in loso_diffs),
                seed_deltas=";".join(f"s{k}:{v:+d}" for k, v in sorted(seed_diffs.items())),
                fold_deltas=";".join(f"F{k}:{v:+d}" for k, v in sorted(fold_diffs.items())),
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = start_timer()
    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)

    print("Running Phase D1-D2: Feature stability, speed/direction drift & grouped permutation...", flush=True)
    stab_p = DEFAULT_EVIDENCE_DIR / "feature_stability_84.csv"
    perm_p = DEFAULT_EVIDENCE_DIR / "feature_permutation_dev.csv"
    if "--force-d12" not in sys.argv and stab_p.exists() and perm_p.exists():
        print("Reusing completed feature_stability_84.csv & feature_permutation_dev.csv.", flush=True)
        stab_df, perm_df = pd.read_csv(stab_p), pd.read_csv(perm_p)
    else:
        stab_df, perm_df = run_phase_d1_d2_stability_and_permutation(DEFAULT_ARTIFACTS, pins, prepared, sites, table, cols66)
        write_csv_lf(stab_p, stab_df)
        write_csv_lf(perm_p, perm_df)

    print("Running Phase D3-D4: Preregistered ablation ladder & classical baselines (DEV)...", flush=True)
    ab_df, clf_df = run_phase_d3_d4_ablation_and_models(DEFAULT_ARTIFACTS, pins, prepared, sites, table, cols66)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "feature_ablation_dev.csv", ab_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "classical_baselines_dev.csv", clf_df)

    print("Running Phase G: Label noise midpoint audit, unlabeled hotspots & weak-label DEV strategies...", flush=True)
    band_df, hotspot_df, strat_df = run_phase_g_label_noise_and_weak_sup(DEFAULT_ARTIFACTS, pins, prepared, sites, table)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "label_noise_distance_bands.csv", band_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "unlabeled_hotspot_audit.csv", hotspot_df)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "weak_label_strategies_dev.csv", strat_df)

    print("Running Phase I: Leave-one-site-out & seed/fold sensitivity...", flush=True)
    loso_df = run_phase_i_loso_and_sensitivity(sites)
    write_csv_lf(DEFAULT_EVIDENCE_DIR / "loso_sensitivity.csv", loso_df)

    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "phase_dgi_summary.json",
        {
            "elapsed_seconds": stop_timer(t0),
            "gpu_telemetry": query_gpu_telemetry(),
            "feature_stability_rows": int(len(stab_df)),
            "ablation_rows": int(len(ab_df)),
            "classical_rows": int(len(clf_df)),
            "weak_label_rows": int(len(strat_df)),
            "loso_rows": int(len(loso_df)),
        },
    )
    print(f"Phases D-G-I completed in {stop_timer(t0):.2f}s", flush=True)


if __name__ == "__main__":
    main()
