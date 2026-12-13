"""Phase C: Random Forest Column-Order Forensics, Multi-Seed/Permutation Ensembles, and Uncertainty Analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from pcmc.core import ROBUST18_COLS, ROBUST18_COLS_ORDERED


def fit_rf18_configurable(
    sub_tr: pd.DataFrame,
    seed: int,
    fcols: list[str],
    *,
    n_estimators: int = 128,
    max_features: str | float = "sqrt",
    min_samples_leaf: int = 4,
    max_depth: int = 12,
    ambig_max_m: float = 10.0,
    ambig_weight: float = 0.5,
    estimator_type: str = "rf",
    n_jobs: int = -1,
) -> RandomForestClassifier | ExtraTreesClassifier:
    """Fit configurable RF or ExtraTrees with exact Phase-A soft-ambiguity sample weighting on train rows."""
    dx = sub_tr["site_distance_m"].to_numpy(dtype=float)
    y_o = sub_tr["label"].to_numpy(dtype=int)
    elig = sub_tr["eligible_supervised"].to_numpy(dtype=bool) & np.isin(y_o, (0, 1))
    amb = (dx > 6.0) & (dx <= ambig_max_m)
    if "site_id" in sub_tr.columns:
        valid_sites = set(sub_tr.loc[elig & (y_o == 1), "site_id"].dropna().astype(int).tolist())
        if valid_sites:
            amb = amb & sub_tr["site_id"].isin(valid_sites).to_numpy(dtype=bool)

    w = np.ones(len(sub_tr), dtype=float)
    w[amb] = ambig_weight
    ny = y_o.copy()
    ny[amb] = 1
    nel = elig | amb

    cls = ExtraTreesClassifier if estimator_type == "et" else RandomForestClassifier
    model = cls(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=n_jobs,
    )
    model.fit(sub_tr.loc[nel, fcols], ny[nel], sample_weight=w[nel])
    return model


def generate_column_permutations(base_cols: list[str], n_perms: int = 10, seed: int = 2026) -> dict[str, list[str]]:
    """Build deterministic canonical, interleaved, reversed, and PRNG column orderings."""
    rng = np.random.default_rng(seed)
    orders: dict[str, list[str]] = {
        "ordered_by_stat": list(ROBUST18_COLS_ORDERED),
        "interleaved_by_ch": list(ROBUST18_COLS),
        "reversed_by_stat": list(reversed(ROBUST18_COLS_ORDERED)),
    }
    for i in range(n_perms):
        perm = rng.permutation(base_cols).tolist()
        orders[f"perm_{i + 1:02d}"] = perm
    return orders


def compute_oof_prob_matrix(
    tr_df: pd.DataFrame,
    sites_tr: pd.DataFrame,
    configs: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    """Compute strict bitwise inner-fold OOF window probability matrix (n_rows, n_configs)."""
    from v2_models import inner_partitions

    oof_mask = tr_df["inner_fold"].to_numpy(dtype=int) >= 0 if "inner_fold" in tr_df.columns else np.ones(len(tr_df), dtype=bool)
    parts = list(inner_partitions(tr_df, sites_tr))
    n_cfg = len(configs)
    mat = np.zeros((int(oof_mask.sum()), n_cfg), dtype=float)
    names = [str(c["name"]) for c in configs]

    for j, cfg in enumerate(configs):
        p_full = np.full(len(tr_df), np.nan, dtype=float)
        fcols = list(cfg["fcols"])
        for _, (itr, iva) in enumerate(parts):
            m = fit_rf18_configurable(
                tr_df.iloc[itr].reset_index(drop=True),
                int(cfg["seed"]),
                fcols,
                n_estimators=int(cfg.get("n_estimators", 128)),
                max_features=cfg.get("max_features", "sqrt"),
                estimator_type=str(cfg.get("estimator_type", "rf")),
            )
            p_full[iva] = m.predict_proba(tr_df.iloc[iva][fcols])[:, 1]
        mat[:, j] = p_full[oof_mask]
    return mat, names


def compute_val_prob_matrix(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    configs: list[dict[str, Any]],
) -> tuple[np.ndarray, list[str]]:
    """Fit on full outer train rows and predict outer validation probabilities (n_va, n_configs)."""
    mat = np.zeros((len(va_df), len(configs)), dtype=float)
    names = [str(c["name"]) for c in configs]
    for j, cfg in enumerate(configs):
        fcols = list(cfg["fcols"])
        m = fit_rf18_configurable(
            tr_df.reset_index(drop=True),
            int(cfg["seed"]),
            fcols,
            n_estimators=int(cfg.get("n_estimators", 128)),
            max_features=cfg.get("max_features", "sqrt"),
            estimator_type=str(cfg.get("estimator_type", "rf")),
        )
        mat[:, j] = m.predict_proba(va_df[fcols])[:, 1]
    return mat, names


def summarize_prob_spread(prob_mat: np.ndarray, ref_col: int = 0) -> dict[str, float]:
    """Measure cross-run probability spread (RMS std, p95 std, Spearman rank corr vs ref)."""
    if prob_mat.shape[1] < 2:
        return {"mean_std": 0.0, "p95_std": 0.0, "max_diff_vs_ref": 0.0}
    stds = np.std(prob_mat, axis=1)
    diffs = np.abs(prob_mat - prob_mat[:, [ref_col]])
    return {
        "mean_std": round(float(np.mean(stds)), 5),
        "p95_std": round(float(np.percentile(stds, 95)), 5),
        "max_diff_vs_ref": round(float(np.max(diffs)), 5),
    }
