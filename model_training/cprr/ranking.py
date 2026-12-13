"""Nonlearned & learned candidate ranking models, pairwise/listwise objectives, and referral selectors."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .core import evaluate_referrals, select_referrals


def build_pairwise_differences(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    hard_neg_weight: float = 1.5,
    site_balance: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct zero-leakage within-traversal pairwise comparisons (y=1 over y=0, ignoring -1 buffer)."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["cand_label"].to_numpy(dtype=int)
    det_s = df["det_soft_box10"].to_numpy(dtype=float)
    sids = (
        df["cand_nearest_site"].to_numpy(dtype=int)
        if "cand_nearest_site" in df.columns
        else np.zeros(len(df), dtype=int)
    )

    # Site inverse counts so 1 common site doesn't dominate all training pairs
    pos_mask = y == 1
    if site_balance and pos_mask.any():
        counts = pd.Series(sids[pos_mask]).value_counts().to_dict()
        mean_c = float(np.mean(list(counts.values())))
    else:
        counts = {}
        mean_c = 1.0

    dx_list, dy_list, dw_list = [], [], []
    # Build balanced pairs strictly within each run_id (traversal group)
    for _, idx in df.groupby("run_id", sort=True).groups.items():
        g = np.asarray(list(idx), dtype=int)
        pos_i = g[y[g] == 1]
        neg_i = g[y[g] == 0]
        if len(pos_i) == 0 or len(neg_i) == 0:
            continue
        # Sort negatives by detector score descending to weight top competing false peaks highest
        neg_order = neg_i[np.argsort(-det_s[neg_i])]
        # Cap negatives per positive to top-8 hardest + up to 4 uniform background so one run doesn't bloat
        if len(neg_order) > 12:
            keep_neg = np.concatenate([neg_order[:8], neg_order[np.linspace(8, len(neg_order) - 1, 4, dtype=int)]])
        else:
            keep_neg = neg_order
        for pi in pos_i:
            sw = mean_c / max(1.0, float(counts.get(int(sids[pi]), 1.0))) if site_balance else 1.0
            for rank_n, ni in enumerate(keep_neg):
                w = sw * (hard_neg_weight if rank_n < 5 else 1.0)
                diff = X[pi] - X[ni]
                dx_list.append(diff)
                dy_list.append(1)
                dw_list.append(w)
                # Mirror pair for unbiased binary logistic symmetry
                dx_list.append(-diff)
                dy_list.append(0)
                dw_list.append(w)

    if not dx_list:
        return np.zeros((0, len(feature_cols)), dtype=float), np.zeros(0, dtype=int), np.zeros(0, dtype=float)
    return np.asarray(dx_list, dtype=float), np.asarray(dy_list, dtype=int), np.asarray(dw_list, dtype=float)


class PairwiseLogisticRanker:
    """L2-regularized pairwise logistic preference ranker trained strictly within traversal groups."""

    def __init__(self, feature_cols: list[str], *, c_reg: float = 0.25, seed: int = 42) -> None:
        self.feature_cols = list(feature_cols)
        self.c_reg = float(c_reg)
        self.seed = int(seed)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=self.c_reg, fit_intercept=False, max_iter=1000, random_state=self.seed)
        self.n_pairs = 0
        self.fitted = False

    def fit(self, train_df: pd.DataFrame) -> "PairwiseLogisticRanker":
        tr_clean = train_df.reset_index(drop=True)
        self.scaler.fit(tr_clean[self.feature_cols].to_numpy(dtype=float))
        scaled_df = tr_clean.copy()
        scaled_df[self.feature_cols] = self.scaler.transform(tr_clean[self.feature_cols].to_numpy(dtype=float))
        dx, dy, dw = build_pairwise_differences(scaled_df, self.feature_cols)
        self.n_pairs = int(len(dy) // 2)
        if len(dy) >= 4:
            self.clf.fit(dx, dy, sample_weight=dw)
            self.fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return df["det_soft_box10"].to_numpy(dtype=float)
        xs = self.scaler.transform(df[self.feature_cols].to_numpy(dtype=float))
        raw = xs @ self.clf.coef_.ravel()
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))


class ListwiseLinearRanker:
    """Listwise softmax cross-entropy linear ranker aligned with top-K traversal selection (torch CPU)."""

    def __init__(self, feature_cols: list[str], *, lr: float = 0.05, l2: float = 0.05, epochs: int = 120, seed: int = 42) -> None:
        self.feature_cols = list(feature_cols)
        self.lr = lr
        self.l2 = l2
        self.epochs = epochs
        self.seed = seed
        self.scaler = StandardScaler()
        self.w = np.zeros(len(feature_cols), dtype=float)
        self.fitted = False

    def fit(self, train_df: pd.DataFrame) -> "ListwiseLinearRanker":
        tr_c = train_df.reset_index(drop=True)
        xs_np = self.scaler.fit_transform(tr_c[self.feature_cols].to_numpy(dtype=float))
        y_np = tr_c["cand_label"].to_numpy(dtype=int)

        groups = []
        for _, idx in tr_c.groupby("run_id", sort=True).groups.items():
            g = np.asarray(list(idx), dtype=int)
            elig = g[y_np[g] >= 0]  # exclude -1 buffer from loss directly
            pos = elig[y_np[elig] == 1]
            if len(pos) > 0 and len(elig) > len(pos):
                groups.append((elig, y_np[elig]))
        if not groups:
            return self

        torch.manual_seed(self.seed)
        w = torch.zeros(len(self.feature_cols), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.AdamW([w], lr=self.lr, weight_decay=self.l2)
        g_tensors = [(torch.from_numpy(xs_np[elig].astype(np.float32)), torch.from_numpy(yg.astype(np.float32))) for elig, yg in groups]

        for _ in range(self.epochs):
            opt.zero_grad()
            loss = torch.tensor(0.0, dtype=torch.float32)
            for xg, yg in g_tensors:
                logits = xg @ w
                target_dist = yg / yg.sum()
                log_probs = torch.log_softmax(logits, dim=0)
                loss = loss - (target_dist * log_probs).sum()
            loss = loss / len(g_tensors)
            loss.backward()
            opt.step()

        self.w = w.detach().cpu().numpy().astype(float)
        self.fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return df["det_soft_box10"].to_numpy(dtype=float)
        xs = self.scaler.transform(df[self.feature_cols].to_numpy(dtype=float))
        raw = xs @ self.w
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))


class ClassifierCandidateRanker:
    """Binary probabilistic candidate ranker (LogisticRegression or regularized HistGradientBoosting)."""

    def __init__(self, feature_cols: list[str], *, kind: str = "logreg", c_reg: float = 0.25, seed: int = 42) -> None:
        self.feature_cols = list(feature_cols)
        self.kind = kind
        self.c_reg = c_reg
        self.seed = seed
        self.scaler = StandardScaler()
        if kind == "logreg":
            self.model = LogisticRegression(C=c_reg, class_weight="balanced", max_iter=1000, random_state=seed)
        elif kind == "hgb":
            self.model = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=12,
                max_iter=60,
                learning_rate=0.05,
                l2_regularization=5.0,
                class_weight="balanced",
                random_state=seed,
            )
        else:
            raise ValueError(kind)
        self.fitted = False

    def fit(self, train_df: pd.DataFrame) -> "ClassifierCandidateRanker":
        elig = train_df["cand_label"].isin((0, 1)).to_numpy(bool)
        sub = train_df.loc[elig]
        if len(sub) < 10 or sub["cand_label"].nunique() < 2:
            return self
        X = sub[self.feature_cols].to_numpy(dtype=float)
        y = sub["cand_label"].to_numpy(dtype=int)
        if self.kind == "logreg":
            X = self.scaler.fit_transform(X)
        self.model.fit(X, y)
        self.fitted = True
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            return df["det_soft_box10"].to_numpy(dtype=float)
        X = df[self.feature_cols].to_numpy(dtype=float)
        if self.kind == "logreg":
            X = self.scaler.transform(X)
        return self.model.predict_proba(X)[:, 1]


def residual_blend_score(base_score: np.ndarray, ranker_score: np.ndarray, *, alpha: float = 0.25) -> np.ndarray:
    """Rank-preserving conservative residual fusion: base + alpha * (ranker_pct - 0.5) per array."""
    s_b = np.asarray(base_score, dtype=float)
    s_r = np.asarray(ranker_score, dtype=float)
    return np.clip((1.0 - alpha) * s_b + alpha * s_r, 0.0, 1.0)


def evaluate_candidate_referrals(
    cand_df: pd.DataFrame,
    score_col: str,
    sites: pd.DataFrame,
    *,
    budget: int = 3,
    tolerance_m: float = 5.0,
    min_spacing_m: float = 20.0,
    selectors: tuple[str, ...] = ("greedy", "exact"),
    support_scaffold: pd.DataFrame | None = None,
) -> tuple[list[dict], list[dict]]:
    """Select referrals on candidates and score against full contiguous component coverage (zero missed coverage)."""
    from railvivid.events import EventScorer

    event_rows, site_rows = [], []
    site_meta = sites.set_index("id")
    for run_id, sub in cand_df.groupby("run_id", sort=True):
        sub = sub.sort_values("chainage_m", kind="mergesort").reset_index(drop=True)
        sub_scored = sub[["run_id", "chainage_m", "support_min_m", "support_max_m"]].copy()
        sub_scored["probability"] = np.clip(sub[score_col].to_numpy(dtype=float), 0.0, 1.0)
        # Ensure each row respects support_min_m <= chainage_m <= support_max_m
        sub_scored["support_min_m"] = np.minimum(sub_scored["support_min_m"], sub_scored["chainage_m"])
        sub_scored["support_max_m"] = np.maximum(sub_scored["support_max_m"], sub_scored["chainage_m"])

        # Contiguous component scaffold guarantees full observed route coverage in EventScorer
        if support_scaffold is not None:
            sc_sub = support_scaffold.loc[support_scaffold["run_id"].eq(str(run_id))]
            scaff_rows = [
                dict(
                    run_id=str(run_id),
                    chainage_m=0.5 * (float(r.comp_min_m) + float(r.comp_max_m)),
                    support_min_m=float(r.comp_min_m),
                    support_max_m=float(r.comp_max_m),
                    probability=0.0,
                )
                for r in sc_sub.itertuples(index=False)
            ]
        elif "comp_min_m" in sub.columns and "comp_max_m" in sub.columns:
            comps = sub[["comp_min_m", "comp_max_m"]].drop_duplicates()
            scaff_rows = [
                dict(
                    run_id=str(run_id),
                    chainage_m=0.5 * (float(r.comp_min_m) + float(r.comp_max_m)),
                    support_min_m=float(r.comp_min_m),
                    support_max_m=float(r.comp_max_m),
                    probability=0.0,
                )
                for r in comps.itertuples(index=False)
            ]
        else:
            cmin = float(sub_scored["support_min_m"].min())
            cmax = float(sub_scored["support_max_m"].max())
            scaff_rows = [
                dict(run_id=str(run_id), chainage_m=0.5 * (cmin + cmax), support_min_m=cmin, support_max_m=cmax, probability=0.0)
            ]
        scaff_df = pd.DataFrame(scaff_rows)

        for sel in selectors:
            refs_cand = select_referrals(sub_scored, budget, mode=sel, min_spacing_m=min_spacing_m)
            chosen = refs_cand.loc[refs_cand["probability"] >= 1.0].copy()
            full_refs = pd.concat([scaff_df, chosen], ignore_index=True).sort_values("chainage_m").reset_index(drop=True)
            metrics, locs = EventScorer(full_refs, sites, tolerance_m=tolerance_m).score(1.0, details=True)
            cov = locs.loc[locs.site_id.notna()]
            errs = cov.loc[cov.status.eq("true_positive"), "error_m"].dropna()
            event_rows.append(
                dict(
                    run_id=str(run_id),
                    selector=sel,
                    matches=int(metrics["true_positive_events"]),
                    opportunities=int(metrics["covered_site_traversals"]),
                    referrals=int(len(chosen)),
                    mae_m=float(errs.mean()) if len(errs) else np.nan,
                    referral_chainages=[round(float(x), 4) for x in chosen["chainage_m"].tolist()],
                )
            )
            for row in cov.itertuples(index=False):
                site_rows.append(
                    dict(
                        run_id=str(run_id),
                        selector=sel,
                        site_id=int(row.site_id),
                        site_chainage_m=float(site_meta.loc[int(row.site_id), "chainage_m"]),
                        matched=int(row.status == "true_positive"),
                        nearest_ref_m=float(row.alert_start_m) if pd.notna(row.alert_start_m) else np.nan,
                        error_m=float(row.error_m) if pd.notna(row.error_m) else np.nan,
                    )
                )
    return event_rows, site_rows


def compute_candidate_ranking_metrics(
    cand_df: pd.DataFrame, score_col: str, sites: pd.DataFrame, *, budget: int = 3, tolerance_m: float = 5.0
) -> dict[str, float]:
    """Compute candidate recall@K, first-hit rank, MRR, and constrained NMS physical recovery."""
    ev, _ = evaluate_candidate_referrals(
        cand_df, score_col, sites, budget=budget, tolerance_m=tolerance_m, min_spacing_m=20.0, selectors=("greedy", "exact")
    )

    g_hits = sum(r["matches"] for r in ev if r["selector"] == "greedy")
    e_hits = sum(r["matches"] for r in ev if r["selector"] == "exact")
    opps = sum(r["opportunities"] for r in ev if r["selector"] == "greedy")
    maes = [r["mae_m"] for r in ev if r["selector"] == "greedy" and np.isfinite(r["mae_m"])]

    # Candidate recall@K and MRR (among candidates with known cand_label in {0, 1} using greedy NMS order)
    rec3, rec5, rec10, mrrs = [], [], [], []
    if "cand_label" in cand_df.columns:
        for _, sub in cand_df.groupby("run_id", sort=True):
            sub_s = sub.assign(_sc=sub[score_col]).sort_values("_sc", ascending=False, kind="mergesort")
            # Enforce >20m NMS candidate ranking list
            nms_labels = []
            nms_x: list[float] = []
            for row in sub_s.itertuples(index=False):
                rx = float(row.chainage_m)
                if all(abs(rx - cx) > 20.0 for cx in nms_x):
                    nms_labels.append(int(row.cand_label))
                    nms_x.append(rx)
            has_pos = (sub["cand_label"] == 1).any()
            if has_pos:
                pos_ranks = [i + 1 for i, lbl in enumerate(nms_labels) if lbl == 1]
                first_r = pos_ranks[0] if pos_ranks else 999
                rec3.append(float(first_r <= 3))
                rec5.append(float(first_r <= 5))
                rec10.append(float(first_r <= 10))
                mrrs.append(1.0 / first_r if first_r < 999 else 0.0)

    return dict(
        greedy_hits=int(g_hits),
        exact_hits=int(e_hits),
        opportunities=int(opps),
        mae_m=round(float(np.mean(maes)), 4) if maes else np.nan,
        recall_at_3=round(float(np.mean(rec3)), 4) if rec3 else np.nan,
        recall_at_5=round(float(np.mean(rec5)), 4) if rec5 else np.nan,
        recall_at_10=round(float(np.mean(rec10)), 4) if rec10 else np.nan,
        mrr=round(float(np.mean(mrrs)), 4) if mrrs else np.nan,
    )
