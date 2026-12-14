"""Unit, partition-isolation, and physical-recovery tests for CPRR."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model_training.cprr.core import (
    ROBUST18_COLS_ORDERED,
    build_continuous_map,
    extract_continuous_peaks,
    select_referrals,
    support_components,
)
from model_training.cprr.candidates import (
    ALL_CANDIDATE_FEATURES,
    PHYSICS_ONLY_CANDIDATE_FEATURES,
    STREAMING_SAFE_FEATURES,
    extract_candidate_features,
    fit_speed_nuisance_model,
    label_candidates_strict_train_only,
)
from model_training.cprr.ranking import (
    ClassifierCandidateRanker,
    ListwiseLinearRanker,
    PairwiseLogisticRanker,
    evaluate_candidate_referrals,
    residual_blend_score,
)


def _synthetic_corridor(gaps: bool = True) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Synthetic dual-component corridor with window features and two planted sites."""
    xs1 = np.arange(100.0, 200.0, 2.0)
    xs2 = np.arange(300.0, 420.0, 2.0) if gaps else np.arange(200.0, 320.0, 2.0)
    xs = np.concatenate([xs1, xs2])
    n = len(xs)
    target2 = 350.0 if gaps else 250.0
    # True peaks at x=150 (high) and target2 (moderate); decoy nuisance peak at x=120
    p1 = 0.88 * np.exp(-0.5 * ((xs - 150.0) / 3.5) ** 2)
    p2 = 0.72 * np.exp(-0.5 * ((xs - target2) / 3.5) ** 2)
    p_decoy = 0.78 * np.exp(-0.5 * ((xs - 120.0) / 8.0) ** 2)
    probs = np.clip(0.05 + p1 + p2 + p_decoy, 0.01, 0.99)

    rng = np.random.default_rng(7)
    data = dict(
        run_id=["r1"] * n,
        chainage_m=xs,
        support_min_m=xs - 1.0,
        support_max_m=xs + 1.0,
        direction=["AtoB"] * n,
        target_speed_kmh=np.full(n, 20.0),
        eligible_supervised=np.ones(n, dtype=bool),
        label=(np.minimum(np.abs(xs - 150.0), np.abs(xs - target2)) <= 6.0).astype(int),
        p_rf18_oof=probs.copy(),
        p_rf18_softambig_oof=probs.copy(),
        p_tcn_narrow_e8_oof=0.5 * probs.copy(),
        raw_rms_mean=1.0 + 1.5 * (p1 + p2),
        raw_kurt_max=3.0 + 8.0 * (p1 + p2),
    )
    for ch in range(1, 7):
        base_iqr = 0.02 + 0.06 * (p1 + p2) + rng.normal(0.0, 0.002, n)
        base_mad = 0.01 + 0.04 * (p1 + p2) + rng.normal(0.0, 0.001, n)
        # True sites show spectral entropy drop; decoy has elevated broadband IQR without entropy drop
        base_ent = 0.90 - 0.35 * (p1 + p2) + rng.normal(0.0, 0.01, n)
        if ch in (1, 3):
            base_iqr += 0.05 * p_decoy
        data[f"channel{ch}_iqr"] = np.clip(base_iqr, 0.001, 2.0)
        data[f"channel{ch}_mad"] = np.clip(base_mad, 0.001, 2.0)
        data[f"channel{ch}_entropy"] = np.clip(base_ent, 0.05, 1.0)

    win_df = pd.DataFrame(data)
    sites = pd.DataFrame(dict(id=[1, 2], chainage_m=[150.0, target2]))
    return win_df, probs, sites


class CprrInvariantTests(unittest.TestCase):
    def test_zero_leakage_feature_contract(self) -> None:
        forbidden = {
            "site_id",
            "cand_label",
            "cand_nearest_site",
            "cand_site_dist_m",
            "chainage_m",
            "latitude",
            "longitude",
            "lat",
            "lon",
            "run_id",
        }
        self.assertEqual(len(ALL_CANDIDATE_FEATURES), 46)
        self.assertTrue(forbidden.isdisjoint(set(ALL_CANDIDATE_FEATURES)))
        self.assertTrue(set(PHYSICS_ONLY_CANDIDATE_FEATURES).issubset(set(ALL_CANDIDATE_FEATURES)))
        self.assertTrue(set(STREAMING_SAFE_FEATURES).issubset(set(PHYSICS_ONLY_CANDIDATE_FEATURES)))
        for feat in PHYSICS_ONLY_CANDIDATE_FEATURES:
            self.assertNotIn("tcn", feat)
        self.assertEqual(len(ROBUST18_COLS_ORDERED), 18)

    def test_gap_isolation_and_peak_bounds(self) -> None:
        win_df, probs, sites = _synthetic_corridor(gaps=True)
        for kernel in ("box", "cosine", "epanechnikov", "triangle", "gaussian"):
            cmap = build_continuous_map(win_df, probs, sites, kernel=kernel, radius_m=10.0, step_m=0.5)
            self.assertGreater(len(cmap), 0)
            self.assertTrue(np.all(np.isfinite(cmap["probability"])))
            # Zero interpolated points inside the [200, 300] gap
            in_gap = (cmap["chainage_m"] > 201.0) & (cmap["chainage_m"] < 299.0)
            self.assertFalse(in_gap.any(), f"Interpolated points bridged unsupported gap for {kernel}")
            peaks = extract_continuous_peaks(cmap, mode="local_max", min_peak_dist_m=3.0, refine_centroid_m=2.5)
            self.assertGreater(len(peaks), 0)
            self.assertTrue((peaks["chainage_m"] >= peaks["support_min_m"] - 1e-9).all())
            self.assertTrue((peaks["chainage_m"] <= peaks["support_max_m"] + 1e-9).all())

    def test_support_components_split(self) -> None:
        lo = np.array([0.0, 2.0, 4.0, 50.0, 52.0])
        hi = np.array([2.0, 4.0, 6.0, 52.0, 54.0])
        self.assertEqual(support_components(lo, hi).tolist(), [0, 0, 0, 1, 1])

    def test_candidate_feature_extraction_and_strict_train_labeling(self) -> None:
        win_df, _, sites = _synthetic_corridor(gaps=True)
        spd = fit_speed_nuisance_model(win_df)
        cand_df = extract_candidate_features(win_df, sites, is_oof=True, speed_reg_params=spd)
        self.assertGreaterEqual(len(cand_df), 3)
        missing_cols = [c for c in ALL_CANDIDATE_FEATURES if c not in cand_df.columns]
        self.assertEqual(missing_cols, [])
        self.assertFalse(cand_df[ALL_CANDIDATE_FEATURES].isna().any().any())

        # Label strictly using ONLY site 1; site 2 (350m) must remain unlabeled background (0), not positive!
        labeled = label_candidates_strict_train_only(cand_df, sites, train_site_ids={1}, pos_tol_m=5.0, ambig_m=18.0)
        near_s1 = labeled.loc[np.abs(labeled["chainage_m"] - 150.0) <= 5.0]
        near_s2 = labeled.loc[np.abs(labeled["chainage_m"] - 350.0) <= 5.0]
        self.assertTrue((near_s1["cand_label"] == 1).all())
        self.assertTrue((near_s2["cand_label"] == 0).all())

    def test_spacing_constraint_and_synthetic_ranker_recovery(self) -> None:
        # Plant a synthetic dataset where rank #4 window peak is actually the true defect in physics features,
        # while nuisance broad plateaus rank higher by raw detector score alone.
        rng = np.random.default_rng(123)
        rows = []
        sites_list = []
        for r_idx in range(10):
            rid = f"run_{r_idx}"
            base_x = 100.0
            # True defect at x=250 ranked ~4th by base det_soft_box10 (0.55), strong prominence & entropy drop
            # Three decoy peaks ranked higher by base det_soft_box10 (0.80, 0.72, 0.65) with low entropy drop
            cands = [
                (140.0, 0.80, 0.05, 0.01, 0),
                (180.0, 0.72, 0.04, 0.02, 0),
                (215.0, 0.65, 0.06, 0.02, 0),
                (250.0, 0.55, 0.45, 0.42, 1),  # True rank-4 peak!
                (300.0, 0.40, 0.03, 0.01, 0),
            ]
            for cx, det, prom, ent_drop, y in cands:
                row = {f: float(rng.normal(0.0, 0.05)) for f in ALL_CANDIDATE_FEATURES}
                row["det_soft_box10"] = det + float(rng.normal(0.0, 0.01))
                row["morph_prominence_40m"] = prom + float(rng.normal(0.0, 0.02))
                row["phys_entropy_drop"] = ent_drop + float(rng.normal(0.0, 0.02))
                row["phys_mad_contrast_ratio"] = (2.5 if y == 1 else 0.8) + float(rng.normal(0.0, 0.05))
                row["run_id"] = rid
                row["chainage_m"] = cx
                row["support_min_m"] = 90.0
                row["support_max_m"] = 350.0
                row["comp_min_m"] = 90.0
                row["comp_max_m"] = 350.0
                row["cand_label"] = y
                rows.append(row)
        df = pd.DataFrame(rows)
        sites = pd.DataFrame(dict(id=[1], chainage_m=[250.0]))
        tr_df = df.loc[df["run_id"].isin([f"run_{i}" for i in range(6)])].copy()
        va_df = df.loc[df["run_id"].isin([f"run_{i}" for i in range(6, 10)])].copy()

        # Baseline det_soft_box10 selects (140, 180, 215) -> 0/4 matches at budget=3
        ev_base, _ = evaluate_candidate_referrals(va_df, "det_soft_box10", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0)
        base_hits = sum(r["matches"] for r in ev_base if r["selector"] == "greedy")
        self.assertEqual(base_hits, 0)

        for ranker_cls, kwargs in (
            (PairwiseLogisticRanker, dict(c_reg=0.5)),
            (ListwiseLinearRanker, dict(lr=0.1, epochs=120)),
            (ClassifierCandidateRanker, dict(kind="logreg", c_reg=0.5)),
        ):
            ranker = ranker_cls(PHYSICS_ONLY_CANDIDATE_FEATURES, **kwargs).fit(tr_df)
            s_rank = ranker.score(va_df)
            scored = va_df.assign(score_blend=residual_blend_score(va_df["det_soft_box10"].to_numpy(), s_rank, alpha=0.5))
            ev_new, _ = evaluate_candidate_referrals(scored, "score_blend", sites, budget=3, tolerance_m=5.0, min_spacing_m=20.0)
            new_hits = sum(r["matches"] for r in ev_new if r["selector"] == "greedy")
            self.assertEqual(new_hits, 4, f"{ranker_cls.__name__} failed to rescue planted rank-4 peaks")

            # Verify >20m spacing constraint holds strictly on every run
            for _, sub in scored.groupby("run_id"):
                sub_s = sub[["run_id", "chainage_m", "support_min_m", "support_max_m"]].assign(probability=sub["score_blend"])
                refs = select_referrals(sub_s, 3, mode="greedy", min_spacing_m=20.0)
                sel_x = sorted(refs.loc[refs["probability"] >= 1.0, "chainage_m"].tolist())
                for a, b in zip(sel_x[:-1], sel_x[1:]):
                    self.assertGreater(abs(b - a), 20.0)


if __name__ == "__main__":
    unittest.main()
