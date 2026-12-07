"""Versioned purged (>=90d gap + training-side as-of maintenance cutoff) check for DR-Train.

Uses the verified cached pass features from commit 61ee0d2 without re-reading raw .mat
files or touching the active TRACK-OT++ GPU ablation runner. Keeps 61ee0d2 results as
exploratory, enforces train pass cutoff <= 2015-05-01 (>=92d before test start 2015-08-01)
with training-side as-of maintenance cutoff <= 2015-05-01 (and < 2015-08-01), evaluates
on the exact unchanged test cohorts >= 2015-08-01, and quantifies paired deltas.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


VIB_FEATURES = [
    "rms",
    "peak_abs",
    "std_dev",
    "kurtosis",
    "skewness",
    "mean_sq_power",
    "crest_factor",
    "psd_200_750_frac",
]
INSTRUMENTED_REGIONS = [1, 2, 3, 5, 6, 7, 8]
TEST_START = pd.Timestamp("2015-08-01")
PURGED_TRAIN_PASS_CUTOFF = pd.Timestamp("2015-05-01")  # 92 days before 2015-08-01
PURGED_MAINT_ASOF = pd.Timestamp("2015-05-01")  # strictly pre-test & as-of pass cutoff


def make_models():
    return {
        "LogReg_C1": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "RF_200": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=4),
        "SVC_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42)),
        "kNN_5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def load_verified_events(dr_root: Path, work_mode: str) -> pd.DataFrame:
    maint = pd.read_csv(dr_root / "audit_results" / "maintenance_rows_with_crosswalk.csv")
    stations = pd.read_csv(dr_root / "audit_results" / "resolved_station_coordinates.csv").set_index("stop_name").to_dict("index")
    maint["Start Date"] = pd.to_datetime(maint["Start Date"])
    maint["End Date"] = pd.to_datetime(maint["End Date"])
    sub = maint[maint["suitable_for_labels_refined"]].copy()
    if work_mode == "tamping_only":
        sub = sub[sub["work_category"] == "tamping_surfacing"].copy()

    def regions_500(r):
        regs = set()
        for col in ("endpoint_1_match", "endpoint_2_match"):
            v = r[col]
            if pd.isna(v):
                continue
            sv = str(v)
            if sv.startswith("interval:"):
                regs.add(2)
            elif sv in stations and stations[sv]["dist_to_region_m"] <= 500.0:
                regs.add(int(stations[sv]["region"]))
        return sorted(regs)

    sub["regions"] = sub.apply(regions_500, axis=1)
    return sub[sub["regions"].map(len) > 0].copy()


def apply_labels(passes: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    out = passes.copy()
    out["label"] = 0
    out["near_event"] = False
    for ev in events.itertuples():
        for reg in ev.regions:
            m_pos = (out["region"] == reg) & (out["dt"] < ev._1) & (out["dt"] >= ev._1 - timedelta(days=60))
            out.loc[m_pos, "label"] = 1
            m_buf = (out["region"] == reg) & (out["dt"] >= ev._1 - timedelta(days=90)) & (out["dt"] <= ev._2 + timedelta(days=90))
            out.loc[m_buf, "near_event"] = True
    return out[(out["label"] == 1) | (~out["near_event"])].copy().reset_index(drop=True)


def score_slice(y_tr: np.ndarray, X_tr: np.ndarray, y_te: np.ndarray, X_te: np.ndarray, tr_df: pd.DataFrame, te_df: pd.DataFrame, meta: dict) -> list[dict]:
    out = []
    n_tr, pos_tr = len(y_tr), int(y_tr.sum())
    n_te, pos_te = len(y_te), int(y_te.sum())
    tr_regs = json.dumps(tr_df[tr_df["label"] == 1]["region"].value_counts().sort_index().to_dict())
    te_regs = json.dumps(te_df.groupby("region")["label"].agg(["size", "sum"]).to_dict("index"))
    base_info = {
        **meta,
        "n_train": n_tr,
        "n_train_pos": pos_tr,
        "train_prevalence": float(pos_tr / max(n_tr, 1)),
        "train_pos_by_region": tr_regs,
        "train_min_date": str(tr_df["date"].min()) if n_tr else None,
        "train_max_date": str(tr_df["date"].max()) if n_tr else None,
        "n_test": n_te,
        "n_test_pos": pos_te,
        "test_prevalence": float(pos_te / max(n_te, 1)),
        "test_by_region": te_regs,
    }
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
        for model_name in make_models():
            out.append({
                **base_info,
                "model": model_name,
                "status": "SKIPPED_SINGLE_CLASS",
                "roc_auc": np.nan,
                "ap": np.nan,
                "balanced_acc_0p5": np.nan,
                "top20pct_budget": max(1, int(round(0.20 * n_te))),
                "top20pct_hits": np.nan,
                "top20pct_precision": np.nan,
                "top20pct_recall": np.nan,
                "tied_prob_values": np.nan,
            })
        return out

    for model_name, clf in make_models().items():
        clf.fit(X_tr, y_tr)
        p = clf.predict_proba(X_te)[:, 1]
        order = np.argsort(-p, kind="mergesort")
        b20 = max(1, int(round(0.20 * n_te)))
        h20 = int(y_te[order[:b20]].sum())
        cutoff_val = p[order[b20 - 1]]
        ties_at_cutoff = int((p == cutoff_val).sum())
        out.append({
            **base_info,
            "model": model_name,
            "status": "OK",
            "roc_auc": float(roc_auc_score(y_te, p)),
            "ap": float(average_precision_score(y_te, p)),
            "balanced_acc_0p5": float(balanced_accuracy_score(y_te, (p >= 0.5).astype(int))),
            "top20pct_budget": b20,
            "top20pct_hits": h20,
            "top20pct_precision": float(h20 / b20),
            "top20pct_recall": float(h20 / pos_te),
            "ties_at_top20_cutoff": ties_at_cutoff,
        })
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dr-root", type=Path, default=Path(r"E:\DR_Train"))
    parser.add_argument("--cache-dir", type=Path, default=Path("model_training/followup/dr_train_protocol_evidence"))
    parser.add_argument("--output", type=Path, default=Path("model_training/followup/dr_train_purged_v2"))
    args = parser.parse_args()

    proto_orig = json.loads((args.cache_dir / "protocol.json").read_text())
    cache_path = args.cache_dir / "dr_train_all_regions_passes.csv"
    actual_cache_sha = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    expected_cache_sha = proto_orig["sha256"]["dr_train_all_regions_passes.csv"]
    if actual_cache_sha != expected_cache_sha:
        raise RuntimeError(f"Cache SHA mismatch: {actual_cache_sha} != {expected_cache_sha}")

    passes_all = pd.read_csv(cache_path)
    passes = passes_all[passes_all["region"].isin(INSTRUMENTED_REGIONS)].copy()
    passes["dt"] = pd.to_datetime(passes["date"])

    all_rows = []
    coverage_limits = {}

    for mode in ("all_verified_work", "tamping_only"):
        events_all = load_verified_events(args.dr_root, mode)
        events_asof = events_all[(events_all["Start Date"] <= PURGED_MAINT_ASOF) & (events_all["End Date"] <= PURGED_MAINT_ASOF)].copy()
        events_pretest = events_all[(events_all["Start Date"] < TEST_START) & (events_all["End Date"] < TEST_START)].copy()

        # Exploratory (61ee0d2): labeled globally across all events before temporal split
        exp_full = apply_labels(passes, events_all)
        exp_tr = exp_full[exp_full["dt"] <= pd.Timestamp("2015-06-30")].copy()
        te_unchanged = exp_full[exp_full["dt"] >= TEST_START].copy()

        # Purged >=92d gap (train passes <= 2015-05-01, maintenance strictly as-of <= 2015-05-01)
        pur_tr_asof = apply_labels(passes[passes["dt"] <= PURGED_TRAIN_PASS_CUTOFF], events_asof)
        pur_tr_pretest = apply_labels(passes[passes["dt"] <= PURGED_TRAIN_PASS_CUTOFF], events_pretest)
        assert pur_tr_asof[["pass_uid", "label"]].equals(pur_tr_pretest[["pass_uid", "label"]]), (
            "Purged <=2015-05-01 and <2015-08-01 as-of cutoffs unexpectedly differed"
        )

        coverage_limits[mode] = {
            "exploratory_train": {"n": len(exp_tr), "pos": int(exp_tr["label"].sum()), "regions": exp_tr[exp_tr["label"] == 1]["region"].value_counts().sort_index().to_dict()},
            "purged_92d_train": {"n": len(pur_tr_asof), "pos": int(pur_tr_asof["label"].sum()), "regions": pur_tr_asof[pur_tr_asof["label"] == 1]["region"].value_counts().sort_index().to_dict()},
            "unchanged_test": {"n": len(te_unchanged), "pos": int(te_unchanged["label"].sum()), "by_region": te_unchanged.groupby("region")["label"].agg(["size", "sum"]).to_dict("index")},
            "single_class_test_regions": [int(r) for r, g in te_unchanged.groupby("region") if g["label"].nunique() < 2 and len(g) > 0],
        }

        for split_version, tr_df in (("exploratory_32d", exp_tr), ("purged_92d_asof", pur_tr_asof)):
            # 1. Time-blocked
            all_rows.extend(score_slice(
                tr_df["label"].to_numpy(int), tr_df[VIB_FEATURES].to_numpy(np.float64),
                te_unchanged["label"].to_numpy(int), te_unchanged[VIB_FEATURES].to_numpy(np.float64),
                tr_df, te_unchanged,
                {"work_mode": mode, "split_version": split_version, "protocol": "time_blocked", "protocol_slice": "future_ge_2015_08"},
            ))
            # 2. Joint section + time-blocked (all positive-test regions with >=15 test rows)
            for reg in sorted(te_unchanged["region"].unique()):
                te_s = te_unchanged[te_unchanged["region"] == reg].copy()
                tr_s = tr_df[tr_df["region"] != reg].copy()
                if len(te_s) < 15:
                    continue
                if te_s["label"].sum() == 0:
                    continue
                all_rows.extend(score_slice(
                    tr_s["label"].to_numpy(int), tr_s[VIB_FEATURES].to_numpy(np.float64),
                    te_s["label"].to_numpy(int), te_s[VIB_FEATURES].to_numpy(np.float64),
                    tr_s, te_s,
                    {"work_mode": mode, "split_version": split_version, "protocol": "section_and_time_blocked", "protocol_slice": f"region_{reg}_future"},
                ))

    res = pd.DataFrame(all_rows)
    # Cross-check exploratory_32d against 61ee0d2 per_slice_results.csv on comparable OK slices
    orig_slices = pd.read_csv(args.cache_dir / "per_slice_results.csv")
    exp_ok = res[(res["split_version"] == "exploratory_32d") & (res["status"] == "OK")].copy()
    merged_check = exp_ok.merge(
        orig_slices, on=["work_mode", "protocol", "protocol_slice", "model"], suffixes=("_new", "_orig")
    )
    assert len(merged_check) == len(exp_ok), "Failed to match all exploratory slices against 61ee0d2"
    max_repro_diff = float(np.max(np.abs(merged_check["ap_new"] - merged_check["ap_orig"])))

    # Paired deltas (purged_92d_asof - exploratory_32d) on identical test slices
    keys = ["work_mode", "protocol", "protocol_slice", "model"]
    exp_part = res[res["split_version"] == "exploratory_32d"]
    pur_part = res[res["split_version"] == "purged_92d_asof"]
    paired = pur_part.merge(exp_part, on=keys, suffixes=("_purged", "_exploratory"))
    for metric in ("roc_auc", "ap", "balanced_acc_0p5", "top20pct_precision", "top20pct_recall"):
        paired[f"delta_{metric}"] = paired[f"{metric}_purged"] - paired[f"{metric}_exploratory"]

    # Summary aggregated across runnable OK slices (matched where both exploratory and purged are OK)
    both_ok = paired[(paired["status_purged"] == "OK") & (paired["status_exploratory"] == "OK")].copy()
    summary = both_ok.groupby(["work_mode", "protocol", "model"], as_index=False)[[
        "roc_auc_exploratory", "roc_auc_purged", "delta_roc_auc",
        "ap_exploratory", "ap_purged", "delta_ap",
        "top20pct_precision_exploratory", "top20pct_precision_purged", "delta_top20pct_precision",
        "top20pct_recall_exploratory", "top20pct_recall_purged", "delta_top20pct_recall",
    ]].mean()

    args.output.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.output / "purged_vs_exploratory_slices.csv", index=False)
    paired.to_csv(args.output / "purged_vs_exploratory_paired.csv", index=False)
    summary.to_csv(args.output / "purged_vs_exploratory_summary.csv", index=False)

    proto = {
        "cache_file": str(cache_path),
        "cache_sha256_verified": actual_cache_sha,
        "cutoffs": {
            "exploratory_32d": {"train_pass_max": "2015-06-30", "test_start": "2015-08-01", "min_gap_days": 32, "maintenance_scope": "global_all_dates (leaky for future Jul/Aug 2015 events)"},
            "purged_92d_asof": {
                "train_pass_cutoff": "2015-05-01",
                "actual_train_pass_max": str(passes.loc[passes["dt"] <= PURGED_TRAIN_PASS_CUTOFF, "date"].max()),
                "train_maint_as_of_cutoff": "2015-05-01",
                "pre_test_era_maint_cutoff": "2015-07-31",
                "note_asof_equivalence": "train_maint_as_of <= 2015-05-01 and < 2015-08-01 produce identical labels/rows on dt <= 2015-05-01 because zero local passes occur between 2014-12-12 and 2015-05-01.",
                "test_start": "2015-08-01",
                "min_declared_gap_days": 92,
                "actual_gap_days": int((TEST_START - passes.loc[passes["dt"] <= PURGED_TRAIN_PASS_CUTOFF, "dt"].max()).days),
            },
        },
        "reproduction_check_max_abs_ap_diff_vs_61ee0d2": max_repro_diff,
        "coverage_and_class_limits": coverage_limits,
        "output_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.csv"))},
    }
    (args.output / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n")

    print(f"Verified cache SHA: {actual_cache_sha[:16]} | Repro max AP diff vs 61ee0d2: {max_repro_diff:.2e}")
    print("\n=== PAIRED MATCHED SUMMARY (UNCHANGED TEST COHORTS) ===")
    print(summary.round(4).to_string(index=False))
    print("\n=== SKIPPED / SINGLE-CLASS SLICES ===")
    print(res[res["status"] != "OK"][["work_mode", "split_version", "protocol", "protocol_slice", "n_train", "n_train_pos", "n_test", "n_test_pos", "status"]].drop_duplicates().to_string(index=False))


if __name__ == "__main__":
    main()
