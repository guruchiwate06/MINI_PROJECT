"""Compute matched clean vs stress deltas across all completed robustness artifacts (9 runs x 9 conditions = 81).

Distinguishes the 64/72 baseline-HEAD completed runs (8 runs) + the 8 recovered runs for
Fold 1 Seed 42 (isolated eb92082 source), reporting per-run and aggregate matched deltas
relative to each run's preserved zero-shift `test_clean` evaluation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from railvivid.common import write_csv, write_json

ROB_DIR = root / "reports" / "robustness_stress"
CASES = [
    "shift_minus15",
    "shift_minus10",
    "shift_minus5",
    "shift_plus5",
    "shift_plus10",
    "shift_plus15",
    "missing_vision",
    "missing_vibration",
]


def main() -> int:
    df = pd.read_csv(ROB_DIR / "robustness_summary.csv")
    clean = df[df["condition"] == "clean"].set_index(["fold", "seed"])
    stress = df[df["condition"] != "clean"].copy()

    delta_rows = []
    for _, r in stress.iterrows():
        c = clean.loc[(r["fold"], r["seed"])]
        source_group = "eb92082_recovered" if r["job_id"] == "track_ot_pp_fold1_full_s42" else "head_13f1342"
        delta_rows.append({
            "job_id": r["job_id"],
            "fold": int(r["fold"]),
            "seed": int(r["seed"]),
            "source_group": source_group,
            "condition": r["condition"],
            "clean_ap": float(c["average_precision"]),
            "stress_ap": float(r["average_precision"]),
            "delta_ap": float(r["average_precision"] - c["average_precision"]),
            "clean_roc_auc": float(c["roc_auc"]),
            "stress_roc_auc": float(r["roc_auc"]),
            "delta_roc_auc": float(r["roc_auc"] - c["roc_auc"]),
            "clean_brier": float(c["brier"]),
            "stress_brier": float(r["brier"]),
            "delta_brier": float(r["brier"] - c["brier"]),
            "clean_f1": float(c["f1"]),
            "stress_f1": float(r["f1"]),
            "delta_f1": float(r["f1"] - c["f1"]),
            "clean_event_recall": float(c["event_recall"]),
            "stress_event_recall": float(r["event_recall"]),
            "delta_event_recall": float(r["event_recall"] - c["event_recall"]),
            "clean_fa_per_km": float(c["false_alarms_per_km"]),
            "stress_fa_per_km": float(r["false_alarms_per_km"]),
            "delta_fa_per_km": float(r["false_alarms_per_km"] - c["false_alarms_per_km"]),
        })

    out = pd.DataFrame(delta_rows)
    write_csv(ROB_DIR / "robustness_matched_deltas_81.csv", out)

    agg_8 = (
        out[out["source_group"] == "head_13f1342"]
        .groupby("condition")[["delta_ap", "delta_roc_auc", "delta_brier", "delta_f1", "delta_event_recall", "delta_fa_per_km"]]
        .agg(["mean", "std"])
        .loc[CASES]
    )
    agg_9 = (
        out.groupby("condition")[["delta_ap", "delta_roc_auc", "delta_brier", "delta_f1", "delta_event_recall", "delta_fa_per_km"]]
        .agg(["mean", "std"])
        .loc[CASES]
    )
    print("=== 64/72 HEAD-13f1342 RUNS (n=8): MATCHED DELTAS VS CLEAN ===", flush=True)
    print(agg_8.round(4).to_string(), flush=True)
    print("\n=== ALL 72/72 RUNS INCLUDING RECOVERED FOLD1_S42 (n=9): MATCHED DELTAS VS CLEAN ===", flush=True)
    print(agg_9.round(4).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
