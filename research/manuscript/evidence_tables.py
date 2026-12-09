from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT.parent / "model_training" / "rail_care" / "evidence"

MODELS = (
    ("RF", "rf"),
    ("RF + TCN", "rf_tcn"),
    ("Local RF + TCN", "rf_tcn_local"),
    ("Moving average", "rf_tcn_moving_average"),
    ("RF + full TRACK-OT++", "rf_track_ot_equal"),
    ("Full TRACK-OT++", "track_ot_full"),
    ("RAIL-CARE", "rail_care"),
)


def verified_rows(evidence, directory, name):
    file = evidence / directory / name
    protocol = json.loads(file.with_name("protocol.json").read_text(encoding="utf-8"))
    raw = file.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    actual = {sha256(value).hexdigest() for value in (raw, lf, lf.replace(b"\n", b"\r\n"))}
    if protocol["outputs"][name] not in actual:
        raise ValueError(f"Published output hash mismatch: {file}")
    with file.open(encoding="utf-8", newline="") as stream:
        return list(DictReader(stream))


def is_primary(row):
    return all(float(row[column]) == value for column, value in dict(
        segment_m=5, origin_m=0, separation_m=20, budget=3, tolerance_m=5,
    ).items())


def evidence_tables(evidence=EVIDENCE):
    window_ap = verified_rows(evidence, "physics_baselines", "window_ap.csv")
    geometry = {row["fold"]: row for row in verified_rows(evidence, "referral_optimization", "spatial_baselines.csv")
                if is_primary(row)}
    selectors = {(row["model"], row["policy"]): row
                 for row in verified_rows(evidence, "referral_optimization", "summary.csv")
                 if is_primary(row) and row["passes"] == "1"}
    sites = {(row["fold"], int(row["site_id"]))
             for row in verified_rows(evidence, "referral_optimization", "by_site.csv")
             if is_primary(row) and row["passes"] == "1" and row["model"] == "rf" and row["policy"] == "greedy"}
    fold_rows = [("Fold", "Sites", "Binary windows", "Positive", "Common km")]
    for row in window_ap:
        if row["arm"] != "archived_rf_seed42":
            continue
        fold = row["fold"]
        site_ids = tuple(sorted(site_id for site_fold, site_id in sites if site_fold == fold))
        if len(site_ids) != 3:
            raise ValueError(f"Unexpected target count in fold {fold}")
        fold_rows.append((fold, f"{site_ids[0]}–{site_ids[-1]}", row["evaluated_windows"],
                          row["positive_windows"], f"{float(geometry[fold]['route_km']):.3f}"))

    recovery_rows = [("Score", "Greedy", "Exact", "Coverage")]
    for name, model in MODELS:
        cells = [selectors[model, policy] for policy in ("greedy", "exact_additive", "coverage_greedy")]
        if any(row["covered_sites"] != "81" or row["referrals"] != "81" for row in cells):
            raise ValueError(f"Primary cohort or list size changed for {model}")
        recovery_rows.append((name, *(row["matches"] for row in cells)))
    return {"Fold": fold_rows, "Score": recovery_rows}
