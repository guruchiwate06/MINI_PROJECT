"""Compare common-route, fixed-workload inspections across one to three passes."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import average_precision_score


def run(source, artifacts, output):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.consensus_replay import MODELS, _load_cohort
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.repeated import segment_table
    from railvivid.replay import FOLDS, SEEDS, verify_text_artifact
    from railvivid.spatial_consensus import REFERRAL_EXCLUSION_M, fixed_referrals, score_passes

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    prepared = artifacts / "railvivid_v1"
    sites_path = prepared / "sites.csv"
    verify_text_artifact(sites_path, read_json(prepared / "READY.json")["artifacts"]["sites.csv"])
    sites = pd.read_csv(sites_path, float_precision="round_trip")
    inputs, refs, rows, events = [], {}, [], []
    for fold, model, seed in product(FOLDS, MODELS, SEEDS):
        parts, provenance = _load_cohort(artifacts, model, fold, seed, refs)
        inputs.append(provenance)
        test = segment_table(parts["test"], sites, 5.0, 6.0, 18.0)
        pass_ids = sorted(test.run_id.unique())
        if len(pass_ids) != 3:
            raise ValueError("Exactly three held-out runs are required")
        for count in (1, 2, 3):
            for subset in combinations(pass_ids, count):
                scores = score_passes(test, subset, "mean")
                known = scores.label.isin([0, 1])
                ap = average_precision_score(scores.loc[known, "label"], scores.loc[known, "probability"])
                for budget, tolerance in product((1, 2, 3), (5.0, 10.0)):
                    referrals = fixed_referrals(scores, budget)
                    metrics, locations = EventScorer(referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                    hits = metrics["true_positive_events"]
                    if hits + metrics["false_positive_events"] != budget:
                        raise ValueError("The common route cannot accommodate the full inspection list")
                    if metrics["covered_site_traversals"] != 3:
                        raise ValueError("Common-route support lost one of the three held-out sites")
                    key = dict(fold=fold, model=model, seed=seed, passes=count,
                               test_runs="|".join(subset), budget=budget, tolerance_m=tolerance)
                    rows.append({**key, "segment_ap": ap, "matches": hits,
                                 "route_km": metrics["evaluated_distance_km"]})
                    events.append(locations.assign(**key))
    subsets = pd.DataFrame(rows)
    locations = pd.concat(events, ignore_index=True)
    if len(subsets) != len(MODELS) * len(FOLDS) * len(SEEDS) * 7 * 6:
        raise ValueError("Incomplete pass-by-budget evaluation")
    if not subsets.groupby("fold").route_km.nunique().eq(1).all():
        raise ValueError("Route support differs between pass counts or detectors")
    keys = ["fold", "model", "seed", "passes", "budget", "tolerance_m"]
    fits = subsets.groupby(keys, as_index=False)[["segment_ap", "matches", "route_km"]].mean()
    summary = fits.groupby(keys[1:2] + keys[3:], as_index=False)[["segment_ap", "matches"]].mean()
    by_site = locations.loc[locations.site_id.notna()].copy()
    by_site["matched"] = by_site.status.eq("true_positive")
    by_site = by_site.groupby(["fold", "site_id", "model", "passes", "budget", "tolerance_m"],
                              as_index=False).matched.agg(["sum", "size"])
    output.mkdir(parents=True)
    for name, table in (("subsets", subsets), ("referrals", locations), ("per_fit", fits),
                        ("summary", summary), ("by_site", by_site)):
        write_csv(output / f"{name}.csv", table)
    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL, "route_segment_m": 5.0, "budgets": [1, 2, 3],
        "match_tolerances_m": [5.0, 10.0], "referral_exclusion_m": REFERRAL_EXCLUSION_M,
        "sites_sha256": file_hash(sites_path), "prediction_inputs": inputs,
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
        "pass_aggregation": "Mean score per pass per segment, then equal mean over each selected subset.",
        "interpretation": "Exploratory. Equal subset means per fit; runs, sites, and seeds are reused.",
    })
    print(f"Verified {len(subsets)} subset/budget/tolerance outcomes and {len(by_site)} site summaries")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.output)
