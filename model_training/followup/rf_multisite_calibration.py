"""Compare one-site and three-site RF alert calibration with the same fitted models."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from prepare_camera import manifests


def separate_validation(manifest, sites):
    original = {part: frame for part, frame in manifest.groupby("partition")}
    extra = original["train"].copy()
    order = sites.sort_values("chainage_m")
    boundaries = (order.chainage_m.to_numpy()[:-1] + order.chainage_m.to_numpy()[1:]) / 2
    bounds = order.assign(lower=np.r_[-np.inf, boundaries], upper=np.r_[boundaries, np.inf]).set_index("id")
    extra = extra.join(bounds[["lower", "upper"]], on="sector_site_id")
    guard = 10
    extra = extra.loc[(extra.support_min_m >= extra.lower + guard)
                      & (extra.support_max_m <= extra.upper - guard)].drop(columns=["lower", "upper"])
    counts = extra.groupby(["run_id", "sector_site_id", "label"]).size().to_dict()
    eligible = []
    for sectors, runs in product(combinations(sorted(extra.sector_site_id.unique()), 2),
                                 combinations(sorted(extra.run_id.unique()), 2)):
        strata = list(product(runs, sectors))
        minimum = min(counts.get((*stratum, label), 0) for stratum in strata for label in (0, 1))
        if minimum:
            eligible.append((minimum, tuple(sectors), tuple(runs)))
    if not eligible:
        raise ValueError("Could not reserve two extra calibration sites with positives and negatives")
    _, validation_sites, validation_runs = min(eligible, key=lambda x: (-x[0], x[1], x[2]))
    new_run = extra.run_id.isin(validation_runs)
    new_sector = extra.sector_site_id.isin(validation_sites)
    train = extra.loc[~new_run & ~new_sector & extra.label.isin((0, 1))]
    single = original["validation"]
    multi = pd.concat([single, extra.loc[new_run & new_sector]], ignore_index=True)
    test = original["test"]
    if set(train.run_id) & (set(multi.run_id) | set(test.run_id)):
        raise ValueError("Run holdout violated")
    if set(train.sector_site_id) & (set(multi.sector_site_id) | set(test.sector_site_id)):
        raise ValueError("Sector holdout violated")
    return {"train": train, "one_site": single, "three_sites": multi, "test": test}, validation_sites, validation_runs


def run(source, artifacts, output, jobs):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics, select_threshold
    from railvivid.replay import OPERATING_RULE, SEEDS, verify_text_artifact

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    root = artifacts / "railvivid_v1"
    feature_path = root / "statistics" / "features.csv"
    features_info = read_json(feature_path.parent / "READY.json")
    ready = read_json(root / "READY.json")
    if features_info["data_fingerprint"] != ready["data_fingerprint"]:
        raise ValueError("Features do not match the prepared data")
    verify_text_artifact(feature_path, features_info["features_sha256"])
    verify_text_artifact(root / "sites.csv", ready["artifacts"]["sites.csv"])
    features = pd.read_csv(feature_path).set_index("window_id", verify_integrity=True)
    columns = [c for c in features_info["columns"] if c.startswith("Channel")]
    if len(columns) != 66:
        raise ValueError("Expected 66 RF inputs")
    sites = pd.read_csv(root / "sites.csv")
    results, checks = [], []
    for fold, split, manifest in manifests(artifacts):
        parts, extra_sites, extra_runs = separate_validation(manifest, sites)
        arrays = {name: features.loc[frame.window_id, columns].to_numpy() for name, frame in parts.items()}
        config = read_json(artifacts / "experiments" / f"fold{fold}_rf_s42" / "config.json")["model"]
        checks.append({"fold": fold, "split_fingerprint": split,
                       "extra_sites": [int(x) for x in extra_sites], "extra_runs": list(extra_runs),
                       "rows": {name: len(frame) for name, frame in parts.items()}})
        for seed in SEEDS:
            rf = RandomForestClassifier(n_estimators=config["rf_trees"], max_depth=config["rf_max_depth"],
                                        min_samples_leaf=config["rf_min_leaf"], class_weight="balanced",
                                        random_state=seed, n_jobs=jobs)
            rf.fit(arrays["train"], parts["train"].label)
            test = parts["test"].assign(probability=rf.predict_proba(arrays["test"])[:, 1])
            test_scorer = EventScorer(test, sites)
            for name in ("one_site", "three_sites"):
                val = parts[name].assign(probability=rf.predict_proba(arrays[name])[:, 1])
                cutoff = select_threshold(val, sites, OPERATING_RULE)
                val_events, _ = EventScorer(val, sites).score(cutoff)
                tested, _ = test_scorer.score(cutoff)
                ranking = classification_metrics(test.label, test.probability, cutoff)
                results.append({
                    "fold": fold, "seed": seed, "calibration": name, "threshold": cutoff,
                    "val_route_km": val_events["evaluated_distance_km"],
                    "val_site_traversals": val_events["covered_site_traversals"],
                    "val_hits": val_events["true_positive_events"],
                    "val_fa_per_km": val_events["false_alarms_per_km"],
                    "test_ap": ranking["average_precision"],
                    "test_hits": tested["true_positive_events"],
                    "test_site_traversals": tested["covered_site_traversals"],
                    "test_fa_per_km": tested["false_alarms_per_km"],
                    "test_flagged_fraction": tested["flagged_distance_fraction"],
                })
        print(f"Completed fold {fold}, added sites {extra_sites} from two disjoint runs", flush=True)
    runs = pd.DataFrame(results)
    assert len(runs) == 18 and runs.groupby(["fold", "seed"]).test_ap.nunique().eq(1).all()
    output.mkdir(parents=True)
    write_csv(output / "runs.csv", runs)
    summary = runs.groupby("calibration", as_index=False).agg(
        ap=("test_ap", "mean"), val_route_km=("val_route_km", "mean"),
        hits=("test_hits", "sum"), site_traversals=("test_site_traversals", "sum"),
        fa_per_km=("test_fa_per_km", "mean"), flagged_fraction=("test_flagged_fraction", "mean"),
    )
    write_csv(output / "summary.csv", summary)
    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL, "rule": OPERATING_RULE, "sklearn": sklearn.__version__,
        "score": "Uncalibrated RF probabilities, identical for both arms on the locked outer test cohort.",
        "reserved_calibration": "Among outer train data only, reserve two runs and two sites with the largest minimum class count per run-site stratum. Remove both runs and both sectors from all RF fitting and trim ten meters at each internal sector boundary for the train-derived rows.",
        "inputs": checks, "features_sha256": features_info["features_sha256"],
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
        "interpretation": "Same detector per pair. Additional validation sites and distance change together; previously reviewed outer test sites remain exploratory.",
    })
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.output, args.jobs)
