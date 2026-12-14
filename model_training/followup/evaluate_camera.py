"""Evaluate frozen full-frame and geometric-crop camera controls on the same folds."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from prepare_camera import digest, manifests


VARIANTS = ("full", "lower_track_crop")
RF_WEIGHTS = (1.0, 0.75, 0.50, 0.25, 0.0)


def shifted_indices(frame):
    mapping = np.arange(len(frame))
    for _, run in frame.sort_values(["chainage_m", "window_id"]).groupby("run_id"):
        indices = run.index.to_numpy()
        if len(indices) < 2:
            raise ValueError("The control requires at least two observations per run")
        mapping[indices] = np.roll(indices, len(indices) // 2)
    return mapping


def run(source, artifacts, camera, output):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import read_json, write_csv, write_json
    from railvivid.consensus_replay import _load_cohort
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics, fit_temperature, select_threshold
    from railvivid.replay import OPERATING_RULE, SEEDS, verify_text_artifact

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    prep = read_json(camera / "prepare_protocol.json")
    for name, expected in prep["sha256"].items():
        if digest(camera / name) != expected:
            raise ValueError(f"Camera input checksum differs for {name}")
    source_sites = artifacts / "railvivid_v1" / "sites.csv"
    verify_text_artifact(source_sites, read_json(source_sites.parent / "READY.json")["artifacts"]["sites.csv"])
    sites = pd.read_csv(source_sites, float_precision="round_trip")
    assignments = pd.read_csv(camera / "frame_assignments.csv")
    with np.load(camera / "embeddings.npz") as model_data:
        embedding_index = pd.Index(model_data["frame_ids"])
        matrices = {variant: model_data[variant] for variant in VARIANTS}
    rows, inputs, diagnostics = [], [], []
    cohort_refs = {}
    for fold, split, manifest in manifests(artifacts):
        assignment = assignments.loc[assignments.fold.eq(fold)].set_index("window_id", verify_integrity=True)
        if set(assignment.split_fingerprint) != {split} or set(assignment.index) != set(manifest.window_id):
            raise ValueError("Camera assignment no longer matches the published split")
        manifest = manifest.join(assignment[["frame_id", "offset_m"]], on="window_id")
        parts = {name: frame.sort_values("window_id").reset_index(drop=True)
                 for name, frame in manifest.groupby("partition")}
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if set(parts[first].frame_id) & set(parts[second].frame_id):
                raise ValueError("Frame IDs overlap across partitions")
        part_index = {part: embedding_index.get_indexer(frame.frame_id) for part, frame in parts.items()}
        if any((index < 0).any() for index in part_index.values()):
            raise ValueError("Incomplete camera embeddings")
        train = parts["train"]
        val = parts["validation"]
        test = parts["test"]
        train_known, val_known = train.label.isin([0, 1]), val.label.isin([0, 1])
        mapping = shifted_indices(test)
        shift_m = abs(test.chainage_m.to_numpy() - test.chainage_m.to_numpy()[mapping])
        diagnostics.append({"fold": fold, "test_rows": len(test), "unique_test_frames": int(test.frame_id.nunique()),
                            "median_abs_camera_offset_m": float(test.offset_m.abs().median()),
                            "median_shuffle_displacement_m": float(np.median(shift_m))})
        score = {}
        for variant, matrix in matrices.items():
            x = {part: matrix[index] for part, index in part_index.items()}
            head = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=2500))
            with threadpool_limits(limits=4):
                head.fit(x["train"][train_known], train.loc[train_known, "label"])
                if head[-1].n_iter_[0] == head[-1].max_iter:
                    raise RuntimeError(f"Camera model did not converge in fold {fold}")
                val_logits = head.decision_function(x["validation"])
                start = perf_counter()
                test_logits = head.decision_function(x["test"])
                elapsed = perf_counter() - start
            temperature = fit_temperature(val.loc[val_known, "label"].to_numpy(), val_logits[val_known])
            v, t = expit(val_logits / temperature), expit(test_logits / temperature)
            score[variant] = (v, t, t[mapping])
            diagnostics.append({"fold": fold, "camera": variant, "temperature": temperature,
                                "test_head_batch_s": elapsed, "head_iterations": int(head[-1].n_iter_[0])})
        for seed in SEEDS:
            original, input_identity = _load_cohort(artifacts, "rf", fold, seed, cohort_refs)
            inputs.append(input_identity)
            if any(not original[key].window_id.equals(parts[key].window_id) for key in ("validation", "test")):
                raise ValueError("RF and camera windows must use identical order")
            rf_val, rf_test = (original[key].probability.to_numpy() for key in ("validation", "test"))
            comparison = [("rf", 1.0, rf_val, rf_test, None)]
            for variant, (v, t, shifted) in score.items():
                weight = max(RF_WEIGHTS, key=lambda w: average_precision_score(
                    val.label[val_known], (w * rf_val + (1 - w) * v)[val_known]))
                for name, w in (("camera", 0.0), ("fusion_equal", 0.5), ("fusion_selected", weight)):
                    comparison.append((f"{variant}_{name}", w, w * rf_val + (1 - w) * v,
                                       w * rf_test + (1 - w) * t, w * rf_test + (1 - w) * shifted))
            for name, weight, v, t, shifted in comparison:
                threshold = select_threshold(val.assign(probability=v), sites, OPERATING_RULE)
                cases = [("clean", t)]
                if shifted is not None:
                    cases.append(("reassigned", shifted))
                for case, p in cases:
                    window = classification_metrics(test.label, p, threshold)
                    events, _ = EventScorer(test.assign(probability=p), sites).score(threshold)
                    rows.append(dict(fold=fold, seed=seed, model=name, mode=case, rf_weight=weight,
                                     threshold=threshold, ap=window["average_precision"], brier=window["brier"],
                                     auc=window["roc_auc"], recall=events["event_recall"],
                                     hits=events["true_positive_events"], fa_per_km=events["false_alarms_per_km"],
                                     flagged_fraction=events["flagged_distance_fraction"]))
        print(f"Fold {fold} complete", flush=True)
    result = pd.DataFrame(rows)
    if len(result) != 117:
        raise ValueError("Incomplete matched camera evaluation")
    output.mkdir(parents=True)
    write_csv(output / "per_fit.csv", result)
    summary = result.groupby(["model", "mode"], as_index=False)[
        ["rf_weight", "ap", "brier", "auc", "recall", "hits", "fa_per_km", "flagged_fraction"]].mean()
    write_csv(output / "summary.csv", summary)
    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL, "validation": OPERATING_RULE, "rf_weights": RF_WEIGHTS,
        "selection": "Validation AP with ties favoring RF. Calibration and cutoff frozen during test reassignment.",
        "camera": prep, "inputs": inputs, "diagnostics": diagnostics,
    })
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.camera, args.output)
