"""Score-only RF complementarity analysis across frozen detectors and all 45 TRACK-OT++ snapshots."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


PARTNERS = (
    "cnn",
    "tcn",
    "ssl_tcn",
    "track_ot_multifold",
    "track_ot_vibration",
    "track_ot_generic_ot",
    "track_ot_no_drift",
    "track_ot_no_cross_run",
)
RF_WEIGHTS = (1.0, 0.75, 0.50, 0.25, 0.0)


def _resolve_run_path(artifacts: Path, model: str, fold: int, seed: int) -> Path:
    if model in ("rf", "cnn", "tcn", "ssl_tcn"):
        return artifacts / "experiments" / f"fold{fold}_{model}_s{seed}"
    if model == "track_ot_multifold":
        return artifacts / "track_ot_multifold" / f"track_ot_pp_fold{fold}_full_s{seed}"
    if model.startswith("track_ot_"):
        variant = model.replace("track_ot_", "", 1)
        if fold == 1 and seed == 42:
            return artifacts / "track_ot" / f"track_ot_pp_fold1_{variant}_s42"
        return artifacts / "track_ot_ablations_multifold" / f"track_ot_pp_fold{fold}_{variant}_s{seed}"
    raise ValueError(f"Unknown model identifier: {model}")


def _load_verified_predictions(artifacts: Path, model: str, fold: int, seed: int, refs: dict, helpers):
    read_json, file_hash = helpers["read_json"], helpers["file_hash"]
    verify_text_artifact = helpers["verify_text_artifact"]
    read_predictions = helpers["read_predictions"]
    assert_same_observations = helpers["assert_same_observations"]
    classification_metrics = helpers["classification_metrics"]
    COHORT_COLUMNS = helpers["COHORT_COLUMNS"]
    WINDOW_METRICS = helpers["WINDOW_METRICS"]

    prepared = artifacts / "railvivid_v1"
    src = _resolve_run_path(artifacts, model, fold, seed)
    ev = src / "evaluations" / "test_clean"
    ready = read_json(ev / "READY.json")["artifacts"]
    for name in ("predictions.csv", "provenance.json", "metrics.json"):
        verify_text_artifact(ev / name, ready[name])
    prov = read_json(ev / "provenance.json")
    sf, cf = prov["split_fingerprint"], prov["cohort_fingerprint"]
    if fold not in refs:
        mf_dir = prepared / "splits" / sf[:20]
        mf_path = mf_dir / "manifest.csv"
        verify_text_artifact(mf_path, read_json(mf_dir / "READY.json")["manifest_sha256"])
        mf = pd.read_csv(mf_path).sort_values("window_id")
        refs[fold] = (sf, cf, mf, file_hash(mf_path))
    esf, ecf, mf, mf_sha = refs[fold]
    if (sf, cf) != (esf, ecf):
        raise ValueError(f"Split/cohort mismatch on fold {fold}: {src}")

    val_file = src / "validation_predictions.csv"
    val = read_predictions(val_file, "validation")
    test = read_predictions(ev / "predictions.csv", "test")
    for part_name, frame in (("validation", val), ("test", test)):
        exp = mf.loc[mf.partition.eq(part_name), COHORT_COLUMNS].reset_index(drop=True)
        assert_same_observations(exp, frame, f"{model} fold {fold} seed {seed} {part_name}")
    if set(val.run_id) & set(test.run_id):
        raise ValueError(f"Validation/test traversal overlap: {src}")

    orig_m = read_json(ev / "metrics.json")
    chk = classification_metrics(test.label, test.probability, orig_m["threshold"])
    if any(abs(chk[k] - orig_m[k]) > 1e-12 for k in WINDOW_METRICS):
        raise ValueError(f"Published metrics mismatch: {src}")

    prov_record = {
        "path": src.relative_to(artifacts).as_posix(),
        "fold": fold,
        "model": model,
        "seed": seed,
        "split_fingerprint": sf,
        "cohort_fingerprint": cf,
        "manifest_sha256": mf_sha,
        "validation_sha256": file_hash(val_file),
        "test_published_sha256": ready["predictions.csv"],
        "metrics_published_sha256": ready["metrics.json"],
    }
    return val, test, prov_record


def run(source: Path, artifacts: Path, output: Path):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics, select_threshold
    from railvivid.replay import (
        COHORT_COLUMNS,
        FOLDS,
        OPERATING_RULE,
        SEEDS,
        WINDOW_METRICS,
        assert_same_observations,
        read_predictions,
        verify_text_artifact,
    )

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    helpers = dict(
        read_json=read_json,
        file_hash=file_hash,
        verify_text_artifact=verify_text_artifact,
        read_predictions=read_predictions,
        assert_same_observations=assert_same_observations,
        classification_metrics=classification_metrics,
        COHORT_COLUMNS=COHORT_COLUMNS,
        WINDOW_METRICS=WINDOW_METRICS,
    )

    sites_path = artifacts / "railvivid_v1" / "sites.csv"
    verify_text_artifact(sites_path, read_json(sites_path.parent / "READY.json")["artifacts"]["sites.csv"])
    sites = pd.read_csv(sites_path)

    refs, inputs = {}, []
    fit_rows, grid_rows = [], []
    for fold in FOLDS:
        for seed in SEEDS:
            rf_val, rf_test, rf_prov = _load_verified_predictions(artifacts, "rf", fold, seed, refs, helpers)
            inputs.append(rf_prov)
            val_meta = rf_val[COHORT_COLUMNS].copy()
            test_meta = rf_test[COHORT_COLUMNS].copy()
            y_val = val_meta["label"].to_numpy()
            val_known = val_meta["label"].isin([0, 1]).to_numpy()
            p_rf_val = rf_val["probability"].to_numpy(dtype=float)
            p_rf_test = rf_test["probability"].to_numpy(dtype=float)

            # Evaluate RF standalone baseline once per fit
            thr_rf = select_threshold(val_meta.assign(probability=p_rf_val), sites, OPERATING_RULE)
            m_rf_val = classification_metrics(y_val, p_rf_val, thr_rf)
            m_rf_test = classification_metrics(test_meta["label"], p_rf_test, thr_rf)
            e_rf_val, _ = EventScorer(val_meta.assign(probability=p_rf_val), sites).score(thr_rf)
            e_rf_test, _ = EventScorer(test_meta.assign(probability=p_rf_test), sites).score(thr_rf)

            fit_rows.append({
                "fold": fold,
                "seed": seed,
                "partner": "rf",
                "arm": "rf_standalone",
                "rf_weight": 1.0,
                "val_ap": m_rf_val["average_precision"],
                "threshold": thr_rf,
                "val_hits": e_rf_val["true_positive_events"],
                "val_fa_per_km": e_rf_val["false_alarms_per_km"],
                "test_ap": m_rf_test["average_precision"],
                "test_roc_auc": m_rf_test["roc_auc"],
                "test_brier": m_rf_test["brier"],
                "test_hits": e_rf_test["true_positive_events"],
                "test_false_alerts": e_rf_test["false_positive_events"],
                "test_recall": e_rf_test["event_recall"],
                "test_fa_per_km": e_rf_test["false_alarms_per_km"],
                "test_flagged_fraction": e_rf_test["flagged_distance_fraction"],
                "evaluated_distance_km": e_rf_test["evaluated_distance_km"],
                "delta_ap_vs_rf": 0.0,
                "delta_roc_auc_vs_rf": 0.0,
                "delta_brier_vs_rf": 0.0,
                "delta_hits_vs_rf": 0.0,
                "delta_fa_per_km_vs_rf": 0.0,
                "delta_ap_vs_partner": 0.0,
                "delta_hits_vs_partner": 0.0,
            })

            for partner in PARTNERS:
                p_val_df, p_test_df, p_prov = _load_verified_predictions(
                    artifacts, partner, fold, seed, refs, helpers
                )
                inputs.append(p_prov)
                assert_same_observations(val_meta, p_val_df, f"rf vs {partner} val f{fold} s{seed}")
                assert_same_observations(test_meta, p_test_df, f"rf vs {partner} test f{fold} s{seed}")
                p_val = p_val_df["probability"].to_numpy(dtype=float)
                p_test = p_test_df["probability"].to_numpy(dtype=float)

                # Validation AP grid with ties favoring larger RF weight
                grid_aps = {}
                best_w, best_val_ap = None, -1.0
                for w in RF_WEIGHTS:
                    blend_val = w * p_rf_val + (1.0 - w) * p_val
                    ap_w = float(average_precision_score(y_val[val_known], blend_val[val_known]))
                    grid_aps[f"val_ap_w_{w:.2f}"] = ap_w
                    if best_w is None or ap_w > best_val_ap:
                        best_val_ap = ap_w
                        best_w = w

                # Standalone first so fusion can also compute paired delta vs standalone partner
                arms = [
                    ("standalone", 0.0),
                    ("fusion_50_50", 0.50),
                    ("fusion_val_selected", float(best_w)),
                ]
                standalone_test_ap = None
                standalone_test_hits = None
                for arm_name, w in arms:
                    blend_v = w * p_rf_val + (1.0 - w) * p_val
                    blend_t = w * p_rf_test + (1.0 - w) * p_test
                    thr = select_threshold(val_meta.assign(probability=blend_v), sites, OPERATING_RULE)
                    mv = classification_metrics(y_val, blend_v, thr)
                    mt = classification_metrics(test_meta["label"], blend_t, thr)
                    ev, _ = EventScorer(test_meta.assign(probability=blend_t), sites).score(thr)
                    ev_val, _ = EventScorer(val_meta.assign(probability=blend_v), sites).score(thr)

                    if arm_name == "standalone":
                        standalone_test_ap = mt["average_precision"]
                        standalone_test_hits = ev["true_positive_events"]

                    fit_rows.append({
                        "fold": fold,
                        "seed": seed,
                        "partner": partner,
                        "arm": arm_name,
                        "rf_weight": w,
                        "val_ap": mv["average_precision"],
                        "threshold": thr,
                        "val_hits": ev_val["true_positive_events"],
                        "val_fa_per_km": ev_val["false_alarms_per_km"],
                        "test_ap": mt["average_precision"],
                        "test_roc_auc": mt["roc_auc"],
                        "test_brier": mt["brier"],
                        "test_hits": ev["true_positive_events"],
                        "test_false_alerts": ev["false_positive_events"],
                        "test_recall": ev["event_recall"],
                        "test_fa_per_km": ev["false_alarms_per_km"],
                        "test_flagged_fraction": ev["flagged_distance_fraction"],
                        "evaluated_distance_km": ev["evaluated_distance_km"],
                        "delta_ap_vs_rf": mt["average_precision"] - m_rf_test["average_precision"],
                        "delta_roc_auc_vs_rf": mt["roc_auc"] - m_rf_test["roc_auc"],
                        "delta_brier_vs_rf": mt["brier"] - m_rf_test["brier"],
                        "delta_hits_vs_rf": ev["true_positive_events"] - e_rf_test["true_positive_events"],
                        "delta_fa_per_km_vs_rf": ev["false_alarms_per_km"] - e_rf_test["false_alarms_per_km"],
                        "delta_ap_vs_partner": mt["average_precision"] - standalone_test_ap,
                        "delta_hits_vs_partner": ev["true_positive_events"] - standalone_test_hits,
                    })

                    if arm_name == "fusion_val_selected":
                        grid_rows.append({
                            "fold": fold,
                            "seed": seed,
                            "partner": partner,
                            **grid_aps,
                            "selected_rf_weight": float(best_w),
                            "selected_val_ap": best_val_ap,
                            "selected_test_ap": mt["average_precision"],
                            "delta_ap_vs_rf": mt["average_precision"] - m_rf_test["average_precision"],
                            "selected_test_hits": ev["true_positive_events"],
                            "selected_test_fa_per_km": ev["false_alarms_per_km"],
                        })

    per_fit = pd.DataFrame(fit_rows)
    weight_sel = pd.DataFrame(grid_rows)
    if len(inputs) != 81:
        raise ValueError(f"Expected 81 verified snapshot inputs, got {len(inputs)}")
    if len(per_fit) != 9 * (1 + len(PARTNERS) * 3):
        raise ValueError("Unexpected per-fit row count")

    metric_cols = [
        "rf_weight", "val_ap", "test_ap", "test_roc_auc", "test_brier",
        "test_hits", "test_false_alerts", "test_recall", "test_fa_per_km", "test_flagged_fraction",
        "delta_ap_vs_rf", "delta_roc_auc_vs_rf", "delta_brier_vs_rf",
        "delta_hits_vs_rf", "delta_fa_per_km_vs_rf", "delta_ap_vs_partner", "delta_hits_vs_partner",
    ]
    summary = (
        per_fit.groupby(["partner", "arm"], as_index=False)
        .agg(
            n_fits=("test_ap", "size"),
            **{f"{c}_mean": (c, "mean") for c in metric_cols},
            **{f"{c}_std": (c, "std") for c in ("test_ap", "delta_ap_vs_rf", "test_hits", "test_fa_per_km")},
            ap_gain_positive_fits=("delta_ap_vs_rf", lambda s: int((s > 0).sum())),
            hits_gain_positive_fits=("delta_hits_vs_rf", lambda s: int((s > 0).sum())),
        )
    )
    per_fold_summary = (
        per_fit.groupby(["fold", "partner", "arm"], as_index=False)[metric_cols].mean()
    )

    output.mkdir(parents=True)
    for name, table in (
        ("per_fit", per_fit),
        ("summary", summary),
        ("per_fold_summary", per_fold_summary),
        ("weight_selection", weight_sel),
    ):
        write_csv(output / f"{name}.csv", table)

    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL,
        "operating_rule": OPERATING_RULE,
        "partners": list(PARTNERS),
        "rf_weight_grid": list(RF_WEIGHTS),
        "weight_selection_rule": "Maximize validation-only window AP (known binary labels); strict '>' over descending grid [1.0, 0.75, 0.50, 0.25, 0.0] so ties favor RF.",
        "calibration_policy": "Validation-only threshold selection (false_alarm_budget <= 1.0 FA/km at 10 m tolerance, 5 m merge gap).",
        "sites_sha256": file_hash(sites_path),
        "verified_snapshot_count": len(inputs),
        "prediction_inputs": inputs,
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
    })
    print(f"Verified {len(inputs)} snapshots across 9 fits; wrote complementarity tables to {output}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.output)