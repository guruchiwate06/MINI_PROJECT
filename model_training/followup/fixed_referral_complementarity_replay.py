"""Evaluate fixed three-location referrals for standalones and RF pairs across 1-3 passes at 5 m and 10 m."""

from argparse import ArgumentParser
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from rf_complementarity_replay import PARTNERS, RF_WEIGHTS, _load_verified_predictions


def _site_stratum(site_type: str) -> str:
    if site_type == "Joints":
        return "Joints"
    if site_type in ("Divergence", "Convergence"):
        return "Turnouts"
    raise ValueError(f"Unexpected site type: {site_type}")


def run(source: Path, artifacts: Path, weight_table: Path, output: Path):
    sys.path.insert(0, str(source.resolve()))
    from railvivid.common import file_hash, read_json, write_csv, write_json
    from railvivid.events import EVENT_PROTOCOL, EventScorer
    from railvivid.metrics import classification_metrics
    from railvivid.repeated import segment_table
    from railvivid.replay import (
        COHORT_COLUMNS,
        FOLDS,
        SEEDS,
        WINDOW_METRICS,
        assert_same_observations,
        read_predictions,
        verify_text_artifact,
    )
    from railvivid.spatial_consensus import REFERRAL_EXCLUSION_M, fixed_referrals, score_passes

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
    sites["stratum"] = sites["type"].map(_site_stratum)
    site_meta = sites.set_index("id")[["type", "stratum"]]

    prior_weights = pd.read_csv(weight_table).set_index(["fold", "seed", "partner"])

    refs, inputs = {}, []
    subset_rows, site_rows = [], []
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

            arms_spec = [("rf", "rf_standalone", 1.0, p_rf_test)]
            for partner in PARTNERS:
                p_val_df, p_test_df, p_prov = _load_verified_predictions(
                    artifacts, partner, fold, seed, refs, helpers
                )
                inputs.append(p_prov)
                assert_same_observations(val_meta, p_val_df, f"rf vs {partner} val f{fold} s{seed}")
                assert_same_observations(test_meta, p_test_df, f"rf vs {partner} test f{fold} s{seed}")
                p_val = p_val_df["probability"].to_numpy(dtype=float)
                p_test = p_test_df["probability"].to_numpy(dtype=float)

                # Recompute validation-only AP weight with ties favoring RF and assert match to saved weight_selection.csv
                best_w, best_val_ap = None, -1.0
                for w in RF_WEIGHTS:
                    ap_w = float(average_precision_score(y_val[val_known], (w * p_rf_val + (1.0 - w) * p_val)[val_known]))
                    if best_w is None or ap_w > best_val_ap:
                        best_val_ap = ap_w
                        best_w = float(w)
                recorded_w = float(prior_weights.loc[(fold, seed, partner), "selected_rf_weight"])
                if not np.isclose(best_w, recorded_w, rtol=0.0, atol=1e-12):
                    raise ValueError(f"Validation weight mismatch on f{fold} s{seed} {partner}: {best_w} != {recorded_w}")

                arms_spec.append((partner, "standalone", 0.0, p_test))
                arms_spec.append((partner, "fusion_50_50", 0.50, 0.50 * p_rf_test + 0.50 * p_test))
                arms_spec.append((partner, "fusion_val_selected", best_w, best_w * p_rf_test + (1.0 - best_w) * p_test))

            for partner, arm_name, w, blended_prob in arms_spec:
                seg_df = segment_table(test_meta.assign(probability=blended_prob), sites, 5.0, 6.0, 18.0)
                pass_ids = sorted(seg_df.run_id.unique())
                if len(pass_ids) != 3:
                    raise ValueError(f"Expected 3 held-out passes on fold {fold}")
                for count in (1, 2, 3):
                    for subset in combinations(pass_ids, count):
                        scores = score_passes(seg_df, subset, "mean")
                        known = scores.label.isin([0, 1])
                        seg_ap = float(average_precision_score(scores.loc[known, "label"], scores.loc[known, "probability"]))
                        referrals = fixed_referrals(scores, 3)
                        for tolerance in (5.0, 10.0):
                            metrics, locations = EventScorer(referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                            hits = int(metrics["true_positive_events"])
                            if hits + int(metrics["false_positive_events"]) != 3:
                                raise ValueError("Common route failed to accommodate 3 referrals")
                            if int(metrics["covered_site_traversals"]) != 3:
                                raise ValueError("Common route lost a covered held-out site")
                            cov = locations.loc[locations.site_id.notna()].copy()
                            cov["site_id"] = cov["site_id"].astype(int)
                            cov["site_type"] = cov["site_id"].map(site_meta["type"])
                            cov["stratum"] = cov["site_id"].map(site_meta["stratum"])
                            cov["matched"] = cov["status"].eq("true_positive").astype(int)
                            joint_hits = int(cov.loc[cov["stratum"].eq("Joints"), "matched"].sum())
                            turnout_hits = int(cov.loc[cov["stratum"].eq("Turnouts"), "matched"].sum())
                            subset_key = "|".join(subset)
                            subset_rows.append({
                                "fold": fold,
                                "seed": seed,
                                "partner": partner,
                                "arm": arm_name,
                                "rf_weight": w,
                                "passes": count,
                                "test_runs": subset_key,
                                "tolerance_m": tolerance,
                                "segment_ap": seg_ap,
                                "matches": hits,
                                "joint_matches": joint_hits,
                                "turnout_matches": turnout_hits,
                                "route_km": float(metrics["evaluated_distance_km"]),
                            })
                            for r in cov.itertuples(index=False):
                                site_rows.append({
                                    "fold": fold,
                                    "seed": seed,
                                    "partner": partner,
                                    "arm": arm_name,
                                    "rf_weight": w,
                                    "passes": count,
                                    "test_runs": subset_key,
                                    "tolerance_m": tolerance,
                                    "site_id": int(r.site_id),
                                    "site_type": r.site_type,
                                    "stratum": r.stratum,
                                    "matched": int(r.matched),
                                })

    if len(inputs) != 81:
        raise ValueError(f"Expected 81 verified snapshot inputs, got {len(inputs)}")
    subsets = pd.DataFrame(subset_rows)
    if not subsets.groupby("fold").route_km.nunique().eq(1).all():
        raise ValueError("Route coverage differs across methods or pass counts")

    # Equal per-fit weighting (first average subsets inside each (fold, seed, partner, arm, passes, tolerance_m))
    fit_keys = ["fold", "seed", "partner", "arm", "rf_weight", "passes", "tolerance_m"]
    per_fit = subsets.groupby(fit_keys, as_index=False)[
        ["segment_ap", "matches", "joint_matches", "turnout_matches", "route_km"]
    ].mean()

    rf_fit = per_fit.loc[per_fit["arm"].eq("rf_standalone"), [
        "fold", "seed", "passes", "tolerance_m", "segment_ap", "matches", "joint_matches", "turnout_matches"
    ]].rename(columns={
        "segment_ap": "rf_segment_ap",
        "matches": "rf_matches",
        "joint_matches": "rf_joint_matches",
        "turnout_matches": "rf_turnout_matches",
    })
    per_fit = per_fit.merge(rf_fit, on=["fold", "seed", "passes", "tolerance_m"], validate="many_to_one")
    per_fit["delta_matches_vs_rf"] = per_fit["matches"] - per_fit["rf_matches"]
    per_fit["delta_joint_matches_vs_rf"] = per_fit["joint_matches"] - per_fit["rf_joint_matches"]
    per_fit["delta_turnout_matches_vs_rf"] = per_fit["turnout_matches"] - per_fit["rf_turnout_matches"]
    per_fit["delta_segment_ap_vs_rf"] = per_fit["segment_ap"] - per_fit["rf_segment_ap"]

    summary_cols = [
        "rf_weight", "segment_ap", "matches", "joint_matches", "turnout_matches",
        "delta_matches_vs_rf", "delta_joint_matches_vs_rf", "delta_turnout_matches_vs_rf", "delta_segment_ap_vs_rf",
    ]
    summary = (
        per_fit.groupby(["partner", "arm", "passes", "tolerance_m"], as_index=False)
        .agg(
            n_fits=("matches", "size"),
            **{f"{c}_mean": (c, "mean") for c in summary_cols},
            matches_std=("matches", "std"),
            delta_matches_vs_rf_std=("delta_matches_vs_rf", "std"),
            fits_beating_rf_matches=("delta_matches_vs_rf", lambda s: int((s > 1e-12).sum())),
            fits_trailing_rf_matches=("delta_matches_vs_rf", lambda s: int((s < -1e-12).sum())),
        )
    )

    # Stratum-level per-fit recovery rates (no inflation of physical sites)
    site_df = pd.DataFrame(site_rows)
    by_fold_seed_stratum = (
        site_df.groupby(["fold", "seed", "stratum", "partner", "arm", "passes", "tolerance_m"], as_index=False)
        .agg(
            physical_sites_in_fold=("site_id", "nunique"),
            total_subsets=("test_runs", "nunique"),
            site_subset_traversals=("matched", "size"),
            matched_count=("matched", "sum"),
            per_fit_site_recovery_rate=("matched", "mean"),
        )
    )
    by_fold_seed_stratum["mean_matches_per_subset"] = (
        by_fold_seed_stratum["matched_count"] / by_fold_seed_stratum["total_subsets"]
    )
    site_counts = site_df.groupby("stratum").agg(
        n_physical_sites=("site_id", "nunique"),
        folds_represented=("fold", lambda s: ",".join(map(str, sorted(s.unique())))),
    )
    stratum_summary = (
        by_fold_seed_stratum.groupby(["stratum", "partner", "arm", "passes", "tolerance_m"], as_index=False)
        .agg(
            n_fits=("per_fit_site_recovery_rate", "size"),
            site_subset_traversals=("site_subset_traversals", "sum"),
            matched_count=("matched_count", "sum"),
            mean_per_fit_site_recovery_rate=("per_fit_site_recovery_rate", "mean"),
            mean_matches_per_fit_subset=("mean_matches_per_subset", "mean"),
        )
    )
    stratum_summary["n_physical_sites"] = stratum_summary["stratum"].map(site_counts["n_physical_sites"])
    stratum_summary["folds_represented"] = stratum_summary["stratum"].map(site_counts["folds_represented"])

    by_site = (
        site_df.groupby(["fold", "seed", "site_id", "site_type", "stratum", "partner", "arm", "passes", "tolerance_m"], as_index=False)
        .agg(matched_subsets=("matched", "sum"), subset_traversals=("matched", "size"), fit_match_rate=("matched", "mean"))
        .groupby(["fold", "site_id", "site_type", "stratum", "partner", "arm", "passes", "tolerance_m"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            matched_count=("matched_subsets", "sum"),
            subset_traversals=("subset_traversals", "sum"),
            mean_per_fit_match_rate=("fit_match_rate", "mean"),
        )
    )

    # Build compact wide table across (1p 5m [main], 1p 10m, 2p 5m, 2p 10m, 3p 5m, 3p 10m) per (partner, arm)
    turn_rate = stratum_summary.loc[stratum_summary["stratum"].eq("Turnouts"), [
        "partner", "arm", "passes", "tolerance_m", "mean_per_fit_site_recovery_rate", "matched_count"
    ]].rename(columns={"mean_per_fit_site_recovery_rate": "turnout_rate", "matched_count": "turnout_hits_raw"})
    joint_rate = stratum_summary.loc[stratum_summary["stratum"].eq("Joints"), [
        "partner", "arm", "passes", "tolerance_m", "mean_per_fit_site_recovery_rate", "matched_count"
    ]].rename(columns={"mean_per_fit_site_recovery_rate": "joint_rate", "matched_count": "joint_hits_raw"})
    merged_compact = summary.merge(turn_rate, on=["partner", "arm", "passes", "tolerance_m"]).merge(
        joint_rate, on=["partner", "arm", "passes", "tolerance_m"]
    )
    compact_rows = []
    for (partner, arm), grp in merged_compact.groupby(["partner", "arm"]):
        rec = {"partner": partner, "arm": arm, "rf_weight_mean": float(grp["rf_weight_mean"].iloc[0])}
        for p, tol, tag in (
            (1, 5.0, "p1_5m_main"),
            (1, 10.0, "p1_10m"),
            (2, 5.0, "p2_5m"),
            (2, 10.0, "p2_10m"),
            (3, 5.0, "p3_5m"),
            (3, 10.0, "p3_10m_coarse"),
        ):
            r = grp.loc[grp["passes"].eq(p) & grp["tolerance_m"].eq(tol)].iloc[0]
            rec[f"{tag}_matches"] = float(r["matches_mean"])
            rec[f"{tag}_delta_vs_rf"] = float(r["delta_matches_vs_rf_mean"])
            rec[f"{tag}_joints"] = float(r["joint_matches_mean"])
            rec[f"{tag}_turnouts"] = float(r["turnout_matches_mean"])
            rec[f"{tag}_turnout_hits_raw"] = int(r["turnout_hits_raw"])
            rec[f"{tag}_joint_hits_raw"] = int(r["joint_hits_raw"])
            rec[f"{tag}_seg_ap"] = float(r["segment_ap_mean"])
        compact_rows.append(rec)
    compact = pd.DataFrame(compact_rows).sort_values(["p1_5m_main_matches", "p3_10m_coarse_matches"], ascending=[False, False])

    output.mkdir(parents=True)
    for name, table in (
        ("compact_endpoints", compact),
        ("summary", summary),
        ("stratum_summary", stratum_summary),
        ("by_site", by_site),
        ("per_fit", per_fit),
    ):
        write_csv(output / f"{name}.csv", table)

    write_json(output / "protocol.json", {
        "scorer": EVENT_PROTOCOL,
        "budget_referrals": 3,
        "referral_exclusion_m": REFERRAL_EXCLUSION_M,
        "route_segment_m": 5.0,
        "passes": [1, 2, 3],
        "tolerances_m": [5.0, 10.0],
        "main_setting": "1 pass at 5 m tolerance",
        "coarse_comparison": "3 passes at 10 m tolerance",
        "weighting": "Equal per-fit weighting across all 9 (fold, seed) fits for route totals and Joints; equal across the 3 Fold-2 fits for Turnouts.",
        "weight_source_sha256": file_hash(weight_table),
        "sites_sha256": file_hash(sites_path),
        "verified_snapshot_count": len(inputs),
        "prediction_inputs": inputs,
        "output_sha256": {p.name: file_hash(p) for p in sorted(output.glob("*.csv"))},
    })
    print(f"Verified {len(inputs)} snapshots; evaluated {len(per_fit)} fit x pass x tolerance rows into {output}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scorer, args.artifacts, args.weights, args.output)