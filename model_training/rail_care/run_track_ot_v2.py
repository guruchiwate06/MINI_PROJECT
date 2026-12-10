"""Develop on pinned train/validation partitions, then replay the frozen V2 ladder."""

from argparse import ArgumentParser
from itertools import combinations, product
import os
from pathlib import Path
from time import perf_counter

from scipy.stats import spearmanr

from referral_selection import exact_additive, greedy
from run_fusion import (
    FOLLOWUP, FULL, EventScorer, adaptive_scores, classification_metrics, file_hash,
    np, pd, quality_from_predictions, read_json, replay, score_passes, segment_table,
    validation_weight, write_csv, write_json,
)
from run_physics_baselines import physical_scores
from run_spatial_benchmark import load_fit, process_scores
from v2_models import fit_stack, fit_tcn, inner_partitions, make_rf, predict_tcn, waves

CONFIG = Path(__file__).with_name("track_ot_v2.json")
ARCHIVE = FOLLOWUP / "fixed_referral_complementarity_evidence" / "protocol.json"
OBJECTIVES = ("single_scale", "bce", "site_bce", "background_rank", "local_rank")
SPATIAL = ("mean", "local_mean", "moving_average", "parallel", "smooth_then_local", "local_then_smooth",
           "contrast_only", "multiscale", "prominence")
SELECTORS = {"greedy": greedy, "exact": exact_additive}
BASELINE = "archive_blend_local_mean"
ARCHIVE_HITS = {"archive_rf": 28, "archive_blend": 36, BASELINE: 42,
                "archive_blend_moving_average": 41, "archive_full": 10, "archive_rail_care": 28}


def spatial_scores(segments, subset, method):
    if method in ("mean", "local_mean"):
        return score_passes(segments, subset, method)
    raw = score_passes(segments, subset, "mean")
    if method in ("moving_average", "contrast_only"):
        return process_scores(raw, method)
    smooth = process_scores(raw, "moving_average")
    if method == "smooth_then_local":
        # Transform each traversal independently before the common pooling step.
        changed = []
        for run in subset:
            one = score_passes(segments, [run], "mean")
            probability = process_scores(one, "moving_average").probability.to_numpy()
            rows = segments.loc[segments.run_id.eq(run)].sort_values("segment")
            changed.append(rows.assign(probability=probability))
        return score_passes(pd.concat(changed), subset, "local_mean")
    if method == "multiscale" or method == "prominence":
        x = raw.chainage_m.to_numpy()
        p = raw.probability.to_numpy()
        start = raw.support_min_m.to_numpy()
        stop = raw.support_max_m.to_numpy()
        groups = np.r_[0, np.cumsum(start[1:] > stop[:-1] + 1e-6)]
        extra = np.empty(len(raw))
        for i, position in enumerate(x):
            distance = abs(x - position)
            neighbors = (distance <= 20) & (groups == groups[i])
            if method == "multiscale":
                extra[i] = p[neighbors].mean()
            else:
                left = neighbors & (x < position)
                right = neighbors & (x > position)
                extra[i] = max(0, p[i] - max(p[left].min(), p[right].min())) if left.any() and right.any() else 0
        middle = smooth.probability if method == "multiscale" else raw.probability
        return raw.assign(probability=0.5 * (extra + middle))
    local = score_passes(segments, subset, "local_mean")
    if method == "parallel":
        return raw.assign(probability=(local.probability + smooth.probability) / 2)
    if method == "local_then_smooth":
        return process_scores(local, "moving_average")
    raise ValueError(f"Unknown spatial treatment {method}")


def fit_rf(frame, feature_columns, seed):
    known = frame.eligible_supervised & frame.label.isin((0, 1))
    started = perf_counter()
    model = make_rf(seed).fit(frame.loc[known, feature_columns], frame.loc[known, "label"])
    return model, dict(tree_nodes=sum(tree.tree_.node_count for tree in model.estimators_),
                       train_s=perf_counter() - started, peak_gpu_bytes=0)


def waveform_treatments(train, target, sites, features, seed, cfg, device, output, identity, source):
    x = waves(source, train, cfg["channels"])
    y = waves(source, target, cfg["channels"])
    oof = np.full((len(train), 2), np.nan)
    resources = []
    for inner, (fit, pred) in enumerate(inner_partitions(train, sites)):
        rf, _ = fit_rf(train.iloc[fit], features, seed)
        fit_frame = train.iloc[fit].reset_index(drop=True)
        tcn, mean, scale, resource = fit_tcn(
            fit_frame, x[fit], sites, seed, "bce", cfg, device,
            output / f"inner_{inner}_bce.pt", {**identity, "inner": inner, "objective": "bce"},
        )
        if np.isfinite(oof[pred]).any():
            raise ValueError("Repeated OOF predictions for one window")
        oof[pred, 0] = rf.predict_proba(train.iloc[pred][features])[:, 1]
        oof[pred, 1], elapsed = predict_tcn(tcn, mean, scale, x[pred], device)
        resources.append(dict(arm=f"inner_{inner}_bce", **resource, inference_s=elapsed,
                              fitted_windows=len(fit), predicted_windows=len(pred)))
    stack, count = fit_stack(train, oof)
    scores = {}
    for objective in OBJECTIVES:
        model, mean, scale, resource = fit_tcn(train, x, sites, seed, objective, cfg, device,
                                               output / f"{objective}.pt", {**identity, "objective": objective})
        scores[objective], elapsed = predict_tcn(model, mean, scale, y, device)
        resources.append(dict(arm=objective, **resource, inference_s=elapsed))
    return scores, stack, count, resources


def metrics_row(labels, probability):
    if not set(labels) & {0, 1}:
        return dict(average_precision=None, roc_auc=None, brier=None, ece=None)
    metrics = classification_metrics(labels, probability)
    return {key: metrics[key] for key in ("average_precision", "roc_auc", "brier", "ece")}


def configure(artifacts):
    cfg = read_json(CONFIG)
    context = read_json(ARCHIVE)
    pins = {(k["fold"], k["seed"], k["model"]): k for k in context["prediction_inputs"]}
    prepared = artifacts / "railvivid_v1"
    sites_path = prepared / "sites.csv"
    replay.verify_text_artifact(sites_path, context["sites_sha256"])
    sites = pd.read_csv(sites_path)
    stats = prepared / "statistics" / "features.csv"
    ready = read_json(stats.with_name("READY.json"))
    if ready["data_fingerprint"] != read_json(prepared / "READY.json")["data_fingerprint"]:
        raise ValueError("Prepared data and physical features have different lineage")
    replay.verify_text_artifact(stats, ready["features_sha256"])
    columns = ready["columns"]
    table = pd.read_csv(stats, usecols=["window_id", *columns])
    if len(columns) != 66 or len(table) != ready["rows"] or table.window_id.duplicated().any():
        raise ValueError("Unexpected physics feature coverage")
    if not np.isfinite(table[columns]).all().all():
        raise ValueError("Nonfinite physical features")
    fingerprint_files = (CONFIG, ARCHIVE, Path(__file__), Path(__file__).with_name("v2_models.py"),
                         Path(__file__).with_name("referral_selection.py"),
                         Path(__file__).with_name("run_spatial_benchmark.py"),
                         Path(__file__).with_name("run_fusion.py"),
                         Path(__file__).with_name("run_physics_baselines.py"))
    return cfg, pins, prepared, sites, columns, table, {
        **{path.name: file_hash(path) for path in fingerprint_files}, "features": ready["features_sha256"],
        "prepared_ready": file_hash(prepared / "READY.json"),
    }


def get_inputs(artifacts, pins, prepared, table, fold, seed, part, refs):
    pin = pins[fold, seed, "rf"]
    manifest_path = prepared / "splits" / pin["split_fingerprint"][:20] / "manifest.csv"
    replay.verify_text_artifact(manifest_path, pin["manifest_sha256"])
    # No held-out prediction file is opened by development.
    manifest = pd.read_csv(manifest_path, float_precision="round_trip")
    train = manifest.loc[manifest.partition.eq("train")].sort_values("window_id").merge(
        table, on="window_id", validate="one_to_one", how="left")
    target = manifest.loc[manifest.partition.eq(part)].sort_values("window_id").merge(
        table, on="window_id", validate="one_to_one", how="left")
    if set(train.run_id) & set(target.run_id):
        raise ValueError("Outer training and evaluation share runs")
    if set(train.loc[train.label.eq(1), "site_id"]) & set(target.loc[target.label.eq(1), "site_id"]):
        raise ValueError("Outer training and evaluation share positive sites")
    predictions = {}
    for model in ("rf", "tcn", FULL):
        known = pins[fold, seed, model]
        if part == "validation":
            path = artifacts / known["path"] / "validation_predictions.csv"
            replay.verify_text_artifact(path, known["validation_sha256"])
            val = replay.read_predictions(path, "validation")
            observations = val
        else:
            val, observations = load_fit(artifacts, pins, refs, fold, seed, model)
        replay.assert_same_observations(target, observations, f"fold {fold} {part} {model}")
        predictions[model] = (val, observations)
    return train, target, predictions, pin["manifest_sha256"]


def make_arms(train, target, sites, predictions, columns, seed, cfg, device, output, identity, source):
    rf_val, rf_pred = predictions["rf"]
    tcn_val, tcn_pred = predictions["tcn"]
    _, full = predictions[FULL]
    w = validation_weight(rf_val, tcn_val)
    rf, tcn = rf_pred.probability.to_numpy(), tcn_pred.probability.to_numpy()
    blend = w * rf + (1 - w) * tcn
    arms = {"archive_rf": (rf, "mean"), "archive_tcn": (tcn, "mean"),
            "archive_fixed_blend": ((rf + tcn) / 2, "mean"),
            "archive_full": (full.probability.to_numpy(), "mean"),
            "archive_rail_care": (adaptive_scores(rf, full.probability.to_numpy(),
                                                 quality_from_predictions(full)), "mean")}
    arms.update({f"archive_blend{'_' + method if method != 'mean' else ''}": (blend, method)
                 for method in SPATIAL})
    physical, _, _ = physical_scores(train, target, columns)
    arms.update({key: (values, "mean") for key, values in physical.items()})
    rf_v2, rf_resources = fit_rf(train, columns, seed)
    started = perf_counter()
    rf_scores = rf_v2.predict_proba(target[columns])[:, 1]
    elapsed = perf_counter() - started
    arms.update({f"rf_v2_{method}": (rf_scores, method) for method in SPATIAL[:3]})
    resources = [dict(arm="rf_v2", **rf_resources, inference_s=elapsed)]
    stack_count = 0
    if source is not None:
        scores, stack, stack_count, fitted = waveform_treatments(
            train, target, sites, columns, seed, cfg, device, output, identity, source,
        )
        resources.extend(fitted)
        arms["v2_stack"] = (stack.predict_proba(np.column_stack((rf_scores, scores["bce"])))[:, 1], "mean")
        arms["v2_equal_bce"] = ((rf_scores + scores["bce"]) / 2, "mean")
        arms["v2_equal_local_rank"] = ((rf_scores + scores["local_rank"]) / 2, "mean")
        arms["v2_confidence_gate"] = (
            rf_scores + (0.25 + 0.5 * np.abs(scores["bce"] - 0.5)) * (scores["bce"] - rf_scores), "mean")
        for objective, values in scores.items():
            for method in SPATIAL[:3]:
                arms[f"v2_{objective}_{method}"] = (values, method)
        for key in ("v2_stack", "v2_equal_bce", "v2_equal_local_rank", "v2_confidence_gate"):
            arms[key + "_local"] = (arms[key][0], "local_mean")
            arms[key + "_smooth"] = (arms[key][0], "moving_average")
    return arms, resources, w, stack_count


def evaluate(fold, seed, part, target, sites, arms, cfg):
    result, matches, window_rows, stability = [], [], [], []
    common_scores = {}
    for arm, (probability, method) in arms.items():
        window_rows.append(dict(fold=fold, seed=seed, arm=arm,
                                **metrics_row(target.label, probability)))
        for grid, origin in (cfg["grids"] if part == "test" else [(5, 0)]):
            segment = segment_table(target.assign(probability=probability), sites, grid, 6.0, 18.0,
                                    origin_m=origin)
            runs = sorted(segment.run_id.unique())
            if part == "test" and len(runs) != 3:
                raise ValueError("Expected three held-out traversals")
            values = segment[["run_id", "segment", "chainage_m", "support_min_m", "support_max_m"]]
            sk = (grid, origin)
            if sk in common_scores and not common_scores[sk].equals(values):
                raise ValueError("Methods differ in observed support")
            common_scores[sk] = values
            pass_options = (1, 2, 3) if part == "test" and sk == (5, 0) else (1,)
            settings = (product(cfg["budgets"], cfg["tolerances_m"])
                        if part == "test" and sk == (5, 0) else [(3, 5)])
            settings = list(settings)
            for passes in pass_options:
                for subset in combinations(runs, passes):
                    positions = spatial_scores(segment, subset, method)
                    key = dict(fold=fold, seed=seed, arm=arm, grid_m=grid, origin_m=origin,
                               passes=passes, pass_subset="|".join(subset))
                    x = positions.chainage_m.to_numpy()
                    scores = positions.probability.to_numpy()
                    if sk == (5, 0) and passes == 1:
                        stability.append((key, scores, metrics_row(positions.label, scores)))
                    for selector, choose in SELECTORS.items():
                        for budget in sorted({b for b, _ in settings}):
                            idx = choose(x, scores, budget, 20.0)
                            referrals = positions.assign(probability=0.0)
                            referrals.loc[list(idx), "probability"] = 1.0
                            for b, tolerance in settings:
                                if b != budget:
                                    continue
                                metrics, details = EventScorer(
                                    referrals, sites, tolerance_m=tolerance).score(1.0, details=True)
                                row = dict(**key, selector=selector, budget=budget, tolerance_m=tolerance)
                                hits = int(metrics["true_positive_events"])
                                result.append(dict(**row, matches=hits, referrals=len(idx),
                                                   opportunities=int(metrics["covered_site_traversals"]),
                                                   km=metrics["evaluated_distance_km"]))
                                for detail in details.loc[details.site_id.notna()].itertuples(index=False):
                                    matches.append(dict(**row, site_id=int(detail.site_id),
                                                        matched=int(detail.status == "true_positive"),
                                                        error_m=detail.error_m))
    baseline_scores = {key["pass_subset"]: scores for key, scores, _ in stability if key["arm"] == BASELINE}
    rank_rows = []
    for key, scores, metrics in stability:
        ref = baseline_scores[key["pass_subset"]]
        correlation = spearmanr(scores, ref).statistic if np.ptp(scores) and np.ptp(ref) else np.nan
        rank_rows.append(dict(**key, **metrics, spearman_to_local_archive=correlation))
    return result, matches, window_rows, rank_rows


def primary(frame):
    return frame.loc[frame.grid_m.eq(5) & frame.origin_m.eq(0) & frame.passes.eq(1)
                     & frame.budget.eq(3) & frame.tolerance_m.eq(5)]


def paired_primary(site, reference):
    keys = ["fold", "seed", "pass_subset", "selector", "site_id"]
    primary_site = primary(site)
    comparator = primary_site.loc[primary_site.arm.eq(reference), keys + ["matched"]]
    joined = primary_site.drop(columns="error_m").merge(comparator, on=keys, validate="many_to_one",
                                                       suffixes=("", "_reference"), how="left")
    if joined.matched_reference.isna().any():
        raise ValueError("A method is missing a paired opportunity")
    joined = joined.assign(both=joined.matched * joined.matched_reference,
                           method_only=joined.matched * (1 - joined.matched_reference),
                           reference_only=(1 - joined.matched) * joined.matched_reference,
                           neither=(1 - joined.matched) * (1 - joined.matched_reference))
    return joined.groupby(["arm", "selector", "fold", "site_id"], as_index=False)[
        ["both", "method_only", "reference_only", "neither"]].sum()


def summarize(output, result, sites, window, segment, resources):
    settings = ["arm", "selector", "grid_m", "origin_m", "passes", "budget", "tolerance_m"]
    lists = result.groupby(settings, as_index=False).agg(
        lists=("matches", "size"), hits=("matches", "sum"), referrals=("referrals", "sum"),
        opportunities=("opportunities", "sum"), km=("km", "sum"),
    )
    lists = lists.assign(hits_per_list=lists.hits / lists.lists, hit_per_referral=lists.hits / lists.referrals,
                         recovery=lists.hits / lists.opportunities)
    error = sites.loc[sites.matched.eq(1)].groupby(settings, as_index=False).agg(
        localization_mae_m=("error_m", "mean"), localization_p95_m=("error_m", lambda e: e.quantile(0.95)))
    results = lists.merge(error, on=settings, how="left", validate="one_to_one")
    site_groups = sites.groupby(settings + ["fold", "site_id"], as_index=False).agg(
        opportunities=("matched", "size"), matches=("matched", "sum"))
    pair = paired_primary(sites, BASELINE)
    pair["reference"] = BASELINE
    local_smooth = paired_primary(sites, "archive_blend_moving_average")
    local_smooth["reference"] = "archive_blend_moving_average"
    pair = pd.concat([pair, local_smooth], ignore_index=True)
    for name, frame in dict(summary=results, by_site=site_groups, paired_primary=pair,
                            window_metrics=window, segment_metrics=segment, resources=resources).items():
        write_csv(output / f"{name}.csv", frame)
    return primary(results)


def run(args):
    cfg, pins, prepared, sites, columns, table, fingerprint = configure(args.artifacts)
    source = args.waveforms
    fingerprint.update(mode="waveforms" if source else "archive", device=args.device)
    if source is not None:
        lineage_path = source / "waveform_lineage.json"
        lineage = read_json(lineage_path)
        if lineage["prepared_ready_sha256"] != fingerprint["prepared_ready"]:
            raise ValueError("Acceleration lineage comes from different prepared metadata")
        for run_id, sha in lineage["acceleration_sha256"].items():
            if Path(run_id).name != run_id:
                raise ValueError("Unexpected run directory")
            if file_hash(source / "runs" / run_id / "acceleration.npy") != sha:
                raise ValueError(f"Acceleration checksum differs for {run_id}")
        fingerprint["waveform_lineage"] = file_hash(lineage_path)
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        if not torch.cuda.is_available() or "5070" not in torch.cuda.get_device_name():
            raise RuntimeError("CUDA experiment requires the designated RTX 5070")
        fingerprint["cuda_version"] = torch.version.cuda
        fingerprint["torch_version"] = str(torch.__version__)
    if args.part == "test":
        if args.development is None:
            raise ValueError("Supply the completed development output directory before test")
        freeze = read_json(args.development / "freeze.json")
        if freeze["fingerprint"] != fingerprint:
            raise ValueError("Development lock does not match this exact data, source and configuration")
        for name, digest in freeze["outputs"].items():
            replay.verify_text_artifact(args.development / name, digest)
        for fitted in freeze["runs"]:
            folder = args.checkpoints / f"fold_{fitted['fold']}_seed_{fitted['seed']}"
            for filename, digest in fitted["checkpoints"].items():
                if file_hash(folder / filename) != digest:
                    raise ValueError(f"Frozen checkpoint differs at {folder.name}/{filename}")
    args.output.mkdir(parents=True, exist_ok=False)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    records, site_records, windows, segments, resources, run_meta = [], [], [], [], [], []
    refs = {}
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        print(f"Starting {args.part} fold {fold} seed {seed}", flush=True)
        train, target, predicates, manifest_sha = get_inputs(
            args.artifacts, pins, prepared, table, fold, seed, args.part, refs)
        if source and (set(train.run_id) | set(target.run_id)) - set(lineage["acceleration_sha256"]):
            raise ValueError(f"Acceleration lineage does not cover fold {fold} {args.part}")
        folder = args.checkpoints / f"fold_{fold}_seed_{seed}"
        folder.mkdir(exist_ok=True)
        arms, fit_resources, w, stacking_rows = make_arms(
            train, target, sites, predicates, columns, seed, cfg, args.device, folder,
            dict(fingerprint=fingerprint, manifest_sha256=manifest_sha, fold=fold, seed=seed), source,
        )
        run_meta.append(dict(fold=fold, seed=seed, validation_rf_weight=w, oof_stacking_rows=stacking_rows,
                             manifest_sha256=manifest_sha,
                             checkpoints={path.name: file_hash(path) for path in sorted(folder.glob("*.pt"))}))
        events, hits, window, segment = evaluate(fold, seed, args.part, target, sites, arms, cfg)
        records.extend(events)
        site_records.extend(hits)
        windows.extend(window)
        segments.extend(segment)
        resources.extend(dict(fold=fold, seed=seed, **r) for r in fit_resources)
        print(f"Completed {args.part} fold {fold} seed {seed}", flush=True)
    primary_results = summarize(args.output, *map(pd.DataFrame, (records, site_records, windows, segments, resources)))
    greedy_rows = primary_results.loc[primary_results.selector.eq("greedy")]
    if args.part == "validation":
        eligible = greedy_rows.loc[greedy_rows.arm.str.startswith(("rf_v2_", "v2_"))].sort_values(
            ["hits", "localization_mae_m", "arm"], ascending=[False, True, True], na_position="last")
        choice = eligible.iloc[0].arm
        retained = choice if eligible.iloc[0].hits > int(greedy_rows.loc[greedy_rows.arm.eq(BASELINE), "hits"].iloc[0]) else BASELINE
    else:
        choice, retained = freeze["challenger"], freeze["retained"]
        for model, hits in ARCHIVE_HITS.items():
            row = greedy_rows.loc[greedy_rows.arm.eq(model)].iloc[0]
            if row.hits != hits or row.opportunities != 81:
                raise ValueError(f"Original held-out reference did not reproduce for {model}")
    outputs = {path.name: file_hash(path) for path in sorted(args.output.glob("*.csv"))}
    write_json(args.output / ("freeze.json" if args.part == "validation" else "heldout.json"), dict(
        fingerprint=fingerprint, part=args.part, outputs=outputs, runs=run_meta, challenger=choice,
        retained=retained, selection="Strict validation hit gain over archive local; tie MAE then name",
        interpretation="Retrospective single-corridor run/site holdouts",
        development_freeze_sha256=file_hash(args.development / "freeze.json") if args.development else None))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--waveforms", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--part", choices=["validation", "test"], required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    run(parser.parse_args())
