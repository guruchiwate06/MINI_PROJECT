"""Run the locked Rail-VIVID temporal factorial and replay one selected repair."""

from argparse import ArgumentParser
from itertools import product
import os
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from run_fusion import TRAINING
from run_track_ot_v2 import (
    BASELINE, configure, evaluate, file_hash, get_inputs, fit_rf, paired_primary,
    read_json, replay, validation_weight, write_csv, write_json,
)
from run_v2_physics_development import extra_features
from v2_models import make_tcn, waves
from v2_temporal_repair import (
    diagnostics, fit, logits, moments, predict_snapshot, prepare_wave, probability, training_labels,
)

EVIDENCE = TRAINING.parent / "research" / "track_ot_v2" / "evidence"
HISTORIC = "archive_local_then_smooth"
FACTORS = (("compact", "bce"), ("compact", "weighted"), ("historical", "bce"),
           ("historical", "weighted"))
CONTROLS = (("compact", "oversampled"), ("compact_skip", "weighted"),
            ("compact_long", "weighted"), ("narrow", "weighted"))
METHODS = ("mean", "local_mean", "moving_average", "local_then_smooth", "smooth_then_local")


def fingerprint(artifacts, source):
    _, _, prepared, _, _, _, provenance = configure(artifacts)
    lineage = source / "waveform_lineage.json"
    identity = read_json(lineage)
    if identity["prepared_ready_sha256"] != file_hash(prepared / "READY.json"):
        raise ValueError("Waveform metadata differs from pinned prepared metadata")
    if len(identity["acceleration_sha256"]) != 20:
        raise ValueError("Waveform cache must contain the 20 pinned runs")
    ready = read_json(prepared / "READY.json")
    for run, expected in identity["acceleration_sha256"].items():
        artifact = f"runs/{run}/acceleration.npy"
        if ready["artifacts"][artifact] != expected or file_hash(source / artifact) != expected:
            raise ValueError(f"Waveform SHA mismatch on {run}")
    source_paths = [Path(__file__), Path(__file__).with_name("v2_temporal_repair.py"),
                    TRAINING / "railvivid" / "models.py", Path(__file__).with_name("run_v2_physics_development.py")]
    return {**provenance, "waveform_lineage": file_hash(lineage),
            **{path.name: file_hash(path) for path in source_paths}}


def checked_wave(source, frame, channels):
    if frame.window_id.isna().any() or not frame.window_id.is_unique:
        raise ValueError("Window identifiers must be unique")
    if not frame.window_id.is_monotonic_increasing:
        raise ValueError("Waveform windows must follow the pinned sorted IDs")
    return waves(source, frame, channels)


def temporal_name(arch, loss, epoch):
    return f"{arch}_{loss}_e{epoch}"


def old_prediction(fold, seed, checkpoints, old_freeze, train_wave, target_wave, device):
    import torch

    key = next(r for r in old_freeze["runs"] if (r["fold"], r["seed"]) == (fold, seed))
    path = checkpoints / f"fold_{fold}_seed_{seed}" / "bce.pt"
    if file_hash(path) != key["checkpoints"]["bce.pt"]:
        raise ValueError("Original V2 temporal checkpoint differs from the recorded digest")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["epoch"] != 8 or checkpoint["identity"]["manifest_sha256"] != key["manifest_sha256"]:
        raise ValueError("Original V2 training lineage differs")
    model = make_tcn(train_wave.shape[1]).to(device)
    model.load_state_dict(checkpoint["state"])
    mean, scale = moments(train_wave)
    return logits(model, prepare_wave(target_wave, mean, scale, device))


def add_spatial(arms, label, score):
    arms.update({f"{label}_{method}": (score, method) for method in METHODS})


def freeze_choice(summary, window):
    primary = summary.query("grid_m == 5 and origin_m == 0 and budget == 3 and tolerance_m == 5")
    main = primary.pivot(index="arm", columns="selector", values=["hits", "lists", "referrals"])
    standalone = window.loc[window.arm.str.fullmatch(r"temporal_[a-z_]+_e[0-9]+_mean")]
    eligible = standalone.groupby("arm").agg(fits=("roc_auc", "size"), auc=("roc_auc", "mean"),
                                               ap=("average_precision", "mean"))
    eligible = eligible.loc[eligible.fits.eq(9)].reset_index().sort_values(
        ["auc", "ap", "arm"], ascending=[False, False, True])
    chosen_tcn = eligible.iloc[0].arm.removeprefix("temporal_").removesuffix("_mean")
    candidates = [arm for arm in main.index if arm.startswith(("blend25_", "blend50_"))
                  and f"_{chosen_tcn}_" in arm]
    full = main.loc[candidates]
    full = full.loc[full[("referrals", "greedy")].eq(3 * full[("lists", "greedy")])]
    if full.empty:
        raise ValueError("No eligible fully filled repair candidate")
    chosen = full.sort_values([("hits", "greedy"), ("hits", "exact")], ascending=False,
                              kind="stable").index[0]
    parent, method = chosen.split("_", 2)[1], next(
        method for method in METHODS if chosen.endswith("_" + method))
    matched_rf = f"rf{parent}_{method}"
    delta = (main.loc[chosen, ("hits", "greedy")] - main.loc[matched_rf, ("hits", "greedy")],
             main.loc[chosen, ("hits", "exact")] - main.loc[matched_rf, ("hits", "exact")])
    return dict(arm=chosen, temporal=chosen_tcn, rf=f"rf{parent}", spatial=method,
                temporal_weight=.25 if chosen.startswith("blend25") else .5,
                greedy_gain_over_matched_rf=int(delta[0]), exact_gain_over_matched_rf=int(delta[1]),
                demonstrated_validation_complementarity=bool(delta[0] > 0 and delta[1] >= 0))


def reseal(args, identity):
    if args.development is None:
        raise ValueError("Resealing requires the original completed validation output")
    original_path = args.development / "repair_freeze.json"
    original = read_json(original_path)
    runner = Path(__file__).name
    if (original["part"] != "validation"
            or not original["choice"]["temporal"].endswith("_local")
            or {**original["fingerprint"], runner: identity[runner]} != identity):
        raise ValueError("Only the documented validation selection name correction is supported")
    for name, sha in original["files"].items():
        replay.verify_text_artifact(args.development / name, sha)
    for name, sha in original["snapshots"].items():
        if file_hash(args.checkpoints / name) != sha:
            raise ValueError(f"Original snapshot differs at {name}")
    chosen = freeze_choice(pd.read_csv(args.development / "summary.csv"),
                           pd.read_csv(args.development / "window_metrics.csv"))
    if chosen["temporal"] != original["choice"]["temporal"].removesuffix("_local"):
        raise ValueError("Corrected selection changed the temporal model rather than its recorded name")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in original["files"]:
        shutil.copyfile(args.development / name, args.output / name)
    write_json(args.output / "repair_freeze.json", {
        **original, "fingerprint": identity, "choice": chosen, "training_fingerprint": original["fingerprint"],
        "original_freeze_sha256": file_hash(original_path), "original_choice": original["choice"],
    })
    print(f"Resealed from verified validation data without fitting: {chosen}", flush=True)


def run(args):
    import torch

    if not torch.cuda.is_available() or "5070" not in torch.cuda.get_device_name():
        raise RuntimeError("Rail-VIVID repair must run on the designated RTX 5070")
    torch.use_deterministic_algorithms(True)
    cfg, pins, prepared, sites, columns, feature_table, _ = configure(args.artifacts)
    identity = fingerprint(args.artifacts, args.waveforms)
    if args.part == "reseal":
        reseal(args, identity)
        return
    old_freeze = read_json(EVIDENCE / "development" / "freeze.json")
    choice, locked = None, None
    if args.part == "test":
        if args.development is None:
            raise ValueError("Held-out replay requires completed development")
        locked = read_json(args.development / "repair_freeze.json")
        if locked["fingerprint"] != identity:
            raise ValueError("Development and test identities differ")
        for name, sha in locked["files"].items():
            replay.verify_text_artifact(args.development / name, sha)
        choice = locked["choice"]
        for name, sha in locked["snapshots"].items():
            if file_hash(args.checkpoints / name) != sha:
                raise ValueError(f"Frozen checkpoint differs at {name}")
        cfg["budgets"] = [3]
        cfg["grids"] = [[5, 0], [5, 2.5], [2.5, 0], [10, 0]]
    args.output.mkdir(parents=True, exist_ok=False)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    fold_cache = {}
    summary, per_site, window_rows, segments, curves, resources, audit, snapshots = [], [], [], [], [], [], [], {}
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        print(f"Starting {args.part} fold {fold} seed {seed}", flush=True)
        train, target, archive, manifest = get_inputs(
            args.artifacts, pins, prepared, feature_table, fold, seed, args.part, {})
        if fold not in fold_cache:
            xx = checked_wave(args.waveforms, train, cfg["channels"])
            yy = checked_wave(args.waveforms, target, cfg["channels"])
            x_features = extra_features(args.waveforms, train, cfg["channels"])
            y_features = extra_features(args.waveforms, target, cfg["channels"])
            fold_cache.clear()
            fold_cache[fold] = (xx, yy, x_features, y_features, train.window_id.copy(), target.window_id.copy())
        xx, yy, x_features, y_features, train_ids, target_ids = fold_cache[fold]
        if not (train.window_id.equals(train_ids) and target.window_id.equals(target_ids)):
            raise ValueError("Waveform and feature row order changed between seeds")
        _, _, pos, neg = training_labels(train)
        audit.append(dict(fold=fold, seed=seed, train_positive=pos, train_negative=neg,
                          target_positive=int(target.label.eq(1).sum()), target_negative=int(target.label.eq(0).sum()),
                          train_runs=train.run_id.nunique(), train_sites=train.loc[train.label.eq(1), "site_id"].nunique(),
                          manifest_sha256=manifest))
        rfv, rft = archive["rf"]
        tv, tt = archive["tcn"]
        w = validation_weight(rfv, tv)
        archived_rf, archived_tcn = rft.probability.to_numpy(), tt.probability.to_numpy()
        blend = w * archived_rf + (1 - w) * archived_tcn
        arms = {BASELINE: (blend, "local_mean")}
        for name, p in (("archive", blend), ("archive_rf", archived_rf), ("archive_tcn", archived_tcn)):
            add_spatial(arms, name, p)
        old_logit = old_prediction(fold, seed, args.original_checkpoints, old_freeze, xx, yy, "cuda")
        old_p = probability(old_logit, "bce", pos, neg)
        add_spatial(arms, "old_tcn", old_p)
        forests = {}
        for size, use in (("66", columns), ("18", list(x_features)), ("84", columns + list(x_features))):
            model, fit_resources = fit_rf(train.join(x_features), use, seed)
            forests[size] = model.predict_proba(target.join(y_features)[use])[:, 1]
            add_spatial(arms, f"rf{size}", forests[size])
            resources.append(dict(fold=fold, seed=seed, fit=f"rf{size}", **fit_resources))
        old_blend = forests["66"] + (.25 + .5 * np.abs(old_p - .5)) * (old_p - forests["66"])
        arms["original_v2"] = (old_blend, "moving_average")
        fitted = {}
        if args.part == "validation":
            for arch, loss in FACTORS + CONTROLS:
                epochs = (8, 16, 32) if (arch, loss) == ("compact", "weighted") else (8,)
                if (arch, loss) == ("historical", "weighted"):
                    epochs = (8, 16, 32) if seed == 42 else (8, 16)
                name = f"f{fold}_s{seed}_{arch}_{loss}"
                path = args.checkpoints / f"{name}.pt"
                run_id = dict(source=identity, manifest=manifest, fold=fold, seed=seed,
                              architecture=arch, treatment=loss, epochs=list(epochs), partition="validation")
                scores, trace, resource = fit(train, xx, yy, target.label, arch, loss, epochs, seed, "cuda", path, run_id)
                resources.append(dict(fold=fold, seed=seed, fit=f"{arch}_{loss}", **resource))
                curves.extend(dict(fold=fold, seed=seed, fit=f"{arch}_{loss}", **r) for r in trace)
                if (arch, loss) == ("compact", "bce") and not np.allclose(scores[8], old_logit, atol=3e-5, rtol=3e-4):
                    error = float(np.max(np.abs(scores[8] - old_logit)))
                    raise ValueError(f"Compact control failed to reproduce original checkpoint: max error = {error}")
                for ep, raw in scores.items():
                    fitted[temporal_name(arch, loss, ep)] = (raw, loss)
                    snapshot = f"{name}_e{ep}.pt"
                    snapshots[snapshot] = file_hash(args.checkpoints / snapshot)
                print(f"Completed {arch}/{loss} epochs {epochs} on fold {fold} seed {seed}", flush=True)
        else:
            temporal = choice["temporal"]
            arch, loss, ep = temporal.rsplit("_", 2)
            epoch = int(ep[1:])
            snapshot = args.checkpoints / f"f{fold}_s{seed}_{arch}_{loss}_e{epoch}.pt"
            import torch
            run_id = torch.load(snapshot, weights_only=True, map_location="cpu")["identity"]
            if run_id["manifest"] != manifest or run_id["source"] != locked.get("training_fingerprint", identity):
                raise ValueError("Repair snapshot differs from frozen fold or source")
            fitted[temporal] = (predict_snapshot(snapshot, run_id, arch, xx, yy, "cuda"), loss)
        for name, (raw, loss) in fitted.items():
            score = probability(raw, loss, pos, neg)
            add_spatial(arms, f"temporal_{name}", score)
            for size in ("66", "18", "84"):
                for weight in (25, 50):
                    if choice and (f"rf{size}", weight / 100) != (choice["rf"], choice["temporal_weight"]):
                        continue
                    mixed = (1 - weight / 100) * forests[size] + weight / 100 * score
                    add_spatial(arms, f"blend{weight}_{size}_{name}", mixed)
        events, hits, window, segment = evaluate(fold, seed, args.part, target, sites, arms, cfg)
        summary.extend(events)
        per_site.extend(hits)
        window_rows.extend(window)
        segments.extend(segment)
        print(f"Completed {args.part} fold {fold} seed {seed}", flush=True)
    scores, site = pd.DataFrame(summary), pd.DataFrame(per_site)
    dims = ["arm", "selector", "grid_m", "origin_m", "passes", "budget", "tolerance_m"]
    table = scores.groupby(dims, as_index=False).agg(
        hits=("matches", "sum"), opportunities=("opportunities", "sum"),
        referrals=("referrals", "sum"), lists=("matches", "size"))
    error = site.loc[site.matched.eq(1)].groupby(dims, as_index=False).agg(mae_m=("error_m", "mean"))
    table = table.merge(error, on=dims, how="left")
    window = pd.DataFrame(window_rows)
    target_name = "repair_freeze.json" if args.part == "validation" else "heldout_repair.json"
    if choice is None:
        choice = freeze_choice(table, window)
    paired = paired_primary(site.loc[site.arm.isin([HISTORIC, choice["arm"], "original_v2",
                           f"{choice['rf']}_{choice['spatial']}"])], HISTORIC)
    if args.part == "test":
        primary = table.query("grid_m == 5 and origin_m == 0 and budget == 3 and tolerance_m == 5 and passes == 1")
        truth = primary.set_index(["arm", "selector"]).hits
        for name, expected in ((HISTORIC, (44, 44)), (BASELINE, (42, 42)), ("original_v2", (36, 42))):
            if tuple(truth.loc[name, ["greedy", "exact"]]) != expected:
                raise ValueError(f"Failed to reproduce the published reference for {name}")
    exports = dict(summary=table, window_metrics=window, paired_primary=paired, resources=pd.DataFrame(resources),
                   alignment_audit=pd.DataFrame(audit))
    if curves:
        exports["learning_curves"] = pd.DataFrame(curves)
    if args.part == "test":
        exports["segment_metrics"] = pd.DataFrame(segments)
    for name, contents in exports.items():
        write_csv(args.output / f"{name}.csv", contents)
    write_json(args.output / target_name, dict(part=args.part, fingerprint=identity, choice=choice,
               files={path.name: file_hash(path) for path in sorted(args.output.glob("*.csv"))},
               snapshots=snapshots if locked is None else {},
               freeze_sha256=file_hash(args.development / "repair_freeze.json") if locked else None,
               torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))
    print(f"Completed repair comparison: {choice}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("validation", "reseal", "test"), default="validation")
    for name in ("artifacts", "waveforms", "checkpoints", "original-checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--development", type=Path)
    run(parser.parse_args())
