"""Evaluate OOF fusion for the frozen repair using development partitions only."""

from argparse import ArgumentParser
from itertools import product
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from run_track_ot_v2 import BASELINE, configure, evaluate, file_hash, fit_rf, get_inputs, read_json, replay
from run_track_ot_v2 import write_csv, write_json, validation_weight
from run_v2_physics_development import extra_features
from run_v2_temporal_repair import add_spatial, checked_wave, fingerprint
from v2_models import fit_stack, inner_partitions
from v2_temporal_repair import fit, predict_snapshot, probability, training_labels


def candidate_controls(rf, temporal, stack, residual, weight):
    inputs = np.column_stack((rf, temporal))
    return {
        "rf_only": rf, "equal": (rf + temporal) / 2, "oof_weight": weight * rf + (1 - weight) * temporal,
        "stack": stack.predict_proba(inputs)[:, 1],
        "residual": np.clip(rf + .25 * residual.predict((temporal - rf)[:, None]), 0, 1),
        "agreement_gate": rf + .5 * (1 - abs(rf - temporal)) * (temporal - rf),
    }


def run(args):
    import torch
    from sklearn.linear_model import Ridge

    if not torch.cuda.is_available() or "5070" not in torch.cuda.get_device_name():
        raise RuntimeError("This experiment requires the RTX 5070")
    torch.use_deterministic_algorithms(True)
    cfg, pins, prepared, sites, columns, table, _ = configure(args.artifacts)
    fixed = read_json(args.development / "repair_freeze.json")
    provenance = fingerprint(args.artifacts, args.waveforms)
    if fixed["fingerprint"] != provenance:
        raise ValueError("Cannot use a repair lock from a different source or cohort")
    for name, digest in fixed["files"].items():
        replay.verify_text_artifact(args.development / name, digest)
    choice = fixed["choice"]
    arch, treatment, epoch = choice["temporal"].rsplit("_", 2)
    epoch = int(epoch[1:])
    args.output.mkdir(parents=True, exist_ok=False)
    inner_path = args.checkpoints / "oof_fusion"
    inner_path.mkdir(exist_ok=True)
    result, metrics, audit = [], [], []
    fold_cache = {}
    for fold, seed in product(replay.FOLDS, replay.SEEDS):
        train, target, archive, manifest = get_inputs(args.artifacts, pins, prepared, table,
                                                       fold, seed, "validation", {})
        if fold not in fold_cache:
            fold_cache.clear()
            fold_cache[fold] = (
                checked_wave(args.waveforms, train, cfg["channels"]),
                checked_wave(args.waveforms, target, cfg["channels"]),
                extra_features(args.waveforms, train, cfg["channels"]),
                extra_features(args.waveforms, target, cfg["channels"]),
                train.window_id, target.window_id,
            )
        xx, yy, xf, yf, x_ids, y_ids = fold_cache[fold]
        if not train.window_id.equals(x_ids) or not target.window_id.equals(y_ids):
            raise ValueError("Waveform order changed")
        size = choice["rf"][2:]
        selected = {"66": columns, "18": list(xf), "84": columns + list(xf)}[size]
        train, target = train.join(xf), target.join(yf)
        scores = np.full((len(train), 2), np.nan)
        for i, (tr, va) in enumerate(inner_partitions(train, sites)):
            if np.isfinite(scores[va]).any():
                raise ValueError("Repeated OOF predictions")
            model, _ = fit_rf(train.iloc[tr], selected, seed)
            scores[va, 0] = model.predict_proba(train.iloc[va][selected])[:, 1]
            path = inner_path / f"f{fold}_s{seed}_inner{i}.pt"
            identity = dict(fingerprint=provenance, fold=fold, seed=seed, inner=i, manifest=manifest,
                            architecture=arch, treatment=treatment, epoch=epoch)
            preds, _, resources = fit(train.iloc[tr].reset_index(drop=True), xx[tr], xx[va], train.label.iloc[va],
                                      arch, treatment, (epoch,), seed, "cuda", path, identity, monitor=False)
            scores[va, 1] = probability(preds[epoch], treatment, resources["positives"], resources["negatives"])
            audit.append(dict(fold=fold, seed=seed, inner=i, fit_rows=len(tr), predicted_rows=len(va),
                              checkpoint_sha256=file_hash(path), **resources))
        eligible = (train.eligible_supervised.to_numpy() & train.label.isin((0, 1)).to_numpy()
                    & np.isfinite(scores).all(axis=1))
        stack, n = fit_stack(train, scores)
        known = scores[eligible]
        labels = train.label[eligible]
        residual = Ridge(alpha=10.0, fit_intercept=False).fit((known[:, 1] - known[:, 0])[:, None],
                                                              labels - known[:, 0])
        weight = max((1., .75, .5, .25, 0.), key=lambda w: average_precision_score(
            labels, w * known[:, 0] + (1 - w) * known[:, 1]))
        snapshot = args.checkpoints / f"f{fold}_s{seed}_{arch}_{treatment}_e{epoch}.pt"
        if file_hash(snapshot) != fixed["snapshots"][snapshot.name]:
            raise ValueError("The frozen temporal checkpoint changed")
        state = torch.load(snapshot, map_location="cpu", weights_only=True)
        if state["identity"]["manifest"] != manifest:
            raise ValueError("The frozen outer manifest changed")
        rf, _ = fit_rf(train, selected, seed)
        rf_score = rf.predict_proba(target[selected])[:, 1]
        _, _, pos, neg = training_labels(train)
        temporal = probability(predict_snapshot(snapshot, state["identity"], arch, xx, yy, "cuda"),
                               treatment, pos, neg)
        rfv, _ = archive["rf"]
        tv, _ = archive["tcn"]
        w = validation_weight(rfv, tv)
        historic = w * rfv.probability.to_numpy() + (1 - w) * tv.probability.to_numpy()
        arms = {BASELINE: (historic, "local_mean")}
        for name, p in candidate_controls(rf_score, temporal, stack, residual, weight).items():
            add_spatial(arms, name, p)
        rows, _, win, _ = evaluate(fold, seed, "validation", target, sites, arms, cfg)
        result.extend(rows)
        metrics.extend(win)
        for row in audit[-4:]:
            row.update(stack_rows=n, selected_rf_weight=weight, stack_rf_coefficient=float(stack.coef_[0, 0]),
                       stack_temporal_coefficient=float(stack.coef_[0, 1]),
                       residual_coefficient=float(residual.coef_[0]))
        print(f"Completed OOF fusion fold {fold} seed {seed}", flush=True)
    results = pd.DataFrame(result).groupby(["arm", "selector"], as_index=False).agg(
        hits=("matches", "sum"), opportunities=("opportunities", "sum"), referrals=("referrals", "sum"))
    for name, data in dict(summary=results, window_metrics=pd.DataFrame(metrics), oof_audit=pd.DataFrame(audit)).items():
        write_csv(args.output / f"{name}.csv", data)
    write_json(args.output / "fusion.json", dict(part="validation", choice=choice, fingerprint=provenance,
               training_source=file_hash(Path(__file__)),
               files={f.name: file_hash(f) for f in sorted(args.output.glob("*.csv"))}))


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = ArgumentParser(description=__doc__)
    for name in ("artifacts", "waveforms", "development", "checkpoints", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
