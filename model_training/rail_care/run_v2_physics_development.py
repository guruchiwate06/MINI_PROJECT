"""Separate, validation-only ablation for robust statistics and spectral entropy."""

from argparse import ArgumentParser
from pathlib import Path

from scipy.signal import welch
from scipy.special import entr

from run_track_ot_v2 import (
    BASELINE, configure, evaluate, file_hash, fit_rf, get_inputs, np, pd, replay, validation_weight,
    write_csv, write_json,
)
from v2_models import waves


def extra_features(source, frame, channels):
    all_features = []
    waveform = waves(source, frame, channels)
    for batch in np.array_split(waveform, (len(frame) + 255) // 256):
        q25, median, q75 = np.quantile(batch, [0.25, 0.5, 0.75], axis=-1)
        mad = np.median(np.abs(batch - median[..., None]), axis=-1)
        _, spectrum = welch(batch, axis=-1, nperseg=min(256, batch.shape[-1]))
        denominator = spectrum.sum(axis=-1, keepdims=True)
        normalized = np.divide(spectrum, denominator, out=np.zeros_like(spectrum), where=denominator > 0)
        entropy = entr(normalized).sum(axis=-1) / np.log(spectrum.shape[-1])
        all_features.append(np.column_stack((q75 - q25, mad, entropy)))
    names = [f"channel{c}_{key}" for key in ("iqr", "mad", "entropy") for c in channels]
    return pd.DataFrame(np.concatenate(all_features), columns=names, index=frame.index)


def run(data, source, output):
    cfg, pins, prepared, sites, features, table, fingerprint = configure(data)
    from run_fusion import read_json

    lineage_path = source / "waveform_lineage.json"
    lineage = read_json(lineage_path)
    if lineage["prepared_ready_sha256"] != file_hash(prepared / "READY.json"):
        raise ValueError("Waveforms and features belong to different prepared data")
    for run_id, digest in lineage["acceleration_sha256"].items():
        if Path(run_id).name != run_id or file_hash(source / "runs" / run_id / "acceleration.npy") != digest:
            raise ValueError("Waveform lineage source differs")
    output.mkdir(parents=True, exist_ok=False)
    rows, fits, windows = [], [], []
    for fold in replay.FOLDS:
        train, valid, _, manifest_sha = get_inputs(data, pins, prepared, table, fold, 42, "validation", {})
        train = train.join(extra_features(source, train, cfg["channels"]))
        extra = extra_features(source, valid, cfg["channels"])
        valid = valid.join(extra)
        entropy = [col for col in extra if col.endswith("_entropy")]
        robust = [col for col in extra if col not in entropy]
        configs = {
            "original66": features, "with_robust": features + robust,
            "with_entropy": features + entropy, "with_both": features + robust + entropy,
            "robust_entropy_only": robust + entropy,
        }
        for seed in replay.SEEDS:
            _, _, predictions, _ = get_inputs(data, pins, prepared, table, fold, seed, "validation", {})
            rf, _ = predictions["rf"]
            tcn, _ = predictions["tcn"]
            weight = validation_weight(rf, tcn)
            arms = {BASELINE: (weight * rf.probability.to_numpy()
                               + (1 - weight) * tcn.probability.to_numpy(), "local_mean")}
            for name, columns in configs.items():
                model, resources = fit_rf(train, columns, seed)
                prediction = model.predict_proba(valid[columns])[:, 1]
                arms[name] = (prediction, "mean")
                arms[f"{name}_local"] = (prediction, "local_mean")
                fits.append(dict(fold=fold, seed=seed, arm=name, features=len(columns), **resources))
            events, _, window, _ = evaluate(fold, seed, "validation", valid, sites, arms, cfg)
            rows.extend(events)
            windows.extend(window)
            print(f"Completed robust physics on validation fold {fold} seed {seed}", flush=True)
    aggregated = pd.DataFrame(rows).groupby(["arm", "selector"], as_index=False).agg(
        hits=("matches", "sum"), referrals=("referrals", "sum"), opportunities=("opportunities", "sum"))
    write_csv(output / "physics_development.csv", aggregated)
    write_csv(output / "physics_window_metrics.csv", pd.DataFrame(windows))
    write_csv(output / "physics_fit_resources.csv", pd.DataFrame(fits))
    write_json(output / "physics_development.json", dict(
        fingerprint=fingerprint, waveform_lineage=file_hash(lineage_path), part="validation",
        source=file_hash(Path(__file__)),
        outputs={path.name: file_hash(path) for path in sorted(output.glob("*.csv"))}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.artifacts, args.waveforms, args.output)
