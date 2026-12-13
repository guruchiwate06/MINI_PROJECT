"""Build local verified diagnostic cache, OOF caches, and lineage manifests for Rail-VIVID deep diagnosis."""

from __future__ import annotations

import os
import pickle
import sys
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnosis_common import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_REPAIR_CKPT,
    DEFAULT_WAVEFORMS,
    FOLDS,
    SEEDS,
    query_gpu_telemetry,
    read_json,
    sha256_file,
    start_timer,
    stop_timer,
    write_json_lf,
)
from run_fusion import FULL, _load_verified_predictions, classification_metrics, validation_weight
from run_track_ot_v2 import BASELINE, configure, evaluate, file_hash, fit_rf, get_inputs, replay
from run_v2_physics_development import extra_features
from run_v2_temporal_repair import checked_wave
from v2_models import inner_partitions, waves
from v2_temporal_repair import predict_snapshot, probability, training_labels


def compute_window_waveform_scalars(
    source: Path, windows_csv: Path, channels: tuple[int, ...]
) -> pd.DataFrame:
    """Compute robust physics features (18) + local transient/peak-offset scalars for every window."""
    t0 = start_timer()
    ordered = pd.read_csv(windows_csv).sort_values(["run_id", "start_idx"]).reset_index(drop=True)

    # Determine direction sign per run: positive (+1) if chainage_m increases with start_idx, else -1
    dir_sign_map: dict[str, float] = {}
    for run_id, grp in ordered.groupby("run_id", sort=True):
        if len(grp) >= 2:
            d_chain = float(grp["chainage_m"].iloc[-1] - grp["chainage_m"].iloc[0])
            dir_sign_map[str(run_id)] = 1.0 if d_chain >= 0.0 else -1.0
        else:
            dir_sign_map[str(run_id)] = 1.0

    # Extra 18 robust + spectral entropy features
    extra_df = extra_features(source, ordered, channels)

    # Raw waveform physical summaries across all windows (shape N x 6 x 1000)
    raw = waves(source, ordered, channels).astype(np.float64, copy=False)
    n_win, n_ch, n_samp = raw.shape
    centered = raw - raw.mean(axis=-1, keepdims=True)
    rms = np.sqrt((centered**2).mean(axis=-1))
    absmax = np.max(np.abs(centered), axis=-1)
    crest = np.divide(absmax, rms, out=np.zeros_like(absmax), where=rms > 0)
    kurt = kurtosis(centered, axis=-1, fisher=False, bias=True)
    kurt = np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0)

    # Channel-standardized instantaneous squared energy across all 6 channels
    ch_std = centered.std(axis=-1, keepdims=True)
    norm_sq = np.divide(centered, ch_std, out=np.zeros_like(centered), where=ch_std > 1e-12) ** 2
    inst_energy = norm_sq.mean(axis=1)  # (N, 1000)
    peak_idx = np.argmax(inst_energy, axis=-1)
    mean_energy = inst_energy.mean(axis=-1)
    max_energy = inst_energy[np.arange(n_win), peak_idx]
    energy_conc = np.divide(max_energy, mean_energy, out=np.ones_like(max_energy), where=mean_energy > 0)

    # Peak offset from window midpoint in samples, seconds (@ 2 kHz), and signed meters
    peak_offset_samples = peak_idx.astype(float) - (n_samp - 1) / 2.0
    peak_offset_s = peak_offset_samples / 2000.0
    speed_mps = ordered["target_speed_kmh"].to_numpy(dtype=float) / 3.6
    dir_sign = ordered["run_id"].map(dir_sign_map).to_numpy(dtype=float)
    peak_offset_chainage_m = peak_offset_s * speed_mps * dir_sign

    scalar_dict: dict[str, np.ndarray] = {
        "window_id": ordered["window_id"].to_numpy(),
        "run_dir_sign": dir_sign,
        "raw_rms_mean": rms.mean(axis=-1),
        "raw_rms_max": rms.max(axis=-1),
        "raw_crest_max": crest.max(axis=-1),
        "raw_kurt_max": kurt.max(axis=-1),
        "raw_peak_abs_max": absmax.max(axis=-1),
        "energy_peak_sample": peak_idx,
        "energy_peak_offset_samples": peak_offset_samples,
        "energy_peak_offset_s": peak_offset_s,
        "energy_peak_offset_chainage_m": peak_offset_chainage_m,
        "energy_concentration": energy_conc,
    }
    for j, c in enumerate(channels):
        scalar_dict[f"raw_rms_c{c}"] = rms[:, j]
        scalar_dict[f"raw_kurt_c{c}"] = kurt[:, j]
        scalar_dict[f"raw_crest_c{c}"] = crest[:, j]

    scalar_df = pd.DataFrame(scalar_dict, index=ordered.index).join(extra_df)
    print(f"Computed waveform physics + raw scalars for {n_win} windows in {stop_timer(t0):.2f}s", flush=True)
    return scalar_df


def eval_snapshot_bundle(
    ckpt_dir: Path,
    fold: int,
    seed: int,
    train_df: pd.DataFrame,
    train_wave: np.ndarray,
    target_wave: np.ndarray,
    device: str = "cuda",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Evaluate frozen repair snapshots on a target split using exact training priors."""
    _, _, pos, neg = training_labels(train_df)
    specs = {
        "narrow_weighted_e8": (f"f{fold}_s{seed}_narrow_weighted_e8.pt", "narrow", "weighted"),
        "historical_weighted_e8": (f"f{fold}_s{seed}_historical_weighted_e8.pt", "historical", "weighted"),
        "compact_bce_e8": (f"f{fold}_s{seed}_compact_bce_e8.pt", "compact", "bce"),
        "compact_weighted_e8": (f"f{fold}_s{seed}_compact_weighted_e8.pt", "compact", "weighted"),
    }
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key, (fname, arch, treat) in specs.items():
        path = ckpt_dir / fname
        if not path.exists():
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        raw_logits = predict_snapshot(path, state["identity"], arch, train_wave, target_wave, device)
        probs = probability(raw_logits, treat, pos, neg)
        out[key] = (probs, raw_logits)
    return out


def verify_lineage(artifacts: Path, waveforms: Path, ckpt_dir: Path, cfg: dict, prepared: Path, table_path: Path) -> dict:
    """Verify and record SHA-256 digests of all immutable source and checkpoint inputs."""
    lineage_path = waveforms / "waveform_lineage.json"
    wlineage = read_json(lineage_path)
    ready_sha = sha256_file(prepared / "READY.json")
    if wlineage["prepared_ready_sha256"] != ready_sha:
        raise ValueError("Waveform READY.json SHA mismatch")

    run_hashes = {}
    for run_id, expected_sha in sorted(wlineage["acceleration_sha256"].items()):
        npy_path = waveforms / "runs" / run_id / "acceleration.npy"
        actual_sha = sha256_file(npy_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Mismatch on {npy_path}")
        run_hashes[run_id] = actual_sha

    ckpt_hashes = {}
    for pattern in ("f*_narrow_weighted_e8.pt", "f*_historical_weighted_e8.pt", "f*_compact_bce_e8.pt", "f*_compact_weighted_e8.pt"):
        for p in sorted(ckpt_dir.glob(pattern)):
            ckpt_hashes[p.name] = sha256_file(p)

    oof_hashes = {}
    for p in sorted((ckpt_dir / "oof_fusion").glob("*_inner*_e8.pt")):
        oof_hashes[p.name] = sha256_file(p)

    return {
        "prepared_ready_sha256": ready_sha,
        "waveform_lineage_sha256": sha256_file(lineage_path),
        "sites_sha256": sha256_file(prepared / "sites.csv"),
        "windows_sha256": sha256_file(prepared / "windows.csv"),
        "runs_sha256": sha256_file(prepared / "runs.csv"),
        "features_sha256": sha256_file(table_path),
        "run_acceleration_count": len(run_hashes),
        "run_acceleration_sha256": run_hashes,
        "repair_snapshot_count": len(ckpt_hashes),
        "repair_snapshot_sha256": ckpt_hashes,
        "oof_snapshot_count": len(oof_hashes),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "gpu_telemetry": query_gpu_telemetry(),
    }


def main() -> None:
    t_total = start_timer()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available() or "5070" not in torch.cuda.get_device_name():
        raise RuntimeError("RTX 5070 CUDA GPU required for snapshot inference")

    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    cfg, pins, prepared, sites, cols66, table, fp = configure(DEFAULT_ARTIFACTS)
    channels = tuple(cfg["channels"])
    table_path = prepared / "statistics" / "features.csv"
    runs_df = pd.read_csv(prepared / "runs.csv")
    all_runs_set = set(runs_df["run_id"].astype(str))

    lineage = verify_lineage(DEFAULT_ARTIFACTS, DEFAULT_WAVEFORMS, DEFAULT_REPAIR_CKPT, cfg, prepared, table_path)

    # Save waveform scalars once
    scalar_cache_path = DEFAULT_CACHE_DIR / "window_waveform_scalars.pkl"
    if scalar_cache_path.exists():
        print("Loading existing window_waveform_scalars.pkl", flush=True)
        scalars_df = pd.read_pickle(scalar_cache_path)
    else:
        scalars_df = compute_window_waveform_scalars(DEFAULT_WAVEFORMS, prepared / "windows.csv", channels)
        scalars_df.to_pickle(scalar_cache_path)

    extra_cols = [c for c in scalars_df.columns if c.startswith("channel")]
    cols18 = list(extra_cols)
    cols84 = list(cols66) + cols18
    scalar_only_cols = [c for c in scalars_df.columns if c not in ("window_id",)]

    scalars_by_win = scalars_df.set_index("window_id")

    split_summary = []
    oof_records_meta = []
    heldout_check_rows = []
    refs: dict = {}
    refs_full: dict = {}
    helpers = dict(
        read_json=read_json,
        file_hash=file_hash,
        verify_text_artifact=replay.verify_text_artifact,
        read_predictions=replay.read_predictions,
        assert_same_observations=replay.assert_same_observations,
        classification_metrics=classification_metrics,
        COHORT_COLUMNS=replay.COHORT_COLUMNS,
        WINDOW_METRICS=replay.WINDOW_METRICS,
    )

    fold_wave_cache: dict[int, tuple] = {}
    meta_keep = [
        "window_id",
        "run_id",
        "start_idx",
        "end_idx",
        "timestamp_ns",
        "latitude",
        "longitude",
        "chainage_m",
        "support_min_m",
        "support_max_m",
        "reference_distance_m",
        "label",
        "site_id",
        "site_distance_m",
        "direction",
        "target_speed_kmh",
        "sector_site_id",
        "spatial_partition",
        "partition",
        "eligible_supervised",
    ]

    for fold in FOLDS:
        fold_wave_cache.clear()
        for seed in SEEDS:
            t_fs = start_timer()
            train, valid, arch_val, manifest_sha = get_inputs(
                DEFAULT_ARTIFACTS, pins, prepared, table, fold, seed, "validation", refs
            )
            _, test, arch_test, _ = get_inputs(
                DEFAULT_ARTIFACTS, pins, prepared, table, fold, seed, "test", refs
            )

            # Join waveform scalars cleanly onto copies
            tr_j = train.join(scalars_by_win, on="window_id")
            va_j = valid.join(scalars_by_win, on="window_id")
            te_j = test.join(scalars_by_win, on="window_id")

            if seed == 42:
                used_runs = set(train.run_id) | set(valid.run_id) | set(test.run_id)
                unused_runs = sorted(all_runs_set - used_runs)
                for pname, pdf in (("train", train), ("validation", valid), ("test", test)):
                    split_summary.append(
                        dict(
                            fold=fold,
                            part=pname,
                            rows=int(len(pdf)),
                            runs=sorted(pdf.run_id.astype(str).unique().tolist()),
                            run_count=int(pdf.run_id.nunique()),
                            eligible_supervised_count=int(pdf.eligible_supervised.sum()),
                            positive_count=int(((pdf.label == 1) & pdf.eligible_supervised).sum()),
                            negative_count=int(((pdf.label == 0) & pdf.eligible_supervised).sum()),
                            ambiguous_count=int((~pdf.eligible_supervised).sum()),
                            positive_sites=sorted(
                                pdf.loc[(pdf.label == 1) & pdf.eligible_supervised, "site_id"]
                                .dropna()
                                .astype(int)
                                .unique()
                                .tolist()
                            ),
                            unused_runs_in_fold=unused_runs,
                        )
                    )

            # Check if pickles already exist (unless --rebuild passed)
            p_val_pkl = DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_valid.pkl"
            p_te_pkl = DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_test.pkl"
            p_oof_pkl = DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_train_oof.pkl"
            if "--rebuild" not in sys.argv and p_val_pkl.exists() and p_te_pkl.exists() and p_oof_pkl.exists():
                if seed == 42:
                    for inner_i, (itr, iva) in enumerate(inner_partitions(train, sites)):
                        va_slice = train.iloc[iva]
                        oof_records_meta.append(
                            dict(
                                fold=fold,
                                inner_fold=inner_i,
                                train_rows=int(len(itr)),
                                val_rows=int(len(iva)),
                                val_runs=int(va_slice.run_id.nunique()),
                                val_pos=int(((va_slice.label == 1) & va_slice.eligible_supervised).sum()),
                                val_sites=sorted(
                                    va_slice.loc[(va_slice.label == 1) & va_slice.eligible_supervised, "site_id"]
                                    .dropna()
                                    .astype(int)
                                    .unique()
                                    .tolist()
                                ),
                            )
                        )
                cache_df = pd.read_pickle(p_te_pkl)
                arms = {
                    BASELINE: (cache_df["p_archive_blend"].to_numpy(), "local_mean"),
                    "rf18": (cache_df["p_rf18"].to_numpy(), "local_then_smooth"),
                    "blend25_narrow": (cache_df["p_blend25_narrow"].to_numpy(), "local_then_smooth"),
                    "rf66": (cache_df["p_rf66"].to_numpy(), "local_then_smooth"),
                    "rf84": (cache_df["p_rf84"].to_numpy(), "local_then_smooth"),
                    "archive_local_then_smooth": (cache_df["p_archive_blend"].to_numpy(), "local_then_smooth"),
                    "archive_full": (cache_df["p_archive_full"].to_numpy(), "mean"),
                }
                ev, _, _, _ = evaluate(fold, seed, "test", test, sites, arms, cfg)
                heldout_check_rows.extend(ev)
                print(f"Verified existing cache fold {fold} seed {seed} in {stop_timer(t_fs):.2f}s", flush=True)
                continue

            if fold not in fold_wave_cache:
                fold_wave_cache[fold] = (
                    checked_wave(DEFAULT_WAVEFORMS, train, channels),
                    checked_wave(DEFAULT_WAVEFORMS, valid, channels),
                    checked_wave(DEFAULT_WAVEFORMS, test, channels),
                    train.window_id.copy(),
                    valid.window_id.copy(),
                    test.window_id.copy(),
                )
            x_tr, x_va, x_te, id_tr, id_va, id_te = fold_wave_cache[fold]
            assert train.window_id.equals(id_tr) and valid.window_id.equals(id_va) and test.window_id.equals(id_te)

            # Outer RF fits (bit-for-bit identical to run_track_ot_v2 / run_v2_temporal_repair)
            rf18_model, _ = fit_rf(tr_j, cols18, seed)
            rf66_model, _ = fit_rf(tr_j, cols66, seed)
            rf84_model, _ = fit_rf(tr_j, cols84, seed)

            # Frozen temporal snapshots on val & test
            va_tcn = eval_snapshot_bundle(DEFAULT_REPAIR_CKPT, fold, seed, train, x_tr, x_va, "cuda")
            te_tcn = eval_snapshot_bundle(DEFAULT_REPAIR_CKPT, fold, seed, train, x_tr, x_te, "cuda")

            # Archive predictions (rf, tcn, full, multifold)
            rf_arch_val, rf_arch_test = arch_test["rf"]
            tcn_arch_val, tcn_arch_test = arch_test["tcn"]
            multi_arch_val, multi_arch_test = arch_test["track_ot_multifold"]
            full_arch_val, full_arch_test, _ = _load_verified_predictions(
                DEFAULT_ARTIFACTS, FULL, fold, seed, refs_full, helpers
            )
            assert rf_arch_val["window_id"].equals(valid["window_id"])
            assert rf_arch_test["window_id"].equals(test["window_id"])
            assert tcn_arch_val["window_id"].equals(valid["window_id"])
            assert tcn_arch_test["window_id"].equals(test["window_id"])
            assert full_arch_val["window_id"].equals(valid["window_id"])
            assert full_arch_test["window_id"].equals(test["window_id"])
            assert multi_arch_val["window_id"].equals(valid["window_id"])
            assert multi_arch_test["window_id"].equals(test["window_id"])
            w_arch = validation_weight(rf_arch_val, tcn_arch_val)

            # Build validation and test cache frames
            for part_name, part_j, rf_arch_df, tcn_arch_df, full_arch_df, multi_arch_df, tcn_bundle in (
                ("valid", va_j, rf_arch_val, tcn_arch_val, full_arch_val, multi_arch_val, va_tcn),
                ("test", te_j, rf_arch_test, tcn_arch_test, full_arch_test, multi_arch_test, te_tcn),
            ):
                p_rf18 = rf18_model.predict_proba(part_j[cols18])[:, 1]
                p_rf66 = rf66_model.predict_proba(part_j[cols66])[:, 1]
                p_rf84 = rf84_model.predict_proba(part_j[cols84])[:, 1]
                p_tcn_nar, l_tcn_nar = tcn_bundle["narrow_weighted_e8"]
                p_arch_rf = rf_arch_df["probability"].to_numpy(dtype=float)
                p_arch_tcn = tcn_arch_df["probability"].to_numpy(dtype=float)
                p_arch_full = full_arch_df["probability"].to_numpy(dtype=float)
                p_arch_multi = multi_arch_df["probability"].to_numpy(dtype=float)
                p_arch_blend = w_arch * p_arch_rf + (1.0 - w_arch) * p_arch_tcn

                cache_df = part_j[meta_keep + scalar_only_cols].copy()
                cache_df["fold"] = fold
                cache_df["seed"] = seed
                cache_df["w_arch"] = float(w_arch)
                cache_df["p_rf18"] = p_rf18
                cache_df["p_rf66"] = p_rf66
                cache_df["p_rf84"] = p_rf84
                cache_df["p_tcn_narrow_e8"] = p_tcn_nar
                cache_df["logit_tcn_narrow_e8"] = l_tcn_nar
                cache_df["p_blend25_narrow"] = 0.75 * p_rf18 + 0.25 * p_tcn_nar
                if "historical_weighted_e8" in tcn_bundle:
                    cache_df["p_tcn_hist_e8"], cache_df["logit_tcn_hist_e8"] = tcn_bundle["historical_weighted_e8"]
                if "compact_bce_e8" in tcn_bundle:
                    cache_df["p_tcn_compact_bce_e8"], cache_df["logit_tcn_compact_bce_e8"] = tcn_bundle["compact_bce_e8"]
                if "compact_weighted_e8" in tcn_bundle:
                    cache_df["p_tcn_compact_w_e8"], _ = tcn_bundle["compact_weighted_e8"]
                cache_df["p_archive_rf"] = p_arch_rf
                cache_df["p_archive_tcn"] = p_arch_tcn
                cache_df["p_archive_full"] = p_arch_full
                cache_df["p_archive_multifold"] = p_arch_multi
                cache_df["p_archive_blend"] = p_arch_blend

                out_pkl = DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_{part_name}.pkl"
                cache_df.to_pickle(out_pkl)

                if part_name == "test":
                    arms = {
                        BASELINE: (p_arch_blend, "local_mean"),
                        "rf18": (p_rf18, "local_then_smooth"),
                        "blend25_narrow": (cache_df["p_blend25_narrow"].to_numpy(), "local_then_smooth"),
                        "rf66": (p_rf66, "local_then_smooth"),
                        "rf84": (p_rf84, "local_then_smooth"),
                        "archive_local_then_smooth": (p_arch_blend, "local_then_smooth"),
                        "archive_full": (p_arch_full, "mean"),
                    }
                    ev, _, _, _ = evaluate(fold, seed, "test", test, sites, arms, cfg)
                    heldout_check_rows.extend(ev)

            # Build inner OOF predictions on train using inner_partitions + frozen oof_fusion snapshots
            oof_df = tr_j[meta_keep + scalar_only_cols].copy()
            oof_df["fold"] = fold
            oof_df["seed"] = seed
            oof_df["inner_fold"] = -1
            oof_rf18 = np.full(len(tr_j), np.nan)
            oof_rf66 = np.full(len(tr_j), np.nan)
            oof_rf84 = np.full(len(tr_j), np.nan)
            oof_tcn = np.full(len(tr_j), np.nan)
            oof_tcn_logit = np.full(len(tr_j), np.nan)

            parts = inner_partitions(train, sites)
            for inner_i, (itr, iva) in enumerate(parts):
                oof_df.iloc[iva, oof_df.columns.get_loc("inner_fold")] = inner_i
                m18, _ = fit_rf(tr_j.iloc[itr], cols18, seed)
                m66, _ = fit_rf(tr_j.iloc[itr], cols66, seed)
                m84, _ = fit_rf(tr_j.iloc[itr], cols84, seed)
                oof_rf18[iva] = m18.predict_proba(tr_j.iloc[iva][cols18])[:, 1]
                oof_rf66[iva] = m66.predict_proba(tr_j.iloc[iva][cols66])[:, 1]
                oof_rf84[iva] = m84.predict_proba(tr_j.iloc[iva][cols84])[:, 1]

                inner_ckpt = DEFAULT_REPAIR_CKPT / "oof_fusion" / f"f{fold}_s{seed}_inner{inner_i}_e8.pt"
                if inner_ckpt.exists():
                    state = torch.load(inner_ckpt, map_location="cpu", weights_only=True)
                    _, _, pos_in, neg_in = training_labels(train.iloc[itr].reset_index(drop=True))
                    raw_l = predict_snapshot(
                        inner_ckpt, state["identity"], "narrow", x_tr[itr], x_tr[iva], "cuda"
                    )
                    oof_tcn_logit[iva] = raw_l
                    oof_tcn[iva] = probability(raw_l, "weighted", pos_in, neg_in)

                if seed == 42:
                    va_slice = train.iloc[iva]
                    oof_records_meta.append(
                        dict(
                            fold=fold,
                            inner_fold=inner_i,
                            train_rows=int(len(itr)),
                            val_rows=int(len(iva)),
                            val_runs=int(va_slice.run_id.nunique()),
                            val_pos=int(((va_slice.label == 1) & va_slice.eligible_supervised).sum()),
                            val_sites=sorted(
                                va_slice.loc[(va_slice.label == 1) & va_slice.eligible_supervised, "site_id"]
                                .dropna()
                                .astype(int)
                                .unique()
                                .tolist()
                            ),
                        )
                    )

            oof_df["p_rf18_oof"] = oof_rf18
            oof_df["p_rf66_oof"] = oof_rf66
            oof_df["p_rf84_oof"] = oof_rf84
            oof_df["p_tcn_narrow_e8_oof"] = oof_tcn
            oof_df["logit_tcn_narrow_e8_oof"] = oof_tcn_logit
            oof_df["p_blend25_narrow_oof"] = 0.75 * oof_rf18 + 0.25 * oof_tcn
            oof_df.to_pickle(DEFAULT_CACHE_DIR / f"fold{fold}_seed{seed}_train_oof.pkl")

            print(f"Cached fold {fold} seed {seed} in {stop_timer(t_fs):.2f}s", flush=True)

    # Verify exact reproduction against pinned historical benchmark counts (primary operating point only)
    raw_ev_df = pd.DataFrame(heldout_check_rows)
    primary_ev_df = raw_ev_df.loc[
        raw_ev_df.grid_m.eq(5.0)
        & raw_ev_df.origin_m.eq(0.0)
        & raw_ev_df.passes.eq(1)
        & raw_ev_df.budget.eq(3)
        & raw_ev_df.tolerance_m.eq(5.0)
    ]
    chk = (
        primary_ev_df.groupby(["arm", "selector"], as_index=False)
        .agg(hits=("matches", "sum"), opportunities=("opportunities", "sum"), referrals=("referrals", "sum"))
    )
    expected = {
        ("rf18", "greedy"): 47,
        ("rf18", "exact"): 47,
        ("blend25_narrow", "greedy"): 44,
        ("blend25_narrow", "exact"): 44,
        ("rf66", "greedy"): 42,
        ("rf84", "greedy"): 41,
        ("archive_local_then_smooth", "greedy"): 44,
        (BASELINE, "greedy"): 42,
        ("archive_full", "greedy"): 10,
        ("archive_full", "exact"): 14,
    }
    observed = {(r.arm, r.selector): int(r.hits) for r in chk.itertuples(index=False)}
    for k, exp_v in expected.items():
        if observed.get(k) != exp_v:
            raise AssertionError(f"Parity check failed for {k}: expected {exp_v}, got {observed.get(k)}")

    # Save provenance & verification outputs
    lineage["fingerprint"] = fp
    lineage["elapsed_seconds"] = stop_timer(t_total)
    write_json_lf(DEFAULT_EVIDENCE_DIR / "lineage.json", lineage)
    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "split_audit.json",
        {
            "outer_splits": split_summary,
            "inner_partitions_seed42": oof_records_meta,
            "cache_dir_excluded_from_git": str(DEFAULT_CACHE_DIR),
        },
    )
    write_json_lf(
        DEFAULT_EVIDENCE_DIR / "cache_verification.json",
        {
            "status": "PASSED",
            "expected_heldout_hits": {f"{k[0]}__{k[1]}": v for k, v in expected.items()},
            "observed_heldout_hits": {f"{k[0]}__{k[1]}": v for k, v in sorted(observed.items())},
            "elapsed_seconds": stop_timer(t_total),
        },
    )
    print(f"Cache & lineage verification PASSED in {stop_timer(t_total):.2f}s", flush=True)


if __name__ == "__main__":
    main()
