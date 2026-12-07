"""Matched Rail-VIVID Visual-Control, Late-Fusion, and Correspondence Negative Control Study.

Evaluates:
1. Frozen DINOv2-small global embedding mean-pooling (no coordinates as features) with train-only
   StandardScaler + fixed C=1 class-balanced LogisticRegression + validation-only temperature scaling.
2. Quality-only separate control (mean frame brightness & sharpness log-Laplacian variance).
3. Pre-existing Random Forest vibration baselines (seeds 42-44 across Folds 1-3 from 13f1342).
4. Late fusion of calibrated probabilities:
   - Validation-selected RF weight w in [0, 0.25, 0.5, 0.75, 1.0] maximizing validation AP (ties favor RF).
   - Fixed 50:50 fusion (w = 0.5).
5. Correspondence negative control on held-out test:
   - Inference-time deterministic circular shift within each run (k = N // 2, strictly in [N/3, 2N/3])
     over chainage-ordered rows, reassigning each complete camera feature bag while keeping window_id,
     label, RF vibration probability, bag count/multiset, split, and spatial coverage fixed.
   - Evaluates unchanged visual classifiers, calibration, fusion weights, and validation-only <=1 FA/km thresholds.

All outputs remain local in `model_training/reports/visual_control_study/` for review.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from railvivid.common import file_hash, fingerprint, read_json, utc_now, write_csv, write_json
from railvivid.dataset import VisionStore
from railvivid.metrics import classification_metrics, event_metrics, fit_temperature, select_threshold

DATA_ROOT = root / "artifacts" / "railvivid_v1"
EXPERIMENTS_ROOT = root / "artifacts" / "experiments"
REPORT_DIR = root / "reports" / "visual_control_study"

SPLITS = {
    1: "c66b7fbb67e3fe83bdcf",
    2: "e65a6d0218225393649e",
    3: "0753246cb9b162e1b58e",
}
SEEDS = (42, 43, 44)
WEIGHT_GRID = [1.0, 0.75, 0.5, 0.25, 0.0]  # descending order so strict '>' breaks ties in favor of RF
EVAL_SETTINGS = {
    "threshold": "false_alarm_budget",
    "false_alarm_budget_per_km": 1.0,
    "event_tolerance_m": 10.0,
    "event_merge_gap_m": 5.0,
    "ece_bins": 10,
}


def verify_split(fold: int, split_dir_name: str) -> tuple[pd.DataFrame, dict, str]:
    sd = DATA_ROOT / "splits" / split_dir_name
    info = read_json(sd / "READY.json")
    manifest_path = sd / "manifest.csv"
    actual_sha = file_hash(manifest_path)
    if actual_sha != info["manifest_sha256"]:
        raise RuntimeError(f"Split manifest SHA256 mismatch on Fold {fold}: {actual_sha}")
    df = pd.read_csv(manifest_path, keep_default_na=False)
    df["candidate_frame_ids"] = df.candidate_frame_ids.map(json.loads)
    df["candidate_offsets_m"] = df.candidate_offsets_m.map(json.loads)
    return df, info, actual_sha


def verify_rf_run(fold: int, seed: int, val_manifest: pd.DataFrame, test_manifest: pd.DataFrame, split_fp: str) -> dict:
    rf_dir = EXPERIMENTS_ROOT / f"fold{fold}_rf_s{seed}"
    done = read_json(rf_dir / "DONE.json")
    forest_path = rf_dir / "forest.joblib"
    if file_hash(forest_path) != done["checkpoint_sha256"]:
        raise RuntimeError(f"RF checkpoint hash mismatch: {rf_dir}")
    prov = read_json(rf_dir / "evaluations" / "test_clean" / "provenance.json")
    if prov["split_fingerprint"] != split_fp:
        raise RuntimeError(f"RF split fingerprint mismatch: {rf_dir}")
    pred_path = rf_dir / "evaluations" / "test_clean" / "predictions.csv"
    actual_pred_sha = file_hash(pred_path)
    if actual_pred_sha == prov["predictions_sha256"]:
        pred_sha_mode = "exact"
    else:
        import hashlib
        crlf_sha = hashlib.sha256(pred_path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
        if crlf_sha != prov["predictions_sha256"]:
            raise RuntimeError(f"RF test predictions hash mismatch: {rf_dir}")
        pred_sha_mode = "crlf_normalized_in_git"

    vp = pd.read_csv(rf_dir / "validation_predictions.csv")
    tp = pd.read_csv(pred_path)
    cal = read_json(rf_dir / "calibration.json")

    if list(vp.window_id) != list(val_manifest.window_id) or not np.array_equal(vp.label.to_numpy(), val_manifest.label.to_numpy()):
        raise RuntimeError(f"RF validation cohort mismatch on fold {fold} seed {seed}")
    if list(tp.window_id) != list(test_manifest.window_id) or not np.array_equal(tp.label.to_numpy(), test_manifest.label.to_numpy()):
        raise RuntimeError(f"RF test cohort mismatch on fold {fold} seed {seed}")

    return {
        "rf_dir": str(rf_dir),
        "checkpoint_sha256": done["checkpoint_sha256"],
        "predictions_sha256": prov["predictions_sha256"],
        "predictions_sha256_disk": actual_pred_sha,
        "predictions_sha256_mode": pred_sha_mode,
        "cohort_fingerprint": prov["cohort_fingerprint"],
        "archived_calibration": cal,
        "val": vp,
        "test": tp,
    }


def pool_features(df: pd.DataFrame, store: VisionStore) -> tuple[np.ndarray, np.ndarray]:
    emb_rows = []
    qual_rows = []
    for fids in df["candidate_frame_ids"]:
        if not fids:
            raise RuntimeError("Empty candidate_frame_ids encountered in paired manifest")
        ids = [store.lookup[fid] for fid in fids]
        emb_rows.append(np.asarray(store.features[ids], dtype=np.float64).mean(axis=0))
        qual_rows.append(np.asarray(store.quality[ids], dtype=np.float64).mean(axis=0))
    return np.vstack(emb_rows), np.vstack(qual_rows)


def fit_logistic_model(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray) -> dict:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_va_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42, solver="lbfgs")
    clf.fit(X_tr_s, y_train)
    if (clf.n_iter_ >= clf.max_iter).any():
        raise RuntimeError(f"LogisticRegression did not converge within max_iter={clf.max_iter}: {clf.n_iter_}")

    val_logits = clf.decision_function(X_va_s)
    test_logits = clf.decision_function(X_te_s)
    temp = fit_temperature(y_val, val_logits)
    val_prob = expit(val_logits / temp)
    test_prob = expit(test_logits / temp)
    return {
        "scaler": scaler,
        "clf": clf,
        "n_iter": int(clf.n_iter_[0]),
        "temperature": float(temp),
        "val_logits": val_logits,
        "test_logits": test_logits,
        "val_prob": val_prob,
        "test_prob": test_prob,
    }


def circular_bag_shift_test(
    test_df: pd.DataFrame,
    X_vis_test: np.ndarray,
    X_qual_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[dict], dict]:
    n_total = len(test_df)
    X_vis_perm = np.empty_like(X_vis_test)
    X_qual_perm = np.empty_like(X_qual_test)
    displacements_m = []
    run_diagnostics = []

    work = test_df[["window_id", "run_id", "chainage_m", "start_idx", "candidate_frame_ids"]].copy()
    work["orig_pos"] = np.arange(n_total)

    src_map = np.full(n_total, -1, dtype=int)
    for run_id, g in work.groupby("run_id", sort=True):
        g_sorted = g.sort_values(["chainage_m", "start_idx", "window_id"], kind="mergesort")
        orig_indices = g_sorted["orig_pos"].to_numpy()
        n = len(orig_indices)
        k = n // 2
        if not (max(1, n // 3) <= k <= (2 * n) // 3):
            raise RuntimeError(f"Invalid circular shift k={k} for run {run_id} (N={n})")
        src_indices = np.roll(orig_indices, shift=-k)  # row i gets complete camera bag from (i + k) mod N
        for dst_idx, src_idx in zip(orig_indices, src_indices):
            src_map[dst_idx] = src_idx
            X_vis_perm[dst_idx] = X_vis_test[src_idx]
            X_qual_perm[dst_idx] = X_qual_test[src_idx]
            disp = abs(float(work.iloc[src_idx]["chainage_m"]) - float(work.iloc[dst_idx]["chainage_m"]))
            displacements_m.append(disp)
        run_diagnostics.append({
            "run_id": run_id,
            "rows": int(n),
            "circular_shift_rows": int(k),
            "shift_fraction": round(float(k / n), 4),
            "zero_self_mapping": bool((orig_indices != src_indices).all()),
        })

    if (src_map < 0).any() or len(set(src_map.tolist())) != n_total:
        raise RuntimeError("Permutation map is not a bijection over test rows")

    # Verify bag multiset & bag counts preserved across the partition
    orig_bags_sorted = sorted(tuple(b) for b in test_df["candidate_frame_ids"])
    perm_bags_sorted = sorted(tuple(test_df.iloc[s]["candidate_frame_ids"]) for s in src_map)
    if orig_bags_sorted != perm_bags_sorted:
        raise RuntimeError("Camera feature bag multiset changed under circular reassignment")

    disp_arr = np.asarray(displacements_m, dtype=float)
    quantiles = {
        "n_rows": int(n_total),
        "zero_self_mapping_all_runs": all(r["zero_self_mapping"] for r in run_diagnostics),
        "bag_multiset_preserved": True,
        "displacement_m_min": float(np.min(disp_arr)),
        "displacement_m_p10": float(np.percentile(disp_arr, 10)),
        "displacement_m_p25": float(np.percentile(disp_arr, 25)),
        "displacement_m_median": float(np.percentile(disp_arr, 50)),
        "displacement_m_mean": float(np.mean(disp_arr)),
        "displacement_m_p75": float(np.percentile(disp_arr, 75)),
        "displacement_m_p90": float(np.percentile(disp_arr, 90)),
        "displacement_m_max": float(np.max(disp_arr)),
        "per_run": run_diagnostics,
    }
    return X_vis_perm, X_qual_perm, run_diagnostics, quantiles


def eval_row(
    fold: int,
    seed: int | str,
    model_name: str,
    evaluation_mode: str,
    rf_weight: float | None,
    val_df: pd.DataFrame,
    val_prob: np.ndarray,
    test_df: pd.DataFrame,
    test_prob: np.ndarray,
    sites: pd.DataFrame,
    threshold: float,
    threshold_policy: str,
    temperature: float | None,
    cohort_fp: str,
    split_fp: str,
    extra: dict | None = None,
) -> dict:
    v_frame = val_df.copy()
    v_frame["probability"] = np.clip(val_prob, 1e-12, 1.0 - 1e-12)
    t_frame = test_df.copy()
    t_frame["probability"] = np.clip(test_prob, 1e-12, 1.0 - 1e-12)

    vm = classification_metrics(v_frame.label, v_frame.probability, threshold, EVAL_SETTINGS["ece_bins"])
    tm = classification_metrics(t_frame.label, t_frame.probability, threshold, EVAL_SETTINGS["ece_bins"])
    ev, _ = event_metrics(t_frame, sites, threshold, EVAL_SETTINGS["event_tolerance_m"], EVAL_SETTINGS["event_merge_gap_m"])
    cm = tm["confusion_matrix"]
    row = {
        "fold": fold,
        "seed": seed,
        "model": model_name,
        "evaluation_mode": evaluation_mode,
        "rf_weight": rf_weight,
        "temperature": temperature,
        "threshold_policy": threshold_policy,
        "threshold": float(threshold),
        "val_ap": vm["average_precision"],
        "val_roc_auc": vm["roc_auc"],
        "val_brier": vm["brier"],
        "test_ap": tm["average_precision"],
        "test_brier": tm["brier"],
        "test_roc_auc": tm["roc_auc"],
        "test_f1": tm["f1"],
        "test_precision": tm["precision"],
        "test_recall": tm["recall"],
        "test_window_tp_hits": int(cm[1][1]),
        "test_window_fp": int(cm[0][1]),
        "test_event_tp": int(ev["true_positive_events"]),
        "test_event_fp": int(ev["false_positive_events"]),
        "test_event_fn": int(ev["false_negative_events"]),
        "test_event_total": int(ev["covered_site_traversals"]),
        "test_event_recall": ev["event_recall"],
        "test_evaluated_distance_km": ev["evaluated_distance_km"],
        "test_false_alarms_per_km": ev["false_alarms_per_km"],
        "observations": int(tm["observations"]),
        "positives": int(tm["positive"]),
        "split_fingerprint": split_fp,
        "cohort_fingerprint": cohort_fp,
    }
    if extra:
        row.update(extra)
    return row


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    vision_dir = DATA_ROOT / "vision" / "278cf8c9dd03df3b88ae"
    store = VisionStore(vision_dir, expected_dim=384)
    sites = pd.read_csv(DATA_ROOT / "sites.csv")

    vision_checksums = {
        "cache_fingerprint": store.meta["cache_fingerprint"],
        "frames_csv_sha256": file_hash(vision_dir / "frames.csv"),
        "embeddings_npy_sha256": file_hash(vision_dir / "embeddings.npy"),
        "quality_npy_sha256": file_hash(vision_dir / "quality.npy"),
    }

    provenance_log = {
        "created": utc_now(),
        "scope": "Matched visual-control study (exploratory paired Rail-VIVID splits); no coordinate inputs to visual classifier; true cone masking pending (raw images absent)",
        "vision_cache": vision_checksums,
        "event_rule_note": "Used repo railvivid.metrics.event_metrics (tolerance=10m, merge_gap=5m) + validation-only <=1.0 FA/km select_threshold; commit cbd4e6a / bounded-chainage-v1 not present in repository.",
        "folds": {},
    }

    main_rows = []
    shift_rows = []

    for fold, split_short in SPLITS.items():
        manifest, split_info, manifest_sha = verify_split(fold, split_short)
        split_fp = split_info["split_fingerprint"]

        train_m = manifest.loc[manifest.partition.eq("train") & manifest.eligible_supervised.astype(bool)].reset_index(drop=True)
        val_m = manifest.loc[manifest.partition.eq("validation")].reset_index(drop=True)
        test_m = manifest.loc[manifest.partition.eq("test")].reset_index(drop=True)

        print(f"\n=== Fold {fold} ({split_short}) | train_sup={len(train_m)} val={len(val_m)} test={len(test_m)} ===", flush=True)
        X_vis_tr, X_qual_tr = pool_features(train_m, store)
        X_vis_va, X_qual_va = pool_features(val_m, store)
        X_vis_te, X_qual_te = pool_features(test_m, store)

        y_tr = train_m.label.to_numpy(dtype=int)
        y_va = val_m.label.to_numpy()
        test_cohort_fp = fingerprint(sorted(test_m.window_id.tolist()))

        # Fit deterministic C=1 class-balanced Logistic Regression (DINOv2 global mean & Quality-only)
        vis_fit = fit_logistic_model(X_vis_tr, y_tr, X_vis_va, y_va, X_vis_te)
        qual_fit = fit_logistic_model(X_qual_tr, y_tr, X_qual_va, y_va, X_qual_te)

        # Validation-only <=1 FA/km thresholds for standalone vision & quality controls
        v_vis_df = val_m.copy()
        v_vis_df["probability"] = vis_fit["val_prob"]
        thr_vis = select_threshold(v_vis_df, sites, EVAL_SETTINGS)

        v_qual_df = val_m.copy()
        v_qual_df["probability"] = qual_fit["val_prob"]
        thr_qual = select_threshold(v_qual_df, sites, EVAL_SETTINGS)

        # Circular correspondence negative control on test
        X_vis_shift, X_qual_shift, _, shift_quantiles = circular_bag_shift_test(test_m, X_vis_te, X_qual_te)
        vis_shift_logits = vis_fit["clf"].decision_function(vis_fit["scaler"].transform(X_vis_shift))
        vis_shift_prob = expit(vis_shift_logits / vis_fit["temperature"])
        qual_shift_logits = qual_fit["clf"].decision_function(qual_fit["scaler"].transform(X_qual_shift))
        qual_shift_prob = expit(qual_shift_logits / qual_fit["temperature"])

        fold_prov = {
            "split_fingerprint": split_fp,
            "manifest_sha256": manifest_sha,
            "test_cohort_fingerprint": test_cohort_fp,
            "vision_logreg_n_iter": vis_fit["n_iter"],
            "vision_temperature": vis_fit["temperature"],
            "vision_val_1fa_threshold": float(thr_vis),
            "quality_logreg_n_iter": qual_fit["n_iter"],
            "quality_temperature": qual_fit["temperature"],
            "quality_val_1fa_threshold": float(thr_qual),
            "correspondence_shift_quantiles": shift_quantiles,
            "seeds": {},
        }

        for seed in SEEDS:
            rf_info = verify_rf_run(fold, seed, val_m, test_m, split_fp)
            vp_rf = rf_info["val"]
            tp_rf = rf_info["test"]

            p_rf_va = vp_rf.probability.to_numpy(dtype=float)
            p_rf_te = tp_rf.probability.to_numpy(dtype=float)

            # 1) RF under archived max_f1 threshold & under uniform <=1.0 FA/km rule
            thr_rf_arch = rf_info["archived_calibration"]["threshold"]
            thr_rf_1fa = select_threshold(vp_rf, sites, EVAL_SETTINGS)

            main_rows.append(eval_row(
                fold, seed, "rf_vibration_archived_maxf1", "clean", 1.0,
                vp_rf, p_rf_va, tp_rf, p_rf_te, sites, thr_rf_arch, "archived_max_f1",
                rf_info["archived_calibration"]["temperature"], test_cohort_fp, split_fp,
            ))
            main_rows.append(eval_row(
                fold, seed, "rf_vibration", "clean", 1.0,
                vp_rf, p_rf_va, tp_rf, p_rf_te, sites, thr_rf_1fa, "val_le1_fa_km",
                rf_info["archived_calibration"]["temperature"], test_cohort_fp, split_fp,
            ))

            # 2) Vision-only (DINOv2-small global mean) and Quality-only rows per seed for matched tables
            main_rows.append(eval_row(
                fold, seed, "vision_only_dinov2", "clean", 0.0,
                val_m, vis_fit["val_prob"], test_m, vis_fit["test_prob"], sites, thr_vis, "val_le1_fa_km",
                vis_fit["temperature"], test_cohort_fp, split_fp,
            ))
            main_rows.append(eval_row(
                fold, seed, "quality_only_control", "clean", 0.0,
                val_m, qual_fit["val_prob"], test_m, qual_fit["test_prob"], sites, thr_qual, "val_le1_fa_km",
                qual_fit["temperature"], test_cohort_fp, split_fp,
            ))

            # 3) Late fusion: choose w in [0, .25, .5, .75, 1] by validation AP (ties favor RF)
            best_w = None
            best_ap = -1.0
            grid_aps = {}
            for w in WEIGHT_GRID:
                p_mix_va = w * p_rf_va + (1.0 - w) * vis_fit["val_prob"]
                ap_val = classification_metrics(y_va, p_mix_va)["average_precision"]
                grid_aps[str(w)] = float(ap_val)
                if ap_val > best_ap:
                    best_ap = ap_val
                    best_w = w

            p_fuse_va = best_w * p_rf_va + (1.0 - best_w) * vis_fit["val_prob"]
            p_fuse_te = best_w * p_rf_te + (1.0 - best_w) * vis_fit["test_prob"]
            v_fuse_df = val_m.copy()
            v_fuse_df["probability"] = p_fuse_va
            thr_fuse = select_threshold(v_fuse_df, sites, EVAL_SETTINGS)

            main_rows.append(eval_row(
                fold, seed, "late_fusion_val_selected", "clean", best_w,
                val_m, p_fuse_va, test_m, p_fuse_te, sites, thr_fuse, "val_le1_fa_km",
                None, test_cohort_fp, split_fp,
            ))

            # 4) Fixed 50:50 fusion
            p_50_va = 0.5 * p_rf_va + 0.5 * vis_fit["val_prob"]
            p_50_te = 0.5 * p_rf_te + 0.5 * vis_fit["test_prob"]
            v_50_df = val_m.copy()
            v_50_df["probability"] = p_50_va
            thr_50 = select_threshold(v_50_df, sites, EVAL_SETTINGS)

            main_rows.append(eval_row(
                fold, seed, "late_fusion_50_50", "clean", 0.5,
                val_m, p_50_va, test_m, p_50_te, sites, thr_50, "val_le1_fa_km",
                None, test_cohort_fp, split_fp,
            ))

            # 5) Inference-time feature-bag reassignment on test (unchanged models, calibration, fusion & threshold)
            p_fuse_shift_te = best_w * p_rf_te + (1.0 - best_w) * vis_shift_prob
            p_50_shift_te = 0.5 * p_rf_te + 0.5 * vis_shift_prob

            # Sanity assertion: RF probs & test labels unchanged
            assert np.array_equal(tp_rf.probability.to_numpy(dtype=float), p_rf_te)
            assert np.array_equal(test_m.label.to_numpy(), tp_rf.label.to_numpy())

            shift_rows.append(eval_row(
                fold, seed, "vision_only_dinov2", "inference_feature_bag_reassignment", 0.0,
                val_m, vis_fit["val_prob"], test_m, vis_shift_prob, sites, thr_vis, "val_le1_fa_km",
                vis_fit["temperature"], test_cohort_fp, split_fp,
            ))
            shift_rows.append(eval_row(
                fold, seed, "quality_only_control", "inference_feature_bag_reassignment", 0.0,
                val_m, qual_fit["val_prob"], test_m, qual_shift_prob, sites, thr_qual, "val_le1_fa_km",
                qual_fit["temperature"], test_cohort_fp, split_fp,
            ))
            shift_rows.append(eval_row(
                fold, seed, "late_fusion_val_selected", "inference_feature_bag_reassignment", best_w,
                val_m, p_fuse_va, test_m, p_fuse_shift_te, sites, thr_fuse, "val_le1_fa_km",
                None, test_cohort_fp, split_fp,
            ))
            shift_rows.append(eval_row(
                fold, seed, "late_fusion_50_50", "inference_feature_bag_reassignment", 0.5,
                val_m, p_50_va, test_m, p_50_shift_te, sites, thr_50, "val_le1_fa_km",
                None, test_cohort_fp, split_fp,
            ))

            fold_prov["seeds"][str(seed)] = {
                "rf_checkpoint_sha256": rf_info["checkpoint_sha256"],
                "rf_predictions_sha256": rf_info["predictions_sha256"],
                "rf_val_ap": classification_metrics(y_va, p_rf_va)["average_precision"],
                "rf_weight_grid_val_ap": grid_aps,
                "selected_rf_weight": best_w,
                "thr_rf_val_le1": float(thr_rf_1fa),
                "thr_fusion_val_selected": float(thr_fuse),
                "thr_fusion_50_50": float(thr_50),
            }

            print(
                f"  Seed {seed}: w*={best_w} | Val AP(RF={fold_prov['seeds'][str(seed)]['rf_val_ap']:.4f}, Vis={classification_metrics(y_va, vis_fit['val_prob'])['average_precision']:.4f}) | "
                f"Test AP -> RF={classification_metrics(test_m.label, p_rf_te)['average_precision']:.4f}, "
                f"Vis={classification_metrics(test_m.label, vis_fit['test_prob'])['average_precision']:.4f} "
                f"(Shifted={classification_metrics(test_m.label, vis_shift_prob)['average_precision']:.4f}), "
                f"Fuse(w*)={classification_metrics(test_m.label, p_fuse_te)['average_precision']:.4f} "
                f"(Shifted={classification_metrics(test_m.label, p_fuse_shift_te)['average_precision']:.4f}), "
                f"Fuse50={classification_metrics(test_m.label, p_50_te)['average_precision']:.4f} "
                f"(Shifted={classification_metrics(test_m.label, p_50_shift_te)['average_precision']:.4f})",
                flush=True,
            )

        provenance_log["folds"][str(fold)] = fold_prov

    df_main = pd.DataFrame(main_rows)
    df_shift = pd.DataFrame(shift_rows)
    df_all = pd.concat([df_main, df_shift], ignore_index=True)

    # Compute paired clean vs shifted deltas
    clean_sub = df_main.set_index(["fold", "seed", "model"])
    delta_rows = []
    for _, r in df_shift.iterrows():
        c_row = clean_sub.loc[(r["fold"], r["seed"], r["model"])]
        delta_rows.append({
            "fold": int(r["fold"]),
            "seed": int(r["seed"]),
            "model": r["model"],
            "rf_weight": r["rf_weight"],
            "clean_ap": float(c_row["test_ap"]),
            "shifted_ap": float(r["test_ap"]),
            "delta_ap": float(r["test_ap"] - c_row["test_ap"]),
            "clean_brier": float(c_row["test_brier"]),
            "shifted_brier": float(r["test_brier"]),
            "delta_brier": float(r["test_brier"] - c_row["test_brier"]),
            "clean_roc_auc": float(c_row["test_roc_auc"]),
            "shifted_roc_auc": float(r["test_roc_auc"]),
            "delta_roc_auc": float(r["test_roc_auc"] - c_row["test_roc_auc"]),
            "clean_event_recall": float(c_row["test_event_recall"]),
            "shifted_event_recall": float(r["test_event_recall"]),
            "delta_event_recall": float(r["test_event_recall"] - c_row["test_event_recall"]),
            "clean_fa_per_km": float(c_row["test_false_alarms_per_km"]),
            "shifted_fa_per_km": float(r["test_false_alarms_per_km"]),
            "delta_fa_per_km": float(r["test_false_alarms_per_km"] - c_row["test_false_alarms_per_km"]),
        })
    df_deltas = pd.DataFrame(delta_rows)

    write_csv(REPORT_DIR / "clean_vs_models_per_fold_seed.csv", df_main)
    write_csv(REPORT_DIR / "feature_bag_reassignment_per_fold_seed.csv", df_shift)
    write_csv(REPORT_DIR / "feature_bag_reassignment_deltas.csv", df_deltas)
    write_csv(REPORT_DIR / "all_study_results.csv", df_all)
    write_json(REPORT_DIR / "provenance_and_diagnostics.json", provenance_log)

    print("\n=== AGGREGATE CLEAN TEST SUMMARY (MEAN +/- STD OVER 9 FOLDxSEED ROWS) ===", flush=True)
    agg_clean = df_main.groupby("model")[["test_ap", "test_brier", "test_roc_auc", "test_event_recall", "test_false_alarms_per_km"]].agg(["mean", "std"])
    print(agg_clean.round(4).to_string(), flush=True)

    print("\n=== AGGREGATE REASSIGNED-BAG DELTAS (MEAN +/- STD OVER 9 FOLDxSEED ROWS) ===", flush=True)
    agg_delta = df_deltas.groupby("model")[["clean_ap", "shifted_ap", "delta_ap", "delta_brier", "delta_roc_auc", "delta_event_recall", "delta_fa_per_km"]].agg(["mean", "std"])
    print(agg_delta.round(4).to_string(), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
