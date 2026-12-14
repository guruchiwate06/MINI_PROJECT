"""Independent DR-Train section- and time-blocked inspection protocol check.

Extracts Nyquist-harmonized physical vibration features across all local LRV4306
and LRV4313 accelerometer passes (paired with 1 Hz GPS where present), joins
them to the crosswalk-verified Pittsburgh Light Rail maintenance records across
all layout-backed regions (1, 2, 3, 5, 6, 7, 8; region 4 excluded for missing
layout), and compares random, section-blocked, time-blocked, and jointly
section+time-blocked evaluation with equal-budget recovery.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
import scipy.io
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DEFAULT_FS = {"LRV4306": 1645.0, "LRV4313": 2040.0}
ACC_RE = re.compile(r"^(\d+)_(\d{8})_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)\.mat$")
GPS_RE = re.compile(r"^(\d+)_(\d{8})_(\d+)_(\d+)_(\d+)_(\d+)gps\.mat$")
VIB_FEATURES = [
    "rms",
    "peak_abs",
    "std_dev",
    "kurtosis",
    "skewness",
    "mean_sq_power",
    "crest_factor",
    "psd_200_750_frac",
]


def load_acc_array(path: str) -> np.ndarray | None:
    try:
        d = scipy.io.loadmat(path, squeeze_me=True)
        return np.asarray(d["save_var"]).flatten().astype(np.float64)
    except NotImplementedError:
        with h5py.File(path, "r") as f:
            return np.asarray(f["save_var"]).flatten().astype(np.float64)
    except Exception:
        return None


def load_gps_array(path: str) -> np.ndarray | None:
    try:
        d = scipy.io.loadmat(path, squeeze_me=True)
        arr = np.asarray(d["save_var_gps"], dtype=np.float64)
        return arr if arr.ndim == 2 and arr.shape[1] >= 5 else None
    except NotImplementedError:
        with h5py.File(path, "r") as f:
            arr = np.asarray(f["save_var_gps"], dtype=np.float64)
            return arr if arr.ndim == 2 and arr.shape[1] >= 5 else None
    except Exception:
        return None


def extract_one_pass(task):
    lrv, date_s, pid, region, direction, acc_paths, gps_path = task
    dur_s = None
    mean_speed = np.nan
    max_speed = np.nan
    gps_lat_med = np.nan
    gps_lon_med = np.nan
    has_gps = False
    if gps_path is not None:
        g = load_gps_array(gps_path)
        if g is not None and len(g) >= 2:
            has_gps = True
            d_s = float((g[-1, 4] - g[0, 4]) * 86400.0)
            dur_s = d_s if d_s > 5.0 else float(len(g) - 1)
            mean_speed = float(np.nanmean(g[:, 3]))
            max_speed = float(np.nanmax(g[:, 3]))
            gps_lat_med = float(np.nanmedian(g[:, 1]))
            gps_lon_med = float(np.nanmedian(g[:, 0]))

    chan_feats = []
    eff_fs_list = []
    for p in acc_paths:
        a = load_acc_array(p)
        if a is None:
            continue
        a = a[np.isfinite(a)]
        if len(a) < 256:
            continue
        a = a - np.mean(a)
        fs_hz = float(len(a) / dur_s) if (dur_s is not None and dur_s > 5.0) else DEFAULT_FS[lrv]
        if not (800.0 <= fs_hz <= 4000.0):
            fs_hz = DEFAULT_FS[lrv]
        eff_fs_list.append(fs_hz)

        rms = float(np.sqrt(np.mean(a ** 2)))
        peak = float(np.max(np.abs(a)))
        std = float(np.std(a))
        sq_pow = float(np.mean(a ** 2))
        kurt = float(kurtosis(a, fisher=True))
        sk = float(skew(a))
        crest = float(peak / rms) if rms > 1e-12 else 0.0

        # Physical frequency band fraction in [200, 750] Hz / [0, 750] Hz
        # Upper limit 750 Hz sits strictly below Nyquist for both LRV4306 (~822 Hz) and LRV4313 (~1020 Hz).
        fa = np.abs(np.fft.rfft(a)) ** 2
        freqs = np.fft.rfftfreq(len(a), d=1.0 / fs_hz)
        band_total = float(np.sum(fa[freqs <= 750.0]))
        band_high = float(np.sum(fa[(freqs >= 200.0) & (freqs <= 750.0)]))
        frac = float(band_high / (band_total + 1e-12))

        chan_feats.append(
            {
                "rms": rms,
                "peak_abs": peak,
                "std_dev": std,
                "kurtosis": kurt,
                "skewness": sk,
                "mean_sq_power": sq_pow,
                "crest_factor": crest,
                "psd_200_750_frac": frac,
            }
        )

    if not chan_feats:
        return None
    agg = {k: float(np.nanmean([c[k] for c in chan_feats])) for k in VIB_FEATURES}
    return {
        "pass_uid": f"{lrv}_{date_s}_{pid}_r{region}_d{direction}",
        "lrv": lrv,
        "date": f"{date_s[:4]}-{date_s[4:6]}-{date_s[6:]}",
        "pass_id": pid,
        "region": int(region),
        "direction": int(direction),
        "n_channels_used": len(chan_feats),
        "has_gps": has_gps,
        "gps_duration_s": dur_s if dur_s is not None else np.nan,
        "eff_fs_hz": float(np.median(eff_fs_list)),
        "mean_speed": mean_speed,
        "max_speed": max_speed,
        "gps_lat_med": gps_lat_med,
        "gps_lon_med": gps_lon_med,
        **agg,
    }


def build_feature_table(dr_root: Path, cache_csv: Path, workers: int) -> pd.DataFrame:
    if cache_csv.is_file():
        return pd.read_csv(cache_csv)
    tasks = []
    for lrv in ("LRV4306", "LRV4313"):
        acc_dir = dr_root / lrv / "accelerometer_data"
        gps_dir = dr_root / lrv / "gps_data"
        gps_map = {}
        for fn in os.listdir(gps_dir):
            m = GPS_RE.match(fn)
            if m:
                gps_map[(m.group(2), f"{m.group(3)}_{m.group(4)}", int(m.group(5)), int(m.group(6)))] = str(gps_dir / fn)
        pass_acc = {}
        for fn in sorted(os.listdir(acc_dir)):
            m = ACC_RE.match(fn)
            if not m:
                continue
            ch = int(m.group(7))
            if ch not in (1, 2, 3, 4, 5):
                continue
            key = (m.group(2), f"{m.group(3)}_{m.group(4)}", int(m.group(5)), int(m.group(6)))
            pass_acc.setdefault(key, []).append(str(acc_dir / fn))
        for key, paths in sorted(pass_acc.items()):
            date_s, pid, region, direction = key
            tasks.append((lrv, date_s, pid, region, direction, paths, gps_map.get(key)))

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, res in enumerate(ex.map(extract_one_pass, tasks), 1):
            if res is not None:
                rows.append(res)
            if i % 250 == 0:
                print(f"Extracted {i}/{len(tasks)} DR-Train passes...", flush=True)
    df = pd.DataFrame(rows).sort_values(["date", "region", "lrv", "pass_id"]).reset_index(drop=True)
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    return df


def attach_labels(passes: pd.DataFrame, dr_root: Path, work_mode: str) -> tuple[pd.DataFrame, dict]:
    maint = pd.read_csv(dr_root / "audit_results" / "maintenance_rows_with_crosswalk.csv")
    stations = pd.read_csv(dr_root / "audit_results" / "resolved_station_coordinates.csv").set_index("stop_name").to_dict("index")
    maint["Start Date"] = pd.to_datetime(maint["Start Date"])
    maint["End Date"] = pd.to_datetime(maint["End Date"])
    sub = maint[maint["suitable_for_labels_refined"]].copy()
    if work_mode == "tamping_only":
        sub = sub[sub["work_category"] == "tamping_surfacing"].copy()

    def regions_within_500m(r):
        regs = set()
        for col in ("endpoint_1_match", "endpoint_2_match"):
            val = r[col]
            if pd.isna(val):
                continue
            s_val = str(val)
            if s_val.startswith("interval:"):
                regs.add(2)
            elif s_val in stations and stations[s_val]["dist_to_region_m"] <= 500.0:
                regs.add(int(stations[s_val]["region"]))
        return sorted(regs)

    sub["regions"] = sub.apply(regions_within_500m, axis=1)
    sub = sub[sub["regions"].map(len) > 0].copy()

    # Keep only layout-backed instrumented regions (1,2,3,5,6,7,8); exclude region 4 (no layout CSV)
    df = passes[passes["region"].isin([1, 2, 3, 5, 6, 7, 8])].copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["label"] = 0
    df["near_event"] = False
    for ev in sub.itertuples():
        for reg in ev.regions:
            m_pos = (df["region"] == reg) & (df["dt"] < ev._1) & (df["dt"] >= ev._1 - timedelta(days=60))
            df.loc[m_pos, "label"] = 1
            m_buf = (df["region"] == reg) & (df["dt"] >= ev._1 - timedelta(days=90)) & (df["dt"] <= ev._2 + timedelta(days=90))
            df.loc[m_buf, "near_event"] = True

    clean = df[(df["label"] == 1) | (~df["near_event"])].copy().reset_index(drop=True)
    stats = {
        "work_mode": work_mode,
        "maint_rows_used": int(len(sub)),
        "layout_backed_passes": int(len(df)),
        "ambiguous_buffer_dropped": int(len(df) - len(clean)),
        "retained_rows": int(len(clean)),
        "retained_positives": int(clean["label"].sum()),
        "positive_regions": sorted(clean.loc[clean["label"] == 1, "region"].unique().tolist()),
    }
    return clean, stats


def make_models():
    return {
        "LogReg_C1": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "RF_200": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=4),
        "SVC_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, class_weight="balanced", probability=True, random_state=42)),
        "kNN_5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def eval_predictions(y_true: np.ndarray, y_prob: np.ndarray, label: str, extra: dict) -> dict:
    order = np.argsort(-y_prob)
    n = len(y_true)
    pos_total = int(y_true.sum())
    budget_20 = max(1, int(round(0.20 * n)))
    budget_10 = max(1, int(round(0.10 * n)))
    hits_10 = int(y_true[order[:budget_10]].sum())
    hits_20 = int(y_true[order[:budget_20]].sum())
    return {
        **extra,
        "protocol_slice": label,
        "n_test": int(n),
        "n_pos": pos_total,
        "prevalence": float(pos_total / max(n, 1)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "ap": float(average_precision_score(y_true, y_prob)) if pos_total > 0 else np.nan,
        "balanced_acc_0p5": float(balanced_accuracy_score(y_true, (y_prob >= 0.5).astype(int))) if len(np.unique(y_true)) == 2 else np.nan,
        "top10pct_budget": budget_10,
        "top10pct_hits": hits_10,
        "top10pct_precision": float(hits_10 / budget_10),
        "top20pct_budget": budget_20,
        "top20pct_hits": hits_20,
        "top20pct_precision": float(hits_20 / budget_20),
        "top20pct_recall": float(hits_20 / pos_total) if pos_total > 0 else np.nan,
    }


def run_protocols(df: pd.DataFrame, work_mode: str) -> pd.DataFrame:
    rows = []
    X = df[VIB_FEATURES].to_numpy(dtype=np.float64)
    y = df["label"].to_numpy(dtype=int)

    # 1. Random Stratified 5-fold (literature leaky baseline)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for model_name in make_models():
        oof = np.zeros(len(df), dtype=float)
        for tr_i, te_i in skf.split(X, y):
            clf = make_models()[model_name]
            clf.fit(X[tr_i], y[tr_i])
            oof[te_i] = clf.predict_proba(X[te_i])[:, 1]
        rows.append(eval_predictions(y, oof, "oof_all", {"work_mode": work_mode, "protocol": "random_stratified", "model": model_name}))

    # 2. Section-Blocked (Leave-One-Region-Out across regions with positives and negatives)
    for reg in sorted(df["region"].unique()):
        te_m = df["region"].eq(reg).to_numpy()
        tr_m = ~te_m
        if len(np.unique(y[te_m])) < 2 or len(np.unique(y[tr_m])) < 2:
            continue
        for model_name in make_models():
            clf = make_models()[model_name]
            clf.fit(X[tr_m], y[tr_m])
            p = clf.predict_proba(X[te_m])[:, 1]
            rows.append(eval_predictions(y[te_m], p, f"region_{reg}", {"work_mode": work_mode, "protocol": "section_blocked", "model": model_name}))

    # 3. Time-Blocked (Train <= 2015-06-30, 30-day embargo, Test >= 2015-08-01)
    tr_t = (df["dt"] <= pd.Timestamp("2015-06-30")).to_numpy()
    te_t = (df["dt"] >= pd.Timestamp("2015-08-01")).to_numpy()
    if len(np.unique(y[tr_t])) == 2 and len(np.unique(y[te_t])) == 2:
        for model_name in make_models():
            clf = make_models()[model_name]
            clf.fit(X[tr_t], y[tr_t])
            p = clf.predict_proba(X[te_t])[:, 1]
            rows.append(eval_predictions(y[te_t], p, "future_ge_2015_08", {"work_mode": work_mode, "protocol": "time_blocked", "model": model_name}))

    # 4. Joint Section + Time-Blocked (Unseen region + future >= 2015-08-01, trained <= 2015-06-30 on disjoint regions)
    for reg in sorted(df["region"].unique()):
        te_jt = (df["region"].eq(reg) & (df["dt"] >= pd.Timestamp("2015-08-01"))).to_numpy()
        tr_jt = ((~df["region"].eq(reg)) & (df["dt"] <= pd.Timestamp("2015-06-30"))).to_numpy()
        if te_jt.sum() < 15 or len(np.unique(y[te_jt])) < 2 or len(np.unique(y[tr_jt])) < 2:
            continue
        for model_name in make_models():
            clf = make_models()[model_name]
            clf.fit(X[tr_jt], y[tr_jt])
            p = clf.predict_proba(X[te_jt])[:, 1]
            rows.append(eval_predictions(y[te_jt], p, f"region_{reg}_future", {"work_mode": work_mode, "protocol": "section_and_time_blocked", "model": model_name}))

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dr-root", type=Path, default=Path(r"E:\DR_Train"))
    parser.add_argument("--output", type=Path, default=Path("model_training/followup/dr_train_protocol_evidence"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    # Keep extracted pass table outside git-tracked followup folder or small enough (<250 KB)
    cache_csv = args.output / "dr_train_all_regions_passes.csv"
    passes = build_feature_table(args.dr_root, cache_csv, args.workers)
    print(f"Total passes extracted across Regions 1-8: {len(passes)}, GPS paired: {int(passes['has_gps'].sum())}")

    all_results = []
    label_stats = {}
    for mode in ("all_verified_work", "tamping_only"):
        clean, stats = attach_labels(passes, args.dr_root, mode)
        label_stats[mode] = stats
        print(f"Mode={mode}: retained={len(clean)}, pos={stats['retained_positives']}, regions={stats['positive_regions']}")
        res = run_protocols(clean, mode)
        all_results.append(res)

    results_df = pd.concat(all_results, ignore_index=True)
    summary_df = results_df.groupby(["work_mode", "protocol", "model"], as_index=False)[
        ["n_test", "n_pos", "prevalence", "roc_auc", "ap", "balanced_acc_0p5", "top10pct_precision", "top20pct_precision", "top20pct_recall"]
    ].mean()

    results_df.to_csv(args.output / "per_slice_results.csv", index=False)
    summary_df.to_csv(args.output / "summary.csv", index=False)

    protocol_meta = {
        "dr_root": str(args.dr_root),
        "completeness_note": "Local DR-Train copy holds 5,500+5,500 accel files (1,651 unique passes, 1,394 with GPS) across regions 1-8 (~36.6% of canonical Zenodo).",
        "sampling_rate_finding": {
            "LRV4306_median_eff_fs_hz": float(passes.loc[passes["lrv"] == "LRV4306", "eff_fs_hz"].median()),
            "LRV4313_median_eff_fs_hz": float(passes.loc[passes["lrv"] == "LRV4313", "eff_fs_hz"].median()),
            "harmonization": "PSD band energy computed over physical [200, 750] Hz / [0, 750] Hz below both LRVs' Nyquist limits using per-pass GPS duration or LRV empirical median.",
        },
        "region_4_excluded": "Region 4 (82 passes) lacks a ground-truth rail layout CSV and has zero resolved maintenance records; excluded from protocol runs.",
        "label_stats": label_stats,
        "camera_and_fresh_validation_requirements": {
            "same_task_camera_transfer": "Not runnable on DR-Train: zero camera images exist in DR-Train and targets are coarse 60-day region-level retrospective maintenance windows rather than surveyed point anomalies.",
            "genuinely_fresh_validation": "Independent prospective confirmation requires freezing model, threshold, and mapping on historical data before opening a newly reserved corridor or future maintenance log lockbox.",
        },
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.glob("*.csv"))},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol_meta, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    print(summary_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
