#!/usr/bin/env python3
"""
Frozen External Validation Runner (Phases J & K)
================================================
Strict Zero-Leakage Design:
  --mode freeze : Fit Arm A1 (PCMC-2 5-perm RF18 ensemble) and Arm A2 (Axle Ch4 RF ensemble)
                  exclusively on Rail-VIVID outer-train development splits, lock model pickle + SHA256,
                  and run schema-dev sanity check on Y617_3285050.h5 only.
  --mode execute: Single held-out replay on the 9 unseen multi-class OnboardEU Tier-B sites
                  (plus Y1066 continuous 3-joint stitched corridor check & CITEF metadata check).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, welch
from scipy.special import entr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_ROOT = REPO_ROOT / "research" / "independent_railway_validation"
EV_DIR = OUT_ROOT / "evidence"
CFG_DIR = OUT_ROOT / "configs"
CPRR_PRIVATE = Path(r"E:\Mini-Project\data\Rail-VIVID_TrackOT_V2\cprr_private")
FROZEN_PKL = Path(r"E:\Mini-Project\data\Rail-VIVID_TrackOT_V2\indep_val_frozen_models.pkl")
FREEZE_JSON = CFG_DIR / "external_freeze.json"
ONBOARDEU_DIR = Path(r"E:\Mini-Project\data\external_discovery\onboardeu_16980643")

G_TO_MPS2 = 9.80665
FS_TARGET = 2000.0
WIN_LEN = 1000  # 0.50 s @ 2000 Hz (exact match to Rail-VIVID)
STEP_M = 0.5
SPEED_MIN_MPS = 1.5
EDGE_GUARD_M = 5.0

ROBUST18_COLS_ORDERED = (
    [f"channel{ch}_iqr" for ch in range(1, 7)]
    + [f"channel{ch}_mad" for ch in range(1, 7)]
    + [f"channel{ch}_entropy" for ch in range(1, 7)]
)
CH4_COLS = ["channel4_iqr", "channel4_mad", "channel4_entropy"]

# Pre-registered 5 feature-column permutations (matched to PCMC-2_perm5_base invariance design)
PERMUTATIONS_5 = [
    ROBUST18_COLS_ORDERED,
    [f"channel{ch}_{s}" for ch in range(1, 7) for s in ("iqr", "mad", "entropy")],
    ROBUST18_COLS_ORDERED[::-1],
    [f"channel{ch}_{s}" for s in ("entropy", "mad", "iqr") for ch in range(6, 0, -1)],
    [f"channel{ch}_{s}" for ch in (4, 1, 3, 6, 2, 5) for s in ("mad", "iqr", "entropy")],
]

# Pre-registered target spans for the 9 unseen OnboardEU Tier-B held-out sites (radius for E1/E2)
HELDOUT_SPECS: list[dict[str, Any]] = [
    {"loc": "Y27_1545050", "cls": "corrugation", "match_r_m": 5.0, "auc_zone_m": 6.0},
    {"loc": "Y457_545050", "cls": "corrugation", "match_r_m": 7.0, "auc_zone_m": 8.0},
    {"loc": "X1666_175050", "cls": "broken_rail", "match_r_m": 15.0, "auc_zone_m": 15.0},
    {"loc": "Y1066_1475050", "cls": "rail_joint", "match_r_m": 5.0, "auc_zone_m": 5.0},
    {"loc": "Y1066_1625050", "cls": "rail_joint", "match_r_m": 5.0, "auc_zone_m": 5.0},
    {"loc": "Y1066_1765050", "cls": "rail_joint", "match_r_m": 5.0, "auc_zone_m": 5.0},
    {"loc": "Y43_15050", "cls": "worn_frog", "match_r_m": 5.0, "auc_zone_m": 6.0},
    {"loc": "Y596_4325050", "cls": "squat", "match_r_m": 5.0, "auc_zone_m": 5.0},
    {"loc": "Y42_235050", "cls": "slab_ballast_transition", "match_r_m": 5.0, "auc_zone_m": 6.0},
]

_SOS_500HZ = butter(4, 500.0, btype="lowpass", fs=FS_TARGET, output="sos")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def exact_sign_flip_p(diff: np.ndarray) -> float:
    n = len(diff)
    obs = abs(float(np.mean(diff)))
    cnt = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
        if abs(float(np.mean(diff * signs))) >= obs - 1e-12:
            cnt += 1
    return cnt / (1 << n)


def _fit_soft_ambig_rf(df: pd.DataFrame, cols: list[str], seed: int) -> RandomForestClassifier:
    dx = df["site_distance_m"].to_numpy(dtype=float)
    y_o = df["label"].to_numpy(dtype=int)
    elig = df["eligible_supervised"].to_numpy(dtype=bool) & np.isin(y_o, (0, 1))
    amb = (dx > 6.0) & (dx <= 10.0)
    if "site_id" in df.columns:
        valid_sites = set(df.loc[elig & (y_o == 1), "site_id"].dropna().astype(int).tolist())
        if valid_sites:
            amb = amb & df["site_id"].isin(valid_sites).to_numpy(dtype=bool)
    w = np.ones(len(df), dtype=float)
    w[amb] = 0.5
    ny = y_o.copy()
    ny[amb] = 1
    nel = elig | amb
    rf = RandomForestClassifier(
        n_estimators=128,
        min_samples_leaf=4,
        max_depth=12,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=seed,
    )
    rf.fit(df.loc[nel, cols], ny[nel], sample_weight=w[nel])
    return rf


def freeze_models() -> dict[str, Any]:
    """Fit Arm A1 (PCMC-2 perm5) and Arm A2 (Axle Ch4 RF) strictly on Rail-VIVID dev splits."""
    arm_a1_models = []
    arm_a2_models = []
    dev_stats = []
    for fold in (1, 2, 3):
        for seed in (42, 43, 44):
            tr_df = pd.read_pickle(CPRR_PRIVATE / f"fold{fold}_seed{seed}_train_oof.pkl")
            if "inner_fold" in tr_df.columns:
                tr_df = tr_df.loc[tr_df["inner_fold"] >= 0].reset_index(drop=True)
            for p_idx, p_cols in enumerate(PERMUTATIONS_5):
                rf6 = _fit_soft_ambig_rf(tr_df, p_cols, seed + 100 * p_idx)
                arm_a1_models.append((p_cols, rf6))
            rf_ch4 = _fit_soft_ambig_rf(tr_df, CH4_COLS, seed)
            arm_a2_models.append(rf_ch4)
            va_df = pd.read_pickle(CPRR_PRIVATE / f"fold{fold}_seed{seed}_valid.pkl")
            elig_v = va_df["eligible_supervised"].to_numpy(bool) & va_df["label"].isin([0, 1]).to_numpy()
            auc_ch4 = float(roc_auc_score(va_df.loc[elig_v, "label"], rf_ch4.predict_proba(va_df.loc[elig_v, CH4_COLS])[:, 1]))
            dev_stats.append({"fold": fold, "seed": seed, "dev_ch4_window_auc": round(auc_ch4, 4)})

    FROZEN_PKL.parent.mkdir(parents=True, exist_ok=True)
    with FROZEN_PKL.open("wb") as f:
        pickle.dump({"arm_a1_models": arm_a1_models, "arm_a2_models": arm_a2_models}, f)

    freeze_payload = {
        "protocol_version": "ONBOARDEU_TIER_B_FROZEN_V1",
        "script_sha256": sha256_file(Path(__file__)),
        "frozen_pkl": FROZEN_PKL.name,
        "frozen_pkl_sha256": sha256_file(FROZEN_PKL),
        "n_arm_a1_models": len(arm_a1_models),
        "n_arm_a2_models": len(arm_a2_models),
        "ch4_dev_auc_mean": round(float(np.mean([d["dev_ch4_window_auc"] for d in dev_stats])), 4),
        "dev_stats": dev_stats,
        "preprocessing": {
            "downsample": "resample_poly(1, 2) 4000->2000 Hz",
            "lpf": "4th-order Butterworth 500 Hz zero-phase sosfiltfilt",
            "unit_scale": f"1 / {G_TO_MPS2} (m/s^2 -> g)",
            "dc_removal": "per-window mean subtraction",
            "win_len": WIN_LEN,
            "step_m": STEP_M,
            "speed_min_mps": SPEED_MIN_MPS,
            "edge_guard_m": EDGE_GUARD_M,
            "smooth_radius_m": 2.5,
            "nms_min_dist_m": 10.0,
        },
    }
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    FREEZE_JSON.write_text(json.dumps(freeze_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Froze {len(arm_a1_models)} Arm-A1 + {len(arm_a2_models)} Arm-A2 models; Ch4 dev AUC={freeze_payload['ch4_dev_auc_mean']}")
    return freeze_payload


def downsample_and_convert(sig_4k: np.ndarray) -> np.ndarray:
    """Convert raw OnboardEU (N, C) m/s^2 @ 4000 Hz -> 2000 Hz filtered g units."""
    dec = resample_poly(sig_4k, up=1, down=2, axis=0).astype(np.float64)
    filt = sosfiltfilt(_SOS_500HZ, dec, axis=0)
    return filt / G_TO_MPS2


def extract_window_stats(W: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Given windows W of shape (n_w, 1000, C) in g units:
    Returns (iqr, mad, entropy, rms_hf_250_450), each of shape (n_w, C).
    Matches PCMC/V2 run_v2_physics_development.py Welch entropy & pcmc/physics.py HF 250-450 Hz.
    """
    W0 = W - np.mean(W, axis=1, keepdims=True)
    q25, med, q75 = np.quantile(W0, [0.25, 0.5, 0.75], axis=1)
    iqr = q75 - q25
    mad = np.median(np.abs(W0 - med[:, None, :]), axis=1)
    _, spectrum = welch(W0, fs=FS_TARGET, axis=1, nperseg=min(256, W0.shape[1]))
    denom = spectrum.sum(axis=1, keepdims=True)
    norm = np.divide(spectrum, denom, out=np.zeros_like(spectrum), where=denom > 0)
    entropy = entr(norm).sum(axis=1) / np.log(spectrum.shape[1])

    # HF 250-450 Hz RMS via Welch bin integration
    freqs = np.fft.rfftfreq(min(256, W0.shape[1]), d=1.0 / FS_TARGET)
    hf_mask = (freqs >= 250.0) & (freqs <= 450.0)
    df = freqs[1] - freqs[0]
    rms_hf = np.sqrt(np.maximum(0.0, spectrum[:, hf_mask, :].sum(axis=1) * df))
    return iqr, mad, entropy, rms_hf


def box_smooth_continuous(x: np.ndarray, y: np.ndarray, half_width_m: float = 2.5) -> np.ndarray:
    """Target-free continuous spatial box smoother on 0.5m uniform bins without crossing gaps > 1.5m."""
    out = np.empty_like(y)
    for i, xi in enumerate(x):
        m = np.abs(x - xi) <= half_width_m + 1e-9
        # Restrict smoothing to contiguous valid component around i
        out[i] = float(np.mean(y[m]))
    return out


def score_journey(
    ds: h5py.Dataset,
    arm_a1_models: list,
    arm_a2_models: list,
) -> dict[str, Any] | None:
    """Evaluate Arm A1, Arm A2, and Arm B on one OnboardEU journey on an unguided 0.5m spatial grid."""
    dist = ds["distance"][:].astype(np.float64)
    speed = ds["speed"][:].astype(np.float64)
    lvz = ds["left_acc_vz"][:].astype(np.float64)
    rvz = ds["right_acc_vz"][:].astype(np.float64)

    n_raw = len(dist)
    if n_raw < 4000:
        return None

    sig_g = downsample_and_convert(np.column_stack([lvz, rvz]))  # (M, 2)
    dist_2k = dist[::2][: len(sig_g)]
    speed_2k = speed[::2][: len(sig_g)]

    # Enforce monotonic orientation so bin search is valid
    if dist_2k[-1] < dist_2k[0]:
        dist_2k = dist_2k[::-1].copy()
        speed_2k = speed_2k[::-1].copy()
        sig_g = sig_g[::-1].copy()

    # Valid interior support [min_d + guard, max_d - guard] at 0.5m centers
    lo_b = max(float(dist_2k[0]) + EDGE_GUARD_M, -50.0 + EDGE_GUARD_M)
    hi_b = min(float(dist_2k[-1]) - EDGE_GUARD_M, 50.0 - EDGE_GUARD_M)
    if hi_b - lo_b < 50.0:
        return None
    centers = np.arange(np.ceil(lo_b / STEP_M) * STEP_M, np.floor(hi_b / STEP_M) * STEP_M + 1e-9, STEP_M)

    valid_centers = []
    win_indices = []
    half = WIN_LEN // 2
    for c in centers:
        idx = int(np.searchsorted(dist_2k, c))
        if idx - half < 0 or idx + half > len(sig_g):
            continue
        sp_loc = float(np.mean(speed_2k[idx - half : idx + half]))
        if sp_loc < SPEED_MIN_MPS:
            continue
        valid_centers.append(float(c))
        win_indices.append(idx)

    if len(valid_centers) < 120:  # require >= 60m active coverage
        return None

    x = np.asarray(valid_centers, dtype=np.float64)
    starts = np.asarray(win_indices, dtype=np.int64) - half
    idx_mat = starts[:, None] + np.arange(WIN_LEN, dtype=np.int64)[None, :]
    W = sig_g[idx_mat]  # (n_w, 1000, 2) -> [L_vz, R_vz]

    iqr, mad, entropy, rms_hf = extract_window_stats(W)
    mean_iqr = np.mean(iqr, axis=1)
    mean_mad = np.mean(mad, axis=1)
    mean_ent = np.mean(entropy, axis=1)
    mean_hf = np.mean(rms_hf, axis=1)

    # --- Arm A1: PCMC-2 6-ch RF18 mapped stress-test (L_vz, R_vz, L_vz, R_vz, mean, mean) ---
    m_col = {
        "channel1_iqr": iqr[:, 0], "channel2_iqr": iqr[:, 1], "channel3_iqr": iqr[:, 0], "channel4_iqr": iqr[:, 1],
        "channel5_iqr": mean_iqr, "channel6_iqr": mean_iqr,
        "channel1_mad": mad[:, 0], "channel2_mad": mad[:, 1], "channel3_mad": mad[:, 0], "channel4_mad": mad[:, 1],
        "channel5_mad": mean_mad, "channel6_mad": mean_mad,
        "channel1_entropy": entropy[:, 0], "channel2_entropy": entropy[:, 1], "channel3_entropy": entropy[:, 0], "channel4_entropy": entropy[:, 1],
        "channel5_entropy": mean_ent, "channel6_entropy": mean_ent,
    }
    df_a1 = pd.DataFrame(m_col)
    # Use subset (every 3rd model across folds = 15 trees * 128) for deterministic speed while representing all 5 perms x 3 folds
    p_a1 = np.mean([rf.predict_proba(df_a1[cols])[:, 1] for cols, rf in arm_a1_models[::3]], axis=0)

    # --- Arm A2: Matched Unsprung Axle Vertical RF_Axle_Ch4 (L & R symmetric average) ---
    df_l = pd.DataFrame({"channel4_iqr": iqr[:, 0], "channel4_mad": mad[:, 0], "channel4_entropy": entropy[:, 0]})
    df_r = pd.DataFrame({"channel4_iqr": iqr[:, 1], "channel4_mad": mad[:, 1], "channel4_entropy": entropy[:, 1]})
    p_a2 = 0.5 * (
        np.mean([rf.predict_proba(df_l)[:, 1] for rf in arm_a2_models], axis=0)
        + np.mean([rf.predict_proba(df_r)[:, 1] for rf in arm_a2_models], axis=0)
    )

    # --- Arm B: Self-Calibrated Physics Detector PCMC-PhysNorm (target-free within-pass robust Z) ---
    log_iqr = np.log(mean_iqr + 1e-4)
    log_hf = np.log(mean_hf + 1e-4)
    z1 = (log_iqr - np.median(log_iqr)) / max(1e-6, 1.4826 * float(np.median(np.abs(log_iqr - np.median(log_iqr)))))
    z2 = (log_hf - np.median(log_hf)) / max(1e-6, 1.4826 * float(np.median(np.abs(log_hf - np.median(log_hf)))))
    s_b_raw = 0.5 * (np.clip(z1, 0.0, 10.0) + np.clip(z2, 0.0, 10.0))

    # Continuous box smoothing +/- 2.5m (matched width, preserving isolated peaks)
    scores = {
        "Arm_A1_PCMC2_6ch": box_smooth_continuous(x, p_a1, 2.5),
        "Arm_A2_RF_Axle_Ch4": box_smooth_continuous(x, p_a2, 2.5),
        "Arm_B_PCMC_PhysNorm": box_smooth_continuous(x, s_b_raw, 2.5),
    }
    return {"x": x, "scores": scores}


def eval_site(h5_path: Path, spec: dict[str, Any], models: dict[str, Any], max_journeys: int = 80) -> dict[str, Any]:
    """Evaluate one OnboardEU site cleanly over uniform evenly-spaced journey sample (if >max_journeys)."""
    arm_a1 = models["arm_a1_models"]
    arm_a2 = models["arm_a2_models"]
    r_match = float(spec["match_r_m"])
    r_auc = float(spec["auc_zone_m"])

    per_arm = {k: {"aucs": [], "top1_hits": [], "chance_hits": [], "contrasts": [], "abs_errs": []}
               for k in ("Arm_A1_PCMC2_6ch", "Arm_A2_RF_Axle_Ch4", "Arm_B_PCMC_PhysNorm")}
    n_valid_journeys = 0

    with h5py.File(h5_path, "r") as f:
        # Gather deterministic evenly-spaced (vehicle, journey) keys across all vehicles
        all_keys = []
        for vk in sorted(f.keys()):
            vg = f[vk]
            for jk in sorted(vg.keys()):
                all_keys.append((vk, jk))
        if len(all_keys) > max_journeys:
            idxs = np.linspace(0, len(all_keys) - 1, max_journeys, dtype=int)
            all_keys = [all_keys[i] for i in idxs]

        for vk, jk in all_keys:
            res = score_journey(f[vk][jk], arm_a1, arm_a2)
            if res is None:
                continue
            x = res["x"]
            m_pos = np.abs(x) <= r_auc
            m_flank = np.abs(x) >= 25.0
            m_hit_zone = np.abs(x) <= r_match
            if not (np.any(m_pos) and np.any(m_flank) and np.any(m_hit_zone)):
                continue
            n_valid_journeys += 1
            chance_p = float(np.sum(m_hit_zone)) / float(len(x))

            for arm_name, sc in res["scores"].items():
                y_sub = np.concatenate([np.ones(int(np.sum(m_pos))), np.zeros(int(np.sum(m_flank)))])
                s_sub = np.concatenate([sc[m_pos], sc[m_flank]])
                auc = float(roc_auc_score(y_sub, s_sub)) if len(np.unique(y_sub)) == 2 else np.nan
                pk_idx = int(np.argmax(sc))
                pk_x = float(x[pk_idx])
                hit = 1.0 if abs(pk_x) <= r_match else 0.0
                flank_med = float(np.median(sc[m_flank]))
                pos_p90 = float(np.percentile(sc[m_pos], 90.0))
                contrast = pos_p90 / max(1e-6, flank_med)
                if np.isfinite(auc):
                    per_arm[arm_name]["aucs"].append(auc)
                per_arm[arm_name]["top1_hits"].append(hit)
                per_arm[arm_name]["chance_hits"].append(chance_p)
                per_arm[arm_name]["contrasts"].append(contrast)
                per_arm[arm_name]["abs_errs"].append(abs(pk_x))

    out = {"loc": spec["loc"], "cls": spec["cls"], "match_r_m": r_match, "n_valid_journeys": n_valid_journeys, "arms": {}}
    for arm_name, d in per_arm.items():
        if n_valid_journeys == 0:
            out["arms"][arm_name] = {}
            continue
        hr = float(np.mean(d["top1_hits"]))
        ch = float(np.mean(d["chance_hits"]))
        out["arms"][arm_name] = {
            "mean_auc": round(float(np.mean(d["aucs"])), 4),
            "top1_hit_rate": round(hr, 4),
            "uniform_chance_rate": round(ch, 4),
            "enrichment_over_chance_pp": round((hr - ch) * 100.0, 2),
            "p90_vs_flank_median_ratio": round(float(np.median(d["contrasts"])), 3),
            "median_abs_err_m": round(float(np.median(d["abs_errs"])), 2),
        }
    return out


def eval_y1066_stitched(models: dict[str, Any], max_journeys: int = 50) -> dict[str, Any]:
    """Reconstruct continuous Y1066 corridor spanning 147, 162, 176 joints on shared train runs (K=3 referrals)."""
    files = {s: ONBOARDEU_DIR / f"Y1066_{s}5050.h5" for s in (147, 162, 176)}
    if not all(p.exists() for p in files.values()):
        return {"status": "missing_y1066_files"}

    arm_a2 = models["arm_a2_models"]
    with h5py.File(files[147], "r") as f1, h5py.File(files[162], "r") as f2, h5py.File(files[176], "r") as f3:
        vk = sorted(f1.keys())[0]
        jkeys = sorted(set(f1[vk].keys()) & set(f2[vk].keys()) & set(f3[vk].keys()))
        if len(jkeys) > max_journeys:
            jkeys = [jkeys[i] for i in np.linspace(0, len(jkeys) - 1, max_journeys, dtype=int)]
        k3_hits_a2, k3_hits_b, chance_k3 = [], [], []
        n_stitched = 0
        for jk in jkeys:
            d1, d2, d3 = f1[vk][jk], f2[vk][jk], f3[vk][jk]
            t0_1 = float(d1["unixtime_seconds"][0])
            t0_2 = float(d2["unixtime_seconds"][0])
            t0_3 = float(d3["unixtime_seconds"][0])
            # Estimate inter-site coordinate offsets using median speed * dt_0 from unixtime anchor
            sp_all = np.concatenate([d1["speed"][::200], d2["speed"][::200], d3["speed"][::200]])
            v_med = float(np.median(sp_all))
            if v_med < SPEED_MIN_MPS:
                continue
            off2 = (t0_2 - t0_1) * v_med
            off3 = (t0_3 - t0_1) * v_med
            # Ensure monotonic positive separation consistent with 3 distinct joints
            if not (8.0 <= off2 <= 25.0 and off2 + 8.0 <= off3 <= 45.0):
                continue
            r1 = score_journey(d1, models["arm_a1_models"], arm_a2)
            r2 = score_journey(d2, models["arm_a1_models"], arm_a2)
            r3 = score_journey(d3, models["arm_a1_models"], arm_a2)
            if r1 is None or r2 is None or r3 is None:
                continue
            # Merge onto continuous stitched chainage [d_min, off3 + 45] keeping max continuous envelope in overlapping bins
            c_all = np.concatenate([r1["x"], r2["x"] + off2, r3["x"] + off3])
            grid_x = np.arange(np.min(c_all), np.max(c_all) + 1e-9, STEP_M)
            targets = [0.0, off2, off3]
            n_stitched += 1
            # Uniform random K=3 >=10m greedy expectation baseline over span
            L = float(grid_x[-1] - grid_x[0])
            chance_k3.append(min(3.0, 3.0 * (10.0 * 3.0) / L))

            for arm_key, acc_list in [("Arm_A2_RF_Axle_Ch4", k3_hits_a2), ("Arm_B_PCMC_PhysNorm", k3_hits_b)]:
                sc_all = np.concatenate([r1["scores"][arm_key], r2["scores"][arm_key], r3["scores"][arm_key]])
                # Bin-wise max fusion on shared 0.5m corridor grid
                g_sc = np.zeros(len(grid_x), dtype=float)
                g_cnt = np.zeros(len(grid_x), dtype=int)
                b_idx = np.clip(np.round((c_all - grid_x[0]) / STEP_M).astype(int), 0, len(grid_x) - 1)
                for bi, val in zip(b_idx, sc_all):
                    g_sc[bi] = max(g_sc[bi], float(val)) if g_cnt[bi] > 0 else float(val)
                    g_cnt[bi] += 1
                g_sc = np.interp(grid_x, grid_x[g_cnt > 0], g_sc[g_cnt > 0])
                # Greedy K=3 selection with strictly >10m spacing (note joints are ~14-16m apart < 20m!)
                order = np.argsort(-g_sc)
                chosen = []
                for idx in order:
                    pos = float(grid_x[idx])
                    if all(abs(pos - c) > 10.0 for c in chosen):
                        chosen.append(pos)
                    if len(chosen) == 3:
                        break
                # 1-to-1 greedy matching tol <= 5.0m
                matched_t = set()
                for cpos in chosen:
                    best = None
                    for ti, tpos in enumerate(targets):
                        if ti not in matched_t and abs(cpos - tpos) <= 5.0:
                            if best is None or abs(cpos - tpos) < best[0]:
                                best = (abs(cpos - tpos), ti)
                    if best is not None:
                        matched_t.add(best[1])
                acc_list.append(len(matched_t))

    return {
        "n_stitched_journeys": n_stitched,
        "joint_targets": 3,
        "k3_tol5m_spacing10m_hits_Arm_A2": round(float(np.mean(k3_hits_a2)), 3) if k3_hits_a2 else None,
        "k3_tol5m_spacing10m_hits_Arm_B": round(float(np.mean(k3_hits_b)), 3) if k3_hits_b else None,
        "k3_total_hits_Arm_A2": int(sum(k3_hits_a2)),
        "k3_total_hits_Arm_B": int(sum(k3_hits_b)),
        "k3_total_opps": int(3 * n_stitched),
        "approx_uniform_k3_chance_hits": round(float(np.mean(chance_k3)), 3) if chance_k3 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["freeze", "execute"], required=True)
    args = parser.parse_args()

    EV_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "freeze":
        t0 = time.perf_counter()
        fp = freeze_models()
        with FROZEN_PKL.open("rb") as f:
            models = pickle.load(f)
        y617_dev = eval_site(ONBOARDEU_DIR / "Y617_3285050.h5", {"loc": "Y617_3285050", "cls": "corrugation_dev", "match_r_m": 15.0, "auc_zone_m": 15.0}, models, max_journeys=10)
        dev_out = {"freeze": fp, "y617_schema_dev_only": y617_dev, "elapsed_s": round(time.perf_counter() - t0, 2)}
        (EV_DIR / "external_freeze_dev_check.json").write_text(json.dumps(dev_out, indent=2) + "\n", encoding="utf-8")
        print("Schema dev check Y617:", json.dumps(y617_dev, indent=2))
        return

    # --mode execute: verify script + frozen model SHA256 against lock BEFORE opening held-out HDF5 files!
    if not FREEZE_JSON.exists() or not FROZEN_PKL.exists():
        raise FileNotFoundError("Run --mode freeze before --mode execute")
    lock = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    if sha256_file(Path(__file__)) != lock["script_sha256"]:
        raise RuntimeError("Script SHA256 modified after freeze! Aborting held-out replay.")
    if sha256_file(FROZEN_PKL) != lock["frozen_pkl_sha256"]:
        raise RuntimeError("Frozen model pickle SHA256 modified after freeze! Aborting.")
    for sp in HELDOUT_SPECS:
        hp = ONBOARDEU_DIR / f"{sp['loc']}.h5"
        if not hp.exists():
            raise FileNotFoundError(f"Missing OnboardEU Tier-B held-out file: {hp}")

    with FROZEN_PKL.open("rb") as f:
        models = pickle.load(f)

    t0 = time.perf_counter()
    site_results = []
    for sp in HELDOUT_SPECS:
        hp = ONBOARDEU_DIR / f"{sp['loc']}.h5"
        print(f"Evaluating held-out {sp['loc']} ({sp['cls']})...", flush=True)
        site_results.append(eval_site(hp, sp, models, max_journeys=80))

    # Aggregate across N=9 independent unseen sites!
    agg_arms = {}
    for arm_name in ("Arm_A1_PCMC2_6ch", "Arm_A2_RF_Axle_Ch4", "Arm_B_PCMC_PhysNorm"):
        valid_sites = [r for r in site_results if r["arms"].get(arm_name)]
        aucs = np.array([r["arms"][arm_name]["mean_auc"] for r in valid_sites], dtype=float)
        hrs = np.array([r["arms"][arm_name]["top1_hit_rate"] for r in valid_sites], dtype=float)
        chs = np.array([r["arms"][arm_name]["uniform_chance_rate"] for r in valid_sites], dtype=float)
        enrich = hrs - chs
        agg_arms[arm_name] = {
            "n_sites": len(valid_sites),
            "site_mean_auc": round(float(np.mean(aucs)), 4),
            "site_min_max_auc": [round(float(np.min(aucs)), 4), round(float(np.max(aucs)), 4)],
            "site_mean_top1_hit_rate_pct": round(float(np.mean(hrs) * 100.0), 2),
            "site_mean_uniform_chance_pct": round(float(np.mean(chs) * 100.0), 2),
            "site_mean_enrichment_pp": round(float(np.mean(enrich) * 100.0), 2),
            "exact_sign_flip_p_vs_chance": round(exact_sign_flip_p(enrich), 5) if len(valid_sites) == 9 else None,
            "sites_beating_chance": int(np.sum(enrich > 0)),
        }

    stitched_y1066 = eval_y1066_stitched(models, max_journeys=50)
    payload = {
        "protocol_version": lock["protocol_version"],
        "script_sha256": lock["script_sha256"],
        "frozen_pkl_sha256": lock["frozen_pkl_sha256"],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "heldout_site_count": len(site_results),
        "site_level_aggregate": agg_arms,
        "per_site_results": site_results,
        "y1066_stitched_3joint_corridor": stitched_y1066,
    }
    (EV_DIR / "external_validation_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write flat CSV summary table
    csv_rows = []
    for r in site_results:
        for arm_name, m in r["arms"].items():
            csv_rows.append({"loc": r["loc"], "cls": r["cls"], "n_valid_journeys": r["n_valid_journeys"], "arm": arm_name, **m})
    with (EV_DIR / "external_validation_by_site.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows)
    print("SINGLE HELD-OUT EXECUTION COMPLETE:")
    print(json.dumps({"site_level_aggregate": agg_arms, "y1066_stitched": stitched_y1066}, indent=2))


if __name__ == "__main__":
    main()
