"""Phase B: Physical Sensor Registration Audit, Timestamp/GPS Lineage, 6-Channel Timing, and Speed-Displacement Tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, correlate, hilbert, sosfiltfilt

from pcmc.core import DEFAULT_RAW_DATA, DEFAULT_WAVEFORMS


def synthetic_timestamp_offset_test(
    *,
    fs_hz: float = 2000.0,
    speed_mps: float = 6.25,
    true_site_m: float = 500.0,
    duration_s: float = 160.0,
    offset_s: float = 0.25,
    window_samples: int = 1000,
    stride_samples: int = 500,
) -> dict[str, float]:
    """Synthetic verification that window midpoint + temporal clock offset produces +-v*dt directional shifts."""
    n = int(round(fs_hz * duration_s))
    t = np.arange(n, dtype=float) / fs_hz
    # True physical track chainage of sensor under AtoB (+) vs BtoA (-) motion
    x_atob = speed_mps * t
    x_btoa = (speed_mps * duration_s) - speed_mps * t

    def _window_peak_x(x_track: np.ndarray, dt_bias: float, direction: str) -> float:
        # True event occurs when true track position crosses true_site_m
        t_event = float(np.interp(true_site_m, x_track if direction == "AtoB" else x_track[::-1], t if direction == "AtoB" else t[::-1]))
        # Recorded GPS / chainage shifted by dt_bias (GPS delayed -> assigned later t + dt_bias position)
        t_shifted = t + dt_bias
        if direction == "AtoB":
            gps_rec = speed_mps * t_shifted
        else:
            gps_rec = (speed_mps * duration_s) - speed_mps * t_shifted
        # Impulse sits on raw waveform at true time t_event
        sig = np.exp(-0.5 * ((t - t_event) / 0.015) ** 2)
        starts = np.arange(0, n - window_samples + 1, stride_samples)
        mids = starts + window_samples // 2
        w_rms = np.array([float(np.sqrt(np.mean(sig[s : s + window_samples] ** 2))) for s in starts])
        w_x = gps_rec[mids]
        return float(w_x[int(np.argmax(w_rms))])

    x_ab_zero = _window_peak_x(x_atob, 0.0, "AtoB")
    x_ab_shift = _window_peak_x(x_atob, offset_s, "AtoB")
    x_ba_zero = _window_peak_x(x_btoa, 0.0, "BtoA")
    x_ba_shift = _window_peak_x(x_btoa, offset_s, "BtoA")
    return {
        "expected_shift_m": float(speed_mps * offset_s),
        "atob_zero_err_m": float(x_ab_zero - true_site_m),
        "atob_observed_shift_m": float(x_ab_shift - x_ab_zero),
        "btoa_zero_err_m": float(x_ba_zero - true_site_m),
        "btoa_observed_shift_m": float(x_ba_shift - x_ba_zero),
    }


def audit_raw_csv_timestamps_and_gps(
    runs_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    raw_dir: Path = DEFAULT_RAW_DATA,
) -> pd.DataFrame:
    """Audit raw 2 kHz timestamps, GNSS update intervals (sample-and-hold vs interpolated), and directional speed."""
    rows: list[dict[str, Any]] = []
    for r in runs_df.itertuples(index=False):
        run_id = str(r.run_id)
        csv_path = raw_dir / run_id / f"{run_id}.csv"
        sub_w = windows_df.loc[windows_df["run_id"].eq(run_id)].sort_values("start_idx").reset_index(drop=True)
        # Inspect GPS cadence and timestamp uniformity on raw CSV (Latitude/Longitude/Timestamp only for speed)
        df_csv = pd.read_csv(csv_path, usecols=["Timestamp", "Latitude", "Longitude"])
        t_ns = pd.to_datetime(df_csv["Timestamp"], format="mixed").astype("datetime64[ns]").astype("int64").to_numpy()
        dt_ns = np.diff(t_ns)
        lat = df_csv["Latitude"].to_numpy(dtype=np.float64)
        lon = df_csv["Longitude"].to_numpy(dtype=np.float64)

        # Detect exact sample indices where (Latitude, Longitude) changes -> measures GPS hold/interpolation cadence!
        changed = np.flatnonzero((np.diff(lat) != 0.0) | (np.diff(lon) != 0.0)) + 1
        hold_gaps_samples = np.diff(changed) if len(changed) > 1 else np.array([len(lat)])
        # Smooth continuous GNSS changes cleanly vs discrete zero-order-hold steps:
        frac_identical_step = float(np.mean((np.diff(lat) == 0.0) & (np.diff(lon) == 0.0)))
        non_unit_gaps = hold_gaps_samples[hold_gaps_samples > 1]

        # Window-level chainage monotonicity & empirical speed
        dx_w = np.diff(sub_w["chainage_m"].to_numpy(dtype=float))
        dt_w_s = np.diff(sub_w["timestamp_ns"].to_numpy(dtype=float)) / 1e9
        speed_w_kmh = np.abs(dx_w / np.maximum(dt_w_s, 1e-9)) * 3.6
        if str(r.direction) == "AtoB":
            reverse_frac = float(np.mean(dx_w < -0.05))
        else:
            reverse_frac = float(np.mean(dx_w > 0.05))

        rows.append(
            dict(
                run_id=run_id,
                direction=str(r.direction),
                target_speed_kmh=float(r.target_speed_kmh),
                n_samples=int(len(t_ns)),
                duration_s=round(float((t_ns[-1] - t_ns[0]) / 1e9), 3),
                dt_min_ns=int(dt_ns.min()),
                dt_max_ns=int(dt_ns.max()),
                gps_identical_adj_frac=round(frac_identical_step, 4),
                gps_unique_updates=int(len(changed) + 1),
                gps_median_hold_samples=float(np.median(hold_gaps_samples)) if len(hold_gaps_samples) else np.nan,
                gps_p90_hold_samples=float(np.percentile(hold_gaps_samples, 90)) if len(hold_gaps_samples) else np.nan,
                gps_max_hold_samples=int(hold_gaps_samples.max()) if len(hold_gaps_samples) else len(lat),
                gps_median_hold_ms=round(float(np.median(hold_gaps_samples)) * 0.5, 2) if len(hold_gaps_samples) else np.nan,
                emp_speed_median_kmh=round(float(np.median(speed_w_kmh)), 3),
                emp_speed_iqr_kmh=round(float(np.percentile(speed_w_kmh, 75) - np.percentile(speed_w_kmh, 25)), 3),
                chainage_min_m=round(float(sub_w["chainage_m"].min()), 2),
                chainage_max_m=round(float(sub_w["chainage_m"].max()), 2),
                chainage_reverse_step_frac=round(reverse_frac, 4),
                non_unit_hold_count=int(len(non_unit_gaps)),
            )
        )
    return pd.DataFrame(rows)


def _bp_envelope(seg: np.ndarray, fs_hz: float = 2000.0, low_hz: float = 20.0, high_hz: float = 450.0) -> np.ndarray:
    """Zero-phase bandpass envelope (Hilbert magnitude smoothed 10ms) for robust transient timing."""
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=fs_hz, output="sos")
    filt = sosfiltfilt(sos, seg.astype(np.float64), axis=0)
    env = np.abs(hilbert(filt, axis=0))
    # 10 ms (20 sample) box smooth to suppress high-frequency carrier ripple while keeping sub-5ms pulse edge
    win = max(1, int(round(0.010 * fs_hz)))
    kernel = np.ones(win, dtype=float) / win
    out = np.empty_like(env)
    for c in range(env.shape[1]):
        out[:, c] = np.convolve(env[:, c], kernel, mode="same")
    return out


def estimate_pair_lag_ms(
    x: np.ndarray,
    y: np.ndarray,
    *,
    fs_hz: float = 2000.0,
    max_lag_ms: float = 250.0,
) -> tuple[float, float]:
    """Compute normalized cross-correlation lag (positive -> y lags x in time) and peak corr."""
    xz = x - np.mean(x)
    yz = y - np.mean(y)
    denom = float(np.sqrt(np.sum(xz * xz) * np.sum(yz * yz)))
    if denom < 1e-12:
        return 0.0, 0.0
    max_lag = int(round(max_lag_ms * fs_hz / 1000.0))
    # Use full correlate then slice [-max_lag, max_lag]
    corr = correlate(yz, xz, mode="full", method="fft") / denom
    mid = len(xz) - 1
    lo = max(0, mid - max_lag)
    hi = min(len(corr), mid + max_lag + 1)
    sl = corr[lo:hi]
    best = int(np.argmax(sl))
    lag_samples = (lo + best) - mid
    return float(lag_samples * 1000.0 / fs_hz), float(sl[best])


def measure_multichannel_timing(
    windows_df: pd.DataFrame,
    sites: pd.DataFrame,
    *,
    train_site_ids: set[int] | None = None,
    waveforms_dir: Path = DEFAULT_WAVEFORMS,
    fs_hz: float = 2000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure inter-channel envelope cross-correlation lags across training sites and unlabeled transient events.

    Returns (event_lags_df, summary_by_pair_dir_df). Strictly separates train_site events from unlabeled background
    transients (>30m away from ANY labeled site, or filtered by caller) and never touches held-out target locations!
    """
    site_x = sites["chainage_m"].to_numpy(dtype=float)
    event_rows: list[dict[str, Any]] = []
    # Verified Class 230 channel pairs:
    # (1=FrontBogie, 3=BackBogie), (2=FrontAxle, 4=BackAxle), (1=FrontBogie, 2=FrontAxle),
    # (3=BackBogie, 4=BackAxle), (1=FrontBogie, 5=FrontBody), (3=BackBogie, 6=MidBody)
    pairs = [
        ("Ch1_FBogie", "Ch3_BBogie", 0, 2, 3500.0),   # wide lag for full car bogie spacing (~12-18m => 1.5-3.3s)
        ("Ch2_FAxle", "Ch4_BAxle", 1, 3, 3500.0),
        ("Ch1_FBogie", "Ch2_FAxle", 0, 1, 450.0),     # local bogie-axle spacing (~0-2.5m)
        ("Ch3_BBogie", "Ch4_BAxle", 2, 3, 450.0),
        ("Ch1_FBogie", "Ch5_FBody", 0, 4, 450.0),
        ("Ch5_FBody", "Ch6_MBody", 4, 5, 1600.0),
    ]

    for run_id, sub in windows_df.groupby("run_id", sort=True):
        sub = sub.sort_values("start_idx").reset_index(drop=True)
        acc = np.load(waveforms_dir / "runs" / str(run_id) / "acceleration.npy", mmap_mode="r")
        direction = str(sub["direction"].iloc[0])
        spd_kmh = float(sub["target_speed_kmh"].iloc[0])
        spd_mps = spd_kmh / 3.6
        wx = sub["chainage_m"].to_numpy(dtype=float)

        # 1) Documented training sites ONLY (or empty if train_site_ids is empty)
        if train_site_ids:
            for sid in sorted(train_site_ids):
                sx = float(sites.loc[sites["id"].eq(sid), "chainage_m"].iloc[0])
                near = np.flatnonzero(np.abs(wx - sx) <= 2.5)
                if len(near) == 0:
                    continue
                mid_row = sub.iloc[near[len(near) // 2]]
                center_idx = int((mid_row["start_idx"] + mid_row["end_idx"]) // 2)
                pad = int(4.5 * fs_hz)
                i0 = max(0, center_idx - pad)
                i1 = min(len(acc), center_idx + pad)
                if i1 - i0 < int(4.0 * fs_hz):
                    continue
                env = _bp_envelope(np.asarray(acc[i0:i1]), fs_hz=fs_hz)
                for n1, n2, c1, c2, max_ms in pairs:
                    lag_ms, corr = estimate_pair_lag_ms(env[:, c1], env[:, c2], fs_hz=fs_hz, max_lag_ms=max_ms)
                    event_rows.append(
                        dict(
                            run_id=str(run_id),
                            direction=direction,
                            speed_kmh=spd_kmh,
                            source_type="train_site",
                            event_id=f"site_{sid}",
                            pair=f"{n1}_to_{n2}",
                            lag_ms=round(lag_ms, 2),
                            implied_dist_m=round(abs(lag_ms) * 1e-3 * spd_mps, 3),
                            corr=round(corr, 4),
                        )
                    )

        # 2) Unlabeled background transients (>30 m away from ALL physical sites -> zero label exposure!)
        d_any_site = np.min(np.abs(wx[:, None] - site_x[None, :]), axis=1)
        bg_mask = d_any_site > 30.0
        if bg_mask.any():
            # Compute fast per-window total acceleration RMS across all 6 channels on background windows
            bg_indices = np.flatnonzero(bg_mask)
            rms_vals = np.array(
                [float(np.sqrt(np.mean(np.asarray(acc[int(sub.iloc[i]["start_idx"]) : int(sub.iloc[i]["end_idx"])]) ** 2))) for i in bg_indices]
            )
            # Pick top 3 well-separated (>30m apart) background transient events
            order = bg_indices[np.argsort(-rms_vals)]
            chosen_x: list[float] = []
            bg_picked: list[int] = []
            for idx_w in order:
                cx = float(wx[idx_w])
                if all(abs(cx - px) > 30.0 for px in chosen_x):
                    chosen_x.append(cx)
                    bg_picked.append(int(idx_w))
                    if len(bg_picked) >= 3:
                        break
            for rank_k, idx_w in enumerate(bg_picked):
                center_idx = int((sub.iloc[idx_w]["start_idx"] + sub.iloc[idx_w]["end_idx"]) // 2)
                pad = int(4.5 * fs_hz)
                i0 = max(0, center_idx - pad)
                i1 = min(len(acc), center_idx + pad)
                if i1 - i0 < int(4.0 * fs_hz):
                    continue
                env = _bp_envelope(np.asarray(acc[i0:i1]), fs_hz=fs_hz)
                for n1, n2, c1, c2, max_ms in pairs:
                    lag_ms, corr = estimate_pair_lag_ms(env[:, c1], env[:, c2], fs_hz=fs_hz, max_lag_ms=max_ms)
                    event_rows.append(
                        dict(
                            run_id=str(run_id),
                            direction=direction,
                            speed_kmh=spd_kmh,
                            source_type="unlabeled_transient",
                            event_id=f"bg_{rank_k + 1}",
                            pair=f"{n1}_to_{n2}",
                            lag_ms=round(lag_ms, 2),
                            implied_dist_m=round(abs(lag_ms) * 1e-3 * spd_mps, 3),
                            corr=round(corr, 4),
                        )
                    )

    ev_df = pd.DataFrame(event_rows)
    if len(ev_df) == 0:
        return ev_df, ev_df
    summary = (
        ev_df.loc[ev_df["corr"] >= 0.35]
        .groupby(["source_type", "pair", "direction"], as_index=False)
        .agg(
            n_events=("lag_ms", "count"),
            median_lag_ms=("lag_ms", "median"),
            iqr_lag_ms=("lag_ms", lambda s: float(np.percentile(s, 75) - np.percentile(s, 25))),
            median_implied_dist_m=("implied_dist_m", "median"),
            mean_corr=("corr", "mean"),
        )
    )
    return ev_df, summary


def apply_directional_chainage_shift(
    frame: pd.DataFrame,
    *,
    dt_shift_s: float = 0.0,
    dx_const_m: float = 0.0,
) -> pd.DataFrame:
    """Shift window chainage & support bounds causally by speed*dt along travel direction (+AtoB, -BtoA) + dx_const."""
    out = frame.copy()
    dir_sign = np.where(out["direction"].astype(str) == "AtoB", 1.0, -1.0)
    spd_mps = out["target_speed_kmh"].to_numpy(dtype=float) / 3.6
    delta = dx_const_m * dir_sign + spd_mps * dt_shift_s * dir_sign
    out["chainage_m"] = out["chainage_m"].to_numpy(dtype=float) + delta
    out["support_min_m"] = out["support_min_m"].to_numpy(dtype=float) + delta
    out["support_max_m"] = out["support_max_m"].to_numpy(dtype=float) + delta
    return out


def estimate_unlabeled_atob_btoa_lag(
    frame: pd.DataFrame,
    scores: np.ndarray,
    sites: pd.DataFrame,
) -> dict[str, float]:
    """Target-free physical alignment check: estimate directional lag between AtoB and BtoA continuous score maps."""
    from pcmc.core import build_continuous_map

    cmap = build_continuous_map(frame, scores, sites, kernel="box", radius_m=5.0, step_m=0.5)
    run_dirs = frame[["run_id", "direction"]].drop_duplicates().set_index("run_id")["direction"].to_dict()
    cmap["direction"] = cmap["run_id"].map(run_dirs)
    cmap["pos_key"] = cmap["chainage_m"].round(2)

    ab = cmap.loc[cmap["direction"].eq("AtoB")].groupby("pos_key")["probability"].mean()
    ba = cmap.loc[cmap["direction"].eq("BtoA")].groupby("pos_key")["probability"].mean()
    common = sorted(set(ab.index) & set(ba.index))
    if len(common) < 40:
        return {"common_bins": len(common), "best_ab_minus_ba_m": 0.0, "peak_corr": 0.0}
    grid = np.linspace(common[0], common[-1], int(round((common[-1] - common[0]) / 0.5)) + 1)
    y_ab = np.interp(grid, ab.index.to_numpy(float), ab.to_numpy(float))
    y_ba = np.interp(grid, ba.index.to_numpy(float), ba.to_numpy(float))
    y_ab -= np.mean(y_ab)
    y_ba -= np.mean(y_ba)
    denom = float(np.sqrt(np.sum(y_ab * y_ab) * np.sum(y_ba * y_ba)))
    if denom < 1e-12:
        return {"common_bins": len(common), "best_ab_minus_ba_m": 0.0, "peak_corr": 0.0}
    shifts_m = np.linspace(-10.0, 10.0, 41)  # 0.5 m steps in [-10, +10]
    best_s, best_c = 0.0, -1.0
    for s_m in shifts_m:
        y_ba_s = np.interp(grid - s_m, grid, y_ba, left=0.0, right=0.0)
        c = float(np.sum(y_ab * y_ba_s) / denom)
        if c > best_c:
            best_c = c
            best_s = float(s_m)
    # If x_ab ~ x_ba + best_s, symmetric half-shift moves each toward midpoint by +-best_s/2
    return {
        "common_bins": int(len(common)),
        "best_ab_minus_ba_m": round(best_s, 3),
        "symmetric_half_shift_m": round(-0.5 * best_s, 3),
        "peak_corr": round(best_c, 4),
    }


def fit_train_site_temporal_offset(
    tr_frame: pd.DataFrame,
    scores: np.ndarray,
    sites_tr: pd.DataFrame,
    *,
    radius_m: float = 5.0,
) -> dict[str, float]:
    """Fit signed peak displacement vs speed on TRAINING sites only (never touches val or test targets)."""
    from pcmc.core import build_continuous_map, extract_continuous_peaks

    cmap = build_continuous_map(tr_frame, scores, sites_tr, kernel="box", radius_m=radius_m, step_m=0.5)
    pks = extract_continuous_peaks(cmap, mode="local_max", min_peak_dist_m=3.0, step_m=0.5)
    meta = tr_frame[["run_id", "direction", "target_speed_kmh"]].drop_duplicates().set_index("run_id")

    signed_dt_s: list[float] = []
    signed_dx_m: list[float] = []
    for row in sites_tr.itertuples(index=False):
        sx = float(row.chainage_m)
        for rid, sub in pks.groupby("run_id"):
            cand = sub.loc[(sub["chainage_m"] - sx).abs() <= 10.0]
            if len(cand) == 0:
                continue
            best = cand.sort_values("probability", ascending=False).iloc[0]
            dir_s = 1.0 if str(meta.loc[rid, "direction"]) == "AtoB" else -1.0
            spd_mps = float(meta.loc[rid, "target_speed_kmh"]) / 3.6
            signed_err_m = float(best["chainage_m"] - sx) * dir_s
            signed_dx_m.append(signed_err_m)
            signed_dt_s.append(signed_err_m / max(1e-6, spd_mps))

    if not signed_dx_m:
        return {"n_obs": 0, "median_signed_dx_m": 0.0, "median_signed_dt_s": 0.0}
    return {
        "n_obs": int(len(signed_dx_m)),
        "median_signed_dx_m": round(float(np.median(signed_dx_m)), 4),
        "median_signed_dt_s": round(float(np.median(signed_dt_s)), 5),
        "iqr_signed_dx_m": round(float(np.percentile(signed_dx_m, 75) - np.percentile(signed_dx_m, 25)), 4),
    }
