"""Phases E & F: Vehicle Dynamics Signal Physics (Time/Freq/Wavelength/Cross-Channel), Nuisance Diagnostics, and Transparent Candidate Utility."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import welch

from pcmc.core import DEFAULT_WAVEFORMS

# Verified Table 1 physical channel mapping (Nature Scientific Data s41597-026-07555-y):
# Ch1 (idx 0): Front Bogie   | Ch2 (idx 1): Front Axle (explicit engine noise documented)
# Ch3 (idx 2): Back Bogie    | Ch4 (idx 3): Back Axle
# Ch5 (idx 4): Front Body    | Ch6 (idx 5): Middle Body
CH_FRONT_BOGIE = 0
CH_FRONT_AXLE = 1
CH_BACK_BOGIE = 2
CH_BACK_AXLE = 3
CH_FRONT_BODY = 4
CH_MID_BODY = 5


def compute_window_physics_features(
    windows_df: pd.DataFrame,
    *,
    waveforms_dir: Path = DEFAULT_WAVEFORMS,
    fs_hz: float = 2000.0,
) -> pd.DataFrame:
    """Compute time, frequency, spatial-wavelength, and Class 230 cross-channel physics features for all 20 runs."""
    all_rows: list[dict[str, Any]] = []
    # Band definitions strictly below 500 Hz published Butterworth cutoff
    bands = [
        ("b5_30", 5.0, 30.0),
        ("b30_100", 30.0, 100.0),
        ("b100_250", 100.0, 250.0),
        ("b250_450", 250.0, 450.0),
    ]

    for run_id, sub in windows_df.groupby("run_id", sort=True):
        sub = sub.sort_values("start_idx").reset_index(drop=True)
        acc = np.load(waveforms_dir / "runs" / str(run_id) / "acceleration.npy", mmap_mode="r")
        spd_mps = float(sub["target_speed_kmh"].iloc[0]) / 3.6
        # Extract all window slices cleanly using vectorized strided indexing or direct loop per run
        starts = sub["start_idx"].to_numpy(dtype=np.int64)
        ends = sub["end_idx"].to_numpy(dtype=np.int64)
        wids = sub["window_id"].to_numpy()
        n_w = len(sub)
        w_len = int(ends[0] - starts[0])

        # Load entire run array into float32 RAM once per run (~3-14 MB) for vectorized FFT + stats
        acc_ram = np.asarray(acc, dtype=np.float32)
        idx_mat = starts[:, None] + np.arange(w_len, dtype=np.int64)[None, :]
        W = acc_ram[idx_mat]  # (n_w, 1000, 6)

        # Remove per-window DC offset so gravity/bias drifts don't distort RMS/kurtosis/PSD
        W0 = W - np.mean(W, axis=1, keepdims=True)
        abs_W = np.abs(W0)
        rms = np.sqrt(np.mean(W0 * W0, axis=1) + 1e-12)  # (n_w, 6)
        med = np.median(W0, axis=1)
        mad = np.median(np.abs(W0 - med[:, None, :]), axis=1) + 1e-9
        peak_abs = np.max(abs_W, axis=1)
        p99_abs = np.percentile(abs_W, 99.0, axis=1)
        crest = peak_abs / np.maximum(rms, 1e-6)
        impulse_ratio = p99_abs / np.maximum(mad, 1e-6)

        # Excess kurtosis
        m2 = np.mean(W0 * W0, axis=1) + 1e-12
        m4 = np.mean((W0 * W0) ** 2, axis=1)
        kurt = (m4 / (m2 * m2)) - 3.0

        # Rise-vs-decay energy symmetry around window center
        half = w_len // 2
        e_left = np.mean(W0[:, :half, :] ** 2, axis=1) + 1e-12
        e_right = np.mean(W0[:, half:, :] ** 2, axis=1) + 1e-12
        rise_decay_log = np.log(e_left / e_right)

        # Welch-like Hann-windowed averaged FFT across 3 overlapping 512-sample sub-blocks per 1000-sample window
        # (fast, deterministic, vectorized!)
        seg_len = 256
        hop = 128
        win_hann = np.hanning(seg_len).astype(np.float32)[None, :, None]
        psd_acc = None
        cnt_seg = 0
        for s0 in range(0, w_len - seg_len + 1, hop):
            seg = W0[:, s0 : s0 + seg_len, :] * win_hann
            sp = np.abs(np.fft.rfft(seg, axis=1)) ** 2
            psd_acc = sp if psd_acc is None else (psd_acc + sp)
            cnt_seg += 1
        psd = psd_acc / max(1, cnt_seg)  # (n_w, 129, 6)
        freqs = np.fft.rfftfreq(seg_len, d=1.0 / fs_hz)

        # Restrict PSD to physical [5, 450] Hz band inside LPF passband
        pass_mask = (freqs >= 5.0) & (freqs <= 450.0)
        f_pass = freqs[pass_mask][None, :, None]
        p_pass = psd[:, pass_mask, :] + 1e-15
        p_sum = np.sum(p_pass, axis=1, keepdims=True)
        p_prob = p_pass / p_sum

        # Normalized spectral entropy & spectral centroid (Hz) & corresponding dominant wavelength (m)
        spec_ent = -np.sum(p_prob * np.log(p_prob), axis=1) / np.log(float(pass_mask.sum()))
        spec_centroid_hz = np.sum(f_pass * p_prob, axis=1)
        spec_centroid_wl_m = spd_mps / np.maximum(spec_centroid_hz, 5.0)

        # Band energy fractions
        band_fracs: dict[str, np.ndarray] = {}
        for bname, f0, f1 in bands:
            bm = (freqs >= f0) & (freqs < f1)
            band_fracs[bname] = np.sum(psd[:, bm, :], axis=1) / np.maximum(p_sum[:, 0, :], 1e-15)

        # Spatial wavelength band fraction [0.04, 0.30] m -> f = v / lambda in [v/0.30, v/0.04] Hz
        f_wl_lo = max(15.0, spd_mps / 0.30)
        f_wl_hi = min(450.0, spd_mps / 0.03)
        wm = (freqs >= f_wl_lo) & (freqs <= f_wl_hi)
        wl_frac_short = np.sum(psd[:, wm, :], axis=1) / np.maximum(p_sum[:, 0, :], 1e-15)

        # Assemble compact, non-leaking physics columns per window
        # Class 230 physical structure aggregates:
        # Bogies: (0, 2); Axles: (1, 3) with Ch4 cleaner than noisy Ch2; Body: (4, 5)
        rms_bogie = np.sqrt(0.5 * (rms[:, CH_FRONT_BOGIE] ** 2 + rms[:, CH_BACK_BOGIE] ** 2))
        rms_axle_clean = rms[:, CH_BACK_AXLE]
        rms_axle_front = rms[:, CH_FRONT_AXLE]
        rms_body = np.sqrt(0.5 * (rms[:, CH_FRONT_BODY] ** 2 + rms[:, CH_MID_BODY] ** 2))

        mad_bogie = 0.5 * (mad[:, CH_FRONT_BOGIE] + mad[:, CH_BACK_BOGIE])
        mad_no2 = np.mean(mad[:, [0, 2, 3, 4, 5]], axis=1)
        crest_bogie = 0.5 * (crest[:, CH_FRONT_BOGIE] + crest[:, CH_BACK_BOGIE])
        crest_no2 = np.mean(crest[:, [0, 2, 3, 4, 5]], axis=1)
        kurt_no2_max = np.max(kurt[:, [0, 2, 3, 4, 5]], axis=1)

        # Mechanical ratios & coincidence
        bogie_to_body_rms_ratio = rms_bogie / np.maximum(rms_body, 1e-5)
        front_to_back_bogie_ratio = np.minimum(rms[:, 0], rms[:, 2]) / np.maximum(np.maximum(rms[:, 0], rms[:, 2]), 1e-5)
        ch2_excess_ratio = rms_axle_front / np.maximum(rms_axle_clean, 1e-5)
        front_axle_to_bogie = rms_axle_front / np.maximum(rms[:, CH_FRONT_BOGIE], 1e-5)
        back_axle_to_bogie = rms_axle_clean / np.maximum(rms[:, CH_BACK_BOGIE], 1e-5)

        # Band averages across clean bogie+back-axle channels (0, 2, 3) vs body (4, 5) vs noisy Ch2 (1)
        hf_ratio_bogie = (band_fracs["b100_250"][:, [0, 2, 3]] + band_fracs["b250_450"][:, [0, 2, 3]]).mean(axis=1)
        lf_ratio_body = band_fracs["b5_30"][:, [4, 5]].mean(axis=1)
        ch2_hf_ratio = (band_fracs["b100_250"][:, 1] + band_fracs["b250_450"][:, 1])

        df_run = pd.DataFrame(
            {
                "window_id": wids,
                "phys_rms_bogie": rms_bogie.astype(np.float64),
                "phys_rms_ch1_fbogie": rms[:, 0].astype(np.float64),
                "phys_rms_ch2_faxle": rms[:, 1].astype(np.float64),
                "phys_rms_ch3_bbogie": rms[:, 2].astype(np.float64),
                "phys_rms_ch4_baxle": rms[:, 3].astype(np.float64),
                "phys_rms_body": rms_body.astype(np.float64),
                "phys_mad_bogie": mad_bogie.astype(np.float64),
                "phys_mad_no2": mad_no2.astype(np.float64),
                "phys_crest_bogie": crest_bogie.astype(np.float64),
                "phys_crest_no2": crest_no2.astype(np.float64),
                "phys_impulse_bogie": 0.5 * (impulse_ratio[:, 0] + impulse_ratio[:, 2]),
                "phys_kurt_no2_max": kurt_no2_max.astype(np.float64),
                "phys_kurt_ch1": kurt[:, 0].astype(np.float64),
                "phys_kurt_ch3": kurt[:, 2].astype(np.float64),
                "phys_kurt_ch4": kurt[:, 3].astype(np.float64),
                "phys_rise_decay_abs_bogie": 0.5 * (np.abs(rise_decay_log[:, 0]) + np.abs(rise_decay_log[:, 2])),
                "phys_ent_bogie": spec_ent[:, [0, 2]].mean(axis=1).astype(np.float64),
                "phys_ent_no2": spec_ent[:, [0, 2, 3, 4, 5]].mean(axis=1).astype(np.float64),
                "phys_centroid_hz_bogie": spec_centroid_hz[:, [0, 2, 3]].mean(axis=1).astype(np.float64),
                "phys_centroid_wl_m_bogie": spec_centroid_wl_m[:, [0, 2, 3]].mean(axis=1).astype(np.float64),
                "phys_b5_30_bogie": band_fracs["b5_30"][:, [0, 2]].mean(axis=1).astype(np.float64),
                "phys_b30_100_bogie": band_fracs["b30_100"][:, [0, 2]].mean(axis=1).astype(np.float64),
                "phys_b100_250_bogie": band_fracs["b100_250"][:, [0, 2]].mean(axis=1).astype(np.float64),
                "phys_b250_450_bogie": band_fracs["b250_450"][:, [0, 2]].mean(axis=1).astype(np.float64),
                "phys_hf_frac_bogie_baxle": hf_ratio_bogie.astype(np.float64),
                "phys_lf_frac_body": lf_ratio_body.astype(np.float64),
                "phys_ch2_hf_frac": ch2_hf_ratio.astype(np.float64),
                "phys_wl_short_frac": wl_frac_short[:, [0, 2, 3]].mean(axis=1).astype(np.float64),
                "phys_bogie_to_body_rms": bogie_to_body_rms_ratio.astype(np.float64),
                "phys_front_back_bogie_sym": front_to_back_bogie_ratio.astype(np.float64),
                "phys_ch2_excess_over_ch4": ch2_excess_ratio.astype(np.float64),
                "phys_front_axle_to_bogie": front_axle_to_bogie.astype(np.float64),
                "phys_back_axle_to_bogie": back_axle_to_bogie.astype(np.float64),
            }
        )
        all_rows.append(df_run)
    return pd.concat(all_rows, ignore_index=True)


def fit_speed_baseline_models(tr_win_df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    """Fit linear speed trends strictly on outer-train negative windows so speed drift can be normalized causally."""
    neg = tr_win_df.loc[tr_win_df["eligible_supervised"] & tr_win_df["label"].eq(0)]
    s = neg["target_speed_kmh"].to_numpy(dtype=float)
    models: dict[str, tuple[float, float]] = {}
    for col in cols:
        y = neg[col].to_numpy(dtype=float)
        if np.std(s) < 1e-6 or len(s) < 5:
            models[col] = (0.0, float(np.median(y)) if len(y) else 0.0)
        else:
            slope, inter = np.polyfit(s, y, 1)
            models[col] = (float(slope), float(inter))
    return models


def enrich_candidates_with_physics(
    cand_df: pd.DataFrame,
    win_df_phys: pd.DataFrame,
    *,
    speed_models: dict[str, tuple[float, float]] | None = None,
    window_radius_m: float = 5.0,
    annulus_range_m: tuple[float, float] = (15.0, 45.0),
) -> pd.DataFrame:
    """Attach local physics contrast, speed-residual energy, cross-channel transfer ratios & nuisance flags to candidates."""
    if len(cand_df) == 0:
        return cand_df.copy()

    # Pre-index windows by run_id
    by_run = {
        str(rid): sub.sort_values("chainage_m").reset_index(drop=True)
        for rid, sub in win_df_phys.groupby("run_id", sort=False)
    }

    extra_rows: list[dict[str, float]] = []
    for row in cand_df.itertuples(index=False):
        rid = str(row.run_id)
        cx = float(row.chainage_m)
        wsub = by_run[rid]
        wx = wsub["chainage_m"].to_numpy(dtype=float)
        spd = float(wsub["target_speed_kmh"].iloc[0])

        near = np.abs(wx - cx) <= window_radius_m
        if not near.any():
            near[int(np.argmin(np.abs(wx - cx)))] = True
        d_abs = np.abs(wx - cx)
        ann = (d_abs >= annulus_range_m[0]) & (d_abs <= annulus_range_m[1])
        if not ann.any():
            ann = d_abs > 18.0

        def _val(col: str, fn=np.max) -> float:
            return float(fn(wsub.loc[near, col].to_numpy(dtype=float)))

        def _ann_med(col: str) -> float:
            arr = wsub.loc[ann, col].to_numpy(dtype=float)
            return float(np.median(arr)) if len(arr) else float(np.median(wsub[col].to_numpy(dtype=float)))

        rms_bg_b = max(1e-6, _ann_med("phys_rms_bogie"))
        mad_bg = max(1e-6, _ann_med("phys_mad_no2"))
        bogie_rms_contrast = _val("phys_rms_bogie", np.max) / rms_bg_b
        mad_no2_contrast = _val("phys_mad_no2", np.max) / mad_bg
        kurt_no2_max = _val("phys_kurt_no2_max", np.max)
        crest_no2_max = _val("phys_crest_no2", np.max)
        impulse_bogie_max = _val("phys_impulse_bogie", np.max)
        hf_bogie = _val("phys_hf_frac_bogie_baxle", np.mean)
        hf_bogie_contrast = hf_bogie - _ann_med("phys_hf_frac_bogie_baxle")
        b250_max = _val("phys_b250_450_bogie", np.max)
        b250_contrast = b250_max / max(1e-5, _ann_med("phys_b250_450_bogie"))
        wl_short_contrast = _val("phys_wl_short_frac", np.mean) - _ann_med("phys_wl_short_frac")
        bogie_to_body_contrast = _val("phys_bogie_to_body_rms", np.max) / max(1e-6, _ann_med("phys_bogie_to_body_rms"))
        # Nuisance Ch2 isolation check: high Ch2 excess over Ch4 with weak bogie-to-body ratio indicates engine noise
        ch2_excess = _val("phys_ch2_excess_over_ch4", np.mean)
        ch2_excess_rel = ch2_excess / max(1e-6, _ann_med("phys_ch2_excess_over_ch4"))
        front_back_sym = _val("phys_front_back_bogie_sym", np.mean)
        ent_drop_no2 = _ann_med("phys_ent_no2") - _val("phys_ent_no2", np.min)

        # Speed-detrended residual on mad_no2 and rms_bogie (using outer-train negative slope)
        mad_max = _val("phys_mad_no2", np.max)
        rms_max = _val("phys_rms_bogie", np.max)
        if speed_models and "phys_mad_no2" in speed_models:
            sl, ic = speed_models["phys_mad_no2"]
            mad_spd_ratio = mad_max / max(1e-5, sl * spd + ic)
        else:
            mad_spd_ratio = mad_no2_contrast
        if speed_models and "phys_rms_bogie" in speed_models:
            sl_r, ic_r = speed_models["phys_rms_bogie"]
            rms_spd_ratio = rms_max / max(1e-5, sl_r * spd + ic_r)
        else:
            rms_spd_ratio = bogie_rms_contrast

        # Channel active count: how many non-Ch2 channels exceed annulus median * 1.15
        active_cnt = 0
        for ch_col in ("phys_rms_ch1_fbogie", "phys_rms_ch3_bbogie", "phys_rms_ch4_baxle", "phys_rms_body"):
            bg_c = max(1e-6, _ann_med(ch_col))
            if _val(ch_col, np.max) >= 1.15 * bg_c:
                active_cnt += 1

        extra_rows.append(
            dict(
                cphys_bogie_rms_contrast=bogie_rms_contrast,
                cphys_mad_no2_contrast=mad_no2_contrast,
                cphys_mad_spd_ratio=mad_spd_ratio,
                cphys_rms_spd_ratio=rms_spd_ratio,
                cphys_kurt_no2_max=kurt_no2_max,
                cphys_crest_no2_max=crest_no2_max,
                cphys_impulse_bogie_max=impulse_bogie_max,
                cphys_hf_bogie_contrast=hf_bogie_contrast,
                cphys_b250_max=b250_max,
                cphys_b250_contrast=b250_contrast,
                cphys_wl_short_contrast=wl_short_contrast,
                cphys_bogie_to_body_contrast=bogie_to_body_contrast,
                cphys_ch2_excess_rel=ch2_excess_rel,
                cphys_front_back_sym=front_back_sym,
                cphys_ent_drop_no2=ent_drop_no2,
                cphys_active_clean_ch_count=float(active_cnt),
            )
        )
    return pd.concat([cand_df.reset_index(drop=True), pd.DataFrame(extra_rows)], axis=1)


def fit_quantile_feature_bounds(tr_cand_df: pd.DataFrame, cols: list[str]) -> dict[str, tuple[float, float]]:
    """Compute robust train-only (p10, p90) scaling bounds for bounded [0,1] transparent ranker fusion."""
    bounds: dict[str, tuple[float, float]] = {}
    for col in cols:
        vals = tr_cand_df[col].to_numpy(dtype=float) if len(tr_cand_df) else np.zeros(0, dtype=float)
        if len(vals) == 0:
            bounds[col] = (0.0, 1.0)
            continue
        lo = float(np.percentile(vals, 10))
        hi = float(np.percentile(vals, 90))
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        bounds[col] = (lo, hi)
    return bounds


def _norm_01(x: np.ndarray, lo_hi: tuple[float, float]) -> np.ndarray:
    lo, hi = lo_hi
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def score_transparent_physics_rule(
    cand_df: pd.DataFrame,
    bounds: dict[str, tuple[float, float]],
    rule_name: str,
) -> np.ndarray:
    """Apply fixed, transparent, low-DOF physics-calibrated candidate utility rules grounded in Phases B-E findings."""
    base = cand_df["ms_pers_weighted"].to_numpy(dtype=float) if "ms_pers_weighted" in cand_df.columns else cand_df["s10"].to_numpy(dtype=float)
    s10 = cand_df["s10"].to_numpy(dtype=float)
    ms_np = cand_df["ms_cons_narrow_preserve"].to_numpy(dtype=float)

    mad_s = _norm_01(cand_df["cphys_mad_spd_ratio"].to_numpy(float), bounds["cphys_mad_spd_ratio"])
    rms_s = _norm_01(cand_df["cphys_bogie_rms_contrast"].to_numpy(float), bounds["cphys_bogie_rms_contrast"])
    b250_s = _norm_01(cand_df["cphys_b250_max"].to_numpy(float), bounds["cphys_b250_max"]) if "cphys_b250_max" in bounds else np.zeros(len(cand_df))
    hf_s = _norm_01(cand_df["cphys_hf_bogie_contrast"].to_numpy(float), bounds["cphys_hf_bogie_contrast"]) if "cphys_hf_bogie_contrast" in bounds else np.zeros(len(cand_df))
    ch_coinc = np.clip(cand_df["cphys_active_clean_ch_count"].to_numpy(float) / 4.0, 0.0, 1.0)
    b2b = _norm_01(cand_df["cphys_bogie_to_body_contrast"].to_numpy(float), bounds["cphys_bogie_to_body_contrast"])
    # Engine nuisance suppression when Ch2 elevates far above Ch4 without clean multi-channel bogie support
    nuisance_pen = np.clip(cand_df["cphys_ch2_excess_rel"].to_numpy(float) - 1.35, 0.0, 1.0) * (1.0 - ch_coinc)

    if rule_name == "F0_s10_only":
        return s10
    if rule_name == "F1_ms_pers_weighted":
        return base
    if rule_name == "F2_ms_plus_coincidence":
        phys_bonus = 0.5 * mad_s + 0.5 * ch_coinc
        return base + 0.08 * phys_bonus
    if rule_name == "F3_ms_plus_hf_bogie_calib":
        # Grounded in Phase E: 250-450Hz bogie impact + speed-detrended MAD + clean channel coincidence
        phys_ev = 0.40 * b250_s + 0.25 * hf_s + 0.20 * mad_s + 0.15 * ch_coinc
        return base + 0.12 * phys_ev - 0.05 * nuisance_pen
    if rule_name == "F4_s10_plus_hf_bogie_calib":
        phys_ev = 0.40 * b250_s + 0.25 * rms_s + 0.20 * b2b + 0.15 * ch_coinc
        return s10 + 0.12 * phys_ev - 0.05 * nuisance_pen
    if rule_name == "F5_narrow_plus_hf_calib":
        phys_ev = 0.45 * b250_s + 0.30 * hf_s + 0.25 * ch_coinc
        return ms_np + 0.14 * phys_ev - 0.05 * nuisance_pen
    raise ValueError(f"Unknown physics rule: {rule_name}")
