"""Generate publication-grade diagnostic figures for Rail-VIVID deep diagnosis (matplotlib only)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diagnosis_common import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_DIR,
    DEFAULT_EVIDENCE_DIR,
    DEFAULT_FIGURES_DIR,
    FOLDS,
)
from run_phase_abc_localization import build_spatial_table, load_cached
from run_phase_jk_experiment_ladder import build_continuous_scores_ext


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )


def plot_pipeline_error_flow(out_dir: Path) -> None:
    tax = pd.read_csv(DEFAULT_EVIDENCE_DIR / "site_error_taxonomy.csv")
    causes = {}
    for s in tax["cause_breakdown"]:
        for item in str(s).split(";"):
            k, v = item.split(":")
            causes[k] = causes.get(k, 0) + int(v)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)

    miss_keys = [
        ("lost_workload_budget_competition", "Budget competition\n(K=3, >3 clutter peaks)"),
        ("suppressed_by_smoothing", "Suppressed by ±10m\nboxcar smoothing"),
        ("excluded_by_spacing", "Excluded by >20m NMS\n(nearby flank ridge)"),
        ("wrong_candidate_grid_or_plateau", "Wrong 5m grid bin\nor off-site plateau"),
        ("useful_response_poor_score", "Useful raw signal\nwith weak RF score"),
    ]
    labels = [b for _, b in miss_keys]
    vals = [causes.get(k, 0) for k, _ in miss_keys]
    colors = ["#c0392b", "#e67e22", "#8e44ad", "#2980b9", "#7f8c8d"]
    bars = ax1.barh(labels[::-1], vals[::-1], color=colors[::-1], alpha=0.9)
    for bar, v in zip(bars, vals[::-1]):
        ax1.text(v + 0.3, bar.get_y() + bar.get_height() / 2, f"{v}/34 ({100*v/34:.1f}%)", va="center", fontweight="bold")
    ax1.set_xlim(0, 20.5)
    ax1.set_xlabel("Missed Opportunities out of 34 (`rf18 lts` = 47/81 recovered)")
    ax1.set_title("A. Audited Root Causes of the 34 Missed Test Opportunities")

    x = np.arange(len(tax))
    w = 0.27
    ax2.bar(x - w, tax["hits_rf18_lts"], width=w, label="rf18 (local_then_smooth): 47/81", color="#1f77b4")
    ax2.bar(x, tax["hits_blend25_lts"], width=w, label="blend25_narrow (lts): 44/81", color="#ff7f0e")
    ax2.bar(x + w, tax["hits_archive_lts"], width=w, label="archive_lts (rf66+tcn): 44/81", color="#2ca02c")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"S{s}\n({t[:4]})" for s, t in zip(tax["site_id"], tax["feature_type"])])
    ax2.set_ylim(0, 10.3)
    ax2.set_ylabel("Matched Hits (out of 9 opportunities/site)")
    ax2.set_title("B. Per-Site Recovery Comparison (Primary 5m, origin=0.0, K=3)")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Rail-VIVID Primary Workload Failure Decomposition (81 Retrospective Opportunities)", fontweight="bold")
    fig.savefig(out_dir / "pipeline_error_flow.png", dpi=180)
    plt.close(fig)


def plot_grid_aliasing(out_dir: Path) -> None:
    ga = pd.read_csv(DEFAULT_EVIDENCE_DIR / "grid_aliasing.csv")
    emp = pd.read_csv(DEFAULT_EVIDENCE_DIR / "coordinate_uncertainty_empirical.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.5), constrained_layout=True)

    sub_o = ga.loc[(ga["part"] == "test") & (ga["grid_m"] == 5.0) & (ga["selector"] == "greedy")]
    for arm, lbl, col, mk in (
        ("rf18", "rf18 (lts)", "#1f77b4", "o"),
        ("blend25_narrow", "blend25_narrow (lts)", "#ff7f0e", "s"),
        ("archive_local_then_smooth", "archive_lts", "#2ca02c", "^"),
        ("rf18_local_mean", "rf18 (local_mean)", "#9467bd", "x"),
    ):
        s = sub_o.loc[sub_o["arm"] == arm].sort_values("origin_m")
        ax1.plot(s["origin_m"], s["hits"], marker=mk, linewidth=2, label=lbl, color=col)
    ax1.axvline(0.0, color="#333333", linestyle=":", linewidth=1.2)
    ax1.set_title("A. 5m Grid Origin Sweep (origin 0.0 -> 4.5 m)")
    ax1.set_xlabel("Grid Origin Offset (m)")
    ax1.set_ylabel("Greedy Hits (out of 81)")
    ax1.set_ylim(15, 54)
    ax1.legend(loc="lower right", frameon=True)

    # Resolution sensitivity
    res_specs = [
        ("2.0m@0", 2.0, 0.0),
        ("2.5m@0", 2.5, 0.0),
        ("2.5m@1.25", 2.5, 1.25),
        ("5.0m@0", 5.0, 0.0),
        ("5.0m@2.0", 5.0, 2.0),
        ("10m@0", 10.0, 0.0),
    ]
    xr = np.arange(len(res_specs))
    w = 0.25
    sub_g = ga.loc[(ga["part"] == "test") & (ga["selector"] == "greedy")]
    for idx_a, (arm, lbl, col) in enumerate(
        [("rf18", "rf18 (lts)", "#1f77b4"), ("blend25_narrow", "blend25 (lts)", "#ff7f0e"), ("archive_local_then_smooth", "archive (lts)", "#2ca02c")]
    ):
        ys = [int(sub_g.loc[(sub_g["arm"] == arm) & (sub_g["grid_m"] == gm) & (sub_g["origin_m"] == om), "hits"].iloc[0]) for _, gm, om in res_specs]
        ax2.bar(xr + (idx_a - 1) * w, ys, width=w, label=lbl, color=col)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([n for n, _, _ in res_specs], rotation=20)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("Greedy Hits (out of 81)")
    ax2.set_title("B. Resolution & Phase Flips of Winner")
    ax2.legend(loc="lower left", frameon=True)

    # Physical RMS scatter & directional asymmetry
    sids = emp["site_id"]
    ax3.errorbar(sids - 0.12, emp["mean_peak_err_m"], yerr=emp["std_peak_err_m"], fmt="o", color="#1f77b4", capsize=3, label="Raw RMS peak mean ± std")
    ax3.bar(sids + 0.15, emp["dir_asymmetry_m"], width=0.35, color="#e67e22", alpha=0.75, label="Dir gap (AtoB - BtoA)")
    ax3.axhspan(-5.0, 5.0, color="#2ecc71", alpha=0.14, label="±5m Eval Tolerance")
    ax3.axhline(0.0, color="#333333", linewidth=0.9)
    ax3.set_xticks(sids)
    ax3.set_xticklabels([f"S{s}" for s in sids])
    ax3.set_xlabel("Site ID")
    ax3.set_ylabel("Spatial Offset Relative to Pin (m)")
    ax3.set_title("C. Empirical Peak Scatter & Directional Gap")
    ax3.legend(loc="lower left", fontsize=7.5, frameon=True)

    fig.suptitle("Spatial Grid Aliasing vs. Physical Coordinate Uncertainty (Phases B1 & B3)", fontweight="bold")
    fig.savefig(out_dir / "grid_aliasing_origin_resolution.png", dpi=180)
    plt.close(fig)


def plot_site_profiles_by_fold(out_dir: Path, sites: pd.DataFrame) -> None:
    tax = pd.read_csv(DEFAULT_EVIDENCE_DIR / "site_error_taxonomy.csv").set_index("site_id")
    site_meta = sites.set_index("id")

    for fold in FOLDS:
        df = load_cached(fold, 42, "test")
        fold_sites = sorted(df.loc[df["label"].eq(1), "site_id"].dropna().astype(int).unique().tolist())

        # Compute spatial score curves per run (seed=42)
        p_rf = df["p_rf18"].to_numpy(float)
        p_tcn = df["p_tcn_narrow_e8"].to_numpy(float)
        p_bl = df["p_blend25_narrow"].to_numpy(float)

        t_rf5 = build_spatial_table(df, p_rf, sites, method="local_then_smooth", grid_m=5.0, origin_m=0.0)
        t_bl5 = build_spatial_table(df, p_bl, sites, method="local_then_smooth", grid_m=5.0, origin_m=0.0)
        t_tcn5 = build_spatial_table(df, p_tcn, sites, method="local_then_smooth", grid_m=5.0, origin_m=0.0)
        t_rfc = build_continuous_scores_ext(df, p_rf, sites, kernel="box", radius_m=10.0, step_m=0.5)

        fig, axes = plt.subplots(1, len(fold_sites), figsize=(5.2 * len(fold_sites), 4.4), constrained_layout=True)
        if len(fold_sites) == 1:
            axes = [axes]
        for ax, sid in zip(axes, fold_sites):
            sx = float(site_meta.loc[sid, "chainage_m"])
            ftype = str(site_meta.loc[sid, "type"])
            ax.axvspan(-5.0, 5.0, color="#2ecc71", alpha=0.16, label="±5m tol")
            ax.axvline(0.0, color="#27ae60", linestyle="--", linewidth=1.2)

            # Average discrete 5m and continuous profiles across test runs in fold
            def _mean_curve(tbl):
                sub = tbl.loc[(tbl["chainage_m"] - sx).abs() <= 35.0].copy()
                sub["dx"] = (sub["chainage_m"] - sx).round(1)
                return sub.groupby("dx", as_index=False)["probability"].mean().sort_values("dx")

            c_rf5 = _mean_curve(t_rf5)
            c_bl5 = _mean_curve(t_bl5)
            c_tcn5 = _mean_curve(t_tcn5)
            c_rfc = _mean_curve(t_rfc)

            # Raw RMS energy baseline (normalized inside +-35m for visual overlay)
            sub_w = df.loc[(df["chainage_m"] - sx).abs() <= 35.0].copy()
            sub_w["dx_bin"] = np.round((sub_w["chainage_m"] - sx) * 0.5) / 0.5
            raw_c = sub_w.groupby("dx_bin", as_index=False)["raw_rms_mean"].mean().sort_values("dx_bin")
            r_norm = (raw_c["raw_rms_mean"] - raw_c["raw_rms_mean"].min()) / max(1e-6, raw_c["raw_rms_mean"].max() - raw_c["raw_rms_mean"].min())

            ax.plot(raw_c["dx_bin"], 0.85 * r_norm, color="#95a5a6", linestyle=":", linewidth=1.4, label="Raw RMS (scaled)")
            ax.plot(c_tcn5["dx"], c_tcn5["probability"], color="#9b59b6", linewidth=1.5, alpha=0.85, label="TCN narrow (5m)")
            ax.plot(c_bl5["dx"], c_bl5["probability"], color="#ff7f0e", linewidth=1.8, linestyle="--", label="blend25 (5m lts)")
            ax.plot(c_rf5["dx"], c_rf5["probability"], color="#1f77b4", marker="o", markersize=4, linewidth=2.0, label="rf18 (5m lts)")
            ax.plot(c_rfc["dx"], c_rfc["probability"], color="#c0392b", linewidth=1.8, alpha=0.9, label="rf18 (cont box10)")

            trow = tax.loc[sid]
            ax.set_title(
                f"Site {sid} ({ftype}): rf18={int(trow['hits_rf18_lts'])}/9, b25={int(trow['hits_blend25_lts'])}/9\n"
                f"Mode: {trow['primary_failure_mode']}",
                fontsize=9.5,
            )
            ax.set_xlabel("Relative Distance to Pinned Coordinate (m)")
            ax.set_xlim(-32, 32)
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel("Mean Score (seed 42 passes)")
        axes[0].legend(loc="upper left", fontsize=7.5, frameon=True)
        fig.suptitle(f"Fold {fold} Test Site Spatial Score Profiles (±32 m Window Around Surveyed Coordinate)", fontweight="bold")
        fig.savefig(out_dir / f"site_diagnostics_fold{fold}.png", dpi=180)
        plt.close(fig)


def plot_fusion_and_stage_funnel(out_dir: Path) -> None:
    red = pd.read_csv(DEFAULT_EVIDENCE_DIR / "fusion_redundancy_and_calibration.csv")
    fdev = pd.read_csv(DEFAULT_EVIDENCE_DIR / "fusion_conservative_dev.csv")
    orc = pd.read_csv(DEFAULT_EVIDENCE_DIR / "oracle_upper_bounds.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)

    # Panel A: outer_val vs inner_oof TCN vs RF AUC + dilution ratio
    sub_oof = red.loc[red["dev_split"] == "train_inner_oof"].sort_values("fold")
    sub_val = red.loc[red["dev_split"] == "outer_val"].sort_values("fold")
    x = np.arange(3)
    w = 0.25
    ax1.bar(x - w, sub_val["tcn_auc"], width=w, color="#1abc9c", label="TCN AUC on outer_val (1 site/fold)")
    ax1.bar(x, sub_oof["tcn_auc"], width=w, color="#e74c3c", label="TCN AUC on train_inner_oof (5 sites/fold!)")
    ax1.bar(x + w, sub_oof["rf_auc"], width=w, color="#1f77b4", label="rf18 AUC on train_inner_oof (5 sites/fold)")
    for i, r in enumerate(sub_oof.itertuples()):
        ax1.text(i, r.tcn_auc + 0.02, f"{r.tcn_auc:.3f}\nΔR²={r.incremental_r2_tcn_over_rf:.3f}", ha="center", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {f}" for f in (1, 2, 3)])
    ax1.set_ylim(0.0, 1.08)
    ax1.axhline(0.5, color="#555555", linestyle=":", linewidth=1.0)
    ax1.set_ylabel("Window-Level ROC AUC")
    ax1.set_title("A. Why Single-Site Outer Val Fooled Us: TCN Multi-Site Collapse")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: Dev conservative fusion on train_inner_oof K=3 vs K=5
    sub_o = fdev.loc[(fdev["dev_split"] == "train_inner_oof") & (fdev["selector"] == "greedy")]
    rules = ["rf_only", "blend25_prob", "logit_blend25", "post_local_blend25", "rank_blend25"]
    lbls = ["rf18 only", "blend25\n(prob)", "logit\nblend25", "post_local\nblend25", "rank\nblend25"]
    k3v = [int(sub_o.loc[(sub_o["fusion_rule"] == r) & (sub_o["budget"] == 3), "hits"].iloc[0]) for r in rules]
    k5v = [int(sub_o.loc[(sub_o["fusion_rule"] == r) & (sub_o["budget"] == 5), "hits"].iloc[0]) for r in rules]
    xr = np.arange(len(rules))
    w2 = 0.35
    ax2.bar(xr - w2 / 2, k3v, width=w2, color="#2980b9", label="OOF K=3 Greedy (out of 585)")
    ax2.bar(xr + w2 / 2, k5v, width=w2, color="#8e44ad", label="OOF K=5 Greedy (out of 585)")
    for i, (v3, v5) in enumerate(zip(k3v, k5v)):
        ax2.text(i - w2 / 2, v3 + 3, str(v3), ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + w2 / 2, v5 + 3, str(v5), ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(lbls)
    ax2.set_ylim(200, 440)
    ax2.set_ylabel("Multi-Site Inner-OOF Physical Hits (out of 585)")
    ax2.set_title("B. Dev Multi-Site Fusion Rules: Calibration Beats Probability Blend at K=3")
    ax2.legend(loc="upper left", frameon=True)

    fig.suptitle("Phase E Diagnosis: TCN Overfitting on Single Sites & Logit-Stage Interference", fontweight="bold")
    fig.savefig(out_dir / "fusion_interference_and_calibration.png", dpi=180)
    plt.close(fig)

    # Separate Stage Loss Funnel (Figure 5)
    fig2, ax = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    t_orc = orc.loc[orc["part"] == "test_exposed"]
    stages = [
        ("Stage 0: 5m Grid\nSupport [ORACLE]", "stage0_grid5_oracle_max_hits_nondeployable"),
        ("Stage 2: Local Peak\nWithin ±5m", "stage2_local_peak_any_within5"),
        ("Stage 3a: Top-10 Peaks\nRerank [ORACLE]", "stage3_oracle_rerank_top10_peaks_nondeployable"),
        ("Stage 3b: Top-5 Peaks\nRerank [ORACLE]", "stage3_oracle_rerank_top5_peaks_nondeployable"),
        ("Stage 5: ACTUAL\nDeployable K=3", "stage5_actual_greedy_k3_tol5"),
        ("Stage 4: Top-3 Bins\nNo 20m NMS", "stage4_unconstrained_top3_bins_nonspaced_within5"),
    ]
    xs = np.arange(len(stages))
    arms_f = [
        ("rf18_lts", "rf18 (lts)", "#1f77b4"),
        ("blend25_lts", "blend25_narrow (lts)", "#ff7f0e"),
        ("archive_lts", "archive_lts", "#2ca02c"),
        ("rf18_local_mean", "rf18 (local_mean)", "#9467bd"),
    ]
    w3 = 0.19
    for idx_a, (arm, lbl, col) in enumerate(arms_f):
        row = t_orc.loc[t_orc["arm"] == arm].iloc[0]
        ys = [int(row[col_n]) for _, col_n in stages]
        bars = ax.bar(xs + (idx_a - 1.5) * w3, ys, width=w3, label=lbl, color=col)
        for b, yval in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, yval + 1.0, str(yval), ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([s for s, _ in stages])
    ax.set_ylim(0, 92)
    ax.set_ylabel("Matched Sites (out of 81 test opportunities)")
    ax.set_title("Phase F Stage Loss Funnel & Nondeployable Oracle Bounds (Test 81 Opps)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    fig2.savefig(out_dir / "stage_loss_funnel.png", dpi=180)
    plt.close(fig2)


def plot_features_and_labels_loso(out_dir: Path) -> None:
    stab = pd.read_csv(DEFAULT_EVIDENCE_DIR / "feature_stability_84.csv")
    perm = pd.read_csv(DEFAULT_EVIDENCE_DIR / "feature_permutation_dev.csv")
    ab = pd.read_csv(DEFAULT_EVIDENCE_DIR / "feature_ablation_dev.csv")
    band = pd.read_csv(DEFAULT_EVIDENCE_DIR / "label_noise_distance_bands.csv")
    loso = pd.read_csv(DEFAULT_EVIDENCE_DIR / "loso_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    for fset, col, mk in (("robust18", "#1f77b4", "o"), ("original66", "#7f8c8d", "^")):
        sub = stab.loc[stab["feature_set"] == fset]
        ax1.scatter(sub["neg_inter_run_median_std_norm"], sub["dev_single_auc_sym"], c=col, marker=mk, s=48, alpha=0.8, label=fset)
    highlights = ["Channel1_band_energy_high", "Channel3_band_energy_high", "channel1_entropy", "channel2_iqr", "channel2_mad", "Channel2_std"]
    for _, r in stab.loc[stab["feature"].isin(highlights)].iterrows():
        ax1.annotate(r["feature"], (r["neg_inter_run_median_std_norm"], r["dev_single_auc_sym"]),
                     xytext=(6, 4), textcoords="offset points", fontsize=7.5, fontweight="bold")
    ax1.axhline(0.5, color="#555555", linestyle=":", linewidth=1.0)
    ax1.axvline(0.5, color="#e74c3c", linestyle="--", linewidth=1.0, alpha=0.6)
    ax1.set_xlabel("Normalized Inter-Run Negative Median Shift (CV)")
    ax1.set_ylabel("Single-Feature Dev Symmetric AUC")
    ax1.set_title("A. Feature Stability vs. Discrimination (84 Features, F1 Dev)")
    ax1.legend(loc="upper right", frameon=True)

    # Ablation ladder on DEV
    ax2_r = ax2.twinx()
    xa = np.arange(len(ab))
    bars = ax2.bar(xa - 0.15, ab["oof_k3_greedy"], width=0.35, color="#2980b9", alpha=0.85, label="OOF K=3 hits (out of 585)")
    ax2_r.plot(xa + 0.15, ab["val_k1_hits"], color="#e74c3c", marker="o", linewidth=2, label="Outer Val K=1 hits (out of 27)")
    ax2.set_xticks(xa)
    ax2.set_xticklabels(ab["feature_subset"], rotation=25, ha="right", fontsize=8)
    ax2.set_ylim(150, 300)
    ax2_r.set_ylim(4, 24)
    ax2.set_ylabel("Multi-Site Inner-OOF K=3 Hits (/585)")
    ax2_r.set_ylabel("Outer Val K=1 Hits (/27)", color="#e74c3c")
    ax2.set_title("B. Preregistered Feature Ablation Ladder (D3): mad_entropy_12 Wins Dev")
    fig.suptitle("Phase D Feature Stability, Split Dilution & Ablation Ladder", fontweight="bold")
    fig.savefig(out_dir / "feature_stability_and_ablation.png", dpi=180)
    plt.close(fig)

    # Label noise + LOSO (Figure 7)
    fig2, (ax1b, ax2b) = plt.subplots(1, 2, figsize=(13.0, 4.6), constrained_layout=True)
    xb = np.arange(len(band))
    ax1b_r = ax1b.twinx()
    ax1b.bar(xb - 0.18, band["median_raw_rms"], width=0.36, color="#3498db", alpha=0.85, label="Median Raw RMS (g)")
    ax1b_r.bar(xb + 0.18, band["frac_kurt_gt_10"] * 100.0, width=0.36, color="#e67e22", alpha=0.85, label="% Windows Kurtosis > 10")
    ax1b.set_xticks(xb)
    ax1b.set_xticklabels(["0-2m\nPos", "2-6m\nPosEdge", "6-12m\nAmbig", "12-18m\nAmbig", "18-50m\nLocNeg", ">50m\nFarNeg"])
    ax1b.set_ylim(0.20, 0.30)
    ax1b_r.set_ylim(0, 38)
    ax1b.set_ylabel("Median Raw RMS (g)", color="#2980b9")
    ax1b_r.set_ylabel("% Windows with Kurtosis > 10", color="#d35400")
    ax1b.set_title("A. Supervision Noise by Distance: High Kurtosis Clutter > 18m")

    row_arch = loso.loc[(loso["model_a"] == "rf18_lts") & (loso["model_b"] == "archive_lts")].iloc[0]
    row_bl = loso.loc[(loso["model_a"] == "rf18_lts") & (loso["model_b"] == "blend25_lts")].iloc[0]
    s_arch = [int(x.split(":")[1]) for x in str(row_arch["loso_by_dropped_site"]).split(";")]
    s_bl = [int(x.split(":")[1]) for x in str(row_bl["loso_by_dropped_site"]).split(";")]
    xs_l = np.arange(9)
    ax2b.bar(xs_l - 0.18, s_arch, width=0.36, color=["#27ae60" if v >= 0 else "#c0392b" for v in s_arch], label="rf18 - archive_lts")
    ax2b.bar(xs_l + 0.18, s_bl, width=0.36, color="#34495e", alpha=0.75, label="rf18 - blend25_narrow")
    ax2b.axhline(0, color="#000000", linewidth=1.0)
    ax2b.set_xticks(xs_l)
    ax2b.set_xticklabels([f"Drop S{i}" for i in range(1, 10)])
    ax2b.set_ylabel("8-Site LOSO Hit Delta")
    ax2b.set_title("B. Leave-One-Site-Out Sensitivity (Reversal Dropping S2/S7)")
    ax2b.legend(loc="lower right", frameon=True)

    fig2.suptitle("Phases G & I: Background Impact Clutter vs. Leave-One-Site-Out Fragility", fontweight="bold")
    fig2.savefig(out_dir / "label_noise_and_loso.png", dpi=180)
    plt.close(fig2)


def plot_frozen_replay(out_dir: Path) -> None:
    rep_p = DEFAULT_EVIDENCE_DIR / "frozen_replay_comparison.csv"
    loso_p = DEFAULT_EVIDENCE_DIR / "frozen_replay_loso.csv"
    if not (rep_p.exists() and loso_p.exists()):
        print("frozen_replay_comparison.csv not yet present; skipping Phase K figure.", flush=True)
        return
    rep = pd.read_csv(rep_p)
    loso = pd.read_csv(loso_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # Panel A: Primary vs Worst-Case Origin vs 10m Tolerance vs Exact Primary
    arms = rep["arm"].unique().tolist()
    short_names = [a.replace("baseline_", "").replace("exp", "E").replace("dev_winner_", "W:") for a in arms]
    y_prim = []
    y_exact = []
    y_worst_orig = []
    for arm in arms:
        sub = rep.loc[rep["arm"] == arm]
        pr = sub.loc[sub["workload"] == "primary_5m_o0_1pass_k3_t5"].iloc[0]
        y_prim.append(int(pr["greedy_hits"]))
        y_exact.append(int(pr["exact_hits"]))
        origs = sub.loc[sub["workload"].str.startswith("primary_5m") | sub["workload"].str.startswith("origin_5m")]
        y_worst_orig.append(int(origs["greedy_hits"].min()))

    xa = np.arange(len(arms))
    w = 0.25
    ax1.bar(xa - w, y_prim, width=w, color="#1f77b4", label="Primary Greedy (5m@0 or Cont)")
    ax1.bar(xa, y_exact, width=w, color="#2ca02c", label="Primary Exact MILP")
    ax1.bar(xa + w, y_worst_orig, width=w, color="#e67e22", label="Worst-Case Across Tested Origins")
    for i, (vp, ve, vw) in enumerate(zip(y_prim, y_exact, y_worst_orig)):
        ax1.text(i - w, vp + 0.6, str(vp), ha="center", fontsize=7.5)
        ax1.text(i, ve + 0.6, str(ve), ha="center", fontsize=7.5)
        ax1.text(i + w, vw + 0.6, str(vw), ha="center", fontsize=7.5)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(short_names, rotation=22, ha="right", fontsize=8)
    ax1.set_ylim(0, 62)
    ax1.set_ylabel("Matched Hits (out of 81)")
    ax1.set_title("A. Frozen Experiment G: Primary vs. Exact vs. Origin Min")
    ax1.legend(loc="lower right", fontsize=8, frameon=True)

    # Panel B: LOSO min/full/max delta vs baseline_rf18_lts
    loso_o = loso.set_index("arm").loc[arms].reset_index()
    ax2.axhline(0.0, color="#000000", linewidth=1.0)
    for i, r in loso_o.iterrows():
        ax2.plot([i, i], [r["loso_min_delta"], r["loso_max_delta"]], color="#2980b9", linewidth=3, alpha=0.7)
        ax2.scatter([i], [r["delta_vs_rf18"]], color="#c0392b", s=55, zorder=5, label="Full 9-site delta" if i == 0 else "")
        ax2.scatter([i, i], [r["loso_min_delta"], r["loso_max_delta"]], color="#2980b9", s=30, zorder=4)
    ax2.set_xticks(np.arange(len(arms)))
    ax2.set_xticklabels(short_names, rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Hit Delta vs. baseline_rf18_lts (Full & 8-Site LOSO Range)")
    ax2.set_title("B. LOSO Sensitivity Range vs. rf18 Baseline")
    ax2.legend(loc="upper right", frameon=True)

    fig.suptitle("Phase K Frozen Retrospective Replay (Single Locked Run)", fontweight="bold")
    fig.savefig(out_dir / "frozen_replay_comparison.png", dpi=180)
    plt.close(fig)


def main() -> None:
    setup_style()
    DEFAULT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sites = pd.read_csv(DEFAULT_ARTIFACTS / "railvivid_v1" / "sites.csv")
    plot_pipeline_error_flow(DEFAULT_FIGURES_DIR)
    plot_grid_aliasing(DEFAULT_FIGURES_DIR)
    plot_site_profiles_by_fold(DEFAULT_FIGURES_DIR, sites)
    plot_fusion_and_stage_funnel(DEFAULT_FIGURES_DIR)
    plot_features_and_labels_loso(DEFAULT_FIGURES_DIR)
    plot_frozen_replay(DEFAULT_FIGURES_DIR)
    print(f"Generated figures in {DEFAULT_FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
