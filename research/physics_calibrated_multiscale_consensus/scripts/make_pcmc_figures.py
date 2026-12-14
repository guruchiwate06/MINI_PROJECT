"""Generate all publication-grade PCMC figures (dl_venv matplotlib) strictly from verified evidence CSVs."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
FIG = ROOT / "figures"


def _save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_fig1() -> None:
    gps = pd.read_csv(EV / "phase_b_gps_timestamp_audit.csv")
    timing = pd.read_csv(EV / "phase_b_multichannel_timing_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(gps))
    w = 0.38
    ax1.bar(x - w / 2, gps["target_speed_kmh"], width=w, label="Nominal Speed (km/h)", color="#4C72B0", alpha=0.85)
    ax1.bar(x + w / 2, gps["emp_speed_median_kmh"], width=w, label="Empirical GNSS Median Speed", color="#DD8452", alpha=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(gps["run_id"], rotation=65, ha="right", fontsize=7)
    ax1.set_ylabel("Speed (km/h)")
    ax1.set_title("A. Nominal vs Empirical GNSS Traversal Speed (20 Runs)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    t_sub = timing.loc[timing["source_type"] == "unlabeled_transient"].copy()
    labels = [f"{r.pair}\n({r.direction})" for r in t_sub.itertuples(index=False)]
    y = np.arange(len(t_sub))
    colors = ["#2ca02c" if c >= 0.5 else ("#d62728" if "Ch2" in p else "#1f77b4") for c, p in zip(t_sub["mean_corr"], t_sub["pair"])]
    ax2.barh(y, t_sub["mean_corr"], color=colors, alpha=0.88)
    for idx_r, row in enumerate(t_sub.itertuples(index=False)):
        ax2.text(row.mean_corr + 0.015, idx_r, f"n={row.n_events}, lag={row.median_lag_ms:.0f}ms", va="center", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlim(0, 1.05)
    ax2.set_xlabel("Mean Normalized Envelope Cross-Correlation (corr >= 0.35)")
    ax2.set_title("B. Multi-Channel Coherence & Directional Lag (Unlabeled Events)")
    ax2.grid(axis="x", alpha=0.3)
    _save(fig, "fig1_registration_timing_and_gps.png")


def make_fig2() -> None:
    fo = pd.read_csv(EV / "phase_c_feature_order_dev.csv")
    ens = pd.read_csv(EV / "phase_c_ensemble_convergence_dev.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    groups = [("sqrt (4/18)", fo.loc[fo["spec"].str.startswith("rf_mfsqrt__")]),
              ("mf=0.5 (9/18)", fo.loc[fo["spec"].str.startswith("rf_mf0.5__")]),
              ("mf=1.0 (18/18)", fo.loc[fo["spec"].str.startswith("rf_mf1.0__")])]
    for idx_g, (gname, sub) in enumerate(groups):
        xs = np.full(len(sub), idx_g) + np.linspace(-0.18, 0.18, len(sub))
        ax1.scatter(xs, sub["oof_k3_greedy"], s=55, alpha=0.85, label=f"{gname} (prob diff={sub['mean_abs_prob_diff_vs_ref'].mean():.3f})")
        ax1.hlines(sub["oof_k3_greedy"].mean(), idx_g - 0.25, idx_g + 0.25, colors="black", linestyles="--", lw=1.5)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("DEV OOF K=3 Hits (/585)")
    ax1.set_title("A. RF Column-Order Sensitivity by max_features (18 Features)")
    ax1.legend(fontsize=7.5, loc="lower left")
    ax1.grid(alpha=0.3)

    seed_m = ens.loc[ens["spec"].str.startswith("ens_seed_mean_M")].copy()
    perm_m = ens.loc[ens["spec"].str.startswith("ens_perm_mean_M")].copy()
    sing = ens.loc[ens["spec"].isin(["single_rf_640", "single_rf_1152", "single_rf_1920"])].copy()
    ax2.plot(seed_m["total_trees"], seed_m["oof_k3_greedy"], "o-", label="Multi-Seed RF Ensemble", lw=2)
    ax2.plot(perm_m["total_trees"], perm_m["oof_k3_greedy"], "s-", label="Multi-Perm RF Ensemble", lw=2)
    ax2.plot(sing["total_trees"], sing["oof_k3_greedy"], "^--", label="Matched Single Large RF", lw=1.8, color="#7f7f7f")
    ax2.set_xlabel("Total Forest Trees")
    ax2.set_ylabel("DEV OOF K=3 Hits (/585)")
    ax2.set_title("B. Ensemble Convergence vs Matched-Tree Single RF")
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.3)
    _save(fig, "fig2_rf_order_and_ensemble_convergence.png")


def make_fig3() -> None:
    dev_o = pd.read_csv(EV / "phase_d_oracle_headroom_dev.csv")
    te_o = pd.read_csv(EV / "frozen_pcmc_oracle_bounds.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    dsub = dev_o.loc[dev_o["source"] == "rf18_ens9"]
    x = np.arange(len(dsub))
    w = 0.25
    ax1.bar(x - w, dsub["oof_avail_oracle_NONDEPLOYABLE"], width=w, label="Tier 1: Pool Availability [NONDEPLOYABLE]", color="#8c564b")
    ax1.bar(x, dsub["oof_feasible_k3_oracle_NONDEPLOYABLE"], width=w, label="Tier 2: Exact Feasible K=3 [NONDEPLOYABLE]", color="#ff7f0e")
    ax1.bar(x + w, dsub["oof_operational_best_achieved"], width=w, label="Tier 3: Achieved Operational", color="#1f77b4")
    ax1.set_xticks(x)
    ax1.set_xticklabels(dsub["pool"])
    ax1.set_ylabel("DEV OOF Hits (/585)")
    ax1.set_title("A. DEV 3-Tier Oracle Separation (585 Opps, Budget Cap = 351)")
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.3)

    tsub = te_o.loc[te_o["base"] != "ref50"] if (te_o["base"] != "ref50").any() else te_o
    x2 = np.arange(len(tsub))
    ax2.bar(x2 - w, tsub["tier1_availability_NONDEPLOYABLE"], width=w, label="Tier 1: Availability [NONDEPLOYABLE]", color="#8c564b")
    ax2.bar(x2, tsub["tier2_feasible_k3_exact_NONDEPLOYABLE"], width=w, label="Tier 2: Exact Feasible K=3 [NONDEPLOYABLE]", color="#ff7f0e")
    ax2.bar(x2 + w, tsub["tier3_operational_raw_peak"], width=w, label="Tier 3: Operational Raw Peak", color="#2ca02c")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tsub["pool"])
    ax2.set_ylabel("Held-Out Test Hits (/81)")
    ax2.set_title("B. Held-Out Test 3-Tier Oracle Bounds (81 Opps)")
    ax2.legend(fontsize=7.5)
    ax2.grid(axis="y", alpha=0.3)
    _save(fig, "fig3_multiscale_persistence_and_oracle.png")


def make_fig4() -> None:
    phys = pd.read_csv(EV / "phase_e_physics_response_dev.csv")
    nuis = pd.read_csv(EV / "phase_e_nuisance_speed_dev.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sel = phys.sort_values("fold1_dev_window_auc", ascending=True).tail(12)
    y = np.arange(len(sel))
    colors = ["#2ca02c" if s == "+" else "#d62728" for s in sel["direction_sign"]]
    ax1.barh(y, sel["fold1_dev_window_auc"], color=colors, alpha=0.88)
    for i, r in enumerate(sel.itertuples(index=False)):
        ax1.text(r.fold1_dev_window_auc + 0.006, i, f"{r.pos_to_neg_ratio:.2f}x ({r.direction_sign})", va="center", fontsize=7.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(sel["feature"], fontsize=8)
    ax1.set_xlim(0.45, 0.88)
    ax1.set_xlabel("Fold 1 DEV Window Univariate AUC")
    ax1.set_title("A. Physical Feature Discrimination & Pos/Neg Ratio")
    ax1.grid(axis="x", alpha=0.3)

    sp = nuis["speed_kmh"]
    for col, lbl in [
        ("phys_rms_bogie_med", "Clean Bogie RMS (rel to 20 km/h)"),
        ("phys_mad_no2_med", "Clean MAD no-Ch2 (rel to 20 km/h)"),
        ("phys_rms_ch2_faxle_med", "Ch2 Front Axle RMS (Engine Noise)"),
        ("phys_hf_frac_bogie_baxle_med", "HF 100-450Hz Fraction (Invariant)"),
    ]:
        base = float(nuis[col].iloc[0])
        ax2.plot(sp, nuis[col] / base, "o-", lw=2, label=lbl)
    ax2.set_xlabel("Nominal Traversal Speed (km/h)")
    ax2.set_ylabel("Ratio Relative to 20.0 km/h Baseline")
    ax2.set_title("B. Background Speed Drift vs Ch2 Engine Floor vs HF Invariance")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    _save(fig, "fig4_vehicle_physics_bands_and_speed.png")


def make_fig5() -> None:
    dev_j = pd.read_csv(EV / "phase_j_dev_ladder.csv")
    rep = pd.read_csv(EV / "frozen_pcmc_replay.csv")
    prim = rep.loc[rep["workload"] == "primary_1pass_k3_t5"].copy()
    m = dev_j.merge(prim, on="arm", suffixes=("_dev", "_test"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    y = np.arange(len(m))
    colors = ["#2ca02c" if fw == 1 else "#4C72B0" for fw in m["selected_frozen"]]
    ax1.barh(y, m["oof_k3_greedy"], color=colors, alpha=0.88)
    for i, r in enumerate(m.itertuples(index=False)):
        ax1.text(r.oof_k3_greedy + 1.0, i, f"{r.oof_k3_greedy}/585 (std={r.oof_fold_seed_std:.3f})", va="center", fontsize=7.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels(m["arm"], fontsize=8)
    ax1.set_xlim(230, 315)
    ax1.set_xlabel("DEV OOF K=3 Hits (/585)")
    ax1.set_title("A. Pre-Registered DEV Ladder (Green = Frozen Winner)")
    ax1.grid(axis="x", alpha=0.3)

    ax2.barh(y - 0.18, m["greedy_hits"], height=0.35, color=colors, alpha=0.9, label="Greedy Hits (/81)")
    ax2.barh(y + 0.18, m["exact_hits"], height=0.35, color="#DD8452", alpha=0.85, label="Exact DP Hits (/81)")
    for i, r in enumerate(m.itertuples(index=False)):
        ax2.text(max(r.greedy_hits, r.exact_hits) + 0.6, i, f"{r.greedy_hits}G / {r.exact_hits}E (MAE {r.own_matched_mae_m:.2f}m)", va="center", fontsize=7.5)
    ax2.set_yticks(y)
    ax2.set_yticklabels(m["arm"], fontsize=8)
    ax2.set_xlim(35, 62)
    ax2.axvline(50, color="gray", linestyle="--", lw=1.2, label="CPRR-0 Reference (50/81)")
    ax2.set_xlabel("Held-Out Test Primary Hits (/81)")
    ax2.set_title("B. Single Locked Phase K Held-Out Replay Comparison")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.3)
    _save(fig, "fig5_pcmc_dev_vs_test_ladder.png")


def make_fig6() -> None:
    bs = pd.read_csv(EV / "frozen_pcmc_by_site.csv")
    loso = pd.read_csv(EV / "frozen_pcmc_loso.csv")
    cfg = pd.read_json(ROOT / "configs" / "pcmc_frozen_model.json", typ="series")
    win_arm = str(cfg["frozen_model_name"])
    arms_show = ["PCMC-0b_ref50_c25", win_arm, "PCMC-5_ens9_ms_coinc", "PCMC-6b_perm5_ms_coinc"]
    arms_show = [a for a in dict.fromkeys(arms_show) if a in bs["arm"].unique()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    sites = np.arange(1, 10)
    w = 0.8 / max(1, len(arms_show))
    for k, a in enumerate(arms_show):
        sub = bs.loc[bs["arm"] == a].sort_values("site_id")
        ax1.bar(sites + (k - 0.5 * (len(arms_show) - 1)) * w, sub["greedy_hits"], width=w, label=a)
    ax1.set_xticks(sites)
    ax1.set_xlabel("Physical Site ID (1..9)")
    ax1.set_ylabel("Matched Test Hits (/9)")
    ax1.set_title("A. Per-Site Held-Out Test Recovery Breakdown")
    ax1.legend(fontsize=7.5)
    ax1.grid(axis="y", alpha=0.3)

    ref_l = loso.loc[loso["arm"] == "PCMC-0b_ref50_c25"].set_index("omitted_site")["remaining_hits"]
    for a in arms_show:
        if a == "PCMC-0b_ref50_c25":
            continue
        sub_l = loso.loc[loso["arm"] == a].set_index("omitted_site")["remaining_hits"]
        ax2.plot(sites, (sub_l - ref_l).loc[sites], "o-", lw=2, label=f"{a} minus ref50_c25")
    ax2.axhline(0.0, color="black", linestyle="--", lw=1.2)
    ax2.set_xticks(sites)
    ax2.set_xlabel("Omitted Physical Site (LOSO)")
    ax2.set_ylabel("Delta Remaining Test Hits (/72)")
    ax2.set_title("B. Leave-One-Site-Out Sensitivity vs CPRR-1_c25")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    _save(fig, "fig6_site_level_and_loso.png")


def make_fig7() -> None:
    pert = pd.read_csv(EV / "frozen_pcmc_perturbations.csv")
    rep = pd.read_csv(EV / "frozen_pcmc_replay.csv")
    cfg = pd.read_json(ROOT / "configs" / "pcmc_frozen_model.json", typ="series")
    win_arm = str(cfg["frozen_model_name"])
    arms_show = [a for a in dict.fromkeys(["PCMC-0b_ref50_c25", win_arm, "PCMC-5_ens9_ms_coinc", "PCMC-6b_perm5_ms_coinc"]) if a in pert["arm"].unique()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    p_order = ["shift_-2.5m", "shift_-1.0m", "unperturbed", "shift_+1.0m", "shift_+2.5m"]
    for a in arms_show:
        sub = pert.loc[pert["arm"] == a].set_index("perturbation").loc[p_order]
        ax1.plot(p_order, sub["greedy_hits"], "o-", lw=2, label=a)
    ax1.set_ylabel("Held-Out Test Greedy Hits (/81)")
    ax1.set_title("A. Coordinate Perturbation Sensitivity (-2.5 m to +2.5 m)")
    ax1.legend(fontsize=7.5)
    ax1.grid(alpha=0.3)

    w_order = ["secondary_1pass_k1_t5", "primary_1pass_k3_t5", "secondary_1pass_k3_t10", "secondary_1pass_k3_t15", "secondary_1pass_k5_t5", "multipass_2passes_k3_t5", "multipass_3passes_k3_t5"]
    w_lbls = ["1p K=1\nt=5", "1p K=3\nt=5", "1p K=3\nt=10", "1p K=3\nt=15", "1p K=5\nt=5", "2p K=3\nt=5", "3p K=3\nt=5"]
    x = np.arange(len(w_order))
    bw = 0.8 / max(1, len(arms_show))
    for k, a in enumerate(arms_show):
        sub = rep.loc[rep["arm"] == a].set_index("workload").loc[w_order]
        ax2.bar(x + (k - 0.5 * (len(arms_show) - 1)) * bw, sub["greedy_rate"] * 100.0, width=bw, label=a)
    ax2.set_xticks(x)
    ax2.set_xticklabels(w_lbls, fontsize=8)
    ax2.set_ylabel("Recovery Rate (%)")
    ax2.set_title("B. Generalization Across Workloads & Multi-Pass Consensus")
    ax2.legend(fontsize=7.5)
    ax2.grid(axis="y", alpha=0.3)
    _save(fig, "fig7_perturbations_and_workloads.png")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    print(f"Generated 7 figures cleanly in {FIG}")


if __name__ == "__main__":
    main()
