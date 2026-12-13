"""Generate publication-grade CPRR campaign figures directly from verified public CSV evidence."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
FIGURES = ROOT / "figures"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "figure.titlesize": 12.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def fig1_architecture_flow() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.3, 2.3, 1.8, 1.3, "#EDF2F7", "#2D3748", "1. Raw Vibration\n(18 Robust+Entropy)\n6 ch x 3 stats"),
        (2.5, 2.3, 1.9, 1.3, "#EBF8FF", "#2B6CB0", "2. Soft-Ambig RF\nWindow Scores\n(Continuous 0.5m)"),
        (4.8, 2.3, 2.0, 1.3, "#E6FFFA", "#285E61", "3. Adaptive Scale\nBox-5 / Box-10 Gate\n+ +/-2.5m Centroid"),
        (7.2, 2.3, 2.1, 1.3, "#FAF5FF", "#553C9A", "4. Candidate Features\n42 Physics/Morph/Ctx\n(Zero TCN, Zero Target)"),
        (9.7, 2.3, 2.0, 1.3, "#F0FFF4", "#276749", "5. Residual Ranker\n& NMS (>20m, K=3)\nPhysical Referrals"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        patch = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1A202C")

    for x0, x1 in [(2.18, 2.42), (4.48, 4.72), (6.88, 7.12), (9.38, 9.62)]:
        ax.annotate("", xy=(x1, 2.95), xytext=(x0, 2.95), arrowprops=dict(arrowstyle="->", lw=1.8, color="#4A5568"))

    # Bottom governance guardrails bar
    guard = mpatches.FancyBboxPatch((0.3, 0.45), 11.4, 1.15, boxstyle="round,pad=0.08", facecolor="#FFF5F5", edgecolor="#C53030", linewidth=1.3, linestyle="--")
    ax.add_patch(guard)
    ax.text(
        6.0, 1.02,
        "STRICT PARTITION & CAUSALITY GUARDRAILS:   (a) Bitwise-complement OOF (3-k): zero shared runs & zero shared sites   "
        "(b) Zero GPS/lat/lon/chainage/test-distance predictors   (c) Observed-support gap isolation   (d) Single locked test replay",
        ha="center", va="center", fontsize=8.5, color="#9B2C2C", fontweight="semibold"
    )
    ax.set_title("Continuous Physics-Aware Referral Ranking (CPRR) End-to-End Architecture", fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "cprr_architecture_flow.png", bbox_inches="tight")
    plt.close(fig)


def fig2_remaining_misses_and_oracle() -> None:
    tax = pd.read_csv(EVIDENCE / "phase_b_remaining_taxonomy.csv")
    ora = pd.read_csv(EVIDENCE / "phase_b_oracle_headroom.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    by_s = tax.sort_values("site_id")
    xp = np.arange(len(by_s))
    r45 = by_s["miss_in_nms_rank_4_5"].to_numpy()
    r6_10 = by_s["miss_in_nms_rank_6_10"].to_numpy()
    blk20 = by_s["miss_blocked_by_20m_spacing"].to_numpy()
    other = np.maximum(0, by_s["misses_ref50"].to_numpy() - r45 - r6_10 - blk20)
    ax1.bar(xp, r45, label="NMS Rank 4-5 (Recoverable Rank Margin)", color="#2B6CB0", edgecolor="#1A202C")
    ax1.bar(xp, blk20, bottom=r45, label="Blocked by >20m Spacing Constraint", color="#DD6B20", edgecolor="#1A202C")
    ax1.bar(xp, r6_10, bottom=r45 + blk20, label="NMS Rank 6-10", color="#805AD5", edgecolor="#1A202C")
    ax1.bar(xp, other, bottom=r45 + blk20 + r6_10, label="Weak / Unshifted Peak >5m", color="#718096", edgecolor="#1A202C")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([f"S{int(i)}" for i in by_s["site_id"]])
    ax1.set_title("CPRR_REFERENCE_50 (50/81): Breakdown of 31 Remaining Misses")
    ax1.set_xlabel("Physical Site ID (Anonymized Corridor Index)")
    ax1.set_ylabel("Missed Site-Traversals (Out of 9)")
    ax1.legend(fontsize=7.5)

    y_pos = np.arange(len(ora))
    colors = ["#4A5568" if "ref50" in s and "r3" not in s and "nms" not in s else ("#DD6B20" if "nms" in s else "#C53030") for s in ora["oracle_pool"]]
    ax2.barh(y_pos, ora["oracle_max_hits"], color=colors, edgecolor="#1A202C", linewidth=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ora["oracle_pool"], fontsize=8)
    ax2.invert_yaxis()
    ax2.axvline(50, color="#2B6CB0", ls="--", lw=1.4, label="CPRR_REFERENCE_50 (50/81)")
    for i, val in enumerate(ora["oracle_max_hits"]):
        ax2.text(val + 0.8, i, f"{int(val)}/81", va="center", fontsize=8, fontweight="bold")
    ax2.set_xlim(0, 92)
    ax2.set_xlabel("Upper-Bound Hits / 81 (NONDEPLOYABLE ORACLE)")
    ax2.set_title("Nondeployable Oracle Candidate Pool Headroom")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "remaining_31_misses_and_oracle.png", bbox_inches="tight")
    plt.close(fig)


def fig3_phase_d_ranking_dev() -> None:
    df = pd.read_csv(EVIDENCE / "phase_d_ranking_dev.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=200)
    colors = {"D1_nonlearned": "#718096", "D2_learned": "#DD6B20", "D4_residual": "#2B6CB0"}
    c_list = [colors.get(s, "#2B6CB0") for s in df["stage"]]
    y_pos = np.arange(len(df))
    ax1.barh(y_pos, df["oof_k3_greedy"], color=c_list, edgecolor="#1A202C", lw=0.6)
    ax1.axvline(276, color="#E53E3E", ls="--", lw=1.3, label="ref50 baseline (276/585)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["model_name"], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlim(100, 305)
    ax1.set_xlabel("Double-Disjoint OOF K=3 Hits (/585)")
    ax1.set_title("Phase D: Candidate Ranking on Strict DEV OOF")
    for i, v in enumerate(df["oof_k3_greedy"]):
        ax1.text(v + 2, i, f"{int(v)}", va="center", fontsize=8)
    ax1.legend(loc="lower right")

    ax2.scatter(df["oof_k3_mae_m"], df["oof_k3_greedy"], c=c_list, s=75, edgecolors="#1A202C", zorder=3)
    for r in df.itertuples(index=False):
        if r.model_name in ("ref50_det_soft_box10", "res25_hgb_shallow", "prominence_only", "logreg_l2_cand_phys"):
            ax2.annotate(r.model_name, (r.oof_k3_mae_m, r.oof_k3_greedy), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    ax2.axhline(276, color="#E53E3E", ls="--", lw=1.1)
    ax2.set_xlabel("OOF K=3 Localization MAE (m) [lower is better]")
    ax2.set_ylabel("OOF K=3 Hits (/585) [higher is better]")
    ax2.set_title("Accuracy-Localization Tradeoff on Strictly Disjoint OOF")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase_d_ranking_dev_curves.png", bbox_inches="tight")
    plt.close(fig)


def fig4_phase_e_adaptive_scales() -> None:
    df = pd.read_csv(EVIDENCE / "phase_e_adaptive_spatial_dev.csv")
    sub = df.loc[df["extractor"] == "box10_local_max"].copy()
    fig, ax1 = plt.subplots(figsize=(9.5, 4.3), dpi=200)
    x = np.arange(len(sub))
    cols = ["#2B6CB0" if "morph_adaptive" in m else ("#E53E3E" if "ref50" in m else "#718096") for m in sub["spatial_method"]]
    bars = ax1.bar(x, sub["oof_k3_greedy"], color=cols, edgecolor="#1A202C", width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sub["spatial_method"], rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Double-Disjoint OOF K=3 Hits (/585)")
    ax1.set_ylim(200, 295)
    for b, v in zip(bars, sub["oof_k3_greedy"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{int(v)}", ha="center", fontsize=8, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, sub["val_k1_mae_m"], color="#276749", marker="o", lw=2, label="Outer-Val K=1 MAE (m)")
    ax2.set_ylabel("Outer-Val K=1 MAE (m)", color="#276749")
    ax2.set_ylim(0.8, 2.4)
    ax1.set_title("Phase E: Fixed Box Radii vs Morphology-Adaptive Box5/Box10 Gating (DEV)")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase_e_adaptive_scales.png", bbox_inches="tight")
    plt.close(fig)


def fig5_nuisance_and_fusion() -> None:
    f_df = pd.read_csv(EVIDENCE / "phase_f_nuisance_rejection_dev.csv")
    g_df = pd.read_csv(EVIDENCE / "phase_g_candidate_fusion_dev.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)

    piv = f_df.pivot(index="feature_family", columns="scoring", values="oof_k3_greedy")
    piv[["pure_ranker", "res25_blend"]].plot(kind="bar", ax=ax1, color=["#DD6B20", "#2B6CB0"], edgecolor="#1A202C")
    ax1.axhline(276, color="#E53E3E", ls="--", lw=1.2, label="ref50 (276)")
    ax1.set_title("Phase F: Physics Nuisance Feature Ablations (OOF /585)")
    ax1.set_ylabel("OOF K=3 Hits (/585)")
    ax1.tick_params(axis="x", rotation=22)
    ax1.set_ylim(180, 290)
    ax1.legend(fontsize=7.5)

    pairs = [("pairwise", "pairwise_no_tcn_41", "pairwise_with_tcn_45"), ("listwise", "listwise_no_tcn_41", "listwise_with_tcn_45"), ("logreg", "logreg_no_tcn_41", "logreg_with_tcn_45")]
    m_map = g_df.set_index("fusion_arm")["oof_k3_greedy"].to_dict()
    labels = [p[0] for p in pairs]
    no_tcn = [m_map[p[1]] for p in pairs]
    with_tcn = [m_map[p[2]] for p in pairs]
    xp = np.arange(len(labels))
    w = 0.34
    b1 = ax2.bar(xp - w / 2, no_tcn, width=w, label="Physics-Only (No TCN)", color="#2B6CB0", edgecolor="#1A202C")
    b2 = ax2.bar(xp + w / 2, with_tcn, width=w, label="+ Repaired TCN Features", color="#C53030", edgecolor="#1A202C")
    ax2.axhline(276, color="#4A5568", ls="--", lw=1.1, label="ref50 (276)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(240, 282)
    ax2.set_ylabel("OOF K=3 Hits (/585)")
    ax2.set_title("Phase G: Candidate-Level TCN Fusion Hurts Every Ranker")
    for b in list(b1) + list(b2):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{int(b.get_height())}", ha="center", fontsize=8)
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase_fg_nuisance_and_fusion.png", bbox_inches="tight")
    plt.close(fig)


def fig6_replay_and_loso() -> None:
    rep = pd.read_csv(EVIDENCE / "frozen_cprr_replay.csv")
    loso = pd.read_csv(EVIDENCE / "frozen_cprr_loso.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=200)
    prim = rep.loc[rep["workload"] == "primary_1pass_k3_t5"].copy()
    x = np.arange(len(prim))
    cols = ["#276749" if w == 1 else ("#2B6CB0" if "ref50" in a else "#718096") for a, w in zip(prim["arm"], prim["is_frozen_winner"])]
    bars = ax1.bar(x, prim["greedy_hits"], color=cols, edgecolor="#1A202C")
    ax1.axhline(47, color="#A0AEC0", ls=":", lw=1.3, label="18-feat RF grid (47/81)")
    ax1.axhline(50, color="#2B6CB0", ls="--", lw=1.3, label="CPRR_REFERENCE_50 (50/81)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(prim["arm"], rotation=25, ha="right", fontsize=7.8)
    ax1.set_ylabel("Primary 1-Pass K=3 Tol<=5m Hits (/81)")
    ax1.set_ylim(38, max(58, int(prim["greedy_hits"].max()) + 6))
    for b, g, e in zip(bars, prim["greedy_hits"], prim["exact_hits"]):
        ax1.text(b.get_x() + b.get_width() / 2, g + 0.5, f"{int(g)} ({int(e)}e)", ha="center", fontsize=7.5, fontweight="bold")
    ax1.set_title("Phase K: Locked Retrospective Primary Replay Across Arms")
    ax1.legend(loc="lower right", fontsize=7.5)

    win_arm = str(prim.loc[prim["is_frozen_winner"] == 1, "arm"].iloc[0])
    sub_l = loso.loc[loso["arm"].isin([win_arm, "CPRR-2_adaptive", "CPRR-3b_res25_hgb_phys42", "CPRR-4b_adaptive_res25_hgb"])].copy()
    piv_l = sub_l.pivot(index="left_out_site", columns="arm", values="delta_vs_ref50")
    piv_l.plot(kind="bar", ax=ax2, edgecolor="#1A202C", width=0.72)
    ax2.axhline(0, color="#1A202C", lw=1.0)
    ax2.set_title("Phase K: Leave-One-Site-Out (LOSO) Delta vs Ref50 (72 opps)")
    ax2.set_xlabel("Left-Out Physical Site ID")
    ax2.set_ylabel("Hit Delta vs CPRR_REFERENCE_50")
    ax2.tick_params(axis="x", rotation=0)
    ax2.legend(fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase_k_replay_and_loso.png", bbox_inches="tight")
    plt.close(fig)


def fig7_per_site_and_perturbations() -> None:
    by_site = pd.read_csv(EVIDENCE / "frozen_cprr_by_site.csv")
    pert = pd.read_csv(EVIDENCE / "frozen_cprr_perturbations.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=200)

    piv = by_site.pivot(index="arm", columns="site_id", values="hits")
    im = ax1.imshow(piv.to_numpy(float), cmap="YlGnBu", vmin=0, vmax=9, aspect="auto")
    ax1.set_xticks(np.arange(9))
    ax1.set_xticklabels([f"S{i}" for i in piv.columns])
    ax1.set_yticks(np.arange(len(piv.index)))
    ax1.set_yticklabels(piv.index, fontsize=7.5)
    for i in range(len(piv.index)):
        for j in range(9):
            v = int(piv.iloc[i, j])
            ax1.text(j, i, f"{v}/9", ha="center", va="center", fontsize=7.5, color=("white" if v >= 6 else "black"))
    ax1.set_title("Phase K: Per-Site Primary Recovery (/9 per site)")
    ax1.grid(False)
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)

    g_pert = pert.loc[pert["perturb_type"] == "gaussian_sigma_m"]
    for arm, sub in g_pert.groupby("arm"):
        ax2.errorbar(
            sub["param"], sub["mean_hits"],
            yerr=[sub["mean_hits"] - sub["min_hits"], sub["max_hits"] - sub["mean_hits"]],
            marker="o", capsize=4, lw=1.8, label=arm
        )
    ax2.axhline(50, color="#2B6CB0", ls="--", lw=1.1, label="Ref50 unperturbed (50)")
    ax2.set_xlabel("Additive Coordinate Noise sigma (m)")
    ax2.set_ylabel("Mean Primary Hits (/81, +/- min/max)")
    ax2.set_title("Coordinate Perturbation Sensitivity Under Continuous Scoring")
    ax2.legend(fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase_k_per_site_deltas.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    setup_style()
    fig1_architecture_flow()
    fig2_remaining_misses_and_oracle()
    fig3_phase_d_ranking_dev()
    fig4_phase_e_adaptive_scales()
    fig5_nuisance_and_fusion()
    fig6_replay_and_loso()
    fig7_per_site_and_perturbations()
    print(f"Generated 7 CPRR figures cleanly in {FIGURES}")


if __name__ == "__main__":
    main()
