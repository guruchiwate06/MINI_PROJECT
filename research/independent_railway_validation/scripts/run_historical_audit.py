#!/usr/bin/env python3
"""
Phase I: Comprehensive Historical Leakage, Duplicate Frame, Archived Baseline,
Seed-Collapsed Benchmark, and Paired Site-Level Statistical Audit.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import itertools
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(r"E:\Mini-Project\code\worktrees\MINI_PROJECT_indep_val")
DATA_VIVID = Path(r"E:\Mini-Project\data\Rail-VIVID")
DATA_V2 = Path(r"E:\Mini-Project\data\Rail-VIVID_TrackOT_V2")
OUT_DIR = REPO / "research" / "independent_railway_validation"
EV_DIR = OUT_DIR / "evidence"
EV_DIR.mkdir(parents=True, exist_ok=True)


def audit_window_overlaps() -> list[dict]:
    w_df = pd.read_csv(REPO / "model_training/artifacts/railvivid_v1/windows.csv")
    # Also check how split_indices rows index into valid_df (label != -1) or original windows.csv!
    # Wait: let's inspect max index in split_indices_random.json vs len(w_df) vs len(valid_df)
    valid_df = w_df[w_df["label"] != -1].reset_index(drop=True)
    # Wait: audit scripts in model_training/research_audit indexed sorted cached_window_features.csv or w_df!
    # Let's check exact row correspondence using start_idx, end_idx, run_id!
    # Wait: research_audit has split_overlap.csv, let's verify row alignment directly!
    rows_out = []
    audit_ev = REPO / "model_training/research_audit/evidence"
    # Sort w_df by (run_id, start_idx) if cache was in run/start order; let's check order of w_df first!
    for name, fname in [
        ("random", "split_indices_random.json"),
        ("block", "split_indices_block.json"),
        ("run", "split_indices_run.json"),
        ("spatial", "split_indices_spatial.json"),
        ("combined", "split_indices_combined.json"),
        ("purged_block", "purged_block_indices.json"),
        ("purged_spatial", "purged_spatial_indices.json"),
    ]:
        idx_map = json.loads((audit_ev / fname).read_text(encoding="utf-8"))
        # Determine whether indices refer to w_df (len 18775) or valid_df (len 16274)
        all_idx = [i for part in idx_map.values() for i in part]
        max_idx = max(all_idx)
        base_df = valid_df if max_idx < len(valid_df) else w_df
        part_intervals = {}
        for part_name, idxs in idx_map.items():
            sub = base_df.iloc[idxs]
            by_run = {}
            for r, grp in sub.groupby("run_id"):
                by_run[r] = list(zip(grp["start_idx"].astype(int), grp["end_idx"].astype(int)))
            part_intervals[part_name] = (sub, by_run)

        for pa, pb in [("train", "validation"), ("train", "test"), ("validation", "test")]:
            df_a, map_a = part_intervals[pa]
            df_b, map_b = part_intervals[pb]
            overlap_pairs = 0
            for r in set(map_a).intersection(map_b):
                ia = map_a[r]
                ib = map_b[r]
                # Count intersecting half-open intervals [s1, e1) and [s2, e2)
                # Fast sweep / compare since per-run <= 600 windows
                for s1, e1 in ia:
                    for s2, e2 in ib:
                        if s1 < e2 and s2 < e1:
                            overlap_pairs += 1
            shared_runs = len(set(df_a["run_id"]).intersection(set(df_b["run_id"])))
            pos_a = set(df_a.loc[df_a["label"] == 1, "site_id"].astype(int))
            pos_b = set(df_b.loc[df_b["label"] == 1, "site_id"].astype(int))
            rows_out.append({
                "protocol": name,
                "partition_a": pa,
                "partition_b": pb,
                "n_a": len(df_a),
                "n_b": len(df_b),
                "index_space_len": len(base_df),
                "overlapping_window_pairs": overlap_pairs,
                "shared_runs": shared_runs,
                "shared_positive_sites": len(pos_a.intersection(pos_b)),
            })
    return rows_out


def audit_duplicate_frames() -> dict:
    d3 = DATA_VIVID / "AtoB_22.5_3"
    d4 = DATA_VIVID / "AtoB_22.5_4"
    # Find image files inside d3 and d4
    f3 = {p.name: p for p in d3.rglob("*.jpg")} if d3.exists() else {}
    if not f3 and d3.exists():
        f3 = {p.name: p for p in d3.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    f4 = {p.name: p for p in d4.rglob("*.jpg")} if d4.exists() else {}
    if not f4 and d4.exists():
        f4 = {p.name: p for p in d4.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")}

    common = sorted(set(f3).intersection(f4))
    # Verify byte-level SHA-256 across ALL common files using 24 threads!
    def check_pair(name: str) -> tuple[bool, bool]:
        p3, p4 = f3[name], f4[name]
        s3, s4 = p3.stat().st_size, p4.stat().st_size
        if s3 != s4:
            return (False, False)
        h3 = hashlib.sha256(p3.read_bytes()).hexdigest()
        h4 = hashlib.sha256(p4.read_bytes()).hexdigest()
        return (True, h3 == h4)

    same_size = 0
    same_sha = 0
    if common:
        with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
            for sz_ok, sha_ok in ex.map(check_pair, common):
                same_size += int(sz_ok)
                same_sha += int(sha_ok)
    return {
        "AtoB_22.5_3_frames": len(f3),
        "AtoB_22.5_4_frames": len(f4),
        "shared_filenames": len(common),
        "identical_size_count": same_size,
        "identical_sha256_count": same_sha,
    }


def paired_site_stats(vals_a: np.ndarray, vals_b: np.ndarray) -> dict:
    """Exact paired statistics across N=9 physical sites (vals_a minus vals_b)."""
    diff = vals_a - vals_b
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    # Exact two-sided paired sign-flip permutation p-value (2^9 = 512 permutations!)
    obs_abs = abs(mean_d)
    ge_cnt = 0
    for signs in itertools.product([-1.0, 1.0], repeat=n):
        perm_m = abs(float(np.mean(diff * np.array(signs))))
        if perm_m >= obs_abs - 1e-12:
            ge_cnt += 1
    perm_p = ge_cnt / (2 ** n)
    # Exact site-cluster bootstrap 95% CI (50,000 resamples of sites)
    rng = np.random.default_rng(20261213)
    boots = rng.choice(diff, size=(50000, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    pos_sites = int(np.sum(diff > 1e-12))
    neg_sites = int(np.sum(diff < -1e-12))
    tie_sites = int(n - pos_sites - neg_sites)
    return {
        "n_sites": n,
        "mean_delta_hits_per_9opps": round(mean_d, 4),
        "mean_delta_rate_pp": round(mean_d / 9.0 * 100.0, 2),
        "sd_delta_hits": round(sd_d, 4),
        "bootstrap_95ci_hits": [round(ci_lo, 4), round(ci_hi, 4)],
        "bootstrap_95ci_rate_pp": [round(ci_lo / 9.0 * 100.0, 2), round(ci_hi / 9.0 * 100.0, 2)],
        "exact_sign_flip_p": round(perm_p, 5),
        "win_tie_loss_sites": f"{pos_sites}/{tie_sites}/{neg_sites}",
        "total_delta_over_81": int(round(np.sum(diff))),
    }


def audit_benchmarks_and_seeds() -> tuple[pd.DataFrame, dict]:
    # 1. Load V2 repair paired_primary (for archive_local_then_smooth, original_v2, blend25_18_narrow_weighted_e8, rf18_local_then_smooth)
    pp = pd.read_csv(REPO / "research/track_ot_v2_repair/evidence/heldout/paired_primary.csv")
    pp = pp[pp["selector"] == "greedy"].copy()
    pp["hits"] = pp["both"] + pp["method_only"]
    pp_summary = pp.groupby(["arm", "site_id"], as_index=False)["hits"].sum()

    # 2. Load CPRR by_site (for CPRR-0, CPRR-1, CPRR-3f)
    cprr_bs = pd.read_csv(REPO / "research/continuous_physics_referral_ranking/evidence/frozen_cprr_by_site.csv")
    cprr_rep = pd.read_csv(REPO / "research/continuous_physics_referral_ranking/evidence/frozen_cprr_replay.csv")

    # 3. Load PCMC by_site & strata & replay
    pcmc_bs = pd.read_csv(REPO / "research/physics_calibrated_multiscale_consensus/evidence/frozen_pcmc_by_site.csv")
    pcmc_st = pd.read_csv(REPO / "research/physics_calibrated_multiscale_consensus/evidence/frozen_pcmc_strata.csv")
    pcmc_rep = pd.read_csv(REPO / "research/physics_calibrated_multiscale_consensus/evidence/frozen_pcmc_replay.csv")

    # 4. Also check PCMC pickles directly across the 3 seeds (42, 43, 44) & 9 runs!
    seed_stats_from_strata = {}
    for arm, grp in pcmc_st[pcmc_st["stratum_type"] == "seed"].groupby("arm"):
        vals = grp["greedy_hits"].to_numpy(dtype=float)  # each is out of 27 opportunities
        seed_stats_from_strata[arm] = {
            "seed_hits": [int(x) for x in vals],
            "seed_collapsed_mean_27": round(float(np.mean(vals)), 3),
            "seed_collapsed_sd_27": round(float(np.std(vals, ddof=1)), 3),
            "seed_collapsed_rate": round(float(np.mean(vals) / 27.0), 4),
        }

    # Assemble comparable per-site vector (sites 1..9, each /9 opps) for key arms
    site_vectors = {}
    for arm in ["archive_local_then_smooth", "original_v2", "blend25_18_narrow_weighted_e8_local_then_smooth", "rf18_local_then_smooth"]:
        sub = pp_summary[pp_summary["arm"] == arm].sort_values("site_id")
        if len(sub) == 9:
            site_vectors[arm] = sub["hits"].to_numpy(dtype=float)
    for arm in ["CPRR-0_ref50", "CPRR-1_c25", "CPRR-3f_res25_hgb_morph_det"]:
        sub = cprr_bs[cprr_bs["arm"] == arm].sort_values("site_id")
        if len(sub) == 9:
            site_vectors[arm] = sub["hits"].to_numpy(dtype=float)
    for arm in ["PCMC-0_ref50_c0", "PCMC-0b_ref50_c25", "PCMC-2_perm5_base", "PCMC-1_ens9_base", "PCMC-3_ens9_reg_b1", "PCMC-6_perm5_raw_coinc"]:
        sub = pcmc_bs[pcmc_bs["arm"] == arm].sort_values("site_id")
        if len(sub) == 9:
            site_vectors[arm] = sub["greedy_hits"].to_numpy(dtype=float)

    # Also pull spatial_benchmark primary 1-pass K=3 t=5m origins 0.0 and 2.5 arms for reconciliation
    sb = pd.read_csv(REPO / "model_training/rail_care/evidence/spatial_benchmark/summary.csv")
    sb_p = sb[(sb["budget"] == 3) & (sb["tolerance_m"] == 5.0) & (sb["origin_m"].isin([0.0, 2.5]))]

    rows = []
    for arm, vec in site_vectors.items():
        # Check joint (1,2,3,6,7,8,9 -> idx 0,1,2,5,6,7,8) vs turnout (4,5 -> idx 3,4)
        j_hits = int(vec[[0, 1, 2, 5, 6, 7, 8]].sum())
        t_hits = int(vec[[3, 4]].sum())
        total81 = int(vec.sum())
        # Effective seed-collapsed denominator: 27 physical (run, site) opportunities -> mean hits / 27
        mean27 = total81 / 3.0
        # Site-level hit rates (out of 9)
        site_rates = vec / 9.0
        site_mean_rate = float(np.mean(site_rates))
        site_sd_rate = float(np.std(site_rates, ddof=1))
        # Stratified LOO min/max over 72
        loo = [total81 - int(v) for v in vec]
        st = seed_stats_from_strata.get(arm, {})
        rows.append({
            "arm": arm,
            "raw_hits_81": total81,
            "raw_rate_pct": round(total81 / 81.0 * 100.0, 2),
            "seed_collapsed_mean_27": round(mean27, 2),
            "seed_hits_per_27": ";".join(map(str, st.get("seed_hits", []))) if st else "single_or_collapsed",
            "seed_sd_27": st.get("seed_collapsed_sd_27", np.nan),
            "joint_hits_63": j_hits,
            "joint_rate_pct": round(j_hits / 63.0 * 100.0, 2),
            "turnout_hits_18": t_hits,
            "turnout_rate_pct": round(t_hits / 18.0 * 100.0, 2),
            "site_mean_rate_pct": round(site_mean_rate * 100.0, 2),
            "site_sd_rate_pct": round(site_sd_rate * 100.0, 2),
            "loo_min_72": min(loo),
            "loo_max_72": max(loo),
            "per_site_hits_of_9": ";".join(f"S{i+1}:{int(v)}" for i, v in enumerate(vec)),
        })
    bench_df = pd.DataFrame(rows)
    bench_df.to_csv(OUT_DIR / "SEED_COLLAPSED_BENCHMARK_RESULTS.csv", index=False)

    # Paired comparisons at N=9 physical sites
    paired = {
        "PCMC-2_perm5_base__vs__PCMC-0b_ref50_c25": paired_site_stats(site_vectors["PCMC-2_perm5_base"], site_vectors["PCMC-0b_ref50_c25"]),
        "PCMC-3_ens9_reg_b1__vs__PCMC-0b_ref50_c25": paired_site_stats(site_vectors["PCMC-3_ens9_reg_b1"], site_vectors["PCMC-0b_ref50_c25"]),
        "PCMC-2_perm5_base__vs__rf18_local_then_smooth": paired_site_stats(site_vectors["PCMC-2_perm5_base"], site_vectors["rf18_local_then_smooth"]),
        "PCMC-3_ens9_reg_b1__vs__rf18_local_then_smooth": paired_site_stats(site_vectors["PCMC-3_ens9_reg_b1"], site_vectors["rf18_local_then_smooth"]),
        "PCMC-2_perm5_base__vs__archive_local_then_smooth": paired_site_stats(site_vectors["PCMC-2_perm5_base"], site_vectors["archive_local_then_smooth"]),
        "PCMC-3_ens9_reg_b1__vs__archive_local_then_smooth": paired_site_stats(site_vectors["PCMC-3_ens9_reg_b1"], site_vectors["archive_local_then_smooth"]),
        "rf18_local_then_smooth__vs__archive_local_then_smooth": paired_site_stats(site_vectors["rf18_local_then_smooth"], site_vectors["archive_local_then_smooth"]),
        "CPRR-0_ref50__vs__rf18_local_then_smooth": paired_site_stats(site_vectors["CPRR-0_ref50"], site_vectors["rf18_local_then_smooth"]),
        "blend25_18_narrow_weighted_e8__vs__archive_local_then_smooth": paired_site_stats(site_vectors["blend25_18_narrow_weighted_e8_local_then_smooth"], site_vectors["archive_local_then_smooth"]),
    }

    # Check archival RF+TCN claims across spatial_benchmark + followup
    sb_rows = sb_p[["origin_m", "arm", "matches", "common_matches"]].to_dict(orient="records")
    sb_alt = sb[(sb["origin_m"] == 0.0) & (sb["arm"].isin(["rf_tcn_local", "rf_tcn_moving_average", "rf_local", "rf_tcn"]))][["arm", "budget", "tolerance_m", "matches"]].to_dict(orient="records")

    # Feature order summary
    fo = pd.read_csv(REPO / "research/physics_calibrated_multiscale_consensus/evidence/phase_c_feature_order_dev.csv")
    fo_summary = []
    for mf_prefix, label in [("rf_mfsqrt", "sqrt(4/18)"), ("rf_mf0.5", "0.5(9/18)"), ("rf_mf1.0", "1.0(18/18)")]:
        sub = fo[fo["spec"].str.startswith(mf_prefix)]
        fo_summary.append({
            "max_features": label,
            "n_orders": len(sub),
            "oof_min": int(sub["oof_k3_greedy"].min()),
            "oof_max": int(sub["oof_k3_greedy"].max()),
            "mean_prob_diff": round(float(sub["mean_abs_prob_diff_vs_ref"].mean()), 5),
        })

    return bench_df, {
        "paired_site_stats": paired,
        "spatial_benchmark_primary": sb_rows,
        "spatial_benchmark_alt_budgets_tols": sb_alt,
        "feature_order_summary": fo_summary,
    }


def main() -> None:
    overlaps = audit_window_overlaps()
    dup_frames = audit_duplicate_frames()
    bench_df, extra = audit_benchmarks_and_seeds()
    out = {
        "window_overlaps": overlaps,
        "duplicate_frames": dup_frames,
        **extra,
    }
    (EV_DIR / "historical_audit_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("WINDOW OVERLAPS:")
    for r in overlaps:
        if r["overlapping_window_pairs"] > 0 or r["protocol"] in ("combined", "purged_block", "purged_spatial"):
            print(" ", r)
    print("\nDUPLICATE FRAMES:", dup_frames)
    print("\nSEED COLLAPSED BENCHMARK:")
    print(bench_df.to_string(index=False))
    print("\nPAIRED N=9 SITE STATS:")
    for k, v in extra["paired_site_stats"].items():
        print(f"  {k}: {v}")
    print("\nFEATURE ORDER:", extra["feature_order_summary"])


if __name__ == "__main__":
    main()
