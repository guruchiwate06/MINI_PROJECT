"""Compare label-free DR-Train rankings on frozen date, route and vehicle splits."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timedelta
from importlib.metadata import version
from itertools import pairwise
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from run_dr_train_canonical_numeric_qc import read_json, write_json
from run_phase3_waveforms import CABINETS
from recheck_dr_train_channel_eight import digest

SEED = 71410
BOOTSTRAPS = 299
MARGIN = timedelta(days=7)
BAND_NAMES = tuple(f"band_{i}" for i in range(5))
VARIANTS = ("short_windows", "resampled", "noise", "missing_rear")
SPECTRUM_ONLY = {"short_windows", "resampled"}


def feature_vector(row, variant=None):
    values = []
    for mount in CABINETS:
        entry = row["channels"][mount]
        if variant in VARIANTS[:-1]:
            entry = {**entry, **entry["variants"][variant]}
        powers = np.array([entry[name] for name in BAND_NAMES])
        total = powers.sum()
        if total <= 0 or entry["centered_rms"] <= 0:
            return None
        values.extend([np.log(entry["centered_rms"]), *np.sqrt(powers / total)])
    return np.asarray(values)


def exclude_duplicates(rows):
    """Return conservative exclusions using decoded checks and a bounded prefix shortlist."""
    hashes = defaultdict(set)
    signatures = defaultdict(list)
    for i, row in enumerate(rows):
        for mount, entry in row["channels"].items():
            hashes[entry["decoded_hash"]].add(i)
            if entry["duplicate_signature"] is not None:
                key = (row["identity"][0], mount, entry["samples"])
                signatures[key].append((i, entry["duplicate_signature"]))
    blocked = set().union(*(indices for indices in hashes.values() if len(indices) > 1))
    for group in signatures.values():
        if len(group) > 1:
            tree = cKDTree([signature for _, signature in group])
            for a, b in tree.query_pairs(0.16):
                if group[a][0] != group[b][0]:
                    blocked.update((group[a][0], group[b][0]))
    return blocked


def date_split(days, eligible):
    unique_days = sorted(set(days[eligible]))
    cut = max(1, math.floor(0.8 * len(unique_days)))
    if cut == len(unique_days):
        raise ValueError("Need at least two dates for an out-of-time split")
    cut_day = unique_days[cut]
    return eligible & (days < cut_day - MARGIN), eligible & (days >= cut_day)


def fit_models(x, has_amplitude=True):
    center = np.median(x, axis=0)
    scale = (np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)) / 1.349
    nonconstant = scale > 1e-9
    if np.count_nonzero(nonconstant) < 3:
        raise ValueError("Insufficient varying features for covariance and PCA")
    center, scale = center[nonconstant], scale[nonconstant]

    def standardize(values):
        return (values[:, nonconstant] - center) / scale

    z = standardize(x)
    # Winsorize only the covariance/PCA fit so isolated training values do not
    # determine the center and basis. Test deviations remain unbounded.
    clipped = np.clip(z, -8, 8)
    covariance = LedoitWolf().fit(clipped)
    pca = PCA(n_components=0.90, svd_solver="full").fit(clipped)
    forest = IsolationForest(n_estimators=128, max_samples=min(256, len(z)),
                             random_state=SEED, n_jobs=1).fit(z)
    amplitude = np.zeros(len(nonconstant), dtype=bool)
    amplitude[::6] = has_amplitude
    amplitude = amplitude[nonconstant]

    def score(values):
        test = standardize(values)
        outputs = {
            "robust_spectral": np.mean(np.abs(test[:, ~amplitude]), axis=1),
            "shrinkage_mahalanobis": np.sqrt(covariance.mahalanobis(test)),
            "isolation_forest": -forest.score_samples(test),
            "pca_reconstruction": np.mean((test - pca.inverse_transform(pca.transform(test))) ** 2, axis=1),
        }
        if amplitude.any():
            outputs["robust_amplitude"] = np.mean(np.abs(test[:, amplitude]), axis=1)
        return outputs

    return score, dict(active_features=int(nonconstant.sum()), pca_components=int(pca.n_components_))


def rank_agreement(left, right, top=True):
    if np.ptp(left) == 0 or np.ptp(right) == 0:
        rho = None
    else:
        rho = float(spearmanr(left, right).statistic)
    if not top:
        return rho
    # Use fractional membership at the cutoff to avoid resolving ties by row order.
    size = max(1, math.ceil(len(left) * 0.1))

    def weights(values):
        cutoff = np.partition(values, len(values) - size)[len(values) - size]
        above, equal = values > cutoff, values == cutoff
        return above + equal * ((size - above.sum()) / equal.sum())

    return dict(spearman=rho, top_decile_soft_overlap=float(np.minimum(weights(left), weights(right)).sum() / size))


def date_bootstrap(dates, statistic):
    unique = sorted(set(dates))
    if len(unique) < 8:
        return None
    blocks = [np.flatnonzero(dates == day) for day in unique]
    rng = np.random.default_rng(SEED)
    values = [statistic(np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]))
              for _ in range(BOOTSTRAPS)]
    valid = [value for value in values if value is not None]
    return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) >= 0.9 * BOOTSTRAPS else None


def split_result(x, variants, dates, train, test, speed, has_amplitude=True):
    summary = {"train_traversals": int(train.sum()), "test_traversals": int(test.sum()),
               "train_dates": len(set(dates[train])), "test_dates": len(set(dates[test]))}
    if len(set(dates[train]) & set(dates[test])):
        raise ValueError("Calendar-date leakage")
    if summary["train_traversals"] < 64 or summary["test_traversals"] < 20:
        return {**summary, "status": "insufficient_support"}
    scorer, model_details = fit_models(x[train], has_amplitude)
    training_scores, scores = scorer(x[train]), scorer(x[test])
    test_dates = dates[test]
    test_weeks = np.array([f"{day.isocalendar().year}-{day.isocalendar().week:02d}" for day in test_dates])
    summary.update(status="estimated", test_calendar_weeks=len(set(test_weeks)), **model_details)
    reports = {}
    for method, values in scores.items():
        percentile = np.searchsorted(np.sort(training_scores[method]), values, side="right") / train.sum()
        by_speed = []
        for low, high in ((1, 6), (6, 10), (10, 14), (14, 24.01)):
            cell = (speed[test] >= low) & (speed[test] < high)
            if cell.sum() >= 20:
                by_speed.append(dict(speed_m_s=[low, high], n=int(cell.sum()),
                                     test_dates=len(set(dates[test][cell])),
                                     median_reference_percentile=float(np.median(percentile[cell]))))
        reports[method] = {
            "median_training_reference_percentile": float(np.median(percentile)),
            "fraction_above_training_95th_percentile": float(np.mean(percentile > 0.95)),
            "median_reference_percentile_ci95_date_blocks": date_bootstrap(
                test_dates, lambda i: float(np.median(percentile[i]))),
            "median_reference_percentile_ci95_week_blocks": date_bootstrap(
                test_weeks, lambda i: float(np.median(percentile[i]))),
            "variants": {},
            "by_speed": by_speed,
        }
    for variant, array in variants.items():
        alt_scores = scorer(array[test])
        for method, values in scores.items():
            if method == "robust_amplitude" and variant in SPECTRUM_ONLY:
                # These variants replace spectral descriptors only. Agreement on
                # unchanged amplitude would be a property of the test setup.
                continue
            shifted = alt_scores[method]
            reports[method]["variants"][variant] = {
                **rank_agreement(values, shifted),
                "spearman_ci95_date_blocks": date_bootstrap(
                    test_dates, lambda i: rank_agreement(values[i], shifted[i], top=False)),
                "spearman_ci95_week_blocks": date_bootstrap(
                    test_weeks, lambda i: rank_agreement(values[i], shifted[i], top=False)),
            }
    summary["methods"] = reports
    summary["baseline_rank_agreement"] = {
        f"{left}__{right}": rank_agreement(scores[left], scores[right])
        for i, left in enumerate(scores) for right in list(scores)[i + 1:]
    }
    return summary


def support_key(row):
    gps = row["gps"]
    if gps["status"] != "route_supported":
        return None
    return (row["identity"][4], gps["layout_direction"], gps["chainage_start_m"] // 250,
            gps["chainage_end_m"] // 250, gps["speed_proxy_m_s"] // 2)


def compare_vehicle(rows, vectors):
    matched = defaultdict(lambda: defaultdict(list))
    for row, vector in zip(rows, vectors):
        support = support_key(row)
        if support:
            vehicle, day = row["identity"][:2]
            # Dimensionless spectra remain comparable as digital waveform descriptors.
            # Different sample rates prevent interpreting these differences in absolute Hz.
            matched[day, support][vehicle].append(vector[[1, 2, 3, 4, 5, 7, 8, 9, 10, 11]] ** 2)
    pairs = [(day, np.median(group["LRV4313"], axis=0) - np.median(group["LRV4306"], axis=0))
             for (day, _), group in matched.items() if len(group) == 2]
    if not pairs:
        return {"matched_cells": 0, "matched_dates": 0}
    dates = np.asarray([day for day, _ in pairs])
    diff = np.asarray([value for _, value in pairs])
    return {"matched_cells": len(pairs), "matched_dates": len(set(dates)),
            "median_lrv4313_minus_lrv4306_band_share": np.median(diff, axis=0).tolist(),
            "ci95_by_date": [date_bootstrap(dates, lambda idx: float(np.median(diff[idx, j])))
                             for j in range(diff.shape[1])]}


def repeatability(rows, vectors):
    """Compare matched-cabinet RMS distances within a day and between adjacent dates."""
    groups = defaultdict(lambda: defaultdict(list))
    for row, vector in zip(rows, vectors):
        support = support_key(row)
        if support:
            vehicle, day, seq1, seq2 = row["identity"][:4]
            groups[vehicle, support][day].append(((seq1, seq2), vector[::6]))
    differences = defaultdict(list)
    for (vehicle, _), records in groups.items():
        day_means = {}
        within = {}
        for date, measures in records.items():
            acquisition = defaultdict(list)
            for seq, vector in measures:
                acquisition[seq].append(vector)
            means = [np.median(group, axis=0) for group in acquisition.values()]
            day_means[date] = np.median(means, axis=0)
            if len(means) >= 2:
                within[date] = float(np.median([np.mean(np.abs(a - b))
                    for i, a in enumerate(means) for b in means[i + 1:]]))
        for left, right in pairwise(sorted(day_means)):
            if left not in within:
                continue
            between = float(np.mean(np.abs(day_means[left] - day_means[right])))
            differences[vehicle].append((left, right, within[left], between))
    results = {}
    for vehicle, values in differences.items():
        # Collapse to nonoverlapping calendar months, keeping pairs wholly within their month.
        values = [row for row in values if row[0][:6] == row[1][:6]]
        if not values:
            continue
        blocks = np.asarray([a[:6] for a, _, _, _ in values])
        within = np.asarray([a for _, _, a, _ in values])
        between = np.asarray([b for _, _, _, b in values])
        delta = between - within
        results[vehicle] = dict(
            matched_cells=len(values), calendar_months=len(set(blocks)),
            median_within_day_log_rms_distance=float(np.median(within)),
            median_between_day_log_rms_distance=float(np.median(between)),
            median_paired_difference=float(np.median(delta)),
            ci95_calendar_month_blocks=date_bootstrap(blocks, lambda i: float(np.median(delta[i]))))
    return results


def run(root, output):
    if root.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Point to a private feature directory outside the worktree")
    summary = read_json(root / "aggregate.json")
    batches = sorted(root.glob("features_*.json"))
    rows = [row for file in batches for row in read_json(file)["rows"]]
    if (summary["mode"] != "full" or len(rows) != summary["level1_eligible"]
            or len({tuple(row["identity"]) for row in rows}) != len(rows)):
        raise ValueError("A complete, deduplicated feature checkpoint sequence is required")
    excluded = exclude_duplicates(rows)
    matrices = defaultdict(list)
    included = []
    for i, row in enumerate(rows):
        if i in excluded:
            continue
        values = [feature_vector(row, variant) for variant in (None, *VARIANTS[:-1])]
        if any(value is None for value in values):
            continue
        for option, value in zip(("observed", *VARIANTS[:-1]), values):
            matrices[option].append(value)
        included.append(row)
    x = np.asarray(matrices.pop("observed"))
    vectors = {name: np.asarray(matrix) for name, matrix in matrices.items()}
    day = np.array([datetime.strptime(row["identity"][1], "%Y%m%d").date() for row in included])
    vehicle = np.array([row["identity"][0] for row in included])
    region = np.array([row["identity"][4] for row in included])
    speed = np.array([row["gps"].get("speed_proxy_m_s", np.nan) for row in included])
    results = {}
    for name in sorted(set(vehicle)):
        fit, test = date_split(day, vehicle == name)
        alternative = x.copy()
        alternative[:, 6:] = np.median(x[fit, 6:], axis=0)
        results[f"time_{name}"] = split_result(x, {**vectors, "missing_rear": alternative}, day, fit, test, speed)
        # Report spatial shift only on distinct dates and using surveyed-region candidates.
        # The held-out region is fixed before waveform evaluation.
        fit_region = fit & (region != 5) & np.isfinite(speed)
        if np.any(fit_region):
            alternative[:, 6:] = np.median(x[fit_region, 6:], axis=0)
        results[f"time_and_region5_{name}"] = split_result(
            x, {**vectors, "missing_rear": alternative}, day, fit_region,
            test & (region == 5) & np.isfinite(speed), speed)
    for name in sorted(set(vehicle)):
        mask = vehicle != name
        first = max(day[vehicle == name].min(), day[mask].min())
        last = min(day[vehicle == name].max(), day[mask].max())
        common = (day >= first) & (day <= last) & np.isfinite(speed)
        if len(set(day[common])) < 2:
            results[f"time_and_vehicle_{name}"] = {"status": "insufficient_overlap"}
            continue
        early, late = date_split(day, common)
        fit, test = early & mask, late & (vehicle == name)
        out = split_result(x, {}, day, fit, test, speed)
        if out["status"] == "estimated":
            # Report a spectral-only transfer check independently of unverified unit scaling.
            spectral = np.arange(x.shape[1]) % 6 != 0
            sensory_only = split_result(x[:, spectral], {}, day, fit, test, speed, has_amplitude=False)
            out["spectral_feature_fit"] = sensory_only
        results[f"time_and_vehicle_{name}"] = out
    write_json(output, {
        "scope": "Unlabeled stability and descriptive shift. No defect labels or accuracy.",
        "full_feature_traversals": len(rows), "duplicate_exclusions": len(excluded),
        "invalid_common_feature_support": len(rows) - len(excluded) - len(included),
        "common_feature_traversals": len(included), "feature_aggregate_sha256": digest(root / "aggregate.json"),
        "analysis_sha256": digest(Path(__file__)), "bootstrap_seed": SEED, "bootstrap_draws": BOOTSTRAPS,
        "dependencies": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "cross_vehicle_matched_characterization": compare_vehicle(included, x),
        "repeatability": repeatability(included, x), "splits": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.features, args.output)
