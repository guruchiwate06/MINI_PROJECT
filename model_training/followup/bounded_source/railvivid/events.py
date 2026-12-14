"""Spatial alarm scoring on the union of observed waveform supports."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .errors import DataIntegrityError


EVENT_PROTOCOL = "bounded-chainage-v1"
EVENT_MAX_ANCHOR_SPAN_M = 10.0
_COVERAGE_EPSILON_M = 1e-6
_EVENT_COLUMNS = [
    "run_id", "status", "site_id", "position_m", "error_m",
    "alert_start_m", "alert_end_m", "alert_anchor_count",
]


def _intervals(lower, upper):
    spans = []
    for low, high in zip(lower, upper):
        if spans and low <= spans[-1][1] + _COVERAGE_EPSILON_M:
            spans[-1][1] = max(spans[-1][1], high)
        else:
            spans.append([low, high])
    return np.asarray(spans, dtype=float).reshape(-1, 2)


def _distance_m(spans):
    return float((spans[:, 1] - spans[:, 0]).sum())


def coverage_intervals(frame):
    sorted_frame = frame.sort_values("support_min_m", kind="stable")
    return _intervals(sorted_frame.support_min_m, sorted_frame.support_max_m).tolist()


@dataclass(frozen=True)
class _Run:
    name: str
    position: np.ndarray
    probability: np.ndarray
    coverage_index: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    support_order: np.ndarray
    covered_sites: np.ndarray
    site_positions: np.ndarray
    distance_m: float


class EventScorer:
    """Reuse route geometry across threshold candidates for a fixed population."""

    def __init__(self, predictions, sites, tolerance_m=10.0, merge_gap_m=5.0):
        values = predictions[["chainage_m", "support_min_m", "support_max_m", "probability"]]
        position, lower, upper, probability = values.to_numpy(dtype=float).T
        if (
            not np.isfinite(values.to_numpy(dtype=float)).all()
            or (lower > position + _COVERAGE_EPSILON_M).any()
            or (position > upper + _COVERAGE_EPSILON_M).any()
            or ((probability < 0) | (probability > 1)).any()
            or predictions.run_id.isna().any()
        ):
            raise DataIntegrityError("Invalid probabilities or spatial support for event scoring")
        if (
            not np.isfinite(sites.chainage_m.to_numpy(dtype=float)).all()
            or sites.id.duplicated().any()
            or sites.id.isna().any()
        ):
            raise DataIntegrityError("Invalid or duplicate documented event sites")
        if not np.isfinite([tolerance_m, merge_gap_m]).all() or min(tolerance_m, merge_gap_m) < 0:
            raise DataIntegrityError("Event match tolerance and merge gap must be finite and nonnegative")

        self.tolerance_m = tolerance_m
        self.merge_gap_m = merge_gap_m
        self.runs = []
        for name, frame in predictions.groupby("run_id", sort=True):
            frame = frame.sort_values("chainage_m", kind="stable")
            position, lower, upper, probability = frame[values.columns].to_numpy(dtype=float).T
            support_order = np.argsort(lower, kind="stable")
            spans = _intervals(lower[support_order], upper[support_order])
            coverage_index = np.searchsorted(spans[:, 1] + _COVERAGE_EPSILON_M, position)
            site_positions = sites.chainage_m.to_numpy(dtype=float)
            covered = ((spans[:, :1] <= site_positions) & (site_positions <= spans[:, 1:])).any(axis=0)
            self.runs.append(_Run(
                name, position, probability, coverage_index, lower, upper, support_order,
                sites.id.to_numpy()[covered], site_positions[covered], _distance_m(spans),
            ))
        self.distance_m = sum(run.distance_m for run in self.runs)
        self.site_traversals = sum(len(run.covered_sites) for run in self.runs)

    def _clusters(self, run, active):
        clusters = []
        for index in np.flatnonzero(active):
            if clusters:
                start, stop, peak, count = clusters[-1]
                within_alert = (
                    run.coverage_index[index] == run.coverage_index[stop]
                    and run.position[index] - run.position[stop] <= self.merge_gap_m
                    and run.position[index] - run.position[start] <= EVENT_MAX_ANCHOR_SPAN_M
                )
                if within_alert:
                    if run.probability[index] > run.probability[peak]:
                        peak = index
                    clusters[-1] = (start, index, peak, count + 1)
                    continue
            clusters.append((index, index, index, 1))
        return clusters

    def score(self, threshold, *, details=False):
        records = []
        true_alerts = false_alerts = flagged_anchors = 0
        flagged_m = max_span_m = 0.0
        errors = []
        for run in self.runs:
            active = run.probability >= threshold
            flagged_anchors += int(active.sum())
            order = run.support_order[active[run.support_order]]
            flagged_m += _distance_m(_intervals(run.lower[order], run.upper[order]))
            clusters = self._clusters(run, active)
            peaks = np.asarray([cluster[2] for cluster in clusters], dtype=int)
            matched = {}
            if len(peaks) and len(run.covered_sites):
                costs = abs(run.position[peaks, None] - run.site_positions[None, :])
                # Prefer the maximum number of eligible matches before minimizing distance.
                penalty = (min(costs.shape) + 1) * max(self.tolerance_m, 1.0)
                rows, cols = linear_sum_assignment(np.where(costs <= self.tolerance_m, costs, penalty))
                matched = {a: b for a, b in zip(rows, cols) if costs[a, b] <= self.tolerance_m}
                errors.extend(float(costs[a, b]) for a, b in matched.items())

            true_alerts += len(matched)
            false_alerts += len(clusters) - len(matched)
            for i, (start, stop, peak, count) in enumerate(clusters):
                span_low, span_high = float(run.position[start]), float(run.position[stop])
                max_span_m = max(max_span_m, span_high - span_low)
                if details:
                    site = matched.get(i)
                    position = float(run.position[peak])
                    records.append(dict(
                        run_id=run.name, status="true_positive" if site is not None else "false_positive",
                        site_id=int(run.covered_sites[site]) if site is not None else None,
                        position_m=position, error_m=abs(position - run.site_positions[site]) if site is not None else None,
                        alert_start_m=span_low, alert_end_m=span_high, alert_anchor_count=count,
                    ))
            if details:
                matched_sites = set(matched.values())
                for i, site_id in enumerate(run.covered_sites):
                    if i not in matched_sites:
                        records.append(dict(
                            run_id=run.name, status="false_negative",
                            site_id=int(site_id), position_m=float(run.site_positions[i]),
                        ))

        distance_km = self.distance_m / 1000.0
        result = {
            "event_protocol": EVENT_PROTOCOL,
            "alert_max_anchor_span_m": EVENT_MAX_ANCHOR_SPAN_M,
            "alert_merge_gap_m": self.merge_gap_m,
            "event_match_tolerance_m": self.tolerance_m,
            "true_positive_events": true_alerts,
            "false_positive_events": false_alerts,
            "false_negative_events": self.site_traversals - true_alerts,
            "covered_site_traversals": self.site_traversals,
            "evaluated_distance_km": distance_km,
            "event_recall": true_alerts / self.site_traversals if self.site_traversals else None,
            "event_precision": true_alerts / (true_alerts + false_alerts) if true_alerts + false_alerts else 0.0,
            "false_alarms_per_km": false_alerts / distance_km if distance_km else None,
            "flagged_anchors": flagged_anchors,
            "flagged_distance_km": flagged_m / 1000.0,
            "flagged_distance_fraction": flagged_m / self.distance_m if distance_km else None,
            "max_observed_alert_anchor_span_m": max_span_m,
            "localization_mae_m": float(np.mean(errors)) if errors else None,
            "localization_p95_m": float(np.percentile(errors, 95)) if errors else None,
            "target_semantics": "nominal documented site proximity, not independently adjudicated frame defects",
        }
        return result, pd.DataFrame(records, columns=_EVENT_COLUMNS) if details else None


def event_metrics(predictions, sites, threshold, tolerance_m=10.0, merge_gap_m=5.0):
    """Score spatially bounded alerts, including predictions on ambiguous windows."""
    return EventScorer(predictions, sites, tolerance_m, merge_gap_m).score(threshold, details=True)
