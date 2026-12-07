"""Score recurring evidence on the same fully observed route segments."""

import numpy as np
import pandas as pd
from scipy.special import logit

from .errors import DataIntegrityError


METHODS = ('mean', 'median', 'local_mean', 'local_consensus', 'tolerant_consensus')
BACKGROUND_M = (10.0, 40.0)
MATCH_RADIUS_M = 5.0
REFERRAL_EXCLUSION_M = 20.0


def _local_scores(probability, positions, components, *, raw_weight=0.5):
    """Blend absolute score and a robust within-pass background contrast."""
    logits = logit(np.clip(probability, 1e-6, 1 - 1e-6))
    scores = probability.copy()
    for column, position in enumerate(positions):
        neighbors = _nearby(positions, components, column, BACKGROUND_M[1])
        neighbors = neighbors[abs(positions[neighbors] - position) >= BACKGROUND_M[0]]
        if len(neighbors) < 4:
            continue
        values = logits[:, neighbors]
        median = np.median(values, axis=1)
        mad = np.median(abs(values - median[:, None]), axis=1)
        scale = np.maximum(0.5, 1.4826 * mad)
        contrast = np.clip((logits[:, column] - median) / scale, 0, 6) / 6
        scores[:, column] = raw_weight * probability[:, column] + (1 - raw_weight) * contrast
    return scores


def _nearby(positions, components, column, radius):
    low = np.searchsorted(positions, positions[column] - radius)
    high = np.searchsorted(positions, positions[column] + radius, side='right')
    neighbors = np.arange(low, high)
    return neighbors[components[neighbors] == components[column]]


def _neighborhood_support(scores, positions, components):
    support = np.empty_like(scores)
    for column, position in enumerate(positions):
        nearest = _nearby(positions, components, column, MATCH_RADIUS_M)
        distance = abs(positions[nearest] - position)
        # Penalize displaced evidence, and never borrow across route gaps.
        support[:, column] = (scores[:, nearest] * np.exp(-distance / (2 * MATCH_RADIUS_M))).max(axis=1)
    return support


def score_passes(table, runs, method):
    """Return segment scores using only already observed, selected passes.

    Input has one row per run and segment, from ``repeated.segment_table``.
    The transformation ignores labels. Scores are bounded to [0, 1] for the
    existing event scorer and are not calibrated probabilities.
    """
    if method not in METHODS:
        raise ValueError(f'Unknown aggregation method: {method}')
    if not runs or len(set(runs)) != len(runs):
        raise ValueError('Select distinct, nonempty traversals')
    selected = table.loc[table.run_id.isin(runs)]
    if set(selected.run_id) != set(runs) or selected.duplicated(['run_id', 'segment']).any():
        raise DataIntegrityError('Missing traversal or duplicate segment observation')
    geometry = ['chainage_m', 'support_min_m', 'support_max_m']
    metadata = geometry + ['label', 'site_id']
    reference = selected.loc[selected.run_id.eq(runs[0])].set_index('segment').sort_index()
    matrices = []
    for run in runs:
        indexed = selected.loc[selected.run_id.eq(run)].set_index('segment').sort_index()
        if not reference[metadata].equals(indexed[metadata]):
            raise DataIntegrityError('Segment identities or geometry differ across selected traversals')
        matrices.append(indexed.probability.to_numpy(dtype=float))
    probability = np.stack(matrices)
    positions = reference.chainage_m.to_numpy(dtype=float)
    lower = reference.support_min_m.to_numpy(dtype=float)
    upper = reference.support_max_m.to_numpy(dtype=float)
    if (not np.isfinite(probability).all() or not np.isfinite(reference[geometry]).all().all()
            or np.any((probability < 0) | (probability > 1)) or np.any(upper <= lower)
            or np.any((positions < lower) | (positions > upper))
            or np.any(np.diff(positions) <= 0) or np.any(lower[1:] < upper[:-1] - 1e-6)):
        raise DataIntegrityError('Invalid input scores or route segment geometry')
    if method == 'mean':
        scores = probability.mean(axis=0)
    elif method == 'median':
        scores = np.median(probability, axis=0)
    else:
        components = np.r_[0, np.cumsum(lower[1:] > upper[:-1] + 1e-6)]
        local = _local_scores(probability, positions, components)
        if method == 'tolerant_consensus' and len(runs) > 1:
            supported = _neighborhood_support(local, positions, components)
            # With three passes require support from at least two. With two,
            # the weaker pass limits the score. A same-segment contribution
            # anchors the result so peaks remain localized.
            recurrence = np.sort(supported, axis=0)[-2]
            scores = 0.5 * np.sort(local, axis=0)[-2] + 0.5 * recurrence
        elif method in ('local_consensus', 'tolerant_consensus') and len(runs) > 1:
            scores = np.sort(local, axis=0)[-2]
        else:
            scores = local.mean(axis=0)
    return reference[metadata].assign(probability=scores, run_id='pooled_route').reset_index()


def fixed_referrals(scores, count):
    """Pick up to count distinct locations, suppressing nearby duplicates."""
    if scores.empty or not scores.index.is_unique:
        raise DataIntegrityError('A referral needs a nonempty route with unique rows')
    if not isinstance(count, int) or count < 1:
        raise ValueError('Referral count must be a positive integer')
    priority = scores.sort_values(['probability', 'chainage_m'], ascending=[False, True])
    chosen, anchors = [], []
    for index, position in zip(priority.index, priority.chainage_m):
        if any(abs(position - anchor) <= REFERRAL_EXCLUSION_M for anchor in anchors):
            continue
        chosen.append(index)
        anchors.append(position)
        if len(chosen) == count:
            break
    result = scores.assign(probability=0.0)
    result.loc[chosen, 'probability'] = 1.0
    return result
