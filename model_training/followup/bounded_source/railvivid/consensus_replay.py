"""Compare spatial recurrence with equal-pass and equal-referral controls."""

from itertools import combinations, product
from pathlib import Path
import argparse
import tempfile

import pandas as pd

from .common import file_hash, read_json, write_csv, write_json
from .events import EVENT_PROTOCOL, EventScorer
from .metrics import classification_metrics, score_thresholds
from .repeated import segment_table
from .replay import (COHORT_COLUMNS, DETECTORS, FOLDS, SEEDS, assert_same_observations,
                     read_predictions, verify_text_artifact)
from .spatial_consensus import (BACKGROUND_M, MATCH_RADIUS_M, METHODS, REFERRAL_EXCLUSION_M,
                                fixed_referrals, score_passes)


MODELS = (*DETECTORS, 'track_ot_multifold')
SEGMENT_M = 5.0
VALIDATION_BUDGET = 1.0


def _run_path(artifacts, model, fold, seed):
    if model == 'track_ot_multifold':
        return artifacts / 'track_ot_multifold' / f'track_ot_pp_fold{fold}_full_s{seed}'
    return artifacts / 'experiments' / f'fold{fold}_{model}_s{seed}'


def _load_cohort(artifacts, model, fold, seed, cohort_refs):
    source = _run_path(artifacts, model, fold, seed)
    evaluate = source / 'evaluations' / 'test_clean'
    ready = read_json(evaluate / 'READY.json')['artifacts']
    for name in ('predictions.csv', 'provenance.json'):
        verify_text_artifact(evaluate / name, ready[name])
    identity = read_json(evaluate / 'provenance.json')
    digest = identity['split_fingerprint']
    if fold not in cohort_refs:
        folder = artifacts / 'railvivid_v1' / 'splits' / digest[:20]
        manifest = folder / 'manifest.csv'
        verify_text_artifact(manifest, read_json(folder / 'READY.json')['manifest_sha256'])
        frame = pd.read_csv(manifest, float_precision='round_trip').sort_values('window_id')
        cohort_refs[fold] = ((digest, identity['cohort_fingerprint']), frame)
    expected_identity, manifest = cohort_refs[fold]
    if expected_identity != (digest, identity['cohort_fingerprint']):
        raise ValueError(f'Published split identity changed for fold {fold}')
    validation_file = source / 'validation_predictions.csv'
    frames = {'validation': read_predictions(validation_file, 'validation'),
              'test': read_predictions(evaluate / 'predictions.csv', 'test')}
    for part, frame in frames.items():
        expected = manifest.loc[manifest.partition.eq(part), COHORT_COLUMNS].reset_index(drop=True)
        assert_same_observations(expected, frame, f'{model} fold {fold} seed {seed} {part}')
    if set(frames['validation'].run_id) & set(frames['test'].run_id):
        raise ValueError('Validation and test traversals overlap')
    inputs = {'path': source.relative_to(artifacts).as_posix(), 'fold': fold, 'model': model,
              'seed': seed, 'split_fingerprint': digest, 'validation_sha256': file_hash(validation_file),
              'test_published_sha256': ready['predictions.csv']}
    return frames, inputs


def select_validation_cutoff(subsets, sites):
    """Freeze one threshold per pass count, feasible for each validation subset."""
    scorers = [EventScorer(scores, sites) for scores in subsets]
    probabilities = pd.concat([scores.probability for scores in subsets], ignore_index=True)
    best = None
    for threshold in score_thresholds(probabilities):
        values = [scorer.score(threshold)[0] for scorer in scorers]
        if any(v['false_alarms_per_km'] > VALIDATION_BUDGET for v in values):
            continue
        row = (sum(v['true_positive_events'] for v in values),
               -sum(v['false_positive_events'] for v in values),
               -sum(v['flagged_distance_km'] for v in values), threshold)
        if best is None or row > best:
            best = row
    if best is None:
        raise ValueError('Expected an eligible no-alert endpoint on validation')
    return best[-1], best[0]


def _evaluate(panel, sites, method, count, context):
    validation, test = panel['validation'], panel['test']
    validation_subsets = [score_passes(validation, runs, method)
                          for runs in combinations(sorted(validation.run_id.unique()), count)]
    cutoff, validation_hits = select_validation_cutoff(validation_subsets, sites)
    for runs in combinations(sorted(test.run_id.unique()), count):
        scores = score_passes(test, runs, method)
        classification = classification_metrics(scores.label, scores.probability, cutoff)
        events, alerts = EventScorer(scores, sites).score(cutoff, details=True)
        key = {**context, 'method': method, 'passes': count, 'test_runs': '|'.join(runs)}
        row = {**key, 'segment_ap': classification['average_precision'], 'threshold': cutoff,
               'validation_hits': validation_hits, 'route_km': events['evaluated_distance_km'],
               'acquisition_km': events['evaluated_distance_km'] * count,
               'sites': events['covered_site_traversals'], 'hits': events['true_positive_events'],
               'false_alerts': events['false_positive_events'], 'event_recall': events['event_recall'],
               'false_alerts_per_km': events['false_alarms_per_km'],
               'flagged_fraction': events['flagged_distance_fraction']}
        alert_tables = [alerts.assign(**key, policy='validation_cutoff')]
        for inspections in (1, 2, 3):
            budget, referral = EventScorer(fixed_referrals(scores, inspections), sites).score(1.0, details=True)
            row[f'referral_{inspections}_hits'] = budget['true_positive_events']
            row[f'referral_{inspections}_count'] = budget['true_positive_events'] + budget['false_positive_events']
            alert_tables.append(referral.assign(**key, policy=f'referrals_{inspections}'))
        yield row, alert_tables, scores.assign(**key)


def replay(artifacts, output):
    if output.exists():
        raise FileExistsError(f'Choose a new output directory: {output}')
    directory = artifacts / 'railvivid_v1'
    verify_text_artifact(directory / 'sites.csv', read_json(directory / 'READY.json')['artifacts']['sites.csv'])
    sites = pd.read_csv(directory / 'sites.csv', float_precision='round_trip')
    inputs, rows, events, scores, refs = [], [], [], [], {}
    for fold, model, seed in product(FOLDS, MODELS, SEEDS):
        frames, source = _load_cohort(artifacts, model, fold, seed, refs)
        inputs.append(source)
        panel = {part: segment_table(frame, sites, SEGMENT_M, 6, 18) for part, frame in frames.items()}
        if any(frame.run_id.nunique() != 3 for frame in panel.values()):
            raise ValueError('This replay requires three fully covered passes per partition')
        context = {'fold': fold, 'model': model, 'seed': seed}
        for method, count in product(METHODS, (1, 2, 3)):
            for row, alerts, values in _evaluate(panel, sites, method, count, context):
                rows.append(row)
                events.extend(alerts)
                scores.append(values)
        print(f'Fold {fold} {model} seed {seed} complete', flush=True)
    data = pd.DataFrame(rows)
    fields = ['segment_ap', 'event_recall', 'false_alerts_per_km', 'flagged_fraction']
    fields += [f'referral_{n}_{suffix}' for n in (1, 2, 3) for suffix in ('hits', 'count')]
    fit = data.groupby(['fold', 'model', 'seed', 'method', 'passes'], as_index=False)[fields].mean()
    summary = fit.groupby(['model', 'method', 'passes'], as_index=False)[fields].mean()
    expected = len(FOLDS) * len(MODELS) * len(SEEDS) * len(METHODS) * 7
    if len(data) != expected:
        raise ValueError(f'Incomplete matrix: {len(data)} rows instead of {expected}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='consensus-', dir=output.parent) as temporary:
        staged = Path(temporary) / 'results'
        staged.mkdir()
        write_csv(staged / 'subsets.csv', data)
        write_csv(staged / 'per_fit.csv', fit)
        write_csv(staged / 'summary.csv', summary)
        write_csv(staged / 'events.csv', pd.concat(events, ignore_index=True))
        write_csv(staged / 'test_scores.csv', pd.concat(scores, ignore_index=True))
        write_json(staged / 'protocol.json', {
            'event_scorer': EVENT_PROTOCOL, 'segment_m': SEGMENT_M, 'methods': METHODS,
            'background_band_m': BACKGROUND_M, 'tolerance_m': MATCH_RADIUS_M,
            'validation_budget_fa_per_route_km': VALIDATION_BUDGET,
            'primary': 'tolerant_consensus versus raw mean on the same three pass pooled route',
            'fixed_referrals': 'greedy highest-ranked segments, ties prefer lower chainage; distinct from the threshold policy',
            'referral_counts': (1, 2, 3), 'referral_exclusion_m': REFERRAL_EXCLUSION_M,
            'referral_scope': 'two and three referral endpoints were added after inspecting the first replay',
            'interpretation': 'offline, label-free score transformation; reused development holdouts; descriptive across shared sites and seeds',
            'inputs': inputs,
            'output_sha256': {f.name: file_hash(f) for f in sorted(staged.iterdir())},
        })
        staged.rename(output)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New destination for replay outputs')
    settings = parser.parse_args()
    total = replay(settings.artifacts, settings.output.resolve())
    print(f'Replayed {total} held-out subsets into {settings.output}')


if __name__ == '__main__':
    main()
