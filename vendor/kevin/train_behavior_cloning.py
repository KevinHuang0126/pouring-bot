#!/usr/bin/env python3
"""Clone a discrete finger height from successful pours.

This follows the discrete-action case in the Fall 2026 notes, "Learning from
demonstrations" (https://manipulation.csail.mit.edu/Fall2026/lec/bc_notes.pdf):

  * A demonstration is one successful (cup, finger height) pair. A cup with
    several successful heights contributes several demonstrations. Section 1.3.
  * The training loss is the negative log likelihood of those heights, which
    for a discrete action is cross-entropy. Section 1.3.
  * At test time the policy takes the most likely height. The notes' two-choice
    example succeeds that way; it does not require a random policy.
  * Squared loss is reported beside it because that loss targets the average
    height, and the notes show that average can sit between two good choices.
    Section 1.2. The predicted average is snapped to the nearest sampled height
    so it can be looked up in the saved trials.

The observation is the cup alone. The action is one of the five sampled heights.
A hit is the saved trial at the chosen height completing pickup, staying
upright, and pouring. Flow matching and DAgger are the notes' tools for a
continuous action sequence whose next camera image depends on the command.
This decision is one discrete height, chosen before the fingers close.

Usage:
  PYTHONPATH=.pydeps python3 train_behavior_cloning.py \\
    grasp_dataset/shape_families/<run>/trials.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_shape_grasp_model import profile_at


RADIUS_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
CUP_FEATURES = (
    ['height_m', 'mass_kg', 'com_fraction', 'max_diameter_m']
    + [f'radius_at_{int(round(fraction * 100)):02d}' for fraction in RADIUS_FRACTIONS]
)
INVALID = {'simulation_error', 'timeout', 'missing_summary', 'missing_upright_metric'}
CONTROLLER_FRACTION = 0.55
SCORE_COLUMNS = (
    'scenarios', 'logistic_success', 'squared_loss_success',
    'fixed_success', 'controller_success', 'oracle_success',
)


def fraction_label(value):
    return f'{float(value):.2f}'


def profile_for(row, settings):
    per_geometry = settings.get('geometry_profiles', {})
    if row.geometry_id in per_geometry:
        return [(float(z), float(radius)) for z, radius in per_geometry[row.geometry_id]]
    template = settings['profiles'][row.shape_family]
    return [(float(z), float(radius) * float(row.radius_scale)) for z, radius in template]


def build_tables(df, settings):
    df = df.loc[~df.failure_reason.isin(INVALID)].copy()
    df['success'] = df.stable_grasp_success.astype(str).str.lower().eq('true')
    df['fraction_label'] = df.grasp_fraction.map(fraction_label)
    cups = []
    for (_, _), group in df.groupby(['geometry_id', 'position_index'], sort=False):
        row = group.iloc[0]
        profile = profile_for(row, settings)
        height = float(row.height_m)
        record = {
            'geometry_id': row.geometry_id,
            'position_index': int(row.position_index),
            'shape_family': row.shape_family,
            'geometry_index': int(row.geometry_index),
            'height_m': height,
            'mass_kg': float(row.mass_kg),
            'com_fraction': float(row.com_height_m) / height,
            'max_diameter_m': float(row.max_diameter_m),
            'n_successful_heights': int(group.success.sum()),
            'any_success': bool(group.success.any()),
        }
        for fraction in RADIUS_FRACTIONS:
            record[f'radius_at_{int(round(fraction * 100)):02d}'] = profile_at(
                profile, height, fraction * height)[0]
        cups.append(record)
    cups = pd.DataFrame(cups)
    cups['scenario'] = cups.geometry_id + '|' + cups.position_index.astype(str)
    outcomes = df[['geometry_id', 'position_index', 'grasp_fraction', 'fraction_label', 'success']].copy()
    outcomes['scenario'] = outcomes.geometry_id + '|' + outcomes.position_index.astype(str)
    demonstrations = outcomes.loc[outcomes.success].merge(
        cups[['scenario'] + CUP_FEATURES], on='scenario', how='left')
    return cups, outcomes, demonstrations


def nearest_sampled(outcomes, target):
    sampled = sorted(float(label) for label in outcomes.fraction_label.unique())
    choice = min(sampled, key=lambda fraction: (abs(fraction - target), fraction))
    return fraction_label(choice), sampled


def snap_to_sampled(values, sampled):
    sampled = np.asarray(sampled, dtype=float)
    nearest = sampled[np.abs(np.asarray(values, dtype=float).reshape(-1, 1) - sampled).argmin(axis=1)]
    return np.array([fraction_label(value) for value in nearest])


def make_classifier(seed):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))


def score_choices(test_cups, outcomes, choices):
    table = test_cups[['scenario']].copy()
    table['choice'] = np.asarray(choices)
    matched = table.merge(outcomes[['scenario', 'fraction_label', 'success']],
                          left_on=['scenario', 'choice'],
                          right_on=['scenario', 'fraction_label'],
                          how='left')
    if len(matched) != len(table):
        raise RuntimeError('A cup has more than one saved trial at the chosen height')
    return matched.success.fillna(False).astype(bool)


def evaluate_split(cups, outcomes, demonstrations, fold_column, seed, controller_label, sampled):
    summaries = []
    details = []
    for fold_index, fold_value in enumerate(sorted(cups[fold_column].unique())):
        is_test = cups[fold_column].eq(fold_value)
        train_scenarios = set(cups.loc[~is_test, 'scenario'])
        train = demonstrations.loc[demonstrations.scenario.isin(train_scenarios)].copy()
        test = cups.loc[is_test].copy()
        if train.empty or test.empty or train.fraction_label.nunique() < 2:
            print(f'  {fold_value}: skipped, training demonstrations lack two heights')
            continue
        train_outcomes = outcomes.loc[outcomes.scenario.isin(train_scenarios)]
        fixed_label = train_outcomes.groupby('fraction_label').success.mean().idxmax()
        classifier = make_classifier(seed + fold_index)
        classifier.fit(train[CUP_FEATURES], train.fraction_label)
        predicted = {'logistic': classifier.predict(test[CUP_FEATURES])}
        mean_model = make_pipeline(StandardScaler(), LinearRegression())
        mean_model.fit(train[CUP_FEATURES], train.grasp_fraction.astype(float))
        predicted['squared_loss'] = snap_to_sampled(mean_model.predict(test[CUP_FEATURES]), sampled)
        hits = {
            name: int(score_choices(test, outcomes, labels).sum())
            for name, labels in predicted.items()
        }
        fixed_hits = int(score_choices(test, outcomes, np.full(len(test), fixed_label)).sum())
        controller_hits = int(score_choices(
            test, outcomes, np.full(len(test), controller_label)).sum())
        oracle_hits = int(test.any_success.sum())
        summaries.append({
            'fold': fold_value,
            'scenarios': len(test),
            'demonstrations': len(train),
            'logistic_success': hits['logistic'],
            'squared_loss_success': hits['squared_loss'],
            'fixed_success': fixed_hits,
            'controller_success': controller_hits,
            'oracle_success': oracle_hits,
            'fixed_fraction': fixed_label,
        })
        detail = test[['scenario', 'shape_family', 'geometry_index', 'n_successful_heights']].copy()
        detail['fold'] = fold_value
        detail['logistic_fraction'] = predicted['logistic']
        detail['squared_loss_fraction'] = predicted['squared_loss']
        detail['fixed_fraction'] = fixed_label
        for name in ('logistic', 'squared_loss'):
            detail[f'{name}_success'] = score_choices(test, outcomes, predicted[name]).to_numpy()
        detail['fixed_success'] = score_choices(test, outcomes, np.full(len(test), fixed_label)).to_numpy()
        details.append(detail)
        print(f'  {fold_value}: logistic {hits["logistic"]}/{len(test)}, '
              f'mean {hits["squared_loss"]}/{len(test)}, '
              f'fixed {fixed_hits}/{len(test)} ({fixed_label}), '
              f'controller {controller_hits}/{len(test)}, '
              f'oracle {oracle_hits}/{len(test)}')
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True)


def print_totals(title, scores):
    total = int(scores.scenarios.sum())
    print(f'\n{title}')
    for label, column in (
        ('Discrete clone, most likely height', 'logistic_success'),
        ('Squared-loss mean, nearest sample', 'squared_loss_success'),
        ('Training-selected fixed height', 'fixed_success'),
        ('Controller height, nearest sample', 'controller_success'),
        ('Sampled-height oracle', 'oracle_success'),
    ):
        count = int(scores[column].sum())
        print(f'  {label}: {count}/{total} ({count / total:.1%})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv_path', type=Path)
    ap.add_argument('--seed', type=int, default=4210)
    ap.add_argument('--output-dir', type=Path, default=None)
    args = ap.parse_args()

    csv_path = args.csv_path.expanduser().resolve()
    settings_path = csv_path.parent / 'settings.json'
    if not csv_path.is_file() or not settings_path.is_file():
        ap.error('Expected trials.csv and settings.json in the same directory')

    raw = pd.read_csv(csv_path)
    settings = json.loads(settings_path.read_text())
    removed = int(raw.failure_reason.isin(INVALID).sum())
    cups, outcomes, demonstrations = build_tables(raw, settings)
    if not np.isfinite(cups[CUP_FEATURES].to_numpy(dtype=float)).all():
        ap.error('Cup features contain non-finite values')

    controller_label, sampled = nearest_sampled(outcomes, CONTROLLER_FRACTION)
    multimodal = int((cups.n_successful_heights > 1).sum())
    print(f'{len(cups)} cups, {len(demonstrations)} successful demonstrations, '
          f'{multimodal} cups with more than one successful height')
    print(f'Excluded {removed} simulator-error rows')
    print('Demonstrated height counts:')
    print(demonstrations.fraction_label.value_counts().sort_index().to_string())
    print(f'Controller 55% snaps to sampled height {controller_label}')
    print('Features: ' + ', '.join(CUP_FEATURES))

    outdir = args.output_dir or (csv_path.parent / 'behavior_cloning')
    outdir.mkdir(parents=True, exist_ok=True)

    print('\nHold out one geometry index at a time')
    geometry_scores, geometry_details = evaluate_split(
        cups, outcomes, demonstrations, 'geometry_index', args.seed, controller_label, sampled)
    print('\nHold out one shape family at a time')
    family_scores, family_details = evaluate_split(
        cups, outcomes, demonstrations, 'shape_family', args.seed + 100, controller_label, sampled)

    print_totals('HELD-OUT GEOMETRIES', geometry_scores)
    print_totals('HELD-OUT SHAPE FAMILIES', family_scores)

    geometry_scores.to_csv(outdir / 'geometry_fold_scores.csv', index=False)
    family_scores.to_csv(outdir / 'family_fold_scores.csv', index=False)
    geometry_details.to_csv(outdir / 'geometry_predictions.csv', index=False)
    family_details.to_csv(outdir / 'family_predictions.csv', index=False)
    demonstrations.to_csv(outdir / 'demonstrations.csv', index=False)
    summary = {
        'notes': 'https://manipulation.csail.mit.edu/Fall2026/lec/bc_notes.pdf',
        'method': 'discrete negative log likelihood, test action is the mode',
        'cups': int(len(cups)),
        'demonstrations': int(len(demonstrations)),
        'cups_with_multiple_successful_heights': multimodal,
        'features': CUP_FEATURES,
        'controller_fraction': CONTROLLER_FRACTION,
        'controller_sampled_fraction': controller_label,
        'geometry_holdout': {column: int(geometry_scores[column].sum()) for column in SCORE_COLUMNS},
        'family_holdout': {column: int(family_scores[column].sum()) for column in SCORE_COLUMNS},
    }
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nSaved results to: {outdir}')


if __name__ == '__main__':
    main()
