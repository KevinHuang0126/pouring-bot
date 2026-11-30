#!/usr/bin/env python3
"""Score finger heights by local geometry, then adapt a new shape with a few labels.

The clutter notes pick a grasp from the local surface. Here each saved height is
one candidate, described by its radius, its slope, and where it sits relative to
the center of mass. A logistic regression scores those candidates. The chosen
height is the one with the highest probability of a full pour.

A new shape family is held out entirely. That is the zero-shot test. The
demonstration notes say to ask the expert when an observation is far from the
training set. The expert here is the planner that already labeled the trials.
For each held-out family, the two cups farthest from the training cups in
shape-feature space donate their five saved trials. The scorer is refit, and it
is scored only on the other cups of that family. The controller still uses no
new labels.

Usage:
  PYTHONPATH=.pydeps python3 adapt_grasp_to_new_shapes.py \\
    grasp_dataset/shape_families/<run>/trials.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from train_behavior_cloning import (
    CUP_FEATURES,
    build_tables,
    make_classifier,
    nearest_sampled,
    score_choices,
)


LOCAL_FEATURES = (
    'local_radius_m',
    'local_slope_dr_dz',
    'grasp_minus_com_over_height',
    'radius_over_max_radius',
)
QUERY_BUDGETS = (1, 2, 3)


def candidate_rows(raw):
    frame = raw.loc[~raw.failure_reason.isin(
        {'simulation_error', 'timeout', 'missing_summary', 'missing_upright_metric'})].copy()
    frame['success'] = frame.stable_grasp_success.astype(str).str.lower().eq('true')
    frame['scenario'] = frame.geometry_id + '|' + frame.position_index.astype(str)
    frame['grasp_minus_com_over_height'] = (
        (frame.grasp_height_m - frame.com_height_m) / frame.height_m)
    frame['radius_over_max_radius'] = frame.local_radius_m / (frame.max_diameter_m / 2)
    frame['fraction_label'] = frame.grasp_fraction.map(lambda value: f'{float(value):.2f}')
    if not np.isfinite(frame[list(LOCAL_FEATURES)].to_numpy(dtype=float)).all():
        raise RuntimeError('Local grasp features contain non-finite values')
    return frame


def pick_highest(frame, score):
    ranked = frame.assign(_score=np.asarray(score))
    ranked = ranked.sort_values(['scenario', '_score', 'grasp_fraction'],
                                ascending=[True, False, True], kind='mergesort')
    return ranked.drop_duplicates('scenario')


def local_choices(model, frame):
    probability = model.predict_proba(frame[list(LOCAL_FEATURES)])
    success_column = list(model.classes_).index(1)
    return pick_highest(frame, probability[:, success_column])


def clone_choices(model, cups, candidates):
    labels = model.predict(cups[CUP_FEATURES])
    chosen = cups[['scenario']].copy()
    chosen['fraction_label'] = np.asarray(labels)
    matched = chosen.merge(
        candidates[['scenario', 'fraction_label', 'grasp_fraction', 'success']],
        on=['scenario', 'fraction_label'], how='left')
    if len(matched) != len(cups):
        raise RuntimeError('Clone choice did not match one saved trial per cup')
    return matched


def cup_distances(train_cups, test_cups):
    scaler = StandardScaler().fit(train_cups[CUP_FEATURES])
    train_z = scaler.transform(train_cups[CUP_FEATURES])
    test_z = scaler.transform(test_cups[CUP_FEATURES])
    deltas = test_z[:, None, :] - train_z[None, :, :]
    return np.linalg.norm(deltas, axis=2).min(axis=1)


def fit_local(rows, seed):
    model = make_classifier(seed)
    model.fit(rows[list(LOCAL_FEATURES)], rows.success.astype(int))
    return model


def fit_clone(demonstrations, cups, seed):
    model = make_classifier(seed)
    model.fit(demonstrations[CUP_FEATURES], demonstrations.fraction_label)
    return model


def hits(chosen):
    return int(chosen.success.fillna(False).astype(bool).sum())


def evaluate_family(family, cups, candidates, demonstrations, controller_label, seed):
    train_cups = cups.loc[cups.shape_family != family].copy()
    family_cups = cups.loc[cups.shape_family == family].copy()
    train_candidates = candidates.loc[candidates.scenario.isin(set(train_cups.scenario))].copy()
    family_candidates = candidates.loc[candidates.scenario.isin(set(family_cups.scenario))].copy()
    train_demonstrations = demonstrations.loc[demonstrations.scenario.isin(set(train_cups.scenario))].copy()

    distances = cup_distances(train_cups, family_cups)
    family_cups = family_cups.assign(distance=distances)
    ordered = family_cups.sort_values(['distance', 'geometry_index'],
                                      ascending=[False, True], kind='mergesort')

    local_model = fit_local(train_candidates, seed)
    clone_model = fit_clone(train_demonstrations, train_cups, seed)
    zero_local = local_choices(local_model, family_candidates)
    zero_clone = clone_choices(clone_model, family_cups, family_candidates)
    controller = score_choices(family_cups, candidates, np.full(len(family_cups), controller_label))

    record = {
        'family': family,
        'cups': len(family_cups),
        'mean_distance': float(family_cups.distance.mean()),
        'farthest_distance': float(family_cups.distance.max()),
        'local_zero_shot': hits(zero_local),
        'clone_zero_shot': hits(zero_clone),
        'controller': int(controller.sum()),
        'oracle': int(family_cups.any_success.sum()),
    }
    details = [family_cups[['scenario', 'shape_family', 'geometry_index', 'distance']].assign(split='all')]

    for budget in QUERY_BUDGETS:
        queried = ordered.head(budget)
        held = ordered.iloc[budget:]
        query_ids = set(queried.scenario)
        held_ids = set(held.scenario)
        adapted_candidates = pd.concat([
            train_candidates,
            family_candidates.loc[family_candidates.scenario.isin(query_ids)],
        ], ignore_index=True)
        adapted_demonstrations = pd.concat([
            train_demonstrations,
            demonstrations.loc[demonstrations.scenario.isin(query_ids)],
        ], ignore_index=True)
        adapted_local = local_choices(fit_local(adapted_candidates, seed), 
                                      family_candidates.loc[family_candidates.scenario.isin(held_ids)])
        adapted_clone = clone_choices(
            fit_clone(adapted_demonstrations, pd.concat([train_cups, queried], ignore_index=True), seed),
            held, family_candidates)
        zero_local_held = zero_local.loc[zero_local.scenario.isin(held_ids)]
        zero_clone_held = zero_clone.loc[zero_clone.scenario.isin(held_ids)]
        controller_held = score_choices(held, candidates, np.full(len(held), controller_label))
        record[f'k{budget}_cups'] = len(held)
        record[f'k{budget}_local_zero_shot'] = hits(zero_local_held)
        record[f'k{budget}_local_adapted'] = hits(adapted_local)
        record[f'k{budget}_clone_zero_shot'] = hits(zero_clone_held)
        record[f'k{budget}_clone_adapted'] = hits(adapted_clone)
        record[f'k{budget}_controller'] = int(controller_held.sum())
        record[f'k{budget}_oracle'] = int(held.any_success.sum())
        details.append(held[['scenario', 'shape_family', 'geometry_index', 'distance']].assign(
            split=f'unlabeled_after_{budget}'))
    return record, pd.concat(details, ignore_index=True)


def print_rate(label, count, total):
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
    cups, outcomes, demonstrations = build_tables(raw, settings)
    candidates = candidate_rows(raw)
    controller_label, _ = nearest_sampled(outcomes, 0.55)
    print(f'{len(cups)} cups, {candidates.shape_family.nunique()} families, '
          f'{int(candidates.success.sum())} successful heights')
    print('Local features: ' + ', '.join(LOCAL_FEATURES))
    print(f'Controller height: {controller_label}')
    print('A queried cup is one of the farthest held-out cups. It is labeled, then left out of the score.\n')

    rows, detail_frames = [], []
    for index, family in enumerate(sorted(cups.shape_family.unique())):
        record, detail = evaluate_family(
            family, cups, candidates, demonstrations, controller_label, args.seed + index)
        rows.append(record)
        detail_frames.append(detail)
        print(f'{family:17s} distance {record["mean_distance"]:.2f} | '
              f'local {record["local_zero_shot"]}/{record["cups"]} | '
              f'clone {record["clone_zero_shot"]}/{record["cups"]} | '
              f'controller {record["controller"]}/{record["cups"]} | '
              f'oracle {record["oracle"]}/{record["cups"]} | '
              f'after 2 labels, local {record["k2_local_adapted"]}/{record["k2_cups"]} '
              f'(was {record["k2_local_zero_shot"]}/{record["k2_cups"]})')

    scores = pd.DataFrame(rows)
    total = int(scores.cups.sum())
    print('\nNEW SHAPE, NO LABELS FROM THAT SHAPE')
    print_rate('Local geometry scorer', int(scores.local_zero_shot.sum()), total)
    print_rate('Cup-level clone', int(scores.clone_zero_shot.sum()), total)
    print_rate('Controller', int(scores.controller.sum()), total)
    print_rate('Sampled-height oracle', int(scores.oracle.sum()), total)

    for budget in QUERY_BUDGETS:
        labeled = budget * len(scores)
        tested = int(scores[f'k{budget}_cups'].sum())
        print(f'\nNEW SHAPE, {budget} FARTHEST CUP{"S" if budget > 1 else ""} LABELED '
              f'({labeled} cups), SCORED ON THE OTHER {tested}')
        print_rate('Local scorer before those labels', int(scores[f'k{budget}_local_zero_shot'].sum()), tested)
        print_rate('Local scorer after those labels', int(scores[f'k{budget}_local_adapted'].sum()), tested)
        print_rate('Cup-level clone before those labels', int(scores[f'k{budget}_clone_zero_shot'].sum()), tested)
        print_rate('Cup-level clone after those labels', int(scores[f'k{budget}_clone_adapted'].sum()), tested)
        print_rate('Controller, no new labels', int(scores[f'k{budget}_controller'].sum()), tested)
        print_rate('Sampled-height oracle', int(scores[f'k{budget}_oracle'].sum()), tested)

    outdir = args.output_dir or (csv_path.parent / 'behavior_cloning' / 'new_shapes')
    outdir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(outdir / 'family_adaptation.csv', index=False)
    pd.concat(detail_frames, ignore_index=True).to_csv(outdir / 'query_distances.csv', index=False)
    summary = {
        'local_features': LOCAL_FEATURES,
        'controller_sampled_fraction': controller_label,
        'query_rule': 'farthest held-out cups in standardized cup-feature distance',
        'zero_shot': {
            'cups': total,
            'local': int(scores.local_zero_shot.sum()),
            'clone': int(scores.clone_zero_shot.sum()),
            'controller': int(scores.controller.sum()),
            'oracle': int(scores.oracle.sum()),
        },
        'adapted': {
            str(budget): {
                'labeled_cups_per_family': budget,
                'tested_cups': int(scores[f'k{budget}_cups'].sum()),
                'local_before': int(scores[f'k{budget}_local_zero_shot'].sum()),
                'local_after': int(scores[f'k{budget}_local_adapted'].sum()),
                'clone_before': int(scores[f'k{budget}_clone_zero_shot'].sum()),
                'clone_after': int(scores[f'k{budget}_clone_adapted'].sum()),
                'controller': int(scores[f'k{budget}_controller'].sum()),
                'oracle': int(scores[f'k{budget}_oracle'].sum()),
            }
            for budget in QUERY_BUDGETS
        },
    }
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'\nSaved results to: {outdir}')


if __name__ == '__main__':
    main()
