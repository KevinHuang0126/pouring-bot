#!/usr/bin/env python3
"""Score a few ways to change the discrete grasp clone, using only saved trials.

Each rule that has a knob is tuned on the training cups and then frozen before
it sees the held-out cups. The controller is the fixed 60 percent height.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adapt_grasp_to_new_shapes import LOCAL_FEATURES, candidate_rows
from train_behavior_cloning import CUP_FEATURES, build_tables, nearest_sampled, score_choices


KNN_CHOICES = (1, 3, 5, 9, 15)
LOCAL_K = (5, 15, 31)
PROB_GATES = (0.0, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
DISTANCE_GATES = (50, 70, 80, 90, 95, 100)


def logistic(seed, balanced=False):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed,
                           class_weight='balanced' if balanced else None),
    )


def outcome_flags(cups, outcomes, labels):
    matched = score_choices(cups, outcomes, labels)
    return matched.to_numpy()


def predict_logistic(model, cups):
    probability = model.predict_proba(cups[CUP_FEATURES])
    labels = model.classes_[probability.argmax(axis=1)]
    confidence = probability.max(axis=1)
    return np.asarray(labels), confidence


def cup_matrix(frame):
    return frame[CUP_FEATURES].to_numpy(dtype=float)


def nearest_distances(train_cups, query_cups):
    scaler = StandardScaler().fit(cup_matrix(train_cups))
    train_z = scaler.transform(cup_matrix(train_cups))
    query_z = scaler.transform(cup_matrix(query_cups))
    deltas = query_z[:, None, :] - train_z[None, :, :]
    return np.linalg.norm(deltas, axis=2).min(axis=1), scaler, train_z


def within_distances(train_z):
    deltas = train_z[:, None, :] - train_z[None, :, :]
    distances = np.linalg.norm(deltas, axis=2)
    np.fill_diagonal(distances, np.inf)
    return distances.min(axis=1)


def local_scores(train_rows, test_rows, k):
    scaler = StandardScaler().fit(train_rows[list(LOCAL_FEATURES)])
    train_z = scaler.transform(train_rows[list(LOCAL_FEATURES)])
    test_z = scaler.transform(test_rows[list(LOCAL_FEATURES)])
    neighbors = NearestNeighbors(n_neighbors=min(k, len(train_rows))).fit(train_z)
    indices = neighbors.kneighbors(test_z, return_distance=False)
    success = train_rows.success.to_numpy()[indices].mean(axis=1)
    return success


def pick_local(frame, scores):
    ranked = frame.assign(_score=np.asarray(scores))
    ranked = ranked.sort_values(['scenario', '_score', 'grasp_fraction'],
                                ascending=[True, False, True], kind='mergesort')
    return ranked.drop_duplicates('scenario')


def fit_predict_bundle(train_cups, train_demos, train_candidates, test_cups, test_candidates, seed):
    model = logistic(seed)
    model.fit(train_demos[CUP_FEATURES], train_demos.fraction_label)
    labels, confidence = predict_logistic(model, test_cups)
    distances, _, train_z = nearest_distances(train_cups, test_cups)
    reference = within_distances(train_z)
    balanced = logistic(seed, balanced=True)
    balanced.fit(train_demos[CUP_FEATURES], train_demos.fraction_label)
    balanced_labels, _ = predict_logistic(balanced, test_cups)
    knn_labels = {}
    scaled = make_pipeline(StandardScaler())
    train_x = scaled.fit_transform(train_demos[CUP_FEATURES])
    test_x = scaled.transform(test_cups[CUP_FEATURES])
    for k in KNN_CHOICES:
        knn = KNeighborsClassifier(n_neighbors=min(k, len(train_demos)))
        knn.fit(train_x, train_demos.fraction_label)
        knn_labels[k] = knn.predict(test_x)
    local_choice = {}
    for k in LOCAL_K:
        chosen = pick_local(test_candidates, local_scores(train_candidates, test_candidates, k))
        local_choice[k] = chosen.fraction_label.to_numpy()
    rng = np.random.default_rng(seed)
    votes = []
    for draw in range(7):
        take = rng.choice(len(train_demos), size=len(train_demos), replace=True)
        sample = train_demos.iloc[take]
        member = logistic(seed + draw)
        member.fit(sample[CUP_FEATURES], sample.fraction_label)
        vote, _ = predict_logistic(member, test_cups)
        votes.append(vote)
    votes = np.vstack(votes)
    unanimous = np.all(votes == votes[:1], axis=0)
    return {
        'clone': labels,
        'confidence': confidence,
        'distance': distances,
        'reference_distance': reference,
        'balanced': balanced_labels,
        'knn': knn_labels,
        'local': local_choice,
        'ensemble_label': votes[0],
        'unanimous': unanimous,
    }


def apply_prob_gate(bundle, controller, threshold):
    labels = bundle['clone'].copy()
    labels[bundle['confidence'] < threshold] = controller
    return labels


def apply_distance_gate(bundle, controller, percentile):
    cutoff = np.percentile(bundle['reference_distance'], percentile)
    labels = bundle['clone'].copy()
    labels[bundle['distance'] > cutoff] = controller
    return labels


def rate(flags):
    flags = np.asarray(flags, dtype=bool)
    return int(flags.sum()), int(len(flags))


def choose_knob(score_of, knobs):
    best_knob, best_hits, best_n = None, -1, 1
    for knob in knobs:
        hits, n = rate(score_of(knob))
        if hits / n > best_hits / best_n:
            best_knob, best_hits, best_n = knob, hits, n
    return best_knob


def evaluate(cups, outcomes, candidates, demonstrations, controller, seed, fold_column):
    totals = {name: 0 for name in (
        'cups', 'clone', 'balanced', 'knn', 'local', 'prob_gate', 'distance_gate',
        'ensemble', 'controller', 'oracle')}
    per_fold = []
    folds = list(sorted(cups[fold_column].unique()))
    for fold_index, fold_value in enumerate(folds):
        outer_test = cups[fold_column].eq(fold_value)
        train_cups = cups.loc[~outer_test].copy()
        test_cups = cups.loc[outer_test].copy()
        train_ids = set(train_cups.scenario)
        test_ids = set(test_cups.scenario)
        train_demos = demonstrations.loc[demonstrations.scenario.isin(train_ids)]
        train_candidates = candidates.loc[candidates.scenario.isin(train_ids)]
        test_candidates = candidates.loc[candidates.scenario.isin(test_ids)]
        inner_rows = []
        inner_values = [value for value in folds if value != fold_value]
        if fold_column != 'geometry_index':
            inner_values = list(sorted(train_cups.geometry_index.unique()))
        for inner_index, inner_value in enumerate(inner_values):
            if fold_column == 'geometry_index':
                inner_test = train_cups.geometry_index.eq(inner_value)
            else:
                inner_test = train_cups.geometry_index.eq(inner_value)
            inner_train = train_cups.loc[~inner_test]
            inner_val = train_cups.loc[inner_test]
            if inner_train.empty or inner_val.empty:
                continue
            bundle = fit_predict_bundle(
                inner_train,
                train_demos.loc[train_demos.scenario.isin(set(inner_train.scenario))],
                train_candidates.loc[train_candidates.scenario.isin(set(inner_train.scenario))],
                inner_val,
                candidates.loc[candidates.scenario.isin(set(inner_val.scenario))],
                seed + 17 * fold_index + inner_index,
            )
            clone_ok = outcome_flags(inner_val, outcomes, bundle['clone'])
            controller_ok = outcome_flags(inner_val, outcomes, np.full(len(inner_val), controller))
            inner_rows.append((bundle, inner_val, clone_ok, controller_ok))
        if not inner_rows:
            continue

        def flags_for(labels_of):
            pieces = []
            for bundle, inner_val, _, _ in inner_rows:
                pieces.append(outcome_flags(inner_val, outcomes, labels_of(bundle)))
            return np.concatenate(pieces)

        knn_k = choose_knob(
            lambda k: flags_for(lambda bundle, k=k: bundle['knn'][k]), KNN_CHOICES)
        local_k = choose_knob(
            lambda k: flags_for(lambda bundle, k=k: bundle['local'][k]), LOCAL_K)
        prob_gate = choose_knob(
            lambda threshold: flags_for(
                lambda bundle, threshold=threshold: apply_prob_gate(bundle, controller, threshold)),
            PROB_GATES)
        distance_gate = choose_knob(
            lambda percentile: flags_for(
                lambda bundle, percentile=percentile: apply_distance_gate(bundle, controller, percentile)),
            DISTANCE_GATES)
        outer = fit_predict_bundle(
            train_cups, train_demos, train_candidates, test_cups, test_candidates, seed + fold_index)
        methods = {
            'clone': outer['clone'],
            'balanced': outer['balanced'],
            'knn': outer['knn'][knn_k],
            'local': outer['local'][local_k],
            'prob_gate': apply_prob_gate(outer, controller, prob_gate),
            'distance_gate': apply_distance_gate(outer, controller, distance_gate),
            'ensemble': np.where(outer['unanimous'], outer['ensemble_label'], controller),
        }
        record = {
            'fold': fold_value,
            'cups': len(test_cups),
            'knn_k': knn_k,
            'local_k': local_k,
            'prob_gate': prob_gate,
            'distance_gate': distance_gate,
            'oracle': int(test_cups.any_success.sum()),
            'controller': int(outcome_flags(test_cups, outcomes, np.full(len(test_cups), controller)).sum()),
        }
        for name, labels in methods.items():
            record[name] = int(outcome_flags(test_cups, outcomes, labels).sum())
            totals[name] += record[name]
        totals['cups'] += record['cups']
        totals['controller'] += record['controller']
        totals['oracle'] += record['oracle']
        per_fold.append(record)
        print(f'  {fold_value}: clone {record["clone"]}/{record["cups"]}, '
              f'knn {record["knn"]}/{record["cups"]}, '
              f'local {record["local"]}/{record["cups"]}, '
              f'confidence gate {record["prob_gate"]}/{record["cups"]}, '
              f'distance gate {record["distance_gate"]}/{record["cups"]}, '
              f'ensemble {record["ensemble"]}/{record["cups"]}, '
              f'controller {record["controller"]}/{record["cups"]}')
    return pd.DataFrame(per_fold), totals


def print_totals(title, totals):
    n = totals['cups']
    print(f'\n{title}')
    for label, key in (
        ('Logistic clone', 'clone'),
        ('Balanced logistic clone', 'balanced'),
        ('Nearest demonstrated cups', 'knn'),
        ('Local neighborhood of past grasps', 'local'),
        ('Clone, controller when unsure', 'prob_gate'),
        ('Clone, controller when the cup is far', 'distance_gate'),
        ('Bootstrap ensemble, controller when they disagree', 'ensemble'),
        ('Controller', 'controller'),
        ('Sampled-height oracle', 'oracle'),
    ):
        print(f'  {label}: {totals[key]}/{n} ({totals[key] / n:.1%})')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv_path', type=Path)
    ap.add_argument('--seed', type=int, default=4210)
    args = ap.parse_args()
    csv_path = args.csv_path.expanduser().resolve()
    raw = pd.read_csv(csv_path)
    settings = __import__('json').loads((csv_path.parent / 'settings.json').read_text())
    cups, outcomes, demonstrations = build_tables(raw, settings)
    candidates = candidate_rows(raw)
    controller, _ = nearest_sampled(outcomes, 0.55)
    print(f'Controller height {controller}. Knobs are chosen on training cups only.\n')
    print('Hold out one geometry index at a time')
    geometry, geometry_totals = evaluate(
        cups, outcomes, candidates, demonstrations, controller, args.seed, 'geometry_index')
    print('\nHold out one shape family at a time')
    family, family_totals = evaluate(
        cups, outcomes, candidates, demonstrations, controller, args.seed + 100, 'shape_family')
    print_totals('HELD-OUT GEOMETRIES', geometry_totals)
    print_totals('HELD-OUT SHAPE FAMILIES', family_totals)
    outdir = csv_path.parent / 'behavior_cloning' / 'improvements'
    outdir.mkdir(parents=True, exist_ok=True)
    geometry.to_csv(outdir / 'geometry_methods.csv', index=False)
    family.to_csv(outdir / 'family_methods.csv', index=False)


if __name__ == '__main__':
    main()
