#!/usr/bin/env python3
"""Record three short videos of the grasp clone from the saved trials.

expert_data.mp4 shows which finger heights poured.
training.mp4 shows the cross-entropy fit as it sees those demonstrations.
model_output.mp4 shows the height the fit produces on a shape it did not train on.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FFMpegWriter
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from train_behavior_cloning import (
    CUP_FEATURES,
    build_tables,
    make_classifier,
    profile_for,
    score_choices,
)
from train_shape_grasp_model import profile_at


ROOT = Path(__file__).resolve().parent
CSV = ROOT / 'grasp_dataset/shape_families/diverse_n10_p1_20261122_103654_seed84210/trials.csv'
OUT = ROOT / 'bc_videos'
FRACTIONS = ('0.33', '0.47', '0.60', '0.73', '0.80')
FRACTION_COLOR = {
    '0.33': '#4c78a8',
    '0.47': '#72b7b2',
    '0.60': '#54a24b',
    '0.73': '#eeca3b',
    '0.80': '#e45756',
}
INK = '#1c2430'
PAPER = '#f6f3ec'
GOOD = '#2a9d8f'
BAD = '#c44536'
FPS = 10


def load():
    raw = pd.read_csv(CSV)
    settings = json.loads((CSV.parent / 'settings.json').read_text())
    cups, outcomes, demonstrations = build_tables(raw, settings)
    profiles = {}
    for row in cups.itertuples(index=False):
        profiles[row.scenario] = profile_for(row, settings)
    return cups, outcomes, demonstrations, profiles


def radius_at(profile, height, fraction):
    return profile_at(profile, height, fraction * height)[0]


def draw_vessel(ax, profile, height, marks, title, subtitle):
    ax.clear()
    ax.set_facecolor(PAPER)
    profile = sorted(profile, key=lambda point: point[0])
    z = np.array([point[0] * height for point in profile])
    radius = np.array([point[1] for point in profile])
    ax.fill_betweenx(z, -radius, radius, color='#d9e4f2', zorder=1)
    ax.plot(radius, z, color=INK, lw=2)
    ax.plot(-radius, z, color=INK, lw=2)
    ax.plot([-radius[0], radius[0]], [z[0], z[0]], color=INK, lw=2)
    for fraction, kind, width in marks:
        y = float(fraction) * height
        rad = radius_at(profile, height, float(fraction))
        color = GOOD if kind == 'success' else BAD if kind == 'fail' else INK
        ax.plot([-rad, rad], [y, y], color=color, lw=width, solid_capstyle='round', zorder=3)
        ax.text(rad + 0.004, y, f'{float(fraction):.0%}', va='center', color=color, fontsize=12)
    ax.set_xlim(-0.07, 0.09)
    ax.set_ylim(-0.005, max(height * 1.08, 0.12))
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    ax.set_title(title, loc='left', color=INK, fontsize=16, pad=8)
    ax.text(0.5, -0.08, subtitle, transform=ax.transAxes, ha='center', va='top',
            color='#5c6773', fontsize=11, clip_on=False)


def blank(fig):
    fig.patch.set_facecolor(PAPER)
    for ax in fig.axes:
        ax.set_facecolor(PAPER)


class Recorder:
    def __init__(self, path, fig):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fig = fig
        self.writer = FFMpegWriter(fps=FPS, bitrate=2400)
        self._context = self.writer.saving(fig, str(path), dpi=100)

    def __enter__(self):
        self._context.__enter__()
        return self

    def __exit__(self, *args):
        self._context.__exit__(*args)
        print(f'Wrote {self.path} ({self.path.stat().st_size // 1024} KB)')

    def hold(self, draw, copies):
        for _ in range(copies):
            draw()
            blank(self.fig)
            self.writer.grab_frame()


def expert_video(cups, outcomes, profiles):
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    counts = {label: 0 for label in FRACTIONS}

    def title(text, sub):
        ax.clear()
        ax.axis('off')
        ax.text(0.06, 0.62, text, fontsize=32, color=INK, fontweight='medium')
        ax.text(0.06, 0.42, sub, fontsize=16, color='#5c6773')

    def bars():
        ax.clear()
        ax.set_facecolor(PAPER)
        labels = list(FRACTIONS)
        values = [counts[label] for label in labels]
        ax.bar(labels, values, color=[FRACTION_COLOR[label] for label in labels])
        ax.set_title('Demonstrations kept from these nine cups', loc='left', color=INK, fontsize=16)
        ax.tick_params(colors=INK)
        ax.set_ylabel('Successful pours')
        for spine in ax.spines.values():
            spine.set_color('#d5d0c7')
        ax.text(0.0, -0.16,
                'The full training set has 203 successful pours on 90 cups. '
                'Several heights can pour on the same cup, and all of them are kept.',
                transform=ax.transAxes, color='#5c6773', fontsize=12)

    with Recorder(OUT / 'expert_data.mp4', fig) as recorder:
        recorder.hold(lambda: title(
            'Expert data',
            'Every finger height that poured is one demonstration.\nA failed height is kept out of the fit.'), 24)
        for family in sorted(cups.shape_family.unique()):
            cup = cups.loc[cups.shape_family.eq(family)].sort_values('geometry_index').iloc[0]
            trials = outcomes.loc[outcomes.scenario.eq(cup.scenario)]
            marks = []
            poured = 0
            for trial in trials.itertuples(index=False):
                kind = 'success' if trial.success else 'fail'
                marks.append((trial.fraction_label, kind, 5 if trial.success else 2))
                if trial.success:
                    poured += 1
                    counts[trial.fraction_label] += 1
            profile = profiles[cup.scenario]
            recorder.hold(lambda cup=cup, marks=marks, poured=poured, profile=profile: draw_vessel(
                ax, profile, cup.height_m, marks,
                cup.shape_family.replace('_', ' '),
                f'{poured} of 5 heights poured. Green lines are demonstrations.'), 16)
        recorder.hold(bars, 28)
    plt.close(fig)


def training_video(cups, demonstrations, profiles):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 7.2), gridspec_kw={'width_ratios': [1.1, 1, 1]})
    train_demos = demonstrations.loc[~demonstrations.scenario.isin(
        set(cups.loc[cups.shape_family.eq('shouldered'), 'scenario']))].copy()
    shoulder = cups.loc[cups.shape_family.eq('shouldered')].sort_values('geometry_index').iloc[0]
    cylinder = cups.loc[cups.shape_family.eq('cylinder')].sort_values('geometry_index').iloc[0]
    scaler = StandardScaler().fit(train_demos[CUP_FEATURES])
    x_train = scaler.transform(train_demos[CUP_FEATURES])
    y_train = train_demos.fraction_label.to_numpy()
    queries = scaler.transform(pd.DataFrame([
        cylinder[CUP_FEATURES].to_numpy(),
        shoulder[CUP_FEATURES].to_numpy(),
    ], columns=CUP_FEATURES))
    clf = SGDClassifier(loss='log_loss', random_state=4210, learning_rate='adaptive', eta0=0.15)
    history = []
    for epoch in range(1, 31):
        clf.partial_fit(x_train, y_train, classes=np.array(FRACTIONS))
        probability = clf.predict_proba(x_train)
        order = [list(clf.classes_).index(label) for label in FRACTIONS]
        loss = float(log_loss(y_train, probability[:, order], labels=FRACTIONS))
        queried = clf.predict_proba(queries)[:, order]
        history.append((epoch, loss, queried))

    def title():
        for ax in axes:
            ax.clear()
            ax.axis('off')
        axes[0].text(0.0, 0.62, 'Training', fontsize=32, color=INK)
        axes[0].text(0.0, 0.28, 'The fit sees cup shape and the height\nthat poured, and reduces cross-entropy.\nShouldered bottles are held out.',
                     fontsize=15, color='#5c6773')

    def paint(epoch, loss, queried):
        axes[0].clear()
        axes[0].set_facecolor(PAPER)
        past = history[:epoch]
        axes[0].plot([item[0] for item in past], [item[1] for item in past], color=INK, lw=2.5)
        axes[0].set_xlim(1, 30)
        axes[0].set_ylim(0, max(1.6, history[0][1] * 1.05))
        axes[0].set_title('Cross-entropy on the demonstrations', loc='left', color=INK, fontsize=13)
        axes[0].set_xlabel('Pass through the demonstrations')
        axes[0].set_ylabel('Loss')
        for spine in axes[0].spines.values():
            spine.set_color('#d5d0c7')
        for ax, probs, name, cup in (
            (axes[1], queried[0], 'Cylinder in the training cups', cylinder),
            (axes[2], queried[1], 'Shoulder, never shown', shoulder),
        ):
            ax.clear()
            ax.set_facecolor(PAPER)
            chosen = FRACTIONS[int(np.argmax(probs))]
            colors = [FRACTION_COLOR[label] if label == chosen else '#d5d0c7' for label in FRACTIONS]
            ax.bar(FRACTIONS, probs, color=colors)
            ax.set_ylim(0, 1)
            ax.set_title(name, loc='left', color=INK, fontsize=13)
            ax.set_ylabel('Probability')
            for spine in ax.spines.values():
                spine.set_color('#d5d0c7')
            ax.text(0.0, -0.22, f'Pass {epoch}. Most likely height {chosen}.',
                    transform=ax.transAxes, color='#5c6773', fontsize=11)
            del cup
    with Recorder(OUT / 'training.mp4', fig) as recorder:
        recorder.hold(title, 24)
        for epoch, loss, queried in history:
            recorder.hold(lambda epoch=epoch, loss=loss, queried=queried: paint(epoch, loss, queried), 4)
    plt.close(fig)


def output_video(cups, outcomes, profiles):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2))
    fig.subplots_adjust(bottom=0.16, wspace=0.25)
    families = sorted(cups.shape_family.unique())
    scoreboard = []

    def title():
        for ax in axes:
            ax.clear()
            ax.axis('off')
        axes[0].text(0.0, 0.64, 'What the model produces', fontsize=30, color=INK)
        axes[0].text(0.0, 0.30, 'One family is held out. The clone picks one height.\nThe mark is whether that saved pour succeeded.\nThe controller always uses 60 percent.',
                     fontsize=15, color='#5c6773')
    def finale():
        for ax in axes:
            ax.clear()
            ax.axis('off')
        axes[0].set_axis_on()
        axes[0].set_facecolor(PAPER)
        names = [row[0].replace('_', ' ') for row in scoreboard]
        clone = [row[1] for row in scoreboard]
        control = [row[2] for row in scoreboard]
        y = np.arange(len(names))
        axes[0].barh(y + 0.15, clone, height=0.3, color='#4c78a8', label='Clone')
        axes[0].barh(y - 0.15, control, height=0.3, color='#e45756', label='Controller')
        axes[0].set_yticks(y, names)
        axes[0].set_xlim(0, 10)
        axes[0].set_xlabel('Cups that poured, out of 10')
        axes[0].legend(frameon=False)
        axes[0].set_title('Held-out families', loc='left', color=INK, fontsize=16)
        clone_total = sum(clone)
        control_total = sum(control)
        axes[1].text(0.05, 0.72, f'Clone {clone_total}/90', fontsize=28, color=INK)
        axes[1].text(0.05, 0.52, f'Controller {control_total}/90', fontsize=28, color=INK)
        axes[1].text(0.05, 0.28,
                     'Same 90 cups. The clone helps on cones\n'
                     'and loses on shoulders, where 60 percent\nalready pours.',
                     fontsize=16, color='#5c6773')

    with Recorder(OUT / 'model_output.mp4', fig) as recorder:
        recorder.hold(title, 26)
        for index, family in enumerate(families):
            test = cups.loc[cups.shape_family.eq(family)].sort_values('geometry_index')
            train = cups.loc[cups.shape_family.ne(family)]
            demos = outcomes.loc[outcomes.success & outcomes.scenario.isin(set(train.scenario))]
            demos = demos.merge(cups[['scenario'] + CUP_FEATURES], on='scenario', how='left')
            model = make_classifier(4210 + index)
            model.fit(demos[CUP_FEATURES], demos.fraction_label)
            labels = model.predict(test[CUP_FEATURES])
            clone_ok = score_choices(test, outcomes, labels).to_numpy()
            controller_ok = score_choices(test, outcomes, np.full(len(test), '0.60')).to_numpy()
            scoreboard.append((family, int(clone_ok.sum()), int(controller_ok.sum()), len(test)))
            miss = int(np.argmin(clone_ok.astype(int))) if not clone_ok.all() else 0
            cup = test.iloc[miss]
            profile = profiles[cup.scenario]
            clone_label = labels[miss]

            def paint(family=family, cup=cup, profile=profile, clone_label=clone_label,
                      clone_ok=clone_ok, controller_ok=controller_ok, miss=miss):
                for ax, label, ok_row, heading in (
                    (axes[0], clone_label, clone_ok, 'Clone'),
                    (axes[1], '0.60', controller_ok, 'Controller'),
                ):
                    poured = bool(clone_ok[miss]) if heading == 'Clone' else bool(controller_ok[miss])
                    kind = 'success' if poured else 'fail'
                    marks = [(fraction, 'plain', 1.5) for fraction in FRACTIONS]
                    marks.append((label, kind, 6))
                    verdict = 'pours' if poured else 'does not pour'
                    draw_vessel(
                        ax, profile, cup.height_m, marks,
                        f'{heading}: {family.replace("_", " ")}',
                        f'{label} {verdict}\n{int(ok_row.sum())}/10 cups in this family')

            recorder.hold(paint, 18)
        recorder.hold(finale, 36)
    plt.close(fig)


def main():
    cups, outcomes, demonstrations, profiles = load()
    expert_video(cups, outcomes, profiles)
    training_video(cups, demonstrations, profiles)
    output_video(cups, outcomes, profiles)


if __name__ == '__main__':
    main()
