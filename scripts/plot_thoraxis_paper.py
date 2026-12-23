"""Main figure of the THORAXIS source-split study, drawn from paper_numbers.json.

Panel A: specificity on each model's own calibration set versus its test set.
Panel B: share of wrong decisions among test normal images that the fixed
confidence threshold accepts.

Usage: python scripts/build_thoraxis_paper_numbers.py && python scripts/plot_thoraxis_paper.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'reports/original_512/thoraxis_30'
OFFICIAL, MIXED = '#257de0', '#f47230'
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bdbdbd')
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    numbers = json.loads((RUNS / 'paper_numbers.json').read_text())
    models = numbers['per_model']
    arms = {'official': [m for k, m in models.items() if k.startswith('official')],
            'mixed': [m for k, m in models.items() if not k.startswith('official')]}
    colors = {'official': OFFICIAL, 'mixed': MIXED}
    names = {'official': 'Official split (5 models)', 'mixed': 'Grouped re-split (25 models)'}

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': TEXT})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={'width_ratios': [1.25, 1]})

    # Panel A: slope chart, one thin line per model, mean as a thicker line.
    for arm, ms in arms.items():
        for m in ms:
            ax1.plot([0, 1], [m['calibration']['specificity'] * 100, m['test']['specificity'] * 100],
                     color=colors[arm], linewidth=1, alpha=0.35, solid_capstyle='round')
        a = numbers['arms'][arm]
        y0, y1 = a['specificity_calibration'] * 100, a['specificity_test'] * 100
        ax1.plot([0, 1], [y0, y1], color=colors[arm], linewidth=2.5, solid_capstyle='round')
        ax1.scatter([0, 1], [y0, y1], s=40, color=colors[arm], edgecolor='white', linewidth=1.5, zorder=3)
        ax1.annotate(f'{y1:.1f} %', (1, y1), xytext=(8, 0), textcoords='offset points',
                     va='center', fontsize=10, fontweight='bold', color=TEXT)
        ax1.annotate(names[arm], (1, y1), xytext=(8, -13), textcoords='offset points',
                     va='center', fontsize=8.5, color=MUTED)
    ax1.set_xlim(-0.15, 1.75)
    ax1.set_ylim(30, 100)
    ax1.set_xticks([0, 1], ['Calibration set\n(same source as training)', 'Test set'])
    ax1.set_ylabel('Specificity at threshold 0.5 (%)', color=MUTED, fontsize=9)
    ax1.set_title('A  Specificity carries over only after re-splitting', loc='left', fontsize=11, fontweight='bold')
    style(ax1)

    # Panel B: wrong decisions among accepted normal test images, one dot per model.
    rng = np.random.default_rng(20261215)  # horizontal jitter only, values unchanged
    for i, arm in enumerate(('official', 'mixed')):
        vals = np.array([m['test']['normal_accepted_error'] * 100 for m in arms[arm]])
        x = i + rng.uniform(-0.12, 0.12, len(vals))
        ax2.scatter(x, vals, s=36, color=colors[arm], edgecolor='white', linewidth=1.2, zorder=3)
        mean = numbers['arms'][arm]['normal_accepted_error'] * 100
        ax2.hlines(mean, i - 0.28, i + 0.28, color=TEXT, linewidth=1.5, zorder=4)
        ax2.annotate(f'{mean:.1f} %', (i + 0.3, mean), xytext=(4, 0), textcoords='offset points',
                     va='center', fontsize=10, fontweight='bold', color=TEXT)
    ax2.set_xlim(-0.5, 1.8)
    ax2.set_ylim(0, 60)
    ax2.set_xticks([0, 1], ['Official split', 'Grouped re-split'])
    ax2.set_ylabel('False alarms among accepted\nnormal test images (%)', color=MUTED, fontsize=9)
    ax2.set_title('B  Confidence does not catch the errors', loc='left', fontsize=11, fontweight='bold')
    style(ax2)

    fig.text(0.01, 0.005, 'Dots/thin lines: individual models. Thick line / black bar: model mean. '
             'Accepted = confidence above the fixed threshold set on calibration data. '
             'Data: Kermany et al. 2018, CC BY 4.0.', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ('png', 'pdf'):
        fig.savefig(RUNS / f'paper_figure.{ext}', dpi=200, facecolor='white')
    print('Saved paper_figure.png and paper_figure.pdf')


if __name__ == '__main__':
    main()
