"""Draw ROC curves (Panel A) and participant-level predicted scores (Panel B) for Figure 2.

Reads work/scores.csv and results/ml_performance.csv and writes figures/Figure2.{png,pdf}.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

from run_classification import OUT, ROOT, SEED, WORK

FIG = ROOT / 'figures'
C_NON, C_PRE, C_REF = '#7a8694', '#c0282d', '#7f8a96'
THRESHOLD = 0.50

MODELS = [
    ('LogisticRegression', 'Logistic Regression', '#1b5e91', '-', 1.6),
    ('LinearSVM', 'Linear SVM', '#009e73', '--', 1.35),
    ('RandomForest', 'Random Forest', '#d97706', ':', 1.4),
]


def draw_panel_a(ax, df, stats):
    for m, name, color, ls, lw in MODELS:
        fpr, tpr, _ = roc_curve(df.y, df[m])
        st = stats.loc[m]
        lbl = f'{name}\n{st.AUROC:.3f} ({st.CI95_low:.3f}–{st.CI95_high:.3f})'
        ax.plot(fpr, tpr, color=color, ls=ls, lw=lw, label=lbl, clip_on=False)
    ax.plot([0, 1], [0, 1], color=C_REF, ls='--', lw=0.8, zorder=1, label='Chance (0.50)')

    ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel('False positive rate', fontsize=8.3)
    ax.set_ylabel('True positive rate', fontsize=8.3)
    ax.legend(loc='lower right', bbox_to_anchor=(0.98, 0.01), frameon=False,
              fontsize=7.2, title='AUROC (95% CI)', title_fontsize=7.3, alignment='left')


def draw_panel_b(ax, df):
    means = df.groupby(['subject', 'y']).LogisticRegression.mean().unstack()
    nopre = means.loc[means[1].isna(), 0].to_numpy()
    paired = means.dropna()
    d_oth, d_pre = paired[0].to_numpy(), paired[1].to_numpy()
    o_pre = means.loc[means[0].isna(), 1].to_numpy()
    all_pre = np.concatenate([d_pre, o_pre])

    ax.axhline(THRESHOLD, color=C_REF, ls='--', lw=0.8, zorder=1)
    x_no_box, x_no_dot, x_div = -0.18, 0.10, 0.64
    x_oth_box, x_oth_dot = 1.00, 1.27
    x_pre_dot, x_pre_box = 2.13, 2.40
    ax.axvline(x_div, color='#d7dde4', lw=0.7, ymin=0.0, ymax=0.84, zorder=0)

    for xpos, vals, edge, fill, med in [
        (x_no_box, nopre, C_NON, '#edf0f3', '#3b444d'),
        (x_oth_box, d_oth, C_NON, '#edf0f3', '#3b444d'),
        (x_pre_box, all_pre, C_PRE, '#f9e8e9', '#8f191d'),
    ]:
        ax.boxplot(
            vals, positions=[xpos], widths=0.17, whis=1.5, showcaps=False, showfliers=False,
            patch_artist=True, manage_ticks=False, zorder=2,
            boxprops=dict(facecolor=fill, edgecolor=edge, lw=0.8),
            medianprops=dict(color=med, lw=1.5),
            whiskerprops=dict(color=edge, lw=0.7),
        )

    rng = np.random.default_rng(SEED)
    xs_no = x_no_dot + rng.uniform(-0.10, 0.10, len(nopre))
    xs_oth = x_oth_dot + rng.uniform(-0.05, 0.05, len(d_oth))
    xs_d_pre = x_pre_dot + rng.uniform(-0.05, 0.05, len(d_pre))
    xs_o_pre = x_pre_dot + rng.uniform(-0.05, 0.05, len(o_pre))

    for x0, y0, x1, y1 in zip(xs_oth, d_oth, xs_d_pre, d_pre):
        ax.plot([x0, x1], [y0, y1], color='#858f9c', lw=0.9, alpha=0.55, zorder=3)

    ax.scatter(xs_no, nopre, s=26, facecolor=C_NON, edgecolor='white', lw=0.5, alpha=0.95, zorder=4)
    ax.scatter(xs_oth, d_oth, s=26, facecolor=C_NON, edgecolor='white', lw=0.5, alpha=0.95, zorder=5)
    ax.scatter(xs_d_pre, d_pre, s=26, facecolor=C_PRE, edgecolor='white', lw=0.5, alpha=0.95, zorder=6)
    ax.scatter(xs_o_pre, o_pre, s=26, facecolor='white', edgecolor=C_PRE, lw=1.1, zorder=7)

    handles = [
        Line2D([0], [0], color='none', marker='o', mfc=C_NON, mec='white', ms=5.5, label='Distant/post-crisis'),
        Line2D([0], [0], color='#858f9c', lw=0.9, marker='o', mfc=C_PRE, mec='white', ms=5.5,
               label=f'Pre-crisis (paired, n = {len(d_pre)})'),
        Line2D([0], [0], color=C_REF, ls='--', lw=0.8, label='Threshold (0.50)'),
        Line2D([0], [0], color='none', marker='o', mfc='white', mec=C_PRE, mew=1.1, ms=5.2,
               label=f'Pre-crisis only (n = {len(o_pre)})'),
    ]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=2,
              frameon=False, fontsize=7.2, handlelength=1.4, columnspacing=1.0)

    c1, c2, c3 = 0.5 * (x_no_box + x_no_dot), 0.5 * (x_oth_box + x_oth_dot), 0.5 * (x_pre_dot + x_pre_box)
    ax.set_xticks([c1, c2, c3])
    ax.set_xticklabels([
        f'No pre-crisis\n(n = {len(nopre)})',
        f'Distant/post-crisis\n(n = {len(d_oth)})',
        f'Pre-crisis\n(n = {len(all_pre)})',
    ], fontsize=7.5)
    ax.set_xlim(-0.46, 2.68)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('Predicted pre-crisis score', fontsize=8.3)

    trans = ax.get_xaxis_transform()
    ax.plot([c2 - 0.30, c3 + 0.28], [-0.18, -0.18], color='#8d96a0', lw=0.65, transform=trans, clip_on=False)
    ax.text(0.5 * (c2 + c3), -0.205, f'Participants with pre-crisis EEG (n = {len(all_pre)})',
            ha='center', va='top', fontsize=7.4, transform=trans, clip_on=False)


def main():
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8.0, 'axes.linewidth': 0.65, 'pdf.fonttype': 42})
    df = pd.read_csv(WORK / 'scores.csv')
    stats = pd.read_csv(OUT / 'ml_performance.csv', index_col='model')

    fig = plt.figure(figsize=(7.5, 3.6), facecolor='white')
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1.32], wspace=0.26,
                  left=0.075, right=0.985, top=0.93, bottom=0.19)
    axA, axB = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for ax in (axA, axB):
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(direction='out', length=3.0, width=0.65, labelsize=7.6)

    draw_panel_a(axA, df, stats)
    draw_panel_b(axB, df)

    y_lbl = axA.get_position().y1 + 0.012
    fig.text(0.008, y_lbl, 'A', fontsize=13, fontweight='bold', va='bottom')
    fig.text(axB.get_position().x0 - 0.066, y_lbl, 'B', fontsize=13, fontweight='bold', va='bottom')

    FIG.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        out = FIG / f'Figure2.{ext}'
        fig.savefig(out, dpi=600, facecolor='white')
        print(f'Saved: {out}')
    plt.close(fig)


if __name__ == '__main__':
    main()
