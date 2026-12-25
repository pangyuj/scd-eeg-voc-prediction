"""Draw Supplementary Figures S1, S2, and S4.

Reads data/EEG_Features_Win30_Ovl15_Channel.h5 and work/scores.csv,
and writes PNG and PDF figures to figures/.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from run_sensitivity import ROOT, SEED, TREATMENTS, load_sessions, treatment_tables

FIG = ROOT / 'figures'
TREAT_COLORS = dict(zip(TREATMENTS, ['#a6a6a6', '#009e73', '#0072b2', '#e69f00']))
DARK_BARS = set(TREATMENTS[1:3])
C_DIST, C_PRE, C_DARK = '#7f8a96', '#c0282d', '#3b444d'


def save_fig(fig, stem):
    for ext in ('png', 'pdf'):
        out = FIG / f'{stem}.{ext}'
        fig.savefig(out, dpi=600)
        print(f'Saved: {out}')
    plt.close(fig)


def build_fig_s1(df):
    """Draw Supplementary Figure S1 showing session timing relative to VOCs."""
    periods = [
        ('distant', 'Distant', C_DIST),
        ('pre-crisis', 'Pre-crisis', C_PRE),
        ('during crisis', 'During crisis', '#7a1116'),
        ('post-crisis', 'Post-crisis', '#4c6b8a'),
    ]
    bin_w, xlim = 5, (-245, 312)
    P = df.dropna(subset=['voc_distance']).copy()
    val = P['voc_distance']
    # 5-day bins aligned to +/-30 days
    bin_pos = np.maximum(np.ceil(val / bin_w), 1) * bin_w - bin_w / 2
    bin_neg = np.floor(val / bin_w) * bin_w + bin_w / 2
    P['x'] = np.where(P.period == 'during crisis', 0.0, np.where(val < 0, bin_neg, bin_pos))
    P['level'] = P.groupby(['period', 'x']).cumcount()

    heights = {p: P[P.period == p].level.max() + 1 for p, _, _ in periods}
    base, y = {}, 0.0
    for p, _, _ in periods:
        base[p] = y + heights[p] - 1
        y += heights[p] + 2.4
    y_total = y - 2.4

    fig_w, left_in, right_in, top_in, bottom_in = 7.5, 1.12, 0.16, 0.24, 0.50
    ax_w_in = fig_w - left_in - right_in
    dot_pt = ax_w_in * 72.0 / ((xlim[1] - xlim[0]) / bin_w)
    ax_h_in = (y_total + 1.2) * dot_pt / 72.0
    fig_h = ax_h_in + top_in + bottom_in

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([left_in / fig_w, bottom_in / fig_h, ax_w_in / fig_w, ax_h_in / fig_h])
    ax.axvspan(-30, 30, color='#eef1f4', lw=0, zorder=0)
    for xv in (-30, 30):
        ax.axvline(xv, color='#7b848e', lw=0.65, ls='--', zorder=1)
    ax.axvline(0, color='#495057', lw=0.75, zorder=1)

    for p, _, color in periods:
        d = P[P.period == p]
        ax.scatter(d.x, base[p] - d.level, s=(dot_pt * 0.84) ** 2, color=color, lw=0, zorder=2)

    ax.set_xlim(*xlim)
    ax.set_ylim(y_total - 0.4, -0.8)
    ax.set_xticks([-240, -180, -120, -60, -30, 0, 30, 60, 120, 180, 240, 300])
    ax.set_yticks([base[p] - (heights[p] - 1) / 2 for p, _, _ in periods])
    ax.set_yticklabels([f'{lbl}\n(n = {(df.period == p).sum()})' for p, lbl, _ in periods], fontsize=7.8)
    ax.tick_params(axis='y', length=0, pad=5)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_xlabel('Days from VOC', fontsize=8.2)
    ax.text(0, -1.0, '±30 days', ha='center', va='bottom', fontsize=7.2, color='#5a636e')
    save_fig(fig, 'FigS1_session_timing')


def build_fig_s2(df):
    """Draw Supplementary Figure S2 showing treatment state across classes and clinical periods."""
    counts_a, counts_b = treatment_tables(df)
    labels = {
        'distant': 'Distant', 'pre-crisis': 'Pre-crisis', 'during crisis': 'During crisis',
        'post-crisis': 'Post-crisis', 'distant/post-crisis': 'Distant/post-crisis',
    }
    fig = plt.figure(figsize=(7.5, 4.35))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[2, 4], hspace=0.58,
                  left=0.225, right=0.980, top=0.810, bottom=0.115)
    axA, axB = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    for ax, counts, title, letter in [
        (axA, counts_a, f'Classification set (n = {counts_a.to_numpy().sum()})', 'A'),
        (axB, counts_b, f'Channel-level analysis set (n = {counts_b.to_numpy().sum()})', 'B'),
    ]:
        for i, (_, row) in enumerate(counts.iterrows()):
            n, left = row.sum(), 0.0
            for state in TREATMENTS:
                share = 100.0 * row[state] / n
                if share > 0:
                    ax.barh(i, share, left=left, height=0.68, color=TREAT_COLORS[state], edgecolor='white', lw=1.1)
                    ax.text(left + share / 2, i, f'{row[state]}', ha='center', va='center',
                            fontsize=7.8, color='white' if state in DARK_BARS else '#111111')
                    left += share
        ax.set_yticks(range(len(counts)))
        ax.set_yticklabels([f'{labels[g]} (n = {r.sum()})' for g, r in counts.iterrows()], fontsize=7.8)
        ax.set_xlim(0, 100)
        ax.set_ylim(len(counts) - 0.42, -0.58)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis='y', length=0, pad=5)
        ax.xaxis.grid(True, color='#e4e8ec', lw=0.6)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=8.2, pad=6)
        fig.text(0.014, ax.get_position().y1 + 0.015, letter, fontsize=13, fontweight='bold', va='bottom')

    axB.set_xlabel('Sessions (%)', fontsize=8.2)
    handles = [Patch(facecolor=TREAT_COLORS[s], label=s) for s in TREATMENTS]
    fig.legend(handles=handles, ncol=4, frameon=False, loc='upper center',
               bbox_to_anchor=(0.54, 0.965), fontsize=7.8, handlelength=1.2)
    save_fig(fig, 'FigS2_treatment_vs_crisis')


def build_fig_s4():
    """Draw Supplementary Figure S4 showing per-participant logistic regression scores."""
    df = pd.read_csv(ROOT / 'work' / 'scores.csv')
    col = 'LogisticRegression'
    has_pre = df.groupby('subject').y.any()
    nopre = df[~df.subject.map(has_pre)]
    nopre_means = nopre.groupby('subject')[col].mean().to_numpy()

    pre_subs = df.loc[df.y == 1, ['subject', 'figure_id']].drop_duplicates().sort_values('figure_id')
    groups = {'rep': [], 'pair': [], 'only': []}
    for subject, fig_id in pre_subs.itertuples(index=False):
        sub = df[df.subject == subject]
        pre_vals = sub.loc[sub.y == 1, col].to_numpy()
        oth_vals = sub.loc[sub.y == 0, col].to_numpy()
        pre_mean = pre_vals.mean()
        if len(oth_vals):
            oth_mean = oth_vals.mean()
            delta = pre_mean - oth_mean
            key = 'rep' if len(pre_vals) >= 2 else 'pair'
        else:
            oth_mean, delta, key = np.nan, pre_mean, 'only'
        rec = dict(fid=f'n{int(fig_id)}', pre=pre_vals, oth=oth_vals, pre_mean=pre_mean, oth_mean=oth_mean, delta=delta)
        groups[key].append(rec)
    for key in groups:
        groups[key].sort(key=lambda r: r['delta'], reverse=True)

    fig = plt.figure(figsize=(7.5, 3.35))
    ax = fig.add_axes([0.08, 0.19, 0.90, 0.69])

    x_rep = [i * 1.0 for i in range(len(groups['rep']))]
    x_pair = [5.3 + i * 1.0 for i in range(len(groups['pair']))]
    x_only = [10.55 + i * 0.86 for i in range(len(groups['only']))]
    x_ref = 13.95

    for xs, hw in [(x_rep, 0.43), (x_pair, 0.43), (x_only, 0.37)]:
        for idx, xc in enumerate(xs):
            if idx % 2 == 1:
                ax.axvspan(xc - hw, xc + hw, ymin=0.0, ymax=0.90, color='#f4f6f8', zorder=0)
    ax.axvspan(x_ref - 0.68, x_ref + 0.68, ymin=0.0, ymax=0.90, color='#f4f6f8', zorder=0)
    ax.axhline(0.5, color='#7b848e', ls='--', lw=0.8, zorder=1)
    for xd in (4.65, 9.95, 12.90):
        ax.axvline(xd, color='#ced5dd', lw=0.8, zorder=1)

    for xpos, label in [
        (np.mean(x_rep), f"Repeated pre-crisis (n = {len(groups['rep'])})"),
        (np.mean(x_pair), f"Single pair (n = {len(groups['pair'])})"),
        (np.mean(x_only), f"Pre-crisis only (n = {len(groups['only'])})"),
        (x_ref, 'No pre-crisis'),
    ]:
        ax.text(xpos, 1.08, label, ha='center', va='center', fontsize=7.4, fontweight='bold')

    xticks, xlabels = [], []
    dx, bar_half = 0.175, 0.115
    for xs, recs in [(x_rep, groups['rep']), (x_pair, groups['pair']), (x_only, groups['only'])]:
        for xc, r in zip(xs, recs):
            xticks.append(xc)
            xlabels.append(f"{r['fid']}\n({len(r['pre'])}/{len(r['oth'])})")
            if len(r['oth']):
                ax.plot([xc - dx, xc + dx], [r['oth_mean'], r['pre_mean']], color='#8c95a0', lw=1.2, zorder=3)
                series = [(xc - dx, r['oth'], C_DIST, C_DARK), (xc + dx, r['pre'], C_PRE, '#991b20')]
            else:
                series = [(xc, r['pre'], C_PRE, '#991b20')]
            for x0, vals, col_dot, col_bar in series:
                if len(vals) > 1:
                    ax.plot([x0 - bar_half, x0 + bar_half], [vals.mean()] * 2,
                            color=col_bar, lw=2.0, solid_capstyle='round', zorder=5)
                    x_pts = x0 + np.linspace(-0.065, 0.065, len(vals))
                else:
                    x_pts = [x0]
                ax.scatter(x_pts, vals, s=26, facecolor=col_dot, edgecolor='white', lw=0.5, alpha=0.95, zorder=6)

    xticks.append(x_ref)
    xlabels.append(f'n = {len(nopre_means)}\n(0/{len(nopre)})')
    rng = np.random.default_rng(SEED)
    ax.scatter(x_ref + rng.uniform(-0.24, 0.24, len(nopre_means)), nopre_means,
               s=20, facecolor=C_DIST, edgecolor='white', lw=0.4, alpha=0.85, zorder=4)
    ax.plot([x_ref - 0.28, x_ref + 0.28], [nopre_means.mean()] * 2,
            color=C_DARK, lw=2.0, solid_capstyle='round', zorder=6)

    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=7.3)
    ax.set_xlim(-0.62, x_ref + 1.02)
    ax.set_ylim(-0.04, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('Predicted Score', fontsize=8.2)
    ax.set_xlabel('Participant (pre-crisis / distant-or-post sessions)', fontsize=8.0)

    handles = [
        Line2D([0], [0], color='none', marker='o', mfc=C_DIST, mec='white', ms=5.6, label='Distant/post-crisis'),
        Line2D([0], [0], color='none', marker='o', mfc=C_PRE, mec='white', ms=5.6, label='Pre-crisis'),
        Line2D([0], [0], color=C_DARK, lw=2.0, label='Mean (n ≥ 2)'),
        Line2D([0], [0], color='#8c95a0', lw=1.2, label='Within-subject pair'),
    ]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.53, 0.90),
               ncol=4, frameon=False, fontsize=7.4, handlelength=1.2)
    save_fig(fig, 'FigS4_participant_scores')


def main():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8.0, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
    sessions = load_sessions()
    build_fig_s1(sessions)
    build_fig_s2(sessions)
    build_fig_s4()


if __name__ == '__main__':
    main()
