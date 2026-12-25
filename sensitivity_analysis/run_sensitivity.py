"""Participant characteristics, self-reported pain, and treatment-state comparisons.

Reads data/EEG_Features_Win30_Ovl15_Channel.h5 and writes results/table_1.csv
and results/treatment_by_period.txt.
"""
from math import comb, prod
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import fisher_exact, mannwhitneyu

ROOT = Path(__file__).resolve().parent.parent
CHANNEL_FILE = ROOT / 'data' / 'EEG_Features_Win30_Ovl15_Channel.h5'
OUT = ROOT / 'results'

SEED = 0
N_SIM = 100_000
PERIODS = ['distant', 'pre-crisis', 'during crisis', 'post-crisis']
TREATMENTS = ['No Study Intervention', 'Active Acupressure', 'Active Acupuncture', 'Sham Acupuncture']


def load_sessions():
    """Load session-level covariates, clinical periods, and participant IDs."""
    keys = ('treatment', 'age', 'sex', 'hydroxyurea', 'genotype', 'subtype', 'vocs', 'pain', 'voc_distance')
    rows = []
    with h5py.File(CHANNEL_FILE) as f:
        for g in f['recordings'].values():
            row = {k: g[k][0] for k in keys}
            row['subject'] = g['name'].asstr()[0].split('_')[0]
            row['period'] = g['period'].asstr()[0]
            rows.append(row)
    return pd.DataFrame(rows)


def treatment_tables(df):
    """Build contingency tables of treatment state by class and by clinical period."""
    periods = pd.crosstab(df.period, df.treatment).loc[PERIODS]
    periods.columns = TREATMENTS
    classes = pd.DataFrame(
        [periods.loc['pre-crisis'], periods.loc['distant'] + periods.loc['post-crisis']],
        index=['pre-crisis', 'distant/post-crisis'],
    )
    return classes, periods


def fisher_exact_2xk(table):
    """Exact two-sided Fisher-Freeman-Halton p-value for a 2 x k table."""
    table = np.asarray(table, dtype=int)
    cols, row0 = table.sum(axis=0).tolist(), table[0].tolist()
    r0 = sum(row0)

    def weight(x):
        return prod(comb(c, v) for c, v in zip(cols, x))

    w_obs = weight(row0)
    total = extreme = 0

    def walk(i, left, x):
        nonlocal total, extreme
        if i == len(cols) - 1:
            if left <= cols[i]:
                w = weight(x + [left])
                total += w
                extreme += w if w <= w_obs else 0
            return
        for v in range(min(cols[i], left) + 1):
            walk(i + 1, left - v, x + [v])

    walk(0, r0, [])
    return extreme / total


def fisher_monte_carlo(rows, cols, n_iter=N_SIM, seed=SEED):
    """Fixed-margin Monte Carlo Fisher p-value for an r x c table."""
    r_codes, r = pd.factorize(rows)
    c_codes, c = pd.factorize(cols)
    nr, nc = len(r), len(c)
    lg = gammaln(np.arange(len(rows) + 1) + 1)
    obs = lg[np.bincount(r_codes * nc + c_codes, minlength=nr * nc)].sum()  # larger = less likely table
    rng = np.random.default_rng(seed)
    count, done = 0, 0
    while done < n_iter:
        b = min(10_000, n_iter - done)
        perm = np.argsort(rng.random((b, len(rows))), axis=1)
        tabs = np.zeros((b, nr * nc), dtype=int)
        np.add.at(tabs, (np.repeat(np.arange(b), len(rows)), (r_codes[perm] * nc + c_codes).ravel()), 1)
        count += int(np.sum(lg[tabs].sum(axis=1) >= obs - 1e-7 * abs(obs)))
        done += b
    return (count + 1) / (n_iter + 1)


def participant_table(df, classification):
    """Construct Table 1 comparing participants with and without pre-crisis sessions."""
    people = df.drop_duplicates('subject').set_index('subject')
    people['sessions'] = df.groupby('subject').size()
    has_pre = classification.period.eq('pre-crisis').groupby(classification.subject).any()
    yes, no = people.loc[has_pre.index[has_pre]], people.loc[has_pre.index[~has_pre]]
    rows = []

    def continuous(label, key, iqr=False):
        def fmt(x):
            lo, hi = x.quantile([0.25, 0.75]) if iqr else (x.min(), x.max())
            return f'{x.median():.0f} ({lo:.0f}-{hi:.0f})'
        rows.append([label, *[fmt(g[key]) for g in (people, yes, no)], mannwhitneyu(yes[key], no[key]).pvalue])

    def exact(key):
        return fisher_exact(pd.crosstab(has_pre, people.loc[has_pre.index, key]).to_numpy()).pvalue

    def category(label, key, value):
        counts = [f'{(g[key] == value).sum()} ({100 * (g[key] == value).mean():.0f}%)' for g in (people, yes, no)]
        rows.append([label, *counts, exact(key) if key != 'subtype' else None])

    continuous('Age, median (IQR)', 'age', iqr=True)
    category('Female', 'sex', 1)
    rows.append(['Genotype', '', '', '', exact('genotype')])
    for value, label in enumerate(['HbSS', 'HbSC', 'HbSβ0-thalassemia', 'HbSβ+-thalassemia'], 1):
        category(label, 'subtype', value)
    category('Hydroxyurea use', 'hydroxyurea', 2)
    continuous('EEG sessions, median (range)', 'sessions')
    continuous('VOCs, median (range)', 'vocs')

    cols = [
        'Characteristic', f'All (n={len(people)})',
        f'With pre-crisis (n={len(yes)})', f'Without pre-crisis (n={len(no)})', 'p',
    ]
    return pd.DataFrame(rows, columns=cols)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_sessions()
    classification = df[df.period != 'during crisis']

    participant_table(df, classification).to_csv(OUT / 'table_1.csv', index=False)

    pre = classification.period == 'pre-crisis'
    pain_pre = classification.loc[pre, 'pain'].dropna()
    pain_other = classification.loc[~pre, 'pain'].dropna()
    pain_p = mannwhitneyu(pain_pre, pain_other).pvalue

    classes, periods = treatment_tables(df)
    p_class = fisher_exact_2xk(classes.to_numpy())
    p_period = fisher_monte_carlo(df.period.to_numpy(), df.treatment.to_numpy())

    lines = [
        'Treatment state at recording (Figure S2A)',
        classes.to_string(),
        f"Two-sided Fisher's exact test: p = {p_class:.3f}",
        '',
        'Treatment state by clinical period (Figure S2B)',
        periods.to_string(),
        f"Fisher's test ({N_SIM:,} fixed-margin simulations): p = {p_period:.3f}",
        '',
        'Self-reported pain at recording',
        f'Pre-crisis: median {pain_pre.median():.3f} (n={len(pain_pre)})',
        f'Distant/post-crisis: median {pain_other.median():.3f} (n={len(pain_other)})',
        f'Two-sided Mann-Whitney U test: p = {pain_p:.3f}',
    ]
    summary = '\n'.join(lines) + '\n'
    (OUT / 'treatment_by_period.txt').write_text(summary, encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
