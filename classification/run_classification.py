"""Nested participant-level cross-validation and session-label permutation tests.

Reads window-level ROI features from data/EEG_Features_Win30_Ovl15_ROI.h5,
saves out-of-fold scores to work/scores.csv, and writes performance summaries
to results/ml_performance.csv, results/ml_summary.txt, and
results/ml_permutation_null.csv.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'EEG_Features_Win30_Ovl15_ROI.h5'
OUT = ROOT / 'results'
WORK = ROOT / 'work'

SEED = 0
N_PERMUTATIONS = 1000
N_BOOT = 2000

PIPELINES = {
    'LinearSVM': Pipeline([
        ('scaler', StandardScaler()),
        ('feat_sel', SelectKBest(f_classif)),
        ('clf', LinearSVC(penalty='l2', dual=False, max_iter=10000, class_weight='balanced', random_state=SEED))
    ]),
    'RandomForest': Pipeline([
        ('feat_sel', SelectKBest(f_classif)),
        ('clf', RandomForestClassifier(class_weight='balanced', random_state=SEED))
    ]),
    'LogisticRegression': Pipeline([
        ('scaler', StandardScaler()),
        ('feat_sel', SelectKBest(f_classif)),
        ('clf', LogisticRegression(max_iter=10000, class_weight='balanced', solver='liblinear', random_state=SEED))
    ]),
}
GRIDS = {
    'LinearSVM': {'feat_sel__k': [2, 3, 4], 'clf__C': [0.01, 0.1, 1, 10]},
    'RandomForest': {'feat_sel__k': [2, 3, 4], 'clf__n_estimators': [50, 100, 200], 'clf__max_depth': [2, 3, 4]},
    'LogisticRegression': {'feat_sel__k': [2, 3, 4], 'clf__C': [0.01, 0.1, 1, 10]},
}


def load_data():
    """Load non-crisis ROI EEG features (180 per session) and session metadata."""
    features, rows = [], []
    with h5py.File(DATA) as f:
        for g in f['recordings'].values():
            period = g['period'].asstr()[0]
            if period == 'during crisis':
                continue
            values = []
            for key in ('band_power', 'wPLI_degree', 'median_freq'):
                a = g[key][:]  # bands x regions x windows
                values.extend([a.mean(axis=-1).ravel(), a.std(axis=-1).ravel()])
            features.append(np.concatenate(values))
            subject = g['name'].asstr()[0].split('_')[0]
            rows.append((subject, int(period == 'pre-crisis'), g['event'][0], g['figure_id'][0]))
    return np.array(features), pd.DataFrame(rows, columns=['subject', 'y', 'event', 'figure_id'])


def inner_cv():
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)


def run_nested(X, y, groups, folds):
    """Run outer leave-one-participant-out CV with inner hyperparameter search."""
    scores = pd.DataFrame(index=range(len(y)), columns=PIPELINES, dtype=float)
    predictions = {m: np.empty(len(y), dtype=int) for m in PIPELINES}
    for train, test in folds:
        for model, pipeline in PIPELINES.items():
            search = GridSearchCV(
                pipeline, GRIDS[model], cv=inner_cv(), scoring='roc_auc',
                n_jobs=-1, error_score='raise',
            )
            search.fit(X[train], y[train], groups=groups[train])
            best = search.best_estimator_
            if model == 'LinearSVM':
                scores.loc[test, model] = best.decision_function(X[test])
            else:
                scores.loc[test, model] = best.predict_proba(X[test])[:, 1]
            predictions[model][test] = best.predict(X[test])
    return scores, predictions


def performance(y, groups, scores, predictions):
    """Compute AUROC, participant-bootstrap 95% CIs, and F1 scores."""
    subjects = np.unique(groups)
    indices = [np.flatnonzero(groups == s) for s in subjects]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(subjects), size=(N_BOOT, len(subjects)))
    samples = [np.concatenate([indices[i] for i in draw]) for draw in draws]
    rows = []
    for model in PIPELINES:
        score = scores[model].to_numpy()
        aucs = [roc_auc_score(y[i], score[i]) for i in samples if len(np.unique(y[i])) == 2]
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        rows.append((model, roc_auc_score(y, score), lo, hi, f1_score(y, predictions[model])))
    return pd.DataFrame(rows, columns=['model', 'AUROC', 'CI95_low', 'CI95_high', 'F1']).set_index('model')


def summarize_scores(df):
    """Summarize participant-level, event-level, and paired pre-crisis score shifts."""
    pre, other = df[df.y == 1], df[df.y == 0]
    lr = 'LogisticRegression'
    detected = pre.groupby('subject')[lr].max() >= 0.5
    events = pre.groupby(['subject', 'event'])[lr].max() >= 0.5
    flagged = other.groupby('subject')[lr].max() >= 0.5
    models = list(PIPELINES)
    shift = (pre.groupby('subject')[models].mean() - other.groupby('subject')[models].mean()).dropna()
    higher = (shift > 0).all(axis=1)
    repeated = pre.groupby('subject').size().loc[shift.index] >= 2
    return [
        'Logistic regression at 0.50',
        f'Participants with a positive pre-crisis session: {detected.sum()}/{len(detected)}',
        f'Events with a positive pre-crisis session: {events.sum()}/{len(events)}',
        f'Positive comparison sessions: {(other[lr] >= 0.5).sum()}/{len(other)}',
        f'Participants with a positive comparison session: {flagged.sum()}/{len(flagged)}',
        f'Higher pre-crisis mean for all classifiers: {higher.sum()}/{len(higher)} paired participants',
        f'Of those with repeated pre-crisis sessions: {higher[repeated].sum()}/{repeated.sum()}',
        f'Median paired shift (logistic regression): {shift[lr].median():+.3f}, '
        f'two-sided Wilcoxon p = {wilcoxon(shift[lr]).pvalue:.3f}',
    ]


def valid_shuffle(y, groups, folds):
    """Require both classes in every inner CV split."""
    for train, _ in folds:
        labels = y[train]
        for a, b in inner_cv().split(train, labels, groups[train]):
            if len(np.unique(labels[a])) < 2 or len(np.unique(labels[b])) < 2:
                return False
    return True


def permutation_tests(X, y, groups, folds):
    """Run checkpointed session-label permutations shared across all three classifiers."""
    np.random.seed(SEED)
    shuffles = []
    while len(shuffles) < N_PERMUTATIONS:
        shuffled = np.random.permutation(y)
        if valid_shuffle(shuffled, groups, folds):
            shuffles.append(shuffled)

    checkpoint = WORK / 'permutations.npy'
    null = np.load(checkpoint).tolist() if checkpoint.exists() else []
    for i in range(len(null), N_PERMUTATIONS):
        shuffled = shuffles[i]
        scores, _ = run_nested(X, shuffled, groups, folds)
        null.append([roc_auc_score(shuffled, scores[m]) for m in PIPELINES])
        np.save(checkpoint, null)
        print(f'Permutation {i + 1}/{N_PERMUTATIONS}', flush=True)
    return pd.DataFrame(null, columns=[f'null_AUROC_{m}' for m in PIPELINES])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--main-only', action='store_true', help='Skip permutation testing.')
    args = parser.parse_args()

    WORK.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    X, df = load_data()
    y, groups = df.y.to_numpy(), df.subject.to_numpy()
    folds = list(LeaveOneGroupOut().split(X, y, groups))

    scores, predictions = run_nested(X, y, groups, folds)
    sessions = pd.concat([df, scores], axis=1)
    sessions.to_csv(WORK / 'scores.csv', index=False)

    perf = performance(y, groups, scores, predictions)
    if not args.main_only:
        null = permutation_tests(X, y, groups, folds)
        null.to_csv(OUT / 'ml_permutation_null.csv', index=False)
        counts = null.rename(columns=lambda s: s.removeprefix('null_AUROC_')).ge(perf.AUROC, axis=1).sum()
        perf['permutation_p'] = (counts + 1) / (len(null) + 1)

    perf.to_csv(OUT / 'ml_performance.csv')
    lines = [
        f'{len(df)} sessions from {len(folds)} participants, {y.sum()} pre-crisis',
        f'AUROC 95% CI by participant bootstrap ({N_BOOT:,} draws)',
        'Permutation test skipped' if args.main_only else f'Session-label permutations: {len(null):,}',
        perf.to_string(float_format=lambda v: f'{v:.3f}'),
        '',
        *summarize_scores(sessions),
    ]
    summary = '\n'.join(lines) + '\n'
    (OUT / 'ml_summary.txt').write_text(summary, encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
