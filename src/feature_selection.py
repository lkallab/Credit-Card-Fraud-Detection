"""Training-only MI and nested, budget-grid recursive feature elimination."""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
from .config import SEED
from .models import build_model
from .preprocessing import build_preprocessor

CONFIGS = ('fs0', 'fs1', 'fs2', 'fs3', 'fs4')
BUDGETS = (4, 8, 12, 16, 20, 'all')
MI_THRESHOLD = 0.001
INNER_FOLDS = 3


def prepare(X_train, X_val):
    pre = build_preprocessor()
    a = pre.fit_transform(X_train)
    b = pre.transform(X_val)
    names = list(pre.get_feature_names_out())
    return pd.DataFrame(a, columns=names, index=X_train.index), pd.DataFrame(b, columns=names, index=X_val.index)


def rank_mi(X, y, seed=SEED):
    scores = mutual_info_classif(X, y, random_state=seed)
    return pd.Series(scores, index=X.columns).sort_values(ascending=False, kind='stable')


def candidates(ranking):
    selected = ranking[ranking > MI_THRESHOLD].index.tolist()
    # An empty candidate set cannot train a classifier. Fail explicitly.
    if not selected:
        raise ValueError('No feature exceeds the MI threshold')
    return selected


def elimination_path(X, y, features, budgets=BUDGETS, seed=SEED):
    """Fit one model per distinct size, dropping lowest importance between sizes."""
    active = list(features)
    sizes = sorted({len(active) if k == 'all' else min(k, len(active)) for k in budgets}, reverse=True)
    path = {}
    for size in sizes:
        if len(active) != size:
            # Importance is from the model fitted at the previous larger size.
            keep = np.argsort(-importance, kind='stable')[:size]
            active = [active[i] for i in sorted(keep)]
        model = build_model('xgboost', seed)
        model.fit(X[active], y)
        importance = model.feature_importances_
        path[size] = (active.copy(), model)
    return {k: path[len(features) if k == 'all' else min(k, len(features))] for k in budgets}


def nested_budgets(X, y, seed=SEED, inner_folds=INNER_FOLDS):
    """Each inner training split fits its own preprocessing, MI and elimination path."""
    cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, va) in enumerate(cv.split(X, y), 1):
        a, b = prepare(X.iloc[tr], X.iloc[va])
        yt, yv = y.iloc[tr], y.iloc[va]
        path = elimination_path(a, yt, candidates(rank_mi(a, yt, seed)), seed=seed)
        for budget, (features, model) in path.items():
            scores = model.predict_proba(b[features])[:, list(model.classes_).index(1)]
            rows.append(dict(inner_fold=fold, budget=str(budget), n_features=len(features),
                             accuracy=accuracy_score(yv, scores >= .5),
                             average_precision=average_precision_score(yv, scores)))
    frame = pd.DataFrame(rows)
    means = frame.groupby('budget', sort=False)[['accuracy','average_precision','n_features']].mean()
    winners = {}
    for config, metric in [('fs3','accuracy'), ('fs4','average_precision')]:
        order = means.sort_values([metric, 'n_features'], ascending=[False, True], kind='stable')
        k = order.index[0]
        winners[config] = 'all' if k == 'all' else int(k)
    return winners, rows


def select_subsets(X_train, y_train, X_transformed, configs=CONFIGS, seed=SEED, inner_folds=INNER_FOLDS):
    subsets, chosen, inner = {}, {}, []
    if 'fs0' in configs:
        subsets['fs0'] = list(X_transformed.columns)
    if set(configs) - {'fs0'}:
        ranking = rank_mi(X_transformed, y_train, seed)
        if 'fs1' in configs:
            subsets['fs1'] = ranking.index[:8].tolist()
        if 'fs2' in configs:
            subsets['fs2'] = candidates(ranking)
        recursive = set(configs) & {'fs3','fs4'}
        if recursive:
            chosen, inner = nested_budgets(X_train, y_train, seed, inner_folds)
            path = elimination_path(X_transformed, y_train, candidates(ranking), seed=seed)
            for key in recursive:
                subsets[key] = path[chosen[key]][0]
    return subsets, chosen, inner


def stability_rows(selections, universe):
    """One row per fold pair and per feature, independent of downstream model."""
    pairs, frequencies = [], []
    for config, group in selections.groupby('configuration'):
        sets = [(int(r.cv_seed), int(r.fold), set(r.features.split(','))) for r in group.itertuples()]
        for (sa, fa, a), (sb, fb, b) in combinations(sets, 2):
            pairs.append(dict(configuration=config, seed_a=sa, fold_a=fa, seed_b=sb, fold_b=fb,
                              jaccard=len(a & b)/len(a | b)))
        for f in universe:
            count = sum(f in s for _, _, s in sets)
            frequencies.append(dict(configuration=config, feature=f, selected_count=count,
                                    total_folds=len(sets), frequency=count/len(sets)))
    return pairs, frequencies
