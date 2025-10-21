from __future__ import annotations
import os
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits, fetch_openml, load_breast_cancer
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import resample
RANDOM_STATE = 42

def load_datasets(include: Optional[List[str]]=None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:

    def _encode_labels(y):
        y = np.asarray(y)
        if y.dtype.kind in 'OUS':
            return LabelEncoder().fit_transform(y)
        return y
    data = {}
    digits = load_digits()
    data['digits'] = (digits.data, digits.target)
    bc = load_breast_cancer()
    data['breast_cancer'] = (bc.data, bc.target)
    try:
        letter = fetch_openml(name='letter', version=1, as_frame=False, parser='auto')
        data['letter'] = (letter.data, _encode_labels(letter.target))
    except Exception as e:
        print(f'Could not load letter dataset: {e}')
        pass
    try:
        cov = fetch_openml(name='covertype', version=3, as_frame=False, parser='auto')
        y_encoded = _encode_labels(cov.target)
        X, y = resample(cov.data, y_encoded, n_samples=50000, random_state=RANDOM_STATE, stratify=y_encoded)
        data['covertype'] = (X, y)
    except Exception as e:
        print(f'Could not load covertype dataset: {e}')
        pass
    if include is None:
        return data
    include_set = set(include)
    return {k: v for k, v in data.items() if k in include_set}

def _safe_auc(y_true, proba) -> float:
    try:
        if proba.ndim == 1:
            return float(roc_auc_score(y_true, proba))
        return float(roc_auc_score(y_true, proba, multi_class='ovr', average='weighted'))
    except Exception:
        return float('nan')

def evaluate_rf_with_train(X, y, *, n_estimators=200, max_features='sqrt', max_depth=None, max_samples=None, cv_folds=5, random_state=RANDOM_STATE) -> Dict[str, float]:
    clf = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, max_depth=max_depth, bootstrap=True, max_samples=max_samples, n_jobs=-1, random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    train_acc, train_f1, train_auc, train_logloss = ([], [], [], [])
    test_acc, test_f1, test_auc, test_logloss = ([], [], [], [])
    for tr, te in cv.split(X, y):
        Xtr, Xte = (X[tr], X[te])
        ytr, yte = (y[tr], y[te])
        est = clone(clf).fit(Xtr, ytr)
        ytr_pred = est.predict(Xtr)
        train_acc.append(accuracy_score(ytr, ytr_pred))
        train_f1.append(f1_score(ytr, ytr_pred, average='weighted'))
        if hasattr(est, 'predict_proba'):
            ptr = est.predict_proba(Xtr)
            train_logloss.append(log_loss(ytr, ptr))
            if ptr.shape[1] == 2:
                ptr = ptr[:, 1]
            train_auc.append(_safe_auc(ytr, ptr))
        else:
            train_auc.append(float('nan'))
        yte_pred = est.predict(Xte)
        test_acc.append(accuracy_score(yte, yte_pred))
        test_f1.append(f1_score(yte, yte_pred, average='weighted'))
        if hasattr(est, 'predict_proba'):
            pte = est.predict_proba(Xte)
            test_logloss.append(log_loss(yte, pte))
            if pte.shape[1] == 2:
                pte = pte[:, 1]
            test_auc.append(_safe_auc(yte, pte))
        else:
            test_auc.append(float('nan'))

    def s(a):
        return (float(np.mean(a)), float(np.std(a)))
    return {'train_accuracy_mean': s(train_acc)[0], 'train_accuracy_std': s(train_acc)[1], 'train_f1_mean': s(train_f1)[0], 'train_f1_std': s(train_f1)[1], 'train_auc_mean': s(train_auc)[0], 'train_auc_std': s(train_auc)[1], 'train_log_loss_mean': s(train_logloss)[0], 'train_log_loss_std': s(train_logloss)[1], 'test_accuracy_mean': s(test_acc)[0], 'test_accuracy_std': s(test_acc)[1], 'test_f1_mean': s(test_f1)[0], 'test_f1_std': s(test_f1)[1], 'test_auc_mean': s(test_auc)[0], 'test_auc_std': s(test_auc)[1], 'test_log_loss_mean': s(test_logloss)[0], 'test_log_loss_std': s(test_logloss)[1]}

def sweep_depth_with_train(datasets, depths, *, n_estimators, max_features, max_samples, cv_folds) -> pd.DataFrame:
    rows = []
    for ds_name, (X, y) in datasets.items():
        for d in depths:
            m = evaluate_rf_with_train(X, y, n_estimators=n_estimators, max_features=max_features, max_depth=d, max_samples=max_samples, cv_folds=cv_folds)
            rows.append({'dataset': ds_name, 'n_estimators': n_estimators, 'max_features': str(max_features), 'max_samples': max_samples if max_samples is not None else 1.0, 'max_depth': -1 if d is None else d, **m})
    return pd.DataFrame(rows)

def sweep_trees_vs_depth_with_train(datasets, depths, n_trees_list, *, max_features, max_samples, cv_folds, random_state=RANDOM_STATE) -> pd.DataFrame:
    rows = []
    for ds_name, (X, y) in datasets.items():
        for n in n_trees_list:
            for d in depths:
                m = evaluate_rf_with_train(X, y, n_estimators=n, max_features=max_features, max_depth=d, max_samples=max_samples, cv_folds=cv_folds, random_state=random_state)
                rows.append({'dataset': ds_name, 'n_estimators': n, 'max_features': str(max_features), 'max_samples': max_samples if max_samples is not None else 1.0, 'max_depth': -1 if d is None else d, **m})
    return pd.DataFrame(rows)

def sweep_max_features_at_best_depth_with_train(datasets, best_depths: dict, *, n_estimators, max_samples, cv_folds, random_state=RANDOM_STATE) -> pd.DataFrame:
    rows = []

    def _expand_max_features(n_features: int):
        candidates = ['sqrt', 'log2', 1.0, 0.2, 0.4, 0.6, 0.8]
        seen, ordered = (set(), [])
        for c in candidates:
            key = c if not isinstance(c, float) else round(c, 3)
            if key not in seen:
                seen.add(key)
                ordered.append(c)
        return ordered
    for ds_name, (X, y) in datasets.items():
        d = best_depths[ds_name]
        for mf in _expand_max_features(X.shape[1]):
            m = evaluate_rf_with_train(X, y, n_estimators=n_estimators, max_features=mf, max_depth=d, max_samples=max_samples, cv_folds=cv_folds, random_state=random_state)
            rows.append({'dataset': ds_name, 'n_estimators': n_estimators, 'max_features': str(mf), 'max_samples': max_samples if max_samples is not None else 1.0, 'max_depth': -1 if d is None else d, **m})
    return pd.DataFrame(rows)

def sweep_depth_x_max_features_with_train(datasets, depths, max_features_list, *, n_estimators, max_samples, cv_folds, random_state=RANDOM_STATE) -> pd.DataFrame:
    rows = []
    for ds_name, (X, y) in datasets.items():
        for d in depths:
            for mf in max_features_list:
                m = evaluate_rf_with_train(X, y, n_estimators=n_estimators, max_features=mf, max_depth=d, max_samples=max_samples, cv_folds=cv_folds, random_state=random_state)
                rows.append({'dataset': ds_name, 'n_estimators': n_estimators, 'max_features': str(mf), 'max_samples': max_samples if max_samples is not None else 1.0, 'max_depth': -1 if d is None else d, **m})
    return pd.DataFrame(rows)

def find_best_depths_from_trainaware(df_depth_train: pd.DataFrame, metric: str='test_accuracy_mean') -> dict:
    best = {}
    ascending = 'loss' in metric
    for ds_name, g in df_depth_train.groupby('dataset'):
        g2 = g.copy()
        g2['tie_depth'] = g2['max_depth'].replace({-1: 10 ** 9})
        g2 = g2.sort_values([metric, 'tie_depth'], ascending=[ascending, True])
        d = int(g2.iloc[0]['max_depth'])
        best[ds_name] = None if d == -1 else d
    return best

def plot_depth_train_test_per_dataset(df_depth_train: pd.DataFrame, metric: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    df = df_depth_train.copy()
    df['depth_label'] = df['max_depth'].replace({-1: np.nan})
    for ds_name, g in df.groupby('dataset'):
        gg = g.sort_values(by=['depth_label'], key=lambda s: np.where(s.isna(), np.inf, s))
        plt.figure()
        plt.plot(gg['depth_label'], gg[f'train_{metric}_mean'], marker='o', label=f'train_{metric}')
        plt.plot(gg['depth_label'], gg[f'test_{metric}_mean'], marker='o', label=f'test_{metric}')
        plt.xlabel('max_depth (NaN = None)')
        plt.ylabel(metric.upper())
        plt.title(f'{ds_name}: train vs test {metric} vs max_depth')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        plt.savefig(os.path.join(outdir, f'plot_depth_train_test_{metric}_{ds_name}.png'), bbox_inches='tight', dpi=150)
        plt.close()

def plot_summary_depth_gap_all_datasets(df_depth_train: pd.DataFrame, metric: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    df = df_depth_train.copy()
    df['depth_label'] = df['max_depth'].replace({-1: np.nan})
    df['gap'] = df[f'train_{metric}_mean'] - df[f'test_{metric}_mean']
    plt.figure()
    for ds, g in df.groupby('dataset'):
        gg = g.sort_values(by=['depth_label'], key=lambda s: np.where(s.isna(), np.inf, s))
        plt.plot(gg['depth_label'], gg['gap'], marker='o', label=str(ds))
    plt.axhline(0.0, linestyle='--')
    plt.xlabel('max_depth (NaN = None)')
    plt.ylabel(f'train–test {metric.upper()} gap')
    plt.title('All datasets — generalization gap vs depth')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig(os.path.join(outdir, f'summary_depth_gap_{metric}_all_datasets.png'), bbox_inches='tight', dpi=150)
    plt.close()

def plot_trees_vs_depth_heatmaps_train_test(df_tvd_train: pd.DataFrame, metric: str, split: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    col = f'{split}_{metric}_mean'
    for ds_name, g in df_tvd_train.groupby('dataset'):
        pivot = g.pivot(index='max_depth', columns='n_estimators', values=col)
        plt.figure()
        plt.imshow(pivot.values, aspect='auto', interpolation='nearest')
        plt.colorbar(label=f'{split}_{metric}')
        plt.xlabel('n_estimators')
        plt.ylabel('max_depth (-1=None)')
        plt.title(f'{ds_name}: {split} {metric} heatmap')
        plt.xticks(ticks=range(pivot.shape[1]), labels=pivot.columns.tolist(), rotation=45)
        plt.yticks(ticks=range(pivot.shape[0]), labels=pivot.index.tolist())
        plt.savefig(os.path.join(outdir, f'heatmap_trees_vs_depth_{split}_{metric}_{ds_name}.png'), bbox_inches='tight', dpi=150)
        plt.close()

def plot_summary_trees_vs_depth_best_all_datasets_train_test(df_tvd_train: pd.DataFrame, metric: str, split: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    col = f'{split}_{metric}_mean'
    df = df_tvd_train.copy()
    df['depth_label'] = df['max_depth'].replace({-1: np.nan})
    agg_func = 'min' if 'loss' in metric else 'max'
    agg = df.groupby(['dataset', 'depth_label'], dropna=False)[col].agg(agg_func).reset_index()
    plt.figure()
    for ds, g in agg.groupby('dataset'):
        gg = g.sort_values(by=['depth_label'], key=lambda s: np.where(s.isna(), np.inf, s))
        plt.plot(gg['depth_label'], gg[col], marker='o', label=str(ds))
    plt.xlabel('max_depth (NaN = None)')
    plt.ylabel(f'best {split}_{metric} over n_estimators')
    plt.title(f'All datasets — best {split}_{metric} per depth (trees×depth)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig(os.path.join(outdir, f'summary_trees_vs_depth_best_{split}_{metric}_all_datasets.png'), bbox_inches='tight', dpi=150)
    plt.close()

def plot_max_features_train_test_per_dataset(df_mf_train: pd.DataFrame, metric: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    df = df_mf_train.copy()
    known_order = ['sqrt', 'log2', '0.2', '0.4', '0.6', '0.8', '1.0']

    def order_key(x):
        xs = str(x)
        try:
            return (0, float(xs))
        except ValueError:
            if xs in known_order:
                return (1, known_order.index(xs))
            return (2, xs)
    for ds_name, g in df.groupby('dataset'):
        g = g.copy()
        g['__ord__'] = g['max_features'].astype(str).map(order_key)
        g = g.sort_values('__ord__')
        xs = range(len(g))
        plt.figure()
        plt.plot(xs, g[f'train_{metric}_mean'], marker='o', label=f'train_{metric}')
        plt.plot(xs, g[f'test_{metric}_mean'], marker='o', label=f'test_{metric}')
        plt.xticks(xs, g['max_features'].astype(str).tolist(), rotation=45, ha='right')
        plt.xlabel('max_features')
        plt.ylabel(metric.upper())
        plt.title(f'{ds_name}: train vs test {metric} vs max_features (best depth)')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend()
        plt.savefig(os.path.join(outdir, f'plot_maxfeatures_train_test_{metric}_{ds_name}.png'), bbox_inches='tight', dpi=150)
        plt.close()

def plot_summary_maxfeatures_gap_all_datasets(df_mf_train: pd.DataFrame, metric: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    df = df_mf_train.copy()
    df['gap'] = df[f'train_{metric}_mean'] - df[f'test_{metric}_mean']
    known_order = ['sqrt', 'log2', '0.2', '0.4', '0.6', '0.8', '1.0']

    def order_key(x):
        xs = str(x)
        try:
            return (0, float(xs))
        except ValueError:
            if xs in known_order:
                return (1, known_order.index(xs))
            return (2, xs)
    plt.figure()
    tick_labels = None
    for idx, (ds, g) in enumerate(df.groupby('dataset')):
        gg = g.copy()
        gg['__ord__'] = gg['max_features'].astype(str).map(order_key)
        gg = gg.sort_values('__ord__')
        xs = range(len(gg))
        plt.plot(xs, gg['gap'], marker='o', label=str(ds))
        if tick_labels is None:
            tick_labels = gg['max_features'].astype(str).tolist()
    if tick_labels:
        plt.xticks(range(len(tick_labels)), tick_labels, rotation=45, ha='right')
    plt.axhline(0.0, linestyle='--')
    plt.xlabel('max_features (ordered)')
    plt.ylabel(f'train–test {metric.upper()} gap')
    plt.title('All datasets — gap vs max_features (best depth)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig(os.path.join(outdir, f'summary_maxfeatures_gap_{metric}_all_datasets.png'), bbox_inches='tight', dpi=150)
    plt.close()

def _max_features_order_key(xs):
    known_order = ['sqrt', 'log2', '0.2', '0.4', '0.6', '0.8', '1.0']
    s = str(xs)
    try:
        return (0, float(s))
    except Exception:
        if s in known_order:
            return (1, known_order.index(s))
        return (2, s)

def plot_depth_x_max_features_heatmaps_train_test(df_dxmf_train: pd.DataFrame, metric: str, split: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    col = f'{split}_{metric}_mean'
    for ds_name, g in df_dxmf_train.groupby('dataset'):
        gp = g.copy()
        gp['mf_str'] = gp['max_features'].astype(str)
        ordered_mfs = sorted(gp['mf_str'].unique().tolist(), key=_max_features_order_key)
        pivot = gp.pivot(index='max_depth', columns='mf_str', values=col)
        present_ordered = [m for m in ordered_mfs if m in pivot.columns]
        pivot = pivot.reindex(columns=present_ordered)
        plt.figure()
        plt.imshow(pivot.values, aspect='auto', interpolation='nearest')
        plt.colorbar(label=f'{split}_{metric}')
        plt.xlabel('max_features')
        plt.ylabel('max_depth (-1=None)')
        plt.title(f'{ds_name}: {split} {metric} heatmap (depth × max_features)')
        plt.xticks(ticks=range(len(pivot.columns)), labels=pivot.columns.tolist(), rotation=45, ha='right')
        plt.yticks(ticks=range(pivot.shape[0]), labels=pivot.index.tolist())
        plt.savefig(os.path.join(outdir, f'heatmap_depth_vs_maxfeatures_{split}_{metric}_{ds_name}.png'), bbox_inches='tight', dpi=150)
        plt.close()

def plot_summary_depth_x_max_features_best_all_datasets_train_test(df_dxmf_train: pd.DataFrame, metric: str, split: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    col = f'{split}_{metric}_mean'
    df = df_dxmf_train.copy()
    df['depth_label'] = df['max_depth'].replace({-1: np.nan})
    agg_func = 'min' if 'loss' in metric else 'max'
    agg = df.groupby(['dataset', 'depth_label'], dropna=False)[col].agg(agg_func).reset_index()
    plt.figure()
    for ds, g in agg.groupby('dataset'):
        gg = g.sort_values(by=['depth_label'], key=lambda s: np.where(s.isna(), np.inf, s))
        plt.plot(gg['depth_label'], gg[col], marker='o', label=str(ds))
    plt.xlabel('max_depth (NaN = None)')
    plt.ylabel(f'best {split}_{metric} over max_features')
    plt.title(f'All datasets — best {split}_{metric} per depth (depth × max_features)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.savefig(os.path.join(outdir, f'summary_depth_vs_maxfeatures_best_{split}_{metric}_all_datasets.png'), bbox_inches='tight', dpi=150)
    plt.close()