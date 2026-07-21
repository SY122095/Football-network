"""
モデル構築・評価モジュール

主な機能:
    - 評価指標の計算（回帰・分類）
    - LightGBM / RandomForest モデル構築（CV対応）
    - CAP曲線（分類モデル評価）
    - 特徴量重要度の取得
    - モデルの保存・読み込み
"""

import pickle
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)
from sklearn.model_selection import KFold, StratifiedKFold

try:
    import lightgbm as lgb
    _HAS_LGB = True
except ImportError:
    _HAS_LGB = False


# ---------------------------------------------------------------------------
# 評価指標
# ---------------------------------------------------------------------------

def calc_regression_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray]
) -> dict:
    """回帰評価指標を返す（MAE, MAPE, RMSE, R²）。"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {
        'MAE':  mean_absolute_error(y_true, y_pred),
        'MAPE': mape,
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2':   r2_score(y_true, y_pred),
    }


def calc_classification_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    y_prob: Optional[Union[pd.Series, np.ndarray]] = None
) -> dict:
    """分類評価指標を返す（Accuracy, AUC, AP, AR）。"""
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
    }
    if y_prob is not None:
        metrics['AUC'] = roc_auc_score(y_true, y_prob)
        metrics['AP']  = average_precision_score(y_true, y_prob)
        # AR (Accuracy Ratio = Gini係数)
        metrics['AR']  = 2 * metrics['AUC'] - 1
    return metrics


def print_metrics(metrics: dict, title: str = '') -> None:
    """指標辞書を整形して表示する。"""
    if title:
        print(f'--- {title} ---')
    for k, v in metrics.items():
        print(f'  {k}: {v:.4f}')


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def build_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict,
    task: str = 'regression'
) -> tuple:
    """
    LightGBMモデルを学習・評価する（単一モデル）。

    Parameters
    ----------
    task: 'regression' | 'binary' | 'multiclass'

    Returns
    -------
    (model, y_pred, metrics)
    """
    assert _HAS_LGB, 'lightgbm がインストールされていません'
    model = lgb.LGBMRegressor(**params) if task == 'regression' else lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
    )
    if task == 'regression':
        y_pred = model.predict(X_test)
        metrics = calc_regression_metrics(y_test, y_pred)
    else:
        y_pred  = model.predict(X_test)
        y_prob  = model.predict_proba(X_test)[:, 1]
        metrics = calc_classification_metrics(y_test, y_pred, y_prob)
    return model, y_pred, metrics


def build_lgbm_cv(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict,
    n_splits: int = 5,
    task: str = 'regression',
    random_state: int = 42
) -> tuple:
    """
    LightGBMのクロスバリデーション学習。

    Returns
    -------
    (モデルリスト, 各foldの評価指標リスト, OOF予測値)
    """
    assert _HAS_LGB, 'lightgbm がインストールされていません'
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state) \
         if task != 'regression' else \
         KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    models, fold_metrics = [], []
    oof_pred = np.zeros(len(y))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y), 1):
        X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        model = lgb.LGBMRegressor(**params) if task == 'regression' else lgb.LGBMClassifier(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
        )
        if task == 'regression':
            pred = model.predict(X_val)
            metrics = calc_regression_metrics(y_val, pred)
        else:
            pred  = model.predict(X_val)
            prob  = model.predict_proba(X_val)[:, 1]
            metrics = calc_classification_metrics(y_val, pred, prob)
            oof_pred[val_idx] = prob
            pred = prob

        if task == 'regression':
            oof_pred[val_idx] = pred

        fold_metrics.append(metrics)
        models.append(model)
        print(f'  Fold {fold}: ' + ', '.join(f'{k}={v:.4f}' for k, v in metrics.items()))

    # 平均
    avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
    print('  Average: ' + ', '.join(f'{k}={v:.4f}' for k, v in avg.items()))
    return models, fold_metrics, oof_pred


# ---------------------------------------------------------------------------
# RandomForest
# ---------------------------------------------------------------------------

def build_rf(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict,
    task: str = 'regression'
) -> tuple:
    """
    RandomForestモデルを学習・評価する。

    Returns
    -------
    (model, y_pred, metrics)
    """
    cls = RandomForestRegressor if task == 'regression' else RandomForestClassifier
    model = cls(**params)
    model.fit(X_train, y_train)
    if task == 'regression':
        y_pred = model.predict(X_test)
        metrics = calc_regression_metrics(y_test, y_pred)
    else:
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = calc_classification_metrics(y_test, y_pred, y_prob)
    return model, y_pred, metrics


# ---------------------------------------------------------------------------
# 特徴量重要度
# ---------------------------------------------------------------------------

def get_feature_importance(
    model,
    feature_names: list,
    importance_type: str = 'gain'
) -> pd.DataFrame:
    """
    モデルから特徴量重要度DataFrameを取得する。

    Parameters
    ----------
    importance_type: LGBMの場合 'gain' | 'split'、RFの場合は無視
    """
    if _HAS_LGB and isinstance(model, (lgb.LGBMRegressor, lgb.LGBMClassifier)):
        imp = model.booster_.feature_importance(importance_type=importance_type)
    else:
        imp = model.feature_importances_
    return (
        pd.DataFrame({'feature': feature_names, 'importance': imp})
        .sort_values('importance', ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# CAP曲線（分類モデル評価）
# ---------------------------------------------------------------------------

def plot_cap_curve(
    y_true: Union[pd.Series, np.ndarray],
    y_prob: Union[pd.Series, np.ndarray],
    ax: Optional[plt.Axes] = None,
    label: str = 'Model'
) -> plt.Axes:
    """
    CAP（Cumulative Accuracy Profile）曲線を描画する。
    縦軸: 累積正例捕捉率、横軸: 全体に占める割合
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    n_total = len(y_true)
    n_pos = y_true.sum()

    sorted_idx = np.argsort(y_prob)[::-1]
    cum_pos = np.cumsum(y_true[sorted_idx])
    x = np.arange(1, n_total + 1) / n_total
    y = cum_pos / n_pos

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    ax.plot(x, y, label=label)
    ax.plot([0, 1], [0, 1], 'k--', label='Random')
    ax.plot([0, n_pos / n_total, 1], [0, 1, 1], 'g--', label='Perfect')
    ax.set_xlabel('全体に占める割合')
    ax.set_ylabel('正例の累積捕捉率')
    ax.set_title('CAP曲線')
    ax.legend()
    ax.grid(alpha=0.3)
    return ax


# ---------------------------------------------------------------------------
# モデルの保存・読み込み
# ---------------------------------------------------------------------------

def save_model(model, path: Union[str, Path]) -> None:
    """モデルをpickleで保存する。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f'Model saved: {path}')


def load_model(path: Union[str, Path]):
    """pickleからモデルを読み込む。"""
    with open(path, 'rb') as f:
        return pickle.load(f)
