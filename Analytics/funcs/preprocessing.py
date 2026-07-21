"""
データ前処理・クリーニングモジュール

主な機能:
    - データ概要表示
    - 欠損値・重複の確認・処理
    - 外れ値処理
    - 時系列の学習/テスト分割
    - ラベルエンコーディング・標準化
"""

from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


# ---------------------------------------------------------------------------
# データ確認
# ---------------------------------------------------------------------------

def check_df(df: pd.DataFrame, name: str = 'DataFrame') -> None:
    """DataFrameの基本情報（形状・型・欠損・重複）を表示する。"""
    print(f'=== {name} ===')
    print(f'  shape     : {df.shape}')
    print(f'  duplicates: {df.duplicated().sum()}')
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing):
        print('  missing values:')
        for col, cnt in missing.items():
            print(f'    {col}: {cnt} ({cnt / len(df):.1%})')
    else:
        print('  missing values: none')
    print(df.dtypes.to_string())
    print()


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """欠損値のサマリーDataFrameを返す。"""
    counts = df.isnull().sum()
    ratios = df.isnull().mean()
    return (
        pd.DataFrame({'count': counts, 'ratio': ratios})
        .query('count > 0')
        .sort_values('ratio', ascending=False)
    )


def get_dtype_summary(df: pd.DataFrame) -> pd.DataFrame:
    """列ごとのデータ型・ユニーク数・サンプル値をまとめて返す。"""
    rows = []
    for col in df.columns:
        rows.append({
            'column': col,
            'dtype': str(df[col].dtype),
            'nunique': df[col].nunique(),
            'sample': df[col].dropna().iloc[0] if len(df[col].dropna()) else None,
            'missing': df[col].isnull().sum(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 重複・欠損処理
# ---------------------------------------------------------------------------

def remove_duplicates(
    df: pd.DataFrame,
    subset: Optional[list] = None,
    keep: str = 'first'
) -> pd.DataFrame:
    """重複行を削除して結果を返す。削除件数を表示する。"""
    before = len(df)
    df = df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
    print(f'remove_duplicates: {before} → {len(df)} ({before - len(df)} 件削除)')
    return df


def fill_missing(
    df: pd.DataFrame,
    strategy: str = 'median',
    cols: Optional[list] = None,
    fill_value=None
) -> pd.DataFrame:
    """
    欠損値を補完する。

    Parameters
    ----------
    strategy  : 'median' | 'mean' | 'mode' | 'zero' | 'value'
    cols      : 対象列。None の場合は数値列全体
    fill_value: strategy='value' の場合に使う値
    """
    df = df.copy()
    target_cols = cols or df.select_dtypes(include='number').columns.tolist()
    for col in target_cols:
        if strategy == 'median':
            df[col] = df[col].fillna(df[col].median())
        elif strategy == 'mean':
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == 'mode':
            df[col] = df[col].fillna(df[col].mode()[0])
        elif strategy == 'zero':
            df[col] = df[col].fillna(0)
        elif strategy == 'value':
            df[col] = df[col].fillna(fill_value)
    return df


# ---------------------------------------------------------------------------
# 外れ値処理
# ---------------------------------------------------------------------------

def clip_outliers(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    lower_q: float = 0.01,
    upper_q: float = 0.99
) -> pd.DataFrame:
    """分位数でクリッピングして外れ値を抑制する。"""
    df = df.copy()
    target_cols = cols or df.select_dtypes(include='number').columns.tolist()
    for col in target_cols:
        lo = df[col].quantile(lower_q)
        hi = df[col].quantile(upper_q)
        df[col] = df[col].clip(lo, hi)
    return df


def flag_outliers_iqr(
    df: pd.DataFrame,
    col: str,
    k: float = 1.5
) -> pd.Series:
    """IQR法で外れ値フラグ（True=外れ値）を返す。"""
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    return (df[col] < q1 - k * iqr) | (df[col] > q3 + k * iqr)


# ---------------------------------------------------------------------------
# 学習/テスト分割（時系列）
# ---------------------------------------------------------------------------

def train_test_split_by_date(
    df: pd.DataFrame,
    date_col: str,
    split_date: str,
    date_format: Optional[str] = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    日付列を基準に時系列の学習・テスト分割を行う。

    Parameters
    ----------
    split_date: この日付より前を学習、以降をテストとする（YYYY-MM-DD or YYYYMM等）
    """
    col = pd.to_datetime(df[date_col], format=date_format)
    threshold = pd.to_datetime(split_date, format=date_format)
    train = df[col < threshold].reset_index(drop=True)
    test = df[col >= threshold].reset_index(drop=True)
    print(f'train: {len(train):,}行 / test: {len(test):,}行')
    return train, test


# ---------------------------------------------------------------------------
# エンコーディング・スケーリング
# ---------------------------------------------------------------------------

def label_encode(
    df: pd.DataFrame,
    cols: list
) -> tuple[pd.DataFrame, dict]:
    """
    カテゴリ列をラベルエンコーディングする。

    Returns
    -------
    (エンコード済みDataFrame, {列名: LabelEncoderオブジェクト})
    """
    df = df.copy()
    encoders = {}
    for col in cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def standardize(
    df: pd.DataFrame,
    cols: list,
    method: str = 'standard'
) -> tuple[pd.DataFrame, object]:
    """
    数値列を標準化（or 正規化）する。

    Parameters
    ----------
    method: 'standard' (StandardScaler) | 'minmax' (MinMaxScaler)

    Returns
    -------
    (スケーリング済みDataFrame, fittedなScalerオブジェクト)
    """
    df = df.copy()
    scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
    df[cols] = scaler.fit_transform(df[cols])
    return df, scaler


# ---------------------------------------------------------------------------
# 前処理パイプライン
# ---------------------------------------------------------------------------

def basic_pipeline(
    df: pd.DataFrame,
    drop_cols: Optional[list] = None,
    fill_strategy: str = 'median',
    clip: bool = False
) -> pd.DataFrame:
    """
    基本的な前処理パイプライン:
    1. 不要列削除
    2. 欠損値補完
    3. 外れ値クリッピング（オプション）
    """
    df = df.copy()
    if drop_cols:
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    df = fill_missing(df, strategy=fill_strategy)
    if clip:
        df = clip_outliers(df)
    return df
