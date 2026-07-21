"""
特徴量エンジニアリングモジュール

主な機能:
    - カレンダー特徴量（年月日・曜日・祝日等）
    - 特殊日フラグ（給料日・年金日・5/10/25日等）
    - ラグ特徴量・ローリング統計量
    - 差分特徴量
    - 年月ユーティリティ
"""

from typing import Optional, Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# カレンダー特徴量
# ---------------------------------------------------------------------------

def add_calendar_features(
    df: pd.DataFrame,
    date_col: str,
    prefix: str = ''
) -> pd.DataFrame:
    """
    日付列からカレンダー系特徴量を追加する。

    追加される列:
        year, month, day, dayofweek (0=月〜6=日), dayofyear,
        week_of_year, quarter, is_weekend,
        fiscal_year, fiscal_month (4月始まり),
        days_in_month (月末日)
    """
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    p = prefix

    df[f'{p}year']        = dt.dt.year
    df[f'{p}month']       = dt.dt.month
    df[f'{p}day']         = dt.dt.day
    df[f'{p}dayofweek']   = dt.dt.dayofweek
    df[f'{p}dayofyear']   = dt.dt.dayofyear
    df[f'{p}week_of_year'] = dt.dt.isocalendar().week.astype(int)
    df[f'{p}quarter']     = dt.dt.quarter
    df[f'{p}is_weekend']  = (dt.dt.dayofweek >= 5).astype(int)
    # 日本会計年度（4月始まり）
    df[f'{p}fiscal_year']  = dt.dt.year + (dt.dt.month >= 4).astype(int)
    df[f'{p}fiscal_month'] = ((dt.dt.month - 4) % 12) + 1
    df[f'{p}days_in_month'] = dt.dt.days_in_month
    return df


def add_special_day_flags(
    df: pd.DataFrame,
    date_col: str,
    prefix: str = ''
) -> pd.DataFrame:
    """
    銀行・小売でよく使う特殊日フラグを追加する。

    追加される列:
        is_5x_day  : 5/10/15/20/25/30日フラグ
        is_payday  : 25日フラグ
        is_pension_day: 偶数月15日フラグ（年金支給日の目安）
        is_month_start: 月初（1〜3日）フラグ
        is_month_end  : 月末（月末-2日〜末日）フラグ
    """
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    p = prefix

    df[f'{p}is_5x_day']      = dt.dt.day.isin([5, 10, 15, 20, 25, 30]).astype(int)
    df[f'{p}is_payday']      = (dt.dt.day == 25).astype(int)
    df[f'{p}is_pension_day'] = ((dt.dt.month % 2 == 0) & (dt.dt.day == 15)).astype(int)
    df[f'{p}is_month_start'] = (dt.dt.day <= 3).astype(int)
    df[f'{p}is_month_end']   = (dt.dt.day >= dt.dt.days_in_month - 2).astype(int)
    return df


def add_holidays(
    df: pd.DataFrame,
    date_col: str,
    holiday_dates: list,
    flag_col: str = 'is_holiday'
) -> pd.DataFrame:
    """
    祝日リストをもとにフラグ列を追加する。

    Parameters
    ----------
    holiday_dates: 祝日の日付リスト（'YYYY-MM-DD' 形式またはdatetime）
    """
    df = df.copy()
    holidays = pd.to_datetime(holiday_dates)
    df[flag_col] = pd.to_datetime(df[date_col]).isin(holidays).astype(int)
    return df


# ---------------------------------------------------------------------------
# ラグ・ローリング特徴量
# ---------------------------------------------------------------------------

def add_lag_features(
    df: pd.DataFrame,
    cols: list,
    lags: list,
    group_col: Optional[str] = None,
    sort_col: Optional[str] = None
) -> pd.DataFrame:
    """
    ラグ特徴量を追加する。

    Parameters
    ----------
    cols      : ラグを取る列名のリスト
    lags      : ラグ数のリスト（例: [1, 3, 6]）
    group_col : グループ列名（パネルデータ用）
    sort_col  : ソートに使う列名
    """
    df = df.copy()
    if sort_col:
        df = df.sort_values([group_col, sort_col] if group_col else sort_col)

    for col in cols:
        for lag in lags:
            new_col = f'{col}_lag{lag}'
            if group_col:
                df[new_col] = df.groupby(group_col)[col].shift(lag)
            else:
                df[new_col] = df[col].shift(lag)
    return df


def add_rolling_features(
    df: pd.DataFrame,
    cols: list,
    windows: list,
    agg_funcs: list = ['mean', 'std', 'min', 'max'],
    group_col: Optional[str] = None,
    sort_col: Optional[str] = None
) -> pd.DataFrame:
    """
    ローリング統計量を追加する。

    Parameters
    ----------
    windows  : ウィンドウサイズのリスト（例: [3, 6, 12]）
    agg_funcs: 集計関数のリスト
    """
    df = df.copy()
    if sort_col:
        df = df.sort_values([group_col, sort_col] if group_col else sort_col)

    for col in cols:
        for w in windows:
            base = df.groupby(group_col)[col] if group_col else df[col]
            rolled = base.shift(1).rolling(w) if group_col else df[col].shift(1).rolling(w)
            # group_colあり・なしで処理分岐
            if group_col:
                for func in agg_funcs:
                    df[f'{col}_roll{w}_{func}'] = (
                        df.groupby(group_col)[col]
                        .shift(1)
                        .transform(lambda x: x.rolling(w).agg(func))
                    )
            else:
                for func in agg_funcs:
                    df[f'{col}_roll{w}_{func}'] = df[col].shift(1).rolling(w).agg(func)
    return df


def add_diff_features(
    df: pd.DataFrame,
    cols: list,
    periods: list = [1],
    group_col: Optional[str] = None,
    sort_col: Optional[str] = None
) -> pd.DataFrame:
    """差分特徴量を追加する。"""
    df = df.copy()
    if sort_col:
        df = df.sort_values([group_col, sort_col] if group_col else sort_col)

    for col in cols:
        for p in periods:
            new_col = f'{col}_diff{p}'
            if group_col:
                df[new_col] = df.groupby(group_col)[col].diff(p)
            else:
                df[new_col] = df[col].diff(p)
    return df


# ---------------------------------------------------------------------------
# 年月ユーティリティ
# ---------------------------------------------------------------------------

def ym_range(start_ym: str, end_ym: str) -> list[str]:
    """
    'YYYYMM' 形式の年月リストを生成する。

    Example
    -------
    ym_range('202301', '202303') → ['202301', '202302', '202303']
    """
    start = pd.Period(start_ym, freq='M')
    end = pd.Period(end_ym, freq='M')
    return [str(p).replace('-', '') for p in pd.period_range(start, end, freq='M')]


def add_ym(ym: str, months: int) -> str:
    """'YYYYMM' に指定月数を加減算した年月を返す。"""
    p = pd.Period(ym, freq='M') + months
    return str(p).replace('-', '')
