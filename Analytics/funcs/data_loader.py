"""
データ読み込み・保存モジュール

主な機能:
    - YAML設定ファイルの読み込み
    - CSV / Excel / Parquet の読み込み・保存
    - 月次ファイルの結合
    - ファイル・ディレクトリのユーティリティ
"""

import os
import re
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------

def load_yaml(path: Union[str, Path]) -> dict:
    """YAMLファイルを読み込んで辞書を返す。"""
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_yaml(data: dict, path: Union[str, Path]) -> None:
    """辞書をYAMLファイルに保存する。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def load_csv(
    path: Union[str, Path],
    encoding: str = 'utf-8-sig',
    **kwargs
) -> pd.DataFrame:
    """CSVを読み込む。デフォルトエンコーディングはUTF-8 BOM付き。"""
    return pd.read_csv(path, encoding=encoding, **kwargs)


def save_csv(
    df: pd.DataFrame,
    path: Union[str, Path],
    encoding: str = 'utf-8-sig',
    index: bool = False,
    **kwargs
) -> None:
    """DataFrameをCSVに保存する。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, encoding=encoding, index=index, **kwargs)


# ---------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------

def load_excel(
    path: Union[str, Path],
    sheet_name: Union[str, int, None] = 0,
    **kwargs
) -> pd.DataFrame:
    """Excelファイルを読み込む。"""
    return pd.read_excel(path, sheet_name=sheet_name, **kwargs)


def save_excel(
    df: pd.DataFrame,
    path: Union[str, Path],
    sheet_name: str = 'Sheet1',
    index: bool = False,
    **kwargs
) -> None:
    """DataFrameをExcelに保存する。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, sheet_name=sheet_name, index=index, **kwargs)


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------

def load_parquet(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """Parquetファイルを読み込む。"""
    return pd.read_parquet(path, **kwargs)


def save_parquet(
    df: pd.DataFrame,
    path: Union[str, Path],
    **kwargs
) -> None:
    """DataFrameをParquetに保存する。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, **kwargs)


# ---------------------------------------------------------------------------
# 月次ファイル結合
# ---------------------------------------------------------------------------

def _ym_to_int(ym: str) -> int:
    """'YYYYMM' 文字列を整数に変換。"""
    return int(str(ym))


def concat_monthly_csvs(
    directory: Union[str, Path],
    pattern: str = r'\d{6}',
    start_ym: Optional[str] = None,
    end_ym: Optional[str] = None,
    encoding: str = 'utf-8-sig',
    **kwargs
) -> pd.DataFrame:
    """
    ディレクトリ内の月次CSVファイルを結合する。

    Parameters
    ----------
    directory : ファイルが格納されたディレクトリ
    pattern   : ファイル名中の年月部分を抽出する正規表現（YYYYMM形式）
    start_ym  : 開始年月（'YYYYMM'）。None の場合は制限なし
    end_ym    : 終了年月（'YYYYMM'）。None の場合は制限なし
    encoding  : 文字コード

    Returns
    -------
    pd.DataFrame : 結合済みDataFrame
    """
    files = sorted(Path(directory).glob('*.csv'))
    dfs = []
    for f in files:
        match = re.search(pattern, f.name)
        if not match:
            continue
        ym = int(match.group())
        if start_ym and ym < _ym_to_int(start_ym):
            continue
        if end_ym and ym > _ym_to_int(end_ym):
            continue
        df = pd.read_csv(f, encoding=encoding, **kwargs)
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


# ---------------------------------------------------------------------------
# ディレクトリユーティリティ
# ---------------------------------------------------------------------------

def make_dirs(*paths: Union[str, Path]) -> None:
    """複数のディレクトリを一括作成する（存在していても問題なし）。"""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def list_files(
    directory: Union[str, Path],
    extension: str = '*',
    recursive: bool = False
) -> list[Path]:
    """ディレクトリ内のファイル一覧を返す。"""
    d = Path(directory)
    pattern = f'**/*.{extension}' if recursive else f'*.{extension}'
    return sorted(d.glob(pattern))
