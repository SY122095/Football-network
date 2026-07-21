"""
可視化モジュール

主な機能:
    - matplotlibのセットアップ（YAMLから設定読み込み）
    - 分布・ヒストグラム
    - 相関行列ヒートマップ
    - 時系列グラフ
    - 散布図（予測vs実績含む）
    - 特徴量重要度グラフ
    - 図の保存
"""

import platform
from pathlib import Path
from typing import Optional, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import japanize_matplotlib  # noqa: F401
    _HAS_JAPANIZE = True
except ImportError:
    _HAS_JAPANIZE = False

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


# ---------------------------------------------------------------------------
# セットアップ
# ---------------------------------------------------------------------------

def setup_matplotlib(
    config_path: Optional[Union[str, Path]] = None,
    theme: Optional[str] = None,
    use_japanize: bool = True
) -> dict:
    """
    matplotlibをYAML設定に基づいて初期化する。

    Parameters
    ----------
    config_path  : visualize.yaml のパス。None の場合はデフォルト設定を使用
    theme        : 'notebook' | 'presentation' | 'paper'。Noneの場合はYAMLのデフォルト
    use_japanize : japanize_matplotlib を使うか否か（利用可能な場合のみ）

    Returns
    -------
    YAMLから読み込んだ設定辞書（なければ空dict）
    """
    cfg = {}
    if config_path and _HAS_YAML:
        with open(config_path, encoding='utf-8') as f:
            cfg = yaml.safe_load(f)

    # 日本語フォント
    if use_japanize and _HAS_JAPANIZE:
        pass  # japanize_matplotlibがimport時に自動適用
    else:
        _set_japanese_font(cfg)

    # matplotlib rcParams
    mpl_cfg = cfg.get('visualization', {}).get('matplotlib', {})
    _apply_mpl_config(mpl_cfg, cfg.get('theme', {}), theme or cfg.get('visualization', {}).get('theme', 'notebook'))

    # seaborn
    sns_cfg = cfg.get('visualization', {}).get('seaborn', {})
    sns.set_theme(style=sns_cfg.get('theme', 'whitegrid'))

    return cfg


def _set_japanese_font(cfg: dict) -> None:
    """日本語フォントをOSに合わせて設定する。"""
    font_map = cfg.get('visualization', {}).get('matplotlib', {}).get('font', {}).get('family', {})
    os_name = platform.system()
    font = font_map.get('windows' if os_name == 'Windows' else
                         'mac' if os_name == 'Darwin' else 'linux', 'sans-serif')
    matplotlib.rcParams['font.family'] = font


def _apply_mpl_config(mpl_cfg: dict, theme_cfg: dict, theme: str) -> None:
    """matplotlib rcParams を適用する。"""
    fig_cfg = mpl_cfg.get('figure', {})
    plt.rcParams['figure.figsize']   = fig_cfg.get('figsize', [12, 6])
    plt.rcParams['figure.dpi']       = fig_cfg.get('dpi', 150)
    plt.rcParams['figure.facecolor'] = fig_cfg.get('facecolor', 'white')
    plt.rcParams['axes.unicode_minus'] = mpl_cfg.get('axes', {}).get('unicode_minus', False)
    plt.rcParams['axes.grid']        = mpl_cfg.get('axes', {}).get('grid', True)
    plt.rcParams['grid.alpha']       = mpl_cfg.get('grid', {}).get('alpha', 0.3)
    plt.rcParams['grid.linestyle']   = mpl_cfg.get('grid', {}).get('linestyle', '--')
    plt.rcParams['lines.linewidth']  = mpl_cfg.get('lines', {}).get('linewidth', 2)
    plt.rcParams['legend.frameon']   = mpl_cfg.get('legend', {}).get('frameon', False)

    t_cfg = theme_cfg.get(theme, {})
    if t_cfg:
        plt.rcParams['axes.titlesize']  = t_cfg.get('title_size', 18)
        plt.rcParams['axes.labelsize']  = t_cfg.get('axis_size', 14)
        plt.rcParams['xtick.labelsize'] = t_cfg.get('tick_size', 10)
        plt.rcParams['ytick.labelsize'] = t_cfg.get('tick_size', 10)


# ---------------------------------------------------------------------------
# 分布
# ---------------------------------------------------------------------------

def plot_distribution(
    df: pd.DataFrame,
    col: str,
    bins: int = 30,
    title: Optional[str] = None,
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """ヒストグラム + KDEを描画する。"""
    if ax is None:
        _, ax = plt.subplots()
    sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
    ax.set_title(title or col)
    ax.set_xlabel(col)
    return ax


def plot_distributions(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    bins: int = 30,
    ncols: int = 3
) -> plt.Figure:
    """複数列の分布を一覧表示する。"""
    cols = cols or df.select_dtypes(include='number').columns.tolist()
    nrows = (len(cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()
    for i, col in enumerate(cols):
        plot_distribution(df, col, bins=bins, ax=axes[i])
    for j in range(len(cols), len(axes)):
        axes[j].set_visible(False)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 相関行列
# ---------------------------------------------------------------------------

def plot_correlation_matrix(
    df: pd.DataFrame,
    cols: Optional[list] = None,
    method: str = 'pearson',
    figsize: tuple = (12, 10),
    annot: bool = True
) -> plt.Figure:
    """相関行列のヒートマップを描画する。"""
    cols = cols or df.select_dtypes(include='number').columns.tolist()
    corr = df[cols].corr(method=method)
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr, annot=annot, fmt='.2f', cmap='RdBu_r',
        center=0, vmin=-1, vmax=1, ax=ax,
        annot_kws={'size': 8} if annot else {}
    )
    ax.set_title(f'相関行列（{method}）')
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 時系列
# ---------------------------------------------------------------------------

def plot_time_series(
    df: pd.DataFrame,
    date_col: str,
    value_cols: Union[str, list],
    group_col: Optional[str] = None,
    title: Optional[str] = None,
    figsize: tuple = (14, 5)
) -> plt.Figure:
    """
    時系列グラフを描画する。

    Parameters
    ----------
    value_cols: 描画する値の列名（1つまたは複数）
    group_col : グループ別に色分けする場合の列名
    """
    if isinstance(value_cols, str):
        value_cols = [value_cols]
    fig, ax = plt.subplots(figsize=figsize)
    if group_col:
        for name, gdf in df.groupby(group_col):
            gdf = gdf.sort_values(date_col)
            for col in value_cols:
                ax.plot(gdf[date_col], gdf[col], label=f'{name}_{col}')
    else:
        df = df.sort_values(date_col)
        for col in value_cols:
            ax.plot(df[date_col], df[col], label=col)
    ax.set_title(title or '時系列グラフ')
    ax.set_xlabel(date_col)
    ax.legend()
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 散布図
# ---------------------------------------------------------------------------

def plot_scatter(
    x: Union[pd.Series, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    hue: Optional[Union[pd.Series, np.ndarray]] = None,
    xlabel: str = 'X',
    ylabel: str = 'Y',
    title: str = '散布図',
    alpha: float = 0.6,
    figsize: tuple = (8, 6)
) -> plt.Figure:
    """散布図を描画する。"""
    fig, ax = plt.subplots(figsize=figsize)
    scatter_kw = dict(alpha=alpha, s=30)
    if hue is not None:
        for val in np.unique(hue):
            mask = hue == val
            ax.scatter(np.array(x)[mask], np.array(y)[mask], label=str(val), **scatter_kw)
        ax.legend()
    else:
        ax.scatter(x, y, **scatter_kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    title: str = '実績 vs 予測',
    label_col: Optional[pd.Series] = None,
    figsize: tuple = (7, 7)
) -> plt.Figure:
    """実績 vs 予測の散布図を描画する（45度線付き）。"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(y_true, y_pred, alpha=0.6, s=30)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], 'r--', lw=1.5, label='45°line')
    if label_col is not None:
        for xt, xp, lbl in zip(y_true, y_pred, label_col):
            ax.annotate(str(lbl), (xt, xp), fontsize=8, alpha=0.7)
    ax.set_xlabel('実績')
    ax.set_ylabel('予測')
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 特徴量重要度
# ---------------------------------------------------------------------------

def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    title: str = '特徴量重要度',
    figsize: Optional[tuple] = None
) -> plt.Figure:
    """
    特徴量重要度の横棒グラフを描画する。

    Parameters
    ----------
    importance_df: 'feature' と 'importance' 列を持つDataFrame
    """
    df = importance_df.head(top_n).iloc[::-1]
    figsize = figsize or (9, max(4, top_n * 0.35))
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(df['feature'], df['importance'])
    ax.set_title(title)
    ax.set_xlabel('Importance')
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 図の保存
# ---------------------------------------------------------------------------

def save_figure(
    fig: plt.Figure,
    save_dir: Union[str, Path],
    filename: str,
    dpi: int = 150,
    bbox_inches: str = 'tight'
) -> Path:
    """figureを指定ディレクトリに保存する。"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    print(f'Saved: {path}')
    return path
