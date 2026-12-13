"""Paper-style figures (LaTeX text rendering with Computer Modern).

The figures need a working LaTeX installation because ``text.usetex`` is on.
Every plot function resets the seaborn theme before applying its own rc
settings, saves the figure as a transparent 300 dpi PDF when ``filename`` is
given, and returns the :class:`~matplotlib.figure.Figure`.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .movielens import positive_rate_by_arm

PAPER_RC_BASE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
}
"""LaTeX font settings shared by all figures."""

PAPER_RC_SIZES = {
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
}
"""Tick and legend sizes; not applied to the beta_t figure."""

Results = dict[str, Sequence[NDArray[np.float64]]]


def init_style() -> None:
    """Set the base style once, before the first figure is drawn."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (10, 6)


def _apply_paper_style(with_sizes: bool = True) -> None:
    sns.set_theme(style="ticks")
    plt.rcParams.update(PAPER_RC_BASE)
    if with_sizes:
        plt.rcParams.update(PAPER_RC_SIZES)


def _plot_mean_std(ax: Axes, results: Results, colors: Sequence) -> None:
    """Plot the mean over runs with a +-1 std band (np.std, ddof=0).

    Runs of different length (offline replay) are truncated to the shortest.
    """
    for (name, data), color in zip(results.items(), colors):
        min_len = min([len(run) for run in data])
        truncated_data = np.array([run[:min_len] for run in data])

        mean = np.mean(truncated_data, axis=0)
        std = np.std(truncated_data, axis=0)

        ax.plot(mean, label=name, linewidth=2.5, color=color)
        ax.fill_between(range(min_len), mean - std, mean + std, alpha=0.15, color=color, linewidth=0)


def _save_and_show(filename: str | None, show: bool) -> None:
    if filename:
        plt.savefig(filename, bbox_inches='tight', transparent=True, dpi=300)
    if show:
        plt.show()


def plot_results(
    results: Results,
    title: str,
    ylabel: str,
    filename: str | None = None,
    xlabel: str = r"$t$",
    ylim: tuple[float, float] | None = None,
    show: bool = True,
) -> Figure:
    """Mean +- std curves of all algorithms in one panel."""
    _apply_paper_style()

    fig = plt.figure(figsize=(10, 6))

    colors = sns.color_palette("colorblind", n_colors=len(results))
    _plot_mean_std(plt.gca(), results, colors)

    if ylim is not None:
        plt.ylim(*ylim)

    plt.title(title, fontsize=19, pad=15)
    plt.xlabel(xlabel, fontsize=18, labelpad=10)
    plt.ylabel(ylabel, fontsize=18, labelpad=10)

    plt.xticks(fontsize=15)
    plt.yticks(fontsize=15)

    plt.grid(axis='y', linestyle='--', alpha=0.6)

    sns.despine()

    plt.legend(loc='best', fontsize=15, frameon=False)

    plt.tight_layout()
    _save_and_show(filename, show)
    return fig


def plot_combined_results(
    results_left: Results,
    results_right: Results,
    title_left: str,
    title_right: str,
    ylabel: str,
    filename: str | None = None,
    xlabel: str = r"$t$",
    ylim: tuple[float, float] | None = None,
    show: bool = True,
) -> Figure:
    """Two panels side by side with a shared y-range ``ylim``."""
    _apply_paper_style()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = sns.color_palette("colorblind", n_colors=max(len(results_left), len(results_right)))

    for ax, results, title in ((axes[0], results_left, title_left), (axes[1], results_right, title_right)):
        _plot_mean_std(ax, results, colors)

        ax.set_title(title, fontsize=19, pad=15)
        ax.set_xlabel(xlabel, fontsize=18, labelpad=10)
        ax.set_ylabel(ylabel, fontsize=18, labelpad=10)
        ax.tick_params(axis='both', labelsize=15)

        if ylim:
            ax.set_ylim(ylim)

        ax.grid(axis='y', linestyle='--', alpha=0.6)
        ax.legend(loc='best', fontsize=15, frameon=False)

    sns.despine(fig=fig)
    plt.tight_layout()
    _save_and_show(filename, show)
    return fig


def plot_movie_baselines(df: pd.DataFrame, filename: str | None = None, show: bool = True) -> Figure:
    """Share of ratings >= 4 per arm (movie), sorted, with the global mean."""
    movie_stats = positive_rate_by_arm(df).sort_values(by='mean', ascending=False)

    _apply_paper_style()

    fig, ax = plt.subplots(figsize=(12, 5))

    primary_color = sns.color_palette("colorblind")[0]
    mean_color = sns.color_palette("colorblind")[3]

    bars = ax.bar(range(len(movie_stats)), movie_stats['mean'], alpha=0.85, color=primary_color, linewidth=0)

    ax.set_xlabel(r'Movies sorted by global rating', fontsize=18, labelpad=10)
    ax.set_ylabel(r'Share with Rating $\ge 4$', fontsize=18, labelpad=10)

    ax.set_xticks(range(len(movie_stats)))
    ax.set_xticklabels([f"{i+1}" for i in range(len(movie_stats))], fontsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_ylim(0, 1.05)

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.015, f'{yval:.2f}',
                ha='center', va='bottom', fontsize=10)

    global_mean = df['Reward'].mean()
    ax.axhline(global_mean, color=mean_color, linestyle='--', linewidth=2, label=f'Global Mean ({global_mean:.2f})')

    ax.grid(axis='y', linestyle='--', alpha=0.6)

    sns.despine()
    ax.legend(loc='upper right', fontsize=15, frameon=False)
    plt.tight_layout()

    _save_and_show(filename, show)
    return fig


def plot_beta_t(beta_t: NDArray[np.float64], filename: str | None = None, show: bool = True) -> Figure:
    """LinUCB's theoretical confidence radius ``beta_t`` over the rounds."""
    _apply_paper_style(with_sizes=False)

    t_values = np.arange(1, len(beta_t) + 1)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(t_values, beta_t, color=sns.color_palette("colorblind")[0], linewidth=2.5)
    plt.title(r"Theoretical Confidence Parameter $\beta_t$", fontsize=16, pad=15)
    plt.xlabel(r"$t$", fontsize=15, labelpad=10)
    plt.ylabel(r"$\beta_t$", fontsize=15, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    sns.despine()
    plt.tight_layout()
    _save_and_show(filename, show)
    return fig
