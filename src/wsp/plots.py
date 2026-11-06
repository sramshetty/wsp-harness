"""Figures for the baseline notebook. Two series everywhere: ours (blue) vs the authors' (orange), the reference
palette's
slots 1-2 (validated with the dataviz validator: CVD dE 24.7, normal-vision dE 33.6, contrast >= 3:1 on the surface).
Text uses ink tokens, never the series colors; marks are thin; the grid is recessive; every 2-series chart has a
legend."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from typing import Any
from matplotlib.figure import Figure

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
OURS, THEIRS = "#2a78d6", "#eb6834"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
    }
)

_PANELS = [
    ("acc_strict", "Strict accuracy (boxed only)", 100, "%"),
    ("acc_lenient", "Lenient accuracy", 100, "%"),
    ("cut_share", "Cut at 8,192 tokens", 100, "%"),
    ("mean_tokens", "Mean tokens per answer", 1, ""),
]


def _legend(figure: Figure, handles: list[Any], **kw: Any) -> None:
    figure.legend(handles=handles, loc="upper right", frameon=False, ncol=2, labelcolor=INK2, **kw)


def plot_aggregates(table: pd.DataFrame) -> Figure:
    """One small panel per metric (never one shared axis: the scales differ): our estimate with its 95% interval and
    the authors' value."""
    figure, axes = plt.subplots(1, 4, figsize=(12, 2.4))
    for panel, (k, title, scale, unit) in zip(axes, _PANELS):
        row = table.loc[k]
        ours, lower, upper, theirs = (row[column] * scale for column in ("ours", "lo", "hi", "authors"))
        panel.hlines(0, lower, upper, color=OURS, lw=2)
        panel.plot(ours, 0, "o", color=OURS, ms=8, mec=SURFACE, mew=2)
        panel.plot(theirs, 0, "D", color=THEIRS, ms=8, mec=SURFACE, mew=2)
        panel.set_yticks([])
        panel.set_ylim(-1, 1)
        panel.grid(axis="y", visible=False)
        panel.set_title(title)
        lo_x, hi_x = min(lower, theirs), max(upper, theirs)
        padding = (hi_x - lo_x) * 0.35 or 1
        panel.set_xlim(lo_x - padding, hi_x + padding)
        panel.text(ours, 0.45, f"{ours:.2f}{unit}" if unit else f"{ours:,.0f}", ha="center", color=INK, fontsize=9)
        panel.text(
            theirs, -0.7, f"{theirs:.2f}{unit}" if unit else f"{theirs:,.0f}", ha="center", color=INK2, fontsize=9
        )
    _legend(
        figure,
        [
            Line2D([], [], marker="o", color=OURS, lw=2, label="ours (95% CI over problems)"),
            Line2D([], [], marker="D", color=THEIRS, lw=0, label="authors"),
        ],
    )
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    return figure


def plot_by_group(
    group_table: pd.DataFrame, group_key: str = "level", title: str = "Strict accuracy by MATH level"
) -> Figure:
    """Grouped bars (ours with its 95% interval vs the authors') per group.

    Args:
        group_table: output of `compare.by_group`.
        group_key: the grouping field.
        title: plot title.
    """
    figure, plot_axes = plt.subplots(figsize=(7, 3.4))
    positions = range(len(group_table))
    bar_width = 0.38
    plot_axes.bar(
        [position - bar_width / 2 for position in positions],
        group_table["ours"] * 100,
        bar_width - 0.04,
        color=OURS,
        yerr=[(group_table["ours"] - group_table["lo"]) * 100, (group_table["hi"] - group_table["ours"]) * 100],
        error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3},
    )
    plot_axes.bar(
        [position + bar_width / 2 for position in positions],
        group_table["authors"] * 100,
        bar_width - 0.04,
        color=THEIRS,
    )
    plot_axes.set_xticks(
        list(positions), [f"{i}\n(n={n_problems})" for i, n_problems in zip(group_table.index, group_table["problems"])]
    )
    plot_axes.set_xlabel(group_key)
    plot_axes.set_ylabel("accuracy (%)")
    plot_axes.grid(axis="x", visible=False)
    plot_axes.set_title(title)
    _legend(figure, [Patch(color=OURS, label="ours"), Patch(color=THEIRS, label="authors")])
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    return figure


def plot_lengths(df: pd.DataFrame, token_cap: int = 8192) -> Figure:
    """Distribution of answer lengths (ours). The authors' per-sample lengths were not saved, only their mean and
    cut share, so there is no second series here."""
    figure, plot_axes = plt.subplots(figsize=(7, 3.2))
    plot_axes.hist(df["n_tokens"], bins=48, range=(0, token_cap), color=OURS, edgecolor=SURFACE, linewidth=1)
    plot_axes.set_yscale("log")
    plot_axes.axvline(token_cap, color=INK2, lw=1, ls="--")
    plot_axes.set_xlabel("tokens per answer")
    plot_axes.set_ylabel("answers (log scale)")
    plot_axes.grid(axis="x", visible=False)
    plot_axes.set_title(
        f"Answer lengths: {df['cut'].mean() * 100:.1f}% cut at {token_cap:,} tokens, mean {df['n_tokens'].mean():,.0f}"
    )
    figure.tight_layout()
    return figure
