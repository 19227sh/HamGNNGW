"""Shared Matplotlib style for paper figures.

Use this module from plotting scripts so that figure dimensions, fonts, line
widths, and legend sizes can be changed in one place.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt


PAPER_STYLE: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.0,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.1,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_paper_style(**overrides: Any) -> None:
    """Apply the common style, with optional per-figure overrides."""

    style = dict(PAPER_STYLE)
    style.update(overrides)
    plt.rcParams.update(style)


def single_column_size(aspect: float = 0.72) -> tuple[float, float]:
    """Return a default single-column size in inches."""

    width = 3.35
    return width, width * aspect


def double_column_size(aspect: float = 0.56) -> tuple[float, float]:
    """Return a default double-column size in inches."""

    width = 6.9
    return width, width * aspect
