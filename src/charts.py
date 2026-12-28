"""Matplotlib figure factory for EdumentorAI cohort and student charts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import UI_COLORS

RISK_ORDER: list[str] = ["On Track", "Moderate Support", "High Risk"]
RISK_COLOR_MAP: dict[str, str] = {
    "On Track": UI_COLORS["on_track"],
    "Moderate Support": UI_COLORS["moderate_support"],
    "High Risk": UI_COLORS["high_risk"],
}


def _create_figure(
    figsize: tuple[float, float] = (8.0, 4.4),
    dpi: int = 120,
) -> tuple[Figure, Axes]:
    """Create an isolated Figure and Axes without touching pyplot global state."""
    fig = Figure(figsize=figsize, dpi=dpi, facecolor=UI_COLORS["background"])
    ax = fig.add_subplot(111)
    ax.set_facecolor(UI_COLORS["background"])
    return fig, ax


def _style_axis(
    ax: Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    grid_axis: str = "y",
) -> None:
    """Apply clean minimalist styling, typography, and subtle gridlines."""
    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold",
        color=UI_COLORS["text_primary"],
        pad=24,
        loc="left",
    )
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=UI_COLORS["text_primary"], labelpad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=UI_COLORS["text_primary"], labelpad=8)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.tick_params(colors=UI_COLORS["text_muted"], labelsize=9)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color="#E2E8F0", alpha=0.9)
    ax.set_axisbelow(True)


def _empty_chart(title: str, message: str = "No matching records to display.") -> Figure:
    """Return a clean placeholder Figure when input data is empty."""
    fig, ax = _create_figure(figsize=(7.5, 4.0))
    _style_axis(ax, title=title)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=10,
        color=UI_COLORS["text_muted"],
    )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def plot_course_score_comparison(df: pd.DataFrame) -> Figure:
    """Plot course-wise mean Period 1, Period 2, and Final Score bar chart."""
    required = {"course", "period1_score", "period2_score", "final_score"}
    if df.empty or not required.issubset(df.columns):
        return _empty_chart("Course-Wise Average Assessment Scores")

    metrics = ["period1_score", "period2_score", "final_score"]
    metric_labels = ["Period 1", "Period 2", "Final Score"]
    grouped = df.groupby("course", sort=True)[metrics].mean()

    courses = list(grouped.index)
    x = np.arange(len(metric_labels))
    bar_width = 0.34 if len(courses) <= 2 else 0.7 / max(len(courses), 1)
    course_palette = [
        UI_COLORS["course_math"],
        UI_COLORS["course_por"],
        UI_COLORS["text_muted"],
    ]

    fig, ax = _create_figure(figsize=(8.0, 4.5))
    offset_start = -0.5 * (len(courses) - 1) * bar_width

    for idx, course_name in enumerate(courses):
        values = [float(grouped.loc[course_name, m]) for m in metrics]
        positions = x + offset_start + idx * bar_width
        bars = ax.bar(
            positions,
            values,
            width=bar_width * 0.92,
            label=f"{course_name} (n={int((df['course'] == course_name).sum())})",
            color=course_palette[idx % len(course_palette)],
            edgecolor="none",
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.2,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=UI_COLORS["text_primary"],
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 108)
    _style_axis(
        ax,
        title="Course-Wise Average Scores (0-100%)",
        xlabel="Assessment Stage",
        ylabel="Mean Score (%)",
    )
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
    )
    fig.tight_layout()
    return fig


def plot_course_risk_breakdown(df: pd.DataFrame) -> Figure:
    """Plot course-wise student counts grouped by academic risk tier."""
    if df.empty or not {"course", "risk_tier"}.issubset(df.columns):
        return _empty_chart("Course-Wise Academic Risk Distribution")

    counts = (
        df.groupby(["course", "risk_tier"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=RISK_ORDER, fill_value=0)
    )
    courses = list(counts.index)
    x = np.arange(len(courses))
    bar_width = 0.24

    fig, ax = _create_figure(figsize=(8.0, 4.5))
    offsets = [-bar_width, 0.0, bar_width]

    for idx, tier in enumerate(RISK_ORDER):
        values = counts[tier].to_numpy(dtype=int)
        bars = ax.bar(
            x + offsets[idx],
            values,
            width=bar_width * 0.9,
            label=tier,
            color=RISK_COLOR_MAP[tier],
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 4,
                str(int(val)),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=UI_COLORS["text_primary"],
            )

    max_count = int(counts.to_numpy().max()) if not counts.empty else 10
    ax.set_xticks(x)
    ax.set_xticklabels(courses)
    ax.set_xlim(-0.55, max(len(courses) - 0.45, 0.55))
    ax.set_ylim(0, max(max_count * 1.18, 10))
    _style_axis(
        ax,
        title="Course-Wise Student Count by Risk Tier",
        xlabel="Course",
        ylabel="Number of Students",
    )
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
    )
    fig.tight_layout()
    return fig


def plot_risk_tier_breakdown(df: pd.DataFrame) -> Figure:
    """Plot overall student counts and shares across academic risk tiers."""
    if df.empty or "risk_tier" not in df.columns:
        return _empty_chart("Overall Cohort Risk Tier Breakdown")

    counts = df["risk_tier"].value_counts().reindex(RISK_ORDER, fill_value=0)
    total = max(int(counts.sum()), 1)

    fig, ax = _create_figure(figsize=(7.5, 4.2))
    bars = ax.bar(
        RISK_ORDER,
        counts.to_numpy(dtype=int),
        color=[RISK_COLOR_MAP[t] for t in RISK_ORDER],
        width=0.52,
    )
    for bar, val in zip(bars, counts.to_numpy(dtype=int)):
        pct = 100.0 * val / total
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(total * 0.015, 2),
            f"{int(val)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            color=UI_COLORS["text_primary"],
        )

    ax.set_ylim(0, max(int(counts.max()) * 1.18, 10))
    _style_axis(
        ax,
        title="Overall Cohort Academic Risk Distribution",
        xlabel="Risk Tier",
        ylabel="Students",
    )
    fig.tight_layout()
    return fig
