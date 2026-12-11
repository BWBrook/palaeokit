"""Plots for data containers."""

import numpy as np

from ._base import axes


def series_line(result, ax=None):
    """Plot a transformed series in the units of its input axis."""
    fig, ax = axes(ax)
    ax.plot(result.positions, result.values)
    ax.set(xlabel=result.fields.get("unit") or "Position", ylabel=result.operation)
    return fig, ax


def heatmap(distance, ax=None, cmap="viridis", labels=True):
    """Heat map of a dissimilarity matrix."""
    fig, ax = axes(ax, figsize=(5.0, 4.4))
    image = ax.imshow(distance.values, cmap=cmap, interpolation="nearest")
    n = len(distance.samples)
    if labels and n <= 40:
        ax.set_xticks(np.arange(n), distance.samples, rotation=90, fontsize=7)
        ax.set_yticks(np.arange(n), distance.samples, fontsize=7)
    fig.colorbar(image, ax=ax, label=f"{distance.metric} dissimilarity", shrink=0.85)
    return fig, ax
