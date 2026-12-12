"""Plots for multivariate tests: permutation null distributions, PERMDISP distances, SIMPER contributions."""

import numpy as np

from ._base import PALETTE, axes, tidy

LABELS = {"permanova": "pseudo-F", "anosim": "ANOSIM R", "mantel": "Mantel r", "partial_mantel": "partial Mantel r",
          "permdisp": "PERMDISP F"}


def null_distribution(result, ax=None, bins=40):
    """Histogram of the permuted statistics with the observed value marked."""
    fig, ax = axes(ax)
    permuted = np.asarray(result.permuted, dtype=float)
    finite = permuted[np.isfinite(permuted)]
    ax.hist(finite, bins=bins, color="#9aa5b1", edgecolor="white", linewidth=0.4)
    ax.axvline(result.statistic, color=PALETTE[1], linewidth=1.6, label=f"observed {result.statistic:.4g}")
    infinite = int(np.isinf(permuted).sum())
    note = f", {infinite} infinite" if infinite else ""
    kind = "all allocations" if result.exact else f"{len(permuted)} permutations"
    ax.legend(frameon=False, fontsize=8, title=f"p = {result.p_value:.4g} ({kind}{note})", title_fontsize=8)
    return fig, tidy(ax, LABELS.get(result.operation, "statistic"), "count", result.operation)


def distances_by_group(result, ax=None):
    """Box plot of each sample's distance to its group centre (PERMDISP)."""
    fig, ax = axes(ax)
    table = result.distances
    order = list(result.group_means.index)
    data = [table["distance"][np.asarray(table["group"], dtype=object) == label] for label in order]
    ax.boxplot(data, widths=0.5, medianprops={"color": PALETTE[1]})
    ax.set_xticks(np.arange(1, len(order) + 1), order)
    for i, values in enumerate(data):
        ax.scatter(np.full(len(values), i + 1.0), values, s=12, color=PALETTE[0], zorder=3)
    return fig, tidy(ax, "group", f"distance to group {result.centre}", "permdisp")


def contributions(result, ax=None, pair=None, top=10):
    """Horizontal bars of the largest average SIMPER contributions for one pair of groups."""
    fig, ax = axes(ax)
    pair = pair if pair is not None else next(iter(result.contributions))
    table = result.contributions[pair]
    count = min(top, len(table))
    names = list(table.index[:count])[::-1]
    ax.barh(names, np.asarray(table["average"][:count])[::-1], color=PALETTE[0])
    return fig, tidy(ax, "average contribution to Bray-Curtis dissimilarity", None, f"simper {pair}")


def factor_effects(result, ax=None):
    fig, ax = axes(ax)
    tbl = result.table
    ax.bar(tbl.index, tbl["statistic"], color=PALETTE[0])
    tidy(ax, "Factor", "Pseudo-F" if result.operation=="two_way_permanova" else "Rank statistic")
    return fig, ax


def manova_plot(result, ax=None):
    fig, ax = axes(ax)
    pairs = result.pairwise
    names = [f"{a} / {b}" for a,b in zip(pairs["group_a"],pairs["group_b"])]
    ax.barh(names,pairs["mahalanobis_squared"],color=PALETTE[0])
    tidy(ax, "Squared Mahalanobis distance", "Group contrast")
    return fig, ax


def normality_qq(result, ax=None):
    from scipy.stats import chi2
    fig, ax = axes(ax)
    observed = np.sort(result.mahalanobis_squared)
    expected = chi2.ppf((np.arange(result.n)+.5)/result.n,result.p)
    ax.scatter(expected,observed,color=PALETTE[0],s=16)
    lim = max(expected[-1],observed[-1])
    ax.plot([0,lim],[0,lim],linewidth=1,color="0.5")
    tidy(ax, "Chi-square quantiles", "Squared Mahalanobis distance")
    return fig, ax


def network_plot(result, ax=None):
    fig, ax = axes(ax)
    theta = np.arange(result.node_count)*2*np.pi/result.node_count
    xy = np.column_stack([np.cos(theta),np.sin(theta)])
    source,target = np.nonzero(np.triu(result.adjacency,1))
    for a,b in zip(source,target):
        ax.plot(*xy[[a,b]].T,color="0.7",linewidth=1,zorder=1)
    ax.scatter(*xy.T,color=PALETTE[0],zorder=2)
    if result.node_count<=30:
        for name,point in zip(result.nodes.index,xy):
            ax.annotate(str(name),point,xytext=(3,3),textcoords="offset points",fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def mean_difference(result, ax=None):
    fig, ax = axes(ax)
    ax.barh(result.variables, result.mean_difference, color=PALETTE[0])
    ax.axvline(0, color="0.5", linewidth=1)
    tidy(ax, "Mean difference from null", "Variable")
    return fig, ax


def covariance_determinants(result, ax=None):
    fig, ax = axes(ax)
    tbl = result.log_determinants
    ax.bar(tbl.index, tbl["logdet"], color=PALETTE[0])
    ax.axhline(result.pooled_logdet, color="0.5", linewidth=1)
    tidy(ax, "Group", "Log covariance determinant")
    return fig, ax
