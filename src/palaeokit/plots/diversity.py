"""Plots for diversity results: rarefaction, accumulation and SQS curves, Hill profiles, beta-diversity heat maps."""

import math

import numpy as np

from ._base import PALETTE, axes, tidy


def _by_sample(table, x, y, spread=None):
    groups = {}
    for i, sample in enumerate(table.index):
        groups.setdefault(sample, []).append(i)
    for sample, rows in groups.items():
        rows = np.asarray(rows)
        order = np.argsort(np.asarray(table[x], dtype=float)[rows])
        rows = rows[order]
        yield (sample, np.asarray(table[x], dtype=float)[rows], np.asarray(table[y], dtype=float)[rows],
               None if spread is None else np.asarray(table[spread], dtype=float)[rows])


def _curves(ax, table, x, y, spread, band, max_labels=12):
    groups = list(_by_sample(table, x, y, spread))
    for k, (sample, xs, ys, sd) in enumerate(groups):
        colour = PALETTE[k % len(PALETTE)]
        ax.plot(xs, ys, color=colour, lw=1.4, marker="o" if len(xs) <= 3 else None, ms=3,
                label=sample if len(groups) <= max_labels else None)
        if band and sd is not None and np.isfinite(sd).any():
            ax.fill_between(xs, ys - sd, ys + sd, color=colour, alpha=0.15, lw=0)
    if 1 < len(groups) <= max_labels:
        ax.legend(frameon=False, fontsize=7)


def rarefaction(result, ax=None, band=True):
    """Plot rarefied richness or the selected Hill diversity by subsample size."""
    fig, ax = axes(ax)
    if "q" in result and result.q in (1, 2):
        _curves(ax, result.estimates, "size", "hill", None, False)
        tidy(ax, "Specimens drawn (m)", f"Effective number of taxa (q = {result.q})", "Hill diversity rarefaction")
    else:
        _curves(ax, result.estimates, "size", "expected_richness", "conditional_sd", band)
        tidy(ax, "Specimens drawn (m)", "Expected richness E[S_m]", "Individual rarefaction (band: +/- 1 conditional SD)")
    return fig, ax


def accumulation(result, ax=None, band=True):
    """Expected richness against number of samples, with a +/- 1 SD band."""
    fig, ax = axes(ax)
    sites, richness, sd = (np.asarray(result[name], dtype=float) for name in ("sites", "richness", "sd"))
    ax.plot(sites, richness, color=PALETTE[0], lw=1.4, marker="o", ms=3)
    if band and np.isfinite(sd).any():
        ax.fill_between(sites, richness - sd, richness + sd, color=PALETTE[0], alpha=0.15, lw=0)
    tidy(ax, "Samples (k)", "Richness", f"Species accumulation ({result.method})")
    return fig, ax


def sqs(result, ax=None, band=True):
    """SQS richness against quorum for each sample (band: +/- 1 SD over trials); one quorum plots points."""
    fig, ax = axes(ax)
    curve = result.curve
    if len(set(np.asarray(curve["quorum"]).tolist())) == 1:
        x = np.arange(len(curve))
        ax.errorbar(x, curve["richness"], yerr=curve["sd"], fmt="o", color=PALETTE[0], capsize=2, ms=4)
        ax.set_xticks(x, curve.index, rotation=90 if len(x) > 8 else 0, fontsize=7)
        tidy(ax, None, "Subsampled richness", f"SQS at quorum {float(curve['quorum'][0]):g} (+/- 1 SD)")
        return fig, ax
    _curves(ax, curve, "quorum", "richness", "sd", band)
    tidy(ax, "Quorum (target coverage)", "Subsampled richness", f"SQS curves ({result.approximation})")
    return fig, ax


def hill_profile(result, ax=None):
    """Hill numbers against order q for each sample; an infinite order is drawn at the right edge."""
    fig, ax = axes(ax)
    q = np.asarray(result.q, dtype=float)
    finite = np.isfinite(q)
    shown = q.copy()
    if not finite.all():
        shown[~finite] = (q[finite].max() if finite.any() else 0) + 1
    order = np.argsort(shown)
    matrix = result.profile.values
    samples = result.profile.index
    for k, sample in enumerate(samples):
        ax.plot(shown[order], matrix[k, order], color=PALETTE[k % len(PALETTE)], lw=1.4, marker="o", ms=3,
                label=sample if len(samples) <= 12 else None)
    ax.set_xticks(shown[order], ["inf" if math.isinf(v) else f"{v:g}" for v in q[order]])
    if 1 < len(samples) <= 12:
        ax.legend(frameon=False, fontsize=7)
    tidy(ax, "Order q", "Effective number of taxa", "Hill diversity profile")
    return fig, ax


def beta(result, ax=None, cmap="viridis", labels=True):
    """Heat map of the pairwise beta-diversity matrix."""
    from .data import heatmap
    if "value" in result.fields:
        fig, ax = axes(ax)
        ax.bar([result.index],[result.value])
        tidy(ax,ylabel="Gradient beta diversity")
        return fig, ax
    fig, ax = heatmap(result.pairwise, ax=ax, cmap=cmap, labels=labels)
    ax.set_title(f"{result.index} (global Whittaker {result.global_whittaker:.3g})", loc="left", fontsize=10)
    return fig, ax


def she(result, ax=None):
    fig, ax = axes(ax)
    t = result.table
    for field, label in (("ln_s","ln S"),("shannon","H"),("ln_e","ln E")):
        ax.plot(np.arange(1,len(t)+1),t[field],label=label)
    ax.legend()
    tidy(ax,"Accumulated samples","Diversity")
    return fig, ax


def distinctness(result, ax=None):
    fig, ax = axes(ax)
    t = result.table
    ax.scatter(t["richness"],t["delta_plus"])
    if "delta_plus_lower" in t.columns:
        ax.vlines(t["richness"],t["delta_plus_lower"],t["delta_plus_upper"])
    tidy(ax,"Observed richness","Average taxonomic distinctness")
    return fig, ax


def sad(result, ax=None):
    fig, ax = axes(ax)
    t = result.table
    x = np.arange(1,len(t)+1)
    ax.scatter(x,t["observed"],label="Observed")
    ax.plot(x,t["expected"],label=result.model)
    ax.legend()
    tidy(ax,t.index_name,"Abundance" if t.index_name=="rank" else "Species")
    return fig, ax
