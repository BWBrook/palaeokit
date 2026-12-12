"""Box and strip plots for group comparisons (t_test, permutation_test, mann_whitney, kruskal_wallis, anova)."""

import numpy as np

from ._base import PALETTE, axes, tidy


def groups(result, ax=None, kind="box", ylabel="value", title=None):
    """Box plot (kind='box') or strip plot (kind='strip') of the compared samples, titled with the test and p-value."""
    fig, ax = axes(ax)
    names = list(result.groups.index)
    labels, values = result["values"]["group"], result["values"]["value"]
    samples = [values[labels == name] for name in names]
    positions = np.arange(1, len(samples) + 1)
    if kind == "box":
        ax.boxplot(samples, positions=positions, widths=0.5, showfliers=False,
                   medianprops={"color": PALETTE[1]}, boxprops={"color": "#444444"})
    rng = np.random.default_rng(0)
    spread = 0.12 if kind == "box" else 0.2
    for i, sample in enumerate(samples):
        ax.scatter(positions[i] + rng.uniform(-spread, spread, len(sample)), sample, s=14, color=PALETTE[0], alpha=0.7,
                   linewidths=0, zorder=3)
    ax.set_xticks(positions, [str(name) for name in names])
    tidy(ax, None, ylabel, title or f"{result.test}: p = {result.p_value:.3g}")
    return fig, ax


def histogram(result, ax=None):
    fig, ax = axes(ax)
    ax.hist(np.asarray(result["values"]), bins="auto", color=PALETTE[0])
    tidy(ax, "Value", "Frequency")
    return fig, ax


def qq(result, ax=None):
    from scipy.stats import probplot
    fig, ax = axes(ax)
    (q, y), (slope, intercept, _) = probplot(result["values"])
    ax.scatter(q, y, s=14, color=PALETTE[0])
    ax.plot(q, intercept + slope * q, color=PALETTE[1])
    tidy(ax, "Normal quantile", "Sample quantile")
    return fig, ax


def association(result, ax=None):
    fig, ax = axes(ax)
    table = result.coefficients
    im = ax.imshow(table.values.astype(float), aspect="auto", cmap="coolwarm")
    ax.set_xticks(np.arange(len(table.index)), table.index, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(table.index)), table.index)
    fig.colorbar(im, ax=ax, label=result.method)
    return fig, ax


def counts(result, ax=None):
    fig, ax = axes(ax)
    im = ax.imshow(result.counts, aspect="auto", cmap="Blues")
    fig.colorbar(im, ax=ax, label="Count")
    tidy(ax, "Column", "Row")
    return fig, ax


def adjusted(result, ax=None):
    fig, ax = axes(ax)
    t = result.adjusted_means
    ax.scatter(np.arange(len(t.index)), t["mean"], color=PALETTE[0])
    ax.set_xticks(np.arange(len(t.index)), t.index)
    tidy(ax, "Group", "Adjusted mean")
    return fig, ax


def fitted(result, ax=None):
    fig, ax = axes(ax)
    ax.scatter(result.fitted, result.observed, s=16, color=PALETTE[0])
    lower = min(np.min(result.fitted), np.min(result.observed))
    upper = max(np.max(result.fitted), np.max(result.observed))
    ax.plot([lower, upper], [lower, upper], color=PALETTE[1])
    tidy(ax, "Fitted", "Observed")
    return fig, ax


def curve(result, ax=None):
    fig, ax = axes(ax)
    ax.scatter(result.x, result.observed, color=PALETTE[0])
    order = np.argsort(result.x)
    ax.plot(result.x[order], result.fitted[order], color=PALETTE[1])
    tidy(ax, "Predictor", "Response")
    return fig, ax


def survival(result, ax=None):
    fig, ax = axes(ax)
    tab = result.curves
    for i, g in enumerate(result.groups):
        idx = tab["group"] == g
        t = np.r_[0, tab["time"][idx]]
        ax.step(t, np.r_[1, tab["survival"][idx]], where="post", label=g, color=PALETTE[i % len(PALETTE)])
        ax.fill_between(t, np.r_[1, tab["lower"][idx]], np.r_[1, tab["upper"][idx]], step="post",
                        color=PALETTE[i % len(PALETTE)], alpha=.12)
    if len(result.groups) > 1:
        ax.legend()
    tidy(ax, "Time", "Survival probability")
    return fig, ax


def mixture(result, ax=None):
    from scipy import stats
    fig, ax = axes(ax)
    values = np.asarray(result["values"])
    family = result.family
    if family == "poisson":
        locations, counts = np.unique(values, return_counts=True)
        size = min(512, int(values.max() - values.min()) + 1)
        grid = np.unique(np.rint(np.linspace(values.min(), values.max(), size)))
        ax.bar(locations, counts / len(values), width=.8, color="0.85")
    else:
        ax.hist(values, bins="auto", density=True, color="0.85")
        grid = np.linspace(values.min(), values.max(), 256)
    combined = np.zeros_like(grid, dtype=float)
    for i, (weight, loc) in enumerate(zip(result.weights, result.locations)):
        if family == "normal":
            density = stats.norm.pdf(grid, loc, result.scales[i])
        elif family == "lognormal":
            density = stats.lognorm.pdf(grid, result.scales[i], scale=np.exp(loc))
        elif family == "exponential":
            density = stats.expon.pdf(grid, scale=loc)
        else:
            density = stats.poisson.pmf(grid, loc)
        combined += weight * density
        ax.plot(grid, weight * density, ls="--", color=PALETTE[(i + 1) % len(PALETTE)])
    ax.plot(grid, combined, color=PALETTE[0])
    tidy(ax, "Value", "Probability" if family == "poisson" else "Density")
    return fig, ax
