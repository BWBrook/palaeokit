"""Plots for stratigraphy, ranges and time series: the stratigraphic (pollen-style) diagram with its CONISS
dendrogram, range charts, periodograms, correlograms and smoothers."""

import numpy as np

from .._errors import PalaeoError
from ._base import PALETTE, axes, tidy


def _axis_label(name, unit):
    return name if unit is None else f"{name} ({unit})"


def dendrogram_segments(result):
    """Line segments [(x0, y0, x1, y1), ...] of the CONISS dendrogram: x = cumulative dispersion, y = position."""
    positions = np.asarray(result.positions, dtype=float)
    nodes = {(i, i): (positions[i], 0.0) for i in range(len(positions))}
    segments = []
    merges = result.merges
    for b, left_size, right_size, height in zip(merges["boundary"], merges["left_size"], merges["right_size"], merges["cumulative"]):
        left, right = (int(b) - int(left_size), int(b) - 1), (int(b), int(b) + int(right_size) - 1)
        (yl, hl), (yr, hr) = nodes.pop(left), nodes.pop(right)
        segments += [(hl, yl, height, yl), (hr, yr, height, yr), (height, yl, height, yr)]
        nodes[(left[0], right[1])] = ((yl + yr) / 2, float(height))
    return segments


def diagram(result, ax=None, *, min_percent: float = 0.0, zones: int | None = None, style: str = "silhouette",
            dendrogram: bool = True, invert: bool = True, figsize=None):
    """Stratigraphic (pollen-style) diagram of a CONISS result: one panel per taxon, zones, dendrogram.

    Each taxon is drawn as a filled silhouette (or horizontal bars) of its percentage against
    position, with panel widths proportional to the taxon's maximum so all panels share one
    percentage scale. Taxa whose maximum is below `min_percent` are left out. Zone boundaries
    (`zones`, default the broken-stick selection) are drawn across every panel midway between the
    adjacent samples, and the CONISS dendrogram (height = cumulative dispersion) is the right-hand
    panel. Larger positions are at the bottom unless `invert=False`. Supply one axis per retained taxon
    and one more for the dendrogram, or omit `ax` to size the panels by taxon maxima. Returns (fig, axes).
    """
    import matplotlib.pyplot as plt
    if style not in ("silhouette", "bars"):
        raise PalaeoError("invalid_option", "style must be 'silhouette' or 'bars'")
    percent = 100 * np.asarray(result.proportions.values, dtype=float)
    peaks = percent.max(axis=0)
    keep = np.flatnonzero(peaks >= min_percent)
    if not len(keep):
        raise PalaeoError("no_taxa", f"No taxon reaches {min_percent}%", hint="Lower min_percent.")
    k = result.selected_zones if zones is None else int(zones)
    if not 1 <= k <= result.n:
        raise PalaeoError("invalid_option", f"zones must be from 1 to {result.n}")
    y = np.asarray(result.positions, dtype=float)
    widths = [max(peaks[j], 5.0) for j in keep] + ([0.28 * sum(max(peaks[j], 5.0) for j in keep) + 10] if dendrogram else [])
    panels = len(widths)
    figsize = figsize or (min(2.0 + 0.32 * panels + 0.012 * sum(widths), 18), 6.0)
    if ax is None:
        fig, created = plt.subplots(1, panels, sharey=True, figsize=figsize,
                                    gridspec_kw={"width_ratios": widths, "wspace": 0.08}, squeeze=False)
        panel_axes = list(created[0])
    else:
        from matplotlib.axes import Axes
        panel_axes = list(np.asarray(ax, dtype=object).ravel())
        if (len(panel_axes) != panels or not all(isinstance(a, Axes) for a in panel_axes)
                or len(set(panel_axes)) != panels or len({a.figure for a in panel_axes}) != 1):
            raise PalaeoError("invalid_axes", f"Supply {panels} distinct axes in one figure for this diagram")
        fig = panel_axes[0].figure
    boundaries = result.boundaries
    cuts = [(left + right) / 2 for left, right, rank in zip(boundaries["left_position"], boundaries["right_position"],
                                                           boundaries["split_rank"]) if rank <= k - 1]
    step = np.min(np.abs(np.diff(y))) if len(y) > 1 else 1.0
    for panel, j in zip(panel_axes, keep):
        values = percent[:, j]
        colour = PALETTE[0]
        if style == "silhouette":
            order = np.argsort(y)
            panel.fill_betweenx(y[order], 0, values[order], color=colour, alpha=0.85, linewidth=0.4)
        else:
            panel.barh(y, values, height=0.6 * step, color=colour, linewidth=0)
        limit = max(peaks[j], 5.0)
        panel.set_xlim(0, limit)
        spacing = 20 if limit >= 40 else 10
        ticks = np.arange(0, limit + 1e-9, spacing)
        panel.set_xticks(ticks, ["" if tick == 0 else f"{tick:g}" for tick in ticks])
        panel.tick_params(axis="x", labelsize=7, direction="out", length=2)
        panel.set_title(str(result.taxa[j]), rotation=60, ha="left", va="bottom", fontsize=8, loc="left")
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
    if dendrogram:
        tree = panel_axes[-1]
        for x0, y0, x1, y1 in dendrogram_segments(result):
            tree.plot([x0, x1], [y0, y1], color="#333333", linewidth=0.8)
        tree.set_xlim(0, max(result.total_dispersion, np.finfo(float).tiny) * 1.05)
        tree.set_xlabel("Total sum of squares", fontsize=8)
        tree.set_title("CONISS", loc="left", fontsize=8)
        tree.tick_params(axis="x", labelsize=7)
        tree.xaxis.set_major_formatter(lambda value, _: "" if value == 0 else f"{value:g}")
        for side in ("top", "right"):
            tree.spines[side].set_visible(False)
    for panel in panel_axes:
        panel.set_ylim(*sorted([y.min() - step / 2, y.max() + step / 2], reverse=invert))
        for cut in cuts:
            panel.axhline(cut, color="#d1495b", linewidth=0.8, linestyle="--")
    panel_axes[0].set_ylabel(_axis_label(result.position_name, result.position_unit))
    if ax is None:
        fig.text(0.5, 0.01, "%", ha="center", fontsize=8)
    else:
        panel_axes[(len(keep) - 1) // 2].set_xlabel("%", fontsize=8)
    return fig, panel_axes


def range_chart(result, ax=None, *, sort: bool = True):
    """Range chart of a ranges() result: a line from first to last appearance per taxon, dots at occurrences.

    Taxa are ordered by first appearance (oldest left) when `sort` is true; older levels are at the
    bottom. Returns (fig, ax)."""
    fig, ax = axes(ax, figsize=(max(4.0, 0.3 * result.n_taxa + 2), 4.6))
    table = result.ranges
    taxa = list(table.index)
    order = list(range(len(taxa)))
    if sort:
        key = -table["first_appearance"] if result.older == "larger" else table["first_appearance"]
        order = list(np.lexsort((table["last_appearance"], key)))
    positions = np.asarray(result.positions, dtype=float)
    columns = {taxon: i for i, taxon in enumerate(result.taxa)}
    for x, i in enumerate(order):
        taxon = taxa[i]
        ax.plot([x, x], [table["first_appearance"][i], table["last_appearance"][i]], color=PALETTE[0], linewidth=2.2,
                solid_capstyle="butt")
        present = positions[np.asarray(result.presence)[:, columns[taxon]]]
        ax.plot(np.full(len(present), x), present, "o", color="#222222", markersize=3)
    ax.set_xticks(range(len(order)), [taxa[i] for i in order], rotation=70, fontsize=7)
    if result.older == "larger":
        ax.invert_yaxis()
    return fig, tidy(ax, ylabel=_axis_label(result.position_name, result.position_unit), title="Observed ranges")


def periodogram(result, ax=None, *, period_axis: bool = False):
    """Lomb-Scargle power against frequency (or period), with the significance level and the peak marked."""
    fig, ax = axes(ax, figsize=(6.0, 3.8))
    x = result.period if period_axis else result.frequency
    ax.plot(x, result.power, color=PALETTE[0], linewidth=1.1)
    if result.significance_level is not None:
        ax.axhline(result.significance_level, color=PALETTE[1], linestyle="--", linewidth=0.9,
                   label=f"false-alarm p = {result.alpha:g}")
        ax.legend(frameon=False, fontsize=8)
    peak = result.peak_period if period_axis else result.peak_frequency
    ax.plot([peak], [result.peak_power], "v", color=PALETTE[1], markersize=6)
    ax.annotate(f"period {result.peak_period:.4g}", (peak, result.peak_power), textcoords="offset points", xytext=(5, 4),
                fontsize=8)
    if period_axis:
        ax.set_xscale("log")
    return fig, tidy(ax, xlabel=f"period ({result.period_unit})" if period_axis else f"frequency ({result.frequency_unit})",
                     ylabel=f"power ({result.normalisation})", title="Lomb-Scargle periodogram")


def correlogram(result, ax=None):
    """Autocorrelation or cross-correlation against lag, with the white-noise band."""
    fig, ax = axes(ax, figsize=(5.6, 3.6))
    values = result.acf if result.operation == "acf" else result.ccf
    lags = np.asarray(result.lags)
    ax.vlines(lags, 0, values, color=PALETTE[0], linewidth=1.6)
    ax.axhline(0, color="#333333", linewidth=0.6)
    for sign in (1, -1):
        ax.axhline(sign * result.band, color=PALETTE[1], linestyle="--", linewidth=0.8)
    label = "autocorrelation" if result.operation == "acf" else "cross-correlation"
    return fig, tidy(ax, xlabel="lag (samples)", ylabel=label, title=f"{label}; band {100 * result.confidence:g}% white noise")


def smoother(result, ax=None):
    """Data points with the LOESS or running smoother drawn through them."""
    fig, ax = axes(ax, figsize=(6.0, 3.8))
    t, y, smooth = (np.asarray(result[name], dtype=float) for name in ("t", "y", "smooth"))
    order = np.argsort(t)
    ax.plot(t, y, "o", color="#777777", markersize=3.2, label="data")
    if result.operation == "loess":
        label = f"LOESS span {result.span:g}, degree {result.degree}"
    else:
        label = f"running {result.statistic}, window {result.window}"
    ax.plot(t[order], smooth[order], color=PALETTE[0], linewidth=1.8, label=label)
    ax.legend(frameon=False, fontsize=8)
    return fig, tidy(ax, xlabel=_axis_label(result.position_name, result.position_unit), ylabel="value")


def spectral(result, ax=None):
    fig, ax = axes(ax)
    ax.plot(result.frequency,result.power,label="Spectrum")
    ax.plot(result.frequency,result.ar1,label="AR(1)")
    ax.plot(result.frequency,result.critical,linestyle="--",label="Significance level")
    ax.legend()
    tidy(ax,"Frequency","Power density")
    return fig, ax


def scalogram(result, ax=None):
    fig, ax = axes(ax)
    cwt = result.method=="cwt"
    y = result.period if cwt else result.frequency
    image = ax.pcolormesh(result.time,y,result.power,shading="auto")
    fig.colorbar(image,ax=ax,label="Power")
    if cwt:
        ax.plot(result.time,np.clip(result.coi,min(y),max(y)),color="white",linestyle="--")
        ax.set_yscale("log")
    tidy(ax,"Position","Period" if cwt else "Frequency")
    return fig, ax


def transitions(result, ax=None):
    fig, ax = axes(ax)
    image = ax.imshow(result.probabilities,vmin=0,vmax=1)
    ax.set_xticks(range(len(result.states)),result.states)
    ax.set_yticks(range(len(result.states)),result.states)
    fig.colorbar(image,ax=ax,label="Transition probability")
    tidy(ax,"Next state","Current state")
    return fig, ax


def association_chart(result, ax=None, *, view="ranges", figsize=(7, 4.5)):
    """Show stratigraphic ranges or observed section support, oldest at bottom."""
    fig, ax = axes(ax, figsize=figsize)
    if view == "ranges":
        table = result.ranges
        for i, (lo, hi) in enumerate(zip(table["first"], table["last"])):
            if lo is not None:
                ax.plot([i, i], [lo, hi], "o-", ms=4, lw=2.5, color=PALETTE[0])
        ax.set_xticks(range(len(table)), table.index, rotation=65, ha="right")
        tidy(ax, "Taxon", "Unitary association" if result.operation == "unitary_associations" else "Composite rank")
    elif view == "correlation":
        if result.operation == "unitary_associations":
            table = result.reproducibility
            ax.imshow(table.values, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=2,
                      extent=(0.5, len(table.names)+.5, .5, len(table)+.5), interpolation="nearest")
            ax.set_xticks(range(1, len(table.names)+1), table.names, rotation=60)
            tidy(ax, "Section", "Unitary association", "Dark = unique, pale = possible")
        else:
            table = result.placements
            for j, name in enumerate(table.names):
                y = np.asarray(table[name], dtype=float)
                use = np.isfinite(y)
                ax.plot(1 + np.flatnonzero(use), y[use], ".-", label=name, color=PALETTE[j % len(PALETTE)])
            ax.legend(frameon=False, fontsize=8)
            tidy(ax, "Composite rank", "Adjusted local height")
    else:
        raise PalaeoError("invalid_option", "Choose ranges or correlation")
    return fig, ax


def break_posterior(result, ax=None, *, view="signal", channel=0, figsize=(7, 4)):
    """Posterior latent signal for one channel, gap probabilities or count distribution."""
    fig, ax = axes(ax, figsize=figsize)
    t = result.positions
    if view == "signal":
        if type(channel) is not int or not 0 <= channel < len(result.labels):
            raise PalaeoError("invalid_channel", "Select a zero-based channel index")
        ax.fill_between(t, result.lower[:, channel], result.upper[:, channel], color=PALETTE[0], alpha=.19,
                        label=f"{result.credible:.0%} credible interval")
        ax.plot(t, result.observations[:, channel], ".", ms=3, color=PALETTE[4], label="Observed")
        ax.plot(t, result.expected[:, channel], color=PALETTE[0], label="Posterior mean")
        ax.legend(frameon=False, fontsize=8)
        tidy(ax, "Position", result.labels[channel])
    elif view == "locations":
        ax.vlines((t[1:]+t[:-1])/2, 0, result.change_probability, color=PALETTE[0])
        ax.set_ylim(0, 1)
        tidy(ax, "Gap midpoint", "Change probability")
    elif view == "count":
        ax.bar(range(len(result.posterior_k)), result.posterior_k, color=PALETTE[0])
        tidy(ax, "Number of changes", "Posterior probability")
    else:
        raise PalaeoError("invalid_option", "Choose signal, locations or count")
    return fig, ax


def wwz_map(result, ax=None, *, view="power", figsize=(7, 4.5)):
    """Show supported local projections. White cells lack local support."""
    fig, ax = axes(ax, figsize=figsize)
    labels = {"power": "WWZ", "amplitude": "Semi-amplitude", "effective_n": "Effective observations"}
    if view not in labels:
        raise PalaeoError("invalid_option", "Choose power, amplitude or effective_n")
    z = getattr(result, view)
    title = labels[view]
    if np.isinf(z).any():
        finite = z[np.isfinite(z)]
        z = np.where(np.isinf(z), 1.05*finite.max() if len(finite) else 1., z)
        title += " (∞ capped)"
    artist = ax.pcolormesh(result.centers, result.frequencies, z, shading="auto", cmap="viridis")
    fig.colorbar(artist, ax=ax, label=title)
    unit = result.unit or "unit"
    tidy(ax, f"Position ({unit})", f"Cycles per {unit}")
    return fig, ax


def grain_curve(result, ax=None, *, unit="phi", figsize=(6, 4)):
    """Cumulative mass coarser than each boundary, coarse to fine."""
    if unit not in ("phi","um"):
        raise PalaeoError("invalid_option","Choose phi or um")
    fig, ax = axes(ax,figsize=figsize)
    x = result.phi if unit=="phi" else result.diameter_um
    for j, name in enumerate(result.samples):
        ax.plot(x,result.cumulative_percent[:,j],"o-",ms=3,label=name,color=PALETTE[j%len(PALETTE)])
    if unit=="um":
        ax.set_xscale("log",base=2)
    ax.set_xlim(x[0],x[-1])
    ax.set_ylim(0,100)
    if len(result.samples)>1:
        ax.legend(frameon=False)
    tidy(ax,"Grain size (φ)" if unit=="phi" else "Diameter (µm)","Mass coarser (%)")
    return fig, ax
