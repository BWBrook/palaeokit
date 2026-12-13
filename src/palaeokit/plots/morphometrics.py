"""Plots for directional statistics, Procrustes superimposition, elliptic Fourier outlines and point patterns."""

import math

import numpy as np

from .._errors import PalaeoError
from ._base import PALETTE, axes, tidy


def rose(result, ax=None, bins=None, equal_area=False, orientation="mathematical", color=PALETTE[0]):
    """Rose diagram (polar histogram) of the angles behind a `circular_summary` or `rayleigh` result.

    `equal_area=True` makes petal area, not radius, proportional to the count. `orientation` is
    "mathematical" (0 to the east, anticlockwise) or "geographic" (0 to the north, clockwise); it only
    changes the drawing, since the statistics do not depend on the frame. Axial data are mirrored through
    the origin. The mean direction is drawn as a line, with its confidence arc when the result has one.
    """
    if orientation not in ("mathematical", "geographic"):
        raise PalaeoError("invalid_option", "orientation must be 'mathematical' or 'geographic'")
    if ax is not None and getattr(ax, "name", None) != "polar":
        raise PalaeoError("not_polar_axes", "A rose diagram needs polar axes",
                          hint="Create them with fig.add_subplot(projection='polar'), or pass ax=None.")
    fig, ax = axes(ax, figsize=(4.6, 4.6), projection="polar")
    scale = math.pi / 180 if result.unit == "degrees" else 1.0
    theta = np.mod(np.asarray(result.angles, dtype=float) * scale, 2 * math.pi)
    if result.axial:
        theta = np.mod(np.concatenate([theta, theta + math.pi]), 2 * math.pi)
    bins = 12 if bins is None else int(bins)
    if bins < 2:
        raise PalaeoError("invalid_option", "bins must be at least 2")
    counts, edges = np.histogram(theta, bins=bins, range=(0, 2 * math.pi))
    radii = np.sqrt(counts) if equal_area else counts.astype(float)
    ax.bar(edges[:-1], radii, width=2 * math.pi / bins, align="edge", color=color, alpha=0.75, edgecolor="white",
           linewidth=0.8)
    if orientation == "geographic":
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
    top = float(radii.max()) if radii.size and radii.max() > 0 else 1.0
    mean = result.mean_direction
    if mean is not None and not (isinstance(mean, float) and math.isnan(mean)):
        directions = [mean * scale] + ([mean * scale + math.pi] if result.axial else [])
        for direction in directions:
            ax.plot([direction, direction], [0, top * 1.05], color=PALETTE[1], linewidth=2)
        ci = result.fields.get("mean_ci")
        if ci is not None:
            lo, hi = ci[0] * scale, ci[1] * scale
            if hi < lo:
                hi += 2 * math.pi
            arc = np.linspace(lo, hi, 60)
            for offset in ([0, math.pi] if result.axial else [0]):
                ax.plot(arc + offset, np.full_like(arc, top * 1.08), color=PALETTE[1], linewidth=1)
    ax.set_yticklabels([])
    ax.set_title(f"{result.operation}: n = {result.n}" + (" (axial)" if result.axial else "")
                 + (", equal area" if equal_area else ""), fontsize=10)
    return fig, ax


def procrustes_plot(result, ax=None, labels=True):
    """Procrustes-aligned landmarks of every specimen (small points) with the consensus configuration."""
    aligned = np.asarray(result.aligned)
    consensus = np.asarray(result.consensus)
    spatial = aligned.shape[2] == 3
    if ax is not None and spatial != (getattr(ax, "name", None) == "3d"):
        raise PalaeoError("invalid_option", "The supplied axes must have the dimension of the landmark configurations")
    fig, ax = axes(ax, figsize=(5.0, 4.6), projection="3d" if spatial else None)
    for j in range(aligned.shape[1]):
        ax.scatter(*aligned[:, j].T, s=10, color=PALETTE[j % len(PALETTE)], alpha=0.45, linewidths=0)
    ax.scatter(*consensus.T, s=46, color="black", marker="+", linewidths=1.5, label="consensus")
    if labels:
        for name, point in zip(result.landmarks, consensus):
            if spatial:
                ax.text(*point, str(name), fontsize=7)
            else:
                ax.annotate(str(name), point, xytext=(4, 4), textcoords="offset points", fontsize=7)
    if spatial:
        ax.set_zlabel("z")
        ax.set_aspect("equal")
    else:
        ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, fontsize=8, loc="best")
    tidy(ax, "x (unit centroid size)", "y", f"Procrustes superimposition: {len(result.specimens)} specimens")
    return fig, ax


def efa_plot(result, ax=None, specimen=0):
    """An outline (points and polygon) with its elliptic Fourier reconstruction in the original frame."""
    names = list(result.specimens)
    index = names.index(specimen) if isinstance(specimen, str) else int(specimen)
    if not 0 <= index < len(names):
        raise PalaeoError("invalid_option", f"specimen must be a label or an index below {len(names)}")
    fig, ax = axes(ax, figsize=(5.0, 4.6))
    outline = np.asarray(result.outlines[index])
    closed = np.vstack([outline, outline[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color="0.55", linewidth=1, marker="o", markersize=2.5, label="outline")
    curve = np.asarray(result.reconstruction[index])
    curve = np.vstack([curve, curve[:1]])
    ax.plot(curve[:, 0], curve[:, 1], color=PALETTE[1], linewidth=1.6, label=f"{result.harmonics} harmonics")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, fontsize=8, loc="best")
    tidy(ax, "x", "y", f"EFA reconstruction: {names[index]}")
    return fig, ax


def point_pattern(result, ax=None):
    """Two panels: the points in their window, and L(r) - r with the CSR simulation envelope."""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, panels = plt.subplots(1, 2, figsize=(9.0, 4.0), constrained_layout=True)
    else:
        panels = list(ax)
        if len(panels) != 2:
            raise PalaeoError("invalid_option", "point_pattern draws two panels; pass ax=None or a sequence of two axes")
        fig = panels[0].figure
    left, right = panels
    points = np.asarray(result.points)
    left.scatter(points[:, 0], points[:, 1], s=12, color=PALETTE[0])
    if result.fields.get("bounds") is not None:
        xmin, xmax, ymin, ymax = result.bounds
        left.plot([xmin, xmax, xmax, xmin, xmin], [ymin, ymin, ymax, ymax, ymin], color="0.4", linewidth=0.8)
    left.set_aspect("equal", adjustable="datalim")
    tidy(left, "x", "y", f"{result.n} points")
    r = np.asarray(result.r)
    if result.envelope_low is not None:
        right.fill_between(r, result.envelope_low, result.envelope_high, color="0.85", label=f"CSR envelope ({result.simulations})")
    right.axhline(0, color="0.4", linewidth=0.8)
    right.plot(r, result.L_minus_r, color=PALETTE[1], linewidth=1.6, label=f"L(r) - r, {result.correction}")
    right.legend(frameon=False, fontsize=8, loc="best")
    tidy(right, "r", "L(r) - r", "Ripley's L")
    return fig, (left, right)


def shape_container(result, ax=None):
    """Plot configurations or closed outlines in their input coordinate system."""
    spatial = getattr(result, "dimensions", 2) == 3
    fig, ax = axes(ax, projection="3d" if spatial else None)
    if spatial and ax.name != "3d":
        raise PalaeoError("invalid_option", "Three-dimensional landmarks need 3-D axes")
    for i, (name, coords) in enumerate(zip(result.specimens, result.coordinates)):
        color = PALETTE[i % len(PALETTE)]
        if result.kind == "outlines":
            ax.plot(*np.vstack((coords, coords[:1])).T, color=color, label=name)
        else:
            ax.scatter(*coords.T, color=color, s=16, label=name)
    ax.set_aspect("equal")
    if spatial:
        ax.set_zlabel("z")
    if len(result.specimens) <= 8:
        ax.legend(frameon=False, fontsize=8)
    tidy(ax, "x", "y")
    return fig, ax


def adjusted_measurements(result, ax=None):
    fig, ax = axes(ax)
    ax.boxplot(result.values)
    ax.set_xticks(np.arange(1, len(result.columns) + 1), result.columns)
    tidy(ax, "Variable", "Adjusted measurement", result.attrs["transform"])
    return fig, ax


def allometry_plot(result, ax=None):
    fig, ax = axes(ax)
    tbl = result.coefficients
    indices = np.arange(len(tbl))
    ax.axhline(1, color="0.6", linewidth=1)
    if "low" in tbl:
        ax.vlines(indices, tbl["low"], tbl["high"], color=PALETTE[0])
    ax.scatter(indices, tbl["coefficient"], color=PALETTE[0], zorder=3)
    ax.set_xticks(indices, tbl.index)
    tidy(ax, "Measurement", "Allometric coefficient")
    return fig, ax


def tps_grid(result, ax=None):
    fig, ax = axes(ax)
    grid = result.warped_grid
    for rows in (grid, grid.swapaxes(0, 1)):
        for line in rows:
            ax.plot(*line.T, color="0.65", linewidth=0.75)
    ax.quiver(*result.source.T, *(result.target - result.source).T, angles="xy",
              scale_units="xy", scale=1, color=PALETTE[0], width=0.004)
    ax.scatter(*result.target.T, color=PALETTE[1], s=16, zorder=3)
    ax.set_aspect("equal")
    tidy(ax, "x", "y", "Thin-plate spline")
    return fig, ax


def shape_regression_plot(result, ax=None):
    fig, ax = axes(ax)
    ax.scatter(result.covariate, result.cac, color=PALETTE[0])
    tidy(ax, "Covariate", "Common allometric component")
    return fig, ax


def disparity_plot(result, ax=None, measure="sum_variance"):
    fig, ax = axes(ax)
    tbl = result.rarefied if result.rarefied is not None else result.table
    if measure not in tbl.names:
        raise PalaeoError("invalid_option", f"Choose a disparity measure from {tbl.names}")
    x = np.arange(len(tbl))
    ax.bar(x, tbl[measure], color=PALETTE[0], alpha=0.75)
    if result.bootstrap_low is not None:
        ax.vlines(x, result.bootstrap_low[measure], result.bootstrap_high[measure], color="black")
    ax.set_xticks(x, tbl.index)
    tidy(ax, "Group", measure.replace("_", " "))
    return fig, ax


def group_rose(result, ax=None):
    fig, ax = axes(ax, projection="polar")
    if ax.name != "polar":
        raise PalaeoError("not_polar_axes", "Grouped rose diagrams need polar axes")
    labels = np.asarray(result.labels)
    edges = np.linspace(0, 2 * np.pi, 13)
    for i, name in enumerate(result.groups):
        angles = result.theta[labels == name] / (2 if result.axial else 1)
        if result.axial:
            angles = np.r_[angles, angles + np.pi]
        counts, _ = np.histogram(angles, edges)
        ax.stairs(counts / len(angles), edges, color=PALETTE[i % len(PALETTE)], label=name)
    ax.legend(frameon=False, fontsize=8)
    return fig, ax


def angle_scatter(result, ax=None):
    fig, ax = axes(ax)
    period = (180 if result.unit == "degrees" else np.pi) * (1 if result.axial else 2)
    ax.scatter(result.x % period, result.y % period, color=PALETTE[0])
    ax.set(xlim=(0, period), ylim=(0, period), aspect="equal")
    tidy(ax, f"x ({result.unit})", f"y ({result.unit})")
    return fig, ax


def stereonet(result, ax=None):
    fig, ax = axes(ax)
    dens = result.density
    if np.ptp(dens["z"]) > 0:
        ax.tricontourf(dens["east"], dens["north"], dens["z"], levels=12, cmap="Blues")
    ax.scatter(result.coordinates["east"], result.coordinates["north"], color=PALETTE[1], s=16)
    a = np.linspace(0, 2*np.pi, 200)
    ax.plot(np.cos(a), np.sin(a), linewidth=1, color="0.3")
    ax.set_aspect("equal")
    tidy(ax, "East", "North", f"{result.projection.capitalize()} lower hemisphere")
    return fig, ax


def quadrat_plot(result, ax=None):
    fig, ax = axes(ax)
    ax.bar(np.arange(1, result.n + 1), result.counts, color=PALETTE[0])
    ax.axhline(result.total / result.n, color="0.4", linewidth=1)
    tidy(ax, "Quadrat", "Count")
    return fig, ax


def correlogram(result, ax=None):
    fig, ax = axes(ax)
    tbl = result.table
    x = (tbl["lower_distance"] + tbl["upper_distance"]) / 2
    ax.fill_between(x, tbl["lower"], tbl["upper"], color="0.86")
    ax.plot(x, tbl["moran_i"], marker="o", color=PALETTE[0])
    ax.axhline(result.expectation, linewidth=1, color="0.45")
    tidy(ax, "Distance", "Moran's I")
    return fig, ax


def cla_plot(result, ax=None):
    fig, ax = axes(ax)
    tbl = result.table
    x = (tbl["lower_distance"] + tbl["upper_distance"]) / 2
    if "low" in tbl:
        ax.fill_between(x, tbl["low"], tbl["high"], color="0.86")
        ax.plot(x, tbl["expected"], color=PALETTE[1], label="CSR")
        ax.legend(frameon=False)
    ax.plot(x, tbl["count"], marker="o", color=PALETTE[0])
    tidy(ax, "Pair distance", "Number of pairs")
    return fig, ax


def spiral(result, ax=None, *, figsize=(5.2,5.2)):
    """Observed trace, fitted spiral and estimated or supplied centre."""
    fig, ax = axes(ax,figsize=figsize)
    angle = np.linspace(0.,2*np.pi*result.turns,min(50000,max(256,int(result.turns*160))))
    radius = (result.a*np.exp(result.b*angle) if result.model=="logarithmic" else result.a+result.b*angle)
    bearing = result.start_angle + (angle if result.handedness=="counterclockwise" else -angle)
    x,y = result.center
    ax.plot(x+radius*np.cos(bearing),y+radius*np.sin(bearing),lw=1.6,color=PALETTE[0],label="Fitted")
    ax.scatter(*result.points.T,s=12,color=PALETTE[4],label="Observed")
    ax.plot(x,y,"+",ms=10,color=PALETTE[1],label="Centre")
    ax.set_aspect("equal",adjustable="datalim")
    ax.legend(frameon=False,fontsize=8)
    tidy(ax,"x","y")
    return fig,ax
