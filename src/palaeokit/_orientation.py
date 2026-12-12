"""Multi-sample circular rank tests, circular associations and axial spherical statistics."""

import math
from typing import Literal

import numpy as np

from ._circular import _angles, resultant
from ._data import group_labels, vector
from ._errors import PalaeoError, guard_bytes, option
from ._registry import operation
from ._result import Result, Table


@operation(domain="morphometrics", summary="Mardia–Watson–Wheeler circular rank test of equality of distributions",
           keywords=("Mardia Watson Wheeler", "circular ranks", "multisample rank test", "directional samples", "equal distributions"),
           conventions=("pooled uniform scores use angles 2πr/N; tied observations average their score vectors",
                        "the two-component pooled-score covariance standardises the group resultant statistic"),
           variants=("unit", "axial"), plot="morphometrics:group_rose")
def mardia_watson_wheeler(angles, groups, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False):
    """Test whether independent groups have the same circular distribution using pooled angular ranks.

    Returns W and its asymptotic chi-square tail with 2(g−1) degrees of freedom. Small groups receive
    a sample-size caution. For ties, use the average score vector over the occupied ranks.

    >>> import palaeokit as pk
    >>> pk.mardia_watson_wheeler([0, 30, 60, 90, 120, 150], ["a"]*3 + ["b"]*3).df
    2
    """
    from scipy.stats import chi2
    theta, _ = _angles(angles, unit, axial, "mardia_watson_wheeler", 4)
    n = len(theta)
    labels = np.array(group_labels(groups, None, n))
    levels = list(dict.fromkeys(labels.tolist()))
    sizes = np.array([(labels == v).sum() for v in levels])
    if len(levels) < 2 or min(sizes) < 2:
        raise PalaeoError("insufficient_groups", "At least two groups with two or more angles each are needed")
    order = np.argsort(theta, kind="stable")
    scores = np.exp(2j * np.pi * np.arange(1, n + 1) / n)
    _, starts, counts = np.unique(theta[order], return_index=True, return_counts=True)
    averaged = np.repeat(np.add.reduceat(scores, starts) / counts, counts)
    pooled = np.empty((n, 2))
    pooled[order] = np.column_stack([averaged.real, averaged.imag])
    covariance = pooled.T @ pooled / n
    if np.linalg.matrix_rank(covariance) != 2:
        raise PalaeoError("degenerate_ranks", "Pooled circular ranks need two independent score directions")
    sums = np.stack([pooled[labels == label].sum(axis=0) for label in levels])
    statistic = float(np.sum(sums * np.linalg.solve(covariance, sums.T).T / sizes[:, None]))
    df = 2 * (len(levels) - 1)
    warnings = [{"code": "small_sample", "message": "The chi-square approximation is rough for small groups"}] if min(sizes) < 10 else []
    return Result("mardia_watson_wheeler", {"statistic": statistic, "p_value": float(chi2.sf(statistic, df)),
                  "df": df, "n": n, "groups": levels, "sizes": sizes, "tied_angles": int(n - len(starts)),
                  "unit": unit, "axial": axial, "theta": theta, "labels": labels.tolist()}, warnings=warnings,
                  headline=("statistic", "p_value", "df"))


@operation(domain="morphometrics", summary="Jammalamadaka–Sengupta correlation of two paired circular variables",
           keywords=("circular correlation", "Jammalamadaka Sengupta", "directional correlation", "paired angles"),
           conventions=("correlate sine deviations from each sample's circular mean; two-sided asymptotic normal test",),
           variants=("unit", "axial"), plot="morphometrics:angle_scatter")
def circular_correlation(x, y, *, unit: Literal["degrees", "radians"] = "degrees", axial: bool = False):
    """Estimate the circular-circular correlation and the large-sample test of zero association.

    Pairs must line up and both samples must have nonzero resultants and sine-deviation variance.

    >>> import palaeokit as pk
    >>> round(pk.circular_correlation([0,20,30,40], [30,50,60,70]).coefficient, 6)
    1.0
    """
    from scipy.stats import norm
    a, raw_x = _angles(x, unit, axial, "circular_correlation", 3)
    b, raw_y = _angles(y, unit, axial, "circular_correlation", 3)
    if len(a) != len(b):
        raise PalaeoError("matrix_alignment", "Circular correlation needs one y angle for every x angle")
    means = [resultant(v)[4] for v in (a, b)]
    if not np.isfinite(means).all():
        raise PalaeoError("undefined_mean_direction", "Both samples must have a defined mean direction")
    u, v = np.sin(a - means[0]), np.sin(b - means[1])
    product = u * v
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-12:
        raise PalaeoError("zero_dispersion", "Each angle series needs nonzero sine-deviation variance")
    if product @ product <= np.finfo(float).tiny:
        raise PalaeoError("undefined_statistic", "No paired observation has joint sine variation")
    coefficient = float(np.clip(product.sum() / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
    z = float(product.sum() / np.linalg.norm(product))
    return Result("circular_correlation", {"coefficient": coefficient, "statistic": z, "p_value": float(2 * norm.sf(abs(z))),
                  "x": raw_x, "y": raw_y, "n": len(a), "unit": unit, "axial": axial}, headline=("coefficient", "p_value"))


@operation(domain="morphometrics", summary="Axial stereonet projections, Vollmer–Kamb density and Bingham–Jupp spherical uniformity",
           keywords=("spherical", "stereonet", "trend plunge", "dip strike", "Schmidt", "Wulff", "Bingham Jupp", "Kamb"),
           conventions=("geographic bearing clockwise from north, lower hemisphere, Cartesian east/north/down",
                        "strike/dip uses the right-hand rule; project the lower-hemisphere pole of each plane",
                        "exponential modified Kamb kernel on |dot product|; density is standard deviations above uniform",
                        "Jupp S* for n ≤ 50 and S ≤ 30, otherwise Bingham S, chi-square with 5 df"),
           variants=("format", "projection"), plot="morphometrics:stereonet")
def spherical_summary(bearing, inclination, *, format: Literal["trend_plunge", "dip_azimuth", "strike_dip"] = "trend_plunge",
                      projection: Literal["schmidt", "wulff"] = "schmidt", grid_size: int = 31, sigma: float = 3.0):
    """Project axial spherical observations and test uniformity with the Bingham scatter statistic.

    Supply azimuths and downwards inclinations in degrees. For planes, supply dip azimuth or right-hand
    strike and dip. The equal-area Schmidt or equal-angle Wulff net includes a modified Kamb density grid.

    >>> import palaeokit as pk
    >>> round(pk.spherical_summary([0, 90, 0], [0, 0, 90]).statistic, 8)
    0.0
    """
    from scipy.stats import chi2
    option(format, ("trend_plunge", "dip_azimuth", "strike_dip"), "format")
    option(projection, ("schmidt", "wulff"), "projection")
    az, dip = vector(bearing, "bearing"), vector(inclination, "inclination")
    if len(az) != len(dip) or len(az) < 3:
        raise PalaeoError("invalid_orientations", "At least three paired bearings and inclinations are required")
    if (dip < 0).any() or (dip > 90).any():
        raise PalaeoError("invalid_inclination", "Downward inclination or dip must lie in [0,90] degrees")
    if type(grid_size) is not int or grid_size < 3 or not math.isfinite(sigma) or sigma <= 0:
        raise PalaeoError("invalid_option", "grid_size must be at least three and sigma finite and positive")
    guard_bytes(8 * (grid_size**2 * 12 + 4 * len(az)), "stereonet density grid")
    if format != "trend_plunge":
        az, dip = az + (270 if format == "strike_dip" else 180), 90 - dip
    trend = np.deg2rad(np.mod(az, 360))
    colat = np.deg2rad(90 - dip)
    vectors = np.column_stack([np.sin(colat) * np.sin(trend), np.sin(colat) * np.cos(trend), np.cos(colat)])
    radius = np.sqrt(2) * np.sin(colat / 2) if projection == "schmidt" else np.tan(colat / 2)
    coordinates = Table({"east": radius * np.sin(trend), "north": radius * np.cos(trend)})
    n = len(az)
    scatter = vectors.T @ vectors / n
    eigen, eigvec = np.linalg.eigh(scatter)
    diagnostics = []
    if np.any(np.diff(eigen) < 1e-9):
        diagnostics.append({"code": "degenerate_axes", "message": "Tied scatter eigenvalues leave the corresponding principal axes unidentified",
                            "details": {"eigenvalues": eigen[::-1].tolist()}})
    s = float(max(0, 7.5 * n * (eigen @ eigen - 1 / 3)))
    adjusted = s * (1 - (31 / 42 - 41 * s / 294 + 5 * s**2 / 1323) / n)
    used = adjusted if n <= 50 and s <= 30 else s
    axis = np.linspace(-1, 1, grid_size)
    east, north = np.meshgrid(axis, axis)
    r = np.hypot(east, north)
    mask = r <= 1
    r = r[mask]
    angle = 2 * np.arcsin(r / np.sqrt(2)) if projection == "schmidt" else 2 * np.arctan(r)
    horizontal = np.divide(np.sin(angle), r, out=np.zeros_like(r), where=r > 0)
    centers = np.column_stack([east[mask] * horizontal, north[mask] * horizontal, np.cos(angle)])
    f = 2 * (1 + n / sigma**2)
    expected = -np.expm1(-f) / f
    variance = -np.expm1(-2*f) / (2*f) - expected**2
    density = np.empty(len(centers))
    chunk = max(1, 65536 // n)
    for i in range(0, len(centers), chunk):
        cosines = np.clip(np.abs(centers[i:i+chunk] @ vectors.T), 0, 1)
        mass = np.exp(f * (cosines - 1)).sum(axis=1)
        density[i:i+chunk] = (mass - n * expected) / np.sqrt(n * variance)
    return Result("spherical_summary", {"n": n, "projection": projection, "format": format, "directions": vectors,
                  "coordinates": coordinates, "scatter": scatter, "eigenvalues": eigen[::-1], "axes": eigvec[:, ::-1],
                  "statistic": s, "adjusted_statistic": adjusted, "test_statistic": used, "df": 5,
                  "p_value": float(chi2.sf(used, 5)), "sigma": sigma,
                  "density": Table({"east": east[mask], "north": north[mask], "z": density})},
                  diagnostics=diagnostics, headline=("statistic", "adjusted_statistic", "p_value"))
