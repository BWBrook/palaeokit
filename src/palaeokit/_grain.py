"""Sieve statistics from Folk (1954), Folk & Ward (1957) and Blott & Pye
(2001, Tables I–II, Fig. 2, doi:10.1002/esp.261). The sieve input convention
follows Hammer (PAST 5.4 pp. 300–301) with explicit bounds on both tails.
"""

import math
from bisect import bisect_right
from typing import Literal

import numpy as np

from ._data import Container, Counts, Measurements, Abundance, labels, vector
from ._errors import Diagnostic, PalaeoError, guard_bytes, option
from ._registry import operation
from ._result import Result, Table


def _weights(values, samples):
    if isinstance(values, Container):
        if not isinstance(values, (Counts, Measurements, Abundance)):
            raise PalaeoError("wrong_kind", "Use sieve weights or percentages, one sample per column")
        if samples is not None:
            raise PalaeoError("invalid_call", "Weights already carry sample names")
        samples, values = values.columns, values.values
    try:
        block = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise PalaeoError("invalid_weights", "Supply a rectangular array of sieve weights") from exc
    if block.ndim == 1:
        block = block[:, None]
    if block.ndim != 2 or min(block.shape) < 1:
        raise PalaeoError("invalid_weights", "Supply weights for at least one bin and one sample")
    guard_bytes(192 * block.size + 4096 * block.shape[1], "sediment summaries")
    weights = np.column_stack([vector(col, "weights") for col in block.T])
    if np.any(weights < 0) or np.any(weights.max(axis=0) == 0):
        raise PalaeoError("invalid_weights", "Require nonnegative weights and positive mass in every sample")
    names = labels(samples, "sample") if samples is not None else [f"s{i + 1}" for i in range(block.shape[1])]
    if len(names) != block.shape[1]:
        raise PalaeoError("invalid_id", "Supply one name per column of weights")
    return weights, names


def _bins(sieves, unit, w, pan, upper):
    # Internally increasing phi, coarse to fine. With k+1 boundaries the
    # weights follow the k consecutive intervals in the original order.
    edges = vector(sieves, "sieves", allow_missing=True)
    if not len(edges):
        raise PalaeoError("open_sieve_tail", "Supply finite sieve bounds")
    if unit == "phi":
        finite = edges[np.isfinite(edges)]
        increasing = len(finite) >= 2 and finite[-1] > finite[0]
        if len(finite) < 2 and np.isnan(edges[[0, -1]]).any():
            # A single supplied edge cannot identify the direction. The
            # explicit other endpoint can disambiguate a single open bin.
            if len(edges) == 2 and len(finite) == 1 and (pan is None) != (upper is None):
                increasing = bool(np.isnan(edges[-1])) == (pan is not None)
            else:
                raise PalaeoError("open_sieve_tail", "Supply enough phi boundaries to establish their order")
        if increasing:
            if len(w) != len(edges) - 1:
                raise PalaeoError("open_sieve_tail", "For increasing phi mark any open boundary with None")
            edges = edges[::-1]
            w = w[::-1]
    if np.isnan(edges[0]) or (unit != "phi" and edges[0] == 0):
        if pan is None:
            raise PalaeoError("open_sieve_tail", "Specify pan as a finite lower diameter in the declared units")
        edges[0] = vector([pan], "pan")[0]
    elif pan is not None:
        raise PalaeoError("invalid_sieves", "pan replaces a missing fine bound or zero diameter only")
    if upper is not None:
        if np.isnan(edges[-1]):
            edges[-1] = vector([upper], "upper")[0]
        elif len(w) == len(edges):
            edges = np.r_[edges, vector([upper], "upper")]
        else:
            raise PalaeoError("invalid_sieves", "upper closes an open coarse tail only")
    if len(w) == len(edges) and not np.any(w[-1]):
        w = w[:-1]
    if len(w) >= len(edges) or not np.isfinite(edges[[0, -1]]).all():
        raise PalaeoError("open_sieve_tail", "Supply a finite coarse upper bound above the largest occupied sieve")
    if len(edges) != len(w) + 1 or not np.isfinite(edges).all() or (unit != "phi" and edges.min() <= 0):
        raise PalaeoError("invalid_sieves", "Use consecutive finite boundaries, positive on the diameter scale")
    phi = edges if unit == "phi" else -np.log2(edges / (1000 if unit == "um" else 1))
    if np.any(np.diff(phi) >= 0) or np.max(abs(phi)) > 100:
        raise PalaeoError(
            "invalid_sieves", "Use increasing diameters or monotone phi boundaries in the range −100 to 100 phi"
        )
    return phi[::-1], w[::-1]


def _texture(g, s, m):
    # Round only the classification comparisons at exact texture boundaries.
    gravel = round(g, 10)
    fraction = round(s / (s + m), 12) if s + m > 0 else 0.0
    if gravel >= 80:
        return "gravel"
    if gravel >= 30:
        return ("muddy gravel", "muddy sandy gravel", "sandy gravel")[bisect_right([0.5, 0.9], fraction)]
    if gravel >= 5:
        return ("gravelly mud", "gravelly muddy sand", "gravelly sand")[bisect_right([0.5, 0.9], fraction)]
    name = ("mud", "sandy mud", "muddy sand", "sand")[bisect_right([0.1, 0.5, 0.9], fraction)]
    return ("slightly gravelly " if gravel >= 0.01 else "") + name


def _descriptors(mean, sorting, skewness, kurtosis):
    grains = (
        "boulder",
        "very coarse gravel",
        "coarse gravel",
        "medium gravel",
        "fine gravel",
        "very fine gravel",
        "very coarse sand",
        "coarse sand",
        "medium sand",
        "fine sand",
        "very fine sand",
        "very coarse silt",
        "coarse silt",
        "medium silt",
        "fine silt",
        "very fine silt",
        "clay",
    )
    order = (
        "very well sorted",
        "well sorted",
        "moderately well sorted",
        "moderately sorted",
        "poorly sorted",
        "very poorly sorted",
        "extremely poorly sorted",
    )
    skew = ("very coarse skewed", "coarse skewed", "symmetrical", "fine skewed", "very fine skewed")
    kurt = ("very platykurtic", "platykurtic", "mesokurtic", "leptokurtic", "very leptokurtic", "extremely leptokurtic")
    return (
        grains[bisect_right(range(-6, 10), mean)],
        order[bisect_right((0.35, 0.5, 0.71, 1, 2, 4), sorting)],
        skew[bisect_right((-0.3, -0.1, 0.1, 0.3), skewness)],
        kurt[bisect_right((0.67, 0.9, 1.11, 1.5, 3), kurtosis)],
    )


def _quantiles(phi, cumulative, probs):
    # Generalised inverse on the first positive interval reaching each
    # percentile. Plateaux therefore select the coarser edge of a gap.
    j = np.searchsorted(cumulative, probs, side="left")
    w = (probs - cumulative[j - 1]) / (cumulative[j] - cumulative[j - 1])
    return phi[j - 1] + w * (phi[j] - phi[j - 1])


def _moments(x, p):
    mean = float(x @ p)
    dev = x - mean
    sd = math.sqrt((dev**2) @ p)
    if np.count_nonzero(p) == 1 or sd == 0:
        return mean, 0.0, None, None
    z = dev / sd
    return mean, sd, float((z**3) @ p), float((z**4) @ p)


def _metric(values):
    mu, sd, sk, ku = values
    return 1000 * 2 ** (-mu), 2**sd, -sk if sk is not None else None, ku


@operation(
    domain="stratigraphy",
    summary="GRADISTAT sediment texture, Folk Ward grain sorting and sieve moments",
    keywords=("GRADISTAT sediment texture", "Folk Ward grain sorting", "sieve", "phi", "grain size", "Blott Pye"),
    conventions=(
        "coarse cumulative percentage",
        "within-bin linear phi interpolation",
        "explicit pan",
        "population moments",
        "geometric sorting factor",
        "Folk 15 classes",
    ),
    variants=("unit",),
    plot="stratigraphy:grain_curve",
)
def grain_size(
    sieves: object,
    weights: object,
    *,
    unit: Literal["mm", "um", "phi"] = "mm",
    pan: float | None = None,
    upper: float | None = None,
    samples: object = None,
) -> Result:
    """Summarise retained sediment masses in consecutive sieve bins.

    Supply increasing diameters, or monotonic phi, with one more boundary
    than weights. Samples occupy columns. For PAST tables the last weight
    can be zero. A zero fine diameter needs an explicit pan bound. Returns
    phi and geometric µm statistics, arithmetic µm moments, graphic
    descriptors, textural class and cumulative curves for each sample.

    >>> import palaeokit as pk
    >>> r = pk.grain_size([.0625,.125,.25,.5], [20,60,20])
    >>> r.fractions["texture"].tolist()
    ['sand']
    """
    option(unit, ("mm", "um", "phi"), "unit")
    weights, names = _weights(weights, samples)
    phi, w = _bins(sieves, unit, weights, pan, upper)
    p = w / w.max(axis=0)
    p /= p.sum(axis=0)
    cumulative = np.vstack((np.zeros(len(names)), p.cumsum(axis=0)))
    cumulative[-1] = 1.0
    mid = (phi[:-1] + phi[1:]) / 2
    diameters = 1000 * 2 ** (-phi)
    um = (diameters[:-1] + diameters[1:]) / 2
    probs = np.array([0.05, 0.1, 0.16, 0.25, 0.5, 0.75, 0.84, 0.9, 0.95])
    quantiles, graphic, moments, arithmetic, description, fractions = [], [], [], [], [], []
    notes = []
    for j, name in enumerate(names):
        cdf = cumulative[:, j]
        q = _quantiles(phi, cdf, probs)
        quantiles.append(q)
        a, _, b, d, e, h, f, _, g = q
        if min(f - b, h - d, g - a) <= 0:
            raise PalaeoError("unresolved_percentiles", "Use wider, numerically distinct sieve boundaries")
        fw = (
            (b + e + f) / 3,
            (f - b) / 4 + (g - a) / 6.6,
            (b + f - 2 * e) / (2 * (f - b)) + (a + g - 2 * e) / (2 * (g - a)),
            (g - a) / (2.44 * (h - d)),
        )
        graphic.append(fw)
        description.append(_descriptors(*fw))
        moments.append(_moments(mid, p[:, j]))
        arithmetic.append(_moments(um, p[:, j]))
        if moments[-1][2] is None:
            notes.append(
                Diagnostic(
                    "single_bin", "Moment skewness and kurtosis need more than one occupied bin", {"sample": name}
                )
            )
        gravel, nonmud = 100 * np.interp([-1, 4], phi, cdf)
        sand, mud = nonmud - gravel, 100 - nonmud
        fractions.append((gravel, sand, mud, _texture(gravel, sand, mud)))

    def table(rows, columns=("mean", "sorting", "skewness", "kurtosis")):
        return Table(dict(zip(columns, zip(*rows), strict=True)), index=names, index_name="sample")

    percentiles = [f"p{round(v * 100)}" for v in probs]
    return Result(
        "grain_size",
        dict(
            samples=names,
            phi=phi,
            diameter_um=diameters,
            cumulative_percent=100 * cumulative,
            mass_percent=100 * p,
            percentiles_phi=table(quantiles, percentiles),
            percentiles_um=table(1000 * 2 ** (-np.array(quantiles)), percentiles),
            folk_ward_phi=table(graphic),
            folk_ward_um=table([_metric(v) for v in graphic]),
            moments_phi=table(moments),
            moments_um=table([_metric(v) for v in moments]),
            arithmetic_um=table(arithmetic),
            descriptors=table(description, ("size", "sorting", "skewness", "kurtosis")),
            fractions=table(fractions, ("gravel", "sand", "mud", "texture")),
        ),
        diagnostics=notes,
        headline=("fractions", "folk_ward_phi"),
    )
