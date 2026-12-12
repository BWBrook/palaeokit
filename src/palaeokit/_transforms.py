"""Explicit assemblage transforms. Each returns a new container and records what was done."""

from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Measurements, Occurrences, Transformed, as_container, require_nonempty
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import FrozenDict

SOURCES = (Counts, Abundance, Transformed)


def _source(x, op, allowed=SOURCES):
    table = as_container(x, allowed, op)
    return table, table.values.astype(np.float64)


def _out(table, values, name, cls=Transformed, **attrs):
    chain = (*table.attrs.get("transforms", ()), name)
    extra = {"transform": name, "transforms": chain, "source_kind": table.attrs.get("source_kind", table.kind), **attrs}
    return cls(values, table.samples, table.columns, table.positions, table.metadata, extra, table.warnings)


@operation(domain="data", summary="Relative abundance: each sample divided by its total (proportions summing to 1)",
           keywords=("proportion", "normalise", "closure", "percent", "total", "standardise"),
           conventions=("row total = 1",))
def relative(x):
    """Divide each sample by its total, giving proportions that sum to 1.

    Accepts counts or abundances. Empty samples are refused. Returns an `Abundance` container with
    basis "proportion"; the specimen totals are no longer available downstream.

    >>> import palaeokit as pk
    >>> pk.relative(pk.counts([[1, 1, 2]])).values.tolist()
    [[0.25, 0.25, 0.5]]
    """
    table, values = _source(x, "relative", (Counts, Abundance))
    require_nonempty(table, "relative")
    return _out(table, values / values.sum(axis=1)[:, None], "relative", Abundance, basis="proportion", partial=False)


@operation(domain="data", summary="Hellinger transform: square root of relative abundance",
           keywords=("hellinger", "standardise", "ordination", "pca", "rda"), conventions=("sqrt(x_ij / row total)",))
def hellinger(x):
    """Square root of each sample's proportions (Legendre & Gallagher 2001).

    Euclidean distance between Hellinger-transformed samples is the Hellinger distance, which makes
    PCA and RDA usable on assemblage data.

    >>> import palaeokit as pk
    >>> pk.hellinger(pk.counts([[1, 0, 3]])).values.round(3).tolist()
    [[0.5, 0.0, 0.866]]
    """
    table, values = _source(x, "hellinger", (Counts, Abundance))
    require_nonempty(table, "hellinger")
    return _out(table, np.sqrt(values / values.sum(axis=1)[:, None]), "hellinger")


@operation(domain="data", summary="Chord transform: each sample scaled to unit Euclidean length",
           keywords=("chord", "normalise", "unit length", "standardise"), conventions=("x_ij / sqrt(sum_j x_ij^2)",))
def chord(x):
    """Scale each sample to unit Euclidean norm (Orlóci's chord transformation).

    >>> import palaeokit as pk
    >>> pk.chord(pk.counts([[3, 4]])).values.tolist()
    [[0.6, 0.8]]
    """
    table, values = _source(x, "chord")
    require_nonempty(table, "chord")
    return _out(table, values / np.sqrt((values**2).sum(axis=1))[:, None], "chord")


@operation(domain="data", summary="Square-root transform of every cell", keywords=("root", "downweight", "dominant"))
def sqrt(x):
    """Square root of every cell, downweighting dominant taxa.

    >>> import palaeokit as pk
    >>> pk.sqrt(pk.counts([[4, 9]])).values.tolist()
    [[2.0, 3.0]]
    """
    table, values = _source(x, "sqrt")
    return _out(table, np.sqrt(values), "sqrt")


@operation(domain="data", summary="log(1 + x) transform of every cell", keywords=("log", "logarithm", "downweight"),
           conventions=("natural logarithm of 1 + x",))
def log1p(x):
    """Natural logarithm of one plus each cell; zeros stay zero.

    >>> import palaeokit as pk
    >>> pk.log1p(pk.counts([[0, 1]])).values.round(4).tolist()
    [[0.0, 0.6931]]
    """
    table, values = _source(x, "log1p")
    return _out(table, np.log1p(values), "log1p")


@operation(domain="data", summary="Wisconsin double standardisation: taxa by their maxima, then samples by their totals",
           keywords=("wisconsin", "double", "standardise", "bray curtis", "nmds"),
           conventions=("x_ij / max_i x_ij, then / row total",))
def wisconsin(x):
    """Divide each taxon by its maximum, then each sample by its total (Bray & Curtis 1957).

    Taxa absent from every sample stay zero. Samples left empty are refused.

    >>> import palaeokit as pk
    >>> pk.wisconsin(pk.counts([[2, 10], [4, 5]])).values.round(4).tolist()
    [[0.3333, 0.6667], [0.6667, 0.3333]]
    """
    table, values = _source(x, "wisconsin")
    require_nonempty(table, "wisconsin")
    maxima = values.max(axis=0)
    scaled = np.divide(values, maxima, out=np.zeros_like(values), where=maxima > 0)
    return _out(table, scaled / scaled.sum(axis=1)[:, None], "wisconsin")


@operation(domain="data", summary="Centred log-ratio transform with an explicit zero policy",
           keywords=("clr", "aitchison", "compositional", "log ratio", "closure"), variants=("zeros",),
           conventions=("log x_ij - mean_j log x_ij", "zeros refused unless a pseudocount is declared"))
def clr(x, *, zeros: Literal["error", "pseudocount", "multiplicative"] = "error",
        pseudocount: float | None = None, delta: float | None = None):
    """Centred log-ratio of each sample: log(x) minus the sample's mean log.

    Zeros have no logarithm. With `zeros="error"` (default) any zero is refused; with
    `zeros="pseudocount"` the declared `pseudocount` is added to every cell first (as
    `vegan::decostand(method="clr", pseudocount=...)` does). The choice is recorded.

    >>> import palaeokit as pk
    >>> pk.clr(pk.counts([[1, 10, 100]])).values.round(3).tolist()
    [[-2.303, 0.0, 2.303]]
    """
    option(zeros, ("error", "pseudocount", "multiplicative"), "zeros")
    table, values = _source(x, "clr")
    if delta is not None and zeros != "multiplicative":
        raise PalaeoError("invalid_option", "delta applies only to multiplicative replacement")
    if zeros == "pseudocount":
        if not isinstance(pseudocount, (int, float)) or isinstance(pseudocount, bool) or not pseudocount > 0:
            raise PalaeoError("invalid_option", "zeros='pseudocount' needs a positive pseudocount")
        values = values + float(pseudocount)
    elif pseudocount is not None:
        raise PalaeoError("invalid_option", "pseudocount is only used with zeros='pseudocount'")
    elif zeros == "multiplicative":
        from ._composition import _replace
        values = _replace(values, delta)
    elif (values <= 0).any():
        raise PalaeoError("zeros_in_clr", "The centred log-ratio is undefined for zero cells",
                          hint="Declare zeros='pseudocount' with a pseudocount, or remove or merge sparse taxa first.",
                          zero_cells=int((values <= 0).sum()))
    logs = np.log(values)
    return _out(table, logs - logs.mean(axis=1)[:, None], "clr", zeros=zeros, pseudocount=pseudocount,
                **({"delta": delta} if delta is not None else {}))
