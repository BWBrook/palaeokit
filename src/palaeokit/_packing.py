"""Gaussian species response along a measured gradient.

Whittaker (1967) gradient analysis and Hammer (PAST 5.4 p. 190),
weighted-average starting values and Levenberg–Marquardt least squares.
"""

import math

import numpy as np
from scipy.optimize import least_squares

from ._calibration import _environment
from ._data import Abundance, Container, Counts, Measurements, as_container
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work
from ._registry import operation
from ._result import Result, Table


def _response(x, y, limit, label):
    if np.ptp(y) == 0 or np.unique(x[y > 0]).size < 2:
        raise PalaeoError("no_response", "A varying taxon needs positive mass at two distinct positions", taxon=label)
    height = y.max()
    weights = y / height
    avg = np.average(x, weights=weights)
    spread = math.sqrt(np.average((x - avg) ** 2, weights=weights))
    z = (x - avg) / spread

    def evaluate(theta):
        mu, log_sd, log_amp = theta
        sd = math.exp(log_sd)
        u = (z - mu) / sd
        pred = np.exp(log_amp - 0.5 * u**2)
        return pred, np.column_stack((pred * u / sd, pred * u**2, pred))

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            fit = least_squares(
                lambda v: evaluate(v)[0] - weights,
                np.zeros(3),
                method="lm",
                jac=lambda v: evaluate(v)[1],
                max_nfev=limit,
                xtol=1e-12,
                ftol=1e-12,
                gtol=1e-12,
            )
            mu, log_sd, log_amp = fit.x
            predicted = evaluate(fit.x)[0] * height
            optimum, tolerance, amplitude = avg + spread * mu, spread * math.exp(log_sd), height * math.exp(log_amp)
    except (ValueError, OverflowError, ZeroDivisionError, FloatingPointError) as exc:
        raise PalaeoError("no_convergence", "The Gaussian fit left the numerical range", taxon=label) from exc
    if not fit.success:
        raise PalaeoError("no_convergence", "Gaussian optimisation failed to converge", taxon=label)
    condition = np.linalg.cond(fit.jac)
    if not np.isfinite(condition) or condition > 1e10:
        raise PalaeoError("rank_deficient", "The Gaussian response parameters are not identifiable", taxon=label)
    rss = float(np.sum((y - predicted) ** 2))
    r2 = 1 - rss / np.sum((y - y.mean()) ** 2)
    return predicted, (optimum, tolerance, amplitude, rss, r2, math.sqrt(rss / len(y)), condition, fit.nfev)


@operation(
    domain="univariate",
    summary="Gaussian species packing along a gradient with niche optimum and tolerance",
    name_terms=("packing",),
    keywords=("Gaussian species packing", "niche optimum and tolerance", "unimodal abundance", "species response"),
    conventions=(
        "observed abundance scale",
        "weighted average start",
        "LM log width and amplitude",
        "no intercept",
        "R² relative to the observed mean",
    ),
)
def species_packing(gradient: object, abundance: object, *, max_iter: int = 1000) -> Result:
    """Fit unimodal species responses to a common environmental gradient.

    Supply abundances by sample in one or more columns. No automatic
    sample closure is applied. Tolerance is Gaussian standard deviation.
    Inspect fitted curves and residuals. A distant optimum is extrapolation,
    and an uncentred Gaussian curve can have negative R squared.

    >>> import palaeokit as pk
    >>> fit = pk.species_packing([0,1,2,3,4],[1,4,7,4,1])
    >>> round(float(fit.parameters["optimum"][0]), 5)
    2.0
    """
    if type(max_iter) is not int or max_iter < 1:
        raise PalaeoError("invalid_option", "Use a positive integer iteration budget")
    if isinstance(abundance, Container):
        data = as_container(abundance, (Measurements, Counts, Abundance), "species_packing")
    else:
        try:
            raw = np.asarray(abundance, dtype=object)
        except ValueError as exc:
            raise PalaeoError("invalid_matrix", "Supply a rectangular abundance table") from exc
        data = as_container(raw[:, None] if raw.ndim == 1 else abundance, (Measurements,), "species_packing")
    name, x = _environment(data, gradient)
    y = np.array(data.values, dtype=float)
    if len(x) != len(y):
        raise PalaeoError("matrix_alignment", "Supply one gradient value per sample")
    if np.unique(x).size < 4:
        raise PalaeoError("insufficient_samples", "Supply at least four distinct gradient positions")
    if not np.isfinite(y).all() or np.any(y < 0):
        raise PalaeoError("invalid_abundance", "Require finite nonnegative abundances")
    guard_bytes(256 * y.size, "Gaussian responses")
    guard_work(max_iter * y.size, "work_units", "Gaussian response optimisation")
    rows, notes = [], []
    predictions = {}
    for species, v in zip(data.columns, y.T, strict=True):
        predictions[species], row = _response(x, v, max_iter, species)
        rows.append(row)
        if not x.min() <= row[0] <= x.max():
            notes.append(
                Diagnostic("extrapolated_optimum", "The optimum is outside the sampled gradient", {"taxon": species})
            )
    fields = ("optimum", "tolerance", "amplitude", "rss", "r_squared", "rmse", "condition", "evaluations")
    parameters = Table(dict(zip(fields, zip(*rows), strict=True)), index=data.columns, index_name="taxon")
    residuals = {k: v - predictions[k] for k, v in zip(data.columns, y.T, strict=True)}
    return Result(
        "species_packing",
        dict(
            parameters=parameters,
            gradient=x,
            environment=name,
            fitted=Table(predictions, index=data.samples, index_name="sample"),
            residuals=Table(residuals, index=data.samples, index_name="sample"),
        ),
        diagnostics=notes,
        warnings=data.warnings,
        headline=("parameters",),
    )
