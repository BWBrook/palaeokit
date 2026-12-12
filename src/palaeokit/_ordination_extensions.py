"""Supplementary sample alignment, projection and ordination diagnostics."""

import numpy as np

from ._data import Container, Measurements
from ._errors import PalaeoError
from ._ordination import axis_table


def supplementary_correlations(supplementary, samples, scores, prefix):
    if not isinstance(supplementary, Measurements) or set(supplementary.samples) != set(samples):
        raise PalaeoError("matrix_alignment", "Supplementary variables need Measurements with exactly the training sample IDs")
    index = {name: i for i, name in enumerate(supplementary.samples)}
    values = supplementary.values[[index[name] for name in samples]]
    if not np.isfinite(values).all() or not np.ptp(values, axis=0).all():
        raise PalaeoError("invalid_supplementary", "Supplementary variables must be complete and variable")
    centered = values - values.mean(axis=0)
    ordinate = scores - scores.mean(axis=0)
    correlations = centered.T @ ordinate / np.linalg.norm(centered, axis=0)[:, None] / np.linalg.norm(ordinate, axis=0)
    return axis_table(correlations, supplementary.columns, prefix, "variable")


def aligned_columns(query, columns):
    if not isinstance(query, Container) or set(query.columns) != set(columns):
        raise PalaeoError("matrix_alignment", "Projection needs a labelled table with exactly the training columns")
    positions = {name: i for i, name in enumerate(query.columns)}
    values = query.values[:, [positions[name] for name in columns]]
    if not np.isfinite(values).all():
        raise PalaeoError("missing_values", "Projection needs complete values")
    return values


def adequacy(work, eigen, rank, matrix, effective_n):
    p = work.shape[1]
    out = {"sphericity": None, "kmo": None}
    if p < 2 or rank < p or effective_n <= p:
        return out
    from scipy.stats import chi2
    if matrix == "correlation":
        statistic = -(effective_n - 1 - (2*p+5)/6)*np.log(eigen).sum()
        df = p*(p-1)//2
        R = np.corrcoef(work, rowvar=False)
        inv = np.linalg.inv(R)
        d = np.sqrt(np.diag(inv))
        partial = inv / d[:, None] / d
        np.fill_diagonal(partial, 0)
        np.fill_diagonal(R, 0)
        observed, conditional = np.sum(R*R), np.sum(partial*partial)
        out["kmo"] = float(observed/(observed+conditional)) if observed+conditional > 0 else None
    else:
        factor = effective_n-1 - (2*p*p+p+2)/(6*p)
        statistic = -factor * np.log(eigen / eigen.mean()).sum()
        df = (p-1)*(p+2)//2
    statistic = max(float(statistic), 0)
    out["sphericity"] = {"statistic": statistic, "df": df, "p_value": float(chi2.sf(statistic, df))}
    return out


def corrected_distances(distances, exponent, correction):
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float)) or not np.isfinite(exponent) or exponent <= 0:
        raise PalaeoError("invalid_option", "exponent must be finite and positive")
    with np.errstate(over="ignore"):
        D = distances if exponent == 2 else distances**(exponent/2)
        squared = D**2
    if not np.isfinite(squared).all():
        raise PalaeoError("invalid_distance", "The distance exponent exceeds the numerical range")
    if correction == "none":
        return squared, 0.0
    def center(mat):
        return mat - mat.mean(axis=0) - mat.mean(axis=1)[:, None] + mat.mean()
    gram = -0.5*center(squared)
    smallest = np.linalg.eigvalsh(gram)[0]
    if smallest >= -np.finfo(float).eps * len(D) * max(1.0, np.max(np.abs(gram))):
        return squared, 0.0
    if correction == "lingoes":
        amount = -smallest
        squared = squared + 2*amount
    else:
        from scipy.linalg import eigvals
        n = len(D)
        system = np.block([[np.zeros_like(D), 2*gram], [-np.eye(n), 2*center(D)]])
        amount = max(0.0, float(eigvals(system).real.max()))
        squared = (D + amount)**2
    np.fill_diagonal(squared, 0)
    return squared, float(amount)
