"""Imbrie & Kipp (1971) environmental transfer functions.

Klovan & Imbrie (1971) Q-mode loadings and REGRESS (PAST 5.4 p. 119).
Taxon selection, basis estimation, rotation and OLS belong inside each fold.
"""

from itertools import combinations_with_replacement
from typing import Literal

import numpy as np

from ._calibration import _fossil, _performance, _performance_table, _training
from ._data import group_labels
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._factors import _factor_count, _normalise, _qmode
from ._ordination import axis_table
from ._registry import operation
from ._result import Result, Table


def _design(scores, pairs):
    columns = [np.ones(len(scores)), *scores.T]
    columns.extend(scores[:, i] * scores[:, j] for i, j in pairs)
    return np.column_stack(columns)


def _fit(x, env, k, model):
    keep = x.any(axis=0)
    scores, basis, _, _, _ = _qmode(x[:, keep], k)
    pairs = list(combinations_with_replacement(range(k), 2)) if model == "quadratic" else []
    # A complete orthonormal basis puts every normalised row on a sphere.
    # The final square then equals 1 minus the others for all future rows.
    if pairs and k == keep.sum():
        pairs.pop()
    matrix = _design(scores, pairs)
    coef, _, rank, s = np.linalg.lstsq(matrix, env, rcond=1e-11)
    if rank != matrix.shape[1]:
        raise PalaeoError(
            "rank_deficient",
            "Unidentifiable transfer function within a training set",
            hint="Reduce factors, choose linear terms or use larger training folds.",
            rank=int(rank),
            terms=matrix.shape[1],
        )
    return keep, basis, pairs, coef, matrix @ coef, s[0] / s[-1]


def _apply(fit, query):
    keep, basis, pairs, coef, _, _ = fit
    common = query[:, keep]
    eligible = common.any(axis=1)
    prediction = np.full(len(query), np.nan)
    support = np.full(len(query), np.nan)
    if eligible.any():
        scores = _normalise(common[eligible]) @ basis
        support[eligible] = (scores**2).sum(axis=1)
        prediction[eligible] = _design(scores, pairs) @ coef
    return prediction, support


def _groups(validation, folds, table):
    n = len(table)
    if validation != "kfold":
        if folds is not None:
            raise PalaeoError("invalid_folds", "Supply folds only with kfold validation")
        return np.array(table.samples) if validation == "loo" else None
    if type(folds) is int:
        if not 2 <= folds <= n:
            raise PalaeoError("invalid_folds", "Use between two and n folds")
        return (1 + np.arange(n) % folds).astype(str)
    if folds is None or isinstance(folds, bool):
        raise PalaeoError("invalid_folds", "Choose a fold count or supply an explicit fold ID for each sample")
    labels = group_labels(folds, table, n, "folds")
    if len(set(labels)) < 2:
        raise PalaeoError("invalid_folds", "Assign at least two distinct folds")
    return np.array(labels)


def _rma(observed, predicted):
    ok = np.isfinite(predicted)
    x, y = predicted[ok], observed[ok]
    if len(x) < 2 or np.ptp(x) < 1e-12 * max(1.0, np.max(abs(x))) or np.ptp(y) == 0:
        return None
    slope = np.sign(np.cov(x, y)[0, 1]) * y.std() / x.std()
    if slope == 0:
        return None
    return dict(slope=slope, intercept=y.mean() - slope * x.mean())


@operation(
    domain="calibration",
    summary="Imbrie Kipp transfer function for assemblages using rotated Q-mode factors",
    keywords=("Imbrie Kipp transfer function", "calibrate CABFAC factors", "REGRESS", "quadratic reconstruction"),
    conventions=(
        "unit-length assemblages",
        "full cross terms",
        "fit Q-mode and OLS anew within folds",
        "deterministic round-robin or explicit folds",
        "RMA of observed on predicted",
    ),
    variants=("model", "validation"),
)
def imbrie_kipp(
    training: object,
    environment: object,
    *,
    factors: int,
    fossil: object = None,
    model: Literal["linear", "quadratic"] = "quadratic",
    validation: Literal["none", "loo", "kfold"] = "loo",
    folds: object = None,
) -> Result:
    """Calibrate assemblages against an environment, optionally predicting fossils.

    Counts or declared abundances are matched by taxon name. Choose factors
    and model before validation. Supply a fold count for cyclic assignment
    or fold labels with kfold. RMSEP excludes samples with no represented
    taxa. Inspect prediction coverage and fossil communalities.

    >>> import palaeokit as pk
    >>> x = [[8,1],[7,2],[6,3],[5,4],[3,6],[2,7]]
    >>> pk.imbrie_kipp(x,[1,2,3,4,5,6], factors=1, model="linear").validation
    'loo'
    """
    option(model, ("linear", "quadratic"), "model")
    option(validation, ("none", "loo", "kfold"), "validation")
    table, x, taxa, env, name, notes = _training(training, environment, "imbrie_kipp")
    n, p = x.shape
    _factor_count(factors, n, p, "Imbrie–Kipp")
    groups = _groups(validation, folds, table)
    levels = list(dict.fromkeys(groups.tolist())) if groups is not None else []
    terms = 1 + factors + (factors * (factors + 1) // 2 if model == "quadratic" else 0)
    guard_bytes(128 * n * (p + terms), "transfer function")
    guard_work((1 + len(levels)) * n * (terms**2 + p * min(n, p) + factors**2), "work_units", "transfer refits")
    fit = _fit(x, env, factors, model)
    keep, basis, pairs, coef, predicted, condition = fit
    if condition > 1e8:
        notes.append(Diagnostic("ill_conditioned", "Transfer coefficients are sensitive to perturbations of the data"))
    terms = ["intercept", *(f"Q{i + 1}" for i in range(factors)), *(f"Q{i + 1}*Q{j + 1}" for i, j in pairs)]
    stats = [("apparent", _performance(env, predicted))]
    data = dict(observed=env, predicted=predicted, residual=env - predicted)
    fields = dict(
        validation=validation,
        model=model,
        factors=factors,
        environment=name,
        taxon_scores=axis_table(basis, taxa, "Q", "taxon"),
        condition=condition,
        coefficients=Table({"estimate": coef}, index=terms, index_name="term"),
        rma=_rma(env, predicted),
    )
    if levels:
        cv = np.full(n, np.nan)
        support = np.full(n, np.nan)
        sizes, counts, conditions = [], [], []
        for label in levels:
            held = groups == label
            try:
                local = _fit(x[~held], env[~held], factors, model)
            except PalaeoError as exc:
                raise PalaeoError(exc.code, f"Fold {label}. {exc.message}", hint=exc.hint, fold=label) from exc
            cv[held], support[held] = _apply(local, x[held])
            sizes.append(int((~held).sum()))
            counts.append(int(local[0].sum()))
            conditions.append(local[-1])
        data.update(fold=groups, predicted_cv=cv, residual_cv=env - cv, communality_cv=support)
        summary = _performance(env, cv)
        stats.append((validation, summary))
        fields.update(
            rmsep=summary["rmse"],
            rma_cv=_rma(env, cv),
            folds=Table(dict(training_size=sizes, taxa=counts, condition=conditions), index=levels, index_name="fold"),
        )
        if np.isnan(cv).any():
            notes.append(
                Diagnostic(
                    "no_shared_taxa",
                    "Held-out rows with no represented taxa are withheld",
                    {"withheld": int(np.isnan(cv).sum())},
                )
            )
    warnings = list(table.warnings)
    query = _fossil(fossil, taxa, "imbrie_kipp")
    if query is not None:
        forecast, h = _apply(fit, query.proportions)
        fields.update(
            fossil=Table(
                dict(predicted=forecast, communality=h, unmatched_mass=query.unmatched),
                index=query.table.samples,
                index_name="sample",
            ),
            alignment={**query.alignment, "rule": "Exact training taxon names, then unit norm on the shared part."},
        )
        warnings.extend([*query.table.warnings, *query.warnings])
        if np.isnan(forecast).any():
            notes.append(Diagnostic("no_shared_taxa", "Fossils without shared taxa have no prediction"))
    if any(not np.isfinite(item["r2"]) for _, item in stats):
        notes.append(
            Diagnostic("undefined_performance", "Insufficient paired predictions or variation for all measures")
        )
    fields.update(performance=_performance_table(stats), training=Table(data, index=table.samples, index_name="sample"))
    return Result(
        "imbrie_kipp", fields, warnings=warnings, diagnostics=notes, headline=("validation", "factors", "model")
    )
