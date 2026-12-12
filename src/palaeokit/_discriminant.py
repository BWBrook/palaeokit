"""Linear discriminant analysis / canonical variates analysis with resubstitution and leave-one-out classification."""

import numpy as np

from ._data import Measurements, group_labels
from ._errors import PalaeoError, guard_bytes
from ._ordination import axis_table, linear_table, orient
from ._registry import operation
from ._result import Result, Table

RANK_TOLERANCE = 1e-4


def _classify(points, centroids, log_prior, inverse=None):
    """Posterior probabilities and class indices from squared Mahalanobis distances (identity metric if inverse is None)."""
    deltas = points[:, None, :] - centroids[None, :, :]
    squared = (deltas**2).sum(axis=2) if inverse is None else np.einsum("ngi,ij,ngj->ng", deltas, inverse, deltas)
    score = -0.5 * squared + log_prior[None, :]
    score -= score.max(axis=1, keepdims=True)
    posterior = np.exp(score)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return posterior, np.argmax(posterior, axis=1)


def _confusion(truth, predicted, levels):
    k = len(levels)
    table = np.zeros((k, k), dtype=np.int64)
    np.add.at(table, (truth, predicted), 1)
    return Table({f"predicted:{name}": table[:, j] for j, name in enumerate(levels)}, index=levels, index_name="group")


@operation(domain="ordination", summary="Linear discriminant (canonical variates) analysis with resubstitution and leave-one-out tables",
           keywords=("lda", "discriminant", "canonical variates", "cva", "classification", "groups", "fisher", "mahalanobis",
                     "jackknife", "cross-validation", "confusion"),
           conventions=("pooled within-group covariance with denominator N - g; prior probabilities = group proportions",
                        "coefficients scale the centred data so that the pooled within-group covariance of the scores is the "
                        "identity (MASS::lda scaling); scores are centred on the prior-weighted mean of the group means",
                        "eigenvalues are those of W^-1 B from within- and between-group SSCP matrices (PAST / SPSS convention); "
                        "singular_values are MASS's svd (eigenvalue = svd^2 (g - 1)/(N - g)); proportion_of_trace = svd^2 / sum svd^2",
                        "classification by the largest posterior under equal-covariance Gaussian groups with the stated priors; "
                        "leave-one-out refits group means and pooled covariance without each sample, keeping the priors fixed",
                        "groups are ordered by sorted label; each axis is oriented so that its largest-magnitude coefficient is positive",
                        "explicit priors replace the default group proportions in the fit, posteriors and predictions"),
           plot="ordination:plot")
def lda(x, groups, *, counts_reason: str | None = None, priors: dict | None = None, predict=None):
    """Linear discriminant analysis (canonical variates analysis) of samples in known groups.

    `groups` is a sequence of labels or the name of a metadata column. Accepts the same tables as `pca`.
    Needs at least two groups, two samples in every group, and a non-singular pooled within-group
    covariance (N - g - 1 at least the number of variables, so that leave-one-out refits stay non-singular, no variable constant within all groups, no
    exactly collinear variables; closed proportions are collinear, so drop one taxon or use clr first).

    A priors mapping gives a positive probability for every group. Supply predict= with new
    measurements in the training variables to obtain out-of-sample classes and posterior probabilities.

    Fields: `scores` (canonical variates, samples by axes), `coefficients` (variables by axes),
    `eigenvalues`, `singular_values`, `proportion_of_trace`, `centroids` (groups by axes), `prior`,
    `resubstitution` and `leave_one_out` (confusion tables, rows true group, columns predicted),
    `resubstitution_accuracy`, `loo_accuracy`, and `predictions` (per sample: group, resubstitution and
    leave-one-out predictions). Resubstitution accuracy is optimistic; quote the leave-one-out value.

    >>> import palaeokit as pk
    >>> m = pk.measurements([[1.0, 2.0], [1.5, 1.8], [1.2, 2.4], [3.0, 3.9], [3.4, 4.2], [2.9, 4.6]])
    >>> r = pk.lda(m, ["a", "a", "a", "b", "b", "b"])
    >>> r.loo_accuracy
    1.0
    """
    table, X, diagnostics = linear_table(x, "lda", counts_reason)
    n, p = X.shape
    labels = group_labels(groups, table, n)
    levels = sorted(set(labels))
    g = len(levels)
    if g < 2:
        raise PalaeoError("too_few_groups", "Discriminant analysis needs at least two groups", groups=levels)
    index = np.array([levels.index(label) for label in labels])
    sizes = np.bincount(index, minlength=g)
    if sizes.min() < 2:
        raise PalaeoError("group_too_small", "Every group needs at least two samples: a single sample has no within-group spread and "
                          "cannot be left out for cross-validation",
                          groups={levels[j]: int(sizes[j]) for j in range(g) if sizes[j] < 2})
    if n - g - 1 < p:
        raise PalaeoError("singular_within_covariance", "Too few within-group degrees of freedom: the pooled covariance (or, leaving "
                          "one sample out, its cross-validation refit) would be singular; N - g - 1 must be at least the number of variables",
                          hint="Reduce the variables (for example to leading PCA scores) or add samples.",
                          variables=p, within_df=int(n - g))
    guard_bytes(8 * n * g * p * 3, "Discriminant analysis arrays")
    means = np.vstack([X[index == j].mean(axis=0) for j in range(g)])
    within = X - means[index]
    W = within.T @ within
    sd = np.sqrt(np.diag(W) / (n - g))
    constant = [table.columns[j] for j in np.flatnonzero(sd <= RANK_TOLERANCE * max(sd.max(), np.finfo(float).tiny))]
    if constant:
        raise PalaeoError("constant_within_groups", "Some variables are constant within every group", variables=constant)
    sphere = within / sd / np.sqrt(n - g)
    _, s1, vt1 = np.linalg.svd(sphere, full_matrices=False)
    if np.sum(s1 > RANK_TOLERANCE) < p:
        raise PalaeoError("singular_within_covariance", "The pooled within-group covariance is singular (collinear variables)",
                          hint="Drop redundant variables; closed proportions need one taxon removed or a clr transform.")
    scaling = (vt1.T / sd[:, None]) / s1[None, :]
    prior = sizes / n
    if priors is not None:
        if not isinstance(priors, dict) or set(priors) != set(levels):
            raise PalaeoError("invalid_priors", "Priors must identify every group exactly once")
        if any(isinstance(priors[label], (str, bool)) for label in levels):
            raise PalaeoError("invalid_priors", "Prior probabilities must be positive real numbers")
        try:
            prior = np.asarray([priors[label] for label in levels], dtype=float)
        except (TypeError, ValueError) as exc:
            raise PalaeoError("invalid_priors", "Prior probabilities must be real numbers") from exc
        if prior.shape != (g,) or not np.isfinite(prior).all() or np.any(prior <= 0) or not np.isclose(prior.sum(), 1, rtol=0, atol=1e-12):
            raise PalaeoError("invalid_priors", "Prior probabilities must be positive and sum to one")
    centre = prior @ means
    between = np.sqrt(n * prior / (g - 1))[:, None] * ((means - centre) @ scaling)
    _, s2, vt2 = np.linalg.svd(between, full_matrices=False)
    rank = int(np.sum(s2 > RANK_TOLERANCE * s2[0]))
    coefficients = scaling @ vt2[:rank].T
    singular = s2[:rank]
    coefficients, = orient(coefficients)
    scores = (X - centre) @ coefficients
    centroids = (means - centre) @ coefficients
    log_prior = np.log(prior)
    posterior, resub = _classify(scores, centroids, log_prior)
    loo = np.empty(n, dtype=np.int64)
    loo_posterior = np.empty((n, g))
    for i in range(n):
        keep = np.arange(n) != i
        group_means = means.copy()
        j = index[i]
        group_means[j] = (means[j] * sizes[j] - X[i]) / (sizes[j] - 1)
        residual = X[keep] - group_means[index[keep]]
        Wi = residual.T @ residual / (n - 1 - g)
        try:
            inverse = np.linalg.inv(Wi)
        except np.linalg.LinAlgError as exc:
            raise PalaeoError("singular_within_covariance", "Leaving one sample out makes the within-group covariance singular",
                              sample_id=table.samples[i]) from exc
        post, cls = _classify(X[i:i + 1], group_means, log_prior, inverse)
        loo[i], loo_posterior[i] = cls[0], post[0]
    role = "variable" if isinstance(table, Measurements) else "taxon"
    eigenvalues = singular**2 * (g - 1) / (n - g)
    warnings = list(table.warnings)
    if rank < g - 1:
        diagnostics.append({"code": "rank_below_groups", "message": f"Only {rank} discriminant axes for {g} groups (collinear group means)",
                            "details": {"rank": rank}})
    predictions = Table({"group": labels, "resubstitution": [levels[k] for k in resub], "leave_one_out": [levels[k] for k in loo],
                         **{f"loo_posterior:{name}": loo_posterior[:, j] for j, name in enumerate(levels)}},
                        index=table.samples, index_name="sample")
    extras = {}
    if predict is not None:
        from ._ordination_extensions import aligned_columns
        if not isinstance(predict, type(table)):
            raise PalaeoError("wrong_kind", "Prediction data must have the training semantic kind")
        new_scores = (aligned_columns(predict, table.columns) - centre) @ coefficients
        probabilities, classified = _classify(new_scores, centroids, log_prior)
        extras["predicted_scores"] = axis_table(new_scores, predict.samples, "LD")
        extras["new_predictions"] = Table({"group": [levels[i] for i in classified],
                                           **{f"posterior:{g}": probabilities[:, j] for j, g in enumerate(levels)}},
                                          predict.samples, "sample")
    return Result("lda", {**extras,
        "scores": axis_table(scores, table.samples, "LD"), "coefficients": axis_table(coefficients, table.columns, "LD", role),
        "eigenvalues": eigenvalues, "singular_values": singular, "proportion_of_trace": singular**2 / (singular**2).sum(),
        "centroids": axis_table(centroids, levels, "LD", "group"), "groups": tuple(levels), "group_sizes": sizes,
        "prior": prior, "resubstitution": _confusion(index, resub, levels), "leave_one_out": _confusion(index, loo, levels),
        "resubstitution_accuracy": float(np.mean(resub == index)), "loo_accuracy": float(np.mean(loo == index)),
        "posterior": posterior, "predictions": predictions, "samples": table.samples, "metadata": table.metadata},
        warnings=warnings, diagnostics=diagnostics, headline=("loo_accuracy", "proportion_of_trace"))
