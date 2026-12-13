"""Shared-break reversible-jump MCMC after Green (1995) and Gallagher et al.
(2011), Earth Planet. Sci. Lett. 311:182–194, §§3–4, PAST 5.4 p. 192.

Conjugate proper priors and a partition sampler marginal over the means.
Split-chain diagnostics after Gelman & Rubin (1992)
and Geyer's initial positive sequence (1992). See docs/conventions.md.
"""

from functools import lru_cache
import math
from typing import Literal

import numpy as np

from ._data import Container, Measurements, as_container, vector
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work, option
from ._registry import operation, used_seed
from ._result import Result, Table
from ._specialist_data import _number


def _series_matrix(x):
    if not isinstance(x, Container):
        try:
            if np.asarray(x).ndim == 1:
                x = vector(x)[:, None]
        except ValueError as exc:
            raise PalaeoError("invalid_matrix", "Supply a complete time by variable array") from exc
    table = as_container(x, (Measurements,), "changepoints")
    if len(table.samples) < 3 or not np.isfinite(table.values).all():
        raise PalaeoError("invalid_series", "Need at least three complete observations")
    return table


def _channel(value, d, name):
    if np.ndim(value) == 0:
        return np.full(d, _number(value, name))
    result = vector(value, name)
    if len(result) != d:
        raise PalaeoError("invalid_prior", f"Supply one {name} per channel or a common value")
    return result


def _standardize(y, prior_mean, noise_scale):
    """Resolve the prior in observation units, then work in noise-scale units."""
    d = y.shape[1]
    constant = np.all(y == y[0], axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # First difference from a common origin to retain low-order bits
        # on a large offset and to give constant channels exactly zero SD.
        offsets = y - y[0]
        if prior_mean is None:
            shift = offsets.mean(axis=0)
            centre = y[0] + shift
            centred = offsets - shift
        else:
            centre = _channel(prior_mean, d, "prior_mean")
            centred = y - centre
        if noise_scale is None:
            scale = offsets.std(axis=0)
            scale[constant] = 1.0
        else:
            scale = _channel(noise_scale, d, "noise_scale")
        squared = scale**2
    if np.any(scale <= 0) or not np.isfinite(squared).all() or np.any(squared == 0):
        raise PalaeoError("invalid_prior", "Noise scales must be positive with finite positive squared values")
    with np.errstate(over="ignore", invalid="ignore"):
        z = centred / scale
    if not np.isfinite(z).all() or not np.isfinite(centre).all():
        raise PalaeoError("invalid_series", "Rescale observations and priors to avoid numerical overflow")
    return z, centre, scale, constant


def _log_location_counts(n, maximum, minimum):
    # Distribute n-(k+1)*minimum spare observations over k+1 labelled runs.
    return [math.log(math.comb(n - (k + 1) * minimum + k, k)) for k in range(maximum + 1)]


def _probabilities(k, maximum):
    return (0.0 if k == maximum else 0.5 if k == 0 else 0.25, 0.0 if k == 0 else 0.5 if k == maximum else 0.25)


def _sites(boundaries, minimum):
    return [max(0, b - a - 2 * minimum + 1) for a, b in zip(boundaries, boundaries[1:])]


def _propose(bounds, maximum, minimum, rng):
    k = len(bounds) - 2
    birth, death = _probabilities(k, maximum)
    draw = rng.random()
    if draw < birth:
        widths = _sites(bounds, minimum)
        available = sum(widths)
        if not available:
            return None
        position = int(rng.integers(available))
        i = 0
        while position >= widths[i]:
            position -= widths[i]
            i += 1
        cut = bounds[i] + minimum + position
        reverse = _probabilities(k + 1, maximum)[1]
        return "birth", i, bounds[: i + 1] + [cut] + bounds[i + 1 :], math.log(reverse * available / (birth * (k + 1)))
    if draw < birth + death:
        i = int(rng.integers(k))
        new = bounds[: i + 1] + bounds[i + 2 :]
        available = sum(_sites(new, minimum))
        reverse = _probabilities(k - 1, maximum)[0]
        return "death", i, new, math.log(reverse * k / (death * available))
    if k:
        # Two nearby breaks can straddle a sharp step, blocking either
        # single relocation under the minimum spacing. Move such pairs
        # jointly. Uniform pairs in the compressed span expand bijectively
        # to legal gaps, with the same flanking endpoints in reverse.
        if k > 1 and rng.random() < 0.4:
            i = int(rng.integers(k - 1))
            first = bounds[i] + minimum
            span = bounds[i + 3] - bounds[i] - 3 * minimum + 2
            a, b = sorted(rng.choice(span, size=2, replace=False).tolist())
            new = bounds.copy()
            new[i + 1 : i + 3] = [first + a, first + b + minimum - 1]
            return None if bounds == new else ("move", i, new, 0.0)
        i = int(rng.integers(k))
        lo, hi = bounds[i] + minimum, bounds[i + 2] - minimum
        if hi > lo:
            pos = int(rng.integers(lo, hi))
            new = bounds.copy()
            new[i + 1] = pos + (pos >= bounds[i + 1])
            return "move", i, new, 0.0
    return None


def _statistics(y, centre, kappa, cache):
    @lru_cache(maxsize=cache)
    def segment(a, b):
        # Centred, local sums avoid both cancellation in a difference of
        # squares and loss of small late values after a large first run.
        block = y[a:b]
        n = b - a
        denom = kappa + n
        with np.errstate(over="ignore", invalid="ignore"):
            average = block.mean(axis=0)
            mean = average * (n / denom) + centre * (kappa / denom)
            energy = ((block - average) ** 2).sum(axis=0) + (n * (kappa / denom)) * (average - centre) ** 2
        if not np.isfinite(energy).all() or not np.isfinite(mean).all():
            raise PalaeoError("invalid_series", "Rescale the series and prior to avoid numerical overflow")
        return mean, 1 / math.sqrt(denom), energy

    def statistics(bounds):
        means, scales, energy = zip(*(segment(a, b) for a, b in zip(bounds, bounds[1:])))
        return np.asarray(means), np.asarray(scales)[:, None], np.sum(energy, axis=0)

    return statistics


def _log_mass(stats, variance, kappa, locations):
    means, scales, energy = stats
    segments, d = means.shape
    return float(
        -0.5 * np.sum(energy / variance)
        + d * (np.log(scales).sum() + 0.5 * segments * math.log(kappa))
        - locations[segments - 1]
    )


def _chain(rng, y, locations, minimum, kappa, statistics, fixed, shape, steps, burn, signal, presence):
    n, d = y.shape
    bounds = [0, n]
    current = statistics(bounds)
    trace = np.empty(steps, dtype=int)
    variance_sum = np.zeros(d)
    unit = np.ones(d)
    attempts = {move: 0 for move in ("birth", "death", "move")}
    accepted = attempts.copy()
    for iteration in range(steps):
        # Both variance and partition updates integrate out the segment
        # means. The conditional-normal split Jacobian cancels exactly.
        variance = unit if fixed else (1 + 0.5 * current[2]) / rng.gamma(shape + n / 2, size=d)
        proposal = _propose(bounds, len(locations) - 1, minimum, rng)
        if proposal is not None:
            kind, _, new, logq = proposal
            attempts[kind] += 1
            proposed = statistics(new)
            diff = _log_mass(proposed, variance, kappa, locations) - _log_mass(current, variance, kappa, locations)
            ratio = diff + logq
            if not math.isfinite(ratio):
                raise PalaeoError("invalid_prior", "Nonfinite jump probability. Rescale data and priors.")
            # Always consume the same draw, even for ratios rounded to one.
            if rng.random() < math.exp(min(0.0, ratio)):
                accepted[kind] += 1
                bounds, current = new, proposed
        trace[iteration] = len(bounds) - 2
        if iteration >= burn:
            row = iteration - burn
            variance_sum += variance
            means = current[0] + current[1] * np.sqrt(variance) * rng.standard_normal(current[0].shape)
            for j, (a, b) in enumerate(zip(bounds, bounds[1:])):
                signal[row, a:b] = means[j]
            for pos in bounds[1:-1]:
                presence[row, pos - 1] = True
    return trace, variance_sum, attempts, accepted


def _mixing(draws):
    """Split R-hat and autocorrelation ESS for one scalar trace."""
    half = draws.shape[1] // 2
    split = np.vstack([draws[:, :half], draws[:, -half:]]).astype(float)
    within = np.var(split, axis=1, ddof=1).mean()
    pooled = within * (half - 1) / half + np.var(split.mean(axis=1), ddof=1)
    if within == 0:
        return 0.0, None
    centred = split - split.mean(axis=1, keepdims=True)
    spectra = np.fft.rfft(centred, n=2 * half, axis=1)
    covariance = np.fft.irfft(abs(spectra) ** 2, n=2 * half, axis=1)[:, :half].mean(axis=0) / half
    rho = 1 - (within - covariance) / pooled
    rho[0] = 1.0
    total = 0.0
    previous = math.inf
    for a, b in zip(rho[::2], rho[1::2]):
        previous = min(previous, a + b)
        if previous <= 0:
            break
        total += previous
    return float(split.size / max(1.0, 2 * total - 1)), math.sqrt(pooled / within)


@operation(
    domain="stratigraphy",
    summary="Infer shared changepoints with Bayesian reversible-jump MCMC",
    keywords=("Bayesian abrupt changes", "infer shared changepoints", "Gallagher", "piecewise means", "RJMCMC"),
    conventions=(
        "uniform count and conditional partition",
        "normal segment means",
        "empirical channel mean and population SD unless specified",
        "partition updates marginal over segment means",
        "independent channels",
        "break index counts rows before change",
        "equal-tailed latent mean intervals",
    ),
    variants=("noise",),
    plot="stratigraphy:break_posterior",
)
def changepoints(
    x: object,
    *,
    max_changes: int | None = None,
    min_length: int = 1,
    noise: Literal["inferred", "fixed"] = "inferred",
    noise_scale: object = None,
    prior_mean: object = None,
    mean_precision: float = 0.25,
    shape: float = 2.0,
    steps: int = 2000,
    burn: int = 500,
    chains: int = 4,
    credible: float = 0.95,
    seed: int | None = None,
):
    """Infer abrupt shifts in a vector or time-by-channel Measurements matrix.

    Defaults use each channel's empirical mean and population SD, with
    unit scale for constant channels. Override either in observation units.
    With fixed noise, noise_scale is the SD used throughout.
    Inferred channel variances have inverse-gamma(shape, noise_scale²)
    priors. Segment means are normal with variance noise variance divided
    by mean_precision. Steps include burn-in in each chain. Inspect count
    traces, acceptance, ESS and split R-hat before interpreting results.

    >>> import palaeokit as pk
    >>> r = pk.changepoints([0,1,0,4,5,4], max_changes=2, steps=100, burn=20, chains=2, seed=5)
    >>> round(float(sum(r.posterior_k)), 6)
    1.0
    """
    option(noise, ("inferred", "fixed"), "noise")
    table = _series_matrix(x)
    y = table.values
    n, d = y.shape
    if type(min_length) is not int or min_length < 1 or 2 * min_length > n:
        raise PalaeoError("invalid_length", "At least two minimum-length segments must fit")
    possible = n // min_length - 1
    maximum = min(10, possible) if max_changes is None else max_changes
    if type(maximum) is not int or not 1 <= maximum <= possible:
        raise PalaeoError("invalid_prior", "Choose a feasible positive maximum number of changes")
    if any(type(v) is not int for v in (chains, steps, burn)) or chains < 2 or burn < 0 or steps - burn < 8:
        raise PalaeoError("invalid_schedule", "Use at least two chains with eight retained steps each")
    kappa, shape, level = (_number(v, "prior or credible mass") for v in (mean_precision, shape, credible))
    if min(kappa, shape) <= 0 or not 0 < level < 1:
        raise PalaeoError("invalid_prior", "Positive scales, precision, shape and a probability in (0,1) are required")
    guard_work(steps * chains, "mcmc_steps", "MCMC iterations")
    draws = chains * (steps - burn)
    guard_work(steps * chains * (n * d + maximum) + maximum**2, "work_units", "posterior sampling and partition counts")
    cache = min(n * (n + 1) // 2, 8192)
    guard_bytes(32 * draws * n * d + 128 * steps * chains + (512 + 48 * d) * cache, "MCMC samples and posterior bands")
    z, centre, scale, constant = _standardize(y, prior_mean, noise_scale)
    signal = np.empty((chains, steps - burn, n, d))
    presence = np.zeros((chains, steps - burn, n - 1), bool)
    trace = np.empty((chains, steps), int)
    counts = np.zeros((3, 2), int)
    variance = np.zeros(d)
    stats = _statistics(z, np.zeros(d), kappa, cache)
    locations = _log_location_counts(n, maximum, min_length)
    rng = np.random.Generator(np.random.PCG64(used_seed(seed)))
    moves = ("birth", "death", "move")
    for i in range(chains):
        trace[i], total, proposed, accepted = _chain(
            rng,
            z,
            locations,
            min_length,
            kappa,
            stats,
            noise == "fixed",
            shape,
            steps,
            burn,
            signal[i],
            presence[i],
        )
        variance += total
        counts += np.array([[proposed[key], accepted[key]] for key in moves])
    kept = trace[:, burn:]
    probability = np.bincount(kept.ravel(), minlength=maximum + 1) / draws
    marginal = presence.mean(axis=(0, 1))
    ess, rhat = _mixing(kept)
    peak = int(marginal.argmax())
    peak_ess, peak_rhat = _mixing(presence[:, :, peak])
    low, high = np.quantile(signal.reshape(draws, n, d), [(1 - level) / 2, (1 + level) / 2], axis=0)
    mean = signal.mean(axis=(0, 1))
    notes = []
    if noise_scale is None and constant.any():
        notes.append(Diagnostic("constant_channel", "Unit noise scale used for constant channels",
                                {"channels": [k for k, flag in zip(table.columns, constant) if flag]}))
    if ess < 100 or rhat is None or rhat > 1.05:
        notes.append(
            Diagnostic("check_mixing", "Inspect counts. Low effective size, constant trace or split R-hat above 1.05.")
        )
    if peak_ess < 100 or peak_rhat is None or peak_rhat > 1.05:
        notes.append(Diagnostic("check_location_mixing", "Peak indicator has low or undefined mixing diagnostics"))
    position = np.arange(1, n + 1) if table.positions is None else np.asarray(table.positions.values)
    prior = dict(
        max_changes=maximum,
        min_length=min_length,
        mean=centre,
        empirical_mean=prior_mean is None,
        empirical_scale=noise_scale is None,
        precision=kappa,
        noise=noise,
        noise_scale=scale,
        shape=shape if noise == "inferred" else None,
    )
    proposed, accepted = counts.sum(axis=0)
    return Result(
        "changepoints",
        dict(
            steps=steps,
            burn=burn,
            chains=chains,
            draws=draws,
            prior=prior,
            posterior_k=probability,
            mean_k=kept.mean(),
            change_probability=marginal,
            gaps=np.arange(1, n),
            positions=position,
            labels=table.columns,
            observations=y,
            noise_variance=variance / draws * scale**2,
            expected=centre + mean * scale,
            lower=centre + low * scale,
            upper=centre + high * scale,
            credible=level,
            trace=trace,
            ess=ess,
            rhat=rhat,
            peak_gap=peak + 1,
            peak_ess=peak_ess,
            peak_rhat=peak_rhat,
            truncated=False,
            acceptance_rate=accepted / proposed if proposed else None,
            acceptance=Table({"proposed": counts[:, 0], "accepted": counts[:, 1]}, moves, "move"),
        ),
        diagnostics=notes,
        headline=("mean_k", "ess", "rhat", "acceptance_rate"),
    )
