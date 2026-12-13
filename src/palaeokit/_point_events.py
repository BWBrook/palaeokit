"""Point events in time or space after Cox & Lewis (1978), Prahl (1999),
Lutz (1985), and Hammer (PAST 5.4 pp. 225–226 and 235–236).

Condition on the event count. Parametric simulations are independent of
the normal approximations and condition on the same endpoints or window.
"""

import math
from numbers import Real

import numpy as np
from scipy.stats import norm

from ._data import Measurements, Container, vector
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work
from ._harmonics import _grid
from ._permute import check_permutations, monte_carlo_fields
from ._registry import operation, used_seed
from ._result import Result


def _sample(x, simulations, seed):
    if isinstance(x, Container) and not isinstance(x, Measurements):
        raise PalaeoError("wrong_kind", "Supply event positions as measurements")
    times = np.sort(vector(x))
    if len(times) < 3:
        raise PalaeoError("insufficient_samples", "Supply at least three individual events")
    if times[0] == times[-1]:
        raise PalaeoError("zero_span", "The event series must span a positive interval")
    if type(simulations) is not int or simulations < 0:
        raise PalaeoError("invalid_simulations", "Use a nonnegative integer number of simulations")
    if simulations:
        check_permutations(simulations)
    guard_work(len(times) * (1 + simulations), "work_units", "point simulations")
    guard_bytes(80 * len(times) * (1 + min(128, simulations)) + simulations * 16, "event times")
    notes = []
    if np.any(np.diff(times) == 0):
        notes.append(Diagnostic("coincident_events", "Ties retained. Continuous null models assume unrounded times"))
    return times, np.random.Generator(np.random.PCG64(used_seed(seed))) if simulations else None, notes


def _inference(z, n, simulations, rng, simulate):
    fields = dict(n=n, statistic=float(z), p_value=float(2 * norm.sf(abs(z))), exact=False, simulations=simulations)
    if simulations:
        hits = 0
        for i in range(0, simulations, 128):
            draws = simulate(rng, min(128, simulations - i))
            hits += int(np.sum(np.abs(draws) >= abs(z) - 1e-13))
        fields.update(
            p_simulated=(1 + hits) / (1 + simulations),
            count_extreme=hits,
            **monte_carlo_fields("monte_carlo", hits, simulations),
        )
    return fields


@operation(
    domain="stratigraphy",
    summary="Laplace intensity test for a trend in event rate",
    keywords=("trend in event rate", "Laplace intensity test", "Cox Lewis", "point events"),
    conventions=(
        "fixed window or half mean spacing on each side",
        "two-sided normal",
        "conditional uniform simulation",
    ),
)
def laplace_trend(x: object, *, window: object = None, simulations: int = 0, seed: int | None = None) -> Result:
    """Test constant point intensity against monotone change.

    Input unordered event times. Positive U means higher intensity later.
    Specify a known observation window for the classical test. If omitted
    the span is extended symmetrically by one mean wait in total. With
    simulated tails the estimated-window version fixes the two extremes.

    >>> import palaeokit as pk
    >>> pk.laplace_trend([2,1,3], window=[0,4]).statistic
    0.0
    """
    times, rng, notes = _sample(x, simulations, seed)
    n = len(times)
    scale = math.sqrt(12 * n)
    if window is None:
        margin = float(np.ptp(times)) / (2 * (n - 1))
        lo, hi = times[0] - margin, times[-1] + margin
        notes.append(Diagnostic("estimated_window", "Normal reference is approximate with an estimated window"))
    else:
        bounds = vector(window, "window")
        if len(bounds) != 2 or bounds[0] > times[0] or bounds[1] < times[-1]:
            raise PalaeoError("invalid_window", "Both bounds must enclose the event series")
        lo, hi = bounds
    z = scale * (((times - lo) / (hi - lo)).mean() - 0.5)

    def simulate(rng, m):
        if window is None:
            return scale * (1 - 1 / n) * (rng.random((m, n - 2)) - 0.5).sum(axis=1) / n
        return scale * (rng.random((m, n)).mean(axis=1) - 0.5)

    fields = _inference(z, n, simulations, rng, simulate)
    fields.update(window=[lo, hi], span=hi - lo, mean_time=times.mean())
    return Result("laplace_trend", fields, diagnostics=notes, headline=("statistic", "p_value"))


@operation(
    domain="stratigraphy",
    summary="Prahl event clustering test for exponential waiting times",
    keywords=("Prahl event clustering", "exponential waiting times", "stationary Poisson", "regularity"),
    conventions=("n−1 internal waits", "Prahl α=.189 β=.2427", "two-sided normal and optional exponential simulations"),
)
def prahl_test(x: object, *, simulations: int = 0, seed: int | None = None) -> Result:
    """Test exponential waiting times for a stationary sequence of events.

    Input the individual times in any order. Large M suggests clustering,
    small M suggests regular spacing. Use simulations for short series.
    A temporal trend also violates the stationary Poisson null.

    >>> import palaeokit as pk
    >>> pk.prahl_test([5,2,3,4,1]).m
    0.0
    """
    times, rng, notes = _sample(x, simulations, seed)
    waits = np.diff(times)
    n = len(waits)
    expected, se = math.exp(-1) - 0.189 / n, 0.2427 / math.sqrt(n)

    def statistic(v):
        return np.maximum(0.0, 1 - v / v.mean(axis=-1, keepdims=True)).mean(axis=-1)

    m = statistic(waits)
    z = (m - expected) / se

    def simulate(rng, reps):
        return (statistic(rng.exponential(size=(reps, n))) - expected) / se

    if n < 20:
        notes.append(Diagnostic("short_series", "The Prahl normal reference is asymptotic. Prefer simulated tails"))
    fields = _inference(z, len(times), simulations, rng, simulate)
    fields.update(m=m, n_waits=n, mean_wait=waits.mean(), expected=expected, se=se)
    return Result("prahl_test", fields, diagnostics=notes, headline=("m", "statistic", "p_value"))


def _phasors(times, periods):
    z = np.empty(len(periods), dtype=complex)
    width = max(1, 65536 // len(times))
    for i in range(0, len(z), width):
        cycles = times / periods[i : i + width, None]
        z[i : i + width] = np.exp(2j * np.pi * np.remainder(cycles, 1)).mean(axis=1)
    return z


@operation(
    domain="stratigraphy",
    summary="Lutz circular spectrum for periodicity of extinction events and other point series",
    keywords=("periodicity of extinction events", "Lutz circular spectrum", "Rayleigh", "event times"),
    conventions=(
        "unadjusted wraps",
        "phase in [0,P)",
        "conditional gamma spacings",
        "pointwise cutoff and maximum tail",
    ),
)
def event_spectrum(
    x: object, *, periods: object = None, shape: float = 1.0, simulations: int = 0, seed: int | None = None
) -> Result:
    """Wrap event times at trial periods and report mean resultant lengths.

    Periods default to mean spacing through a third of the total span.
    Optional gamma waiting-time simulations condition on span and count.
    Each pointwise 95% line ignores the search. The simulated peak p-value
    compares maxima across the same grid. Harmonics can mimic shorter periods.

    >>> import palaeokit as pk
    >>> pk.event_spectrum([1,5,9,13,17], periods=[3,4,5]).peak_period
    4.0
    """
    times, rng, notes = _sample(x, simulations, seed)
    if isinstance(shape, bool) or not isinstance(shape, Real) or not math.isfinite(shape) or shape <= 0:
        raise PalaeoError("invalid_shape", "Gamma shape must be positive and finite")
    n = len(times)
    span = np.ptp(times)
    if periods is None:
        if n < 5:
            raise PalaeoError("insufficient_samples", "Supply explicit periods for fewer than five events")
        periods = np.linspace(span / (n - 1), span / 3, 128)
    else:
        periods = _grid(periods, "periods")
    guard_work(n * len(periods) * (1 + simulations), "work_units", "event spectrum")
    guard_bytes((16 * simulations + 160) * len(periods) + 64 * max(n, min(n * len(periods), 65536)), "circular spectra")
    z = _phasors(times - times[0], periods)
    r = np.minimum(1.0, np.abs(z))
    phase = np.remainder(np.angle(z) / (2 * np.pi) * periods + np.remainder(times[0], periods), periods)
    phase[phase >= periods * (1 - 1e-14)] = 0.0
    if np.any(r < 1e-14):
        phase[r < 1e-14] = np.nan
        notes.append(Diagnostic("undefined_phase", "Zero resultant gives no mean phase"))
    i = int(np.argmax(r))
    fields = dict(
        n=n,
        periods=periods,
        magnitude=r,
        phase=phase,
        peak_period=periods[i],
        peak_r=r[i],
        simulations=simulations,
        shape=shape,
    )
    if simulations:
        distribution = np.empty((simulations, len(r)))
        for j in range(simulations):
            gaps = rng.dirichlet(np.full(n - 1, float(shape)))
            distribution[j] = abs(_phasors(np.r_[0.0, span * gaps.cumsum()], periods))
        hits = int(np.sum(distribution.max(axis=1) >= r[i] - 1e-13))
        fields.update(
            pointwise_95=np.quantile(distribution, 0.95, axis=0),
            simultaneous_95=np.quantile(distribution.max(axis=1), 0.95),
            p_value=(1 + hits) / (1 + simulations),
            count_extreme=hits,
            **monte_carlo_fields("monte_carlo", hits, simulations),
        )
    return Result("event_spectrum", fields, diagnostics=notes, headline=("peak_period", "peak_r"))
