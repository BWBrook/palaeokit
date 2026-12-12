"""Taxon ranges from ordered occurrence data: first and last appearances, range-through diversity,
classical confidence intervals on range end points, and origination and extinction rates."""

import math
from numbers import Real
from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Occurrences, as_container
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import Result, Table

OLDER = ("larger", "smaller")
OLDER_HELP = ("older='larger' when positions are depths or ages before present (larger is older); "
              "older='smaller' when they are bin numbers or calendar years that run forward in time")
ASSEMBLAGE = (Occurrences, Counts, Abundance)


def time_ordered(x, op, older):
    """(table, presence in time order oldest first, order) for a levels-by-taxa table with positions."""
    option(older, OLDER, "older")
    table = as_container(x, ASSEMBLAGE, op, "rows are levels or bins, columns are taxa")
    if table.positions is None:
        raise PalaeoError("missing_positions", f"{op} needs the positions (depth, age or bin number) of the levels",
                          hint="Attach them with set_positions(x, positions, name=..., unit=...) or positions= when declaring.")
    positions = np.asarray(table.positions.values, dtype=float)
    order = np.argsort(-positions if older == "larger" else positions, kind="stable")
    return table, np.asarray(table.values > 0)[order], order


def _restore(order, values):
    out = np.empty_like(values)
    out[order] = values
    return out


def _absent(table, present):
    absent = [taxon for taxon, flag in zip(table.taxa, present) if not flag]
    if not absent:
        return []
    return [{"code": "absent_taxa", "message": f"{len(absent)} taxa occur at no level and have no range",
             "details": {"taxon_ids": absent}}]


def first_last(presence):
    """Indices (in time order) of each taxon's oldest and youngest occurrence; -1 where absent."""
    present = presence.any(axis=0)
    n = presence.shape[0]
    first = np.where(present, np.argmax(presence, axis=0), -1)
    last = np.where(present, n - 1 - np.argmax(presence[::-1], axis=0), -1)
    return first, last, present


@operation(domain="stratigraphy", summary="First and last appearance, number of horizons and range length of each taxon",
           keywords=("range", "ranges", "first", "last", "appearance", "fad", "lad", "occurrence", "biostratigraphy",
                     "datum", "stratigraphic", "taxon"),
           conventions=("first appearance = oldest level with the taxon present; last appearance = youngest",
                        "horizons = number of levels where the taxon is present (cells > 0)",
                        "range length = |last - first| in position units; a taxon at one level has range 0",
                        "time direction is declared with older='larger' (depths, ages) or older='smaller' (bin numbers, years)"),
           variants=("older",), plot="stratigraphy:range_chart")
def ranges(x, *, older: Literal["larger", "smaller"]):
    """Observed stratigraphic range of every taxon in an ordered occurrence table.

    `x` is an Occurrences, Counts or Abundance table with levels as rows (carrying positions) and taxa
    as columns; any positive cell is an occurrence. `older` states which positions are older:
    "larger" for depths and ages before present, "smaller" for bin numbers or years running forward.
    Ranges are observed, not true, ranges; see `range_ci` for classical confidence intervals on the
    end points under uniform recovery.

    Fields: `ranges` (one row per taxon present: `first_appearance`, `last_appearance`, their sample
    IDs, `horizons`, `range_length`, `levels_spanned`), plus `positions` and `presence` for the range
    chart drawn by `.plot()`. Taxa present nowhere are listed in a diagnostic.

    >>> import palaeokit as pk
    >>> o = pk.occurrences([[1, 0], [1, 1], [0, 1]], taxa=["a", "b"], positions=[30, 20, 10])
    >>> r = pk.ranges(o, older="larger")
    >>> r.ranges["first_appearance"].tolist(), r.ranges["horizons"].tolist()
    ([30.0, 20.0], [2, 2])
    """
    table, presence, order = time_ordered(x, "ranges", older)
    positions = np.asarray(table.positions.values, dtype=float)[order]
    samples = np.asarray(table.samples, dtype=object)[order]
    first, last, present = first_last(presence)
    keep = np.flatnonzero(present)
    taxa = [table.taxa[j] for j in keep]
    rows = Table({"first_appearance": positions[first[keep]], "last_appearance": positions[last[keep]],
                  "first_sample": samples[first[keep]], "last_sample": samples[last[keep]],
                  "horizons": presence[:, keep].sum(axis=0), "range_length": np.abs(positions[last[keep]] - positions[first[keep]]),
                  "levels_spanned": last[keep] - first[keep] + 1}, index=taxa, index_name="taxon")
    return Result("ranges", {"ranges": rows, "older": older, "n_levels": len(table.samples), "n_taxa": len(taxa),
                             "positions": np.asarray(table.positions.values, dtype=float), "samples": table.samples,
                             "taxa": table.taxa, "presence": np.asarray(table.values > 0),
                             "position_name": table.positions.name, "position_unit": table.positions.unit},
                  warnings=table.warnings, diagnostics=_absent(table, present), headline=("ranges",))


def _lag(p, k):
    """Row i holds row i - k of p (k > 0: the older neighbour k bins back; k < 0: the younger), False off the ends."""
    out = np.zeros_like(p)
    if 0 < k < len(p):
        out[k:] = p[:-k]
    elif 0 < -k < len(p):
        out[:k] = p[-k:]
    return out


def boundary_counts(presence):
    """divDyn's per-bin taxon categories, in time order (oldest bin first)."""
    first, last, present = first_last(presence)
    n = presence.shape[0]
    bins = np.arange(n)[:, None]
    p = presence
    older1, older2, younger1, younger2 = (_lag(p, k) for k in (1, 2, -1, -2))
    f, l = first[None, :], last[None, :]
    alive = present[None, :]
    count = lambda mask: mask.sum(axis=1).astype(int)
    return {
        "through": count(alive & (f < bins) & (l > bins)),
        "originating": count(alive & (f == bins) & (l > bins)),
        "ending": count(alive & (f < bins) & (l == bins)),
        "singletons": count(alive & (f == bins) & (l == bins)),
        "sampled": count(p),
        "two_timers_lower": count(older1 & p),
        "two_timers_upper": count(p & younger1),
        "three_timers": count(older1 & p & younger1),
        "part_timers": count(older1 & ~p & younger1),
        "gap_fillers_upper": count(younger2 & older1 & ~younger1),
        "gap_fillers_lower": count(older2 & younger1 & ~older1),
    }


@operation(domain="stratigraphy", summary="Sampled-in-level and range-through richness, first and last appearances at each level",
           keywords=("range", "through", "diversity", "richness", "originations", "extinctions", "first", "last",
                     "appearances", "boundary", "crossers", "singletons", "stratigraphic", "time series"),
           conventions=("range-through assumption: a taxon is present at every level between its first and last appearance",
                        "range_through = singletons + first-only + last-only + through-ranging taxa (divDyn divRT)",
                        "first_appearances and last_appearances include single-level taxa (divDyn tOri + tSing, tExt + tSing)",
                        "rows keep table order; time direction is declared with older="),
           variants=("older",))
def range_through_diversity(x, *, older: Literal["larger", "smaller"], endpoint_adjusted: bool = False):
    """Richness at each level, observed and under the range-through assumption.

    `x` is an ordered levels-by-taxa occurrence table with positions (any positive cell is an
    occurrence); `older` declares which positions are older. For each level: `sampled` (taxa found
    there), `range_through` (taxa whose observed range includes the level), `first_appearances` and
    `last_appearances` (taxa whose oldest or youngest occurrence is there, single-level taxa
    included), `singletons` (taxa found only there) and `through` (taxa ranging beyond the level in
    both directions). Rows are in table order.

    >>> import palaeokit as pk
    >>> o = pk.occurrences([[1, 0, 0], [0, 1, 0], [1, 0, 1]], positions=[1, 2, 3])
    >>> pk.range_through_diversity(o, older="smaller").table["range_through"].tolist()
    [1, 2, 2]
    """
    table, presence, order = time_ordered(x, "range_through_diversity", older)
    c = boundary_counts(presence)
    columns = {"sampled": c["sampled"],
               "range_through": c["singletons"] + c["originating"] + c["ending"] + c["through"],
               "first_appearances": c["originating"] + c["singletons"], "last_appearances": c["ending"] + c["singletons"],
               "singletons": c["singletons"], "through": c["through"]}
    if endpoint_adjusted:
        columns["endpoint_adjusted"] = c["through"] + .5*(c["originating"]+c["ending"]) + c["singletons"]/3
    present = presence.any(axis=0)
    out = Table({"position": np.asarray(table.positions.values, dtype=float),
                 **{name: _restore(order, values) for name, values in columns.items()}},
                index=table.samples, index_name="sample")
    return Result("range_through_diversity", {"table": out, "older": older, "n_taxa": int(present.sum())},
                  warnings=table.warnings, diagnostics=_absent(table, present), headline=("table",))


def _log_ratio(numerator, denominator, bins, label, notes):
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.log(numerator / denominator)
    bad = ~np.isfinite(value)
    if bad.any():
        notes.append({"rate": label, "bins": [bins[i] for i in np.flatnonzero(bad)]})
        value[bad] = np.nan
    return value


def _finite_lengths(values, name):
    try:
        array = np.asanyarray(values)
    except (ValueError, TypeError) as exc:
        raise PalaeoError(f"invalid_{name}", f"{name} must be a regular numeric array") from exc
    if np.ma.is_masked(array) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise PalaeoError(f"invalid_{name}", f"{name} must contain finite real numbers")
    return array


@operation(domain="stratigraphy",
           summary="Origination and extinction rates per bin: Foote per-capita, Alroy three-timer or gap-filler",
           keywords=("turnover", "origination", "extinction", "rates", "foote", "per", "capita", "three", "timer",
                     "gap", "filler", "alroy", "divdyn", "boundary", "crossers", "macroevolution"),
           conventions=("rates are per bin unless divided by explicitly supplied positive bin durations",
                        "foote: extinction = -ln(Nbt / (Nbt + NbL)), origination = -ln(Nbt / (Nbt + NFt)) from range-through "
                        "boundary crossers; single-bin taxa excluded (Foote 2000; divDyn extPC, oriPC)",
                        "three_timer: multiply t2/t3 by sampling probability t3/(t3+part) before taking the log; "
                        "adjacent uses the next bin for extinction and previous for origination (divDyn), focal uses "
                        "the current bin (PAST); none gives raw divDyn ext3t/ori3t",
                        "gap_filler: extinction = ln((t2_lower + part) / (t3 + part + gf_upper)), origination = "
                        "ln((t2_upper + part) / (t3 + part + gf_lower)) (Alroy 2014; divDyn extGF, oriGF)",
                        "a rate whose ratio is 0/0, x/0 or 0 is reported as NaN, never as an infinity, and the bins are listed"),
           variants=("method", "older", "correction"),
           unreachable=tuple({"method": method, "correction": correction}
                             for method in ("foote", "gap_filler") for correction in ("adjacent", "focal", "none"))
                       + ({"method": "three_timer", "correction": None},))
def turnover(x, *, method: Literal["foote", "three_timer", "gap_filler"], older: Literal["larger", "smaller"],
             correction: Literal["adjacent", "focal", "none"] | None = None,
             durations: float | list[float] | None = None):
    """Origination and extinction rates in each time bin of an ordered occurrence table.

    `x` is an Occurrences, Counts or Abundance table with bins as rows (carrying positions) and taxa
    as columns; any positive cell is an occurrence. `older` declares which positions are older.
    `method` chooses "foote" (per-capita boundary-crosser rates), "three_timer" (Alroy 2008) or
    "gap_filler" (Alroy 2014). Three-timer sampling correction defaults to "adjacent" (divDyn's
    corrected rates); "focal" uses PAST's focal-bin sampling probability and "none" uses raw
    two-timer/three-timer ratios. Negative corrected rates are retained. Supply `durations` in
    input row order (or one common duration) for rates per time unit. Undefined rates are NaN,
    with the affected bins identified in a diagnostic.

    Fields: `table` (per bin in table order: `origination`, `extinction` and the taxon counts each
    method uses), `method`, `older`.

    >>> import palaeokit as pk
    >>> o = pk.occurrences([[1, 1, 0], [1, 1, 1], [1, 0, 1], [1, 0, 1]], positions=[1, 2, 3, 4])
    >>> r = pk.turnover(o, method="foote", older="smaller")
    >>> [round(v, 4) for v in r.table["extinction"].tolist()[1:3]]
    [0.6931, 0.0]
    """
    option(method, ("foote", "three_timer", "gap_filler"), "method")
    if method == "three_timer":
        correction = "adjacent" if correction is None else correction
        option(correction, ("adjacent", "focal", "none"), "correction")
    elif correction is not None:
        raise PalaeoError("invalid_option", "Sampling correction applies only to method='three_timer'")
    table, presence, order = time_ordered(x, "turnover", older)
    if len(table.samples) < 3:
        raise PalaeoError("insufficient_samples", "Turnover rates need at least three bins", bins=len(table.samples))
    c = boundary_counts(presence)
    bins = [table.samples[i] for i in order]
    notes = []
    if method == "foote":
        through = c["through"].astype(float)
        extinction = 0.0 - _log_ratio(through, through + c["ending"], bins, "extinction", notes)
        origination = 0.0 - _log_ratio(through, through + c["originating"], bins, "origination", notes)
        counts = {k: c[k] for k in ("through", "originating", "ending", "singletons")}
    elif method == "three_timer":
        t3 = c["three_timers"].astype(float)
        counts = {k: c[k] for k in ("two_timers_lower", "two_timers_upper", "three_timers", "part_timers")}
        seen = t3 + c["part_timers"]
        sampling = np.divide(t3, seen, out=np.full_like(t3, np.nan), where=seen > 0)
        counts["sampling_probability"] = sampling
        ext_scale = ori_scale = 1
        if correction == "focal":
            ext_scale = ori_scale = sampling
        elif correction == "adjacent":
            ext_scale, ori_scale = np.r_[sampling[1:], np.nan], np.r_[np.nan, sampling[:-1]]
        extinction = _log_ratio(c["two_timers_lower"] * ext_scale, t3, bins, "extinction", notes)
        origination = _log_ratio(c["two_timers_upper"] * ori_scale, t3, bins, "origination", notes)
    else:
        part = c["part_timers"]
        n = len(bins)
        upper, lower = c["gap_fillers_upper"].astype(float), c["gap_fillers_lower"].astype(float)
        upper[n - 2:] = np.nan  # gap-fillers need bin i + 2 (extinction) or bin i - 2 (origination), as in divDyn
        lower[:2] = np.nan
        c["gap_fillers_upper"], c["gap_fillers_lower"] = upper, lower
        extinction = _log_ratio((c["two_timers_lower"] + part).astype(float), c["three_timers"] + part + upper,
                                bins, "extinction", notes)
        origination = _log_ratio((c["two_timers_upper"] + part).astype(float), c["three_timers"] + part + lower,
                                 bins, "origination", notes)
        counts = {k: c[k] for k in ("two_timers_lower", "two_timers_upper", "three_timers", "part_timers",
                                    "gap_fillers_lower", "gap_fillers_upper")}
    columns = {"position": np.asarray(table.positions.values, dtype=float),
               "origination": _restore(order, origination), "extinction": _restore(order, extinction)}
    if durations is not None:
        dt = _finite_lengths(durations, "durations")
        if dt.shape not in ((), (len(bins),)) or np.any(dt <= 0):
            raise PalaeoError("invalid_durations", "Supply one finite, positive duration per input row or a common duration")
        columns["duration"] = np.broadcast_to(dt.astype(float), (len(bins),))
        columns["origination"] /= columns["duration"]
        columns["extinction"] /= columns["duration"]
    out = Table({**columns, **{name: _restore(order, values) for name, values in counts.items()}},
                index=table.samples, index_name="sample")
    diagnostics = [{"code": "undefined_rate", "message": "Rates whose defining ratio is 0/0, x/0 or 0 are NaN; edge bins "
                    "lack the neighbouring bins the estimator needs", "details": {"undefined": notes}}] if notes else []
    return Result("turnover", {"table": out, "method": method, "older": older, "correction": correction,
                               "per": "bin" if durations is None else "time_unit"},
                  warnings=table.warnings, diagnostics=diagnostics, headline=("table",))


def _single(confidence, h):
    return math.expm1(-math.log1p(-confidence) / (h - 1))


def _joint_confidence(alpha, h):
    return 1 - 2 * math.exp(-(h - 1) * math.log1p(alpha)) + math.exp(-(h - 1) * math.log1p(2 * alpha))


def _joint(confidence, h):
    from scipy.optimize import brentq
    low, high = _single(confidence, h), math.expm1(-math.log((1 - confidence) / 2) / (h - 1))
    if _joint_confidence(low, h) >= confidence:
        return low
    return brentq(lambda a: _joint_confidence(a, h) - confidence, low, high, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500)


def range_alpha(horizons, confidence, method):
    return _single(confidence, horizons) if method == "single_endpoint" else _joint(confidence, horizons)


def _gap_interval(gaps, quantile, confidence):
    """Equal-tail binomial coverage for the requested population gap quantile (Marshall 1994)."""
    from scipy.stats import binom
    ordered = np.sort(gaps)
    n = len(ordered)
    tail = (1 - confidence) / 2

    def lower_rank(p):
        k = int(binom.ppf(tail, n, p))
        cdf = binom.cdf(k, n, p)
        return k + int(cdf <= tail or math.isclose(cdf, tail, rel_tol=8 * np.finfo(float).eps))

    lo, hi = lower_rank(quantile), n + 1 - lower_rank(1 - quantile)
    return {"n_gaps": n, "lower_rank": lo, "upper_rank": hi, "extension_lower": ordered[lo - 1] if lo else 0.0,
            "extension_upper": ordered[hi - 1] if hi <= n else np.nan, "upper_unbounded": hi > n}


def _marshall(ranges, gaps, quantile, confidence):
    fields = {"method": "marshall", "quantile": quantile, "confidence": confidence}
    if ranges is None:
        if gaps is None:
            raise PalaeoError("invalid_gaps", "Supply observed gaps= or a ranges() result for Marshall's interval")
        values = _finite_lengths(gaps, "gaps")
        if values.ndim != 1 or not len(values) or (values < 0).any():
            raise PalaeoError("invalid_gaps", "Marshall's interval needs finite, non-negative gaps between successive finds",
                              hint="Supply gaps= or a ranges() result with measured horizon positions.")
        interval = _gap_interval(values, quantile, confidence)
        fields.update(interval)
        unbounded = bool(interval["upper_unbounded"])
    else:
        taxa = ranges.ranges.index
        present = np.asarray(ranges.presence)
        positions = np.asarray(ranges.positions)
        intervals = [_gap_interval(np.diff(np.sort(positions[present[:, j]])), quantile, confidence)
                     for j in np.flatnonzero(present.any(axis=0))]
        columns = {key: np.array([row[key] for row in intervals]) for key in
                   ("n_gaps", "lower_rank", "upper_rank", "extension_lower", "extension_upper", "upper_unbounded")}
        sign = 1 if ranges.older == "larger" else -1
        for which, direction in (("first", sign), ("last", -sign)):
            observed = ranges.ranges[f"{which}_appearance"]
            columns[f"{which}_appearance"] = observed
            columns[f"{which}_bound"] = observed + direction * columns["extension_upper"]
        fields["table"] = Table(columns, index=taxa, index_name="taxon")
        unbounded = any(row["upper_unbounded"] for row in intervals)
    diagnostics = [{"code": "unbounded_gap_interval",
                    "message": "Too few gaps for a finite upper bound at the requested quantile and confidence"}] if unbounded else []
    return Result("range_ci", fields, diagnostics=diagnostics,
                  headline=("table",) if ranges is not None else ("extension_lower", "extension_upper"))


@operation(domain="stratigraphy",
           summary="Uniform-recovery or distribution-free gap intervals on stratigraphic range endpoints",
           keywords=("confidence", "interval", "range", "strauss", "sadler", "marshall", "fad", "lad", "endpoint",
                     "extension", "horizons", "extinction", "stratigraphic"),
           conventions=("single_endpoint and total_range assume uniformly distributed fossiliferous horizons",
                        "alpha = extension / observed range; single_endpoint: alpha = (1 - C)^(-1/(H-1)) - 1, each end "
                        "considered in isolation",
                        "total_range: alpha solves C = 1 - 2(1 + alpha)^-(H-1) + (1 + 2 alpha)^-(H-1), both ends extended "
                        "by alpha * range jointly",
                        "formulas as given in the PAST 5.4 manual (Range confidence intervals), citing Strauss & Sadler "
                        "(1989) and Marshall (1990)",
                        "marshall: equal-tail binomial confidence limits on a population gap quantile, assuming "
                        "continuous sampling and a common continuous gap distribution with no stratigraphic trend (Marshall 1994)"),
           variants=("method",))
def range_ci(ranges=None, *, horizons: int | None = None, range_length: float | None = None, confidence: float = 0.95,
             method: Literal["single_endpoint", "total_range", "marshall", "solow"], gaps=None,
             quantile: float | None = None, occurrences=None):
    """Confidence intervals on the end points of an observed stratigraphic range.

    The two uniform-recovery methods assume H fossiliferous horizons are randomly distributed through the
    true range (Strauss & Sadler 1989; Marshall 1990). The interval is a fraction `alpha` of the
    observed range: "single_endpoint" gives the one-sided interval on the first (or the last)
    appearance considered in isolation, alpha = (1 - C)^(-1/(H-1)) - 1; "total_range" gives the
    extension applied to both ends that contains the whole true range with joint confidence C,
    found by solving C = 1 - 2(1 + alpha)^-(H-1) + (1 + 2 alpha)^-(H-1). Real horizons are rarely
    random (facies control, collecting effort), so treat the interval as a model-based bound.

    Pass either a `ranges()` result (an interval for every taxon, with extended end points in the
    older and younger directions) or `horizons` (H >= 2) and `range_length`. Taxa with one horizon
    have no interval and are NaN with a diagnostic.

    For "marshall" (1994), pass a `ranges()` result or the observed `gaps` between successive
    finds. `quantile` (default 0.95) names the population gap percentile giving the extension
    length for either endpoint separately. `confidence` controls the binomial interval for that
    percentile. Continuously sampled horizons must have independent gaps with a common continuous
    distribution. Rank 0 gives the physical lower bound of zero; rank N+1 flags an unbounded
    upper extension (NaN and `upper_unbounded=True`).

    >>> import palaeokit as pk
    >>> round(pk.range_ci(horizons=2, range_length=10.0, confidence=0.5, method="single_endpoint").alpha, 12)
    1.0
    """
    option(method, ("single_endpoint", "total_range", "marshall", "solow"), "method")
    if isinstance(confidence, bool) or not isinstance(confidence, Real) or not 0 < confidence < 1:
        raise PalaeoError("invalid_confidence", "confidence must be a number strictly between 0 and 1", confidence=confidence)
    confidence = float(confidence)
    if ranges is not None:
        if horizons is not None or range_length is not None or gaps is not None:
            raise PalaeoError("invalid_call", "A ranges() result already supplies the observed horizons")
        if not isinstance(ranges, Result) or ranges.operation != "ranges":
            raise PalaeoError("wrong_kind", "range_ci takes the result of ranges(x, older=...)",
                              hint="Or pass horizons= and range_length= for a single taxon.")
    if method == "solow":
        if any(v is not None for v in (horizons,range_length,gaps,quantile)) or ((ranges is None)==(occurrences is None)):
            raise PalaeoError("invalid_call","Solow bounds need either distinct occurrence positions or a ranges result")
        if occurrences is not None:
            from ._data import vector
            positions = np.unique(vector(occurrences,"occurrences"))
            if len(positions)<2:
                raise PalaeoError("insufficient_horizons","Solow bounds need two distinct horizons")
            scale = confidence/(1-confidence)
            return Result("range_ci",{"method":method,"confidence":confidence,"lower":positions[0]-scale*(positions[1]-positions[0]),
                          "upper":positions[-1]+scale*(positions[-1]-positions[-2]),"horizons":len(positions)},headline=("lower","upper"))
        rows = ranges.ranges
        first, last, single = [], [], []
        for taxon in rows.index:
            positions = np.sort(ranges.positions[ranges.presence[:,ranges.taxa.index(taxon)]])
            if len(positions)<2:
                single.append(taxon)
                first.append(math.nan)
                last.append(math.nan)
                continue
            lo = positions[0]-confidence/(1-confidence)*(positions[1]-positions[0])
            hi = positions[-1]+confidence/(1-confidence)*(positions[-1]-positions[-2])
            a,b = (hi,lo) if ranges.older=="larger" else (lo,hi)
            first.append(a)
            last.append(b)
        bounds = Table({"first_bound":first,"last_bound":last},index=rows.index,index_name="taxon")
        notes = [{"code":"single_horizon","message":"One horizon cannot estimate local endpoint spacing",
                  "details":{"taxon_ids":single}}] if single else []
        return Result("range_ci",{"method":method,"confidence":confidence,"table":bounds},diagnostics=notes,headline=("table",))
    if occurrences is not None:
        raise PalaeoError("invalid_call","occurrences applies only to Solow bounds")
    if method == "marshall":
        if horizons is not None or range_length is not None:
            raise PalaeoError("invalid_call", "A horizon count and range length do not determine the observed gaps",
                              hint="Supply gaps= or a ranges() result for the Marshall interval.")
        quantile = 0.95 if quantile is None else quantile
        if isinstance(quantile, bool) or not isinstance(quantile, Real) or not 0 < quantile < 1:
            raise PalaeoError("invalid_quantile", "quantile must be strictly between 0 and 1")
        return _marshall(ranges, gaps, float(quantile), confidence)
    if gaps is not None or quantile is not None:
        raise PalaeoError("invalid_call", "gaps and quantile apply only to method='marshall'")
    if ranges is not None:
        rows = ranges.ranges
        h = rows["horizons"].astype(int)
        alpha = np.array([range_alpha(int(k), confidence, method) if k >= 2 else math.nan for k in h])
        extension = alpha * rows["range_length"]
        sign = 1.0 if ranges.older == "larger" else -1.0
        table = Table({"horizons": h, "range_length": rows["range_length"], "alpha": alpha, "extension": extension,
                       "first_appearance": rows["first_appearance"], "first_bound": rows["first_appearance"] + sign * extension,
                       "last_appearance": rows["last_appearance"], "last_bound": rows["last_appearance"] - sign * extension},
                      index=rows.index, index_name="taxon")
        single = [taxon for taxon, k in zip(rows.index, h) if k < 2]
        diagnostics = [{"code": "single_horizon", "message": f"{len(single)} taxa occur at one horizon; no interval",
                        "details": {"taxon_ids": single}}] if single else []
        return Result("range_ci", {"table": table, "confidence": confidence, "method": method}, diagnostics=diagnostics,
                      headline=("table",))
    if isinstance(horizons, bool) or not isinstance(horizons, (int, np.integer)) or horizons < 2:
        raise PalaeoError("insufficient_horizons", "A range confidence interval needs at least two horizons",
                          hint="With one horizon the observed range is zero and the interval is undefined.", horizons=horizons)
    if isinstance(range_length, bool) or not isinstance(range_length, Real) or not math.isfinite(range_length) or range_length < 0:
        raise PalaeoError("invalid_numeric", "range_length must be a finite non-negative number", range_length=range_length)
    alpha = range_alpha(int(horizons), confidence, method)
    return Result("range_ci", {"alpha": alpha, "extension": alpha * float(range_length), "horizons": int(horizons),
                               "range_length": float(range_length), "confidence": confidence, "method": method},
                  headline=("alpha", "extension"))
