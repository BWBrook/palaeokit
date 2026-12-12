"""Alpha diversity of assemblages, one index per function, each convention named."""

import math
from typing import Literal

import numpy as np

from ._data import Abundance, Counts, Occurrences, as_container, require_nonempty
from ._errors import PalaeoError, option
from ._registry import operation, used_seed
from ._result import Result, Table

WEIGHTS = (Counts, Abundance)


def sample_table(x, op, allowed=WEIGHTS, why=None):
    """The validated container behind an index call (a single sequence is one sample)."""
    table = as_container(x, allowed, op, why)
    require_nonempty(table, op)
    return table


def index_result(op, table, values, conventions=(), extra=None):
    """Standard result of a per-sample index: values aligned to samples, a table, and `value` for one sample."""
    values = np.asarray(values)
    totals = table.values.sum(axis=1)
    total_name = "total" if isinstance(table, Counts) else "richness_total" if isinstance(table, Occurrences) else "weight_sum"
    fields = {"index": op, "samples": table.samples, "values": values,
              "table": Table({total_name: totals, op: values}, index=table.samples, index_name="sample"),
              **(extra or {})}
    if len(table.samples) == 1:
        fields["value"] = values[0].item()
    diagnostics = []
    if isinstance(table, Counts) and len(set(totals.tolist())) > 1:
        diagnostics.append({"code": "unstandardised_effort",
                            "message": "Observed, unstandardised index; unequal totals can confound comparisons through sampling "
                                       "effort (see rarefy, coverage, sqs)",
                            "details": {"min_total": int(totals.min()), "max_total": int(totals.max())}})
    if isinstance(table, Abundance):
        diagnostics.append({"code": "no_sampling_model",
                            "message": "Abundance weights carry no specimen counts: the index describes normalised weights and "
                                       "no sampling-effort correction is possible", "details": {}})
    return Result(op, fields, warnings=table.warnings, diagnostics=diagnostics, headline=("value",) if "value" in fields else ("table",))


@operation(domain="diversity", summary="Taxon richness: number of taxa present in each sample",
           keywords=("richness", "taxa", "species", "number", "S", "alpha"), plot=None)
def richness(x):
    """Number of taxa with a positive value in each sample.

    Accepts counts, abundances or occurrences. Observed richness depends on sample size; see `rarefy`,
    `chao1` and `sqs` for standardised or estimated richness.

    >>> import palaeokit as pk
    >>> pk.richness(pk.counts([[10, 5, 0, 1], [3, 0, 0, 0]])).values.tolist()
    [3, 1]
    """
    table = sample_table(x, "richness", (Counts, Abundance, Occurrences))
    return index_result("richness", table, np.count_nonzero(table.values, axis=1))


def _proportions(row):
    row = np.asarray(row, dtype=float)
    return row / row.sum()


@operation(domain="diversity", summary="Shannon entropy H' = -sum p ln p of each sample",
           keywords=("shannon", "wiener", "entropy", "H", "alpha", "evenness"),
           conventions=("natural logarithm", "plug-in estimate with p = n_i / N (no bias correction)"))
def shannon(x):
    """Shannon entropy H' = -sum p_i ln p_i of each sample (natural logarithm, plug-in estimate).

    Accepts counts or abundances; works on a single sample. `hill(x, q=1)` gives exp(H').

    >>> import palaeokit as pk
    >>> round(float(pk.shannon([10, 10])), 6)
    0.693147
    """
    table = sample_table(x, "shannon")
    values = []
    for row in table.values:
        proportions = _proportions(row)
        positive = proportions[proportions > 0]
        values.append(float(-np.sum(positive * np.log(positive))))
    return index_result("shannon", table, values)


@operation(domain="diversity", summary="Simpson index in a named form: Gini-Simpson 1-D, dominance D, or inverse 1/D",
           keywords=("simpson", "gini", "dominance", "inverse", "alpha", "evenness"), variants=("form",),
           conventions=("D = sum p_i^2 with p = n_i / N (plug-in, not the unbiased n(n-1) form)",
                        "gini_simpson = 1 - D (PAST 'Simpson', vegan 'simpson'); dominance = D (PAST 'Dominance'); "
                        "inverse = 1/D (vegan 'invsimpson')"))
def simpson(x, form: Literal["gini_simpson", "dominance", "inverse", "unbiased"] = "gini_simpson"):
    """Simpson's index of each sample in the named form.

    With D = sum p_i^2: `gini_simpson` is 1 - D (what PAST and vegan call "Simpson"), `dominance` is D,
    and `inverse` is 1/D. All use the plug-in proportions p = n_i / N.

    >>> import palaeokit as pk
    >>> float(pk.simpson([5, 5])), float(pk.simpson([5, 5], form="inverse"))
    (0.5, 2.0)
    """
    option(form, ("gini_simpson", "dominance", "inverse", "unbiased"), "form")
    table = sample_table(x, "simpson", (Counts,) if form == "unbiased" else WEIGHTS)
    values = []
    for row in table.values:
        if form == "unbiased":
            n = sum(map(int, row))
            if n < 2:
                raise PalaeoError("insufficient_specimens", "An unbiased pair estimate needs two individuals")
            values.append(1 - sum(int(v)*(int(v)-1) for v in row)/(n*(n-1)))
            continue
        proportions = _proportions(row)
        dominance = np.sum(proportions**2)
        values.append(float(1 - dominance) if form == "gini_simpson" else float(dominance) if form == "dominance"
                      else float(1 / dominance))
    return index_result("simpson", table, values, extra={"form": form})


# ---------------------------------------------------------------------------------------------------------------------
# Count-based estimators, dominance, Hill numbers and the multi-index table

COUNTS_WHY = "this estimator uses singletons, doubletons or the number of individuals, which proportions do not record"
RARE_THRESHOLD = 10
CHAO1_FORMS = ("bias_corrected", "classic")


def _positive_ints(row):
    return [int(v) for v in row if v]


def _fisher_alpha_row(n, s):
    """Root a of S = a ln(1 + N/a); inf when every specimen is a different taxon (S = N)."""
    from scipy.optimize import brentq
    if s >= n:
        return math.inf
    g = lambda a: a * math.log1p(n / a) - s  # noqa: E731  (increasing in a, from 0 to N)
    low, high = 1e-12, max(1.0, float(s))
    while g(high) <= 0:
        high *= 2.0
    return float(brentq(g, low, high, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500))


@operation(domain="diversity", summary="Fisher's alpha of each sample: the log-series parameter with S = a ln(1 + N/a)",
           keywords=("fisher", "alpha", "log-series", "logseries", "diversity", "williams", "corbet"),
           conventions=("alpha solves S = alpha * ln(1 + N/alpha) for observed richness S and N individuals (Fisher et al. 1943)",
                        "solved by Brent's method to machine precision; S = N (all singletons) has no finite root and gives inf"))
def fisher_alpha(x):
    """Fisher's alpha, the parameter of the log-series distribution fitted to each sample.

    Solves S = alpha ln(1 + N/alpha) for the observed richness S and number of individuals N. It is
    fairly insensitive to sample size when the log-series fits, but meaningless when it does not.
    Needs integer counts. When every individual belongs to a different taxon (S = N) the root is
    unbounded; the value is inf and a warning says so.

    >>> import palaeokit as pk
    >>> round(float(pk.fisher_alpha([20, 30, 15, 12])), 6)
    0.895767
    """
    table = sample_table(x, "fisher_alpha", (Counts,), COUNTS_WHY)
    values, unbounded = [], []
    for sample_id, row in zip(table.samples, table.values):
        positive = _positive_ints(row)
        value = _fisher_alpha_row(sum(positive), len(positive))
        if math.isinf(value):
            unbounded.append(sample_id)
        values.append(value)
    result = index_result("fisher_alpha", table, values)
    if not unbounded:
        return result
    warning = {"code": "fisher_alpha_unbounded", "message": "Every individual is a different taxon (S = N), so Fisher's alpha "
               "has no finite value; reported as inf", "details": {"sample_ids": unbounded}}
    return Result("fisher_alpha", result.fields, [*result.warnings, warning], result.diagnostics, result.headline)


@operation(domain="diversity", summary="Berger-Parker dominance: share of the most abundant taxon in each sample",
           keywords=("berger", "parker", "dominance", "dominant", "max", "evenness"),
           conventions=("d = max_i p_i with p = x_i / sum(x) (Berger & Parker 1970); 1/d is the Hill number of order infinity",))
def berger_parker(x):
    """Berger-Parker dominance: the proportion of the sample belonging to its most abundant taxon.

    Accepts counts or abundances (it uses proportions only). Ranges from 1/S to 1.

    >>> import palaeokit as pk
    >>> float(pk.berger_parker([6, 3, 1]))
    0.6
    """
    table = sample_table(x, "berger_parker")
    values = [float(np.max(row) / np.sum(row)) for row in np.asarray(table.values, dtype=float)]
    return index_result("berger_parker", table, values)


def _chao1_row(positive, form, small_sample=True):
    n, s, f1, f2 = sum(positive), len(positive), positive.count(1), positive.count(2)
    factor = (n - 1) / n if small_sample else 1.0
    if form == "bias_corrected":
        return s + factor * f1 * (f1 - 1) / (2 * (f2 + 1))
    if f2 > 0:
        return s + factor * f1 * f1 / (2 * f2)
    return s + factor * f1 * (f1 - 1) / 2


@operation(domain="diversity", summary="Chao1 estimated total richness of each sample, in a named bias-corrected or classic form",
           keywords=("chao", "chao1", "richness estimator", "estimated richness", "singletons", "doubletons", "unseen species"),
           variants=("form", "small_sample"),
           conventions=("bias_corrected: S + ((n-1)/n) f1 (f1-1) / (2 (f2+1)) (PAST manual 'unbiased' form)",
                        "classic: S + ((n-1)/n) f1^2 / (2 f2); with f2 = 0, S + ((n-1)/n) f1 (f1-1) / 2 (PAST manual)",
                        "small_sample=False omits the (n-1)/n factor; the bias_corrected result then matches vegan::estimateR"))
def chao1(x, form: Literal["bias_corrected", "classic"] = "bias_corrected", *, small_sample: bool = True):
    """Chao1 lower-bound estimate of total richness from singletons (f1) and doubletons (f2).

    `form="bias_corrected"` is S + ((n-1)/n) f1(f1-1)/(2(f2+1)), finite whatever the counts;
    `form="classic"` is S + ((n-1)/n) f1^2/(2 f2), falling back to S + ((n-1)/n) f1(f1-1)/2 when there
    are no doubletons. Both include PAST's small-sample factor (n-1)/n by default.
    Set `small_sample=False` to omit it; the bias-corrected form then matches vegan's `estimateR`.
    Needs integer counts. Fields add `small_sample`, `f1` and `f2`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[1, 1, 2, 5, 9]])
    >>> round(float(pk.chao1(c)), 4), round(float(pk.chao1(c, form="classic")), 4)
    (5.4722, 6.8889)
    """
    option(form, CHAO1_FORMS, "form")
    if not isinstance(small_sample, bool):
        raise PalaeoError("invalid_option", "small_sample must be True (PAST correction) or False")
    table = sample_table(x, "chao1", (Counts,), COUNTS_WHY)
    rows = [_positive_ints(row) for row in table.values]
    values = [_chao1_row(row, form, small_sample) for row in rows]
    return index_result("chao1", table, values, extra={"form": form, "small_sample": small_sample,
                        "f1": np.asarray([r.count(1) for r in rows]), "f2": np.asarray([r.count(2) for r in rows])})


def _ace_row(positive):
    """(ACE, reason) with reason None, 'no_rare_taxa' or 'ace_undefined'."""
    rare = [v for v in positive if v <= RARE_THRESHOLD]
    s_abund = len(positive) - len(rare)
    if not rare:
        return float(s_abund), "no_rare_taxa"
    n_rare, f1 = sum(rare), rare.count(1)
    c_ace = 1 - f1 / n_rare
    if c_ace == 0:
        return math.nan, "ace_undefined"
    frequency = [rare.count(k) for k in range(1, RARE_THRESHOLD + 1)]
    weighted = sum(k * (k - 1) * a for k, a in zip(range(1, RARE_THRESHOLD + 1), frequency))
    gamma = weighted * len(rare) / (c_ace * n_rare * (n_rare - 1)) - 1
    return s_abund + len(rare) / c_ace + max(gamma, 0) * f1 / c_ace, None


@operation(domain="diversity", summary="ACE abundance-based coverage estimator of total richness (rare threshold 10)",
           keywords=("ace", "abundance coverage estimator", "chao", "lee", "richness estimator", "estimated richness", "unseen"),
           conventions=("Chao & Lee (1992) as vegan::estimateR: rare taxa have at most 10 individuals; C = 1 - f1/N_rare; "
                        "gamma^2 = max(S_rare/C * sum k(k-1) f_k / (N_rare (N_rare - 1)) - 1, 0); "
                        "ACE = S_abund + S_rare/C + f1/C * gamma^2",
                        "no rare taxa: ACE = S_abund = S (vegan gives NaN)",
                        "every rare individual a singleton (C = 0): undefined, NaN with a warning (vegan gives NaN)"))
def ace(x):
    """Abundance-based Coverage Estimator of total richness (Chao & Lee 1992), as `vegan::estimateR`.

    Taxa with at most 10 individuals are "rare"; the estimate inflates the rare richness by the
    estimated coverage of the rare part and its coefficient of variation. When a sample has no rare
    taxa the estimate is the observed richness (diagnostic `no_rare_taxa`). When every rare
    individual is a singleton, coverage of the rare part is zero and ACE is undefined: the value is
    NaN and the warning `ace_undefined` names the sample. Needs integer counts.

    >>> import palaeokit as pk
    >>> round(float(pk.ace([1, 2])), 10)
    3.0
    """
    table = sample_table(x, "ace", (Counts,), COUNTS_WHY)
    values, reasons = [], {"no_rare_taxa": [], "ace_undefined": []}
    for sample_id, row in zip(table.samples, table.values):
        value, reason = _ace_row(_positive_ints(row))
        values.append(value)
        if reason:
            reasons[reason].append(sample_id)
    result = index_result("ace", table, values)
    warnings, diagnostics = list(result.warnings), list(result.diagnostics)
    if reasons["ace_undefined"]:
        warnings.append({"code": "ace_undefined", "message": "Every rare individual is a singleton, so the coverage of the rare "
                         "taxa is zero and ACE is undefined; reported as NaN", "details": {"sample_ids": reasons["ace_undefined"]}})
    if reasons["no_rare_taxa"]:
        diagnostics.append({"code": "no_rare_taxa", "message": "No taxon has 10 or fewer individuals; ACE equals observed richness",
                            "details": {"sample_ids": reasons["no_rare_taxa"]}})
    return Result("ace", result.fields, warnings, diagnostics, result.headline)


def _hill_row(proportions, q):
    p = proportions[proportions > 0]
    if q == 0:
        return float(len(p))
    if q == 1:
        return float(np.exp(-np.sum(p * np.log(p))))
    if math.isinf(q):
        return float(1 / np.max(p))
    return float(np.sum(p**q) ** (1 / (1 - q)))


def _orders(q):
    if isinstance(q, np.ndarray):
        q = q.tolist()
    orders = [q] if isinstance(q, (int, float)) and not isinstance(q, bool) else list(q) if isinstance(q, (list, tuple)) else None
    if not orders or any(isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0 for v in orders):
        raise PalaeoError("invalid_option", "q must be a non-negative number or a nonempty sequence of them (inf allowed)")
    if len(set(orders)) != len(orders):
        raise PalaeoError("invalid_option", "Orders q must be distinct")
    return [float(v) for v in orders]


def _q_label(q):
    return "q_inf" if math.isinf(q) else f"q{q:g}"


@operation(domain="diversity", summary="Hill numbers (effective numbers of taxa) of order q, or a diversity profile over several q",
           keywords=("hill", "effective number", "true diversity", "renyi", "profile", "order q", "diversity profile", "alpha"),
           conventions=("D_q = (sum p_i^q)^(1/(1-q)) with plug-in p = x_i/N; D_0 = S, D_1 = exp(H') (natural log), "
                        "D_2 = 1/sum p_i^2, D_inf = 1/max p_i (as vegan::renyi(hill = TRUE))",),
           plot="diversity:hill_profile")
def hill(x, q: float | tuple[float, ...] | list[float] = (0, 1, 2), *, ci: float | None = None,
         n_boot: int = 999, seed: int | None = None):
    """Hill numbers: the effective number of equally common taxa, of order q.

    q = 0 is richness, q = 1 the exponential of Shannon entropy, q = 2 the inverse Simpson index;
    larger q discounts rare taxa more. Pass one q for a per-sample index, or several (the default
    0, 1, 2) for a diversity profile; `math.inf` gives 1/max p. Plug-in estimates from the observed
    proportions, so they depend on sample size; accepts counts or abundances.

    Fields: `q`, `profile` (samples by orders, columns `q0`, `q1`, ...), and for one q `values`
    and `table`.

    >>> import palaeokit as pk
    >>> pk.hill([1, 2, 3], q=(0, 1, 2)).profile.values[0].round(4).tolist()
    [3.0, 2.7495, 2.5714]
    """
    orders = _orders(q)
    table = sample_table(x, "hill", (Counts,) if ci is not None else WEIGHTS)
    proportions = np.asarray(table.values, dtype=float)
    proportions = proportions / proportions.sum(axis=1)[:, None]
    matrix = np.asarray([[_hill_row(row, order) for order in orders] for row in proportions])
    profile = Table({_q_label(order): matrix[:, k] for k, order in enumerate(orders)}, index=table.samples, index_name="sample")
    extra = {"q": np.asarray(orders), "profile": profile}
    if ci is not None:
        from ._errors import guard_bytes
        from ._permute import check_permutations
        check_permutations(n_boot)
        if not 0 < ci < 1:
            raise PalaeoError("invalid_confidence", "ci must be inside (0,1)")
        guard_bytes(8*n_boot*len(orders), "Hill profile bootstrap")
        rng = np.random.default_rng(used_seed(seed))
        lo, hi = [], []
        for counts, p in zip(table.values, proportions):
            draws = np.empty((n_boot,len(orders)))
            for i in range(n_boot):
                probs = rng.multinomial(int(counts.sum()),p)/counts.sum()
                draws[i] = [_hill_row(probs,order) for order in orders]
            lower,upper = np.quantile(draws,[(1-ci)/2,(1+ci)/2],axis=0)
            lo.append(lower)
            hi.append(upper)
        extra.update(lower=np.asarray(lo),upper=np.asarray(hi),ci=ci,n_boot=n_boot)
    if len(orders) == 1:
        return index_result("hill", table, matrix[:, 0], extra=extra)
    result = index_result("hill", table, matrix[:, 0], extra=extra)
    fields = {key: value for key, value in result.fields.items() if key not in {"values", "table", "value"}}
    return Result("hill", fields, result.warnings, result.diagnostics, ("profile",))


# Index name -> (row function on positive integer counts or proportions, needs counts)
def _row_index(name, row):
    row = np.asarray(row, dtype=float)
    p = row / row.sum()
    positive = p[p > 0]
    if name == "richness":
        return float(np.count_nonzero(row))
    if name == "shannon":
        return float(-np.sum(positive * np.log(positive)))
    if name in {"gini_simpson", "dominance", "inverse_simpson"}:
        d = float(np.sum(p**2))
        return 1 - d if name == "gini_simpson" else d if name == "dominance" else 1 / d
    if name == "berger_parker":
        return float(np.max(row) / np.sum(row))
    if name.startswith("hill_"):
        return _hill_row(p, float(name[5:]))
    if name in EXTRA_INDICES:
        from scipy.special import gammaln
        n,s = float(np.sum(row)),len(positive)
        h = -float(positive @ np.log(positive))
        if name == "margalef":
            return (s-1)/math.log(n) if n>1 else math.nan
        if name == "menhinick":
            return s/math.sqrt(n)
        if name == "pielou_j":
            return h/math.log(s) if s>1 else math.nan
        if name == "buzas_gibson":
            return math.exp(h)/s
        if name == "brillouin":
            return (gammaln(n+1)-gammaln(row+1).sum())/n
        f1,f2,f3,f4 = [np.count_nonzero(row==k) for k in (1,2,3,4)]
        if name == "squares":
            return s+f1**2*(row@row)/(n**2-f1*s) if n**2>f1*s else math.inf
        if name == "ichao1":
            chao = _chao1_row([int(k) for k in row if k], "classic")
            if n<=3 or not f3:
                return chao
            ratio = f3/max(f4,1)
            return chao+(n-3)/(4*n)*ratio*max(0.,f1-(n-3)/(2*(n-1))*f2*ratio)
        coverage = 1-f1/n
        if not coverage:
            return math.nan
        adjusted = positive*coverage
        with np.errstate(divide="ignore"):
            detected = -np.expm1(n*np.log1p(-adjusted))
        return float(-np.sum(adjusted*np.log(adjusted)/detected))
    ints = [int(v) for v in row if v]
    if name == "fisher_alpha":
        return _fisher_alpha_row(sum(ints), len(ints))
    if name == "chao1":
        return _chao1_row(ints, "bias_corrected")
    if name == "chao1_classic":
        return _chao1_row(ints, "classic")
    return _ace_row(ints)[0]


EXTRA_INDICES = ("squares", "ichao1", "margalef", "menhinick", "pielou_j", "buzas_gibson", "brillouin", "chao_shen")
INDICES = ("richness", "shannon", "gini_simpson", "dominance", "inverse_simpson", "berger_parker", "hill_1", "hill_2",
           "fisher_alpha", "chao1", "chao1_classic", "ace", *EXTRA_INDICES)
COUNT_INDICES = {"fisher_alpha", "chao1", "chao1_classic", "ace", "margalef", "menhinick", "brillouin",
                 "ichao1", "squares", "chao_shen"}


def _point_values(name, table):
    """Point estimates from the single-index operations, so the table agrees with them exactly."""
    if name in EXTRA_INDICES:
        return [_row_index(name, row) for row in table.values]
    if name == "richness":
        return richness.operation.kernel(table).values
    if name == "shannon":
        return shannon.operation.kernel(table).values
    if name in {"gini_simpson", "dominance", "inverse_simpson"}:
        return simpson.operation.kernel(table, form={"inverse_simpson": "inverse"}.get(name, name)).values
    if name == "berger_parker":
        return berger_parker.operation.kernel(table).values
    if name.startswith("hill_"):
        return hill.operation.kernel(table, q=float(name[5:])).values
    if name == "fisher_alpha":
        return fisher_alpha.operation.kernel(table).values
    if name in {"chao1", "chao1_classic"}:
        return chao1.operation.kernel(table, form="classic" if name == "chao1_classic" else "bias_corrected").values
    return ace.operation.kernel(table).values


@operation(domain="diversity", summary="Table of chosen diversity indices per sample, with optional seeded bootstrap intervals",
           keywords=("diversity", "indices", "alpha", "table", "bootstrap", "confidence interval", "summary", "shannon",
                     "simpson", "richness", "chao1", "fisher"),
           conventions=("each column equals the single-index operation of the same name (gini_simpson, dominance and "
                        "inverse_simpson are simpson forms; hill_1 and hill_2 are Hill numbers; chao1 is bias-corrected)",
                        "bootstrap: each sample's N individuals are redrawn from a multinomial with its observed proportions "
                        "(as PAST), n_boot times; the interval is the percentile interval (numpy linear quantiles), "
                        "uncentred, so richness-type intervals sit at or below the observed value"))
def diversity(x, indices: tuple[str, ...] | list[str] = ("richness", "shannon", "gini_simpson"), *, ci: float | None = None,
              n_boot: int = 999, interval: Literal["bootstrap","analytical"] = "bootstrap", seed: int | None = None):
    """One table of several diversity indices per sample, optionally with bootstrap percentile intervals.

    `indices` chooses columns from: richness, shannon, gini_simpson, dominance, inverse_simpson,
    berger_parker, hill_1, hill_2, fisher_alpha, chao1 (bias-corrected), chao1_classic, ace,
    squares, ichao1, margalef, menhinick, pielou_j, buzas_gibson, brillouin and chao_shen.
    Use `interval="analytical"` with a confidence level for Shannon, Gini–Simpson, dominance,
    Fisher alpha or either Chao1 estimator. With the default bootstrap and `ci=0.95`, each sample's individuals are
    resampled `n_boot` times from a multinomial with the observed proportions and the 2.5% and 97.5%
    percentiles are added as `<index>_lower` and `<index>_upper`. The resampling cannot create unseen
    taxa, so intervals for richness-like indices are biased low; read them as sampling variability of
    the observed index, not as an interval for the true value. Bootstrap intervals and count-based
    indices need integer counts.

    >>> import palaeokit as pk
    >>> c = pk.counts([[10, 5, 1], [4, 4, 4]], samples=["a", "b"])
    >>> t = pk.diversity(c, ("richness", "shannon")).table
    >>> t["richness"].tolist(), t["shannon"].round(4).tolist()
    ([3, 3], [0.8305, 1.0986])
    """
    names = list(indices) if isinstance(indices, (list, tuple)) else None
    if not names or any(not isinstance(name, str) or name not in INDICES for name in names) or len(set(names)) != len(names):
        raise PalaeoError("invalid_option", f"indices must be distinct names from: {', '.join(INDICES)}")
    needs_counts = ci is not None or any(name in COUNT_INDICES for name in names)
    table = sample_table(x, "diversity", (Counts,) if needs_counts else WEIGHTS,
                         "bootstrap intervals and count-based estimators need specimen counts" if needs_counts else None)
    columns = {name: np.asarray(_point_values(name, table)) for name in names}
    warnings, diagnostics = list(table.warnings), []
    for name in set(names).intersection(EXTRA_INDICES):
        if not np.isfinite(columns[name]).all():
            warnings.append({"code": "undefined_index", "message": f"{name} is undefined or unbounded at this sampling boundary",
                             "details":{"index":name}})
    for name in ("fisher_alpha", "ace"):
        if name in columns and not np.all(np.isfinite(columns[name])):
            warnings.append({"code": f"{name}_{'unbounded' if name == 'fisher_alpha' else 'undefined'}",
                             "message": f"{name} is not finite for some samples; see the single-index operation for the reason",
                             "details": {"sample_ids": [s for s, v in zip(table.samples, columns[name]) if not math.isfinite(v)]}})
    fields = {"indices": tuple(names), "ci": ci}
    option(interval, ("bootstrap", "analytical"), "interval")
    if interval == "analytical":
        from scipy.stats import norm
        from ._assemblages import analytical_interval
        supported = {"shannon", "gini_simpson", "dominance", "fisher_alpha", "chao1", "chao1_classic"}
        if ci is None or not 0 < ci < 1 or set(names)-supported:
            raise PalaeoError("unsupported_interval","Supply ci and indices with analytical intervals", supported=sorted(supported))
        for name in names:
            bounds = [analytical_interval(row,name,value,norm.ppf((1+ci)/2))
                      for row,value in zip(table.values,columns[name])]
            columns[name+"_lower"],columns[name+"_upper"] = np.asarray(bounds).T
        fields["interval"] = interval
    elif ci is not None:
        if isinstance(ci, bool) or not isinstance(ci, float) or not 0 < ci < 1:
            raise PalaeoError("invalid_option", "ci must be a float strictly between 0 and 1, such as 0.95")
        if isinstance(n_boot, bool) or not isinstance(n_boot, int) or not 99 <= n_boot <= 1_000_000:
            raise PalaeoError("invalid_option", "n_boot must be an integer from 99 to 1000000")
        seed = used_seed(seed)
        rng = np.random.default_rng(seed)
        bounds = {name: ([], []) for name in names}
        undefined = {}
        tail = (1 - ci) / 2
        for sample_id, row in zip(table.samples, table.values):
            total = int(row.sum())
            replicates = rng.multinomial(total, row / total, size=n_boot)
            for name in names:
                values = np.asarray([_row_index(name, replicate) for replicate in replicates])
                finite = values[np.isfinite(values)]
                if len(finite) < len(values):
                    undefined.setdefault(name, {})[sample_id] = int(len(values) - len(finite))
                low, high = (np.quantile(finite, [tail, 1 - tail]) if len(finite) else (math.nan, math.nan))
                bounds[name][0].append(float(low))
                bounds[name][1].append(float(high))
        for name in names:
            columns[f"{name}_lower"], columns[f"{name}_upper"] = np.asarray(bounds[name][0]), np.asarray(bounds[name][1])
        fields.update(n_boot=n_boot, seed=seed)
        diagnostics.append({"code": "bootstrap_percentile",
                            "message": "Uncentred percentile bootstrap of the observed counts; it cannot create unseen taxa, so "
                                       "intervals for richness-like indices are biased low", "details": {"n_boot": n_boot}})
        if undefined:
            warnings.append({"code": "bootstrap_undefined_replicates",
                             "message": "Some bootstrap replicates gave a non-finite index and were left out of the interval",
                             "details": {"counts": undefined}})
    totals = table.values.sum(axis=1)
    fields["table"] = Table({"total" if isinstance(table, Counts) else "weight_sum": totals, **columns},
                            index=table.samples, index_name="sample")
    fields["samples"] = table.samples
    return Result("diversity", fields, warnings=warnings, diagnostics=diagnostics, headline=("table",))
