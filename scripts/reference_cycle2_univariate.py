"""Generate mathematical references for the Cycle 2 univariate methods without importing palaeokit."""

import json
import math
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import NormalDist, covariance, mean, median, stdev, variance


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "oracles/univariate"
cases, edges = [], []
normal = NormalDist()


def add(op, label, args, expected, tol=1e-10):
    expect = [{"path": "r." + key, "value": val, "rtol": tol, "atol": tol,
               "reason": "Analytical or enumerated reference; floating-point distributions and optimization"}
              for key, val in expected.items()]
    cases.append({"id": label, "operation": op, "steps": [{"id": "r", "op": op, "args": args}], "expect": expect})


def bad(op, args, code, label=None):
    edges.append({"id": label or op + "-" + code, "operation": op, "steps": [{"id": "r", "op": op, "args": args}], "raises": code})


def scores(x):
    # Inclusive rank of each absolute difference averaged over tied indices.
    mag = [abs(z) for z in x if z != 0]
    return [sum(y < v for y in mag) + (1 + sum(y == v for y in mag)) / 2 for v in mag]


def student4_two_sided(t):
    u = abs(t)/math.sqrt(4+t*t)
    return 1 - (3*u-u**3)/2


def binomial_bound(k, n, probability):
    lo, hi = 0., 1.
    for _ in range(56):
        p = (lo+hi)/2
        tail = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))
        if tail < probability:
            lo = p
        else:
            hi = p
    return (lo+hi)/2


def sample_tests():
    x = [1, 2, 4, 4, 8]
    n = len(x)
    centred = [v - mean(x) for v in x]
    skew = n * sum(v**3 for v in centred) / ((n - 1) * (n - 2) * stdev(x)**3)
    kurt = n * (n + 1) * sum(v**4 for v in centred) / ((n - 1) * (n - 2) * (n - 3) * stdev(x)**4) - 3 * (n - 1)**2 / ((n - 2) * (n - 3))
    for method in ("none", "basic", "percentile", "bca"):
        exp = {"statistics.estimate.3": mean(x), "statistics.estimate.10": 4, "statistics.estimate.11": skew,
               "statistics.estimate.12": kurt}
        add("summary_stats", "moments-" + method, {"x": x, "bootstrap": method, "n_boot": 99, "seed": 12, "confidence": .8}, exp)
    x = [-4, 1, 2, 2, 5]
    n = len(x)
    for method in ("t", "wilcoxon_exact", "wilcoxon_asymptotic", "crawford_howell", "binomial"):
        args = {"x": x, "null": 0., "method": method}
        if method in ("t", "crawford_howell"):
            s = mean(x) / stdev(x) * (math.sqrt(n) if method == "t" else -1 / math.sqrt(1 + 1 / n))
            exp = {"statistic": s, "p_value": student4_two_sided(s)}
        elif method == "binomial":
            args.update(x=3, trials=5, null=.5)
            exp = {"statistic": .1 / math.sqrt(.25 / 5), "p_exact": 1., "proportion": .6,
                   "clopper_pearson": [binomial_bound(3, 5, .025), binomial_bound(4, 5, .975)]}
        else:
            ranks = scores(x)
            w = sum(v for v, d in zip(ranks, x) if d > 0)
            shift = abs(w - sum(ranks) / 2)
            if method.endswith("_exact"):
                tail = mean(abs(sum(v for v, flag in zip(ranks, mask) if flag) - sum(ranks) / 2) >= shift
                            for mask in product([0, 1], repeat=n))
            else:
                tail = math.erfc(shift * 2 / math.sqrt(2 * sum(v * v for v in ranks)))
            exp = {"statistic": w, "p_value": tail}
        add("one_sample_test", method, args, exp)
    for method in ("t", "permutation", "wilcoxon_exact", "wilcoxon_monte_carlo", "wilcoxon_asymptotic", "sign"):
        args = {"x": x, "y": [0] * n, "method": method, "permutations": 127, "seed": 29}
        if method == "t":
            t = mean(x) / stdev(x) * math.sqrt(n)
            exp = {"statistic": t, "p_value": student4_two_sided(t)}
        elif method == "sign":
            exp = {"statistic": 4, "p_value": 2 * (1 + 5) / 32}
        elif method == "permutation":
            tail = mean(abs(sum(s * v for s, v in zip(signs, x))) >= abs(sum(x)) for signs in product([1, -1], repeat=n))
            exp = {"statistic": mean(x), "p_value": tail, "permutations": 32}
        else:
            ranks = scores(x)
            d = sum(r if v > 0 else -r for r, v in zip(ranks, x))
            w = (sum(ranks) + d) / 2
            if method.endswith("monte_carlo"):
                # For this symmetric sign distribution the statistic has a known value for any draw stream.
                add("paired_test", method, args, {"statistic": w})
                continue
            elif method.endswith("exact"):
                p = mean(abs(sum(s * v for s, v in zip(signs, ranks))) >= abs(d) for signs in product([1, -1], repeat=n))
            else:
                p = math.erfc(abs(d) / math.sqrt(2 * sum(v * v for v in ranks)))
            exp = {"statistic": w, "p_value": p}
        add("paired_test", method, args, exp)

    x = [-4, 0, 1, 3, 9]
    for method in ("shapiro_wilk", "anderson_darling", "lilliefors", "jarque_bera"):
        args = {"x": x, "method": method, "simulations": 29, "seed": 9}
        if method == "shapiro_wilk":
            args["x"] = [-2, 1, 5]
            w = (7**2 / 2) / sum((v - Fraction(4, 3))**2 for v in args["x"])
            exp = {"statistic": float(w), "p_value": 1 - 6 / math.pi * math.acos(math.sqrt(w))}
        elif method == "jarque_bera":
            v = [i - mean(x) for i in x]
            m2, m3, m4 = [mean(u**j for u in v) for j in (2, 3, 4)]
            jb = len(x) / 6 * (m3 * m3 / m2**3 + (m4 / m2**2 - 3)**2 / 4)
            exp = {"statistic": jb, "p_value": math.exp(-jb / 2)}
        else:
            def probs(v):
                return [normal.cdf((i - mean(v)) / stdev(v)) for i in sorted(v)]
            g = probs(x)
            if method == "lilliefors":
                def dist(v):
                    return max(max((i + 1) / len(v) - p, p - i / len(v)) for i, p in enumerate(probs(v)))
                exp = {"statistic": dist(x)}
            else:
                exp = {"statistic": -len(x) - sum((2 * i + 1) * math.log(p * (1 - g[-i - 1])) for i, p in enumerate(g)) / len(x)}
        add("normality_test", method, args, exp, tol=1e-9)
    x = [0, 1, 1, 1, 2, 12]
    g = (12 - mean(x)) / stdev(x)
    for m in ("grubbs", "rosner", "dixon"):
        args = {"x": x, "method": m, "seed": 11, "simulations": 39}
        exp = {"statistic": g}
        if m == "dixon":
            s = 10 / 12
            exp = {"statistic": s}
        elif m == "rosner":
            args["max_outliers"] = 2
            exp.update(indices=[5], statistics=[g, 1 / stdev(x[:-1])])
        add("outlier_test", m, args, exp)


def distributions():
    x, y = [1, 2, 5, 6, 12], [2, 4, 6, 8, 10]
    n = len(x)
    def f_stat(a, b):
        m = (mean(a) + mean(b)) / 2
        return n * sum((mean(v) - m)**2 for v in (a, b)) / ((variance(a) + variance(b)) / 2)
    for m in ("f", "levene", "brown_forsythe", "bartlett", "fligner_killeen_cv"):
        args = {"x": x, "y": y, "method": m}
        if m == "f":
            s = variance(x) / variance(y)
            u, v = [[z - mean(g) for z in g] for g in [x, y]]
            pool = u + v
            scores = []
            for ids in combinations(range(2 * n), n):
                q = variance([pool[i] for i in ids]) / variance([p for j, p in enumerate(pool) if j not in ids])
                scores.append(abs(math.log(q)))
            args.update(permutations=999, seed=9)
            exp = {"statistic": s, "p_permutation": mean(w >= abs(math.log(s)) - 1e-12 for w in scores)}
        elif m in ("levene", "brown_forsythe"):
            centre = mean if m == "levene" else median
            exp = {"statistic": f_stat([abs(v - centre(x)) for v in x], [abs(v - centre(y)) for v in y])}
        elif m == "bartlett":
            total = 2 * n - 2
            v = (variance(x) + variance(y)) / 2
            chi = (total * math.log(v) - (n - 1) * (math.log(variance(x)) + math.log(variance(y)))) / (1 + (2 / (n - 1) - 1 / total) / 3)
            exp = {"statistic": chi}
        else:
            a, b = [v / mean(x) for v in x], [v / mean(y) for v in y]
            deviations = [abs(v - median(a)) for v in a] + [abs(v - median(b)) for v in b]
            ks = [sum(u < v for u in deviations) + (1 + sum(u == v for u in deviations)) / 2 for v in deviations]
            z = [normal.inv_cdf(.5 + r / (2 * (2 * n + 1))) for r in ks]
            exp = {"statistic": n * ((mean(z[:n]) - mean(z))**2 + (mean(z[n:]) - mean(z))**2) / variance(z)}
        add("variance_test", m, args, exp)
    a, b = [0, 2, 3], [1, 4, 5]
    for m in ("ks", "anderson_darling", "brunner_munzel", "mood_median"):
        args = {"x": a, "y": b, "method": m}
        def bm(u, v):
            wins = [[float(x > y) + .5 * (x == y) for y in v] for x in u]
            rows = list(map(mean, wins))
            cols = list(map(mean, zip(*wins)))
            se = math.sqrt(variance(rows) / len(rows) + variance(cols) / len(cols))
            diff = .5 - mean(rows)
            return diff / se if se else math.copysign(math.inf, diff)
        if m == "mood_median":
            exp = {"statistic": 2 / 3, "median": 2.5}
        else:
            def score(u, v):
                if m == "ks":
                    return max(abs(sum(x <= z for x in u) / 3 - sum(y <= z for y in v) / 3) for z in u + v)
                if m == "brunner_munzel":
                    return abs(bm(u, v))
                # Continuous pooled sample, midpoint AD rank score (raw, before affine standardization).
                order = sorted(u + v)
                counts = [sum(x < z for x in u) + .5 * (z in u) for z in order]
                return sum((counts[i] - .5 * (i + .5))**2 / ((i + .5) * (6 - i - .5) - 1.5) for i in range(6))
            pool = a + b
            observed = score(a, b)
            dist = []
            for ids in combinations(range(6), 3):
                dist.append(score([pool[i] for i in ids], [v for i, v in enumerate(pool) if i not in ids]))
            args.update(permutations=99, seed=7)
            exp = {"p_permutation": mean(s >= observed - 1e-12 for s in dist), "permutations": 20}
            if m != "anderson_darling":
                exp["statistic"] = bm(a, b) if m == "brunner_munzel" else observed
        add("distribution_test", m, args, exp)


def models():
    x = [0, 0, 0, 1, 1, 1]
    y = [1, 2, 3, 3, 5, 7]
    z = [3, 2, 4, 2, 1, 2]
    args = {"x": x, "y": [list(pair) for pair in zip(y, z)]}
    def det_scatter(x, y):
        return (len(x) - 1)**2 * (variance(x)*variance(y) - covariance(x,y)**2)
    sxx, syy, sxy = [sum(2 * fn(i) for i in (slice(0,3),slice(3,6))) for fn in
                     (lambda i: variance(y[i]), lambda i: variance(z[i]), lambda i: covariance(y[i],z[i]))]
    add("linear_model", "two-responses-group-means", args, {"coefficients": [[2, 3], [3, mean(z[3:]) - 3]],
        "wilks.lambda": (sxx*syy - sxy*sxy)/det_scatter(y,z)})
    for d in range(1, 6):
        n = 2 * d + 5
        x = [2*i/(n-1) - 1 for i in range(n)]
        # A (d+1)th finite difference annihilates all polynomials of degree at most d.
        y = [sum(u**k for k in range(d+1)) + ((-1)**i * math.comb(d+1, i) / 32 if i <= d+1 else 0)
             for i, u in enumerate(x)]
        add("linear_model", f"polynomial-{d}", {"x": x, "y": y, "degree": d},
            {"coefficients": [1.] * (d + 1), "df_residual": n - d - 1})
    # Q (stationary precision) has diagonal 1,5/4,5/4,1 and adjacent entries -1/2.
    x, y = [0, 1, 2, 3], [1, 3, 4, 8]
    def qdot(a,b):
        return (sum(w*u*v for w,u,v in zip((1,1.25,1.25,1),a,b))
                - sum(u*v + w*z for u,v,w,z in zip(a,b[1:],a[1:],b))/2)
    one = [1]*4
    aa, ab, bb = qdot(one,one), qdot(one,x), qdot(x,x)
    ay, by = qdot(one,y), qdot(x,y)
    add("ar1_regression", "stationary-precision", {"x": x, "y": y, "rho": .5},
        {"coefficients": [(bb*ay-ab*by)/(aa*bb-ab**2), (aa*by-ab*ay)/(aa*bb-ab**2)]})
    for family, links in {"normal": ["identity", "log", "reciprocal"], "gamma": ["reciprocal", "log", "identity"],
                         "binomial": ["logit", "identity", "log"], "poisson": ["log", "identity", "sqrt"]}.items():
        for i, link in enumerate(links):
            y = [1, 2, 3, 3, 5, 7] if family != "binomial" else [.25, .5, .25, .5, .75, .5]
            x = [0, 0, 0, 1, 1, 1]
            mu0, mu1 = mean(y[:3]), mean(y[3:])
            eta = {"identity": lambda m: m, "reciprocal": lambda m: 1 / m, "log": math.log,
                   "logit": lambda m: math.log(m / (1 - m)), "sqrt": math.sqrt}[link]
            args = {"x": x, "y": y, "family": family, "link": link}
            if family == "binomial":
                args["trials"] = [4] * 6
            add("glm", family + "-" + link, args, {"coefficients": [eta(mu0), eta(mu1) - eta(mu0)], "fitted": [mu0] * 3 + [mu1] * 3})
    forms = {
        "linear": ([2, 1], lambda x:2 * x + 1), "quadratic": ([1, -2, 3], lambda x:x * x - 2 * x + 3),
        "power": ([2, 1.5, .5], lambda x:2 * x**1.5 + .5), "exponential": ([1.2, .3, 1.5], lambda x:1.2 * math.exp(.3 * x) + 1.5),
        "von_bertalanffy": ([8, .8, .6], lambda x:8 * (1 - .8 * math.exp(-.6 * x))),
        "michaelis_menten": ([8, 2], lambda x:8 * x / (2 + x)), "logistic": ([8, 3, .7], lambda x:8 / (1 + 3 * math.exp(-.7 * x))),
        "gompertz": ([8, -2, -.5], lambda x:8 * math.exp(-2 * math.exp(-.5 * x))),
        "gaussian": ([8, 3, 1.2], lambda x:8 * math.exp(-.5 * ((x - 3) / 1.2)**2)),
        "hill": ([1, 2, 2, 7], lambda x:7 - 6 / (1 + (x / 2)**2))}
    for label, (params, fn) in forms.items():
        x = [.25, .5, 1, 2, 3, 4, 5, 6]
        y = list(map(fn, x))
        args = {"x": x, "y": y, "model": label, "start": [v * 1.08 + .01 for v in params]}
        add("nonlinear_fit", label, args, {"coefficients.estimate": params, "fitted": y}, tol=3e-7)
    x = [1, 2, 4, 5, 8, 10]
    for family in ("normal", "lognormal", "exponential", "poisson"):
        lx = list(map(math.log, x)) if family == "lognormal" else x
        mu = mean(lx)
        sigma = math.sqrt(mean((v - mu)**2 for v in lx))
        if family in ("normal", "lognormal"):
            ll = -len(x) * (math.log(sigma * math.sqrt(2 * math.pi)) + .5)
            if family == "lognormal":
                ll -= sum(lx)
            k = 2
        elif family == "exponential":
            ll = -len(x) * (1 + math.log(mu))
            k = 1
        else:
            ll = sum(i * math.log(mu) - mu - math.lgamma(i + 1) for i in x)
            k = 1
        exp = {"means": [math.exp(mu + sigma**2 / 2) if family == "lognormal" else mu], "weights": [1.], "log_likelihood": ll,
               "aicc": 2 * k - 2 * ll + 2 * k * (k + 1) / (len(x) - k - 1)}
        add("mixture", family, {"x": x, "family": family, "components": 1}, exp)
    time = [1, 2, 3, 4, 1, 2, 3, 4]
    event = [1, 0, 1, 0, 0, 1, 1, 1]
    groups = ["a"] * 4 + ["b"] * 4
    for m, w in (("logrank", lambda n:1.), ("breslow", float), ("tarone_ware", math.sqrt)):
        # At t=1 one A failure among 4+4, t=2 one B among 3+3, t=3 two failures among 2+2,
        # t=4 one B among 1+1. Hypergeometric moments define the score's null variance.
        rows = [(8, 1, 1), (6, 1, 0), (4, 2, 1), (2, 1, 0)]
        u = sum(w(n) * (obs - d / 2) for n, d, obs in rows)
        var = sum(w(n)**2 * d * .25 * (n - d) / (n - 1) for n, d, obs in rows)
        add("survival", m, {"time": time, "event": event, "groups": groups, "method": m},
            {"statistic": u * u / var, "curves.survival": [.75, 1., .75, 2 / 3, .375, 1 / 3, .375, 0.]})


def factorial():
    a, b = list("aaaabbbb"), list("aabbaabb")
    y = [1, 2, 2, 4, 3, 4, 4, 7]
    means = [mean(y[i:i+2]) for i in range(0,8,2)]
    ss_error = sum((v-means[i//2])**2 for i,v in enumerate(y))
    ss_a = 4 * sum((m-mean(y))**2 for m in (mean(means[:2]), mean(means[2:])))
    ss_b = 4 * sum((m-mean(y))**2 for m in (mean(means[::2]), mean(means[1::2])))
    ss_ab = sum((i - mean(y))**2 for i in y) - ss_a - ss_b - ss_error
    for m in ("fixed", "random", "nested", "blocked"):
        if m == "blocked":
            f = [z / ((ss_ab + ss_error) / 5) for z in (ss_a, ss_b)]
        elif m == "nested":
            f = [ss_a / ((ss_b + ss_ab) / 2), ((ss_b + ss_ab) / 2) / (ss_error / 4)]
        else:
            den = ss_ab if m == "random" else ss_error / 4
            f = [ss_a / den, ss_b / den, ss_ab / (ss_error / 4)]
        for ss in (None, "type2", "type3"):
            args = {"y": y, "a": a, "b": b, "model": m}
            if ss is not None:
                args["ss"] = ss
            add("anova_two_way", m + "-" + str(ss), args, {"tests.F": f})
    # With two levels per factor every within-subject test is a paired t squared on its marginal contrasts.
    y = [[[1, 2], [3, 5]], [[3, 6], [6, 8]], [[2, 2], [3, 9]], [[2, 3], [6, 8]]]
    contrasts = [[(row[1][0] + row[1][1] - row[0][0] - row[0][1]) for row in y],
                 [(row[1][1] + row[0][1] - row[0][0] - row[1][0]) for row in y],
                 [(row[0][0] + row[1][1] - row[0][1] - row[1][0]) for row in y]]
    f = [(mean(v) * 2 / stdev(v))**2 for v in contrasts]
    add("anova_rm", "two-way-paired-contrasts", {"x": y}, {"tests.F": f, "tests.epsilon_gg": [1., 1., 1.], "tests.epsilon_hf": [1., 1., 1.]})
    y = [[1, 3, 5], [2, 4, 8], [3, 6, 9], [1, 2, 3]]
    for m in ("holm", "bonferroni", "none"):
        raw = .125
        adj = raw if m == "none" else .375
        add("friedman", m, {"x": y, "adjust": m}, {"statistic": 8., "pairs.p_value": [raw] * 3, "pairs.p_adjusted": [adj] * 3})
    x = [0, 1, 2, 0, 1, 2]
    y = [1, 4, 5, 4, 5, 7]
    slope = ((y[2] - y[0]) + (y[5] - y[3])) / 4
    add("ancova", "equal-covariate-means", {"x": x, "y": y, "groups": list("aaabbb")},
        {"slope": slope, "adjusted_means.mean": [mean(y[:3]), mean(y[3:])]})
    x, y = [1, 2, 3, 4, 6], [2, 4, 3, 7, 8]
    vx, vy = variance(x), variance(y)
    cov = sum((a - mean(x)) * (b - mean(y)) for a, b in zip(x, y)) / (len(x) - 1)
    rho = cov / math.sqrt(vx * vy)
    for m in ("pearson", "spearman", "kendall", "partial", "phi", "covariance"):
        args = {"x": x, "y": y, "method": m}
        if m == "phi":
            # Two compositional parts have centred logs (+z,-z), so directed phi is exactly 4.
            exp = {"statistic": 4.}
        elif m == "covariance":
            exp = {"statistic": cov}
        elif m == "spearman":
            exp = {"statistic": 1 - 6 * 2 / (5 * 24)}
        elif m == "kendall":
            exp = {"statistic": .8}
        elif m == "partial":
            z = [0., 2., 1., 4., 3.]
            args = {"x": list(map(list, zip(x,y,z))), "method": m}
            def residual(v):
                slope = covariance(v,z) / variance(z)
                return [w - mean(v) - slope*(j - mean(z)) for w,j in zip(v,z)]
            u, v = residual(x), residual(y)
            exp = {"statistic": covariance(u,v)/math.sqrt(variance(u)*variance(v))}
        else:
            exp = {"statistic": rho}
        add("correlation", m, args, exp)
    for m in ("chi_square", "yates", "monte_carlo", "g_test", "fisher", "ratio_counts"):
        tab = [[1, 4], [4, 1]]
        if m == "ratio_counts":
            args = {"x": [2, 2, 1], "method": m, "simulations": 99, "seed": 42}
            exp = {"statistic": 1.}
        else:
            args = {"x": tab, "method": m, "simulations": 79, "seed": 9}
            if m == "fisher":
                exp = {"statistic": 1 / 16, "p_value": (2 + 2 * 25) / 252}
            elif m == "g_test":
                exp = {"statistic": 4 * (math.log(1 / 2.5) + 4 * math.log(4 / 2.5))}
            else:
                s = 4 * (1.0 if m == "yates" else 1.5)**2 / 2.5
                exp = {"statistic": s, "cramers_v": .6}
                if m == "monte_carlo":
                    # The deterministic statistic has equal expected margins; p is Monte Carlo and
                    # separately constrained in a seeded fixed-margin test.
                    exp["expected"] = [[2.5] * 2] * 2
        add("contingency", m, args, exp)


def regressions_and_components():
    x = [1, 1.1, 1.2, 1.3, 8, 8.1, 8.2, 8.3]
    # At 60+ fitted SDs separation, each observation's cross-component responsibility is below 1e-100.
    add("mixture", "separated-components", {"x": x, "components": 2}, {"means": [1.15, 8.15], "weights": [.5, .5],
        "posterior": [[1, 0]] * 4 + [[0, 1]] * 4, "scales": [math.sqrt(.0125)] * 2})
    add("glm", "grouped-integer-successes", {"x": [0, 0, 1, 1], "y": [1, 2, 2, 3], "trials": [4] * 4,
        "family": "binomial", "response": "counts"}, {"coefficients": [math.log(3 / 5), 2 * math.log(5 / 3)],
        "fitted": [.375, .375, .625, .625]})

def upgrades():
    x, y = [1, 2, 3, 4], [2, 3, 7, 9]
    sxx, syy, sxy = sum(v * v for v in x), sum(v * v for v in y), sum(i * j for i, j in zip(x, y))
    for method, transform, missing in product(("ols", "rma", "major_axis"), ("none", "log10"), ("error", "drop_pairs")):
        vx, vy = (list(map(math.log10,x)), list(map(math.log10,y))) if transform == "log10" else (x, y)
        sxx, syy, sxy = sum(v * v for v in vx), sum(v * v for v in vy), sum(i * j for i, j in zip(vx, vy))
        if method == "ols":
            slope = sxy / sxx
        elif method == "rma":
            slope = math.sqrt(syy / sxx)
        else:
            theta = .5 * math.atan2(2 * sxy, sxx - syy)
            slope = math.tan(theta)
        residual = [w - v * slope for v, w in zip(vx, vy)]
        diff = sum((b - a)**2 for a, b in zip(residual, residual[1:])) / sum(v * v for v in residual)
        sq = [r*r for r in residual]
        corr = sum((xi - mean(vx)) * (r - mean(sq)) for xi, r in zip(vx, sq)) / 3 / math.sqrt(variance(vx) * variance(sq))
        args = {"x": x + [None] if missing == "drop_pairs" else x, "y": y + [3] if missing == "drop_pairs" else y,
                "transform": transform, "missing": missing, "zero_intercept": True}
        add(method, method + "-" + transform + "-" + missing + "-origin", args,
            {"slope": slope, "intercept": 0., "durbin_watson": diff, "breusch_pagan.statistic": 4 * corr * corr})
    x, y = [1, 2, 2, 4], [3, 4, 4, 7]
    n = len(x) + len(y)
    eff = len(x) * len(y) / n
    sd = math.sqrt(((len(x) - 1) * variance(x) + (len(y) - 1) * variance(y)) / (n - 2))
    d = (mean(x) - mean(y)) / sd
    t = d * math.sqrt(eff)
    add("t_test", "cohen-effect", {"x": x, "y": y}, {"cohens_d": d})
    w = 3 * (variance(x) + variance(y))
    between = 4 * ((mean(x) - mean(x + y))**2 + (mean(y) - mean(x + y))**2)
    mse = w / 6
    vc = (between - mse) / 4
    add("anova", "omega-icc-jzs-two-group", {"x": x + y, "groups": list("aaaabbbb")},
        {"omega_squared": (between - mse) / (between + w + mse), "random_effects.icc": vc / (vc + mse)})
    add("contingency", "fixed-margin-monte-carlo-null", {"x": [[2, 2], [2, 2]], "method": "monte_carlo", "seed": 8, "simulations": 49},
        {"statistic": 0., "p_value": 1.})


def refusals():
    bad("summary_stats", {"x": [1, 2]}, "insufficient_observations")
    bad("one_sample_test", {"x": [1, 2, 1], "method": "binomial", "null": .5}, "invalid_counts")
    bad("paired_test", {"x": [1, 2], "y": [1, 2, 3]}, "length_mismatch")
    bad("normality_test", {"x": [1, 1, 1]}, "zero_variance")
    bad("outlier_test", {"x": list(range(31)), "method": "dixon"}, "invalid_sample_size")
    bad("variance_test", {"x": [-1, -2, -3], "y": [2, 3, 7], "method": "fligner_killeen_cv"}, "nonpositive_mean")
    bad("distribution_test", {"x": [1, 1], "y": [1, 1]}, "zero_variance")
    bad("anova_two_way", {"y": [1, 2, 3, 4, 5], "a": list("aaabb"), "b": list("aabab")}, "ss_required")
    bad("anova_two_way", {"y": [1, 2, 3, 4], "a": list("aabb"), "b": list("aaba")}, "empty_cells")
    bad("anova_two_way", {"y": [1., 2., 4., 3., 4., 7., 5., 9., 8., 11.], "a": list("aaaaabbbbb"),
                        "b": list("aaabbabbbb"), "model": "random", "ss": "type2"}, "invalid_denominator")
    bad("anova_rm", {"x": [[1, 2, 3], [1, 2]]}, "invalid_matrix")
    bad("friedman", {"x": [[1, 1, 1], [2, 2, 2]]}, "all_tied")
    bad("ancova", {"x": [1, 1, 2, 2], "y": [1, 2, 3, 4], "groups": list("aabb")}, "rank_deficient")
    bad("correlation", {"x": [[1, 2], [0, 2], [3, 4]], "method": "phi"}, "nonpositive_values")
    bad("contingency", {"x": [[1, 2], [0, 0]]}, "empty_margin")
    bad("linear_model", {"x": [[1, 1], [2, 2], [3, 3], [4, 4]], "y": [1, 3, 2, 5]}, "rank_deficient")
    bad("ar1_regression", {"x": [1, 2, 3, 4], "y": [1, 3, 2, 5], "rho": 1.}, "nonstationary")
    bad("glm", {"x": [-2, -1, 1, 2], "y": [0, 0, 1, 1], "family": "binomial"}, "separation")
    bad("glm", {"x": [1, 2, 3, 4], "y": [1, 2, 0, 2], "family": "gamma"}, "nonpositive_values")
    bad("nonlinear_fit", {"x": [0, 1, 2, 3], "y": [1, 2, 3, 4], "model": "power"}, "nonpositive_values")
    bad("mixture", {"x": [1, -1, 2], "family": "lognormal"}, "invalid_domain")
    bad("survival", {"time": [1, -1], "event": [1, 0]}, "invalid_survival")


if __name__ == "__main__":
    sample_tests()
    distributions()
    models()
    factorial()
    regressions_and_components()
    upgrades()
    refusals()
    generator = "scripts/reference_cycle2_univariate.py"
    files = [("exact", cases, "Analytical regression and GLM fits, closed moments, risk sets, exhaustive signs "
              "and label splits. Location, dispersion, model and resampling statistics have separately computed expectations."),
             ("edge", edges, "Adversarial domain, design, support, rank, variance and separation refusals.")]
    for cls, items, note in files:
        spec = {"class": cls, "source": {"generator": generator, "kind": "analytical references" if cls == "exact" else "refusals",
                "note": note}, "cases": items}
        (PATH / f"cycle2-univariate.{cls}.json").write_text(json.dumps(spec, indent=1, allow_nan=False) + "\n")
