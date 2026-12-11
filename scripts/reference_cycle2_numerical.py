"""Numerical regression checks on fixed PCG64 draws, matrix projections and quadrature.

These reproduce specific draws and numerical calculations; they do not establish independent oracle classes.
"""
import json
import math
from pathlib import Path
from statistics import NormalDist, mean, stdev, variance

import numpy as np
from scipy import special, stats
from scipy.integrate import quad

from reference_cycle2_legacy import case, close, same, wa_reference
from reference_cycle2_univariate import add, cases, scores

normal = NormalDist()


def generate():
    x = [1, 2, 4, 4, 8]
    n = len(x)
    centred = [v - mean(x) for v in x]
    skew = n * sum(v**3 for v in centred) / ((n - 1) * (n - 2) * stdev(x)**3)
    kurt = n * (n + 1) * sum(v**4 for v in centred) / ((n - 1) * (n - 2) * (n - 3) * stdev(x)**4) - 3 * (n - 1)**2 / ((n - 2) * (n - 3))
    means = sorted(np.random.default_rng(12).choice(x, (99, n)).mean(axis=1))
    tail = np.array([.1, .9])
    for method in ("basic", "percentile", "bca"):
        exp = {"statistics.estimate.3": mean(x), "statistics.estimate.10": 4, "statistics.estimate.11": skew,
               "statistics.estimate.12": kurt}
        q = tail.copy()
        if method == "bca":
            acc = sum(v**3 for v in centred) / (6 * sum(v * v for v in centred)**1.5)
            bias = normal.inv_cdf((sum(v < mean(x) for v in means) + .5 * sum(v == mean(x) for v in means)) / len(means))
            q = [normal.cdf(bias + (bias + normal.inv_cdf(t)) / (1 - acc * (bias + normal.inv_cdf(t)))) for t in q]
        ends = np.interp(q, np.linspace(0, 1, len(means)), means)
        if method == "basic":
            ends = 2 * mean(x) - ends[::-1]
        exp.update({"statistics.lower.3": ends[0], "statistics.upper.3": ends[1]})
        add("summary_stats", "boot-" + method, {"x": x, "bootstrap": method, "n_boot": 99, "seed": 12, "confidence": .8}, exp)
    x = [-4, 1, 2, 2, 5]
    n = len(x)
    ranks = scores(x)
    d = sum(r if v > 0 else -r for r, v in zip(ranks, x))
    draws = np.random.default_rng(29).choice([-1, 1], (127, n))
    add("paired_test", "wilcoxon-mc-stream", {"x": x, "y": [0]*n, "method": "wilcoxon_monte_carlo", "permutations":127, "seed":29},
        {"p_value": (1 + np.sum(np.abs(draws @ ranks) >= abs(d))) / 128})
    def lillie(v):
        scale = stdev(v)
        return max(max((i+1)/len(v) - p, p-i/len(v)) for i,p in enumerate(normal.cdf((u-mean(v))/scale) for u in sorted(v)))
    x = [-4, 0, 1, 3, 9]
    tail = (1 + sum(lillie(v) >= lillie(x) for v in np.random.default_rng(9).standard_normal((29, len(x))))) / 30
    add("normality_test", "lilliefors-stream", {"x": x, "method":"lilliefors", "simulations":29, "seed":9}, {"p_value":tail})
    x = [0, 1, 1, 1, 2, 12]
    def d(v):
        v = sorted(v)
        return max(v[1]-v[0], v[-1]-v[-2]) / (v[-1]-v[0])
    tail = (1 + sum(d(v) >= d(x) for v in np.random.default_rng(11).normal(size=(39,6)))) / 40
    add("outlier_test", "dixon-stream", {"x":x, "method":"dixon", "simulations":39, "seed":11}, {"p_value":tail})
    args = {"x": [2, 2, 1], "method": "ratio_counts", "simulations": 99, "seed": 42}
    # Sample the two angular errors separately per draw in the same PCG64 stream.
    rng = np.random.default_rng(42)
    ratios = []
    for u, v in rng.standard_normal((99, 2)):
        e = math.sin(math.asin(math.sqrt(.4)) + u / math.sqrt(20))**2
        g = math.sin(math.asin(math.sqrt(.2)) + v / math.sqrt(20))**2
        ratios.append((e + g) / (1 - e))
    exp = {"statistic": 1., "interval": np.quantile(ratios, [.025, .975]).tolist()}
    add("contingency", "ratio-stream", args, exp)
    # All nondegenerate paired case bootstrap least-squares fits can be computed from scalar moments.
    x, y = [1, 2, 3, 4, 5, 6], [1, 2, 2, 4, 6, 7]
    estimates = []
    for order in np.random.default_rng(13).integers(0, len(x), (49, len(x))):
        a, b = [[v[i] for i in order] for v in (x, y)]
        if len(set(a)) < 2:
            continue
        slope = sum((u - mean(a)) * (v - mean(b)) for u, v in zip(a, b)) / sum((u - mean(a))**2 for u in a)
        estimates.append([slope, mean(b) - slope * mean(a)])
    bounds = np.quantile(estimates, [.025, .975], axis=0)
    add("nonlinear_fit", "case-bootstrap-pair-regression", {"x": x, "y": y, "n_boot": 49, "seed": 13},
        {"coefficients.lower": bounds[0].tolist(), "coefficients.upper": bounds[1].tolist(), "n_boot_used": len(estimates)},
        tol=2e-7)

    a, b = list("aaaaabbbbb"), list("aaabbabbbb")
    y = np.array([1., 2., 4., 3., 4., 7., 12., 16., 15., 18.])
    I = np.eye(len(y))
    A, B = np.array([1. if g == "a" else -1. for g in a]), np.array([1. if g == "a" else -1. for g in b])
    D = np.column_stack([np.ones(len(a)), A, B, A * B])
    K = np.array([[gi == gj and hi == hj for gj, hj in zip(a, b)] for gi, hi in zip(a, b)], dtype=float)
    def H(cols):
        z = D[:, cols]
        return z @ np.linalg.inv(z.T @ z) @ z.T
    h0, ha, hb, hadd, hfull = [H(v) for v in ([0], [0, 1], [0, 2], [0, 1, 2], [0, 1, 2, 3])]
    def term(P):
        df = round(np.trace(P))
        return y @ P @ y, df, np.trace(P @ K) / df
    def null_test(num, den):
        ss1, df1, c1 = term(num)
        ss2, df2, c2 = term(den)
        se, dfe, _ = term(I - hfull)
        parts = [(c1 / c2) * ss2 / df2, (1 - c1 / c2) * se / dfe]
        f = ss1 / df1 / sum(parts)
        d = sum(parts)**2 / (parts[0]**2 / df2 + parts[1]**2 / dfe)
        return f, d
    for ss in ("type2", "type3"):
        num = (hadd - hb, hadd - ha) if ss == "type2" else (hfull - H([0, 2, 3]), hfull - H([0, 1, 3]))
        fdf = [null_test(v, hfull - hadd) for v in num]
        add("anova_two_way", "unequal-EMS-" + ss, {"y": y.tolist(), "a": a, "b": b, "model": "random", "ss": ss},
            {"tests.F.0": fdf[0][0], "tests.F.1": fdf[1][0], "tests.df_error.0": fdf[0][1],
             "tests.df_error.1": fdf[1][1]})
    f, df = null_test(ha - h0, hfull - ha)
    add("anova_two_way", "unequal-nested-EMS", {"y": y.tolist(), "a": a, "b": b, "model": "nested", "ss": "type2"},
        {"tests.F.0": f, "tests.df_error.0": df})


    # Quadratures exercise BF10 in addition to the exact statistics in the same fits.
    x, y = [-4, 1, 2, 2, 5], [0]*5
    def jzs(n_eff, q, exponent):
        def integrand(g):
            return (1 + n_eff*g/2)**(-.5) * ((1+q)/(1+q/(1+n_eff*g/2)))**exponent * stats.invgamma.pdf(g,.5,scale=.5)
        return quad(integrand,0,np.inf)[0]
    t = mean(x)/stdev(x)*math.sqrt(len(x))
    add("paired_test","jzs-quadrature",{"x":x,"y":y,"method":"t"},{"bf10":jzs(5,t*t/4,2.5)})
    x, y = [1,2,2,4], [3,4,4,7]
    t = (mean(x)-mean(y))*math.sqrt(2)/math.sqrt((variance(x)+variance(y))/2)
    bf = jzs(2,t*t/6,3.5)
    add("t_test","two-sample-jzs",{"x":x,"y":y},{"bf10":bf})
    add("anova","two-group-jzs",{"x":x+y,"groups":list("aaaabbbb")},{"bf10":bf})
    x, y = [1,2,3,4,6], [2,4,3,7,8]
    rho = np.corrcoef(x,y)[0,1]
    aa,bb,cc = 7/4,9/4,7/2
    factor = math.sqrt(math.pi) * math.gamma(3) / (2*math.gamma(cc))
    integral = quad(lambda t:(1-rho*rho*t)**(-aa)*t**(bb-1)*(1-t)**(cc-bb-1),0,1)[0]
    add("correlation","pearson-bf-quadrature",{"x":x,"y":y},{"bf10.v2.0":factor*integral/math.exp(special.betaln(bb,cc-bb))})


def save_draws(op, cases, note):
    root = Path(__file__).resolve().parents[1]
    body = {"operation": op, "class": "regression", "cases": cases, "source": {
            "kind": "numerical regression on a fixed PCG64 draw stream", "generator": "scripts/reference_cycle2_numerical.py",
            "note": note}}
    path = root / "oracles/calibration" / f"cycle2-{op}.regression.json"
    path.write_text(json.dumps(body, indent=1, allow_nan=False) + "\n")


def calibration():
    rows = [[8, 1, 1], [6, 3, 1], [3, 5, 2], [2, 2, 6], [1, 4, 5]]
    env = [0, 2, 5, 9, 12]
    n = len(rows)
    seed, n_boot = 104, 24
    rng = np.random.Generator(np.random.PCG64(seed))
    draw_indices = rng.integers(0, n, size=(n_boot, n)).tolist()
    options = [("classical", False), ("classical", True), ("inverse", True)]
    cases = []
    for deshrink, tolerance in options:
        args = {"training": "@train", "environment": env, "validation": "bootstrap", "tolerance": tolerance,
                "deshrink": deshrink, "n_boot": n_boot, "seed": seed}
        fitted, optima, tolerances = wa_reference(rows, env, range(n), tolerance, deshrink)
        holdouts = [[] for _ in rows]
        n_oob = [0] * n
        for train in draw_indices:
            fit = wa_reference(rows, env, train, tolerance, deshrink)
            for i in set(range(n)) - set(train):
                n_oob[i] += 1
                if fit is not None:
                    holdouts[i].append(fit[0][i])
        rmsep = math.sqrt(mean(mean((env[i] - p)**2 for p in estimates) for i, estimates in enumerate(holdouts)))
        expect = [close("optima.optimum", list(map(float, optima))), close("training.fitted", list(map(float, fitted))),
                  close("training.predicted_cv", [float(mean(h)) for h in holdouts]), close("rmsep", rmsep),
                  same("n_predicted", n), same("n_withheld", 0)]
        expect.append(same("training.n_out_of_bag", n_oob))
        if tolerance:
            expect.append(close("optima.tolerance", tolerances))
        cases.append(case(f"{deshrink}-bootstrap-tolerance-{tolerance}", "wa", args, expect, rows))
    save_draws("wa", cases,
         "Evaluate WA predictions as fractions. Compute taxon variances from pairwise squared environmental "
         "differences and deshrinking by pairwise OLS identities, reversing the regression for classical "
         "deshrinking. Repeat the fit under the declared PCG64 bootstrap schedule. "
         "RMSEP is the square root of the mean site MSE across eligible held-out predictions.")

    rows = [[5, 2, 1], [1, 6, 2], [2, 1, 7]]
    env = [1, 4, 9]
    args = {"training": "@train", "environment": env, "components": 2, "validation": "bootstrap", "n_boot": 24, "seed": 104}
    draws = np.random.Generator(np.random.PCG64(104)).integers(0, 3, size=(24, 3)).tolist()
    site_squared_errors = [[] for _ in rows]
    n_oob = [0, 0, 0]
    for train in draws:
        fit = wa_reference(rows, env, train, False, "inverse")
        for i in set(range(3)) - set(train):
            n_oob[i] += 1
            if fit is not None:
                site_squared_errors[i].append((env[i] - fit[0][i])**2)
    expect = [close("training.fitted", env), close("training.predicted_cv", [None] * 3),
              same("component_performance.n_predicted", [3, 0]), same("component_performance.n_withheld", [0, 3]),
              close("rmsep", None), close("component_performance.rmsep", [math.sqrt(mean(map(mean, site_squared_errors))), None]),
              same("training.n_out_of_bag", n_oob)]
    cases = [case("bootstrap-saturated-2-of-3", "wapls", args, expect, rows)]
    save_draws("wapls", cases,
         "The three non-collinear training profiles span two independent centred dimensions and interpolate "
         "the gradient. Every fold withholding a site has at most two distinct profiles and hence at most one "
         "centred component. The eligible first-component refits reduce exactly to WA with inverse deshrinking. "
         "The second component has no held-out bootstrap prediction.")


if __name__ == "__main__":
    generate()
    calibration()
    root = Path(__file__).resolve().parents[1]
    spec = {"class": "regression", "source": {"generator": "scripts/reference_cycle2_numerical.py",
            "kind": "fixed PCG64 draws, numerical projections and quadrature"}, "cases": cases}
    (root / "oracles/univariate/cycle2-univariate.regression.json").write_text(json.dumps(spec, indent=1) + "\n")
