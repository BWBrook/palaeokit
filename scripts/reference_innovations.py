"""Exact white-noise scores and direct tiny Bayesian posterior enumeration.

Gaussian integration by completing the square, as in Gelman et al. (2013),
Bayesian Data Analysis. Intervention examples use Box & Tiao (1975).
"""

from itertools import combinations
import math

from _reference3 import batch, case, close, refusal, step


def integrate(y, max_breaks, fixed, min_length):
    """Evaluate every partition's marginal probability in ordinary arithmetic."""
    n = len(y)
    weight = [0.0] * (max_breaks + 1)
    position = [0.0] * (n - 1)
    fitted = [0.0] * n
    for k in range(max_breaks + 1):
        choices = [
            cuts
            for cuts in combinations(range(1, n), k)
            if all(b - a >= min_length for a, b in zip((0, *cuts), (*cuts, n)))
        ]
        for cuts in choices:
            norm, rss, signal = 1 / len(choices), 0.0, []
            for a, b in zip((0, *cuts), (*cuts, n)):
                data = y[a:b]
                m = len(data)
                average = sum(data) / m
                # N(0,4*sigma^2) prior, sampling mean variance sigma^2/m.
                norm /= math.sqrt(1 + 4 * m)
                rss += sum((v - average) ** 2 for v in data) + average**2 / (4 + 1 / m)
                signal += [4 * m * average / (4 * m + 1)] * m
            # Known variance 1, or integrate inverse gamma(2,1).
            prob = norm * (math.exp(-rss / 2) if fixed else (1 + rss / 2) ** (-2 - n / 2))
            weight[k] += prob
            for i in cuts:
                position[i - 1] += prob
            for i, value in enumerate(signal):
                fitted[i] += value * prob
    return [[v / sum(weight) for v in block] for block in [weight, position, fitted]]


def main():
    good = []
    for mean in [True, False]:
        y = [1, -1, 2, -2, 0, 3, 4]
        mu = sum(y) / len(y) if mean else 0.0
        var = sum((v - mu) ** 2 for v in y) / len(y)
        logl = -0.5 * len(y) * (1 + math.log(2 * math.pi * var))
        good.append(
            case(
                "white-" + str(mean),
                [step("arma", x=y, p=0, q=0, include_mean=mean)],
                close("out.mean", mu),
                close("out.sigma2", var),
                close("out.log_likelihood", logl),
                close("out.aic", 2 * (1 + mean) - 2 * logl),
                close("out.bic", (1 + mean) * math.log(len(y)) - 2 * logl),
            )
        )
        for kind, signal in [("step", [4, 6, 7, 7.5]), ("pulse", [4, 2, 1, 0.5])]:
            sample = [-1, 1, -1, 1, -1, 1] + signal
            good.append(
                case(
                    kind + str(mean),
                    [step("arma_intervention", x=sample, onset=6, kind=kind, p=0, include_mean=mean, grid_size=21)],
                    close("out.magnitude", 4),
                    close("out.delta", 0.5),
                    close("out.transfer", [0] * 6 + signal),
                )
            )
    y = [-0.5, 0.5, 0.25, 2, 2.5, 2]
    # At ESS 2500 a bounded indicator has MCSE <= .01. Allow five
    # standard errors and a larger bound for real-valued mean draws.
    for mode in ["inferred", "fixed"]:
        minimum = 1 if mode == "fixed" else 2
        k, gaps, signal = integrate(y, 2, mode == "fixed", minimum)
        call = step(
            "changepoints",
            x=y,
            max_changes=2,
            min_length=minimum,
            noise=mode,
            prior_mean=0.0,
            noise_scale=1.0,
            steps=12500 if mode == "inferred" else 6500,
            burn=500,
            chains=4,
            seed=883,
        )

        def mc(path, val, margin=0.05):
            return dict(
                path=path,
                value=val,
                rtol=0,
                atol=margin,
                reason="At least 24,000 draws. Five MCSE at reference ESS 2500 and SD .5 (probability) or 1.2 (mean).",
            )

        good.append(
            case(
                "conjugate-" + mode,
                [call],
                mc("out.posterior_k", k),
                mc("out.change_probability", gaps),
                mc("out.expected", [[v] for v in signal], 0.12),
            )
        )
    bad = [
        refusal("negative-order", [step("arma", x=y, p=-1)], "invalid_order"),
        refusal("pre-event", [step("arma_intervention", x=y, onset=1, kind="pulse")], "insufficient_samples"),
        refusal("end", [step("arma_intervention", x=y, onset=len(y), kind="step")], "invalid_onset"),
        refusal("variance", [step("changepoints", x=y, noise_scale=0)], "invalid_prior"),
        refusal("length", [step("changepoints", x=y, min_length=5)], "invalid_length"),
    ]
    batch(
        __file__,
        "stratigraphy",
        "innovations",
        good,
        bad,
        "Independent white noise likelihood and closed-form impulse/step examples. Directly integrate each "
        "eligible six-observation partition including the normalised conditional location prior.",
    )


if __name__ == "__main__":
    main()
