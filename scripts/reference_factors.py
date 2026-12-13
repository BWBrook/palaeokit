"""Hand-built spectra, independent finite permutations and calibrated Gaussian examples.

Kaiser (1958), Imbrie & Kipp (1971), Rohlf & Corti (2000), PAST 5.4 pp. 119, 122, 190.
"""

import math
from itertools import permutations, product

from _reference3 import batch, case, close, exact, refusal, step


def factors():
    x = [[2, 0, 0]] * 4 + [[0, 1, 0]] * 3 + [[0, 0, 7]] * 2
    good = [
        case(
            "pure-assemblages",
            [step("cabfac", x=x, factors=2)],
            close("out.eigenvalues", [4, 3, 2]),
            close("out.communalities.communality", [1] * 7 + [0] * 2),
            close("out.variance_retained", 7 / 9),
        )
    ]
    # Two orthogonal latent signals plus six orthogonal residuals from
    # distinct nonconstant columns of the 16-run full factorial design.
    rows = [[a + c, a + d, a + a * b, b + a * c, b + a * d, b + b * c] for a, b, c, d in product((-1, 1), repeat=4)]
    for method in ("principal_axis", "ml"):
        for rotation in ("varimax", "quartimax"):
            good.append(
                case(
                    method + "-" + rotation,
                    [step("factor_analysis", x=rows, factors=2, method=method, rotation=rotation)],
                    close("out.communalities", [0.5] * 6, 5e-7, "Factor optimisation at the known population solution"),
                    close(
                        "out.common",
                        [[0.5 * (i // 3 == j // 3) for i in range(6)] for j in range(6)],
                        5e-7,
                        "Factor optimisation at the known population solution",
                    ),
                )
            )
    a, b = [-3, -1, 1, 3], [-4, 2, -2, 4]

    def cross(z):
        return sum(x * y for x, y in zip(a, z))

    den = sum(x * x for x in a) * sum(y * y for y in b)
    ge = sum(cross(z) ** 2 >= cross(b) ** 2 for z in permutations(b))
    for scale in (True, False):
        good.append(
            case(
                "scalar-" + str(scale),
                [step("two_block_pls", x=[[v] for v in a], y=[[v] for v in b], standardize=scale)],
                close("out.rv", cross(b) ** 2 / den),
                close("out.correlations", [cross(b) / math.sqrt(den)]),
                close("out.singular_values", [cross(b) / (math.sqrt(den) if scale else 3)]),
                exact("out.permutations", 24),
                exact("out.exact", True),
                close("out.p_value", ge / 24),
            )
        )
    bad = [
        refusal("split-tie", [step("cabfac", x=[[1, 0], [0, 1]], factors=1)], "tied_axes"),
        refusal("singular", [step("factor_analysis", x=[[i, i, i] for i in range(6)], factors=1)], "rank_deficient"),
        refusal("df", [step("factor_analysis", x=rows, factors=4)], "unidentified_model"),
        refusal("pairs", [step("two_block_pls", x=rows, y=rows[:-1])], "matrix_alignment"),
    ]
    batch(
        __file__,
        "ordination",
        "common_factors",
        good,
        bad,
        "Diagonal cosine blocks, balanced orthogonal latent factors with known uniqueness and every scalar RV permutation.",
    )


def transfer():
    x = [
        [a, b]
        for a, b in [
            (1, 0),
            (3, 4),
            (0, 1),
            (4, 3),
            (5, 12),
            (12, 5),
            (7, 24),
            (24, 7),
            (8, 15),
            (15, 8),
            (9, 40),
            (40, 9),
        ]
    ]
    good = []
    for model in ("linear", "quadratic"):

        def value(row, model=model):
            a, b = (t / math.hypot(*row) for t in row)
            return 1 + 2 * a + 3 * b + (2 * a * b - a * a if model == "quadratic" else 0)

        env = list(map(value, x))
        for validation in ("none", "loo", "kfold"):
            options = {"folds": 3} if validation == "kfold" else {}
            call = step(
                "imbrie_kipp",
                training=x,
                environment=env,
                factors=2,
                model=model,
                validation=validation,
                fossil=[[1, 1], [4, 3]],
                **options,
            )
            checks = [
                close("out.training.predicted", env),
                close("out.fossil.predicted", [value([1, 1]), value([4, 3])]),
            ]
            if validation != "none":
                checks.extend([close("out.training.predicted_cv", env), close("out.rmsep", 0)])
            good.append(case(model + "-" + validation, [call], *checks))
    bad = [
        refusal(
            "one-fold",
            [step("imbrie_kipp", training=x, environment=env, factors=2, validation="kfold", folds=1)],
            "invalid_folds",
        ),
        refusal("rank", [step("imbrie_kipp", training=x[:4], environment=env[:4], factors=2)], "rank_deficient"),
    ]
    batch(
        __file__,
        "calibration",
        "transfer_q",
        good,
        bad,
        "Known linear and quadratic functions on the positive quadrant of the unit circle. "
        "An orthogonal basis change preserves their span, including all train/test splits.",
    )


def packing():
    x = list(range(-4, 6))
    y = [[3 * math.exp(-v * v / 2), 5 * math.exp(-((v - 2) ** 2) / 8)] for v in x]
    good = [
        case(
            "two-bells",
            [step("species_packing", gradient=x, abundance=y)],
            close("out.parameters.optimum", [0, 2]),
            close("out.parameters.tolerance", [1, 2]),
            close("out.parameters.amplitude", [3, 5]),
            close("out.parameters.r_squared", [1, 1]),
        )
    ]
    bad = [
        refusal("flat", [step("species_packing", gradient=x, abundance=[1] * len(x))], "no_response"),
        refusal("negative", [step("species_packing", gradient=x, abundance=x)], "invalid_abundance"),
    ]
    batch(
        __file__,
        "univariate",
        "packing",
        good,
        bad,
        "Two noiseless responses generated at known positive widths and amplitudes.",
    )


if __name__ == "__main__":
    factors()
    transfer()
    packing()
