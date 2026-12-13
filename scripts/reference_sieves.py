"""Exact rational sieve cases from Folk & Ward (1957), and the class
proportions in Blott & Pye (2001), Fig. 2. No fine-bin data inferred.
"""

from fractions import Fraction as F
from math import sqrt
from _reference3 import batch, case, close, emit, exact, refusal, step


def main():
    # Four equal bins from phi -1 through 3. Midpoints have deviations
    # +/-1/2 and +/-3/2. The interpolated distribution is continuous uniform.
    sd = sqrt(5) / 2
    k4 = F(41, 25)
    sorting = F(68, 100) + F(36, 66)
    kurt = F(90, 50) * F(100, 244)
    good = []
    for unit, edges in [
        ("mm", [0.125, 0.25, 0.5, 1, 2]),
        ("um", [125, 250, 500, 1000, 2000]),
        ("phi", [-1, 0, 1, 2, 3]),
    ]:
        good.append(
            case(
                "uniform-" + unit,
                [step("grain_size", sieves=edges, weights=[1] * 4, unit=unit)],
                close("out.moments_phi.mean", [1]),
                close("out.moments_phi.sorting", [sd]),
                close("out.moments_phi.kurtosis", [float(k4)]),
                close("out.moments_um.sorting", [2**sd]),
                close("out.moments_phi.skewness", [0]),
                close("out.arithmetic_um.mean", [703.125]),
                close("out.folk_ward_phi.mean", [1]),
                close("out.folk_ward_phi.sorting", [float(sorting)]),
                close("out.folk_ward_phi.skewness", [0]),
                close("out.folk_ward_phi.kurtosis", [float(kurt)]),
                close("out.folk_ward_um.mean", [500]),
                close("out.folk_ward_um.sorting", [2 ** float(sorting)]),
                exact("out.descriptors.kurtosis", ["platykurtic"]),
                exact("out.fractions.texture", ["sand"]),
            )
        )
    # Two-thirds of the mass in the fine bin. The lower third has width 2 phi.
    good.append(
        case(
            "unequal",
            [step("grain_size", sieves=[0, 2, 3], unit="phi", weights=[1, 2])],
            close("out.percentiles_phi.p50", [2.25]),
            close("out.percentiles_phi.p16", [0.96]),
            close("out.percentiles_phi.p84", [2.76]),
            close("out.moments_phi.mean", [2]),
            close("out.moments_phi.skewness", [-1 / sqrt(2)]),
            close("out.moments_phi.kurtosis", [1.5]),
            close("out.moments_um.skewness", [1 / sqrt(2)]),
        )
    )
    bad = [
        refusal("pan", [step("grain_size", sieves=[0, 1, 2], weights=[1, 1])], "open_sieve_tail"),
        refusal("coarse", [step("grain_size", sieves=[1, 2], weights=[3, 2])], "open_sieve_tail"),
        refusal("debt", [step("grain_size", sieves=[1, 2, 4], weights=[-1, 4])], "invalid_weights"),
    ]
    batch(
        __file__,
        "stratigraphy",
        "sieves",
        good,
        bad,
        "Uniform density in phi with four point masses at the midpoints for moments. "
        "Separate asymmetric reference uses a Bernoulli indicator of size shift 1.5 phi.",
    )
    emit(
        "stratigraphy",
        "sieves",
        "published",
        [
            case(
                "mablethorpe-grouped",
                [
                    step(
                        "grain_size",
                        sieves=[0.001, 0.0625, 0.125, 0.25, 0.5, 1, 2, 4],
                        weights=[1.6, 7.7, 79.7, 11, 0, 0, 0],
                    )
                ],
                exact("out.fractions.texture", ["sand"]),
                exact("out.descriptors.size", ["fine sand"]),
                close("out.fractions.sand", [98.4]),
                close("out.fractions.gravel", [0]),
                close("out.fractions.mud", [1.6]),
            )
        ],
        citation="Blott & Pye (2001), Fig. 2, Mablethorpe L2D1. https://doi.org/10.1002/esp.261",
        scope="Use published grouped fractions with a finite fine bound. Check fractions and size class only. "
        "The finer source histogram is unavailable for reconstructing the published moments.",
    )


if __name__ == "__main__":
    main()
