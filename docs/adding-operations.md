# Adding an operation to `palaeokit`

This is the contract every operation meets. Read `src/palaeokit/_distances.py`,
`_diversity.py`, `_ordination.py` and `_regression.py` as worked templates,
and `oracles/README.md` for the oracle format.

## The function

```python
from typing import Literal
import numpy as np
from ._data import Counts, Abundance, as_container, require_nonempty
from ._errors import PalaeoError, option
from ._registry import operation
from ._result import Result, Table

@operation(domain="diversity", summary="One line, at most 120 characters",
           keywords=("words", "a", "scientist", "would", "search"),
           conventions=("each named mathematical convention, one string each",),
           variants=("method",),            # Literal parameters whose every option needs an oracle case
           plot="diversity:curve")           # optional: palaeokit/plots/diversity.py::curve
def my_index(x, method: Literal["a", "b"] = "a", *, seed: int | None = None):
    """One sentence saying what it computes.

    What it accepts, what it assumes, when not to use it, what the fields mean.

    >>> import palaeokit as pk
    >>> float(pk.my_index([3, 1, 1]))
    0.95
    """
    option(method, ("a", "b"), "method")
    table = as_container(x, (Counts,), "my_index", "Why counts are needed, in one clause")
    ...
    return Result("my_index", {"value": ..., "table": Table({...}, index=table.samples, index_name="sample")},
                  warnings=[...], diagnostics=[...], headline=("value",))
```

Rules:

1. **One scientific quantity per function.** Split where assumptions, failure
   conditions or costs differ. Keep multiplicity-adjusted families together.
2. **Signature.** Fully annotated; options are `Literal[...]`; no `*args` or
   `**kwargs`; Python 3.11 syntax. Defaults only where scientifically neutral.
   A stochastic function takes `seed: int | None = None` as its last
   keyword. On a branch that samples, initialise the generator with
   `np.random.default_rng(used_seed(seed))`. The registry records the resolved
   seed for replay. Deterministic branches leave the RNG record empty.
3. **Inputs.** Call `as_container(x, allowed_kinds, name, why)` and never
   coerce. Count-only methods allow `(Counts,)` and so refuse abundances with a
   reason. Use `vector()` for 1-D numeric input (it rejects NaN/Inf),
   `group_labels(groups, table, n)` for `groups=` (a sequence or the name of a
   metadata column), `require_nonempty()` where sample totals are divided by,
   `square_guard(n, copies, what)` before quadratic allocations, and
   `_permute.blocks(strata, table, exchangeable, name, *other_tables)` to
   obtain the permitted permutation blocks and enforce the ordered-design
   refusal (take `exchangeable: bool = False`). Bivariate
   functions follow `rma(x, y, *, data=None, ...)`.
4. **Refusals** are `PalaeoError(code, message, hint=..., **details)` with a
   stable snake_case code, a reason and, where one exists, what to do instead.
   Never return NaN for an undefined quantity without saying why in a warning
   or diagnostic.
5. **Outputs.** Data-flow steps return a container; analyses return
   `Result(name, fields, warnings, diagnostics, headline)`. Fields are plain
   numbers, strings, NumPy arrays, `Table`s (labelled, with `index_name`
   `"sample"`, `"taxon"`, `"group"` …) or nested dicts. Conventions used across
   domains: tests expose `statistic`, `p_value`, `permutations`, `exact`
   (bool), `n`; ordinations expose `scores` (samples by axes, built with
   `axis_table`), `eigenvalues`, and an explicitly named proportion such as
   `explained`; per-sample indices use `index_result()`. `warnings` are
   cautions the user should act on; `diagnostics` are notes.
6. **Monte Carlo p-values** are `(b + 1) / (m + 1)`, with `b` the number of
   permuted statistics at least as extreme as the observed one. Enumerate
   exactly when the number of distinct permutations is small and say so
   (`exact=True`). Respect `LIMITS["permutations"]`.
7. **Docstring.** First line, then what/when/when-not, the fields, and a fast
   runnable example. NumPy 2 prints scalars as `np.float64(…)`: wrap doctest
   output in `float()`, `round()` or `.tolist()`.
8. **Imports.** Module top level may import `numpy`, `scipy` and palaeokit's
   own modules. `matplotlib` is imported only inside functions in
   `palaeokit/plots/`. Never import `pandas`, `pydantic`, `sklearn`,
   `skbio` or `statsmodels`.
9. **Calling other operations inside one.** Call the undecorated kernel,
   `other.operation.kernel(...)`, so that no nested record or warning is made.
10. **Plots** live in `src/palaeokit/plots/<domain>.py` with the signature
    `plot(result, ax=None, **options) -> (fig, ax)`, using `axes()` and
    `tidy()` from `plots/_base.py`. Multi-panel figures accept `ax=None` only,
    or a sequence of axes, and return `(fig, axes)`.

## Discovery

For a compound name, use `name_terms=("spiral",)` on an operation such as
`fit_spiral` to reserve the name bonus for the informative part. All words
stay searchable, including generic verbs. Keep the existing rankings and
add at least two natural questions to the discovery fixtures.

## The evidence

The catalog requires at least one independent reference for the default and every declared choice.
`scripts/build_index.py` reads the checked calls in `oracles/<domain>/*.json`. Calls with a
combination absent from the index return `experimental`.

- `oracles/<domain>/<name>.r.json`: written by `references/r/<domain>_oracles.R`
  (use `oracle_helpers.R`; record package versions; inputs inline or by
  `$file` + SHA-256). Run it; never type expected values by hand from R output.
- `oracles/<domain>/<name>.exact.json`: closed forms, exact enumeration, hand
  truth tables. State the derivation in `source`. R-generated calculations belong to the R class.
  Mark pure metamorphic checks with `"evidence": "invariant"`. They support the invariant battery.
- `oracles/<domain>/<name>.published.json`: numbers printed in a primary
  source you have actually read (cite page, table or URL).
- `oracles/<domain>/<name>.edge.json`: adversarial inputs and their refusal
  codes: rank-deficient n ≪ p, all-zero rows and columns, single samples,
  ties, NaN/Inf, negative or fractional counts, too-few groups.

Expected values never come from palaeokit output. Tolerances are stated with a
reason (for example "LAPACK eigenvectors", "R prints 7 significant digits")
and are never widened to make a comparator agree. When palaeokit and a
comparator differ by design, write it in the conventions ledger
`docs/conventions.md` (what each computes, which one palaeokit
follows and why). When they differ and you cannot explain it, mark the oracle
file `"open_discrepancy": true`, keep the failing case out, and report it.

Stochastic results cannot match R's random stream. Check the statistic against
R, the p-value by exact enumeration on a small design (R's
`permute::how(complete = TRUE)` or a hand enumeration), and determinism under a
fixed seed.

## Checking your work

```
uv run python scripts/build_index.py                 # regenerate the index; prints tiers and uncovered variants
uv run pytest tests/test_oracles.py -k "<domain>/"   # your oracle cases
uv run pytest tests/test_<your module>.py src/palaeokit/_<your module>.py
Rscript references/r/<domain>_oracles.R             # from the repository root
```

Tests stay fast: the whole suite must run in under 120 s, so each domain's
tests should take under 8 s. Use the smallest Monte Carlo sizes that exercise
the code path.
