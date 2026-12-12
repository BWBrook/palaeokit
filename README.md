# palaeokit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25121136.svg)](https://doi.org/10.5281/zenodo.25121136)

> **Status:** Cycle 2 (`v1.1.0` — Core Analytical Parity, 156 operations across 9 domains) — archived on Zenodo ([`10.5281/zenodo.25121136`](https://doi.org/10.5281/zenodo.25121136); concept DOI [`10.5281/zenodo.24880731`](https://doi.org/10.5281/zenodo.24880731)) and developed in the open as a working scientific record. Code is MIT; text, figures and data are CC BY-SA 4.0. Nothing here is peer-reviewed.

Ecology and palaeontology statistics for Python, on data that knows what it is. **`palaeokit`** delivers broad, hardened PAST-class quantitative coverage (**156 operations across 9 domains** plus optional plotting and a root-confined MCP server) as plain Python functions over `numpy` and `scipy`, with **no R and no GUI**. It is designed for working scientists and for AI agents who would otherwise write fragile one-off scripts.

```python
import palaeokit as pk

c = pk.read_past("counts.dat", kind="counts")          # declared once; never coerced
pk.shannon(c).table                                    # one quantity per function
d = pk.distance(pk.relative(c), "bray_curtis")         # explicit, composable steps
r = pk.permanova(d, "zone", permutations=9999)         # exact or seeded & recorded
r.summary(); r.warnings; r.record; r.plot()
```

## Install

PyPI publication is planned at Cycle 6 (`v1.5.0`); install directly from GitHub (`requires-python >= 3.11`):

```sh
pip install "git+https://github.com/BWBrook/palaeokit.git@v1.1.0"           # core: numpy + scipy only
pip install "palaeokit[plot] @ git+https://github.com/BWBrook/palaeokit.git@v1.1.0"  # adds matplotlib
pip install "palaeokit[mcp] @ git+https://github.com/BWBrook/palaeokit.git@v1.1.0"   # adds MCP server
```

From a checkout (`requires-python >= 3.11`):

```sh
uv sync --all-extras
uv run python scripts/build_index.py --check
uv run pytest -q
```

`pytest` never requires R and never downloads over the network. Tests and recipes that rely on the 15 non-redistributed legacy PAST example datasets skip cleanly until fetched with checksum verification via `uv run python scripts/fetch_past.py`.

## Core design

- **Semantic containers.** `counts`, `abundance(basis=...)`, `occurrences`, `measurements`, `as_distance`, `landmarks`, `outlines`, and `Tree` (`read_newick`) are immutable, read-only, and validated at intake (both factories and direct constructors). Count-only methods (`rarefy`, `chao1`, `ace`, `fisher_alpha`, `sqs`, `count_homogeneity`) refuse proportions with a coded `PalaeoError` stating why and what applies instead. Masked arrays, missing keys, integer overflow, and string/Boolean coercions are refused rather than silently converted.
- **One quantity per function.** Every operation is a plain typed Python function returning a labelled, immutable `Result` (or container) with `.summary()`, `.warnings`, `.diagnostics`, `.to_dict()`, `.to_frame()`, and optional `.plot(ax=None) -> (fig, ax)`. No specification files or output directories are required for routine calls.
- **Automatic provenance & replay.** Every call attaches `.record`: operation name, resolved arguments, named statistical conventions, order-sensitive input SHA-256 digests, drawn RNG seed (only when a stochastic path actually executes), package version, variant maturity tier, and parent lineage. `with pk.capture("run-01"):` or `pk.save(result, "run-01")` writes a self-contained bundle; `pk.inspect_bundle` checks manifest integrity offline and `pk.replay` reruns from embedded input bytes and verifies exact integer/structural equality plus floating-point tolerances.
- **Evidence-derived maturity.** Every exported operation has a default tier of `verified` or `cross-checked`, computed mechanically by `scripts/build_index.py` from independent oracle classes under `oracles/` (`r`, `past`, `exact`, `published`, plus `edge`). Runtime `result.record.maturity` checks the exact option combination called: `pk.describe(name).variants` lists every covered tuple, and an untested option combination conservatively reports `experimental` with a `MaturityWarning` rather than inflating confidence.
- **Table hygiene & ordered-design guards.** Duplicated records, repeated data-entry blocks, near-duplicate labels, and empty samples are surfaced at intake and via `pk.check_table`. Free-permutation tests (`permanova`, `anosim`, `permdisp`, `mantel`, `partial_mantel`, `indval`, `cca`, `rda`) refuse ordered samples carrying `positions` (`ordered_design`) unless `strata=` or literal `exchangeable=True` is declared.

## Discovery & operations (156 total across 9 domains)

```python
pk.find("compare groups of samples")     # ranked operations for a question
pk.catalog("stratigraphy")               # everything in one domain
pk.describe("coniss")                    # signature, conventions, maturity, variants
print(pk.guide())                        # 60-line agent guide shipped in the wheel
```

| Domain | Operations |
| --- | --- |
| Data | `counts` `abundance` `occurrences` `measurements` `as_distance` `read_past` `read_table` `neotoma_extract` `select` `exclude` `exclude_taxa` `map_taxa` `join_metadata` `set_positions` `check_table` `relative` `hellinger` `chord` `sqrt` `log1p` `wisconsin` `clr` `distance` `log10` `detrend` `box_cox` `alr` `ilr` `replace_zeros` `interpolate_series` `read_tps` |
| Diversity | `richness` `shannon` `simpson` `fisher_alpha` `berger_parker` `chao1` `ace` `hill` `diversity` `rarefy` `coverage` `accumulation` `sqs` `beta_diversity` `count_homogeneity` `incidence_richness` `taxonomic_distinctness` `she` `diversity_test` `sad_fit` |
| Ordination | `pca` `pcoa` `nmds` `ca` `cca` `rda` `lda` `hclust` `kmeans` `seriate` `dca` `kmedoids` `neighbor_joining` |
| Multivariate | `permanova` `anosim` `permdisp` `mantel` `partial_mantel` `simper` `indval` `manova` `hotelling` `box_m` `mv_normality` `two_way_permanova` `two_way_anosim` `network_stats` |
| Univariate | `t_test` `permutation_test` `mann_whitney` `kruskal_wallis` `anova` `ols` `major_axis` `rma` `rma_groups` `rma_paired` `summary_stats` `one_sample_test` `paired_test` `normality_test` `outlier_test` `variance_test` `distribution_test` `anova_two_way` `anova_rm` `friedman` `ancova` `correlation` `contingency` `linear_model` `ar1_regression` `glm` `nonlinear_fit` `mixture` `survival` |
| Stratigraphy | `coniss` `ranges` `range_through_diversity` `range_ci` `turnover` `lomb_scargle` `acf` `ccf` `mann_kendall` `loess` `running_smooth` `redfit` `fourier_spectrum` `time_frequency` `runs_test` `smoothing_spline` `fir_filter` `smooth_series` `markov_chain` |
| Morphometrics | `landmarks` `outlines` `circular_summary` `rayleigh` `rao_spacing` `watson_u2` `watson_williams` `procrustes` `efa` `clark_evans` `ripley_k` `bookstein` `remove_size` `multivariate_allometry` `tps` `shape_regression` `disparity` `mardia_watson_wheeler` `circular_correlation` `spherical_summary` `quadrat_dispersion` `moran_correlogram` `cla` |
| Calibration | `mat` `wa` `wapls` |
| Phylogenetics | `read_newick` `pic` `pgls` `phylo_rma` |

## Command line & MCP server

```sh
palaeokit find "zonation of a pollen core"
palaeokit describe coniss
palaeokit run steps.json --save run-01
palaeokit inspect run-01 && palaeokit replay run-01
palaeokit-mcp --root /path/to/session      # optional stdio server, root-confined
```

The MCP server exposes seven tools (`guide`, `catalog`, `find`, `describe`, `call`, `get`, `bundle`) generated directly from the operation registry and typed signatures. Every file-typed parameter (bare path, `{"$file": ...}`, or symlink) and every bundle path is strictly confined to `--root`.

## Verification & notable conventions

- **Oracles & baselines:** `oracles/` stores every verification case as data (`156` operations: `101` verified, `55` cross-checked, `0` experimental), executed by `tests/test_oracles.py`. `references/r/` records offline R comparators and pins `47` CRAN R packages in `references/r/renv.lock`. The tests read frozen outputs and run completely without R; `references/past/` holds 1,059 PAST 5.4 capture values; `references/blind/` holds independent blind fixtures; `references/baseline-0dae926/` holds frozen golden masters for the 7 ported `palaeo-agent 0.2` kernels (`rarefy`, `pcoa`, `permanova`, `coniss`, `rma`, `rma_paired`, `count_homogeneity`), used strictly as regression evidence.
- **Conventions ledger:** [`docs/conventions.md`](docs/conventions.md) documents every formula and every deliberate difference from PAST 5.4 and R. Key Cycle 1 defaults:
  - `turnover(method="three_timer")` defaults to Alroy's `correction="adjacent"` (`divDyn`); `"focal"` (PAST manual) and `"none"` are explicit options, and optional `durations` scales all turnover rates.
  - `distance(..., method="raup_crick")` uses the observed taxon pool $P_{\text{obs}}$ (`vegan::vegdist("raup")`), making it invariant to empty columns left after subsetting.
  - `permdisp` defaults to Anderson (2006) / `vegan::permutest` within-group centred residual permutation with `(b + 1)/(B + 1)` counting.
  - Free-permutation tests refuse ordered samples (`ordered_design`) unless `strata=` or literal `exchangeable=True` is supplied.
  - `chao1` keeps the PAST small-sample `(n - 1)/n` default, with `small_sample=False` matching `vegan::estimateR`.
- **Worked recipes:** `recipes/past/` reproduces 12 of the 14 Hammer, Harper & Ryan (2001) PAST case studies and `recipes/analyses/` reproduces seven prior worked analyses, each in `<= 40` lines and gated against `MaturityWarning`.

## Cycle 2 scope

Cycle 2 adds comparative methods on labelled trees, spectral and multivariate tests, shape analysis, compositional transforms and diversity estimators. The development inventory records the 90 existing and 66 added operations. The conventions ledger gives formulas, options and comparator differences. [Cycle 2 inventory](docs/cycle-2-plan.md) · [Conventions](docs/conventions.md)

## Development history & AI roles

This repository began as `BWBrook/palaeo-agent` (Sprints 1–15, preserved at tag `archive-sprint15-pre-rebase`, with reviewed Sprint 1–15 discussions in [`docs/correspondence/`](docs/correspondence/)). Both Cycle 1 (`v1.0.0`, Track B rebase) and Cycle 2 (`v1.1.0`, additive Core Analytical Parity against PAST 5.4 and Hammer & Harper 2024) were led by **Barry W. Brook** (University of Tasmania) with independent frontier-model sessions:

- **OpenAI Codex (`gpt-6.2-astra`)**: built the Cycle 2 backbone selected unanimously (`3–0`) in cross-critique and executed Cycle 2 Stage B4 hardening (`1bd6282`) and Stage B4.1 remediation (`bb7d0f7`). In Cycle 1, contributed independent B1–B3 designs/critiques and executed Stage B4 hardening (`53aecaa`).
- **Anthropic Claude (`Fable 5.2`)**: built the Cycle 1 backbone (`3–0`) and performed the Cycle 1 Stage B5 audit (`GO`); in Cycle 2, contributed the B1–B3 CRAN R-package oracle suite, `Tree` API, `@operation` contract improvements, and scaling/discovery harnesses harvested in B4, and performed the independent read-only Stage B5 (`FIX-FIRST`) and Stage B5.1 delta audit (`GO`).
- **Google Gemini (`Gemini 4 Carbon High`)**: contributed independent B1–B3 designs, implementations, and critiques across both cycles (Cycle 1 `raup_crick`, EFA canonicalisation, reader disambiguation, and plotting fixes; Cycle 2 clean-room `downweight` and `dplR::redfit` oracle suite harvested in B4).
- **Continuing adviser (`Google Gemini 4 Neon`)**: orchestrated context isolation, the three-way PAST 5.4 / Hammer & Harper (2024) gap audit, Charter lock, independent R-free verification and live reproducers, adjudication, and PR/release integration.

## Repository map

| Path | Contents |
| --- | --- |
| `src/palaeokit/` | Package source; `guide.md` is the 60-line agent guide shipped in the wheel |
| `oracles/`, `references/` | Oracle cases, R reference generators (`renv.lock`), PAST 5.4 captures, blind fixtures, golden masters |
| `tests/` | Oracle runner, invariant suites, kernel regressions, MCP/CLI & recipe gates |
| `recipes/` | 12 PAST case-study recipes and 7 worked-analysis recipes (`<= 40` lines each) |
| `docs/` | `conventions.md`, `adding-operations.md`, `cycle-1-plan.md`, `cycle-2-plan.md`, `past-validation.md`, frozen 0.2 contracts, and archived Sprint 1–15 `correspondence/` snapshots |
| `analyses/` | Reports and data from seven worked analyses made with `palaeo-agent 0.2` (historical record) |
| `benchmarks/past/` | Legacy dataset inventory and committed reference values |
| `scripts/` | Index builder (`build_index.py`), dataset fetcher (`fetch_past.py`), scaling benchmark, wheel gate |

## Licence & third-party material

Code is MIT ([`LICENSE`](LICENSE)); text, figures and data are CC BY-SA 4.0 ([`LICENSE-CONTENT`](LICENSE-CONTENT)). PAST, its manual, the 2001 case-study pages and the example datasets retain their own terms and are not redistributed here apart from two small attributed datasets (`dielasma.dat`, `llanvirn.dat`): see [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Citation

Cite `palaeokit 1.1.0` via [`CITATION.cff`](CITATION.cff) or Zenodo DOI [`10.5281/zenodo.25121136`](https://doi.org/10.5281/zenodo.25121136) (concept DOI for all versions: [`10.5281/zenodo.24880731`](https://doi.org/10.5281/zenodo.24880731); previous release `v1.0.0`: [`10.5281/zenodo.24880732`](https://doi.org/10.5281/zenodo.24880732)).
