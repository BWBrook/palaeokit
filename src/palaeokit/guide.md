# palaeokit in 60 lines

Ecology and palaeontology statistics on data that knows what it is. `import palaeokit as pk`.

## Find things
- `pk.find("related species regression")`, `pk.catalog("ordination")`, `pk.describe("redfit")` give names, signatures and evidence.
- Every operation is a plain function: arrays, lists, dicts and pandas/polars DataFrames go in; labelled results come out.

## Declare what the numbers are (once)
- `pk.counts(x)` exact integer specimens; `pk.abundance(x, basis="percent"|"proportion"|"quantity")`;
  `pk.occurrences(x)` presence/absence; `pk.measurements(x)` continuous variables.
- File readers include `read_past`, `read_table`, `neotoma_extract`, `read_tps` for shapes and `read_newick` for trees.
- Rows are samples; pass `orientation="taxa_by_samples"` otherwise. Order: `positions=depths` or `.set_positions(...)`.
- Match tree tips to measurement sample IDs. Landmark tensors carry XY or XYZ coordinates. Declare a flat XYZ table with `dimensions=3`.

## Compose
```python
c = pk.read_past("counts.dat", kind="counts").exclude(empty=True, reason="barren levels")
pk.shannon(c).table                                   # one quantity per function
d = pk.distance(pk.relative(c), "bray_curtis")        # transforms and distances are explicit steps
o = pk.pcoa(d, dimensions=2); o.scores; o.plot()
t = pk.permanova(d, groups, permutations=9999)        # exact enumeration or recorded Monte Carlo seed
z = pk.coniss(c.set_positions(depth, name="depth"), transform="relative_abundance"); z.plot()
```
- Bivariate: `pk.rma(x, y, transform="log10", confidence=0.95, null_magnitude=1.0)` or `pk.rma("L", "W", data=m)`.
- Groups: a sequence of labels or the name of a metadata column (`pk.join_metadata(c, table)`).

## Read a result
- `r.summary()`, fields as attributes (`r.p_value`, `r.scores`), `r.keys()`, `r.to_dict()`, tables via `.to_frame()`.
- `r.warnings` need a decision from you; `r.diagnostics` are context. Report both.
- `r.record` is automatic provenance: resolved arguments, named conventions, input hashes, seed, lineage, maturity.
- `r.plot()` returns figure and axes. Use `z.plot(ax=axes)`, `pca_result.plot(kind="scree")` or `nmds_result.plot(kind="shepard")`.

## Refusals are information
Errors are `pk.PalaeoError` with `.code`, a reason and a `.hint`. The common ones:
- `requires_counts`: rarefaction, Chao1, ACE, Fisher's alpha, SQS and count homogeneity need specimens, not proportions.
- `undeclared_kind`: declare the table first. `empty_samples`: `exclude(x, empty=True, reason=...)`.
- `closure_mismatch`: the rows do not sum to the declared basis. `order_mismatch`: positions are not monotonic.
- `nonidentifiable_axes`: the requested PCoA cutoff splits tied eigenvalues; the hint lists valid dimensions.
- `missing_pairs`: pass `missing="drop_pairs"` deliberately. `resource_limit`: raise `pk.limits(...)` deliberately.
Do not work around a refusal by rounding, rescaling or filling; say what was refused and why.

## Conventions worth knowing
- `simpson` defaults to Gini–Simpson 1 − D; `form="dominance"` and `"inverse"` are named options.
- `jaccard` and `sorensen` are binary; `ruzicka` and `bray_curtis` are quantitative. Distances are dissimilarities
  (PAST reports similarity 1 − d). No transform is applied implicitly.
- Monte Carlo p-values are (b + 1)/(m + 1); small designs are enumerated exactly (`exact=True`).
- Ordered samples raise `ordered_design` for permutation tests. Supply `strata=` or justify free exchange with `exchangeable=True`.
- Zones from `coniss` are descriptive; testing them with PERMANOVA on the same data is circular.
- `docs/conventions.md` records every convention and each intentional difference from PAST 5.4 and R.

## Keep or share a run (optional)
```python
with pk.capture("run-01"):            # or pk.save(result, "run-01")
    ...                               # ordinary calls; no paths or specs inside
pk.inspect_bundle("run-01"); pk.replay("run-01").ok
```
CLI: `palaeokit find|catalog|describe|guide|run steps.json|inspect|replay`. MCP: `palaeokit-mcp --root DIR`.

`r.record.maturity` rates the selected options. `pk.describe(name).variants` lists their oracle classes.
