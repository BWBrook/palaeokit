# Worked recipes

Short, runnable scripts (at most 40 lines each) that answer a real question with `palaeokit`.

- `past/caseNN_*.py` covers all 14 case studies of Hammer, Harper & Ryan (2001), *PAST:
  Paleontological statistics software package for education and data analysis*, Palaeontologia
  Electronica 4(1). Case 6 compares resolved cladograms, character reconstructions and clade
  support. Case 14 compares unitary associations with and without a suspect horizon.
  Cases 9 and 10 use correspondence analysis where the original used detrended correspondence
  analysis.
- `analyses/*.py`: the core question of each of the seven worked analyses under `analyses/`.

Run one from the repository root:

    uv run python recipes/past/case08_llanvirn_diversity.py

Each script defines `main()` returning a dict of its key numbers and prints it when run. Fifteen of
the legacy datasets are fetched, not bundled: `uv run python scripts/fetch_past.py` (checksum
verified). `tests/test_recipes.py` runs every recipe, skips those whose data are absent, and checks
the numbers in `past/expected.json` and `analyses/expected.json` against values printed in the 2001
case studies, computed independently in R, or recorded by the earlier analyses. Each expectation states its source and tolerance.
