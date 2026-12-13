"""Stratigraphically constrained incremental sum-of-squares clustering (CONISS) with broken-stick retention.

The ported, verified kernel of palaeo-agent 0.2 (sprint 14), numerically unchanged. Every clustering
decision is made in exact rational arithmetic on coordinates that are the nearest binary64 values to
the exact proportions (or their square roots); every reported number is the nearest binary64 value to
its exact quantity.
"""

import math
from fractions import Fraction
from typing import Literal

import numpy as np

from ._data import Abundance, Counts, as_container, require_nonempty
from ._errors import PalaeoError, guard_bytes, option
from ._registry import operation
from ._result import Result, Table

MAX_SAMPLES = 2_000
MAX_CELLS = 500_000
NORMAL_MIN = Fraction(1, 2**1022)
SMALL_MARGIN = Fraction(1, 10**9)
RETENTION_RULE = "broken_stick_consecutive_prefix"
TRANSFORMS = ("relative_abundance", "hellinger")
LIMITATIONS = (
    "Greedy agglomerative hierarchy under the adjacency constraint; not the optimal k-zone segmentation for every k",
    "Broken-stick retention is a heuristic comparison, not a significance test; no p-values or boundary intervals",
    "Equal sample weights; count sampling error is not propagated",
    "Adjacency is table order; gaps between positions carry no weight",
)


def nearest_double(numerator: int, denominator: int, *, root: bool = False) -> float:
    """The binary64 value nearest to a/b, or to sqrt(a/b), ties to even; a >= 0, b > 0 integers.

    Pure integer work with a fixed number of operations: the exponent is placed from bit lengths, the
    significand is an integer quotient (or integer square root), and one exact comparison rounds it.
    """
    if numerator < 0 or denominator <= 0:
        raise ValueError("nearest_double needs a nonnegative numerator and positive denominator")
    if numerator == 0:
        return 0.0
    shift = numerator.bit_length() - denominator.bit_length()
    exponent = (shift // 2 if root else shift) - 53
    for _ in range(4):
        exponent = max(exponent, -1074)
        scale = -2 * exponent if root else -exponent
        a, b = (numerator << scale, denominator) if scale >= 0 else (numerator, denominator << -scale)
        significand = math.isqrt(a // b) if root else a // b
        if significand >= 2**53:
            exponent += 1
        elif significand < 2**52 and exponent > -1074:
            exponent -= 1
        else:
            break
    else:
        raise AssertionError("exponent placement did not converge")
    left, right = (4 * a, (2 * significand + 1) ** 2 * b) if root else (2 * a, (2 * significand + 1) * b)
    if left > right or (left == right and significand % 2):
        significand += 1
    try:
        return math.ldexp(significand, exponent)
    except OverflowError as exc:
        raise PalaeoError("numerical_range", "A reported quantity exceeds the binary64 range") from exc


def _double(value: Fraction) -> float:
    return nearest_double(value.numerator, value.denominator)


def check_size(n, n_taxa):
    if n < 3:
        raise PalaeoError("insufficient_samples", "CONISS needs at least three retained samples", retained=n)
    if n > MAX_SAMPLES or n * n_taxa > MAX_CELLS:
        raise PalaeoError("resource_limit", "Table exceeds the exact-arithmetic budget of CONISS", samples=n,
                          cells=n * n_taxa, limit_samples=MAX_SAMPLES, limit_cells=MAX_CELLS,
                          hint=f"At most {MAX_SAMPLES} samples and {MAX_CELLS} cells; merge rare taxa or split the sequence.")
    guard_bytes(8 * n * n_taxa, "CONISS coordinates")


def coordinates(values, transform, sample_ids, taxon_ids):
    """Nearest doubles to the exact row proportions (or their square roots); refuses non-normal positives."""
    rows = []
    for sample, row in zip(sample_ids, values, strict=True):
        exact = [Fraction(value) for value in row]
        total = sum(exact)
        output = []
        for taxon, value in zip(taxon_ids, exact, strict=True):
            proportion = value / total
            coordinate = nearest_double(proportion.numerator, proportion.denominator, root=transform == "hellinger")
            if proportion > 0 and coordinate < 2.0**-1022:
                raise PalaeoError("numerical_range", "A positive cell gives a coordinate below the smallest normal double",
                                  sample_id=sample, taxon_id=taxon)
            output.append(coordinate)
        rows.append(output)
    return rows


def integer_rows(rows):
    """Coordinates as integers on one common power-of-two scale: x = integer / 2**power exactly."""
    ratios = [[value.as_integer_ratio() for value in row] for row in rows]
    power = max((denominator.bit_length() - 1 for row in ratios for _, denominator in row), default=0)
    return [[numerator << (power - denominator.bit_length() + 1) for numerator, denominator in row]
            for row in ratios], power


def _hierarchy(integers, power):
    """Greedy adjacent-only Ward merges on exact integer sums. Costs are exact Fractions."""
    sums = [list(row) for row in integers]
    scale = Fraction(1, 4**power)
    n = len(sums)
    size, first, last = [1] * n, list(range(n)), list(range(n))
    clusters = list(range(n))

    def cost(a, b):
        na, nb = size[a], size[b]
        return Fraction(sum((nb * x - na * y) ** 2 for x, y in zip(sums[a], sums[b], strict=True)), na * nb * (na + nb))

    costs = [cost(i, i + 1) for i in range(n - 1)]
    merges, cumulative = [], Fraction(0)
    while len(clusters) > 1:
        j = min(range(len(costs)), key=lambda k: (costs[k], k))
        runner = min((c for k, c in enumerate(costs) if k != j), default=None)
        a, b = clusters[j], clusters[j + 1]
        c = costs[j] * scale
        cumulative += c
        merges.append({"boundary": last[a] + 1, "left": (first[a], last[a], size[a]), "right": (first[b], last[b], size[b]),
                       "cost": c, "runner_up": None if runner is None else runner * scale, "cumulative": cumulative})
        sums[a] = [x + y for x, y in zip(sums[a], sums[b], strict=True)]
        size[a] += size[b]
        last[a] = last[b]
        del clusters[j + 1], costs[j]
        if j > 0:
            costs[j - 1] = cost(clusters[j - 1], a)
        if j < len(clusters) - 1:
            costs[j] = cost(a, clusters[j + 1])
    return merges, scale


def zone_ss(members, scale):
    """Exact within-zone sum of squares about the zone centroid."""
    size = len(members)
    square = sum(value * value for row in members for value in row)
    return Fraction(size * square - sum(sum(column) ** 2 for column in zip(*members)), size) * scale


def broken_stick(merges):
    m = len(merges)
    total = merges[-1]["cumulative"]
    harmonic, suffix = [Fraction(0)] * (m + 2), Fraction(0)
    for j in range(m, 0, -1):
        suffix += Fraction(1, j)
        harmonic[j] = suffix
    records = []
    for r in range(1, m + 1):
        gain, expected = merges[m - r]["cost"], total / m * harmonic[r]
        records.append({"rank": r, "zones": r + 1, "gain": gain, "expected": expected, "exceeds": gain > expected})
    return records


def retention(records):
    stopped = next((record["rank"] for record in records if not record["exceeds"]), None)
    passing = len(records) if stopped is None else stopped - 1
    later = [] if stopped is None else [record["rank"] for record in records[stopped:] if record["exceeds"]]
    return {"rule": RETENTION_RULE, "selected_zones": 1 + passing, "stopped_at_rank": stopped, "later_exceedances": later}


def zonation(values, *, transform, sample_ids, taxon_ids, positions):
    """The complete CONISS record from validated values and checked positions."""
    rows = coordinates(values, transform, sample_ids, taxon_ids)
    n = len(rows)
    integers, power = integer_rows(rows)
    merges, scale = _hierarchy(integers, power)
    m = len(merges)
    stick = broken_stick(merges)
    kept = retention(stick)
    k = kept["selected_zones"]
    step_of = {record["boundary"]: step for step, record in enumerate(merges, start=1)}
    boundaries = [{"boundary": b, "left_id": sample_ids[b - 1], "right_id": sample_ids[b],
                   "left_position": positions[b - 1], "right_position": positions[b],
                   "merge_step": step_of[b], "split_rank": m - step_of[b] + 1} for b in range(1, n)]
    cuts = [record["boundary"] for record in boundaries if record["split_rank"] <= k - 1]
    edges = [0, *cuts, n]
    zones = []
    for label, (start, stop) in enumerate(zip(edges, edges[1:]), start=1):
        zones.append({"label": label, "first_id": sample_ids[start], "last_id": sample_ids[stop - 1],
                      "first_position": positions[start], "last_position": positions[stop - 1], "size": stop - start,
                      "within_ss": zone_ss(integers[start:stop], scale)})
    reported = ([record["cost"] for record in merges] + [record["runner_up"] for record in merges if record["runner_up"] is not None]
                + [record["cumulative"] for record in merges] + [record["expected"] for record in stick]
                + [zone["within_ss"] for zone in zones])
    tiny = [value for value in reported if 0 < value < NORMAL_MIN]
    if tiny:
        raise PalaeoError("numerical_range", "A positive reported quantity is below the smallest normal double",
                          count=len(tiny))
    warnings = []
    close = [{"step": step, "exact_tie": record["runner_up"] == record["cost"]}
             for step, record in enumerate(merges, start=1)
             if record["runner_up"] is not None and record["runner_up"] - record["cost"] <= SMALL_MARGIN * record["runner_up"]]
    if close:
        warnings.append({"code": "small_margin_merge",
                         "message": "Merge choices within 1e-9 relative of the runner-up; exact for these coordinates, but a tiny data change could alter them",
                         "details": {"steps": close}})
    checked = stick if kept["stopped_at_rank"] is None else stick[:kept["stopped_at_rank"]]
    marginal = [record["rank"] for record in checked
                if abs(record["gain"] - record["expected"]) <= SMALL_MARGIN * record["expected"]]
    if marginal:
        warnings.append({"code": "small_margin_retention",
                         "message": "Broken-stick comparisons within 1e-9 relative of the expectation; exact for these coordinates, but a tiny data change could alter the retained zones",
                         "details": {"ranks": marginal}})
    if merges[-1]["cumulative"] == 0:
        warnings.append({"code": "zero_dispersion", "message": "All coordinates are identical; one zone is kept", "details": {}})
    ids = sample_ids
    return {
        "positions": positions,
        "merges": [{"step": step, "boundary": record["boundary"],
                    "left_first_id": ids[record["left"][0]], "left_last_id": ids[record["left"][1]], "left_size": record["left"][2],
                    "right_first_id": ids[record["right"][0]], "right_last_id": ids[record["right"][1]], "right_size": record["right"][2],
                    "cost": _double(record["cost"]),
                    "runner_up_cost": None if record["runner_up"] is None else _double(record["runner_up"]),
                    "cumulative": _double(record["cumulative"])}
                   for step, record in enumerate(merges, start=1)],
        "boundaries": boundaries,
        "total_dispersion": _double(merges[-1]["cumulative"]),
        "broken_stick": [{**record, "gain": _double(record["gain"]), "expected": _double(record["expected"])} for record in stick],
        "retention": kept,
        "zones": [{**zone, "within_ss": _double(zone["within_ss"])} for zone in zones],
        "warnings": warnings,
    }


def _table(records, index_key, columns):
    return Table({name: [record[name] for record in records] for name in columns},
                 index=[str(record[index_key]) for record in records], index_name=index_key)


@operation(domain="stratigraphy",
           summary="CONISS: stratigraphically constrained cluster analysis of a sequence, with broken-stick zone retention",
           keywords=("coniss", "constrained", "cluster", "clustering", "stratigraphic", "zones", "zonation", "zone", "pollen",
                     "diagram", "incremental", "sum", "squares", "ward", "broken", "stick", "dendrogram", "grimm", "core"),
           conventions=("adjacency is table order: only neighbouring samples or zones may merge",
                        "merge cost = increase in total within-zone sum of squares (Ward's criterion on squared Euclidean "
                        "distance), as in Grimm (1987) and rioja::chclust(method='coniss')",
                        "coordinates are row proportions ('relative_abundance') or their square roots ('hellinger'), "
                        "rounded once to binary64; all decisions thereafter are exact rational arithmetic",
                        "ties in merge cost break towards the lowest table index",
                        "dendrogram height = cumulative dispersion (total within-zone sum of squares) after each merge",
                        "zones retained = 1 + the longest prefix of split ranks whose gain exceeds the broken-stick expectation "
                        "(Bennett 1996)"),
           variants=("transform",), plot="stratigraphy:diagram")
def coniss(x, *, transform: Literal["relative_abundance", "hellinger"]):
    """Stratigraphically constrained incremental sum-of-squares clustering (CONISS) of an ordered sequence.

    `x` is a Counts or Abundance table whose rows are levels in stratigraphic order and which carries
    positions (depths or ages; attach them with `set_positions` or `positions=` when declaring). Rows
    are clustered in table order: each step merges the adjacent pair of zones whose union least
    increases the total within-zone sum of squares of the transformed rows. `transform` is
    "relative_abundance" (row proportions) or "hellinger" (their square roots). Positions may increase
    or decrease down the table; they label the levels but never enter the costs.

    Use it to zone pollen, diatom or other assemblage sequences. It is descriptive: the broken-stick
    rule (Bennett 1996) suggests how many zones exceed what random splits of the same total dispersion
    would give, but it is not a significance test. At least three samples are needed, and the exact
    arithmetic is limited to 2,000 samples and 500,000 cells.

    Fields: `zones` (one row per retained zone), `boundaries` (every gap between adjacent samples with
    its merge step and split rank; `retained` marks zone boundaries), `merges` (the hierarchy: cost,
    runner-up cost and cumulative dispersion of each merge), `broken_stick` (gain and expectation of
    each split rank), `retention`, `selected_zones`, `total_dispersion`, and `proportions` and
    `positions` for the stratigraphic diagram drawn by `.plot()`.

    >>> import palaeokit as pk
    >>> c = pk.counts([[30, 5, 1], [28, 6, 2], [4, 25, 9], [3, 27, 8], [2, 24, 12]],
    ...               positions=[10, 20, 30, 40, 50])
    >>> r = pk.coniss(c, transform="hellinger")
    >>> r.selected_zones, r.zones["first_id"].tolist()
    (2, ['1', '3'])
    """
    option(transform, TRANSFORMS, "transform")
    table = as_container(x, (Counts, Abundance), "coniss", "CONISS clusters row proportions of an assemblage")
    require_nonempty(table, "coniss")
    check_size(len(table.samples), len(table.taxa))
    if table.positions is None:
        raise PalaeoError("missing_positions", "CONISS needs the samples' stratigraphic positions (depth or age) in table order",
                          hint="Attach them with set_positions(x, depths, name='depth', unit='cm') or positions= when declaring.")
    positions = list(table.positions.values)
    samples, taxa = list(table.samples), list(table.taxa)
    record = zonation(table.values.tolist(), transform=transform, sample_ids=samples, taxon_ids=taxa, positions=positions)
    k = record["retention"]["selected_zones"]
    for item in record["boundaries"]:
        item["retained"] = item["split_rank"] <= k - 1
    merges = [{**item, "runner_up_cost": math.nan if item["runner_up_cost"] is None else item["runner_up_cost"]}
              for item in record["merges"]]
    values = np.asarray(table.values, dtype=float)
    proportions = values / values.sum(axis=1, keepdims=True)
    retention_record = dict(record["retention"])
    fields = {
        "transform": transform, "n": len(samples), "n_taxa": len(taxa), "samples": tuple(samples), "taxa": tuple(taxa),
        "positions": np.asarray(positions, dtype=float), "position_name": table.positions.name,
        "position_unit": table.positions.unit, "selected_zones": k,
        "zones": _table(record["zones"], "label", ("first_id", "last_id", "first_position", "last_position", "size", "within_ss")),
        "boundaries": _table(record["boundaries"], "boundary", ("left_id", "right_id", "left_position", "right_position",
                                                                "merge_step", "split_rank", "retained")),
        "merges": _table(merges, "step", ("boundary", "left_first_id", "left_last_id", "left_size", "right_first_id",
                                          "right_last_id", "right_size", "cost", "runner_up_cost", "cumulative")),
        "broken_stick": _table(record["broken_stick"], "rank", ("zones", "gain", "expected", "exceeds")),
        "retention": retention_record, "total_dispersion": record["total_dispersion"],
        "proportions": Table({taxon: proportions[:, j] for j, taxon in enumerate(taxa)}, index=samples, index_name="sample"),
    }
    diagnostics = [{"code": "descriptive_zonation", "message": "; ".join(LIMITATIONS), "details": {}}]
    return Result("coniss", fields, warnings=[*table.warnings, *record["warnings"]], diagnostics=diagnostics,
                  headline=("selected_zones", "zones"))
