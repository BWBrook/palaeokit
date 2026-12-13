"""Section truth tables and subset enumeration for Guex (1991), PAST 5.4 pp. 14–16, 282–285."""

from itertools import combinations

from _reference3 import batch, case, exact, refusal, step


def powerset_cliques(labels, edges):
    complete = [
        set(group)
        for i in range(1, len(labels) + 1)
        for group in combinations(labels, i)
        if all(pair in edges for pair in combinations(group, 2))
    ]
    return sorted(sorted(row) for row in complete if not any(row < other for other in complete))


def main():
    checks = []
    for order in ("bottom_up", "top_down"):
        down = order == "top_down"
        rows = [[1, 0], [1, 1], [0, 1]]
        if down:
            rows.reverse()
        common = dict(taxa=["A", "B"], direction=order)
        one = step("sections", "s", values=rows, section_ids=["x"] * 3, **common)
        two = step("sections", "e", values=[[0, 1, 1, 2]], section_ids=["x"], layout="events", **common)
        checks.extend(
            [
                case(order, [one], exact("s.levels", [2, 1, 0] if down else [0, 1, 2]), exact("s.values", rows)),
                case("events-" + order, [two], exact("e.values", [[0, 1, 1, 2]])),
                case("forward-" + order, [one, step("convert_sections", x="@s")], exact("out.values", [[0, 1, 1, 2]])),
                case("reverse-" + order, [two, step("convert_sections", x="@e")], exact("out.values", rows)),
                case(
                    "exclude-" + order,
                    [one, step("exclude_horizons", x="@s", horizons=["h2"], reason="mixing")],
                    exact("out.values", rows[::2]),
                    exact("out.horizons", ["h1", "h3"]),
                ),
            ]
        )
        examples = [
            ("past", ". A B\n_0_x-1 1 0\n_1_y-1 0 1\n_0_z-1 1 1", {}, [[1, 0], [0, 1], [1, 1]]),
            ("biograph", "SAMPLES\nX 1 1\nX 2 1 2", {"dictionary": "1 A\n2 B\n"}, [[1, 0], [1, 1]]),
            ("biograph", "DATUM\nX A 0 1\nX B ? 1", {}, [[0, 1, None, 1]]),
            (
                "rasc",
                "X 4 2-3 1\n" if down else "X 1 2-3 4\n",
                {"dictionary": "1 FAD A\n2 LAD A\n3 FAD B\n4 LAD B\n", "depths": "X 2 1 0\n" if down else "X 0 1 2\n"},
                [[0, 1, 1, 2]],
            ),
            (
                "conop",
                "1 1 1 0 1 1\n1 2 1 1 2 2\n2 1 1 1 2 1\n2 2 1 2 3 2",
                {"events": "1 'aa' 'A'\n2 'bb' 'B'\n", "sites": "1 'x' 1 'Well X' 1\n"},
                [[0, 1, 1, 2]],
            ),
        ]
        for i, (fmt, source, options, expected) in enumerate(examples):
            read = step("read_sections", direction=order, source=source, format=fmt, **options)
            checks.append(
                case(
                    f"{fmt}-{i}-{order}",
                    [read],
                    exact("out.values", expected),
                    exact("out.taxa", ["A", "B"]),
                    exact("out.direction", order),
                )
            )
    # Enumerate the clique complex directly for a three-bed sequence.
    labels = list("abcde")
    pairs = ["ab", "bc", "cd", "de"]
    expected = powerset_cliques(labels, {tuple(e) for e in pairs})
    series = step(
        "sections",
        "s",
        values=[[int(t in p) for t in labels] for p in pairs],
        taxa=labels,
        section_ids=["X"] * 4,
        direction="bottom_up",
    )
    checks.append(
        case(
            "chain",
            [series, step("unitary_associations", x="@s")],
            exact("out.cliques", expected),
            exact("out.uas", [list(v) for v in pairs]),
            exact("out.identified", [1] * 4),
            exact("out.n_cycles", 0),
        )
    )
    bad = [
        refusal(
            "reversed",
            [step("sections", values=[[1, 0]], layout="events", taxa=["x"], section_ids=["X"], direction="bottom_up")],
            "reversed_range",
        ),
        refusal("unknown", [one, step("exclude_horizons", x="@s", horizons="h4", reason="test")], "unknown_horizon"),
        refusal(
            "unpaired",
            [
                step(
                    "sections",
                    "s",
                    values=[[1, None]],
                    layout="events",
                    taxa=["x"],
                    section_ids=["X"],
                    direction="bottom_up",
                ),
                step("convert_sections", x="@s"),
            ],
            "incomplete_range",
        ),
        refusal(
            "companion",
            [step("read_sections", source="X 1 2\n", format="rasc", direction="top_down")],
            "missing_companion",
        ),
        refusal("wrong-layout", [two, step("unitary_associations", x="@e")], "invalid_sections"),
        refusal(
            "empty",
            [
                step("sections", "s", values=[[0]], section_ids=["X"], taxa=["a"], direction="bottom_up"),
                step("unitary_associations", x="@s"),
            ],
            "empty_sections",
        ),
    ]
    batch(
        __file__,
        "stratigraphy",
        "sections",
        checks,
        bad,
        "Enumerate all subsets satisfying every edge. Compare maximal members and ordered pair beds. "
        "Paired first and last heights read by inspection including ties, missing endpoints and zero.",
    )


if __name__ == "__main__":
    main()
