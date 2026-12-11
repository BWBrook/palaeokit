"""Adapt selected frozen package outputs to palaeokit's public arguments and units.

With no argument the input is the read-only B4 harvest packet. An alternative input
directory can supply oracles/ and references-r/ containing the original exports and
their generators. The digests identify both inputs before adaptation.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "output/b4-harvest/claude-oracles"


def fields(case, mapping):
    results = []
    for e in case["expect"]:
        name = e["path"].partition(".")[2]
        if name in mapping:
            results.append(dict(e, path="r." + mapping[name]))
    return results


def adapt(op, case, original):
    args = case["steps"][-1]["args"]
    if op == "hotelling":
        if "mu" in args:
            args["mean"] = args.pop("mu")
        if args.pop("paired", False):
            args["design"] = "paired"
        elif "y" in args:
            args["design"] = "two_sample"
    elif op == "box_m":
        case["expect"] = fields(case, {"chi2": "chi_square", "chi2_df": "df", "p_value": "p_value", "statistic": "statistic"})
    elif op == "mv_normality":
        kind = args.pop("test")
        stats, probs = [e for e in case["expect"] if e["path"].startswith("r.tests.")]
        if kind == "mardia":
            case["expect"] = fields(case, {"coefficients.b1p": "skewness", "coefficients.b2p": "kurtosis"})
            for e, names in ((stats, ["skewness_statistic", None, "kurtosis_z"]),
                             (probs, ["skewness_p", "corrected_skewness_p", "kurtosis_p"])):
                case["expect"].extend(dict(e, path="r." + name, value=v) for name,v in zip(names,e["value"]) if name)
        else:
            case["expect"] = [dict(e, path="r."+name, value=e["value"][0]) for name,e in
                              (("doornik_hansen", stats), ("doornik_hansen_p", probs))]
    elif op == "kmedoids":
        labels = case["steps"][0]["args"]["samples"]
        n = len(labels)
        ex = {e["path"][2:]: e for e in case["expect"]}
        medoids = ex["medoids"]["value"]
        ordered = sorted(medoids, key=labels.index)
        ids = [1 + ordered.index(m) for m in medoids]
        case["expect"] = [dict(ex["medoids"], value=ordered),
                          dict(ex["membership.cluster"], value=[ids[i-1] for i in ex["membership.cluster"]["value"]]),
                          dict(ex["objective"], path="r.mean_dissimilarity"),
                          dict(ex["objective"], value=n*ex["objective"]["value"], atol=n*ex["objective"]["atol"]),
                          dict(ex["objective_build"], path="r.build_objective", value=n*ex["objective_build"]["value"],
                               atol=n*ex["objective_build"]["atol"])]
        if "silhouette.width" in ex:
            case["expect"].extend([ex["silhouette.width"], dict(ex["average_silhouette"], path="r.mean_silhouette")])
    elif op == "neighbor_joining":
        args.pop("clamp_negative")
        key = case["id"].removeprefix("ape-nj-")
        ref = original["reference"][key]
        labels = ref["samples"]
        order = sorted(range(len(labels)), key=labels.__getitem__)
        case["expect"] = [{"path":"t.patristic()", "value":[[ref["patristic"][i][j] for j in order] for i in order],
                           "rtol":1e-12,"atol":1e-12,"reason":"ape::cophenetic.phylo on the ape::nj tree, both axes in tip-label order"}]
    elif op == "survival":
        args["method"] = {"log_rank":"logrank"}[args.pop("test")]
        km = fields(case, {"km.time": "curves.time", "km.n_risk": "curves.risk", "km.survival": "curves.survival"})
        # survfit emits one curve per stratum. The native table interleaves strata by time.
        strata_order = sorted(set(zip(args["groups"], args["time"])))
        row_order = sorted(range(len(strata_order)), key=lambda i: strata_order[i][::-1])
        for field in km:
            field["value"] = [field["value"][i] for i in row_order]
        case["expect"] = fields(case, {"statistic":"statistic", "p_value":"p_value"})
        case["expect"].extend(km)
    elif op == "ancova":
        case["expect"] = fields(case, {"group_test.F":"tests.F.0", "group_test.p_value":"tests.p_value.0",
            "slopes_test.F":"tests.F.1", "slopes_test.p_value":"tests.p_value.1",
            "common_slope":"slope", "groups.adjusted_mean":"adjusted_means.mean"})
    elif op == "ar1_regression":
        case["expect"] = fields(case, {"coefficients.estimate":"coefficients", "coefficients.se":"standard_errors", "rho":"rho"})
    elif op == "anova_two_way":
        args.pop("interaction", None)  # The selected fixed designs include the interaction.
        by_name = {e["path"]: e for e in case["expect"]}
        case["expect"] = fields(case, {"effects.ss":"tests.sum_squares", "effects.df":"tests.df",
                                       "effects.F":"tests.F", "effects.p_value":"tests.p_value"})
        for e in case["expect"]:
            if len(e["value"]) == 4:
                e["value"] = e["value"][:3]
        if args.get("model") == "random":
            # In a balanced replicated design REML variance components determine all four MS.
            levels_a, levels_b = len(set(args["a"])), len(set(args["b"]))
            replicates = len(args["y"]) // (levels_a * levels_b)
            var = {key: by_name[f"r.variance_components.{key}"]["value"] for key in ("A", "B", "A:B", "residual")}
            interaction_ms = var["residual"] + replicates * var["A:B"]
            means = [interaction_ms + replicates * levels_b * var["A"],
                     interaction_ms + replicates * levels_a * var["B"], interaction_ms, var["residual"]]
            df = by_name["r.effects.df"]["value"]
            for i, (ms, degrees) in enumerate(zip(means, df, strict=True)):
                case["expect"].append({"path": f"r.tests.sum_squares.{i}" if i < 3 else "r.residual_ss",
                                       "value": ms * degrees, "rtol": 5e-6, "atol": 0,
                                       "reason": "Balanced expected mean squares from lme4::VarCorr REML estimates; optimizer resolution."})
    return case


def harvest(packet, domain, op, ids):
    path = packet / "oracles" / domain / (op + ".r.json")
    data = json.loads(path.read_bytes())
    source = dict(data["source"])
    generator = packet / "references-r" / Path(source.pop("generator")).name
    source.update(generator="scripts/harvest_b4_comparators.py", upstream_generator=generator.name,
                  upstream_generator_sha256=hashlib.sha256(generator.read_bytes()).hexdigest(),
                  upstream_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    selected = [adapt(op, case, data) for case in data["cases"] if case["id"] in ids]
    assert len(selected) == len(ids) and all(c["expect"] for c in selected)
    out = {"operation":op, "class":"r", "source":source, "cases":selected}
    (ROOT / "oracles" / domain / f"b4-{op}.r.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    packet = Path(sys.argv[1]) if len(sys.argv) > 1 else PACKET
    harvest(packet, "multivariate", "hotelling", ["one-sample-mu", "two-sample", "paired"])
    harvest(packet, "multivariate", "box_m", ["two-groups-p2", "three-groups-p3-unequal"])
    harvest(packet, "multivariate", "mv_normality", ["mardia-correlated-p3", "dh-correlated-p3", "dh-small-n12"])
    harvest(packet, "ordination", "kmedoids", ["pam-euclidean-30-k3", "pam-bray-table-k3"])
    harvest(packet, "ordination", "neighbor_joining", ["ape-nj-noisy-tree-8", "ape-nj-euclidean-9"])
    harvest(packet, "univariate", "survival", ["survdiff-two-groups", "survdiff-three-groups"])
    harvest(packet, "univariate", "ancova", ["lm-emmeans"])
    harvest(packet, "univariate", "ar1_regression", ["prais-positive", "prais-negative"])
    harvest(packet, "univariate", "anova_two_way", ["lme4-balanced-random", "car-unbalanced-type2-interaction", "car-unbalanced-type3-interaction"])
