"""Newick trees, standardized independent contrasts and Brownian comparative models."""

import math
from numbers import Real
from pathlib import Path
from typing import Literal

import numpy as np

from ._data import Measurements, square_guard
from ._errors import PalaeoError
from ._registry import operation
from ._result import Result, Table
from ._tree import Tree


def _tokens(text):
    pos = 0
    syntax = "(),:;"
    while pos < len(text):
        ch = text[pos]
        pos += 1
        if ch.isspace():
            continue
        if ch in syntax:
            yield ch, ch
        elif ch == "'":
            label = []
            while pos < len(text):
                end = text.find("'", pos)
                if end < 0:
                    break
                label.append(text[pos:end])
                pos = end + 1
                if pos == len(text) or text[pos] != "'":
                    yield "label", "".join(label)
                    break
                label.append("'")
                pos += 1
            else:
                raise PalaeoError("invalid_newick", "Unterminated quoted Newick label")
            if end < 0:
                raise PalaeoError("invalid_newick", "Unterminated quoted Newick label")
        elif ch == "[":
            start, level = pos, 1
            while pos < len(text) and level:
                level += (text[pos] == "[") - (text[pos] == "]")
                pos += 1
            if level:
                raise PalaeoError("invalid_newick", "Unterminated Newick comment")
            annotation = text[start:pos - 1].strip().upper()
            if annotation in ("&R", "&U", "&ROOTED", "&UNROOTED"):
                yield "rooting", annotation in ("&R", "&ROOTED")
        elif ch == "]":
            raise PalaeoError("invalid_newick", "Unmatched closing comment delimiter")
        else:
            start = pos - 1
            while pos < len(text) and not text[pos].isspace() and text[pos] not in syntax + "[]'":
                pos += 1
            yield "label", text[start:pos]
    yield "end", None


@operation(domain="phylogenetics", summary="Read a Newick phylogeny with exact tip labels, internal labels and branch lengths",
           keywords=("tree", "newick", "phylogeny", "phylogenetic tree", "rooted", "branch lengths", "read"),
           conventions=("UTF-8 Newick with quoted labels, doubled apostrophes and bracket comments",
                        "a basal bifurcation implies a root; an unmarked basal polytomy is unrooted; missing lengths remain None"),
           files=("source",), text=lambda s: s.lstrip().startswith(("(", "[")) or s.rstrip().endswith(";"),
           plot="phylogenetics:tree")
def read_newick(source: str | Path | bytes, *, rooted: bool | None = None) -> Tree:
    """Read one semicolon-terminated Newick tree from text, a path or UTF-8 bytes.

    A leading [&R] or [&U] declares rooting. An artificial unlabelled binary unrooted
    origin is suppressed when its adjacent lengths can be combined without losing data. An unmarked
    basal bifurcation implies a root. Use rooted=True for a rooted basal polytomy. Underscores are literal. A root stem is recorded
    separately. Rooting and clade labels survive serialization.

    >>> import palaeokit as pk
    >>> pk.read_newick(b"[&R](B:0,'A one');").tip_labels
    ('A one', 'B')
    """
    if not isinstance(source, (bytes, bytearray)):
        raise PalaeoError("invalid_newick", "Pass Newick file bytes or a path")
    if rooted is not None and type(rooted) is not bool:
        raise PalaeoError("invalid_option", "rooted must be True, False or None")
    try:
        stream = _tokens(source.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise PalaeoError("invalid_newick", "Newick input must be UTF-8") from exc
    token, value = next(stream)
    while token == "rooting":
        if rooted is not None and rooted != value:
            raise PalaeoError("rooting_conflict", "The declared rooting disagrees with the Newick annotation")
        rooted = value
        token, value = next(stream)
    stack, nodes, tips = [], [], []
    while True:
        while token == "(":
            stack.append([])
            token, value = next(stream)
        if token != "label":
            raise PalaeoError("invalid_newick", "Expected a tip label or an opening parenthesis")
        children, label = [], value
        tips.append(label)
        token, value = next(stream)
        while True:
            length = None
            if token == ":":
                token, value = next(stream)
                if token != "label":
                    raise PalaeoError("invalid_newick", "A colon must be followed by a branch length")
                try:
                    length = float(value)
                except ValueError as exc:
                    raise PalaeoError("invalid_branch_length", "Invalid Newick branch length") from exc
                if not math.isfinite(length) or length < 0:
                    raise PalaeoError("invalid_branch_length", "A Newick branch length must be finite and nonnegative")
                token, value = next(stream)
            node = len(nodes)
            nodes.append((children, label, length))
            if not stack:
                if token != ";" or next(stream)[0] != "end":
                    raise PalaeoError("invalid_newick", "Expected one complete, semicolon-terminated tree")
                ids = {}
                tip_count = internal_count = 0
                edges, labels = [], {}
                for i, (descendants, name, _) in enumerate(nodes):
                    if descendants:
                        ids[i] = len(tips) + internal_count
                        internal_count += 1
                        edges.extend((ids[i], ids[c], nodes[c][2]) for c in descendants)
                        if name is not None:
                            labels[ids[i]] = name
                    else:
                        ids[i] = tip_count
                        tip_count += 1
                if rooted is None:
                    rooted = len(children) <= 2
                if not rooted and len(children) == 2 and label is None:
                    a, b = children
                    da, db = nodes[a][2], nodes[b][2]
                    if (da is None) == (db is None):
                        edges = [(p, c, d) for p, c, d in edges if p != ids[node]]
                        edges.append((ids[a], ids[b], None if da is None else da+db))
                return Tree(tips, edges, rooted=bool(rooted), node_labels=labels, stem_length=length)
            stack[-1].append(node)
            if token == ",":
                token, value = next(stream)
                break
            if token != ")":
                raise PalaeoError("invalid_newick", "Expected a comma or a closing parenthesis")
            children, label = stack.pop(), None
            token, value = next(stream)
            if token == "label":
                label = value
                token, value = next(stream)


def _design(tree, traits, unit_lengths):
    if not isinstance(tree, Tree) or not tree.rooted:
        raise PalaeoError("requires_rooted_tree", "Comparative models require an explicitly rooted Tree")
    if not isinstance(traits, Measurements):
        raise PalaeoError("wrong_kind", "Supply a Measurements table with sample IDs equal to the tree tips")
    keys = set(tree.tip_labels)
    rows = dict(zip(traits.samples, range(len(traits))))
    if keys != rows.keys():
        raise PalaeoError("tip_mismatch", "Tree tips and measurement sample IDs differ",
                          missing=sorted(keys - rows.keys()), extra=sorted(rows.keys() - keys))
    children, lengths = tree._branches(unit_lengths)
    return traits.values[[rows[key] for key in tree.tip_labels]], children, lengths


def _complete(values):
    if not np.isfinite(values).all():
        raise PalaeoError("missing_values", "The selected traits need finite values for every tip")


@operation(domain="phylogenetics", summary="Compute Felsenstein's standardized phylogenetically independent contrasts",
           keywords=("pic", "phylogenetic independent contrasts", "tree", "Felsenstein", "Garland", "traits"),
           conventions=("binary rooted tree; contrasts compare the canonical first child minus the second",
                        "ancestral variance accumulates the inverse-variance combination of child variances"),
           variants=("unit_lengths",), plot="phylogenetics:contrasts")
def pic(tree: Tree, traits: Measurements, *, unit_lengths: bool = False) -> Result:
    """Compute standardized contrasts for one or more traits aligned by exact tip ID.

    Missing lengths require an explicit choice to substitute one. A genuine zero is retained.
    The table has one row per internal node and one column per trait. Signs follow the
    lexicographically first descendant tip of each daughter clade.

    >>> import palaeokit as pk
    >>> t = pk.read_newick(b"[&R](A:1,B:3);")
    >>> pk.pic(t, pk.measurements({"mass": [1, 5]}, samples=["A", "B"])).contrasts["mass"].tolist()
    [-2.0]
    """
    values, children, variances = _design(tree, traits, unit_lengths)
    _complete(values)
    n = len(tree)
    if n < 2 or any(len(clade) != 2 for clade in children[n:]):
        raise PalaeoError("nonbinary_tree", "Independent contrasts require at least two tips and two daughters per clade")
    estimates = np.empty((len(children), values.shape[1]))
    estimates[:n] = values
    contrasts = np.empty((len(children) - n, values.shape[1]))
    scales = np.empty(len(contrasts))
    for node in reversed(range(n, len(children))):
        a, b = children[node]
        total = variances[a] + variances[b]
        if not total > 0:
            raise PalaeoError("zero_contrast_variance", "Both daughter lineages have zero variance", node=node)
        weight = variances[a] / total
        scales[node - n] = math.sqrt(total)
        contrasts[node - n] = (estimates[a] - estimates[b]) / scales[node - n]
        estimates[node] = estimates[a] * (1 - weight) + estimates[b] * weight
        variances[node] += weight * variances[b]
    nodes = list(range(n, len(children)))
    def table(matrix):
        return Table(dict(zip(traits.columns, matrix.T)), index=nodes, index_name="node")
    return Result("pic", {"contrasts": table(contrasts), "ancestral_states": table(estimates[n:]),
                          "standard_deviations": scales, "n": n}, headline=("contrasts",))


def _model_input(tree, traits, x, y, unit_lengths):
    aligned, children, lengths = _design(tree, traits, unit_lengths)
    if x is None and y is None and len(traits.columns) == 2:
        x, y = traits.columns
    if x == y or x not in traits.columns or y not in traits.columns:
        raise PalaeoError("invalid_traits", "Select two distinct existing trait columns with x= and y=")
    if len(tree) < 3:
        raise PalaeoError("insufficient_samples", "A fitted bivariate model needs at least three tips")
    values = aligned[:, [traits.columns.index(x), traits.columns.index(y)]]
    _complete(values)
    if not np.ptp(values, axis=0).all():
        raise PalaeoError("constant_trait", "Both traits need variation")
    square_guard(len(tree), 7, "Brownian covariance and eigensystem")
    return values, tree._tip_matrix(children, lengths), x, y


class _BrownianFit:
    """Diagonalize the correlation matrix once for all values of Pagel's lambda."""

    def __init__(self, values, covariance):
        sd = np.sqrt(covariance.diagonal())
        if not np.all(sd > 0):
            raise PalaeoError("singular_covariance", "Each tip needs a positive root-to-tip distance")
        eigen, basis = np.linalg.eigh(covariance / sd[:, None] / sd)
        self.shift = values.mean(axis=0)
        self.columns = basis.T @ (np.column_stack((np.ones(len(sd)), values - self.shift)) / sd[:, None])
        self.eigen = eigen
        self.log_diagonal = 2 * np.log(sd).sum()
        self.n = len(sd)
        self.cache = {}

    def at(self, lam):
        if lam in self.cache:
            return self.cache[lam]
        eig = (1 - lam) + lam * self.eigen
        if np.min(eig) <= self.n * np.finfo(float).eps * np.max(eig):
            return None
        one, x, y = (self.columns / np.sqrt(eig)[:, None]).T
        a = one @ one
        mx, my = (one @ x) / a, (one @ y) / a
        xx, yy = x - mx * one, y - my * one
        sxx, syy, sxy = xx @ xx, yy @ yy, xx @ yy
        slope = sxy / sxx
        residual = yy - slope * xx
        rss = residual @ residual
        if rss <= (np.finfo(float).eps * self.n)**2 * syy:
            raise PalaeoError("perfect_fit", "An exactly linear pair has no estimable residual variance or likelihood")
        means = self.shift + [mx, my]
        logdet = self.log_diagonal + np.log(eig).sum()
        def loglik(ss):
            return -0.5 * (self.n * (math.log(2 * math.pi * ss / self.n) + 1) + logdet)
        lx, ly, lr = loglik(sxx), loglik(syy), loglik(rss)
        variance = rss / (self.n - 2)
        se = np.sqrt(variance * np.array([1 / a + means[0]**2 / sxx, 1 / sxx]))
        result = {"slope": slope, "intercept": means[1] - slope * means[0],
                  "se_intercept": se[0], "se_slope": se[1], "variance": variance,
                  "means": means, "ss": (sxx, syy, sxy),
                  "loglik": (lx, ly, lx + lr, lr)}
        self.cache[lam] = result
        return result


def _profiles(model):
    from scipy.optimize import minimize_scalar
    grid = np.linspace(0, 1, 21)
    def score(lam, axis):
        result = model.at(lam)
        return result["loglik"][axis] if result is not None else -math.inf
    profiles, estimates, diagnostics = {}, {}, []
    for axis, name in enumerate(("x", "y", "joint", "residual")):
        likelihood = np.array([score(l, axis) for l in grid])
        profiles[name] = likelihood
        finite = likelihood[np.isfinite(likelihood)]
        if not len(finite):
            raise PalaeoError("singular_covariance", "No positive-definite candidate covariance")
        if len(finite) == len(grid) and np.ptp(finite) <= 1e-12 * max(1, abs(finite.max())):
            estimates[name] = None
            diagnostics.append({"code": "lambda_unidentifiable", "message": f"The {name} lambda profile is flat"})
            continue
        candidates = [(score(l, axis), l) for l in (0, 1)]
        for j in range(1, len(grid) - 1):
            if likelihood[j] >= max(likelihood[j-1], likelihood[j+1]):
                optimum = minimize_scalar(lambda l: -score(l, axis), bounds=(grid[j-1], grid[j+1]),
                                          method="bounded", options={"xatol": 1e-12})
                candidates.append((-optimum.fun, optimum.x))
        for lo, hi in ((grid[0], grid[1]), (grid[-2], grid[-1])):
            optimum = minimize_scalar(lambda l: -score(l, axis), bounds=(lo, hi), method="bounded",
                                      options={"xatol": 1e-12})
            candidates.append((-optimum.fun, optimum.x))
        best = max(ll for ll, _ in candidates)
        estimates[name] = next(l for ll, l in candidates if best - ll <= 1e-12 * max(1, abs(best)))
    return Table(profiles, index=grid, index_name="lambda"), estimates, diagnostics


@operation(domain="phylogenetics", summary="Regress traits in related species using phylogenetic generalized least squares and Pagel's lambda",
           keywords=("related species regression", "phylogenetic regression", "Pagel", "pgls", "common ancestry", "allometry"),
           conventions=("Brownian covariance uses shared path length from the crown root; stem length is excluded",
                        "lambda multiplies off-diagonal covariances; the full profile likelihood includes both endpoints",
                        "conditional coefficient standard errors use inverse GLS information times residual SS/(n-2)"),
           variants=("lambda_", "unit_lengths"), plot="phylogenetics:regression")
def pgls(tree: Tree, traits: Measurements, *, x: str | None = None, y: str | None = None,
         lambda_: float | Literal["ml"] = 1, unit_lengths: bool = False) -> Result:
    """Fit a bivariate Brownian regression to all exactly matched tree tips.

    Set lambda to any value from 0 (independent errors weighted by tip depth) to 1 (Brownian), or "ml" to
    maximize the residual likelihood. Four likelihood profiles include the joint bivariate
    normal likelihood with unconstrained trait covariance. A flat ML profile selects the
    independence covariance and records the parameter as unidentifiable.

    >>> import palaeokit as pk
    >>> tree = pk.read_newick(b"[&R](A:1,B:1,C:1,D:1);")
    >>> data = pk.measurements({"x": [0, 1, 2, 3], "y": [0, 2, 1, 5]}, samples=list("ABCD"))
    >>> round(float(pk.pgls(tree, data).slope), 2)
    1.4
    """
    ml = isinstance(lambda_, str) and lambda_ == "ml"
    if not ml and (isinstance(lambda_, bool) or not isinstance(lambda_, Real) or not 0 <= lambda_ <= 1):
        raise PalaeoError("invalid_option", "lambda_ must be a finite number in [0, 1] or 'ml'")
    values, cov, x, y = _model_input(tree, traits, x, y, unit_lengths)
    model = _BrownianFit(values, cov)
    profiles, estimates, diagnostics = _profiles(model)
    lam = (estimates["residual"] or 0) if ml else float(lambda_)
    if ml and estimates["residual"] in (0, 1):
        diagnostics.append({"code": "lambda_boundary", "message": f"The fitted residual likelihood peaks at lambda={lam}",
                            "details": {"profile": "residual", "lambda": lam}})
    fit = model.at(lam)
    if fit is None:
        raise PalaeoError("singular_covariance", "The requested phylogenetic covariance is singular")
    from scipy.stats import t as student
    fields = {name: fit[name] for name in ("intercept", "slope", "se_intercept", "se_slope", "variance")}
    t = fit["slope"] / fit["se_slope"]
    fitted = fit["intercept"] + fit["slope"] * values[:, 0]
    fields.update({"lambda_": lam, "lambda_estimates": estimates, "profiles": profiles, "log_likelihood": fit["loglik"][3],
                   "n": len(tree), "df": len(tree)-2, "statistic": t, "p_value": 2*student.sf(abs(t), len(tree)-2),
                   "x": x, "y": y, "pairs": Table({"x": values[:, 0], "y": values[:, 1], "fitted": fitted,
                                                    "residual": values[:, 1]-fitted}, tree.tip_labels, "tip")})
    return Result("pgls", fields, diagnostics=diagnostics, headline=("slope", "intercept", "lambda_", "p_value"))


@operation(domain="phylogenetics", summary="Estimate the reduced major axis of two traits under Brownian phylogenetic covariance",
           keywords=("allometry", "phylogenetic reduced major axis", "phylogenetic RMA", "standard major axis", "model II"),
           conventions=("signed ratio of GLS-centred Brownian standard deviations through the phylogenetic means",),
           variants=("unit_lengths",), plot="phylogenetics:regression")
def phylo_rma(tree: Tree, traits: Measurements, *, x: str | None = None, y: str | None = None,
              unit_lengths: bool = False) -> Result:
    """Fit a symmetric phylogenetic allometric line to two continuous traits.

    The slope sign follows their phylogenetic covariance and the line passes through the
    GLS trait means. Rows match exact tip labels and the crown root defines the origin of time.

    >>> import palaeokit as pk
    >>> t = pk.read_newick(b"[&R](A:1,B:1,C:1);")
    >>> m = pk.measurements({"a":[1,2,3], "b":[3,2,1]}, samples=list("ABC"))
    >>> round(float(pk.phylo_rma(t,m).slope), 6)
    -1.0
    """
    values, cov, x, y = _model_input(tree, traits, x, y, unit_lengths)
    from scipy.linalg import solve_triangular
    try:
        cholesky = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("singular_covariance", "Brownian covariance must be positive definite") from exc
    transformed = solve_triangular(cholesky, np.column_stack((np.ones(len(tree)), values)), lower=True)
    one = transformed[:, 0]
    means = (one @ transformed[:, 1:]) / (one @ one)
    centered = transformed[:, 1:] - one[:, None] * means
    ss = centered.T @ centered
    if abs(ss[1,0]) <= np.finfo(float).eps * len(tree) * math.sqrt(ss[0,0]*ss[1,1]):
        raise PalaeoError("zero_covariance", "Phylogenetic covariance is zero and the RMA slope sign is undefined")
    slope = np.sign(ss[0,1]) * np.sqrt(ss[1,1] / ss[0,0])
    intercept = means[1] - slope * means[0]
    return Result("phylo_rma", {"slope": slope, "intercept": intercept, "x": x, "y": y, "n": len(tree),
                                "correlation": ss[0,1] / np.sqrt(ss[0,0]*ss[1,1]), "means": means,
                                "pairs": Table({"x": values[:, 0], "y": values[:, 1]}, tree.tip_labels, "tip")},
                  headline=("slope", "intercept", "correlation"))
