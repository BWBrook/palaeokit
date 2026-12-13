"""Shape coordinates, thin-plate deformations, allometry and disparity."""

import itertools
import math
from typing import Literal

import numpy as np

from ._data import Distance, Measurements, as_container, group_labels, square_guard, vector
from ._errors import LIMITS, PalaeoError, guard_bytes, option
from ._morphometrics import Landmarks, _as_landmarks, _numeric_array, procrustes
from ._ordination import axis_table
from ._registry import operation, used_seed
from ._result import Result, Table
from ._specialist_data import Characters, state_set


def _replicates(number, name="bootstrap"):
    if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or number < 0:
        raise PalaeoError("invalid_option", f"{name} must be a nonnegative integer")
    if number > LIMITS["permutations"]:
        raise PalaeoError("resource_limit", f"{name} exceeds the permutation limit")
    return int(number)


def _measure(x, op):
    table = as_container(x, (Measurements,), op)
    if not np.isfinite(table.values).all():
        raise PalaeoError("missing_measurements", f"{op} needs complete measurement rows")
    return table


def _size_component(data):
    _, singular, vectors = np.linalg.svd(data - data.mean(axis=0), full_matrices=False)
    if singular[0] == 0 or len(singular) > 1 and singular[0] - singular[1] <= 1e-12 * singular[0]:
        raise PalaeoError("unidentified_size_axis", "Constant data or tied leading eigenvalues give no unique size axis")
    load = vectors[0]
    load = load if load[np.argmax(np.abs(load))] >= 0 else -load
    return load, float(singular[0]**2 / (singular @ singular))


@operation(domain="morphometrics", summary="Bookstein coordinates relative to two named baseline landmarks",
           keywords=("shape", "landmarks", "baseline", "Bookstein", "coordinate transform"),
           conventions=("baseline endpoints map to (0,0) and (1,0) with an orientation-preserving similarity",),
           plot="morphometrics:shape_container")
def bookstein(x, *, baseline: tuple | None = None):
    """Place the first two or two named planar landmarks at (0,0) and (1,0) in each specimen.

    Returns a Landmarks container in baseline units. The baseline must have positive length in every specimen.

    >>> import palaeokit as pk
    >>> pk.bookstein([[[2, 2], [2, 4], [0, 2]]]).values.tolist()
    [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]
    """
    table = _as_landmarks(x, "bookstein")
    if table.dimensions != 2:
        raise PalaeoError("requires_2d", "Two baseline landmarks determine a planar rotation only")
    names = table.columns[:2] if baseline is None else baseline
    if isinstance(names, str) or len(names) != 2 or names[0] == names[1] or any(v not in table.columns for v in names):
        raise PalaeoError("invalid_baseline", "Choose two distinct landmark names from the configuration")
    a, b = (table.columns.index(name) for name in names)
    offset = table.values - table.values[:, a:a + 1]
    line = offset[:, b]
    length = np.linalg.norm(line, axis=1)
    if np.any(length == 0):
        raise PalaeoError("zero_baseline", "The two baseline landmarks coincide for at least one specimen")
    along = line / length[:, None]
    normal = np.column_stack([-along[:, 1], along[:, 0]])
    coords = np.stack([np.sum(offset * v[:, None], axis=2) for v in (along, normal)], axis=2) / length[:, None, None]
    return Landmarks(coords, table.samples, table.columns, metadata=table.metadata,
                     attrs={**table.attrs, "transform": "bookstein", "baseline": tuple(names)})


@operation(domain="morphometrics", summary="Remove a size component from multivariate linear measurements",
           keywords=("Burnaby", "Elliott", "isometric", "allometric", "size correction"),
           conventions=("Burnaby projects measurements or log-measurements onto the complement of centred covariance PC1",
                        "Elliott adjusts each measurement to the arithmetic mean of the standard"),
           variants=("method",), plot="morphometrics:adjusted_measurements")
def remove_size(x, *, method: Literal["burnaby_isometric", "burnaby_allometric", "elliott"] = "burnaby_isometric",
                standard: str | None = None):
    """Return size-adjusted measurements with the fitted coefficients stored in attrs.

    Burnaby isometric works on measured distances and allometric on their logarithms. Elliott uses a
    named length standard (default first variable) and keeps the adjusted measurements in original units.

    >>> import palaeokit as pk
    >>> pk.remove_size([[1, 2], [2, 4], [3, 6]], method="elliott").values.round(5).tolist()
    [[2.0, 4.0], [2.0, 4.0], [2.0, 4.0]]
    """
    option(method, ("burnaby_isometric", "burnaby_allometric", "elliott"), "method")
    table = _measure(x, "remove_size")
    data = table.values
    if min(data.shape) < 2:
        raise PalaeoError("insufficient_measurements", "Size removal needs at least two specimens and variables")
    if (data < 0).any() or method != "burnaby_isometric" and (data == 0).any():
        raise PalaeoError("nonpositive_values", "Lengths must be nonnegative, and strictly positive for log transforms")
    attrs = {**table.attrs, "transform": method}
    if method == "elliott":
        standard = table.columns[0] if standard is None else standard
        if standard not in table.columns:
            raise PalaeoError("unknown_variable", "Choose a named length standard from the table")
        length = data[:, table.columns.index(standard)]
        log_length = np.log(length)
        centred = log_length - log_length.mean()
        if centred @ centred == 0:
            raise PalaeoError("constant_standard", "The length standard must vary among specimens")
        slopes = centred @ (np.log(data) - np.log(data).mean(axis=0)) / (centred @ centred)
        adjusted = data * (length.mean() / length[:, None])**slopes
        attrs.update(standard=standard, coefficients=slopes.tolist())
    else:
        if standard is not None:
            raise PalaeoError("invalid_option", "A length standard applies only to Elliott adjustment")
        block = np.log(data) if method == "burnaby_allometric" else data
        loading, fraction = _size_component(block)
        adjusted = block - np.outer(block @ loading, loading)
        attrs.update(coefficients=loading.tolist(), pc1_fraction=fraction)
    return Measurements(adjusted, table.samples, table.columns, table.positions, table.metadata, attrs)


@operation(domain="morphometrics", summary="Jolicoeur multivariate allometry coefficients and specimen-bootstrap intervals",
           keywords=("Jolicoeur", "allometric coefficients", "size", "PC1", "bootstrap"),
           conventions=("covariance PCA of natural logarithms; divide loadings by their arithmetic mean",
                        "percentile intervals from specimen resampling"),
           plot="morphometrics:allometry_plot")
def multivariate_allometry(x, *, bootstrap: int = 0, confidence: float = 0.95, seed: int | None = None):
    """Estimate relative allometric exponents from the first eigenvector of log-measurement covariance.

    The mean coefficient is one. Optional percentile intervals resample complete specimens. The
    interpretation as a size axis depends on PC1 capturing size-driven variation.

    >>> import palaeokit as pk
    >>> pk.multivariate_allometry([[1, 1], [2, 4], [4, 16], [8, 64]]).coefficients["coefficient"].round(3).tolist()
    [0.667, 1.333]
    """
    table = _measure(x, "multivariate_allometry")
    if min(table.shape) < 2 or (table.values <= 0).any():
        raise PalaeoError("invalid_measurements", "At least two specimens and two positive variables are needed")
    bootstrap = _replicates(bootstrap)
    if not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must lie between zero and one")
    data = np.log(table.values)

    def estimate(rows):
        load, fraction = _size_component(rows)
        if abs(load.mean()) <= np.finfo(float).eps * np.linalg.norm(load):
            raise PalaeoError("unidentified_size_axis", "PC1 loadings average to zero")
        return load / load.mean(), fraction

    coefficient, fraction = estimate(data)
    fields = {"coefficient": coefficient}
    warnings = []
    successful = 0
    if bootstrap:
        guard_bytes(8 * bootstrap * data.shape[1], "allometry bootstrap coefficients")
        rng = np.random.default_rng(used_seed(seed))
        draws = np.empty((bootstrap, data.shape[1]))
        for _ in range(bootstrap):
            try:
                row, _ = estimate(data[rng.integers(len(data), size=len(data))])
            except PalaeoError:
                continue
            draws[successful] = row
            successful += 1
        if not successful:
            raise PalaeoError("undefined_bootstrap", "No bootstrap resample identified a size axis")
        fields["low"], fields["high"] = np.quantile(draws[:successful], [(1 - confidence) / 2, (1 + confidence) / 2], axis=0)
        if successful < bootstrap:
            warnings.append({"code": "singular_bootstrap", "message": f"Intervals use {successful} identifiable resamples"})
    if fraction < 0.8:
        warnings.append({"code": "weak_size_axis", "message": "PC1 explains less than 80% of log-measurement variance"})
    return Result("multivariate_allometry", {"coefficients": Table(fields, index=table.columns, index_name="variable"),
                  "pc1_fraction": fraction, "n": len(data), "bootstrap": bootstrap, "successful": successful,
                  "confidence": confidence}, warnings=warnings, headline=("pc1_fraction", "coefficients"))


def _configuration(x, name):
    if isinstance(x, Landmarks):
        if len(x.samples) != 1:
            raise PalaeoError("invalid_landmarks", f"{name} needs exactly one specimen")
        a = x.values[0]
    else:
        a = _numeric_array(x, name)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 3:
        raise PalaeoError("requires_2d", f"{name} must be a k by 2 planar landmark configuration with k >= 3")
    return a


@operation(domain="morphometrics", summary="Thin plate spline landmark deformation, bending energy, principal warps and strains",
           keywords=("thin plate spline", "thin-plate spline", "bending energy", "partial warps", "Jacobian", "TPS grid"),
           conventions=("interpolate Cartesian target coordinates using Bookstein's U(r)=r² log(r²), U(0)=0",
                        "principal warps are orthonormal null-affine modes ordered by increasing bending energy",
                        "principal Green–Lagrange strains are (stretch²−1)/2; signed local area is det(J)"),
           plot="morphometrics:tps_grid")
def tps(source, target, *, grid_size: int = 20, points=None):
    """Fit the interpolating two-dimensional thin-plate spline between corresponding landmarks.

    Returns the affine map and radial weights, a warped grid, bending energy, orthogonal principal
    warps, their partial-warp scores, and landmark Jacobians with principal stretches and strains.

    >>> import palaeokit as pk
    >>> pk.tps([[0,0], [1,0], [0,1]], [[0,0], [2,0], [0,3]]).area_factor.round(8).tolist()
    [6.0, 6.0, 6.0]
    """
    from scipy.linalg import null_space, solve
    from scipy.spatial.distance import cdist
    from scipy.special import xlogy
    src, dest = _configuration(source, "source"), _configuration(target, "target")
    if src.shape != dest.shape or isinstance(source, Landmarks) and isinstance(target, Landmarks) and source.columns != target.columns:
        raise PalaeoError("matrix_alignment", "Source and target need the same landmarks in the same order")
    if type(grid_size) is not int or grid_size < 2:
        raise PalaeoError("invalid_option", "grid_size must be an integer of at least two")
    n = len(src)
    square_guard(n + 3, 9, "thin-plate spline system and principal warps")
    guard_bytes(8 * grid_size**2 * 8, "thin-plate spline grid")
    src_origin = src.mean(axis=0)
    local_src = src - src_origin
    if len(np.unique(src, axis=0)) < n or np.linalg.matrix_rank(local_src) < 2:
        raise PalaeoError("singular_tps", "Source landmarks must be distinct and span a plane")
    dest_origin = dest.mean(axis=0)
    local_dest = dest - dest_origin

    def radial(points):
        r2 = cdist(points, local_src, "sqeuclidean")
        return xlogy(r2, r2)

    poly = np.column_stack([np.ones(n), local_src])
    kernel = radial(local_src)
    system = np.block([[kernel, poly], [poly.T, np.zeros((3, 3))]])
    try:
        solution = solve(system, np.vstack([local_dest, np.zeros((3, 2))]), assume_a="sym")
    except np.linalg.LinAlgError as exc:
        raise PalaeoError("singular_tps", "The landmark interpolation system is singular") from exc
    weights, local_affine = solution[:n], solution[n:]
    affine = local_affine.copy()
    affine[0] += dest_origin - src_origin @ affine[1:]
    basis = null_space(poly.T)
    values, modes = np.linalg.eigh(basis.T @ kernel @ basis)
    if (values <= 0).any():
        raise PalaeoError("singular_tps", "Non-affine landmark modes have numerically unresolved bending energy")
    modes = (basis @ modes)[:, ::-1]
    if modes.shape[1]:
        modes *= np.sign(modes[np.argmax(np.abs(modes), axis=0), np.arange(modes.shape[1])])
    modal_energies = 1 / values[::-1]
    partial = modes.T @ local_dest

    def deform(points):
        chunk = max(1, min(len(points), 65536 // n))
        guard_bytes(8 * (points.size + 3 * chunk * n), "thin-plate spline evaluation")
        out = np.empty_like(points)
        for start in range(0, len(points), chunk):
            part = points[start:start + chunk] - src_origin
            warped = local_affine[0] + part @ local_affine[1:] + radial(part) @ weights
            out[start:start + chunk] = warped + dest_origin
        return out

    grid = np.stack(np.meshgrid(*(np.linspace(a, b, grid_size) for a, b in zip(src.min(0), src.max(0)))), axis=-1)
    evaluation = None
    if points is not None:
        p = _numeric_array(points, "Evaluation points")
        if p.ndim != 2 or p.shape[1] != 2:
            raise PalaeoError("invalid_points", "Evaluation points must have two coordinates per row")
        evaluation = deform(p)
    jacobian = np.empty((n, 2, 2))
    for i, point in enumerate(local_src):
        delta = point - local_src
        r2 = np.sum(delta**2, axis=1)
        derivative = np.zeros(n)
        nonzero = r2 > 0
        derivative[nonzero] = 2 * (1 + np.log(r2[nonzero]))
        jacobian[i] = affine[1:].T + weights.T @ (derivative[:, None] * delta)
    _, stretches, directions = np.linalg.svd(jacobian)
    return Result("tps", {"source": src, "target": dest, "affine": affine, "weights": weights,
                  "bending_energy": float(np.sum(modal_energies[:, None] * partial**2)), "principal_warps": modes,
                  "warp_energies": modal_energies, "partial_scores": partial, "jacobian": jacobian,
                  "area_factor": np.linalg.det(jacobian), "principal_stretches": stretches,
                  "principal_strains": (stretches**2 - 1) / 2, "strain_directions": directions,
                  "grid": grid, "warped_grid": deform(grid.reshape(-1, 2)).reshape(grid.shape), "evaluated": evaluation},
                  headline=("bending_energy", "area_factor"))


@operation(domain="morphometrics", summary="Regress 2-D or 3-D landmark shape on a covariate with common and residual shape components",
           keywords=("shape regression", "CAC", "RSC", "allometric component", "landmark deformation", "size regression"),
           conventions=("project aligned preshapes into the GPA tangent plane; optional groups centre the covariate and coordinates within groups",
                        "residual shape components are PCs after orthogonal projection off the unit common slope"),
           variants=("align",), plot="morphometrics:shape_regression_plot")
def shape_regression(x, covariate=None, *, align: bool = True, groups=None):
    """Regress corresponding shapes on a supplied covariate, defaulting to log centroid size.

    The default response is the orthogonal tangent projection at the GPA consensus. Supply
    align=False for coordinates already in the desired linear space. Returns slopes per landmark, fitted coordinates,
    CAC scores and principal components of the space orthogonal to the common allometric vector.

    >>> import palaeokit as pk
    >>> x = [[[0,0],[1,0],[0,k]] for k in [1,2,3,4]]
    >>> pk.shape_regression(x, [1,2,3,4], align=False).slope.tolist()
    [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
    """
    if not isinstance(align, bool):
        raise PalaeoError("invalid_option", "align must be True or False")
    table = _as_landmarks(x, "shape_regression")
    n, k, dim = table.values.shape
    if n < 3:
        raise PalaeoError("insufficient_specimens", "Shape regression needs at least three specimens")
    coord = table.values
    if align:
        gpa = procrustes.operation.kernel(table)
        coord = gpa.consensus + gpa.tangent.values.reshape(n, k, dim)
    y = coord.reshape(n, -1)
    size = np.log(table.centroid_sizes["centroid_size"]) if covariate is None else vector(covariate, "covariate")
    if len(size) != n:
        raise PalaeoError("matrix_alignment", "Each specimen needs a covariate")
    levels = np.zeros(n, int) if groups is None else np.asarray(group_labels(groups, table, n))
    yc, xc = np.empty_like(y), np.empty_like(size)
    unique_groups = np.unique(levels)
    for group in unique_groups:
        keep = levels == group
        yc[keep], xc[keep] = y[keep] - y[keep].mean(axis=0), size[keep] - size[keep].mean()
    if xc @ xc <= 0:
        raise PalaeoError("constant_covariate", "Covariate must vary within at least one group")
    slope = xc @ yc / (xc @ xc)
    norm = np.linalg.norm(slope)
    if norm <= np.finfo(float).eps * np.linalg.norm(y) / np.linalg.norm(xc):
        raise PalaeoError("unidentified_allometric_component", "A zero shape slope gives no common allometric direction")
    direction = slope / norm
    scores = yc @ direction
    w = yc - np.outer(scores, direction)
    _, singular, load = np.linalg.svd(w, full_matrices=False)
    # Within-group centring removes len(unique_groups) row degrees of freedom and
    # projecting out direction (in row(yc)) removes one more, bounding rank(w).
    max_rank = max(0, min(n - len(unique_groups) - 1, w.shape[1] - 1))
    keep = (np.arange(len(singular)) < max_rank) & (
        singular > 100 * np.finfo(float).eps * max(w.shape) * np.linalg.norm(yc)
    )
    load = load[keep]
    if len(load):
        load *= np.sign(load[np.arange(len(load)), np.argmax(np.abs(load), axis=1)])[:, None]
    residuals = yc - np.outer(xc, slope)
    return Result("shape_regression", {"slope": slope.reshape(k, dim), "mean_shape": coord.mean(axis=0),
                  "covariate": size, "cac": scores, "direction": direction.reshape(k, dim),
                  "rsc": axis_table(w @ load.T, table.samples, "RSC"), "rsc_loadings": load,
                  "rsc_eigenvalues": singular[keep]**2 / (n - 1), "fitted": (y - residuals).reshape(n, k, dim),
                  "residuals": residuals.reshape(n, k, dim), "r_squared": float(1 - (residuals**2).sum() / (yc**2).sum()),
                  "groups": levels.tolist(), "aligned": align, "n": n}, headline=("r_squared", "slope"))


def _disparity_values(data):
    from scipy.spatial.distance import pdist
    variances, ranges = data.var(axis=0, ddof=1), np.ptp(data, axis=0)
    distances = pdist(data)
    return np.array([variances.sum(), variances.mean(), ranges.sum(), ranges.mean(), distances.sum(), distances.mean()])


@operation(domain="morphometrics", summary="Morphological disparity from coordinate or discrete character data with rarefaction and bootstrap",
           keywords=("disparity", "variance", "range", "pairwise distance", "rarefaction", "discrete characters"),
           conventions=("sample variances use n−1; discrete characters use Hamming dissimilarities and their positive PCoA axes",
                        "rarefaction samples specimens without replacement; bootstrap samples with replacement"),
           variants=("data_type",), plot="morphometrics:disparity_plot")
def disparity(x, *, data_type: Literal["coordinates", "discrete"] = "coordinates", groups=None, rarefy_to: int | None = None,
              draws: int = 99, bootstrap: int = 0, confidence: float = 0.95, seed: int | None = None):
    """Summarise spread in a common morphospace by sums and means of variance, range and pair distances.

    For discrete data, enter complete unordered numeric codes or a Characters matrix with
    single states, equal weights and no ordered columns, unknowns or gaps. For Landmarks, supply
    already aligned configurations. Rarefaction enumerates small combinations, then samples otherwise.
    Group bootstrap intervals describe the full group or the specified rarefaction size.
    With tied positive PCoA eigenvalues, sums and means of coordinate ranges depend on the
    orientation of the axes within the tied eigenspace. Pair distances and total variance are invariant.

    >>> import palaeokit as pk
    >>> pk.disparity([[0],[1],[2]]).table["sum_variance"].tolist()
    [1.0]
    """
    from scipy.spatial.distance import pdist, squareform
    option(data_type, ("coordinates", "discrete"), "data_type")
    if isinstance(x, Characters):
        if data_type != "discrete":
            raise PalaeoError("wrong_kind", "Characters requires data_type='discrete'")
        if any(x.ordered) or len(set(x.weights)) != 1:
            raise PalaeoError("invalid_characters", "Hamming disparity requires unordered, equally weighted characters")
        if any(len(state_set(cell)) != 1 for row in x.values for cell in row):
            raise PalaeoError("invalid_characters", "Supply a complete single-state matrix without gaps or ambiguity")
        # Hamming uses equality within each character. No numeric or ordinal
        # interpretation attaches to the codes, even for nonnumeric symbols.
        codes = [{s: i for i, s in enumerate(alphabet)} for alphabet in x.alphabets]
        data = [[code[cell] for code, cell in zip(codes, row)] for row in x.values]
        table = Measurements(data, x.taxa, x.names)
    else:
        table = _as_landmarks(x, "disparity") if isinstance(x, Landmarks) else _measure(x, "disparity")
    data = table.values.reshape(len(table.samples), -1)
    n = len(data)
    if n < 2:
        raise PalaeoError("insufficient_specimens", "Disparity needs at least two specimens")
    square_guard(n, 6 if data_type == "discrete" else 2, "morphospace pairwise distances")
    negative = []
    if data_type == "discrete":
        if isinstance(table, Landmarks):
            raise PalaeoError("wrong_kind", "Discrete disparity requires a character matrix")
        d2 = squareform(pdist(data, metric="hamming"))**2
        gram = -0.5 * (d2 - d2.mean(0) - d2.mean(1)[:, None] + d2.mean())
        eigen, basis = np.linalg.eigh(gram)
        tol = np.finfo(float).eps * n * np.max(np.abs(eigen))
        keep = eigen > tol
        if not keep.any():
            raise PalaeoError("zero_dispersion", "No observed character varies among specimens")
        negative = eigen[eigen < -tol].tolist()
        data = basis[:, keep] * np.sqrt(eigen[keep])
    keys = ("sum_variance", "mean_variance", "sum_range", "mean_range", "sum_distance", "mean_distance")
    labels = np.array(["all"] * n if groups is None else group_labels(groups, table, n))
    levels = list(dict.fromkeys(labels.tolist()))
    bootstrap, draws = _replicates(bootstrap), _replicates(draws, "draws")
    if not 0 < confidence < 1:
        raise PalaeoError("invalid_option", "confidence must lie between zero and one")
    if rarefy_to is not None and (type(rarefy_to) is not int or rarefy_to < 2 or not draws):
        raise PalaeoError("invalid_option", "rarefy_to must be at least two and draws must be positive")
    raw, rare, low, high, sizes = [], [], [], [], []
    rng = None
    guard_bytes(8 * bootstrap * len(keys), "disparity bootstrap")
    for group in levels:
        rows = data[labels == group]
        count = len(rows)
        size = count if rarefy_to is None else rarefy_to
        if count < 2 or size > count:
            raise PalaeoError("insufficient_specimens", "Every group must have at least the requested number of specimens")
        raw.append(_disparity_values(rows))
        sizes.append(count)
        if rarefy_to is not None:
            if math.comb(count, size) <= draws:
                combinations = itertools.combinations(range(count), size)
            else:
                rng = np.random.default_rng(used_seed(seed)) if rng is None else rng
                combinations = (rng.choice(count, size, replace=False) for _ in range(draws))
            accumulated, m = np.zeros(len(keys)), 0
            for indices in combinations:
                accumulated += _disparity_values(rows[list(indices)])
                m += 1
            rare.append(accumulated / m)
        if bootstrap:
            rng = np.random.default_rng(used_seed(seed)) if rng is None else rng
            estimates = np.array([_disparity_values(rows[rng.integers(count, size=size)]) for _ in range(bootstrap)])
            a, b = np.quantile(estimates, [(1 - confidence) / 2, (1 + confidence) / 2], axis=0)
            low.append(a)
            high.append(b)

    def summary(rows):
        return Table(dict(zip(keys, np.asarray(rows).T)), index=levels, index_name="group") if rows else None

    warnings = [{"code": "negative_pcoa_axes", "message": "Discrete-character distances have negative PCoA axes; retained positive axes only"}] if negative else []
    return Result("disparity", {"table": summary(raw), "group_sizes": sizes, "rarefied": summary(rare),
                  "rarefy_to": rarefy_to, "bootstrap_low": summary(low), "bootstrap_high": summary(high),
                  "negative_eigenvalues": negative, "data_type": data_type}, warnings=warnings, headline=("table",))
