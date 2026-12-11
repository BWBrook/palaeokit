"""DCA by segment detrending (Hill & Gauch 1980) and local turnover rescaling."""

import numpy as np

from ._constrained import _assemblage
from ._errors import PalaeoError, guard_bytes
from ._ordination import axis_table
from ._registry import operation
from ._result import Result


def _bins(score, count):
    span = np.ptp(score)
    if not np.isfinite(span) or span <= 0:
        raise PalaeoError("insufficient_rank", "A DCA axis has no finite site-score range")
    unit = (score - score.min()) / span
    return np.minimum((unit * count).astype(np.intp), count - 1)


def _segment_residuals(site_basis, bins, mass, count):
    """Subtract the average of the three overlapping local weighted means."""
    weights = np.bincount(bins, weights=mass, minlength=count)
    totals = np.zeros((count, site_basis.shape[1]))
    np.add.at(totals, bins, mass[:, None] * site_basis)
    pad = np.pad(totals, ((2, 2), (0, 0)))
    sums = pad[:-2] + pad[1:-1] + pad[2:]
    mass3 = np.convolve(weights, np.ones(3))[:, None]
    means = np.divide(sums, mass3, out=np.zeros_like(sums), where=mass3 > 0)
    trend = (means[:-2] + means[1:-1] + means[2:]) / 3.0
    return site_basis - trend[bins]


def _local_dispersion(site, species, proportions, degrees, count):
    """Smoothed within-site sum of squares divided by smoothed effective df."""
    idx = _bins(site, count)
    deviations = np.sqrt(proportions) * (species - site[:, None])
    var = np.einsum("ij,ij->i", deviations, deviations)
    ss = np.bincount(idx, var, minlength=count)
    df = np.bincount(idx, degrees, minlength=count)
    occupied = np.flatnonzero(df > 0)
    if occupied.size == 0:
        raise PalaeoError("dca_scaling", "No site contributes estimable within-site species dispersion")
    distance = np.abs(np.arange(count)[:, None] - occupied).min(axis=1)
    # Spread observed information across empty segments before the three smoothing passes.
    for _ in range(int(distance.max()) + 3):
        ss = np.convolve(np.pad(ss, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        df = np.convolve(np.pad(df, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return ss / df


def _turnover_scores(species, proportions):
    degrees = np.maximum(0.0, 1.0 - np.einsum("ij,ij->i", proportions, proportions))
    for cycle in range(5):
        site = proportions @ species
        unit_sd = np.sqrt(_local_dispersion(site, species, proportions, degrees, 20).mean())
        if not np.isfinite(unit_sd) or unit_sd <= 0:
            raise PalaeoError("dca_scaling", "Within-site species dispersion cannot define a turnover unit")
        species = (species - site.min()) / unit_sd
        if cycle == 4:
            return species
        site = proportions @ species
        length = np.ptp(site)
        count = int(np.clip(1 + 5 * length, 10, 45))
        local = _local_dispersion(site, species, proportions, degrees, count)
        slopes = 1.0 / np.sqrt(local + 0.2 / length)
        # Integrate the piecewise change of metric, extrapolating the outermost segments.
        edges = np.linspace(site.min(), site.max(), count + 1)
        stretched = np.r_[0.0, np.cumsum(slopes * np.diff(edges))]
        idx = np.searchsorted(edges[1:-1], species)
        species = stretched[idx] + slopes[idx] * (species - edges[idx])


@operation(domain="ordination", summary="Detrended correspondence analysis (DECORANA) of species turnover along compositional gradients",
           keywords=("detrended correspondence", "DCA", "decorana", "gradient", "arch effect", "turnover", "Hill Gauch"),
           conventions=("Hill–Gauch segment detrending and four nonlinear turnover-rescaling cycles",
                        "Oksanen–Minchin smoothing over empty segments; site and species scores share a mass-weighted origin",
                        "eigenvalues are post-rescaling variance ratios; decorana_values are detrended roots; additive_eigenvalues partition inertia"),
           variants=("rescale", "downweight"), plot="ordination:plot")
def dca(x, dimensions: int = 2, *, segments: int = 26, rescale: bool = True, downweight: bool = False) -> Result:
    """Ordinate a nonnegative assemblage by detrended reciprocal averaging.

    Choose one to four axes. The optional rare-species weighting uses Hill's effective
    number of occurrences. Both score tables are centred at the abundance-weighted
    origin. Multiplying turnover units by 100 gives PAST's display scale.

    >>> import palaeokit as pk
    >>> fit = pk.dca(pk.counts([[3, 1], [1, 3]]), dimensions=1)
    >>> round(float(fit.eigenvalues[0]), 5)
    0.25
    """
    # The shared intake uses column totals solely to locate empty taxa. A positive total may overflow.
    with np.errstate(over="ignore"):
        table, data, taxa, warnings = _assemblage(x, "dca")
    n, p = data.shape
    if type(dimensions) is not int or not 1 <= dimensions <= min(4, n - 1, p - 1):
        raise PalaeoError("insufficient_rank", "Request one to four axes below the numbers of sites and nonempty taxa")
    if type(segments) is not int or not 10 <= segments <= 46 or type(rescale) is not bool or type(downweight) is not bool:
        raise PalaeoError("invalid_option", "Use 10–46 integer segments and boolean rescale and downweight switches")
    guard_bytes(8 * (8 * n * p + 4 * min(n, p) ** 2), "DCA rectangular and reduced eigenproblem work arrays")
    taxon_weights = np.ones(p)
    if downweight:
        relative = data / data.max(axis=0)
        frequency = relative.sum(axis=0) ** 2 / np.einsum("ij,ij->j", relative, relative)
        taxon_weights = np.minimum(1.0, 5 * frequency / frequency.max())
        data = data * taxon_weights

    data = np.ldexp(data, -int(np.frexp(data.max())[1]))
    row_totals, col_totals = data.sum(axis=1), data.sum(axis=0)
    total = row_totals.sum()
    rows, cols = row_totals / total, col_totals / total
    if np.any(rows == 0) or np.any(cols == 0):
        raise PalaeoError("insufficient_rank", "The abundance range leaves a positive marginal mass below float precision")
    chi = data / np.sqrt(row_totals)[:, None] / np.sqrt(col_totals)
    chi -= np.sqrt(rows)[:, None] * np.sqrt(cols)
    if np.linalg.norm(chi) <= np.finfo(float).eps * max(n, p):
        raise PalaeoError("no_variation", "All sample profiles are identical to numerical precision")
    proportions = data / row_totals[:, None]
    u, singular, vt = np.linalg.svd(chi, full_matrices=False)
    resolved = singular > np.finfo(float).eps * max(n, p) * singular[0]
    basis = (u[:, resolved] / np.sqrt(rows)[:, None]) * singular[resolved]
    taxa_basis = vt[resolved].T / np.sqrt(cols)[:, None]

    previous = []
    roots = []
    sites = []
    species = []
    diagnostics = []
    for axis in range(dimensions):
        residuals = basis
        for bins in previous + previous[-2::-1]:
            residuals = _segment_residuals(residuals, bins, rows, segments)
        reduced = basis.T @ (rows[:, None] * residuals)
        # Symmetric detrending in the thin CA space is equivalent to the full weighted operator.
        values, directions = np.linalg.eigh((reduced + reduced.T) * 0.5)
        root = values[-1]
        if root < 1e-7:
            raise PalaeoError("insufficient_rank", "The requested axis has no variation after detrending", available=axis)
        if len(values) > 1 and root - values[-2] <= 1e-10 * root:
            raise PalaeoError("nonidentifiable_axes", f"DCA axis {axis + 1} has a tied root and no unique direction",
                              axis=axis + 1)
        y = taxa_basis @ directions[:, -1]
        if y[np.argmax(abs(y))] < 0:
            y = -y
        xs = proportions @ y
        if root >= 1.0 - 64 * np.finfo(float).eps:
            # Disconnected blocks have zero within-site dispersion and no finite turnover scale.
            y /= np.max(np.abs(y))
            diagnostics.append({"code": "disconnected_axis_unscaled",
                                "message": f"DCA axis {axis + 1} separates disconnected blocks. "
                                           f"gradient_lengths[{axis}] uses max-abs scaling and has no turnover SD unit.",
                                "details": {"axis": axis + 1, "scaling": "max_abs"}})
        elif rescale:
            y = _turnover_scores(y, proportions)
        else:
            residual = np.sqrt(rows)[:, None] * (np.sqrt(proportions) * (xs[:, None] - y))
            y /= np.linalg.norm(residual)
        xs = proportions @ y
        origin = rows @ xs
        sites.append(xs - origin)
        species.append(y - origin)
        roots.append(root)
        previous.append(_bins(xs, segments))

    site_matrix = np.column_stack(sites)
    species_matrix = np.column_stack(species)
    weighted_species = np.sqrt(cols)[:, None] * species_matrix
    eigenvalues = (np.linalg.norm(np.sqrt(rows)[:, None] * site_matrix, axis=0) /
                   np.linalg.norm(weighted_species, axis=0)) ** 2
    directions, _ = np.linalg.qr(weighted_species)
    additive = np.sum((chi @ directions) ** 2, axis=0)
    return Result("dca", {"scores": axis_table(site_matrix, table.samples, "DCA"),
                          "species_scores": axis_table(species_matrix, taxa, "DCA", "taxon"),
                          "eigenvalues": eigenvalues, "decorana_values": np.asarray(roots),
                          "additive_eigenvalues": additive, "gradient_lengths": np.ptp(site_matrix, axis=0),
                          "total_inertia": np.sum(chi**2), "taxon_weights": taxon_weights,
                          "segments": segments, "rescale": rescale, "downweight": downweight,
                          "metadata": table.metadata}, warnings=warnings, diagnostics=diagnostics,
                  headline=("eigenvalues", "gradient_lengths"))
