"""Angle and radial analyses for closed outlines.

Haines & Crampton (2000, Palaeontology 43, 765–783, Appendix),
Zahn & Roskies (1972), Lohmann (1983), MacLeod (1999), Hammer & Harper
(2024) §§6.7–6.9 and PAST 5.4 pp. 277–278. The Hangle integrations use
the published quadratic angle model and its distributional derivatives.
"""

import math

import numpy as np

from ._data import Container
from ._errors import Diagnostic, PalaeoError, guard_bytes, guard_work
from ._morphometrics import _as_outlines
from ._ordination import axis_table
from ._result import Result, Table
from ._registry import operation


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _noncrossing(points, edges):
    """Sweep edge boxes, checking orientations including touches and collinear folds."""
    unit = (points - points[0]) / max(float(np.ptp(points, axis=0).max()), 1e-300)
    left, right = np.asarray(edges, dtype=int).T
    p, q = unit[left], unit[right]
    d = q - p
    if np.min(np.linalg.norm(d, axis=1)) < 1e-12:
        return False
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    order = np.argsort(lo[:, 0])
    active = []
    for i in order:
        active = [j for j in active if hi[j, 0] >= lo[i, 0] - 1e-12]
        for j in active:
            if hi[j, 1] < lo[i, 1] - 1e-12 or hi[i, 1] < lo[j, 1] - 1e-12:
                continue
            a, b = _cross(d[i], p[j] - p[i]), _cross(d[i], q[j] - p[i])
            c, e = _cross(d[j], p[i] - p[j]), _cross(d[j], q[i] - p[j])
            if left[i] in (left[j], right[j]) or right[i] in (left[j], right[j]):
                if abs(a) + abs(b) < 1e-13:
                    sign = 1 if left[i] == left[j] or right[i] == right[j] else -1
                    if sign * (d[i] @ d[j]) > 0:
                        return False
                continue
            if min(a, b) <= 1e-14 and max(a, b) >= -1e-14 and min(c, e) <= 1e-14 and max(c, e) >= -1e-14:
                return False
        active.append(i)
    return True


def _ccw(points, op):
    z = points - points[0]
    area2 = _cross(z, np.roll(z, -1, axis=0)).sum()
    if op != "polar_fourier":
        guard_work(len(z) ** 2, "work_units", "outline intersection checks")
        edges = np.column_stack((np.arange(len(z)), np.roll(np.arange(len(z)), -1)))
        if not _noncrossing(z, edges):
            raise PalaeoError("invalid_outline", "Use a simple contour without self-intersections or folds")
    if abs(area2) <= 1e-14 * np.max(abs(z)) ** 2:
        raise PalaeoError("non_star_shaped" if op == "polar_fourier" else "invalid_outline", "Zero signed contour area")
    return points if area2 > 0 else points[np.r_[0, len(z) - 1 : 0 : -1]]


def _outlines(x, op):
    if not isinstance(x, (Container, str, bytes, bytearray)) and not hasattr(x, "to_numpy"):
        try:
            single = np.shape(x)
        except ValueError:
            single = ()
        if len(single) == 2 and single[1] == 2:
            x = [x]
    return _as_outlines(x, op)


def _angles(points):
    """Return chord-relative tangent angles from circles through three successive points."""
    z = points[:, 0] + 1j * points[:, 1]
    chord = np.roll(z, -1) - z
    prev, nxt = np.roll(chord, 1), np.roll(chord, -1)
    if np.min(abs(prev + chord)) < 1e-12 * np.max(abs(chord)):
        raise PalaeoError("invalid_outline", "The tangent circle degenerates at a returning edge")
    return np.angle(prev / (prev + chord)), np.angle(nxt / (chord + nxt)), abs(chord)


def _arcs(points):
    # Resolve the perpendicular chord displacement by Gauss–Legendre
    # quadrature. The parallel integral then fixes each absolute length.
    alpha, beta, dist = _angles(points)
    if abs((beta - alpha).sum() - 2 * np.pi) > 1e-7:
        raise PalaeoError("invalid_outline", "The tangent spline does not have winding number one")
    u, w = np.polynomial.legendre.leggauss(24)
    t, w = (u + 1) / 2, w / 2
    basis = t * (1 - t)
    linear = alpha[:, None] * (1 - t) + beta[:, None] * t
    d = -3 * (alpha + beta)
    for _ in range(24):
        theta = linear + d[:, None] * basis
        error = np.sin(theta) @ w
        if max(abs(error)) < 2e-14:
            break
        deriv = np.cos(theta) @ (w * basis)
        if min(abs(deriv)) < 1e-11:
            raise PalaeoError("singular_arc", "Degenerate tangent interpolation. Increase the sampling density")
        d -= error / deriv
    else:
        raise PalaeoError("no_convergence", "Circular tangent interpolation failed to converge")
    along = np.cos(theta) @ w
    if np.any(along < 1e-8) or np.any(abs(d) > 8 * np.pi):
        raise PalaeoError("singular_arc", "The inferred arc folds back. Check digitisation or smooth explicitly")
    return alpha, beta, d, dist / along


def _hangle(points, modes):
    alpha, beta, d, length = _arcs(points)
    total = length.sum()
    h = 2 * np.pi * length / total
    start = np.r_[0.0, h.cumsum()[:-1]]
    # For g = theta - s, g'' comprises constant -2d/h² on each
    # interval plus the jumps of theta' at its ends. Integrate each
    # part exactly. Fourier(g'')_k = -k² Fourier(g)_k.
    jumps = (beta - alpha + d) / h - np.roll((beta - alpha - d) / h, 1)

    def coefficient(k):
        mid = start + h / 2
        density = -2 * d / h * np.sinc(k * h / (2 * np.pi))
        value = jumps @ np.exp(-1j * k * start) + density @ np.exp(-1j * k * mid)
        return -value / (2 * np.pi * k * k)

    return np.array([coefficient(k) for k in modes]), total


def _phase(z, modes, start):
    if start is None:
        return z, 0.0
    ref = z[start - 2]
    if abs(ref) < 1e-10 * max(1.0, np.max(abs(z))):
        raise PalaeoError("undefined_phase", "Selected starting harmonic has negligible amplitude")
    # A kth mode identifies k equivalent starting points. Resolve this
    # within-outline ambiguity by comparing all retained harmonics in order.
    shifts = (2 * np.pi * np.arange(start) - np.angle(ref)) / start

    def candidate(shift):
        return z * np.exp(1j * modes * shift)

    def key(shift):
        v = candidate(shift)
        return tuple(np.column_stack((v.real, v.imag)).ravel().round(11))

    shift = max(shifts, key=key)
    return candidate(shift), shift % (2 * np.pi)


def _coefficients(cosine, sine, modes, samples):
    entries = {}
    for j, k in enumerate(modes):
        entries[f"cos{k}"] = cosine[:, j]
        entries[f"sin{k}"] = sine[:, j]
    return Table(entries, index=samples, index_name="specimen")


@operation(
    domain="morphometrics",
    summary="Hangle Fourier descriptors of closed outlines using circular tangent interpolation",
    keywords=("Hangle Fourier descriptors", "Haines Crampton outline harmonics", "tangent angle", "starting harmonic"),
    conventions=(
        "counterclockwise",
        "arc length in radians",
        "modes 2 through harmonics",
        "complex half coefficients and real harmonic pairs",
        "optional single-mode phase",
    ),
)
def hangle(x: object, *, harmonics: int = 24, starting_harmonic: int | None = None, smoothing: int = 0) -> Result:
    """Compute intrinsic Fourier descriptors from a continuous angle spline.

    Give closed outlines. Harmonics is the highest retained mode. Specify a
    starting harmonic to set its phase to zero, or use a homologous first
    vertex. Smoothing counts circular 1:2:1 passes. No matching across
    specimens is attempted. The a,b fields use the paper's complex scale.

    >>> import palaeokit as pk
    >>> pk.hangle([[1,0],[0,1],[-1,0],[0,-1]], harmonics=5).power.shape
    (1, 4)
    """
    if type(harmonics) is not int or harmonics < 2 or type(smoothing) is not int or smoothing < 0:
        raise PalaeoError("invalid_option", "Use maximum mode ≥2 and nonnegative smoothing iterations")
    if starting_harmonic is not None and (
        type(starting_harmonic) is not int or not 2 <= starting_harmonic <= harmonics
    ):
        raise PalaeoError("invalid_harmonic", "Choose an available mode from 2 to harmonics")
    data = _outlines(x, "hangle")
    n = sum(data.lengths)
    guard_bytes(1800 * max(data.lengths) + 384 * harmonics * len(data), "angle spline")
    guard_work(
        n * (smoothing + harmonics) + len(data) * harmonics * (starting_harmonic or 0),
        "work_units",
        "Hangle projections",
    )
    modes = np.arange(2, harmonics + 1)
    coefficients, perimeters, shifts = [], [], []
    for points in data.coordinates:
        points = _ccw(points, "hangle")
        for _ in range(smoothing):
            points = (np.roll(points, -1, axis=0) + 2 * points + np.roll(points, 1, axis=0)) / 4
        if smoothing:
            points = _ccw(points, "hangle")
        z, total = _hangle(points, modes)
        z, shift = _phase(z, modes, starting_harmonic)
        coefficients.append(z)
        perimeters.append(total)
        shifts.append(shift)
    z = np.array(coefficients)
    a, b = z.real, z.imag
    return Result(
        "hangle",
        dict(
            specimens=data.samples,
            modes=modes,
            perimeter=np.array(perimeters),
            phase_shift=np.array(shifts),
            a=a,
            b=b,
            cosine=2 * a,
            sine=-2 * b,
            power=4 * abs(z) ** 2,
            coefficients=_coefficients(2 * a, -2 * b, modes, data.samples),
        ),
        warnings=data.warnings,
        headline=("modes",),
    )


def _shape_function(x, n):
    closed = np.vstack((x, x[:1]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arc = np.r_[0.0, lengths.cumsum()]
    z = np.arange(n) / n
    vertices = np.column_stack([np.interp(z * arc[-1], arc, v) for v in closed.T])
    delta = vertices - np.roll(vertices, 1, axis=0)
    if np.any(np.linalg.norm(delta, axis=1) < 1e-12 * arc[-1]):
        raise PalaeoError("coincident_points", "Interpolated chords must have nonzero length")
    tangent = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    return tangent - tangent[0] - 2 * np.pi * z, vertices, arc[-1]


@operation(
    domain="morphometrics",
    summary="Eigenshape axes from equally spaced closed contours and tangent angle PCA",
    keywords=("eigenshape axes", "tangent angle PCA", "Lohmann", "MacLeod", "Zahn Roskies"),
    conventions=(
        "homologous first vertex",
        "counterclockwise arc interpolation",
        "incoming chords",
        "subtract reference circle",
        "covariance PCA with n−1 divisor",
    ),
)
def eigenshapes(x: object, *, points: int = 128, dimensions: int | None = None) -> Result:
    """Ordinate shapes from changes in tangent angle around homologous outlines.

    Start all contours at the corresponding vertex. Choose the number of
    interpolated points explicitly for a resolution study. The returned
    axes live in tangent-angle space. They need not close as polygons.

    >>> import palaeokit as pk
    >>> x = [[[0,0],[1,0],[1,1],[0,1]], [[0,0],[2,0],[2,1],[0,1]]]
    >>> pk.eigenshapes(x, points=12).explained.tolist()
    [1.0]
    """
    data = _outlines(x, "eigenshapes")
    n = len(data)
    if n < 2:
        raise PalaeoError("insufficient_specimens", "Supply at least two homologous outlines")
    if type(points) is not int or points < 4:
        raise PalaeoError("invalid_points", "Sample at least four points around each contour")
    guard_bytes(192 * n * points, "eigenshape coordinates")
    guard_work(n * points * min(n, points), "work_units", "eigenshape SVD")
    profiles, coords, lengths = zip(*(_shape_function(_ccw(x, "eigenshapes"), points) for x in data.coordinates))
    profiles = np.array(profiles)
    center = profiles.mean(axis=0)
    centered = profiles - center
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(s > max(1e-11, s[0] * 1e-10)))
    if not rank:
        raise PalaeoError("no_shape_variation", "The normalised angle profiles coincide")
    k = rank if dimensions is None else dimensions
    if type(k) is not int or not 1 <= k <= rank:
        raise PalaeoError("invalid_dimensions", "Requested eigenshapes exceed the resolved rank", rank=rank)
    if k < rank and s[k - 1] - s[k] < 1e-10 * s[0]:
        raise PalaeoError("tied_axes", "A repeated eigenvalue spans the requested cutoff")
    axes = vt[:k].T
    axes = axes * np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(k)])
    eigenvalues = s[:rank] ** 2 / (n - 1)
    return Result(
        "eigenshapes",
        dict(
            specimens=data.samples,
            coordinates=np.array(coords),
            perimeter=np.array(lengths),
            profiles=profiles,
            mean_profile=center,
            loadings=axes,
            dimensions=k,
            rank=rank,
            eigenvalues=eigenvalues,
            explained=eigenvalues / eigenvalues.sum(),
            scores=axis_table(centered @ axes, data.samples, "ES", "specimen"),
        ),
        warnings=data.warnings,
        headline=("dimensions", "explained"),
    )


def _interior(z, centroid):
    """Intersect the inward half planes. The resulting kernel is convex."""
    edges = np.roll(z, -1, axis=0) - z
    if np.all(_cross(edges, centroid - z) > 1e-12 * np.linalg.norm(edges, axis=1)):
        return centroid, False
    guard_work(len(z) ** 2, "work_units", "polygon kernel")
    lo, hi = z.min(axis=0), z.max(axis=0)
    poly = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
    for p, e in zip(z, edges):
        d = _cross(e, poly - p)
        new = []
        for i, a in enumerate(poly):
            if (d[i - 1] < 0) != (d[i] < 0):
                t = d[i - 1] / (d[i - 1] - d[i])
                new.append(poly[i - 1] + t * (a - poly[i - 1]))
            if d[i] >= 0:
                new.append(a)
        if len(new) < 3:
            raise PalaeoError("non_star_shaped", "No interior point sees the whole contour")
        poly = np.array(new)
    return poly.mean(axis=0), True


def _radial(points, center, count):
    scale = float(np.max(np.ptp(points, axis=0)))
    z = (points - points[0]) / scale
    q = np.roll(z, -1, axis=0)
    area = _cross(z, q)
    centroid = area @ (z + q) / (3 * area.sum())
    if center is None:
        origin, adjusted = _interior(z, centroid)
    else:
        origin, adjusted = (center - points[0]) / scale, False
    p = z - origin
    q = np.roll(p, -1, axis=0)
    determinant = _cross(p, q)
    if np.any(determinant <= 1e-12 * np.linalg.norm(q - p, axis=1)):
        raise PalaeoError("non_star_shaped", "The radial origin must be strictly inside the visibility kernel")
    delta = np.arctan2(determinant, np.sum(p * q, axis=1))
    if abs(delta.sum() - 2 * np.pi) > 1e-8:
        raise PalaeoError("non_star_shaped", "The contour winds more than once around the origin")
    # The strictly increasing polar angle now gives a unique edge per ray.
    theta = 2 * np.pi * np.arange(count) / count
    start = math.atan2(p[0, 1], p[0, 0])
    segment = np.searchsorted(np.cumsum(delta), theta)
    ray = np.column_stack((np.cos(theta + start), np.sin(theta + start)))
    radius = scale * determinant[segment] / _cross(ray, (q - p)[segment])
    return radius, points[0] + origin * scale, start, adjusted


@operation(
    domain="morphometrics",
    summary="Radial Fourier analysis of star shaped contour harmonics",
    keywords=("radial Fourier analysis", "star shaped contour harmonics", "polar radius", "outline spectrum"),
    conventions=(
        "strict interior kernel",
        "first vertex fixes angle zero",
        "equal-angle rays",
        "radius divided by its mean",
        "two real coefficients per mode",
    ),
)
def polar_fourier(x: object, *, harmonics: int = 10, points: int = 128, center: object = None) -> Result:
    """Describe an outline as radius versus angle around a visible centre.

    Give a centre per outline or one common x,y pair. The default uses
    the area centroid where possible, otherwise an interior kernel point.
    A single-valued radial contour is essential. Start at a homologous
    vertex for comparisons of the signed coefficients across specimens.

    >>> import palaeokit as pk
    >>> pk.polar_fourier([[0,0],[1,0],[1,1],[0,1]], harmonics=4).power.shape
    (1, 4)
    """
    data = _outlines(x, "polar_fourier")
    if type(harmonics) is not int or type(points) is not int or harmonics < 1 or points < max(4, 2 * harmonics + 1):
        raise PalaeoError("invalid_harmonic", "Sample more than twice the maximum harmonic and at least four rays")
    guard_bytes(256 * (len(data) * points + sum(data.lengths)), "polar rays and harmonics")
    guard_work(len(data) * points * points.bit_length(), "work_units", "polar spectrum")
    if center is None:
        centers = [None] * len(data)
    else:
        try:
            centers = np.asarray(center, dtype=float)
            if centers.shape == (2,):
                centers = np.broadcast_to(centers, (len(data), 2))
            if centers.shape != (len(data), 2) or not np.isfinite(centers).all():
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise PalaeoError("invalid_center", "Give a finite pair of coordinates per specimen") from exc
    rows = [_radial(_ccw(poly, "polar_fourier"), c, points) for poly, c in zip(data.coordinates, centers, strict=True)]
    radius, origins, first, moved = map(np.asarray, zip(*rows))
    notes = []
    if np.any(moved):
        notes.append(
            Diagnostic(
                "kernel_center",
                "Used an interior visibility kernel point instead of the area centroid",
                {"specimens": [s for s, m in zip(data.samples, moved) if m]},
            )
        )
    size = radius.mean(axis=1)
    z = np.fft.rfft(radius / size[:, None], axis=1) / points
    fitted = np.zeros_like(z)
    fitted[:, : harmonics + 1] = z[:, : harmonics + 1]
    reconstruction = np.fft.irfft(fitted * points, n=points, axis=1) * size[:, None]
    modes = np.arange(1, harmonics + 1)
    a, b = 2 * z[:, modes].real, -2 * z[:, modes].imag
    if np.any(reconstruction <= 0):
        notes.append(
            Diagnostic("nonpositive_radius", "Truncation gives nonpositive reconstructed radii. Increase harmonics")
        )
    return Result(
        "polar_fourier",
        dict(
            specimens=data.samples,
            centers=origins,
            start_angle=first,
            radii=radius,
            mean_radius=size,
            modes=modes,
            cosine=a,
            sine=b,
            power=a * a + b * b,
            reconstructed_radii=reconstruction,
            coefficients=_coefficients(a, b, modes, data.samples),
        ),
        warnings=data.warnings,
        diagnostics=notes,
        headline=("mean_radius", "modes"),
    )
