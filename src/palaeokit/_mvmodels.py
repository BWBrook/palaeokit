"""Classical multivariate location, dispersion and normality tests."""

import itertools
import math
from typing import Literal

import numpy as np

from ._data import Container, Measurements, as_container, group_labels, labels, square_guard, vector
from ._errors import PalaeoError, guard_bytes, option
from ._morphometrics import Landmarks
from ._mvtests import _holm
from ._permute import MAX_EXACT, allocation_schedule, check_permutations, tail
from ._registry import operation, used_seed
from ._result import Result, Table


def _complete(x, op):
    table = as_container(x, (Measurements,), op)
    if not np.isfinite(table.values).all():
        raise PalaeoError("missing_measurements", f"{op} requires complete measurement rows")
    return table


def _covariance_inverse(ss):
    eig, vectors = np.linalg.eigh(ss)
    if eig[-1] <= 0 or eig[0] <= np.finfo(float).eps * len(eig) * eig[-1]:
        raise PalaeoError("singular_covariance", "The within-group covariance must have full rank")
    return (vectors / eig) @ vectors.T


def _samples_by_group(values, ids):
    levels = list(dict.fromkeys(ids))
    if len(levels) < 2:
        raise PalaeoError("insufficient_groups", "At least two groups are required")
    return levels, [values[np.asarray(ids) == g] for g in levels]


def _hotelling_f(t2, p, residual_df):
    from scipy.stats import f
    df2 = residual_df - p + 1
    if df2 < 1:
        raise PalaeoError("insufficient_samples", "More residual degrees of freedom are needed for Hotelling inference")
    statistic = float(t2 * df2 / (residual_df * p))
    return statistic, float(f.sf(statistic, p, df2)), df2


@operation(domain="multivariate", summary="One-sample, two-sample and paired Hotelling T-squared with permutation inference",
           keywords=("Hotelling", "T-squared", "multivariate t", "paired difference", "sign flip", "Mahalanobis"),
           conventions=("sample covariance uses n−1; independent samples pool covariance across their residual degrees of freedom",
                        "one-sample and paired permutations independently flip each centred difference vector"),
           variants=("design",), plot="multivariate:mean_difference")
def hotelling(x, y=None, *, design: Literal["one_sample", "two_sample", "paired"] = "one_sample",
              mean=None, permutations: int = 0, seed: int | None = None):
    """Test a multivariate mean against a declared value, or compare two independent or paired samples.

    The primary p-value uses the finite-sample F distribution under normality. Request permutations
    for a separate sign-flip or group-allocation p-value. Paired measurement tables align on sample
    labels and columns. Each difference vector must be independent and symmetric for sign flips.

    >>> import palaeokit as pk
    >>> round(pk.hotelling([[1],[2],[3]]).statistic, 6)
    12.0
    """
    option(design, ("one_sample","two_sample","paired"), "design")
    x_table = _complete(x, "hotelling")
    a = x_table.values
    n1, p = a.shape
    if n1 < 2:
        raise PalaeoError("insufficient_samples", "At least two observations per sample are required")
    if design == "one_sample" and y is not None or design != "one_sample" and y is None:
        raise PalaeoError("invalid_design", "Supply y for paired or independent samples only")
    target = np.zeros(p) if mean is None else vector(mean, "mean")
    if len(target) != p:
        raise PalaeoError("matrix_alignment", "The null difference needs one value per variable")
    if isinstance(permutations, bool) or not isinstance(permutations, int) or permutations < 0:
        raise PalaeoError("invalid_permutations", "permutations must be a nonnegative integer")
    if permutations:
        check_permutations(permutations)
    n2 = None
    if y is not None:
        y_table = _complete(y, "hotelling")
        b = y_table.values
        n2 = len(b)
        if b.shape[1] != p or n2 < 2 or isinstance(x, Measurements) and isinstance(y, Measurements) and x.columns != y.columns:
            raise PalaeoError("matrix_alignment", "Both samples must use the same variables with at least two observations")
        if design == "paired":
            if n1 != n2:
                raise PalaeoError("matrix_alignment", "Paired samples must have equal sizes")
            if isinstance(x, Measurements) and isinstance(y, Measurements):
                if set(x.samples) != set(y.samples):
                    raise PalaeoError("matrix_alignment", "Paired measurement tables require matching sample IDs")
                b = b[[y.samples.index(v) for v in x.samples]]
            a = a - b
    if design == "two_sample":
        a = a - target
        d = a.mean(0) - b.mean(0)
        ca, cb = a - a.mean(0), b - b.mean(0)
        sse = ca.T @ ca + cb.T @ cb
        mult, nu = n1*n2/(n1+n2), n1+n2-2
    else:
        a = a - target
        d = a.mean(0)
        centred = a - d
        sse = centred.T @ centred
        mult, nu = n1, n1-1
    if nu < p:
        raise PalaeoError("insufficient_samples", "Within-sample residual df must at least equal the variable count")
    t2 = float(mult * nu * (d @ _covariance_inverse(sse) @ d))
    f_value, pval, df2 = _hotelling_f(t2,p,nu)
    perm_p, exact, draws = None, None, 0
    if permutations:
        if design == "two_sample":
            pooled = np.vstack([a,b])
            c = pooled - pooled.mean(0)
            total_inv = _covariance_inverse(c.T @ c)
            mode, space, indices = allocation_schedule([0]*n1+[1]*n2, permutations, seed, [np.arange(n1+n2)])
            shuffled = np.stack([pooled[order[:n1]].mean(0)-pooled[order[n1:]].mean(0) for order in indices])
            values = mult * np.sum((shuffled @ total_inv) * shuffled, axis=1)
        else:
            if n1 > 12000:
                raise PalaeoError("resource_limit", "The sign-flip space exceeds the supported integer size")
            space = 2**n1
            mode = "exact" if space <= min(MAX_EXACT, permutations+1) else "monte_carlo"
            draws = space if mode == "exact" else permutations
            guard_bytes(8*(draws + p*n1), "Hotelling sign-flip statistic")
            total_inv = _covariance_inverse(a.T @ a)
            if mode == "exact":
                signs = itertools.product((-1,1),repeat=n1)
            else:
                rng = np.random.default_rng(used_seed(seed))
                signs = (2*rng.integers(0,2,size=n1)-1 for _ in range(draws))
            values = np.empty(draws)
            for i, sign in enumerate(signs):
                offset = np.asarray(sign) @ a / n1
                values[i] = mult * (offset @ total_inv @ offset)
        observed = float(mult * d @ total_inv @ d)
        perm_p = tail(values, observed, mode, space, permutations)[0]
        exact, draws = mode=="exact", len(values)
    return Result("hotelling", {"statistic":t2,"f":f_value,"df1":p,"df2":df2,"p_value":pval,"variables":x_table.columns,
                  "mean_difference":d,"null_mean":target,"permutation_p":perm_p,"permutations":draws,"exact":exact,
                  "n":n1 if design!="two_sample" else n1+n2,"design":design}, headline=("statistic","f","p_value","permutation_p"))


@operation(domain="multivariate", summary="One-way MANOVA with Wilks–Rao, Pillai and pooled pairwise Hotelling tests",
           keywords=("MANOVA", "multivariate analysis of variance", "Wilks lambda", "Pillai", "Rao F", "Procrustes constraints"),
           conventions=("project centred responses onto the leading p minus constraints singular vectors",
                        "pairwise T-squared uses all-group pooled residual covariance and Holm multiplicity adjustment"),
           plot="multivariate:manova_plot")
def manova(x, groups, *, constraints: int | None = None):
    """Compare group mean vectors with Wilks' lambda and Pillai's trace, including adjusted pairwise contrasts.

    A GPA result supplies tangent coordinates. Its explicit shape constraints are four in 2-D and
    seven in 3-D at unit centroid size, or six in 3-D with size retained. Aligned tensors and tangent
    coordinate tables are also accepted. Curvature can leave small variance on constrained axes.
    Each group requires replication and the within-group covariance must span the retained dimensions.

    >>> import palaeokit as pk
    >>> pk.manova([[0], [1], [2], [3], [4], [5]], ["a"]*3 + ["b"]*3).response_df
    1
    """
    from scipy.linalg import eigvalsh
    from scipy.stats import f
    expected = None
    if isinstance(x, Result) and x.operation == "procrustes":
        table, y = None, x.tangent.values
        expected = 4 if x.aligned.shape[-1] == 2 else 7
    elif isinstance(x, Landmarks):
        table, y = x, x.values.reshape(len(x.samples), -1)
    elif isinstance(x, np.ndarray) and x.ndim == 3:
        if x.shape[2] not in (2, 3):
            raise PalaeoError("invalid_matrix", "Shape coordinates need two or three Cartesian axes")
        table = _complete(x.reshape(len(x), -1), "manova")
        y = table.values
    else:
        table = _complete(x, "manova")
        y = table.values
    n, original = y.shape
    ids = group_labels(groups, table, n)
    centred = y - y.mean(0)
    _, singular, basis = np.linalg.svd(centred, full_matrices=False)
    rank = int(np.count_nonzero(singular > max(y.shape)*np.finfo(float).eps*singular[0]))
    if rank == 0:
        raise PalaeoError("zero_dispersion", "The response matrix has no variation")
    if constraints is None and (rank != original or expected is not None):
        raise PalaeoError("constraints_required", "Declare the number of response constraints before testing shape or dependent coordinates",
                          expected=expected, observed_nullity=original-rank)
    count = 0 if constraints is None else constraints
    if type(count) is not int or not 0 <= count < original or expected is not None and count != expected:
        raise PalaeoError("invalid_constraints", "constraints must match the response geometry",
                          expected=expected, observed_nullity=original-rank)
    retained = original - count
    if rank < retained or count and rank == original:
        raise PalaeoError("rank_mismatch", "Declared constraints are inconsistent with the measured response rank",
                          rank=rank, variables=original, constraints=count)
    response = centred @ basis[:retained].T
    warnings, diagnostics = [], []
    if count:
        dropped = float(np.sum(singular[retained:]**2) / (singular @ singular))
        diagnostics.append({"code": "constraints_projection", "message": f"Tested {retained} centred response axes",
                            "details": {"dropped_variance": dropped}})
        if dropped > 0.01:
            warnings.append({"code": "constraints_drop_variance",
                             "message": f"The discarded axes contain {dropped:.1%} of the response variance",
                             "details": {"dropped_variance": dropped}})
    levels, parts = _samples_by_group(response, ids)
    k = len(parts)
    if min(map(len,parts)) < 2 or n-k < retained:
        raise PalaeoError("insufficient_samples", "Replicated groups and sufficient residual rank are required")
    means = np.stack([v.mean(0) for v in parts])
    residual = np.vstack([v-m for v,m in zip(parts,means)])
    E = residual.T@residual
    inv = _covariance_inverse(E)
    H = (means.T*np.array([len(v) for v in parts])) @ means
    roots = np.maximum(0, eigvalsh(H,E))
    h, nu, p = k-1, n-k, retained
    wilks = float(np.prod(1/(1+roots)))
    pillai = float(np.sum(roots/(1+roots)))
    s = min(p,h)
    term = (p*p*h*h-4)/(p*p+h*h-5) if p*p+h*h>5 else 1
    t = math.sqrt(term) if term>0 else 1
    df1, df2 = p*h, t*(nu-(p-h+1)/2)-(p*h-2)/2
    wilks_f = float(np.expm1(np.log1p(roots).sum()/t) * df2 / df1)
    pd1, pd2 = s*(abs(p-h)+s), s*(nu-p+s)
    pillai_f = (pd2/pd1) * pillai/float(np.sum(1/(1+roots[-s:])))
    guard_bytes(96*k*(k-1)//2, "pairwise MANOVA tests")
    pairs, distances, stats, pvalues = [], [], [], []
    for a,b in itertools.combinations(range(k),2):
        d = means[a]-means[b]
        mahal = float(nu*(d @ inv @ d))
        t2 = mahal*len(parts[a])*len(parts[b])/(len(parts[a])+len(parts[b]))
        pairs.append((levels[a],levels[b]))
        distances.append(mahal)
        stats.append(t2)
        pvalues.append(_hotelling_f(t2,p,nu)[1])
    pairwise = Table({"group_a":[v[0] for v in pairs],"group_b":[v[1] for v in pairs],"mahalanobis_squared":distances,
                      "t_squared":stats,"p_value":pvalues,"p_holm":_holm(pvalues),
                      "p_bonferroni":np.minimum(1,np.array(pvalues)*len(pvalues))})
    return Result("manova", {"wilks_lambda":wilks,"rao_f":wilks_f,"wilks_df":[df1,df2],"wilks_p":float(f.sf(wilks_f,df1,df2)),
                  "pillai_trace":pillai,"pillai_f":pillai_f,"pillai_df":[pd1,pd2],"pillai_p":float(f.sf(pillai_f,pd1,pd2)),
                  "response_df":p, "residual_df":nu,"constraints":count,"roots":roots[::-1],"groups":levels,"pairwise":pairwise,
                  "n":n}, warnings=warnings, diagnostics=diagnostics, headline=("wilks_lambda","wilks_p","pillai_trace","pillai_p"))


@operation(domain="multivariate", summary="Box's M test for homogeneity of covariance matrices across groups",
           keywords=("Box M", "covariance homogeneity", "heteroscedasticity", "covariance matrices"),
           conventions=("pooled covariance uses group residual df; Box's first-order chi-square correction",),
           plot="multivariate:covariance_determinants")
def box_m(x, groups):
    """Test equal covariance matrices using the corrected chi-square approximation to Box's M.

    Supply complete continuous observations and independent group labels. Every group covariance
    must be positive definite. The test assumes multivariate normality.

    >>> import palaeokit as pk
    >>> round(pk.box_m([[0],[1],[2],[5],[6],[7]], ["a"]*3+["b"]*3).statistic, 6)
    0.0
    """
    from scipy.stats import chi2
    table = _complete(x, "box_m")
    n, p = table.shape
    ids = group_labels(groups, table, n)
    levels, parts = _samples_by_group(table.values, ids)
    if min(map(len,parts)) <= p:
        raise PalaeoError("insufficient_samples", "Each group needs more observations than variables")
    degrees = np.array([len(g)-1 for g in parts])
    sse = [np.atleast_2d(np.cov(g,rowvar=False))*df for g,df in zip(parts,degrees)]
    for matrix in sse:
        _covariance_inverse(matrix)
    v, g = int(degrees.sum()), len(parts)
    logdet = np.array([np.linalg.slogdet(s/df)[1] for s,df in zip(sse,degrees)])
    pooled_logdet = float(np.linalg.slogdet(np.sum(sse,axis=0)/v)[1])
    m = max(0.0, v*pooled_logdet - degrees@logdet)
    c = (2*p*p+3*p-1)/(6*(p+1)*(g-1))*(np.sum(1/degrees)-1/v)
    chi = float((1-c)*m)
    df = (g-1)*p*(p+1)//2
    return Result("box_m", {"statistic":float(m),"chi_square":chi,"correction":float(1-c),"df":df,"p_value":float(chi2.sf(chi,df)),
                  "log_determinants":Table({"logdet":logdet,"df":degrees},index=levels,index_name="group"),
                  "pooled_logdet":pooled_logdet,"n":n}, headline=("statistic","chi_square","p_value"))


@operation(domain="multivariate", summary="Mardia skewness and kurtosis tests and the Doornik–Hansen multivariate normality test",
           keywords=("multivariate normality", "Doornik Hansen", "Mardia skewness kurtosis", "omnibus normality"),
           conventions=("maximum-likelihood covariance; Mardia tests use chi-square and two-sided normal tails",
                        "Doornik–Hansen symmetrically whitens the standardised responses and uses conditional gamma kurtosis"),
           plot="multivariate:normality_qq")
def mv_normality(x):
    """Report Mardia multivariate skewness and kurtosis and Doornik–Hansen's omnibus test.

    Requires at least eight observations and full response rank. Squared Mahalanobis distances
    accompany the tests for a diagnostic chi-square quantile plot.

    >>> import palaeokit as pk
    >>> pk.mv_normality([[v] for v in range(10)]).doornik_hansen_df
    2
    """
    from scipy.stats import chi2, norm
    y = _complete(x, "mv_normality").values
    n,p = y.shape
    if n<8 or n<=p:
        raise PalaeoError("insufficient_samples", "Multivariate normality needs n >= 8 and n > variables")
    centred = y-y.mean(0)
    sd = centred.std(0)
    if (sd==0).any():
        raise PalaeoError("singular_covariance", "Constant variables have no correlation whitening transform")
    scaled = centred/sd
    eig, rot = np.linalg.eigh(scaled.T@scaled/n)
    if eig[0]<=p*np.finfo(float).eps*eig[-1]:
        raise PalaeoError("singular_covariance", "The normality tests require full covariance rank")
    white = scaled @ (rot/np.sqrt(eig)) @ rot.T
    d2 = np.sum(white**2,axis=1)
    block = max(1,min(n, 65536//n))
    guard_bytes(16 * block*n, "Mardia cross-products")
    skew = max(0.0, sum(float(np.sum((white[i:i+block]@white.T)**3)) for i in range(0,n,block))/n**2)
    kurt = float(np.mean(d2**2))
    skew_df = p*(p+1)*(p+2)//6
    skew_stat = n*skew/6
    adjustment = (p+1)*(n+1)*(n+3)/(n*((n+1)*(p+1)-6))
    kurt_z = (kurt-p*(p+2))/math.sqrt(8*p*(p+2)/n)
    b1 = (white**3).mean(0)
    b2 = (white**4).mean(0)
    beta = 3*(n*n+27*n-70)*(n+1)*(n+3)/((n-2)*(n+5)*(n+7)*(n+9))
    w2 = math.sqrt(2*(beta-1))-1
    z1 = np.arcsinh(b1*math.sqrt((w2-1)*(n+1)*(n+3)/(12*(n-2))))/math.sqrt(math.log(w2)/2)
    den = (n-3)*(n+1)*(n*n+15*n-4)
    a = (n-2)*(n+5)*(n+7)*(n*n+27*n-70)/(6*den)
    c = (n-7)*(n+5)*(n+7)*(n*n+2*n-5)/(6*den)
    k = (n+5)*(n+7)*(n**3+37*n*n+11*n-313)/(12*den)
    alpha = a+b1**2*c
    z2 = (np.cbrt(np.maximum(0,b2-1-b1*b1)*k/alpha)-1+1/(9*alpha))*np.sqrt(9*alpha)
    omnibus = float(z1@z1+z2@z2)
    return Result("mv_normality", {"n":n,"p":p,"skewness":skew,"skewness_statistic":skew_stat,
                  "skewness_df":skew_df,"skewness_p":float(chi2.sf(skew_stat,skew_df)),
                  "corrected_skewness_p":float(chi2.sf(adjustment*skew_stat,skew_df)), "kurtosis":kurt,
                  "kurtosis_z":kurt_z,"kurtosis_p":float(2*norm.sf(abs(kurt_z))),"doornik_hansen":omnibus,
                  "doornik_hansen_df":2*p,"doornik_hansen_p":float(chi2.sf(omnibus,2*p)),"z_skew":z1,
                  "z_kurtosis":z2,"mahalanobis_squared":d2}, headline=("doornik_hansen","doornik_hansen_p","skewness_p","kurtosis_p"))


@operation(domain="multivariate", summary="Eight unweighted network statistics from an undirected adjacency or thresholded distance matrix",
           keywords=("network statistics", "graph diameter", "clustering coefficient", "radius", "density", "path length"),
           conventions=("simple undirected graph; clustering is zero at degree zero or one",
                        "whole-graph radius, diameter and path length are undefined in disconnected graphs"),
           plot="multivariate:network_plot")
def network_stats(adjacency, *, names=None, threshold: float | None = None):
    """Return order, size, density, degree, radius, diameter, characteristic path length and clustering.

    Supply a symmetric zero-diagonal binary matrix. A distance threshold instead joins all distinct
    nodes at distance at most the threshold. Isolated nodes remain in the graph.

    >>> import palaeokit as pk
    >>> pk.network_stats([[0,1,0],[1,0,1],[0,1,0]]).diameter
    2
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, shortest_path
    try:
        a = np.asarray(adjacency.values if isinstance(adjacency, Container) else adjacency, dtype=float)
    except (TypeError,ValueError) as exc:
        raise PalaeoError("invalid_adjacency","Provide a square numeric adjacency or distance matrix") from exc
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or len(a)==0 or not np.isfinite(a).all() or not np.array_equal(a,a.T):
        raise PalaeoError("invalid_adjacency","The graph must be a nonempty finite square symmetric matrix")
    if (np.diag(a)!=0).any() or (a<0).any():
        raise PalaeoError("invalid_adjacency","Diagonal entries must be zero and edges or distances nonnegative")
    n = len(a)
    square_guard(n, 6, "unweighted shortest paths")
    ids = labels(names if names is not None else adjacency.samples if isinstance(adjacency, Container) else range(1,n+1),"node")
    if len(ids)!=n:
        raise PalaeoError("matrix_alignment","Provide one unique label per node")
    if threshold is None:
        if not np.all((a==0)|(a==1)):
            raise PalaeoError("invalid_adjacency","Unweighted edges must be zero or one; use a threshold for distances")
        edges = a!=0
    else:
        if not np.isfinite(threshold) or threshold<0:
            raise PalaeoError("invalid_option","Distance threshold must be finite and nonnegative")
        edges = (a<=threshold) & ~np.eye(n,dtype=bool)
    graph = csr_matrix(edges.astype(float))
    components, membership = connected_components(graph,directed=False)
    paths = shortest_path(graph,directed=False,unweighted=True)
    degree = edges.sum(axis=1)
    closed = np.asarray((graph @ graph).multiply(graph).sum(1)).ravel()
    cluster = np.divide(closed,degree*(degree-1),out=np.zeros(n),where=degree>1)
    eccentricity = np.max(np.where(np.isfinite(paths),paths,0),axis=1)
    pairs = np.triu_indices(n,1)
    m = int(degree.sum()//2)
    warns = [{"code":"disconnected_graph","message":"Whole-graph path lengths, radius and diameter are undefined"}] if components>1 else []
    return Result("network_stats", {"node_count":n,"edge_count":m,"density":2*m/(n*(n-1)) if n>1 else 0.0,
                  "mean_degree":float(degree.mean()),"diameter":int(eccentricity.max()) if components==1 else None,
                  "radius":int(eccentricity.min()) if components==1 else None,
                  "characteristic_path_length":float(paths[pairs].mean()) if components==1 and n>1 else None,
                  "mean_clustering":float(cluster.mean()),"components":components,"adjacency":edges,
                  "nodes":Table({"degree":degree,"component":membership,"clustering":cluster,"component_eccentricity":eccentricity},
                                index=ids,index_name="node")},warnings=warns,headline=("node_count","edge_count","density","diameter"))
