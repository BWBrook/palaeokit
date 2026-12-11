"""Two-factor crossed distance-based models and rank-similarity tests."""

from itertools import combinations
from typing import Literal

import numpy as np

from ._data import Distance, as_container, group_labels, square_guard
from ._errors import PalaeoError, option
from ._permute import allocation_schedule, blocks, check_permutations, sample_schedule, tail
from ._registry import operation
from ._result import Result, Table


def _crossed(x, a, b, op):
    table = as_container(x,(Distance,),op)
    n = len(table.samples)
    labels = [np.asarray(group_labels(f,table,n)) for f in (a,b)]
    levels = [list(dict.fromkeys(v.tolist())) for v in labels]
    if min(map(len,levels))<2:
        raise PalaeoError("insufficient_groups","Each crossed factor needs at least two levels")
    cell_counts = np.array([[( (labels[0]==i) & (labels[1]==j)).sum() for j in levels[1]] for i in levels[0]])
    if np.any(cell_counts==0):
        raise PalaeoError("empty_cells","Every crossed factor combination must be present")
    return table, labels, levels, cell_counts


def _basis(*terms):
    design = np.column_stack(terms)
    return np.linalg.qr(design,mode="reduced")[0]


@operation(domain="multivariate", summary="Crossed two-factor PERMANOVA with reduced-model residual permutations and interaction",
           keywords=("two-way PERMANOVA", "permutational MANOVA", "adonis", "interaction", "marginal", "strata"),
           conventions=("main effects compare additive models; the interaction compares the full model to A+B",
                        "all terms use the full-model residual mean square; Freedman–Lane permutations within strata",
                        "signed PCoA retains negative inertia for semimetric dissimilarities"),
           variants=("ss",), plot="multivariate:factor_effects")
def two_way_permanova(x, a, b, *, ss: Literal["marginal","sequential"] | None = None, strata=None,
                      permutations: int = 999, exchangeable: bool = False, seed: int | None = None):
    """Test two crossed effects and their interaction on a distance matrix.

    An unbalanced design requires explicit marginal or sequential sums of squares. Every cell must
    have observations and the full interaction fit needs residual degrees of freedom. Reduced-model
    residuals are permuted within strata and added to reduced-model fitted values for each term.

    >>> import palaeokit as pk
    >>> v = [0.,1.,2.,4.,3.,5.,7.,8.]
    >>> d = [[abs(x-y) for y in v] for x in v]
    >>> pk.two_way_permanova(d, [0]*4+[1]*4, [0,0,1,1]*2, permutations=9, seed=2).table.index
    ('A', 'B', 'A:B')
    """
    table, factors, levels, counts = _crossed(x,a,b,"two_way_permanova")
    if ss is not None:
        option(ss,("marginal","sequential"),"ss")
    elif counts.min()!=counts.max():
        raise PalaeoError("ss_required","Unequal cell counts require ss='marginal' or 'sequential'")
    mode_ss = ss or "marginal"
    n = len(table.samples)
    dfres = n-counts.size
    if dfres<1:
        raise PalaeoError("no_residual_df","The full interaction design requires replication")
    square_guard(n,8,"two-way PERMANOVA projections")
    _,members = blocks(strata,table,exchangeable,"two_way_permanova")
    requested = check_permutations(permutations)
    mode,space,indices = sample_schedule(n,requested,seed,members)
    a_col,b_col = [np.column_stack([group==level for level in lev[1:]]).astype(float) for group,lev in zip(factors,levels)]
    intercept = np.ones(n)
    q0,qa,qb,qadd = _basis(intercept),_basis(intercept,a_col),_basis(intercept,b_col),_basis(intercept,a_col,b_col)
    cross = (a_col[:,:,None]*b_col[:,None,:]).reshape(n,-1)
    qfull = _basis(intercept,a_col,b_col,cross)
    d2 = table.values**2
    gram = -.5*(d2-d2.mean(0)-d2.mean(1)[:,None]+d2.mean())
    eigen,vectors = np.linalg.eigh(gram)
    mask = np.abs(eigen)>np.finfo(float).eps*n*np.max(np.abs(eigen))
    coords = vectors[:,mask]*np.sqrt(np.abs(eigen[mask]))
    signs = np.sign(eigen[mask])
    if not len(signs):
        raise PalaeoError("zero_total_variation","Every observed dissimilarity is zero")

    def inertia(matrix):
        return float(np.sum((matrix*matrix).sum(axis=0)*signs))

    total = inertia(coords)
    tolerance = 64*np.finfo(float).eps*float(np.sum(coords**2))
    reduced = (qb if mode_ss=="marginal" else q0,qa,qadd)
    fitted = (qadd if mode_ss=="marginal" else qa,qadd,qfull)
    rows = []
    for qr,qf in zip(reduced,fitted):
        delta_df = qf.shape[1]-qr.shape[1]
        reduced_fit = qr@(qr.T@coords)
        residual = coords-reduced_fit

        def test(data,observed=False):
            effect = inertia(qf.T@data)-inertia(qr.T@data)
            err = inertia(data-qfull@(qfull.T@data))
            if err<=tolerance:
                if observed or err < -tolerance:
                    raise PalaeoError("undefined_residual_inertia","The full-model residual inertia must be positive")
                return (np.inf if effect>tolerance else -np.inf if effect < -tolerance else 0.0),effect,err
            return (effect/delta_df)/(err/dfres),effect,err

        fval,ss_term,err = test(coords,True)
        null = np.array([test(reduced_fit+residual[order])[0] for order in indices])
        prob = tail(null,fval,mode,space,requested)[0]
        rows.append((ss_term,delta_df,fval,prob))
    return Result("two_way_permanova", {"table":Table(dict(zip(("ss","df","statistic","p_value"),zip(*rows))),
                  index=("A","B","A:B"),index_name="term"),"ss_type":mode_ss,"residual_ss":err,"residual_df":dfres,
                  "total_ss":total,"n":n,"exact":mode=="exact","permutations":len(indices),
                  "cell_counts":counts,"levels_a":levels[0],"levels_b":levels[1]},
                  headline=("table","residual_df","ss_type"))


def _unreplicated_rank_matrices(distance,members,focal,order):
    from scipy.stats import rankdata
    ranks = []
    for block in members:
        where = np.array([block[np.flatnonzero(focal[block]==g)[0]] for g in order])
        arr = distance[np.ix_(where,where)]
        iu = np.triu_indices(len(where),1)
        r = rankdata(arr[iu])
        r -= r.mean()
        norm = np.linalg.norm(r)
        if norm==0:
            raise PalaeoError("constant_ranks","A block has identical pair dissimilarities; inter-block rank correlation is undefined")
        ranked = np.zeros_like(arr)
        ranked[iu] = r/norm
        ranked = ranked + ranked.T
        ranks.append((where,ranked))
    return ranks


@operation(domain="multivariate", summary="Two-factor crossed ANOSIM for replicated or unreplicated designs",
           keywords=("two-way ANOSIM", "Clarke Warwick", "crossed factors", "unreplicated design", "rank concordance"),
           conventions=("replicated: equally weight the within-block one-way ANOSIM R values",
                        "unreplicated: average inter-block Spearman correlations over matched treatment distances",
                        "permute tested-factor labels within levels of the other factor"),
           variants=("design",), plot="multivariate:factor_effects")
def two_way_anosim(x, a, b, *, design: Literal["replicated","unreplicated"] = "replicated",
                   permutations: int = 999, exchangeable: bool = False, seed: int | None = None):
    """Test crossed factors using within-block ranks, following Clarke and Clarke–Warwick.

    Replicated designs need at least two observations per cell. Without replication, compare rank
    concordance of the among-treatment dissimilarities across blocks. At least three treatment
    levels are needed for that factor's unreplicated test.

    >>> import palaeokit as pk
    >>> x = [0, 1, 5, 9, 11, 17, 18, 23, 29]
    >>> d = [[abs(i-j) for j in x] for i in x]
    >>> pk.two_way_anosim(d, [0]*3+[1]*3+[2]*3, [0,1,2]*3, design="unreplicated", permutations=99).n
    9
    """
    option(design,("replicated","unreplicated"),"design")
    requested = check_permutations(permutations)
    table,factors,levels,counts = _crossed(x,a,b,"two_way_anosim")
    if design=="replicated" and counts.min()<2 or design=="unreplicated" and np.any(counts!=1):
        raise PalaeoError("invalid_replication","Replication in each crossed cell must match design")
    n = len(table.samples)
    square_guard(n,4,"two-way ANOSIM distance ranks")
    if table.positions is not None and exchangeable is not True:
        raise PalaeoError("ordered_design","Confirm within-block exchangeability for ordered samples")
    rows = []
    for j in range(2):
        focal,block = factors[j],factors[1-j]
        members = [np.flatnonzero(block==g) for g in levels[1-j]]
        if design=="replicated":
            from scipy.stats import rankdata
            blocksizes = [len(m) for m in members]
            iu = [np.triu_indices(k,1) for k in blocksizes]
            ranks = [rankdata(table.values[np.ix_(m,m)][idx]) for m,idx in zip(members,iu)]
            mode,space,indices = allocation_schedule(focal.tolist(),requested,seed,members)

            def effect(idx):
                reassigned = np.empty_like(focal)
                reassigned[idx] = focal
                rs = []
                for m,pair,r in zip(members,iu,ranks):
                    grouping = reassigned[m]
                    mask = grouping[pair[0]]==grouping[pair[1]]
                    rs.append(2*(r[~mask].mean()-r[mask].mean())/len(r))
                return float(np.mean(rs))
        else:
            if len(levels[j])<3:
                rows.append((np.nan,np.nan,False,0,"too_few_levels"))
                continue
            mats = _unreplicated_rank_matrices(table.values,members,focal,levels[j])
            fixed_first = [np.array([i]) for i in members[0]] + members[1:]
            mode,space,indices = sample_schedule(n,requested,seed,fixed_first)
            where = np.empty(n,int)
            for ids,_ in mats:
                where[ids] = np.arange(len(ids))
            upper = np.triu_indices(len(levels[j]),1)

            def effect(idx):
                vectors = []
                for ids,r in mats:
                    perm = where[idx[ids]]
                    vectors.append(r[perm[upper[0]],perm[upper[1]]])
                return float(np.mean([u@v for u,v in combinations(vectors,2)]))
        obs = effect(np.arange(n))
        values = np.array([effect(idx) for idx in indices])
        rows.append((obs,tail(values,obs,mode,space,requested)[0],mode=="exact",len(indices),"ok"))
    if all(row[-1]!="ok" for row in rows):
        raise PalaeoError("too_few_levels","An unreplicated factor needs three levels to rank between-treatment distances")
    return Result("two_way_anosim", {"table":Table(dict(zip(("statistic","p_value","exact","permutations","status"),zip(*rows))),
                  index=("A","B"),index_name="factor"),"design":design,"cell_counts":counts,
                  "levels_a":levels[0],"levels_b":levels[1],"n":n},headline=("table","design"))
