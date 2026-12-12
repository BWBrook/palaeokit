"""Closed-form Cycle 2 cases for ordination, tree reading and comparative methods."""

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(name, op, **args):
    return {"id": name, "op": op, "args": args}


def checked(path, value, exact=False):
    return {"path": "z."+path, "value": value, **({"compare": "exact"} if exact else {
        "rtol": 1e-12, "atol": 1e-13, "reason": "closed-form arithmetic in double precision"})}


def newick(name):
    path = Path("tests/fixtures/phylogenetics") / (name + ".nwk")
    return step("t", "read_newick", source={"$file": str(path), "sha256": hashlib.sha256((ROOT/path).read_bytes()).hexdigest()})


def case(name, steps, expect):
    return {"id": name, "steps": steps, "expect": expect}


def write(domain, op, kind, derivation, cases):
    data = {"class": kind, "operation": op, "source": {"derivation": derivation,
            "generator": "scripts/reference_ordination_phylo.py"}, "cases": cases}
    (ROOT/"oracles"/domain/(op+".cycle2."+kind+".json")).write_text(json.dumps(data, indent=1, allow_nan=False)+"\n")


def main():
    phy, ordn = "phylogenetics", "ordination"
    traits = step("m", "measurements", x={"x": [0, 1, 2, 3], "y": [0, 2, 1, 5]}, samples=list("ABCD"))
    base = newick("four")
    write(phy, "read_newick", "exact", "The fixture spells out the root and both daughter clades. Canonical tips A-D have IDs 0-3 and internal clades 4-6.",
          [case("read-labelled-daughters", [{**base, "id": "z"}], [
              checked("edges", [[4,5,1],[5,0,1],[5,1,1],[4,6,1],[6,2,1],[6,3,1]],True),
              checked("node_labels", [[4,"root"],[5,"ab"],[6,"cd"]],True), checked("rooted",True,True)])])
    cases = []
    for unit in (False, True):
        t = newick("unit" if unit else "four")
        cases.append(case(f"pic-three-nodes-{unit}", [t, traits, step("z", "pic", tree="@t", traits="@m", unit_lengths=unit)],
                          [checked("contrasts.x", [-2/math.sqrt(3),-1/math.sqrt(2),-1/math.sqrt(2)]),
                           checked("contrasts.y", [-2/math.sqrt(3),-2/math.sqrt(2),-4/math.sqrt(2)])]))
    write(phy, "pic", "exact", "Arithmetic daughter means are (0.5,1) and (2.5,3). Each daughter's corrected branch variance is 1+1/2. Within-pair contrast variances equal 2.", cases)
    cases = []
    for unit in (False, True):
        for lam in (0, 1, "ml"):
            cases.append(case(f"star-ols-{lam}-{unit}", [newick("star"), traits,
                         step("z","pgls",tree="@t",traits="@m", lambda_=lam, unit_lengths=unit)],
                         [checked("slope",7/5),checked("intercept",-1/10),checked("se_slope",math.sqrt(0.42)),
                          checked("se_intercept",math.sqrt(1.47)),checked("lambda_estimates.residual",None,True)]))
    write(phy, "pgls", "exact", "Star covariance is identity for every lambda. Centered SSx=5, SPxy=7, SSE=4.2 and n-2=2, yielding the printed OLS slope, intercept, standard errors and a flat profile.", cases)
    cases = []
    for unit in (False, True):
        cases.append(case(f"star-rma-{unit}",[newick("star"),traits,step("z","phylo_rma",tree="@t",traits="@m",unit_lengths=unit)],
                          [checked("slope",math.sqrt(14/5)),checked("intercept",2-1.5*math.sqrt(14/5))]))
    write(phy, "phylo_rma", "exact", "Star covariance is identity. The centered sums of squares of x and y are 5 and 14 and their cross-product is positive.",cases)
    D = [[0,5,9,9,8],[5,0,10,10,9],[9,10,0,8,7],[9,10,8,0,3],[8,9,7,3,0]]
    write(ordn,"neighbor_joining","exact","Additive path distances of the labelled tree with cherries A:2,B:3 and D:2,E:1. Their internal edges to C's parent have lengths 3 and 2, and C's pendant length is 4.",
          [case("five-tip-additive", [step("d","as_distance",x=D,samples=list("ABCDE")),step("z","neighbor_joining",x="@d")],
                [checked("edges",[[5,0,2],[5,1,3],[5,6,3],[6,2,4],[6,7,2],[7,3,2],[7,4,1]],True),checked("rooted",False,True)])])
    values = [0,1,2,10,11,12]
    D = [[abs(x-y) for x in values] for y in values]
    write(ordn,"kmedoids","exact","Each disjoint triple has a unique sample median one unit from both neighbors. For sample at 1, a=1 and b=10.",
          [case("two-median-partition",[step("d","as_distance",x=D,samples=list("ABCDEF")),step("z","kmedoids",x="@d",k=2)],
                [checked("medoids",["B","E"],True),checked("objective",4),checked("silhouette.width.1",.9)])])
    write(ordn,"dca","exact","For reciprocal profiles (3/4,1/4) and (1/4,3/4), any centered species vector gives centered site scores exactly half as large, so their weighted variance ratio is 1/4, including after nonlinear rescaling.",
          [case(f"reciprocal-profile-{stretch}",[step("a","counts",x=[[3,1],[1,3]]),step("z","dca",x="@a",dimensions=1,rescale=stretch)],
                [checked("eigenvalues",[.25])]) for stretch in (False,True)])
    d = step("d","as_distance",x=[[0,1,3],[1,0,1],[3,1,0]])
    write(ordn,"pcoa","exact","For distances (1,3,1), double-centering has eigenvalues 9/2, 0, -5/6. Lingoes adds 5/6 to centered eigenvalues and Cailliez makes adjacent distances 2 and endpoint distance 4.",
          [case("pcoa-add-"+c,[d,step("z","pcoa",x="@d",dimensions=1,correction=c)],
                [checked("additive_constant",add),checked("eigenvalues.0",eigen)]) for c,add,eigen in
           (("lingoes",5/6,16/3),("cailliez",1,8))])
    a = step("m","measurements",x=[[0],[1],[10],[11]])
    write(ordn,"kmeans","exact","With the fixed two-pair partition, within distances are 1 and opposite cluster means are 10.5 or 9.5.",
          [case("fixed-partition-widths",[a,step("z","kmeans",x="@m",k=2,init=[[0],[10]],silhouette=True)],
                [checked("silhouette.width",[19/21,17/19,17/19,19/21])])])
    values=[0,10,1,11]
    d=step("d","as_distance",x=[[abs(x-y) for y in values] for x in values])
    heights={"single":[9,1,1],"average":[9,5.5,22/3],"complete":[9,10,11],
             "ward":[9,11/math.sqrt(3),22/math.sqrt(6)]}
    write(ordn,"hclust","exact","Only adjacent intervals can merge. The first is (10,1). Recompute min, max, mean pair distance or sqrt(2ab/(a+b))*centroid distance after each adjacent merge.",
          [case("adjacent-"+m,[d,step("z","hclust",x="@d",method=m,constrained=True,k=2)],
                [checked("heights",v)]) for m,v in heights.items()])
    a=step("a","counts",x=[[3,1],[1,3]])
    write(ordn,"ca","exact","Symmetric two-by-two table has equal row and column masses and one dimension: each point contributes half of the axis and the axis explains all its inertia.",
          [case("one-axis-contributions",[a,step("z","ca",x="@a",dimensions=1)],
                [checked(k+".CA1",v) for k,v in (("row_ctr",[.5,.5]),("column_ctr",[.5,.5]),("row_cor",[1,1]),("column_cor",[1,1]))])])
    p = step("m","measurements",x={"x":[1,-1,0,0,0,0],"y":[1,0,-1,0,0,0]})
    write(ordn,"pca","exact","For two variables with r=1/2 the correlation determinant is 3/4. Bartlett multiplier is 5-9/6. Partial and ordinary correlations have equal magnitude, giving KMO=1/2.",
          [case("two-variable-kmo-and-sphericity",[p,step("z","pca",x="@m",matrix="correlation")],
                [checked("kmo",.5),checked("sphericity.df",1),checked("sphericity.statistic",-3.5*math.log(.75))])])
    m=step("m","measurements",x=[[d] for d in [0,1,2,4,5,6]],variables=["a"])
    q=step("q","measurements",x=[[3]],variables=["a"])
    write(ordn,"lda","exact","At the midpoint of two means with common covariance the group densities agree, leaving the prior probabilities as the posterior.",
          [case("out-of-sample-custom-priors",[m,q,step("z","lda",x="@m",groups=list("aaabbb"),
                priors={"a":.2,"b":.8},predict="@q")],[checked("new_predictions.posterior:b",[.8])])])
    for domain, op, steps, code in [
        (phy,"read_newick",[step("z","read_newick",source=4)],"invalid_newick"),
        (phy,"pic",[newick("star"),traits,step("z","pic",tree="@t",traits="@m")],"nonbinary_tree"),
        (phy,"pgls",[newick("unit"),traits,step("z","pgls",tree="@t",traits="@m")],"missing_branch_lengths"),
        (phy,"phylo_rma",[base,step("m","measurements",x=[[2,1]]*4,samples=list("ABCF")),
           step("z","phylo_rma",tree="@t",traits="@m")],"tip_mismatch"),
        (ordn,"kmedoids",[d,step("z","kmedoids",x="@d",k=0)],"invalid_option"),
        (ordn,"neighbor_joining",[a,step("z","neighbor_joining",x="@a")],"wrong_kind"),
        (ordn,"dca",[step("a","counts",x=[[0,0],[1,2],[3,4]]),step("z","dca",x="@a",dimensions=1)],"empty_samples"),
    ]:
        write(domain,op,"edge","Adversarial input and the expected scientific refusal.",
              [{"id":op+"-"+code,"steps":steps,"raises":code}])
if __name__ == "__main__":
    main()
