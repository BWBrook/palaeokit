"""Hand calculations, in univariate space and exhaustive permutations. No palaeokit imports."""
import itertools
import json
import math
import statistics
from pathlib import Path


folder=Path(__file__).resolve().parent
cases,edges=[],[]


def add(op,ident,args,fields,why):
    cases.append({"id":ident,"operation":op,"steps":[{"id":"r","op":op,"args":args}],"derivation":why,
                  "expect":[{"path":"r."+name,"value":value,"rtol":3e-11,"atol":2e-12,
                             "reason":"finite enumeration and floating-point sums"} for name,value in fields.items()]})


def refusal(op,ident,args,code):
    edges.append({"id":ident,"operation":op,"steps":[{"id":"r","op":op,"args":args}],"raises":code})


def D(v):
    return [[abs(a-b) for b in v] for a in v]


def ranks(v):
    ordered=sorted(v)
    return [(ordered.index(x)+1+(len(v)-ordered[::-1].index(x)))/2 for x in v]


def rho(x,y):
    return statistics.correlation(x,y)


for design in ["one_sample","paired","two_sample"]:
    if design=="two_sample":
        args={"x":[[0],[1],[2]],"y":[[2],[3],[4]]}
        t2,p=6,.2
    else:
        args={"x":[[1],[2],[3]]}
        if design=="paired":
            args.update(x=[[2],[5],[10]], y=[[1],[3],[7]])
        t2,p=12,.25
    args.update(design=design,permutations=99)
    add("hotelling","univariate-"+design,args,{"statistic":t2,"f":t2,"permutation_p":p},
        "One response gives t squared. Both global sign orientations of (1,2,3) attain its extreme; four of twenty equal-size allocations attain the independent contrast.")
add("manova","two-group-univariate-manova",{"x":[[x] for x in [0,1,2,2,3,4]],"groups":[0]*3+[1]*3},
    {"wilks_lambda":.4,"rao_f":6,"pillai_trace":.6,"pillai_f":6,"pairwise.t_squared":[6],
     "pairwise.mahalanobis_squared":[4]},"Group means differ by two. Pooled variance is one; model and residual SS are six and four.")
add("box_m","equal-covariances",{"x":[[x] for x in [0,1,2,2,3,4]],"groups":[0]*3+[1]*3},
    {"statistic":0,"p_value":1},"Both groups have sample variance exactly one.")
add("mv_normality","symmetric-square-cloud",{"x":[[-1,-1],[-1,1],[1,-1],[1,1]]*2},
    {"skewness":0,"kurtosis":4,"kurtosis_z":-math.sqrt(2)},"The whitened points equal the four original square corners; odd products cancel, and all Mahalanobis squared distances are two.")
adj=[[0,1,1,0],[1,0,1,0],[1,1,0,1],[0,0,1,0]]
add("network_stats","triangle-pendant-graph",{"adjacency":adj},{"node_count":4,"edge_count":4,"density":2/3,
    "mean_degree":2,"radius":1,"diameter":2,"characteristic_path_length":4/3,"nodes.clustering":[1,1,1/3,0]},
    "Four edges and two unordered distances of two; the degree-three node has one edge among its three neighbours.")
A=[0]*4+[1]*4
B=[0,0,1,1]*2
v=[0,2,1,3,1,3,4,6]
blocks=[[0,2,4,6],[1,3,5,7]]
def fitted(data,model):
    m=statistics.mean(data)
    ga={g:statistics.mean(x for x,a in zip(data,A) if a==g) for g in set(A)}
    gb={g:statistics.mean(x for x,b in zip(data,B) if b==g) for g in set(B)}
    return {"1":[m]*len(data),"A":[ga[a] for a in A],"B":[gb[b] for b in B],
            "add":[ga[a]+gb[b]-m for a,b in zip(A,B)],
            "full":[statistics.mean(x for x,y,z in zip(data,A,B) if y==a and z==b) for a,b in zip(A,B)]}[model]
def sse(data,m):
    return sum((z-f)**2 for z,f in zip(data,fitted(data,m)))
def ratio(data,r,f):
    ab=sse(data,r)-sse(data,f)
    err=sse(data,"full")
    return ab/err*4 if err else math.inf if ab>0 else 0
for ss in [None,"marginal","sequential"]:
    args={"x":D(v),"a":A,"b":B,"strata":[0,1]*4,"permutations":999}
    if ss: args["ss"]=ss
    terms=[("1","A") if ss=="sequential" else ("B","add"),("A","add"),("add","full")]
    fs,ps=[],[]
    for r,f in terms:
        yhat=fitted(v,r)
        resid=[z-x for z,x in zip(v,yhat)]
        obs=ratio(v,r,f)
        extreme=0
        for p,q in itertools.product(itertools.permutations(blocks[0]),itertools.permutations(blocks[1])):
            index=[k for pair in zip(p,q) for k in pair]
            draw=[yhat[i]+resid[j] for i,j in enumerate(index)]
            extreme+=ratio(draw,r,f)>=obs-1e-9
        fs.append(obs);ps.append(extreme/576)
    add("two_way_permanova","blocked-univariate-factorial-"+str(ss),args,{"table.statistic":fs,"table.p_value":ps},
        "On a balanced one-response grid use elementary row, column and cell means. Enumerate 4!² reduced-model residual orders for each term.")
def within(dist,assign):
    pairs=list(itertools.combinations(range(len(assign)),2))
    rank=ranks([dist[i][j] for i,j in pairs])
    inside=[r for r,(i,j) in zip(rank,pairs) if assign[i]==assign[j]]
    outside=[r for r,(i,j) in zip(rank,pairs) if assign[i]!=assign[j]]
    return (statistics.mean(outside)-statistics.mean(inside))*2/len(rank)
def complete_anosim(data,a,b,rep):
    distance=D(data);stats=[];pvalues=[]
    for focal,block in [(a,b),(b,a)]:
        members=[[i for i,g in enumerate(block) if g==v] for v in sorted(set(block))]
        km=len(members)
        groups=[[focal[i] for i in idx] for idx in members]
        distances=[[[distance[i][j] for j in idx] for i in idx] for idx in members]
        if rep:
            def f(labels): return statistics.mean(within(d,lab) for d,lab in zip(distances,labels))
            obs=f(groups)
            null=[f(combo) for combo in itertools.product(*(sorted(set(itertools.permutations(g))) for g in groups))]
        else:
            def f(labels):
                ranks_by_block=[]
                for d,lab in zip(distances,labels):
                    indices=sorted(range(len(lab)),key=lambda i:lab[i])
                    ranks_by_block.append(ranks([d[i][j] for i,j in itertools.combinations(indices,2)]))
                return statistics.mean(rho(u,v) for u,v in itertools.combinations(ranks_by_block,2))
            obs=f(groups)
            null=[f([groups[0],*g]) for g in itertools.product(*(list(itertools.permutations(g)) for g in groups[1:]))]
        stats.append(obs);pvalues.append(sum(v>=obs-1e-9 for v in null)/len(null))
    return stats,pvalues
for design,vals,a,b in [("replicated",[0,1,3,5,9,11,12,15],A,B),
                       ("unreplicated",[0,1,4,10,12,17,13,22,30],[0]*3+[1]*3+[2]*3,[0,1,2]*3)]:
    stats,probs=complete_anosim(vals,a,b,design=="replicated")
    add("two_way_anosim","all-crossed-rank-permutations-"+design,{"x":D(vals),"a":a,"b":b,"design":design},
        {"table.statistic":stats,"table.p_value":probs},"Direct mean within-block rank separation, or mean pairwise rank agreement between blocks, with full blockwise relabelling.")
vals=[0,2,3,7,8,13,15,18,23]
groups=[0]*3+[1]*3+[2]*3
def anova(values,ids):
    parts=[[z for z,g in zip(values,ids) if g==i] for i in sorted(set(ids))]
    grand=statistics.mean(values)
    between=sum(len(v)*(statistics.mean(v)-grand)**2 for v in parts)
    within=sum(sum((z-statistics.mean(v))**2 for z in v) for v in parts)
    return between*(len(values)-len(parts))/(within*(len(parts)-1)) if within else math.inf if between else 0
for op,centre in [("permanova",None),("anosim",None),("permdisp","centroid"),("permdisp","median")]:
    ftest=[];ptest=[]
    for i,j in itertools.combinations(range(3),2):
        rows=[z for z,g in zip(vals,groups) if g in (i,j)]
        labs=[0]*3+[1]*3
        if op=="permdisp":
            center=statistics.mean if centre=="centroid" else statistics.median
            z=[abs(x-center(rows[3*g:3*g+3])) for x,g in zip(rows,labs)]
            obs=anova(z,labs)
            err=[x-statistics.mean(z[3*g:3*g+3]) for x,g in zip(z,labs)]
            null=[anova(perm,labs) for k,perm in enumerate(itertools.permutations(err)) if k>0]
            p=(1+sum(v>=obs-1e-8 for v in null))/720
        else:
            statistic=lambda g: anova(rows,g) if op=="permanova" else within(D(rows),g)
            obs=statistic(labs)
            null=[statistic(g) for g in sorted(set(itertools.permutations(labs)))]
            p=sum(v>=obs-1e-8 for v in null)/len(null)
        ftest.append(obs);ptest.append(p)
    args={"x":D(vals),"groups":groups,"pairwise":True,"permutations":999,"seed":52}
    if centre: args["centre"]=centre
    ordered=sorted(range(3),key=lambda i:ptest[i])
    holm=[None]*3
    highest=0
    for k,idx in enumerate(ordered):
        highest=max(highest,min(1,(3-k)*ptest[idx]))
        holm[idx]=highest
    add(op,"all-pair-posthoc-"+op+(centre or ""),args,{"pairwise.statistic":ftest,"pairwise.p_value":ptest,"pairwise.p_holm":holm},
        "One-dimensional centre distances, rank comparisons or univariate variance ratios, with exact allocations and Holm adjustment.")
x,y=D([0,1,3,4]),D([0,3,1,4])
for method in ["pearson","spearman"]:
    ij=list(itertools.combinations(range(4),2))
    data=[y[i][j] for i,j in ij]
    tr=ranks if method=="spearman" else list
    a=tr(data)
    null=[rho(a,tr([x[order[i]][order[j]] for i,j in ij])) for order in itertools.permutations(range(4))]
    add("mantel","absolute-two-tail-"+method,{"x":x,"y":y,"method":method,"alternative":"two_sided"},
        {"statistic":null[0],"p_value":sum(abs(v)>=abs(null[0])-1e-10 for v in null)/24},"Enumerate 4! row-and-column reorderings; count absolute correlations.")
samples=[[3,4],[6,8],[4,3],[8,6]]
for m in ["euclidean","cosine","chord"]:
    if m=="euclidean":
        distances=[math.dist(a,b) for a,b in itertools.product(samples[:2],samples[2:])]
        parts=[[abs(a[0]-b[0])**2/d,abs(a[1]-b[1])**2/d] for (a,b),d in zip(itertools.product(samples[:2],samples[2:]),distances)]
        expected=statistics.mean(distances)
        average=sorted((statistics.mean(z) for z in zip(*parts)),reverse=True)
    elif m=="cosine":
        expected=1-24/25;average=[expected/2]*2
    else:
        expected=math.sqrt(2)/5;average=[expected/2]*2
    cases.append({"id":"metric-additivity-"+m,"operation":"simper","steps":[{"id":"x","op":"counts","args":{"x":samples}},{"id":"r","op":"simper","args":{"x":"@x","groups":["a"]*2+["b"]*2,"method":m}}],
                  "expect":[{"path":"r.overall.a|b","value":expected,"rtol":1e-12,"atol":1e-12,"reason":"3-4-5 unit vectors"},
                            {"path":"r.contributions.a|b.average","value":average,"rtol":1e-12,"atol":1e-12,"reason":"squared coordinate contributions sum to the chosen pair distance"}]})
refusal("hotelling","singular-hotelling",{"x":[[1,2],[2,4],[3,6],[4,8]]},"singular_covariance")
refusal("manova","undeclared-response-dependency",{"x":[[i,2*i] for i in range(8)],"groups":[0]*4+[1]*4},"constraints_required")
refusal("box_m","too-few-per-group",{"x":[[0,1],[1,0],[2,1],[1,2]],"groups":[0,0,1,1]},"insufficient_samples")
refusal("mv_normality","doornik-small-sample",{"x":[[i] for i in range(7)]},"insufficient_samples")
refusal("network_stats","nonbinary-adjacency",{"adjacency":[[0,2],[2,0]]},"invalid_adjacency")
refusal("two_way_permanova","empty-factorial-cell",{"x":D(v),"a":A,"b":[0,0,0,0,0,0,1,1]},"empty_cells")
refusal("two_way_permanova","unbalanced-type-required",{"x":D(v[:-1]),"a":A[:-1],"b":B[:-1]},"ss_required")
refusal("two_way_anosim","wrong-level-of-replication",{"x":D(v),"a":A,"b":B,"design":"unreplicated"},"invalid_replication")
for kind,cs in [("exact",cases),("edge",edges)]:
    (folder/f"cycle2_models.{kind}.json").write_text(json.dumps({"class":kind,"source":{"generator":"oracles/multivariate/cycle2_models.py","kind":"closed forms, complete small-sample permutations and graph truth tables"},"cases":cs},indent=1,allow_nan=False)+"\n")
