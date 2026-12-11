# Offline multivariate comparisons. Run from the repository root.
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_multivariate_oracles.R"
cases <- list()
add <- function(op,id,args,fields,note) {
    checks <- lapply(names(fields),function(name) {
        value <- fields[[name]]
        if (is.matrix(value)) value <- rows(value)
        expect(paste0("r.",name),value,rtol=2e-10,atol=1e-12,reason=note)
    })
    cases[[length(cases)+1]] <<- case(id,list(list(id="r",op=op,args=args)),checks,operation=op)
}
A <- matrix(c(1.1,0.3, 2.2,0.4, 1.7,2.1, 0.4,1.1, 2.1,0.9, 0.1,0.8), byrow=TRUE,ncol=2)
B <- matrix(c(2.7,1.6, 4.1,2.4, 2.8,4.5, 3.9,1.1, 4.3,1.8, 2.6,.5),byrow=TRUE,ncol=2)
C <- matrix(c(-1.2,2.3, .6,2.8, 1,3.7, -.7,1.5, -.1,3.1, .8,1.8),byrow=TRUE,ncol=2)
x <- rbind(A,B,C)
g <- factor(rep(letters[1:3],each=6))
fits <- manova(x ~ g)
wilks <- summary(fits,test="Wilks")$stats[1,]
pillai <- summary(fits,test="Pillai")$stats[1,]
add("manova","stats-manova",list(x=rows(x),groups=as.character(g)),
    list(wilks_lambda=unname(wilks[2]),rao_f=unname(wilks[3]),wilks_p=unname(wilks[6]),
         pillai_trace=unname(pillai[2]),pillai_f=unname(pillai[3]),pillai_p=unname(pillai[6])),
    "R stats::manova, both Wilks and Pillai.")
for (design in c("one_sample","two_sample","paired")) {
    args <- list(x=rows(A),design=design)
    if (design!="one_sample") args$y <- rows(B)
    if (design=="two_sample") {
        d <- colMeans(A)-colMeans(B)
        S <- ((nrow(A)-1)*cov(A)+(nrow(B)-1)*cov(B))/(nrow(A)+nrow(B)-2)
        T2 <- sum(d*solve(S,d))/(1/nrow(A)+1/nrow(B))
        df <- nrow(A)+nrow(B)-2
    } else {
        Y <- if (design=="paired") A-B else A
        d <- colMeans(Y)
        T2 <- nrow(Y)*sum(d*solve(cov(Y),d))
        df <- nrow(Y)-1
    }
    p <- ncol(A)
    f <- T2*(df-p+1)/(df*p)
    add("hotelling",paste0("sample-covariance-solve-",design),args,
        list(statistic=T2,f=f,p_value=pf(f,p,df-p+1,lower.tail=FALSE)),
        "Ordinary R cov and solve, checked against the F survival function.")
}
covs <- lapply(split(as.data.frame(x),g),cov)
df <- rep(5,3); nu <- sum(df); k <- length(df); p <- ncol(x)
M <- nu*log(det(Reduce("+",Map(`*`,covs,df))/nu)) - sum(df*sapply(covs,function(z)log(det(z))))
corr <- 1-((2*p^2+3*p-1)/(6*(p+1)*(k-1)))*(sum(1/df)-1/nu)
add("box_m","box-log-determinants",list(x=rows(x),groups=as.character(g)),
    list(statistic=M,chi_square=M*corr,p_value=pchisq(M*corr,(k-1)*p*(p+1)/2,lower.tail=FALSE)),
    "Per-group sample covariance determinants, residual-weighted pooling and chi-square tail.")
Z <- scale(x,scale=FALSE)
P <- Z %*% solve(crossprod(Z)/nrow(Z), t(Z))
skew <- mean(P^3)
kurt <- mean(diag(P)^2)
add("mv_normality","mardia-whole-crossproduct",list(x=rows(x)),
    list(skewness=skew,kurtosis=kurt,skewness_p=pchisq(nrow(x)*skew/6,4,lower.tail=FALSE)),
    "Direct full Mahalanobis quadratic-product matrix from base R solve.")
gph <- igraph::make_graph(c(1,2,1,3,2,3,2,4,3,5,4,5,5,6),directed=FALSE)
adj <- as.matrix(igraph::as_adjacency_matrix(gph,sparse=FALSE))
add("network_stats","igraph-unweighted",list(adjacency=rows(adj)),
    list(node_count=igraph::vcount(gph),edge_count=igraph::ecount(gph),density=igraph::edge_density(gph),
         diameter=igraph::diameter(gph),radius=igraph::radius(gph),characteristic_path_length=igraph::mean_distance(gph),
         mean_degree=mean(igraph::degree(gph)),"nodes.clustering"=vec(igraph::transitivity(gph,type="local",isolates="zero"))),
    "igraph undirected distances, eccentricity and transitivity; degree-one local clustering is zero.")
a <- factor(rep(letters[1:2],each=6))
b <- factor(rep(rep(c("m","n"),each=3),2))
Y <- x[1:12,]
D <- as.matrix(dist(Y))
balanced <- vegan::adonis2(as.dist(D) ~ a*b, by="terms", permutations=0)
add("two_way_permanova","balanced-vegan-adonis2",
    list(x=rows(D),a=as.character(a),b=as.character(b),permutations=9,seed=203),
    list("table.ss"=vec(balanced$SumOfSqs[1:3]),"table.statistic"=vec(balanced$F[1:3])),
    "vegan::adonis2 sequential sums coincide with the default marginal sums on this balanced design.")
for (ss in c("marginal","sequential")) {
    keep <- c(1:4,6:12)
    a0 <- a[keep]; b0 <- b[keep]; y0 <- Y[keep,]
    z <- function(ff)sum(residuals(lm(ff))^2)
    s0 <- z(y0~1); sa <- z(y0~a0); sb <- z(y0~b0)
    direct <- z(y0~a0+b0); full <- z(y0~a0*b0)
    term <- c(if(ss=="marginal") sb-direct else s0-sa,sa-direct,direct-full)
    add("two_way_permanova",paste0("unbalanced-coordinate-lm-",ss),
        list(x=rows(D[keep,keep]),a=as.character(a0),b=as.character(b0),ss=ss,permutations=9,seed=1024),
        list("table.ss"=vec(term),"table.statistic"=vec(term/(full/(length(keep)-4))),residual_ss=full),
        "Nested R multivariate lm residual traces on a genuinely unequal design.")
}
# vegan's one-way ANOSIM computed separately within each level of the nuisance factor.
cross.R <- function(focal,other) {
    mean(sapply(levels(other),function(gr) {
        ix <- which(other==gr)
        fit <- vegan::anosim(as.dist(D[ix,ix]),focal[ix],permutations=0)
        unname(fit$statistic)
    }))
}
add("two_way_anosim","vegan-within-block-ranks",list(x=rows(D),a=as.character(a),b=as.character(b),permutations=9,seed=6),
    list("table.statistic"=vec(c(cross.R(a,b),cross.R(b,a)))),"Average of independent vegan::anosim R values within each block.")
vals <- matrix(c(0,1,4,10,12,17,13,22,30),byrow=TRUE,nrow=3)
concord <- function(Y) {
    ds <- t(apply(Y,1,function(x)as.numeric(dist(x))))
    r <- cor(t(ds),method="spearman")
    mean(r[lower.tri(r)])
}
add("two_way_anosim","unreplicated-dist-rank-concordance",
    list(x=rows(as.matrix(dist(as.numeric(t(vals))))),a=rep(1:3,each=3),b=rep(1:3,3),design="unreplicated"),
    list("table.statistic"=vec(c(concord(t(vals)),concord(vals)))),"Pairwise Spearman correlation of matched treatment distances across blocks.")
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("box_m", "hotelling", "mv_normality", "two_way_anosim")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/multivariate/cycle2_models.r.json",cases,c("stats","vegan","igraph","jsonlite"),generator,
             "Numerical comparisons against R manova, vegan ANOSIM, igraph and base R.")
