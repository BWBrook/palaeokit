# Independent R computations for the Cycle 2 ordination and phylogeny extension.
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_ordination_phylo_oracles.R"
emit <- function(domain, op, cases, note, packages=character()) {
    write_oracle(file.path("oracles",domain,paste0(op,".cycle2.r.json")), cases,
                 unique(c("jsonlite","stats",if (domain=="phylogenetics") "tools",packages)), generator, note=note, operation=op, shared=op %in% c("pgls","pic","phylo_rma","neighbor_joining","kmedoids"))
}
ref_tree <- function(name) {
    path <- file.path("tests/fixtures/phylogenetics", paste0(name,".nwk"))
    step("t","read_newick",source=list("$file"=path, sha256=unname(tools::sha256sum(path))))
}
measurement <- function(id, x) step(id, "measurements", x=rows(x),samples=I(rownames(x)),variables=I(colnames(x)))
exp_matrix <- function(field, m) expect(paste0("z.",field), rows(m), 1e-9, 1e-10,
                                        "Independent axes from QR/SVD, up to sign", "column_sign")

# The block entries below are shared depths on six.nwk, specified independently of parsing.
V <- diag(c(4,5,3,2,4,5))
V[1,2] <- V[2,1] <- 3
V[1:2,3] <- V[3,1:2] <- 2
V[4,5:6] <- V[5:6,4] <- 1
V[5,6] <- V[6,5] <- 3
X <- c(1,4,2,7,3,8)
Y <- c(2,2,5,1,3,9)
M <- cbind(x=X,y=Y)
rownames(M) <- LETTERS[1:6]
base <- list(ref_tree("six"), measurement("m",M[c(6,3,1,2,5,4),]))
n <- length(X)
profile <- function(lambda) {
    C <- lambda*V + (1-lambda)*diag(diag(V))
    R <- chol(C)
    A <- forwardsolve(t(R), cbind(1,X))
    y <- forwardsolve(t(R),Y)
    Q <- qr(A)
    b <- qr.coef(Q,y)
    rss <- sum(qr.resid(Q,y)^2)
    ll <- function(ss, k=1) -.5*(n*k*(log(2*pi)+1) + n*log(ss) + 2*k*sum(log(diag(R))))
    nw <- forwardsolve(t(R),M)
    centered <- qr.resid(qr(A[,1,drop=FALSE]),nw)
    SS <- crossprod(centered)/n
    likelihood <- c(x=ll(SS[1,1]), y=ll(SS[2,2]), joint=ll(det(SS),2), residual=ll(rss/n))
    list(loglik=likelihood, coef=b, se=sqrt(diag(chol2inv(qr.R(Q)))*rss/(n-2)), SS=SS)
}
lambdas <- seq(0,1,by=.05)
grid <- t(vapply(lambdas,function(l)profile(l)$loglik,numeric(4)))
boundary_fit <- function(axis) {
    candidate <- optimize(function(l)profile(l)$loglik[[axis]],c(0,1),maximum=TRUE,tol=1e-12)$maximum
    set <- c(0,1,candidate)
    set[which.max(vapply(set,function(l)profile(l)$loglik[[axis]],0.0))]
}
best <- vapply(colnames(grid),boundary_fit,0.0)
cases <- list()
for (u in c(FALSE,TRUE)) for (lambda in list(0L,1L,"ml")) {
    lam <- if(identical(lambda,"ml")) best["residual"] else lambda
    fit <- profile(lam)
    tests <- c(list(expect("z.intercept", unname(fit$coef[1]),1e-8,1e-9,"QR on the Cholesky-whitened design and endpoint-inclusive ML"),
                    expect("z.slope",unname(fit$coef[2]),1e-8,1e-9,"Independent QR regression"),
                    expect("z.se_intercept",unname(fit$se[1]),1e-8,1e-9,"MSE times inverse of whitened design cross-product"),
                    expect("z.se_slope",unname(fit$se[2]),1e-8,1e-9,"MSE times inverse of whitened design cross-product")),
               lapply(colnames(grid),function(axis) expect(paste0("z.profiles.",axis),vec(grid[,axis]),1e-11,1e-12,
                                                          "Full matrix-normal determinant and Cholesky likelihood")))
    tests <- c(tests,lapply(names(best),function(axis) expect(paste0("z.lambda_estimates.",axis),unname(best[axis]),
                                                             1e-6,1e-7,"Independent optimizers on a smooth likelihood, bounded by double-precision curvature")))
    cases[[length(cases)+1]] <- case(paste("six-tip",lambda,u,sep="-"),c(base,list(step("z","pgls",tree="@t",traits="@m",lambda_=lambda,unit_lengths=u))),tests)
}
emit("phylogenetics","pgls",cases,"Cholesky-whitened GLS and matrix-normal ML against independently specified non-ultrametric shared-path covariance. R, stats and tools are bundled together.")
means <- colSums(solve(V,M))/sum(solve(V))
ss <- profile(1)$SS
slope <- sign(ss[1,2]) * sqrt(ss[2,2]/ss[1,1])
emit("phylogenetics","phylo_rma",lapply(c(FALSE,TRUE), function(u)
    case(paste("brownian-rma",u),c(base,list(step("z","phylo_rma",tree="@t",traits="@m",unit_lengths=u))),
         list(expect("z.slope",slope),expect("z.intercept",unname(means[2]-slope*means[1]))))),
    "Weighted sums of squares and independent Cholesky whitening.")
# Rows encode differences of the GLS ancestral estimates of the two daughter clades.
node_sets <- list(list(1:3,4:6),list(1:2,3),list(1,2),list(4,5:6),list(5,6))
contrast <- function(pair) {
    a <- rep(0,n)
    for(j in 1:2) {
        ind <- pair[[j]]
        precision <- solve(V[ind,ind,drop=FALSE])
        a[ind] <- c(1,-1)[j]*rowSums(precision)/sum(precision)
    }
    drop(crossprod(a,M))/sqrt(drop(crossprod(a,V %*% a)))
}
expected <- t(vapply(node_sets,contrast,numeric(2)))
emit("phylogenetics","pic",lapply(c(FALSE,TRUE),function(u)
    case(paste("six-tip-gls-contrasts",u),c(base,list(step("z","pic",tree="@t",traits="@m",unit_lengths=u))),
    list(expect("z.contrasts",rows(expected),1e-12,1e-13,"Contrasts of daughter GLS estimates scaled by their joint variance")))),
    "Each daughter mean uses its marginal Brownian precision block; the full covariance gives the variance of their difference.")

# A different additive tree from the five-tip exact witness. Derive all pair distances from split indicators.
tips <- LETTERS[1:6]
splits <- cbind(diag(6), c(1,1,0,0,0,0), c(0,0,0,0,1,1), c(1,1,1,0,0,0))
lengths <- c(1.1,1.4,.7,1.3,1.6,.8, .9,.6,2.2)
D <- as.matrix(dist(sweep(splits,2,lengths,"*"),method="manhattan"))
tree_edges <- matrix(c(6,0,1.1,6,1,1.4,6,7,.9,7,2,.7,7,8,2.2,8,3,1.3,8,9,.6,9,4,1.6,9,5,.8),ncol=3,byrow=TRUE)
emit("ordination","neighbor_joining",list(case("reconstruct-split-metric",list(step("d","as_distance",x=rows(D),samples=I(tips)),
     step("z","neighbor_joining",x="@d")),list(expect("z.edges",rows(tree_edges),1e-12,1e-13,
       "Additive tree path lengths built as a Manhattan sum of independent split indicators")))),"Base R additive tree metric on six observed tips.")
D <- as.matrix(dist(rbind(c(1,0),c(3,1),c(4,2),c(8,12),c(8,8),c(13,6),c(17,11))))
pairs <- combn(nrow(D),3)
objectives <- apply(pairs,2,function(cols) sum(apply(D[,cols,drop=FALSE],1,min)))
med <- pairs[,which.min(objectives)]
emit("ordination","kmedoids",list(case("three-medoids-by-complete-enumeration",list(step("d","as_distance",x=rows(D),samples=I(LETTERS[1:7])),
     step("z","kmedoids",x="@d",k=3L)),list(expect("z.objective",min(objectives)),
     expect("z.medoid_indices",vec(med-1L),0,0,"Exhaustive discrete minimization")))),
    "Enumerate every three-medoid subset of the seven labelled observations. This example's PAM objective reaches the global minimum.")

B <- matrix(c(11,2,0,0,1,4, 9,3,2,0,0,4, 7,4,6,2,0,1, 4,8,5,3,1,0, 2,4,9,5,2,1, 0,5,5,7,6,3,
              1,2,3,5,9,6, 1,0,2,1,7,9, 0,1,0,2,8,6, 2,0,0,4,3,7, 2,1,1,6,2,7, 4,0,3,7,3,2),ncol=6,byrow=TRUE)
rownames(B) <- paste0("site",seq_len(nrow(B)))
colnames(B) <- paste0("taxon",seq_len(ncol(B)))
community <- function(id,m) step(id,"counts",x=rows(m),samples=I(rownames(m)),taxa=I(colnames(m)))
cases <- lapply(c(FALSE,TRUE),function(active) {
    fit <- vegan::decorana(B,iresc=if(active)4 else 0)
    e <- fit$evals[1:2]
    expected <- lapply(c("sites","species"),function(display) {
        field <- if(display=="sites") "scores" else "species_scores"
        expect(paste0("z.",field),rows(vegan::scores(fit,display=display,choices=1:2)),0,4e-4,
               "vegan iterative eigen residual criterion 5e-6; absolute turnover-score tolerance allows accumulated nonlinear rescaling and bin assignments","column_sign")
    })
    case(paste0("vegan-decorana-stretch-",active),list(community("a",B),step("z","dca",x="@a",rescale=active)),
         c(expected,list(expect("z.eigenvalues",vec(e),0,1e-5,"vegan iterative eigenvector tolerance 5e-6"),
                         expect("z.gradient_lengths",vec(apply(vegan::scores(fit,display="sites",choices=1:2),2,function(v)diff(range(v)))),
                                0,4e-4,"turnover-site score precision"))))
})
emit("ordination","dca",cases,"vegan::decorana, two successive axes on a 12-site assemblage with and without four nonlinear rescaling cycles.",c("vegan"))

A <- cbind(mass=c(1,2,3,4,1.2,2.1,3.4,5.5,6,6.8), length=c(3,2,4,5,3.2,1,1.1,2,3.4,8),
           width=c(1,4,2,1,2,2.1,5,6,3,2))
rownames(A) <- paste0("r",seq_len(nrow(A)))
groups <- c("a","a","a","b","b","c","c","d","d","d")
S <- cbind(aux=seq_len(nrow(A))^2)
rownames(S) <- rownames(A)
cases <- list()
for (mode in c("within","between")) for (matrix in c("covariance","correlation")) for (constant in c("error","drop")) {
    means <- rowsum(A,groups)/as.numeric(table(groups))
    inputs <- if(mode=="between") means else A-means[groups,]
    fit <- prcomp(inputs, scale.=matrix=="correlation")
    center <- if(mode=="within") colMeans(A) else fit$center
    scores <- scale(A,center=center,scale=fit$scale) %*% fit$rotation
    corrs <- cor(S, scores)
    tests <- list(expect("z.eigenvalues",vec(fit$sdev^2),1e-11,1e-13,"prcomp SVD"),
                  exp_matrix("scores",scores),exp_matrix("supplementary_correlations",corrs))
    cases[[length(cases)+1]] <- case(paste(mode,matrix,constant,sep="-"),list(measurement("m",A),measurement("s",S),
            step("z","pca",x="@m",matrix=matrix,constant=constant,mode=mode,groups=I(groups),supplementary="@s")),tests)
}
emit("ordination","pca",cases,"Base R prcomp on group residuals or on group means, original-row predictions and independent supplementary Pearson correlations.")

E <- cbind(depth=seq_len(nrow(B)),temp=c(1,2,2,1,3,5,2,3,4,5,2,3))
rownames(E) <- rownames(B)
U <- B[c(1,5,8),,drop=FALSE]+1L
F <- E[c(1,5,8),,drop=FALSE]+0.5
rownames(U) <- rownames(F) <- paste0("q",1:3)
for (op in c("cca","rda")) {
    fit <- if(op=="cca") vegan::cca(B,E) else vegan::rda(B,E)
    response_step <- if(op=="cca") community else measurement
    expected <- list(exp_matrix("passive_scores",predict(fit,U,type="wa",scaling="species")),
                     exp_matrix("passive_lc_scores",predict(fit,F,type="lc",scaling="species")))
    emit("ordination",op,list(case(paste0("vegan-",op,"-passive"),list(response_step("a",B),
            measurement("e",E),response_step("u",U),measurement("f",F),
            step("z",op,x="@a",env="@e",passive="@u",passive_env="@f")),expected)),
         "vegan passive weighted-average and linear-combination projections of unseen responses and explanatory rows.",c("vegan"))
}
