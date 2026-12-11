# Offline numerical comparisons with base R. Run from the repository root.
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_geometry_oracles.R"
cases <- list()
add <- function(op, id, args, values, note, comparator="close") {
    expectations <- lapply(names(values), function(name) {
        val <- values[[name]]
        if (is.matrix(val)) val <- rows(val)
        expect(paste0("r.", name), val, rtol=2e-10, atol=2e-12,
               reason=note, compare=if (comparator=="close") NULL else comparator)
    })
    cases[[length(cases)+1L]] <<- case(id, list(list(id="r",op=op,args=args)), expectations, operation=op)
}
src <- matrix(c(0,0, 2,0, 2.5,1.25, 1,2.5, -0.2,1), byrow=TRUE, ncol=2)
dst <- src + matrix(c(0.2,0.1, 0.4,-0.1, -0.1,0.3, 0.6,0.2, 0,0.1), byrow=TRUE,ncol=2)
to.bookstein <- function(x) {
    z <- complex(real=x[,1],imaginary=x[,2])
    z <- (z-z[1]) / (z[2]-z[1])
    cbind(Re(z),Im(z))
}
out <- to.bookstein(dst)
add("bookstein","complex-division-baseline",list(x=list(rows(dst))),
    list("values.0"=out),"Complex ratio places each point in the baseline frame.")
lengths <- cbind(c(2.1,3.2,4.7,5.4,7.1,8.2),c(1.1,1.9,3.4,3.7,4.9,5.0),c(2.3,2.0,3.8,4.4,6,7.1))
for (m in c("burnaby_isometric","burnaby_allometric","elliott")) {
    dat <- if (m == "burnaby_isometric") lengths else log(lengths)
    if (m=="elliott") {
        logL <- dat[,1]
        slopes <- coef(lm(dat ~ logL))[2,]
        adjusted <- lengths * outer(mean(lengths[,1])/lengths[,1],slopes,`^`)
    } else {
        principal <- prcomp(dat)$rotation[,1]
        adjusted <- dat %*% (diag(ncol(dat))-tcrossprod(principal))
    }
    add("remove_size",paste0("prcomp-lm-",m),list(x=rows(lengths),method=m),
        list(values=adjusted),"R stats::prcomp or lm; sign of PC1 cancels in the projector.")
}
pc <- prcomp(log(lengths))
add("multivariate_allometry","jolicoeur-prcomp",list(x=rows(lengths)),
    list("coefficients.coefficient"=vec(pc$rotation[,1]/mean(pc$rotation[,1])),
         pc1_fraction=pc$sdev[1]^2/sum(pc$sdev^2)),"R stats::prcomp covariances and loadings.")
shapes <- list(src, dst, src*1.2, dst*0.87)
covar <- c(-1,.2,.5,1.5)
X <- t(sapply(shapes,function(s)as.numeric(t(s))))
fit <- lm(X ~ covar)
add("shape_regression","lm-coordinate-regression-FALSE",list(x=lapply(shapes,rows),covariate=vec(covar),align=FALSE),
    list(slope=matrix(coef(fit)[2,],byrow=TRUE,ncol=2),r_squared=1-sum(resid(fit)^2)/sum(scale(X,scale=FALSE)^2)),
    "R stats::lm on the original coordinates.")
for (kind in c("coordinates","discrete")) {
    X <- if (kind=="discrete") cbind(c(0,1,1,2,1),c(1,0,2,1,2),c(0,0,2,2,1)) else src
    if (kind=="discrete") {
        N <- nrow(X)
        d <- matrix(0,N,N)
        for (i in seq_len(N)) for (j in seq_len(N)) d[i,j] <- mean(X[i,]!=X[j,])
        d2 <- as.matrix(d)^2
        J <- diag(N)-matrix(1/N,N,N)
        eig <- eigen(-.5*J%*%d2%*%J,symmetric=TRUE)
        pos <- eig$values>1e-12
        scores <- sweep(eig$vectors[,pos,drop=FALSE],2,sqrt(eig$values[pos]),`*`)
    } else scores <- X
    add("disparity",paste0("dispersion-cov-dist-",kind),list(x=rows(X),data_type=kind),
        list("table.sum_variance"=vec(sum(diag(cov(scores)))), "table.mean_range"=vec(mean(apply(scores,2,function(v)diff(range(v))))),
             "table.mean_distance"=vec(mean(dist(scores)))),"R cov, dist and eigendecomposition on complete character data.")
}
angles <- c(2,8,13,66,97,205,211,240,286)
groups <- rep(letters[1:3],each=3)
ranks <- rank(angles)*2*pi/length(angles)
W <- 2*sum(sapply(split(exp(1i*ranks),groups),function(v)Mod(sum(v))^2/length(v)))
add("mardia_watson_wheeler","complex-uniform-ranks",list(angles=vec(angles),groups=groups),
    list(statistic=W,p_value=pchisq(W,4,lower.tail=FALSE)),"Ranked complex group resultants and R chi-square survival.")
b <- c(11,14,23,51,108,209,193,260,294)
as.sin <- function(x) {z<-exp(1i*x*pi/180);sin(Arg(z)-Arg(mean(z)))}
a1 <- as.sin(angles); b1 <- as.sin(b)
rho <- sum(a1*b1)/sqrt(sum(a1^2)*sum(b1^2))
T <- sum(a1*b1)/sqrt(sum((a1*b1)^2))
add("circular_correlation","jammalamadaka-complex-means",list(x=vec(angles),y=vec(b)),
    list(coefficient=rho,statistic=T,p_value=2*pnorm(abs(T),lower.tail=FALSE)),"R complex arguments, sine deviations and normal survival.")
az <- c(12,44,73,117,205,240,300); plunge <- c(3,19,40,60,28,12,46)
vec3 <- cbind(cospi(plunge/180)*sinpi(az/180),cospi(plunge/180)*cospi(az/180),sinpi(plunge/180))
scatter <- crossprod(vec3)/length(az)
S <- 15*length(az)/2*(sum(diag(scatter %*% scatter))-1/3)
Sstar <- S*(1-(31/42-41*S/294+5*S^2/1323)/length(az))
add("spherical_summary","direction-tensor-bingham",list(bearing=vec(az),inclination=vec(plunge)),
    list(scatter=scatter,statistic=S,adjusted_statistic=Sstar,p_value=pchisq(Sstar,5,lower.tail=FALSE)),
    "R crossprod and trace of tensor square, Jupp finite-sample correction and R chi-square p.")
x <- c(2,4,0,5,1,3,3,4)
N <- sum(x); k<-length(x)
Id <- k*sum(x*(x-1))/(N*(N-1))
bounds <- (qchisq(c(.025,.975),k-1)-k+N)/(N-1)
M <- if(Id<1) .5*(Id-1)/(1-bounds[1]) else .5*(Id-1)/(bounds[2]-1)
chisq <- suppressWarnings(chisq.test(x))
add("quadrat_dispersion","equal-quadrat-pearson",list(counts=vec(x)),
    list(morisita=Id,smith_gill=M,uniform_limit=bounds[1],clumped_limit=bounds[2],statistic=unname(chisq$statistic),
         p_value=chisq$p.value),"R chisq.test and qchisq cutoffs for this intermediate dispersion.")
breaks <- c(0,1.5,2.5,4)
freq <- hist(as.numeric(dist(src)),breaks=breaks,right=FALSE,plot=FALSE)$counts
add("cla","r-pair-histogram",list(points=rows(src),bins=vec(breaks),simulations=0),
    list("table.count"=vec(freq),mean_distance=mean(dist(src))),"R stats::dist and base graphics::hist.")
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("bookstein", "circular_correlation", "cla", "disparity", "mardia_watson_wheeler", "moran_correlogram", "multivariate_allometry", "quadrat_dispersion", "remove_size", "shape_regression", "spherical_summary", "tps")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/morphometrics/cycle2_geometry.r.json",cases,c("stats","graphics","jsonlite"),generator,
             "Closed-source-free comparisons using R stats and base linear algebra, with no Python code.")
