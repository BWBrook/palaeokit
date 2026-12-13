# Offline fits. Compare invariant projections and signed, ordered loadings.
Sys.setenv(RGL_USE_NULL="TRUE")
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle3_factors_oracles.R"
set.seed(763)
m <- 72
x <- matrix(rnorm(6*m),m,6)+cbind(matrix(rep(rnorm(m),3),m),matrix(rep(rnorm(m),3),m))
x <- round(x,4)
out <- list()
orient <- function(mat) {
    mat <- mat[,order(-colSums(mat^2))]
    sweep(mat,2,apply(mat,2,function(v)sign(v[which.max(abs(v))])),"*")
}
for(method in c("ml","principal_axis")) {
    if(method=="ml") {
        base <- factanal(x,2,rotation="none",control=list(opt=list(factr=1,pgtol=1e-10)))$loadings
    } else {
        base <- psych::fa(x,nfactors=2,fm="pa",rotate="none",scores="none",min.err=1e-10,max.iter=1000)$loadings
    }
    base <- unclass(base)
    for(rot in c("varimax","quartimax")) {
        final <- if(rot=="varimax") stats::varimax(base,normalize=TRUE,eps=1e-14)$loadings else
                 GPArotation::quartimax(base,normalize=TRUE,eps=1e-9,maxit=1000)$loadings
        load <- orient(unclass(final))
        cmp <- function(name,value) expect(paste0("f.",name),value,rtol=2e-5,atol=2e-5,
                          reason="Independent convergence criteria for iterative extraction and orthogonal rotation")
        out[[length(out)+1]] <- case(paste(method,rot,sep="-"),
            list(step("f","factor_analysis",x=rows(x),factors=2,method=method,rotation=rot)),
            list(cmp("communalities",vec(rowSums(load^2))),cmp("loadings",rows(load)),
                 cmp("common",rows(tcrossprod(load)))),"factor_analysis")
    }
}
a <- x[1:12,1:3]
b <- x[1:12,4:5]
rownames(a) <- rownames(b) <- letters[1:12]
state <- .Random.seed
for(std in c(FALSE,TRUE)) {
    l <- scale(a,scale=std)
    r <- scale(b,scale=std)
    pls <- geomorph::two.b.pls(l,r,iter=39,seed=763,print.progress=FALSE)
    assoc <- diag(cor(pls$XScores,pls$YScores))
    stopifnot(abs(assoc[1]-pls$r.pls)<1e-12)
    call <- step("p","two_block_pls",x=rows(a),y=rows(b),standardize=std,permutations=39,seed=548)
    out[[length(out)+1]] <- case(paste0("geomorph-",std),list(call),
          list(expect("p.singular_values",vec(pls$svd$d)),expect("p.correlations",vec(assoc)),
               expect("p.correlations.0",unname(pls$r.pls))),"two_block_pls")
    ll <- tcrossprod(l)
    rr <- tcrossprod(r)
    rv <- sum(ll*rr)/sqrt(sum(ll^2)*sum(rr^2))
    out[[length(out)+1]] <- case(paste0("cross-",std),list(call),
          list(expect("p.rv",rv),
               expect("p.squared_covariance_percent",mean(cor(a,b)^2)*100)),"two_block_pls")
    out[[length(out)]]$evidence <- "shared-definition"
}
.Random.seed <- state
# Use the sample-by-sample cosine matrix, infer taxon weights by regression.
unit <- function(m) m/sqrt(rowSums(m^2))
fit_q <- function(dat) {
    u <- unit(dat)
    ev <- eigen(tcrossprod(u),symmetric=TRUE)
    load <- sweep(ev$vectors[,1:2],2,sqrt(ev$values[1:2]),"*")
    rot <- orient(unclass(varimax(load,normalize=TRUE,eps=1e-14)$loadings))
    list(load=rot,basis=qr.solve(u,rot),values=ev$values[1:ncol(u)])
}
tr <- matrix(sample(1:40,17*5,replace=TRUE),ncol=5)
model <- fit_q(tr)
out[[length(out)+1]] <- case("cosine-eigen",list(step("q","cabfac",x=rows(tr),factors=2)),
          list(expect("q.eigenvalues",vec(model$values)),
               expect("q.communalities.communality",vec(rowSums(model$load^2))),
               expect("q.scores",rows(model$load),rtol=3e-6,atol=3e-6,reason="Iterative varimax differences"),
               expect("q.taxon_scores",rows(model$basis),rtol=3e-6,atol=3e-6,reason="Iterative varimax differences")),
               "cabfac")
out[[length(out)]]$evidence <- "shared-definition"
write_oracle("oracles/ordination/common_factors.r.json",out,c("stats","psych","GPArotation","geomorph","jsonlite"),
             generator,"factanal, psych::fa, varimax, GPArotation::quartimax and geomorph::two.b.pls. Gram RV and cosine eigensystem are supplementary formula checks.")

env <- round(rnorm(nrow(tr),10,3),4)
query <- matrix(sample(1:45,15),ncol=5)
out <- list()
for(mode in c("linear","quadratic")) {
    predict_env <- function(indices,unknown) {
        q <- fit_q(tr[indices,])
        design <- function(load) data.frame(a=load[,1],b=load[,2])
        terms <- if(mode=="linear") y~a+b else y~a*b+I(a^2)+I(b^2)
        reg <- lm(terms,data=cbind(design(q$load),y=env[indices]))
        predict(reg,design(unit(unknown)%*%q$basis))
    }
    fitted <- predict_env(seq_along(env),tr)
    fossil <- predict_env(seq_along(env),query)
    cmp <- function(name,value) expect(paste0("f.",name),value,rtol=1e-9,atol=1e-9,
                                      reason="Quadratic transfer basis projection and independent QR refits")
    for(validation in c("none","loo","kfold")) {
        params <- step("f","imbrie_kipp",training=rows(tr),environment=vec(env),fossil=rows(query),factors=2,
                       model=mode,validation=validation)
        checks <- list(cmp("training.predicted",vec(fitted)),cmp("fossil.predicted",vec(fossil)))
        if(validation!="none") {
            fold <- seq_along(env)
            if(validation=="kfold") {
                fold <- (fold-1)%%4+1
                params$args$folds <- 4
            }
            cv <- numeric(length(env))
            for(i in unique(fold)) cv[fold==i] <- predict_env(which(fold!=i),tr[fold==i,,drop=FALSE])
            checks <- c(checks,list(cmp("training.predicted_cv",vec(cv)),cmp("rmsep",sqrt(mean((env-cv)^2)))))
        }
        out[[length(out)+1]] <- case(paste(mode,validation,sep="-"),list(params),checks,"imbrie_kipp")
    }
}
write_oracle("oracles/calibration/transfer_q.r.json",out,c("stats","jsonlite"),generator,
             "Cosine eigensystem, rotated by stats::varimax, with lm, predict and separate validation fits.",shared=TRUE)

t <- seq(-3,3,by=.5)
y <- c(.2,.5,.3,1,2,2.4,2.5,2.9,1.8,1.7,.7,.4,.3)
gaussian <- deriv(~h*exp(-.5*((t-mu)/s)^2),c("h","mu","s"),function(t,h,mu,s)NULL)
response <- nls(y~gaussian(t,h,mu,s),start=list(h=max(y),mu=t[which.max(y)],s=diff(range(t))/4),control=nls.control(tol=1e-10))
stopifnot(response$convInfo$isConv, response$convInfo$finTol<=1e-10)
cmp <- function(path,name) expect(paste0("r.parameters.",path),vec(coef(response)[name]),
                    rtol=2e-6,atol=2e-6,reason="Gauss-Newton with symbolic derivatives versus analytic log-parameter LM")
out <- list(case("noisy-gradient",list(step("r","species_packing",gradient=vec(t),abundance=vec(y))),
                      list(cmp("optimum","mu"),cmp("amplitude","h"),cmp("tolerance","s"),
                           expect("r.parameters.rss",vec(deviance(response)),rtol=1e-10,reason="Least-squares minimum")),
                      "species_packing"))
write_oracle("oracles/univariate/packing.r.json",out,c("stats","jsonlite"),generator,
             "stats::nls on the observation scale, independent starts and derivative calculation.")
