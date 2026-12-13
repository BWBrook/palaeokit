# Exact Gaussian likelihood comparisons from pinned R stats. Offline only.
source("references/r/oracle_helpers.R")
set.seed(7129)
out <- list()
y <- as.numeric(arima.sim(model=list(ar=.54,ma=.36),n=90))
for (orders in list(c(1,1),c(0,1),c(2,0))) for (mu in c(TRUE,FALSE)) {
    p <- orders[1]
    q <- orders[2]
    x <- y + if(mu) 3 else 0
    estimate <- stats::arima(x,order=c(p,0,q),method="ML",include.mean=mu,optim.control=list(reltol=1e-13))
    stopifnot(estimate$code==0)
    comparison <- function(name, value) expect(paste0("f.",name),value,rtol=2e-5,atol=2e-5,
                                             reason="Independent finite-difference ML optimisers and state initialisations")
    checks <- list(expect("f.log_likelihood",as.numeric(logLik(estimate)),rtol=1e-7,atol=1e-7,
                          reason="Profile maximum to 1e-7 relative after independent optimisation"),
                   comparison("aic",AIC(estimate)),comparison("bic",BIC(estimate)),comparison("sigma2",estimate$sigma2),
                   comparison("residuals",vec(resid(estimate))),
                   comparison("ljung_box.statistic",as.numeric(Box.test(resid(estimate),10,type="Ljung-Box",fitdf=p+q)$statistic)))
    if(p>0) checks <- c(checks,list(comparison("ar",vec(coef(estimate)[seq_len(p)]))))
    if(q>0) checks <- c(checks,list(comparison("ma",vec(coef(estimate)[p+seq_len(q)]))))
    if(mu) checks <- c(checks,list(comparison("mean",as.numeric(coef(estimate)["intercept"]))))
    out <- c(out,list(case(paste("ml",p,q,mu,sep="-"),
                   list(step("f","arma",x=vec(x),p=p,q=q,include_mean=mu,lag=10)),checks,"arma")))
}
# Pre-event AR(1), filter unit innovation series with fixed pre-event parameters.
for(kind in c("pulse","step")) {
    delta <- seq(0,1,length.out=21)
    response <- function(d) {
        r <- d^(0:29)
        c(rep(0,60), if(kind=="step") cumsum(r) else r)
    }
    x <- y+4+2.5*response(.6)
    noise <- stats::arima(x[1:60],order=c(1,0,0),method="ML",optim.control=list(reltol=1e-13))
    whiten <- function(v) as.numeric(resid(stats::arima(v,order=c(1,0,0),include.mean=FALSE,
                               fixed=unname(noise$coef[1]),transform.pars=FALSE,method="ML")))
    obs <- whiten(x-noise$coef[2])
    grid <- sapply(delta,function(d) {
        z <- whiten(response(d))
        fit <- lm(obs~z-1)
        c(unname(coef(fit)),sum(resid(fit)^2))
    })
    j <- which.min(grid[2,])
    out <- c(out,list(case(paste0("transfer-",kind),list(step("r","arma_intervention",x=vec(x),onset=60,
                      p=1,kind=kind,grid_size=21)),list(expect("r.delta",delta[j]),
                      expect("r.magnitude",grid[1,j],rtol=2e-5,atol=2e-5,reason="Pre-event ML optimisation"),
                      expect("r.profile.rss",vec(grid[2,]),rtol=2e-5,atol=2e-5,reason="Pre-event ML optimisation")),
                      "arma_intervention")))
}
write_oracle("oracles/stratigraphy/innovations.r.json",out,c("stats","jsonlite"),
             "references/r/cycle3_innovations_oracles.R",
             "stats::arima exact ML, Box.test and independent lm on fixed-parameter innovations. Synthetic data only.")
