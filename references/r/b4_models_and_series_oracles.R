# Refresh the selected frozen comparisons from their package functions. Each JSON supplies the
# fixed observations, invocation and tolerances; the calculation must replace every expected value.
source("references/r/oracle_helpers.R")

refresh <- function(path, calculate) {
  doc <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  for (i in seq_along(doc$cases)) {
    cc <- doc$cases[[i]]
    values <- calculate(cc)
    keys <- vapply(cc$expect, function(e) e$path, character(1))
    stopifnot(setequal(names(values), keys))
    for (j in seq_along(keys)) {
      field <- values[[keys[j]]]
      cc$expect[[j]]$value <- if (length(field) == 1) unname(field) else vec(field)
      cc$expect[[j]]$reference_multiplier <- attr(values, "reference_multiplier")[[keys[j]]]
    }
    doc$cases[[i]] <- cc
  }
  doc$source$R <- R.version.string
  doc$source$packages <- versions(names(doc$source$packages))
  writeLines(toJSON(doc, auto_unbox = TRUE, digits = I(17), pretty = TRUE, null = "null", na = "null"), path)
}
args_of <- function(cc) cc$steps[[length(cc$steps)]]$args
numbers <- function(x) as.numeric(unlist(x, use.names = FALSE))

set.seed(6122026)
refresh("oracles/diversity/b4-sqs.r.json", function(cc) {
  aa <- args_of(cc)
  rows <- cc$steps[[1]]$args$x
  values <- list()
  for (row in rows) for (q in numbers(aa$quorum)) {
    abund <- numbers(row)
    dat <- data.frame(taxon = rep(paste0("t", seq_along(abund)), abund), bin = 1)
    obs <- replicate(40000, length(unique(dat$taxon[divDyn::subtrialSQS(dat, tax = "taxon", q = q, bin = "bin",
                                                         appr = aa$approximation, excludeDominant = TRUE)])))
    values[[paste0("r.curve.richness.", length(values))]] <- mean(obs)
  }
  values
})

refresh("oracles/univariate/b4-mixture.r.json", function(cc) {
  aa <- args_of(cc)
  x <- numbers(aa$x); n <- length(x); k <- aa$components
  start <- switch(aa$family, normal = c(4,12), lognormal = c(1.5,2.5), exponential = c(1,10), poisson = c(1,8))
  gaussian <- aa$family %in% c("normal", "lognormal")
  if (gaussian) {
    z <- if (aa$family == "normal") x else log(x)
    fit <- mixtools::normalmixEM(z, lambda = rep(1/k,k), mu = start, sigma = rep(sd(z)/k,k), epsilon = 1e-13, maxit = 1e6)
    loc <- fit$mu; ll <- fit$loglik - if (aa$family == "lognormal") sum(z) else 0
  } else if (aa$family == "exponential") {
    fit <- mixtools::expRMM_EM(x, d = rep(1,n), lambda = rep(1/k,k), rate = 1/start, k = k, epsilon = 1e-13, maxit = 1e6)
    loc <- 1/fit$rate; ll <- fit$loglik
  } else {
    fit <- mixtools::poisregmixEM(x, x = rep(1,n), addintercept = FALSE, lambda = rep(1/k,k),
                                  beta = matrix(log(start),nrow=1), k = k, epsilon = 1e-13, maxit = 1e6)
    loc <- exp(fit$beta[1,]); ll <- fit$loglik
  }
  o <- order(loc); p <- if (gaussian) 3*k-1 else 2*k-1
  out <- list(r.weights = fit$lambda[o], r.locations = loc[o], r.log_likelihood = ll,
              r.aicc = 2*p-2*ll+2*p*(p+1)/(n-p-1))
  if (gaussian) out$r.scales <- fit$sigma[o]
  out
})

refresh("oracles/stratigraphy/b4-smoothing_spline.r.json", function(cc) {
  aa <- args_of(cc)
  x <- numbers(aa$t); span <- diff(range(x))
  parms <- list(x = x, y = numbers(aa$x), all.knots = TRUE, cv = identical(aa$method, "cv"),
                control.spar = list(tol = 1e-9, eps = 1e-12, low = -1.5, high = 1.5))
  if (!is.null(aa$weights)) parms$w <- numbers(aa$weights)
  if (!is.null(aa$penalty)) parms$lambda <- aa$penalty/span^3
  fit <- do.call(stats::smooth.spline, parms)
  out <- list(s.lambda = fit$lambda*span^3, s.df = fit$df, s.values = fit$y, s.cv_score = fit$cv.crit)
  out[vapply(cc$expect, function(e) e$path, character(1))]
})

redfit <- dplR::redfit
for (src in c("age", "directions")) {
  refresh(paste0("oracles/stratigraphy/b4-redfit-",src,".r.json"), function(cc) {
    aa <- args_of(cc)
    x <- numbers(aa$x); t <- numbers(aa$t)
    taper <- match(aa$window, c("rectangular","welch","hann_dplr","triangular","blackman_harris")) - 1
    fit <- redfit(x, t, tType = aa$time_type, n50 = aa$segments, ofac = aa$oversample, iwin = taper,
                  nsim = 2, mctest = FALSE, seed = 7)
    df <- dplR:::redfitGetdof(taper, aa$segments)
    out <- list(r.frequency = fit$freq, r.raw_power = fit$gxx, r.rho = fit$rho, r.tau = fit$tau,
                r.df = df, r.segment_size = fit$params$nseg, r.ar1 = fit$gredth,
                r.critical = fit$gredth*qchisq(.95,df)/df)
    out <- out[vapply(cc$expect, function(e) e$path, character(1))]
    if (aa$window == "blackman_harris") {
      harris_df <- function(a, b, c) {
        w <- function(u) a - b*cos(2*pi*u) + c*cos(4*pi*u)
        overlap <- integrate(function(u) w(u)*w(u+.5), 0, .5)$value /
                   integrate(function(u) w(u)^2, 0, 1)$value
        aa$segments / (.5 + (1 - 1/aa$segments)*overlap^2)
      }
      tabulated <- harris_df(.42323, .49755, .07922)
      tapered <- harris_df(.4243801, .4973406, .0782793)
      stopifnot(isTRUE(all.equal(df, tabulated, tolerance = 1e-12)))
      level <- function(d) qchisq(.95, d)/d
      attr(out, "reference_multiplier") <- list(r.df = tapered/tabulated,
                                                r.critical = level(tapered)/level(tabulated))
    }
    out
  })
}

refresh("oracles/stratigraphy/b4-fourier-ml96.r.json", function(cc) {
  aa <- args_of(cc)
  x <- numbers(aa$x); t <- numbers(aa$t); n <- length(x); dt <- t[2]-t[1]
  k <- aa$tapers; nw <- (k+1)/2; npad <- n*5; x <- x-mean(x)
  fit <- multitaper::spec.mtm(as.ts(x), nw = nw, k = k, nFFT = npad, centre = "none", returnZeroFreq = FALSE,
                               Ftest = TRUE, jackknife = FALSE, plot = FALSE, returnInternals = TRUE)
  keep <- seq_len(length(fit$freq)-1); f <- fit$freq[keep]/dt
  width <- as.integer(round(.2*npad/2,digits=1)); if (width %% 2 == 0) width <- width+1
  background <- function(power) {
    sm <- runmed(power, width, endrule="median"); s0 <- mean(sm)
    ar <- function(rho) s0*(1-rho^2)/(1-2*rho*cos(2*pi*f*dt)+rho^2)
    est <- optim(.5, function(rho) sum((log(sm)-log(ar(rho)))^2), method="Brent", lower=0, upper=1)$par
    list(sm=sm,s0=s0,rho=est,ar1=ar(est))
  }
  package <- astrochron::mtmML96(cbind(t,numbers(aa$x)), tbw=nw, ntap=k, padfac=5, demean=TRUE, detrend=FALSE,
                                 medsmooth=.2, output=1, genplot=FALSE, verbose=FALSE)
  stopifnot(max(abs(package$AR1_fit-background(fit$spec[keep]/n)$ar1)) < 1e-10)
  eigenpower <- Mod(fit$mtm$eigenCoefs)^2
  fixed <- multitaper:::.mw2wta(eigenpower, nrow(eigenpower), k, var(x)*(n-1)/n, 1, fit$mtm$dpss$eigen,
                                tol=1e-14, maxadaptiveiteration=1000)
  power <- 2*dt*fixed$s[keep]; m <- background(power); df <- 2*k
  list(r.frequency=f,r.power=power,r.median_background=m$sm,r.background_scale=m$s0,r.rho=m$rho,
       r.ar1=m$ar1,r.critical=m$ar1*qchisq(.95,df)/df,r.df.0=df)
})

refresh("oracles/univariate/b4-glm.r.json", function(cc) {
  aa <- args_of(cc)
  X <- do.call(rbind,lapply(aa$x,numbers)); d <- data.frame(y=numbers(aa$y),X)
  w <- if (is.null(aa$trials)) rep(1,nrow(d)) else numbers(aa$trials)
  family <- switch(aa$family,normal = gaussian(), gamma = Gamma(), binomial = binomial(), poisson = poisson())
  control <- glm.control(epsilon=.Machine$double.xmin, maxit=300)
  fit <- suppressWarnings(stats::glm(y~., data=d, weights=w, family=family, control=control))
  s <- summary(fit); co <- s$coefficients
  out <- list(r.coefficients=co[,1], r.standard_errors=co[,2], r.coefficient_p_values=co[,4],
              r.deviance=deviance(fit), r.dispersion=s$dispersion)
  if (aa$family=="normal") out$r.G <- (fit$null.deviance-deviance(fit))/s$dispersion
  out
})
