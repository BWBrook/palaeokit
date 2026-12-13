# Offline weighted regression, dictionary search and direct complex Fourier comparisons.
source("references/r/oracle_helpers.R")
out <- list()
t <- c(0,.5,2.5,3,4.3,4.9,5.4,8.2,9.9,10,12.5,13.2,14.6,16.7,17)
y <- c(5,6,4,7,8,13,12,5,3,4,6,3,1,7,9)
freq <- c(.07,.17,.24,.31)
tau <- c(2,6,12)
z <- amplitude <- matrix(0,length(freq),length(tau))
for(i in seq_along(freq)) for(j in seq_along(tau)) {
    a <- 2*pi*(t-tau[j])*freq[i]
    w <- exp(-a^2/72)
    model <- lm(y~cos(a)+sin(a),weights=w)
    # Scale the ordinary weighted F by the effective residual df.
    z[i,j] <- summary(model)$fstatistic[1]*(1/sum((w/sum(w))^2)-3)/df.residual(model)
    amplitude[i,j] <- sqrt(sum(coef(model)[2:3]^2))
}
out[[1]] <- case("uneven-local",list(step("w","wwz",x=vec(y),t=vec(t),frequencies=vec(freq),centers=vec(tau))),
                list(expect("w.power",rows(z)),expect("w.amplitude",rows(amplitude))),"wwz")
theta <- outer(t,2*pi*freq[1:2])
joint <- lm(y~cos(theta)+sin(theta))
out[[2]] <- case("uneven-joint",list(step("s","sinusoidal_regression",x=vec(y),t=vec(t),periods=vec(1/freq[1:2]))),
                 list(expect("s.fitted",vec(fitted(joint))),expect("s.aic",AIC(joint)),
                      expect("s.statistic",unname(summary(joint)$fstatistic[1]))),"sinusoidal_regression")
res <- y
path <- chosen <- numeric()
for(j in 1:3) {
    models <- lapply(freq,function(v) lm(res~cos(t*2*pi*v)+sin(t*2*pi*v)))
    loss <- sapply(models,deviance)
    k <- which.min(loss)
    res <- resid(models[[k]])
    path <- c(path,loss[k])
    chosen <- c(chosen,freq[k])
}
out[[3]] <- case("sequential",list(step("s","matching_pursuit",x=vec(y),t=vec(t),terms=3,frequencies=vec(freq))),
                 list(expect("s.rss_path",vec(path)),expect("s.harmonics.frequency",vec(chosen)),
                      expect("s.fitted",vec(y-res))),"matching_pursuit")
out[[3]]$evidence <- "shared-definition"
a <- matrix(c(1,2,0,4,5,3,8,2,1,0,6,1,7,2,2,4,1,3,8,1,5,2,1,7),ncol=3)
for(metric in c("cosine","inner_product","bray_curtis","euclidean","distance")) {
    n <- nrow(a)
    dat <- a
    if(metric %in% c("cosine","inner_product")) {
        if(metric=="cosine") dat <- a/sqrt(rowSums(a^2))
        power <- rowSums(Mod(mvfft(dat))^2)/n
        S <- tcrossprod(dat)
    } else {
        S <- if(metric=="bray_curtis") 1-as.matrix(vegan::vegdist(a,"bray")) else -as.matrix(dist(a))
        power <- sapply(0:(n-1),function(k) {
            phase <- exp(2i*pi*k*seq_len(n)/n)
            Re(sum(Conj(phase)*(S%*%phase)))/n
        })
    }
    averages <- sapply(0:(n-1),function(k) mean(S[col(S)-row(S)==k]))
    # A constant offset leaves Pearson correlation unchanged. Negate S
    # because vegan accepts dissimilarities and reports positive association
    # for shorter within-class distances. No permutation p-values used.
    mc <- vegan::mantel.correlog(as.dist(max(S)-S),D.geo=dist(seq_len(n)),
              break.pts=seq(.5,n-.5,by=1),cutoff=FALSE,r.type="pearson",nperm=0)$mantel.res
    inputs <- if(metric=="distance") -S else a
    out[[length(out)+1]] <- case(paste0("assemblages-",metric),list(step("m","mantel_correlogram",x=rows(inputs),metric=metric)),
           list(expect("m.mantel_r",vec(mc[,"Mantel.cor"]),atol=1e-12),
                expect("m.correlogram.pairs",vec(c(n,mc[,"n.dist"]/2)),compare="exact"),
                expect("m.correlogram.similarity",vec(averages)),expect("m.periodogram.power",vec(power[2:5]))),
           "mantel_correlogram")
}
write_oracle("oracles/stratigraphy/periodicity.r.json",out,c("stats","vegan","jsonlite"),
             "references/r/cycle3_periodicity_oracles.R",
             "Weighted F from lm, joint regression, shared sequential rule. vegan::mantel.correlog for all positive lags, mvfft and complex quadratic forms for signed spectra.")
