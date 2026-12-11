# REDFIT, multitaper harmonic tests and Torrence-Compo wavelets from independent R implementations.
source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_spectral_oracles.R"
folder <- "oracles/stratigraphy"
stopifnot(packageVersion("dplR")=="1.9.0", packageVersion("multitaper")=="1.0.17",
          packageVersion("biwavelet")=="0.20.22")
# dplR inspects the symbol in its matched call, so bind locally before calling.
redfit <- dplR::redfit
i <- 0:72
t <- cumsum(rep(c(.9,1.4,.8,1.1),length.out=length(i)))
x <- sin(2*pi*i/9)+.3*cos(i*.7)+.15*sin(i*2.7)
red <- list()
for (window in c("rectangular","hann_dplr")) {
  win <- if (window=="hann_dplr") 2 else 0
  a <- redfit(x,t,tType="time",n50=3,iwin=win,ofac=2,nsim=1,mctest=FALSE,seed=19)
  dof <- dplR:::redfitGetdof(win,3)
  wanted <- list(expect("r.frequency",vec(a$freq)),expect("r.raw_power",vec(a$gxx),1e-10,1e-12),
                 expect("r.segment_size",a$params$nseg),expect("r.df",dof))
  for (v in c("tau","rho","ar1","critical")) {
    value <- switch(v, tau=a$tau, rho=a$rho, ar1=vec(a$gredth), critical=vec(a$gredth*qchisq(.95,dof)/dof))
    wanted <- c(wanted,list(expect(paste0("r.",v),value,3e-7,2e-10,
                                 "different scalar minimizers for continuous-time persistence")))
  }
  red[[window]] <- case(paste0("spectral-dplr-irregular-",window),
        list(step("r","redfit",x=vec(x),t=vec(t),segments=3L,oversample=2L,window=window)),wanted)
}
write_oracle(file.path(folder,"spectral-redfit.r.json"),unname(red),c("dplR","jsonlite","stats"),generator,
             "dplR 1.9.0 REDFIT 3.8e. Compare raw WOSA, estimated persistence, theoretical null, Harris dof and chi-square factor. Single R simulation is unused.","redfit")

n <- 96L
i <- 0:(n-1)
set.seed(103)
tone <- 2.5*cos(2*pi*21*i/n+.4)+as.numeric(stats::filter(rnorm(n),.63,method="recursive"))
# Solve the scalar Thomson adaptive spectrum fixed point independently at each frequency.
adaptive <- function(a,dt,y) {
  e <- a$mtm$dpss$eigen
  z <- a$mtm$eigenCoefs
  leak <- (1-e)*mean((y-mean(y))^2)*dt
  s <- vapply(seq_len(nrow(z)),function(j) {
    I <- abs(z[j,])^2/dt # multitaper includes deltaT in the complex Fourier coefficients
    objective <- function(v) sum((I-v)*e/(e*v+leak)^2)
    uniroot(objective,range(I),tol=1e-14)$root
  },numeric(1))
  df <- vapply(s,function(v) {
    weights <- e/(e*v+leak)^2
    2*sum(weights)^2/sum(weights^2)
  },numeric(1))
  list(s=s,df=df)
}
mt <- list()
for (k in c(3L,5L)) {
  calc <- function(y) multitaper::spec.mtm(y,nw=(k+1)/2,k=k,nFFT=n,
            deltat=1,centre="arithMean",adaptiveWeighting=FALSE,Ftest=TRUE,
            returnInternals=TRUE,plot=FALSE)
  ref <- calc(tone)
  a <- adaptive(ref,1,tone)
  f <- ref$freq
  h <- max(1,round(n/16))
  smooth <- function(v) vapply(seq_along(v),function(j) median(v[max(1,j-h):min(length(v),j+h)]),numeric(1))
  Ftest <- c(ref$mtm$Ftest)
  maxima <- which(diff(sign(diff(Ftest)))==-2)+1
  sel <- maxima[Ftest[maxima]>qf(.95,2,2*k-2) & a$s[maxima]>smooth(a$s)[maxima]*qchisq(.95,a$df[maxima])/a$df[maxima]]
  stopifnot(22 %in% sel)
  harmonics <- vapply(sel,function(j) 2*Re(ref$mtm$cmv[j]*exp(2i*pi*f[j]*i)),numeric(n))
  continuous <- tone-rowSums(harmonics)
  reshaped <- adaptive(calc(continuous),1,continuous)$s
  med <- smooth(reshaped)
  bg <- function(rho) {
    shape <- (1-rho^2)/(1+rho^2-2*rho*cos(2*pi*f))
    shape*sum(med*shape)/sum(shape^2)
  }
  loss <- function(rho) sum((med-bg(rho))^2)
  rho <- optimize(loss,c(0,.9999999),tol=1e-10)$minimum
  if(loss(0)<loss(rho)) rho <- 0
  double <- c(1,rep(2,length(f)-2),1)
  df <- a$df*double/2
  expected <- list(frequency=f,power=double*a$s,df=df,line_f=Ftest,harmonic_frequencies=f[sel],
                   reshaped_power=double*reshaped,median_background=double*med,ar1=double*bg(rho),
                   critical=double*bg(rho)*qchisq(.95,df)/df)
  wanted <- lapply(names(expected),function(nm) expect(paste0("r.",nm),vec(expected[[nm]]),
             2e-7,1e-10,"R DPSS/F-test and scalar roots versus iterative adaptive estimates"))
  wanted <- c(wanted,list(expect("r.rho",rho,2e-7,1e-10)))
  mt[[length(mt)+1]] <- case(paste0("spectral-mtm-",k,"-tapers"),
       list(step("r","fourier_spectrum",x=vec(tone),method="mtm",tapers=k)),wanted)
}
dft <- abs(fft(tone-mean(tone))[seq_len(n/2+1)])^2/n
mt[[length(mt)+1]] <- case("spectral-base-r-dft",list(step("r","fourier_spectrum",x=vec(tone),method="dft")),
                           list(expect("r.power",vec(dft*c(1,rep(2,n/2-1),1)),1e-11,1e-14)))
write_oracle(file.path(folder,"spectral-fourier.r.json"),mt,c("multitaper","jsonlite","stats"),generator,
             "R spec.mtm eigencoefficients and Thomson F test, scalar roots for adaptive weights, R median smoothing and profile least squares; DFT via base fft.","fourier_spectrum")

n <- 32L
i <- 0:(n-1)
y <- sin(i*.81)+.3*cos(i*1.73)+i*.015
dt <- .75
d <- cbind(2+dt*i,y)
sc <- c(1.5,3,6)
rho <- .55
wave <- list()
for (family in c("morlet","paul","dog")) {
  w <- biwavelet::wt(d,dt=dt,s0=sc[1],J1=2,max.scale=sc[3],dj=1,mother=family,lag1=rho)
  threshold <- biwavelet::wt.sig(d,dt,sc,lag1=rho,mother=family,sigma2=var(y))
  wanted <- list(expect("r.period",vec(w$period)),expect("r.real",rows(Re(w$wave)),1e-11,1e-13),
                 expect("r.imaginary",rows(Im(w$wave)),1e-11,1e-13),expect("r.power",rows(w$power),1e-11,1e-13),
                 expect("r.critical",vec(threshold$signif),1e-11),expect("r.ar1",vec(threshold$fft.theor),1e-11))
  # Paul has a different e-folding radius in TC98 Table 1. biwavelet 0.20.22
  # applies the Morlet cone coefficient to Paul; use the published test for its cone.
  if (family != "paul") wanted <- c(wanted,list(expect("r.coi.9",w$coi[10])))
  wave[[length(wave)+1]] <- case(paste0("spectral-biwavelet-",family),list(step("r","time_frequency",
                   x=vec(y),t=vec(d[,1]),method="cwt",wavelet=family,scales=vec(sc),rho=rho,bandpass=3)),wanted)
}
L <- 8
taper <- (1-cos(2*pi*(0:(L-1))/L))/2
starts <- seq(1,n-L+1,by=L/2)
stft <- sapply(starts,function(j) abs(fft(y[j:(j+L-1)]*taper)[1:(L/2+1)]/sum(taper))^2)
wave[[length(wave)+1]] <- case("spectral-hann-stft",list(step("r","time_frequency",x=vec(y),t=vec(d[,1]),
                             method="stft",window=L)),list(expect("r.power",rows(stft),1e-11,1e-13),
                             expect("r.time",vec(d[starts,1]+L/2*dt)),expect("r.frequency",vec((0:(L/2))/(L*dt)))))
wave[[length(wave)]]$evidence <- "shared-definition"
write_oracle(file.path(folder,"spectral-wavelets.r.json"),wave,c("biwavelet","jsonlite","stats"),generator,
             "biwavelet 0.20.22 local significance, coefficients, power and interior cones; raw Hann-window DFT on each complete STFT window.","time_frequency")
