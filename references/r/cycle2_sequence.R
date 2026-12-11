source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_sequence.R"
cases <- list()
add <- function(op,id,args,fields,tol=1e-11,note="double precision independent R calculation"){
    cases[[length(cases)+1]] <<- case(id,list(list(id="r",op=op,args=args)),
      lapply(names(fields),function(k) expect(paste0("r.",k),fields[[k]],rtol=tol,atol=tol,reason=note)),operation=op)
}
y <- c(.2,-.1,.4,.9,2,1.3,.8,.1,-.6,-1,-.5,-.3,.05,.25,.9,1)
for(kind in c("lowpass","highpass","bandpass","bandstop")) {
  cutoff <- if(kind=="lowpass") .2 else if(kind=="highpass") .18 else c(.15,.3)
  f <- switch(kind,lowpass=c(0,.2,.25,.5),highpass=c(0,.13,.18,.5),c(0,.1,.15,.3,.35,.5))
  gains <- switch(kind,lowpass=c(1,0),highpass=c(0,1),bandpass=c(0,1,0),c(1,0,1))
  coef <- signal::remez(10,2*f,rep(gains,each=2))
  add("fir_filter",paste0("r-remez-",kind),list(x=vec(y),cutoff=if(length(cutoff)>1)vec(cutoff) else cutoff,
      kind=kind,transition=.05,taps=11L),list(coefficients=vec(coef)),2e-3,
      "Discrete Remez implementations choose different exchange grids; absolute coefficient tolerance 0.002 at eleven taps")
}
out <- signal::sgolayfilt(y,p=2,n=5)
add("smooth_series","r-sgolay",list(x=vec(y),window=5L),list(values=vec(out)))
states <- c("a","a","b","c","b","a","b")
obs <- as.matrix(table(factor(head(states,-1),levels=unique(states)),factor(tail(states,-1),levels=unique(states))))
add("markov_chain","r-transitions",list(x=I(states)),list(counts=rows(obs),probabilities=rows(prop.table(obs,1))))
p <- combn(8,4,FUN=function(ix){v<-rep(0,8);v[ix]<-1;length(rle(v)$lengths)})
bits <- c(1,1,1,0,1,0,0,0)
observed <- length(rle(bits)$lengths)
add("runs_test","r-combn",list(x=vec(bits)),list(runs=observed,p_value=mean(abs(p-mean(p))>=abs(observed-mean(p)))))
# Natural cubic reproducing-kernel basis 1, t, |t-x_i|^3/12, with the two side constraints on coefficients.
x <- seq_along(y)
n <- length(x)
k <- abs(outer(x,x,"-"))^3/12
z <- cbind(1,x)
w <- seq(.6,1.4,length.out=n)
ss <- function(lambda){
  a <- rbind(cbind(k+diag(lambda/w),z),cbind(t(z),matrix(0,2,2)))
  h <- cbind(k,z)%*%solve(a,rbind(diag(n),matrix(0,2,n)))
  list(f=drop(h%*%y),h=diag(h))
}
for(method in c("cv","gcv")){
  # Fix lambda to compare the fitted estimator and effective degrees of freedom independent of optimizer.
  r <- ss(.8)
  add("smoothing_spline",paste0("r-cubic-",method),list(x=vec(y),t=vec(x),weights=vec(w),method=method,penalty=.8),
      list(values=vec(r$f),df=sum(r$h)),2e-10,"roundoff in independent constrained cubic-kernel and symmetric eigensolvers")
}
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("markov_chain", "runs_test", "smoothing_spline")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/stratigraphy/cycle2-sequence.r.json",cases,c("stats","jsonlite","signal"),generator)
