# Regenerate numerical comparators from R; Python consumes only the committed JSON.
source("references/r/oracle_helpers.R")
cases <- list()
add <- function(op,id,args,values,tol=2e-11) {
  cases[[length(cases)+1L]] <<- case(id,list(list(id="r",op=op,args=args)),
    lapply(names(values),function(n) expect(paste0("r.",n),values[[n]],rtol=tol,atol=tol,
           reason="Independent R fit or test; numeric optimization and floating-point rounding")), operation=op)
}
x <- c(2,3,4,7,8,12,13)
y <- c(3,6,3,8,8,9,12)
add("summary_stats","r-mean-variance-quartiles",list(x=x),
    list(statistics.estimate.3=mean(x),statistics.estimate.5=var(x),statistics.estimate.8=quantile(x,.25,type=6,names=FALSE)))
q <- t.test(x,mu=4)
add("one_sample_test","r-single-t",list(x=x,null=4),list(statistic=unname(q$statistic),p_value=q$p.value))
q <- t.test(x,y,paired=TRUE)
add("paired_test","r-paired-t",list(x=x,y=y),list(statistic=unname(q$statistic),p_value=q$p.value))
q <- shapiro.test(x)
add("normality_test","r-shapiro",list(x=x),list(statistic=unname(q$statistic),p_value=q$p.value),2e-8)
n <- length(x)
u <- max(abs(x-mean(x)))/sd(x)
q <- u*sqrt(n*(n-2)/((n-1)^2-n*u*u))
add("outlier_test","r-grubbs-t",list(x=x),list(statistic=u,p_value=min(1,2*n*pt(-q,n-2))))
q <- var.test(x,y)
add("variance_test","r-var-test",list(x=x,y=y),list(statistic=unname(q$statistic),p_value=q$p.value))
q <- ks.test(x,y,exact=FALSE)
add("distribution_test","r-ks",list(x=x,y=y),list(statistic=unname(q$statistic)))
a <- rep(c("a","b"),each=4); b <- rep(rep(c("x","y"),each=2),2)
z <- c(1,2,2,4,3,4,4,7)
tab <- anova(lm(z~a*b))
add("anova_two_way","r-two-way-aov",list(y=z,a=a,b=b),list(tests.F=vec(tab[1:3,"F value"]),tests.p_value=vec(tab[1:3,"Pr(>F)"])))
rm <- matrix(c(2,3,8,4,5,5,3,7,9,1,3,6),ncol=3,byrow=TRUE)
rmdata <- data.frame(subject=factor(rep(1:4,3)),cond=factor(rep(1:3,each=4)),v=as.vector(rm))
q <- summary(aov(v~cond+Error(subject/cond),data=rmdata))[[2]][[1]]
add("anova_rm","r-within-subject-aov",list(x=rows(rm)),list(tests.F=I(q[1,"F value"]),tests.p_value=I(q[1,"Pr(>F)"])))
q <- friedman.test(rm)
add("friedman","r-friedman",list(x=rows(rm)),list(statistic=unname(q$statistic),p_value=q$p.value))
covariate <- rep(1:4,2)
q <- lm(z~covariate+a)
add("ancova","r-parallel-adjusted-means",list(y=z,x=covariate,groups=a),
    list(slope=unname(coef(q)[2]),adjusted_means.mean=vec(predict(q,data.frame(covariate=rep(mean(covariate),2),a=c("a","b"))))))
q <- cor.test(x,y)
add("correlation","r-pearson",list(x=x,y=y),list(statistic=unname(q$estimate),p_value=q$p.value))
ct <- matrix(c(3,8,6,4,5,7),nrow=2)
q <- suppressWarnings(chisq.test(ct,correct=FALSE))
add("contingency","r-chi-square",list(x=rows(ct)),list(statistic=unname(q$statistic),p_value=q$p.value,adjusted_residuals=rows(q$stdres)))
q <- lm(y~x)
add("linear_model","r-lm",list(x=x,y=y),list(coefficients=vec(coef(q)),aic=AIC(q)))
rh <- .27
D <- model.matrix(q)
q <- lm.fit(rbind(D[1,]*sqrt(1-rh^2),D[-1,]-rh*D[-length(x),]),c(y[1]*sqrt(1-rh^2),y[-1]-rh*y[-length(y)]))
add("ar1_regression","r-whitened-lm",list(x=x,y=y,rho=rh),list(coefficients=vec(coef(q))))
q <- glm(y~x,family=gaussian())
add("glm","r-normal-identity",list(x=x,y=y),list(coefficients=vec(coef(q)),deviance=deviance(q),aic=AIC(q)))
q <- nls(y~a*x+b,start=list(a=1,b=0))
add("nonlinear_fit","r-nls",list(x=x,y=y),list(coefficients.estimate=vec(coef(q)),aic=AIC(q)),2e-8)
m <- mean(x); sigma <- sqrt(mean((x-m)^2))
add("mixture","r-single-component-normal",list(x=x,components=1L),list(means=I(m),scales=I(sigma),log_likelihood=sum(dnorm(x,m,sigma,log=TRUE))))
tm <- c(1,2,3,4,1,2,3,4); ev <- c(1,0,1,0,0,1,1,1)
q <- survival::survdiff(survival::Surv(tm,ev)~a)
add("survival","r-survdiff",list(time=tm,event=ev,groups=a),list(statistic=unname(q$chisq),p_value=pchisq(q$chisq,1,lower.tail=FALSE)))
q <- lm(y~x-1)
add("ols","r-through-origin",list(x=x,y=y,zero_intercept=TRUE),list(slope=unname(coef(q)[1]),durbin_watson=sum(diff(resid(q))^2)/sum(resid(q)^2),
    bands.prediction_lower=vec(predict(q,interval="prediction")[,2])))
q <- t.test(x,y,var.equal=TRUE)
add("t_test","r-pooled-effect",list(x=x,y=y),list(cohens_d=unname(q$statistic)*sqrt(2/length(x))))
q <- oneway.test(z~a)
add("anova","r-welch-omega",list(x=z,groups=a),list(welch.F=unname(q$statistic),welch.p_value=q$p.value))
ct <- matrix(c(1,4,2,3,2,4),2,byrow=TRUE)
add("contingency","r-fisher-2x3",list(x=rows(ct),method="fisher"),list(p_value=fisher.test(ct)$p.value))
x <- c(1,2,5,6,12); y <- c(2,4,6,8,10)
q <- fligner.test(list(x/mean(x),y/mean(y)))
add("variance_test","r-relative-scale-fligner",list(x=x,y=y,method="fligner_killeen_cv"),
    list(statistic=unname(q$statistic),p_value=q$p.value))
x <- 0:9; y <- c(1.2,1.9,2.1,1.8,2.7,3.4,3.7,3.4,4.1,4.9)
D <- cbind(1,x); lag <- abs(outer(x,x,"-"))
coef_at <- function(rho) {
  precision <- solve(rho^lag)
  solve(crossprod(D,precision %*% D),crossprod(D,precision %*% y))
}
fixed_point <- function(rho) {
  e <- drop(y-D %*% coef_at(rho))
  sum(head(e,-1)*tail(e,-1))/sum(head(e,-1)^2)-rho
}
rho <- uniroot(fixed_point,c(-.999,.999),tol=1e-14)$root
add("ar1_regression","r-stationary-covariance-fixed-point",list(x=x,y=y,tolerance=1e-12),
    list(rho=rho,coefficients=vec(coef_at(rho))))
a <- factor(rep(c("a","b"),each=5))
b <- factor(c("a","a","a","b","b","a","a","b","b","b"))
z <- c(1,2,4,3,4,7,5,9,8,11)
D <- model.matrix(~a*b,contrasts.arg=list(a=contr.sum(2),b=contr.sum(2)))
rss <- function(cols) sum(lm.fit(D[,cols,drop=FALSE],z)$residuals^2)
err <- rss(1:4)
ms <- err/(length(z)-4)
for (ss in c("type2","type3")) {
  sums <- if (ss=="type2") c(rss(c(1,3))-rss(1:3),rss(1:2)-rss(1:3)) else
    c(rss(c(1,3,4))-err,rss(c(1,2,4))-err)
  add("anova_two_way",paste("r-unequal-cells",ss),list(y=z,a=as.character(a),b=as.character(b),ss=ss),
      list(tests.F=vec(c(sums,rss(1:3)-err)/ms)))
}
a <- rep(c("a","b"),each=4); b <- rep(rep(c("x","y"),each=2),2)
z <- c(1,2,2,4,3,4,4,7); fit <- lm(z~a+b)
f_stat <- function(v) unname(anova(lm(v~a*b))[3,"F value"])
threshold <- f_stat(z)
null <- apply(expand.grid(rep(list(c(FALSE,TRUE)),4)),1,function(mask) {
  perm <- 1:8
  for(i in which(mask)) perm[c(i,i+4)] <- c(i+4,i)
  f_stat(fitted(fit) + residuals(fit)[perm])
})
add("anova_two_way","r-restricted-freedman-lane",list(y=z,a=a,b=b,strata=rep(letters[1:4],2),permutations=99L,seed=9L),
    list(interaction_permutation.p_value=mean(null>=threshold-1e-12),interaction_permutation.permutations=16))
x <- c(0,1,0,1,2,0,2,1); z <- c(0,1,2,1,0,1,2,2)
D <- cbind(x,z)
trials <- rep(8L,length(x)); obs <- c(2,4,5,3,6,4,6,7)
q <- glm(cbind(obs,trials-obs)~x+z,family=binomial())
add("glm","r-binomial-multiple-design",list(x=rows(D),y=obs,trials=trials,family="binomial",response="counts"),
    list(coefficients=vec(coef(q)),fitted=vec(fitted(q)),deviance=deviance(q),aic=AIC(q)),1e-8)
q <- glm(obs~x+z,family=poisson())
add("glm","r-poisson-multiple-design",list(x=rows(D),y=obs,family="poisson"),
    list(coefficients=vec(coef(q)),fitted=vec(fitted(q)),deviance=deviance(q),aic=AIC(q)),1e-8)
q <- glm(obs~x+z,family=Gamma(link="log"),control=glm.control(epsilon=1e-14))
mu <- fitted(q)
ll <- optimize(function(shape) sum(dgamma(obs,shape,scale=mu/shape,log=TRUE)),c(.01,1e4),maximum=TRUE,tol=1e-11)$objective
add("glm","r-gamma-profiled-shape",list(x=rows(D),y=obs,family="gamma",link="log"),
    list(coefficients=vec(coef(q)),deviance=deviance(q),log_likelihood=ll,aic=8-2*ll),8e-7)
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("ar1_regression", "mixture", "outlier_test")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/univariate/cycle2-univariate.r.json",cases,c("stats","survival","jsonlite"),
             "references/r/cycle2_univariate.R","Authoritative R statistics, linear model, nls, IRLS and risk-set comparators with fixed inputs.")
