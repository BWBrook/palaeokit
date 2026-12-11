source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_data.R"
cases <- list()
check <- function(op, id, a, args, expected) {
  cases[[length(cases)+1L]] <<- case(id, list(step("x","measurements",x=rows(a)),
    list(id="r",op=op,args=c(list(x="@x"),args))), list(expect("r.values",rows(expected),atol=1e-11)),operation=op)
}
a <- matrix(c(2,3,7,5,8,4,9,5,12),3,byrow=TRUE)
check("log10","r-log10",a,list(),log10(a))
check("detrend","r-lm",a,list(),lm(a ~ seq_len(nrow(a)))$residuals)
check("alr","r-alr",a,list(),log(a[,-3]/a[,3]))
h <- contr.helmert(3)
check("ilr","r-helmert",a,list(),-log(a) %*% sweep(h,2,sqrt(colSums(h^2)),"/"))
a[2,1] <- 0
r <- t(apply(a,1,function(x) {z <- x==0; c <- sum(x); x[z] <- 1; x[!z] <- x[!z]*(c-sum(z))/c; x}))
check("replace_zeros","r-simplex",a,list(delta=1),r)
y <- c(1,2,3,8,19,24,41)
for (method in c("ml","shapiro_wilk")) {
  transformed <- function(l) if(abs(l)<1e-12) log(y) else expm1(l*log(y))/l
  obj <- if(method=="ml") function(l) -length(y)/2*log(mean((transformed(l)-mean(transformed(l)))^2))+(l-1)*sum(log(y)) else function(l) unname(shapiro.test(transformed(l))$statistic)
  fit <- optimize(obj,c(-4,4),maximum=TRUE,tol=1e-10)$maximum
  cases[[length(cases)+1L]] <- case(paste("r-boxcox",method),list(step("x","measurements",x=rows(matrix(y))),step("r","box_cox",x="@x",method=method)),
    list(expect("r.attrs.powers",vec(fit),rtol=2e-7,atol=2e-7,reason="independent Brent searches with shallow objective curvature")),operation="box_cox")
}
cases[[length(cases)+1L]] <- case("r-interp-linear",list(step("r","interpolate_series",x=vec(y),t=vec(1:7),new_t=vec(c(2.25,4.5)))),
       list(expect("r.values",vec(approx(1:7,y,c(2.25,4.5))$y))),operation="interpolate_series")
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("alr", "ilr", "replace_zeros")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/data/cycle2-transforms.r.json", cases, c("stats","jsonlite"), generator)
