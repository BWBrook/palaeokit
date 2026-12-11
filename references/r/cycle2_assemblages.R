source("references/r/oracle_helpers.R")
generator <- "references/r/cycle2_assemblages.R"
cases <- list()
add <- function(op, tag, x, args, fields, extra=list()) {
    calls <- list(list(id="x",op="counts",args=c(list(x=rows(x)),extra)),list(id="r",op=op,args=c(list(x="@x"),args)))
    ex <- lapply(names(fields),function(k) expect(paste0("r.",k),fields[[k]],atol=1e-11))
    cases[[length(cases)+1]] <<- case(tag,calls,ex,operation=op)
}
x <- matrix(c(1,0,1,0,1,1,1,1,0,0,0,1),4,byrow=TRUE)
p <- vegan::specpool(x)
add("incidence_richness","vegan-specpool",x,list(),list(jack1=p$jack1,jack2=p$jack2,bootstrap=p$boot))
counts <- matrix(c(2,3,0,1,0,4,3,1,1),3,byrow=TRUE)
h <- vegan::diversity(apply(counts,2,cumsum))
add("she","vegan-cumulative",counts,list(),list(table.shannon=vec(h)))
taxonomy <- data.frame(genus=factor(c("A","A","B")),family=factor(c("F","F","G")),row.names=c("a","b","c"))
raw <- matrix(c(4,2,3),1,dimnames=list(NULL,rownames(taxonomy)))
tax <- list(a=I(c("A","F")),b=I(c("A","F")),c=I(c("B","G")))
# The two hierarchy columns give identical splits here. Supply the explicit two distances to preserve all levels.
distances <- as.dist(matrix(c(0,1,3,1,0,3,3,3,0),3,dimnames=list(names(tax),names(tax))))
d <- vegan::taxondive(raw,distances)
add("taxonomic_distinctness","vegan-taxondive",raw,list(taxonomy=tax),list(table.delta=vec(d$D),table.delta_star=vec(d$Dstar),table.delta_plus=vec(d$Dplus)),list(taxa=I(names(tax))))
two <- matrix(c(12,2,1,6,7,4),2,byrow=TRUE)
vars <- apply(two,1,function(x){p<-x[x>0]/sum(x); (sum(p*log(p)^2)-sum(p*log(p))^2)/sum(x)+(length(p)-1)/(2*sum(x)^2)})
adj <- vegan::diversity(two)-(rowSums(two>0)-1)/(2*rowSums(two))
stat <- (adj[1]-adj[2])/sqrt(sum(vars))
df <- sum(vars)^2/sum(vars^2/rowSums(two))
add("diversity_test","r-hutcheson",two,list(method="hutcheson"),list(statistic=stat,p_value=2*pt(-abs(stat),df)))
v <- c(39,15,8,6,3,2,2,1,1,1)
fit <- lm(log(v)~seq_along(v))
add("sad_fit","r-log-rank",matrix(v,nrow=1),list(model="geometric"),list(parameters.ratio=exp(unname(coef(fit)[2]))))
alpha <- unname(vegan::fisherfit(v,tol=1e-13)$estimate)
p <- sum(v)/(sum(v)+alpha)
add("sad_fit","vegan-fisher",matrix(v,nrow=1),list(model="logseries"),list(parameters.alpha=alpha,parameters.x=p))
v <- c(7,3,2,1,1,1)
n <- sum(v); s <- length(v); f <- (n-1)/n
z <- qnorm(.975)
alpha <- unname(vegan::fisherfit(v,tol=1e-13)$estimate)
x <- n/(n+alpha)
fisher.sd <- sqrt(alpha*(log((2*n+alpha)/(n+alpha))-alpha*n/(n+alpha)^2))/(s/alpha-x)
# Three singletons and one doubleton in Colwell's two finite-sample Chao1 variance formulas.
unseen <- c(chao1_classic=f*9/2, chao1=f*3/2)
variance <- c(f*9/2+f^2*(27+81/4), f*3/2+f^2*(75/16+36/64))
spread <- exp(z*sqrt(log1p(variance/unseen^2)))
limits <- list(table.fisher_alpha_lower=vec(alpha-z*fisher.sd),table.fisher_alpha_upper=vec(alpha+z*fisher.sd))
for (j in seq_along(unseen)) {
    name <- names(unseen)[j]
    limits[[paste0("table.",name,"_lower")]] <- vec(s+unseen[j]/spread[j])
    limits[[paste0("table.",name,"_upper")]] <- vec(s+unseen[j]*spread[j])
}
add("diversity","fisher-chao-confidence",matrix(v,nrow=1),
    list(indices=I(c("fisher_alpha","chao1_classic","chao1")),ci=.95,interval="analytical"),limits)
cases <- lapply(cases, function(row) {
    if (row$operation %in% c("diversity_test")) row$evidence <- "shared-definition"
    row
})
write_oracle("oracles/diversity/cycle2-assemblages.r.json",cases,c("jsonlite","stats","vegan"),generator)
