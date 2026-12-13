# Black-box independent enumeration via phangorn and ape. Run offline only.
source("references/r/oracle_helpers.R")
suppressPackageStartupMessages(library(phangorn))
set.seed(149)
stopifnot(versions(c("ape","phangorn")) == c("5.8.1","2.12.1"))
script <- "references/r/cycle3_cladistics_oracles.R"
x <- matrix(c(0,0,1,1,1, 0,0,0,1,1, 0,1,0,1,1), 5, 3,
            dimnames=list(letters[1:5], NULL))
tr <- phangorn::allTrees(5, rooted=FALSE, tip.label=rownames(x))
d <- phyDat(x, type="USER", levels=c("0","1"))
len <- parsimony(tr, d)
mpts <- tr[len == min(len)]
rt <- ape::root(tr, outgroup="a", resolve.root=TRUE)
dat <- step("x","characters",values=rows(x),taxa=rownames(x))
fit <- step("f","parsimony",x="@x")
out <- list(case("five-tips",list(dat, fit),list(
    expect("f.best_length",min(len)), expect("f.n_trees",length(mpts)),
    expect("f.ci",CI(mpts[[1]],d)), expect("f.ri",RI(mpts[[1]],d))), "parsimony"))
clades <- function(tree) {
    groups <- lapply(seq_len(tree$Nnode-1)+length(tree$tip.label)+1, function(v)
         sort(tree$tip.label[phangorn::Descendants(tree,v,type="tips")[[1]]]))
    groups[order(lengths(groups),sapply(groups,paste,collapse=" "))]
}
for (rule in c("strict","majority")) {
    cons <- ape::consensus(rt[len == min(len)], p=if(rule=="strict") 1 else .500001, rooted=TRUE)
    out <- c(out,list(case(paste0("ape-",rule),
        list(dat,fit,step("c","consensus",fit="@f",rule=rule)),
        list(expect("c.accepted",clades(cons),compare="exact")),"consensus")))
}
groups <- unique(do.call(c,lapply(rt[len == min(len)],clades)))
groups <- groups[lengths(groups)<4]
groups <- groups[order(lengths(groups),sapply(groups,paste,collapse=" "))]
decay <- sapply(groups,function(cl) min(len[!vapply(rt,function(t)
    ape::is.monophyletic(t,cl,rooted=TRUE),logical(1))])-min(len))
out <- c(out,list(case("constrained-length", list(dat,fit,step("b","bremer_support",fit="@f")),
    list(expect("b.members",groups,compare="exact"),expect("b.clades.decay",vec(decay))), "bremer_support")))
# Resampling complementary copies always tests the same split. Compute each
# vote from all 15 lengths. No assumption about Python/R draw stream equality.
z <- cbind(x[,2], 1-x[,2])
votes <- replicate(12, {
    sample.d <- phyDat(z[,sample(1:2,2,replace=TRUE)], type="USER", levels=c("0","1"))
    l <- parsimony(tr,sample.d)
    clades(ape::consensus(rt[l==min(l)], p=.500001, rooted=TRUE))
}, simplify=FALSE)
stopifnot(all(vapply(votes,identical,logical(1),votes[[1]])))
out <- c(out,list(case("resampled-invariant",
    list(step("m","characters",values=rows(z),taxa=rownames(z)),
         step("b","character_bootstrap",x="@m",replicates=12,seed=21)),
    list(expect("b.members",votes[[1]],compare="exact"),
         expect("b.clades.percent",vec(rep(100,length(votes[[1]]))))),"character_bootstrap")))
# Match named splits, never sorted support values. Independent bootstrap
# streams give a different binomial sampling error for each clade.
bootstrap <- function(id, input, groups, votes, n, model="matrix") {
    b <- ncol(votes)
    checks <- lapply(seq_along(groups), function(i) {
        p <- mean(votes[i,])
        se <- 100 * sqrt(p*(1-p)*(1/b+1/n))
        check <- expect("b.clades",100*p,rtol=0,atol=5*se+100/n,
                        reason="Five combined binomial SEs plus one vote for discreteness")
        check$row <- as.character(toJSON(sort(groups[[i]])))
        check$column <- "percent"
        check$r_votes <- sum(votes[i,])
        check$r_replicates <- b
        check$combined_se_percent <- se
        check
    })
    case(id,list(input,step("b","character_bootstrap",x="@x",model=model,replicates=n,seed=911)),
         checks,"character_bootstrap")
}
# Precompute each site's score on every possible tree. Majority requires
# strictly more than half of all optimal trees for this particular draw.
set.seed(873)
z <- x[,c(1,2,2,3)]
cost <- sapply(seq_len(ncol(z)),function(i)
    phangorn::parsimony(tr,phyDat(z[,i,drop=FALSE],type="USER",levels=c("0","1"))))
loss <- cost %*% rmultinom(8192,ncol(z),rep(1,ncol(z)))
best <- sweep(loss,2,apply(loss,2,min),"==")
groups <- list(c("c","d","e"),c("d","e"),c("b","d","e"))
present <- sapply(groups,function(g) vapply(rt,ape::is.monophyletic,logical(1),tips=g,reroot=FALSE))
votes <- sweep(2*crossprod(present,best),2,colSums(best),">")
stopifnot(all(rowMeans(votes)>0),all(rowMeans(votes)<1))
out <- c(out,list(bootstrap("five-tip-votes", step("x","characters",values=rows(z),taxa=rownames(z)),
                             groups,votes,2048)))
# Compare the two legacy matrices to an independent heuristic. Ordered cost
# is checked on the same Fitch topology. No claim that ratchet proves optimality.
set.seed(149)
hash <- c(paradoxididae="95326ccc641722b99c6db63bf0ab247d2936b5ed6c1362a37268b9681ca319a6",
          eutheria="6d04183b93b93176d45b498f71d6fed5d56244d63629f316f9a5d2081e66ba83")
for (id in names(hash)) {
    file <- file.path("benchmarks/past/legacy-data",paste0(id,".nex"))
    stopifnot(tools::sha256sum(file)[[1]]==hash[[id]])
    s <- readLines(file,warn=FALSE)
    begin <- grep("^ *matrix",s,ignore.case=TRUE)+1
    raw <- read.table(text=s[begin:(grep("^ *;",s)[1]-1)],row.names=1,colClasses="character")
    mat <- do.call(rbind,strsplit(apply(raw,1,paste,collapse=""),""))
    mat[mat=="N"] <- "?"
    data <- phyDat(mat,type="USER",levels=as.character(0:3),ambiguity="?")
    tree <- pratchet(data,trace=0,maxit=15,minit=5)
    input <- step("x","read_characters",source=list("$file"=file,sha256=hash[[id]]),outgroup=rownames(mat)[1])
    checks <- list(expect("f.best_length",parsimony(tree,data)))
    steps <- list(input,step("f","parsimony",x="@x",model="fitch",seed=7,
                        method=if(id=="eutheria") "tbr" else "branch_and_bound",replicates=3))
    if (id=="paradoxididae") {
        steps <- c(steps,list(step("w","parsimony",x="@x",model="wagner")))
        checks <- c(checks,list(expect("f.ci",CI(tree,data)),expect("f.ri",RI(tree,data)),
                 expect("w.best_length",parsimony(tree,data,method="sankoff",cost=abs(outer(0:3,0:3,"-"))))))
    }
    out <- c(out,list(case(id,steps,checks,"parsimony")))
    if (id=="paradoxididae") {
        # PAST Case 6. Root once on Elrathia to name the six original splits.
        # Refit each replicate independently. Enumerate on degenerate draws
        # for which the external branch-and-bound program cannot return a set.
        ref <- phangorn::bab(data,trace=0)
        stopifnot(length(ref)==1,phangorn::parsimony(ref,data)==42)
        groups <- clades(ape::root(ref[[1]],"Elrathia",resolve.root=TRUE))
        groups <- groups[lengths(groups)<8]
        stopifnot(length(groups)==6)
        set.seed(20261213)
        every <- NULL
        votes <- replicate(2048, {
            sample.d <- phyDat(mat[,sample.int(ncol(mat),replace=TRUE)],type="USER",
                               levels=as.character(0:3),ambiguity="?")
            trees <- tryCatch(phangorn::bab(sample.d,trace=0),error=function(e) NULL)
            if (!length(trees)) {
                if (is.null(every)) every <- phangorn::allTrees(9,rooted=FALSE,tip.label=rownames(mat))
                scores <- phangorn::parsimony(every,sample.d)
                trees <- every[scores==min(scores)]
            }
            if (inherits(trees,"phylo")) trees <- list(trees)
            vapply(groups,function(g) {
                held <- vapply(trees,ape::is.monophyletic,logical(1),tips=g,reroot=TRUE)
                sum(held)*2 > length(held)
            },logical(1))
        })
        case6 <- bootstrap("case6-votes",input,groups,votes,384,"fitch")
        # Probability of missing every column bearing an exclusive state
        # for this group. Tree support also depends on the other sites.
        inside <- rownames(mat) %in% c("Anopolenus","Centropleura","Clarella")
        marker <- apply(mat,2,function(column)
            !any(column=="?") && length(unique(column[inside]))==1 &&
            !any(column[!inside] %in% column[inside]))
        case6$marker_columns <- LETTERS[which(marker)]
        stopifnot(identical(case6$marker_columns,c("D","E","F","P","Q","T")))
        case6$miss_all_markers <- mean(!marker)^ncol(mat)
        out <- c(out,list(case6))
        set.seed(149)
    }
}
write_oracle("oracles/phylogenetics/cladistics.r.json",out,c("ape","phangorn","stats","jsonlite"),script,
             "Exhaustive five-tip scores, ape consensus and excluded-clade optima. Independent phangorn bootstrap votes on five tips and Case 6. Legacy files by SHA-256. Ratchet and Sankoff on its Fitch optimum.")
