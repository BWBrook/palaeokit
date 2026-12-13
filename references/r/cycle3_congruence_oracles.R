# External numerical checks of Wills (1999) and Pol & Norell (2001).
# SCI is archived separately to distinguish the node-age inequalities.
source("references/r/oracle_helpers.R")
packages <- c("strap","geoscale","pbapply","ape","jsonlite")
stopifnot(unlist(versions(packages))==c("1.6.1","2.0.1","1.7.5","5.8.1","2.0.0"))
set.seed(147)
probe <- function(id, newick, fad) {
    names(fad) <- letters[seq_along(fad)]
    ages <- cbind(FAD=fad,LAD=fad-0.5)
    tree <- ape::read.tree(text=newick)
    invisible(capture.output(out <- suppressMessages(strap::StratPhyloCongruence(
        tree,ages,samp.perm=10,rand.perm=10,outgroup.taxon="a"))))
    observed <- out$input.tree.results
    fields <- c(mig="MIG",ger="GER",msm_star="MSM*",gmin="GMin",gmax="GMax")
    checks <- lapply(names(fields), function(k)
        expect(paste0("g.",k),observed[1,fields[[k]]],rtol=0,atol=1e-12))
    row <- case(id,list(step("t","read_newick",source=newick,rooted=TRUE),
                        step("g","stratigraphic_congruence",tree="@t",first=as.list(fad))),
                checks,"stratigraphic_congruence")
    row$strap_sci <- observed[1,"SCI"]
    row
}
ladder <- "(a,(b,(c,(d,e))));"
checks <- list(
    probe("fixed-root","(a,((b,c),(d,e)));",c(50,40,30,20,10)),
    probe("older-sisters",ladder,c(50,40,30,20,10)),
    probe("younger-sisters",ladder,c(10,20,30,40,50)),
    probe("root-tie",ladder,c(50,50,30,20,10)),
    probe("cherry-tie","(a,((b,c),(d,e)));",c(50,40,30,40,10)),
    probe("fractional","(a,((b,c),(d,(e,f))));",c(51.3,20.7,10.5,40.1,30.3,5.2))
)
stopifnot(max(abs(vapply(checks[1:5],function(r) r$strap_sci,0)-c(1,0,3,1,2)/3))<1e-12)
write_oracle("oracles/phylogenetics/congruence.r.json",checks,packages,
    "references/r/cycle3_congruence_oracles.R",
    "Fixed outgroup a. Only input.tree.results gap indices compared. Raw strap_sci includes ties and favours older internal nodes. See conventions.md.")
