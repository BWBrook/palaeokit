# Direct IKFA checks against the pinned rioja. Retain exactly two axes
# before rotation in each fit. Refit manually for every held-out row.
source("references/r/oracle_helpers.R")
set.seed(1591)
tr <- matrix(sample(1:80,90,replace=TRUE),ncol=5)
env <- round(rnorm(18),3)
query <- matrix(sample(1:40,15,replace=TRUE),ncol=5)
dimnames(tr) <- list(letters[1:nrow(tr)],LETTERS[1:5])
colnames(query) <- colnames(tr)
checks <- list()
for(m in c("linear","quadratic")) {
    estimate <- function(index) {
        result <- rioja::IKFA(tr[index,,drop=FALSE],env[index],nFact=2,IsPoly=m=="quadratic")
        stopifnot(result$nFact==2,result$IsPoly==(m=="quadratic"))
        result
    }
    o <- estimate(seq_along(env))
    pred <- predict(o,query)$fit[,2]
    # Batch predictions. The single-row quadratic prediction path in
    # rioja 1.0-7 fails a dimension check. Hold out only the indexed row.
    cv <- sapply(seq_along(env), function(i) predict(estimate(-i),rbind(tr[i,,drop=FALSE],query))$fit[1,2])
    cmp <- function(path,value) expect(paste0("f.",path),vec(value),rtol=1e-9,atol=1e-9,
                     reason="Rotated two-factor model. Independent eigensolver and regression coefficients.")
    checks[[length(checks)+1]] <- case(paste0("ikfa-",m),list(step("f","imbrie_kipp",training=rows(tr),
          environment=vec(env),fossil=rows(query),factors=2,model=m)),
          list(cmp("training.predicted",o$fitted.values[,2]),cmp("training.predicted_cv",cv),
               cmp("fossil.predicted",pred)),"imbrie_kipp")
}
generator <- "references/r/cycle3_ikfa_oracles.R"
write_oracle("oracles/calibration/rioja_ikfa.r.json",checks,c("rioja","stats","jsonlite"),
             generator,"rioja::IKFA with nFact=2, IsPoly explicit and predict on separate LOO refits.")
write_oracle("oracles/ordination/rioja_ikfa.r.json",list(
    case("ikfa-communalities",list(step("q","cabfac",x=rows(tr),factors=2)),
       list(expect("q.communalities.communality",vec(o$comm)),expect("q.eigenvalues",vec(o$eig$values))),"cabfac")),
       c("rioja","stats","jsonlite"),generator,"rioja::IKFA with nFact=2. Invariant spectrum and communalities.")
