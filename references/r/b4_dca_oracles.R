# Reproduce the frozen vegan 2.7-6 measurements used by the four-axis audit.
source("references/r/oracle_helpers.R")
set.seed(20261206)
gradient <- seq(0, 10, length.out = 16)
second <- runif(16, 0, 4)
optimum <- seq(-1, 11, length.out = 12)
second_optimum <- runif(12, 0, 4)
intensity <- outer(gradient, optimum, function(a, b) 12 * exp(-(a-b)^2/4)) *
             outer(second, second_optimum, function(a, b) exp(-(a-b)^2/6))
X <- matrix(rpois(length(intensity), intensity), nrow(intensity))
X <- cbind(X, 0, 0)
X[3, 13] <- 1
X[11:12, 14] <- c(2, 1)
X <- X[rowSums(X) > 0, colSums(X) > 0]
dimnames(X) <- list(paste0("s", seq_len(nrow(X))), paste0("t", seq_len(ncol(X))))
blocks <- X
blocks[1:8, 8:ncol(X)] <- 0
blocks[9:nrow(X), 1:7] <- 0
blocks <- blocks[rowSums(blocks) > 0, colSums(blocks) > 0]

measure <- function(id, m, downweight = FALSE, rescale = TRUE, segments = 26L, op = "counts") {
    d <- vegan::decorana(m, iweigh = as.integer(downweight), iresc = if (rescale) 4L else 0L, mk = segments)
    steps <- list(step("c", op, x = rows(m), samples = I(rownames(m)), taxa = I(colnames(m))),
                  step("r", "dca", x = "@c", dimensions = 4L, rescale = rescale,
                       downweight = downweight, segments = segments))
    ex <- list(expect("r.decorana_values", vec(d$evals.decorana), 0, 5e-6, "vegan eigen-residual stopping criterion"),
               expect("r.total_inertia", unname(d$totchi), 1e-10, 1e-12, "chi-square inertia from the weighted table"))
    if (downweight) ex <- c(ex, list(expect("r.taxon_weights", vec(d$v), 1e-9, 1e-12,
                                            "Hill's exact effective frequencies; vegan regularises squared sums by 1e-10")))
    result <- case(id, steps, ex)
    result$vegan <- list(sites = rows(d$rproj), species = rows(d$cproj), origin = vec(d$origin),
                         eigenvalues = vec(d$evals), additive_eigenvalues = vec(d$evals.ortho))
    result
}

cases <- list(measure("decorana-disconnected-blocks", blocks), measure("decorana-default", X),
              measure("decorana-downweight", X, downweight = TRUE), measure("decorana-no-rescaling", X, rescale = FALSE),
              measure("decorana-presence-absence-downweight", 1 * (X > 0), downweight = TRUE, segments = 40L,
                      op = "occurrences"))
write_oracle("oracles/ordination/b4-dca.r.json", cases, c("vegan", "jsonlite"), "references/r/b4_dca_oracles.R",
             "vegan::decorana. The four-axis test jointly aligns rproj and cproj about origin and compares all three spectra.",
             operation = "dca")
