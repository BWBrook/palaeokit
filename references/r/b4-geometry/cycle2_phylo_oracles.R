# Oracles for the phylogenetics package (read_newick, pic, pgls, phylo_rma). Run from the repository root:
#   Rscript references/r/cycle2_phylo_oracles.R
source("references/r/oracle_helpers.R")
suppressPackageStartupMessages({library(ape); library(phytools); library(phylolm); library(caper); library(nlme)})
gen <- "references/r/cycle2_phylo_oracles.R"
out <- "oracles/phylogenetics/"

# Ultrametric 12-tip tree (rcoal, seed 34, lengths rounded to 0.01) with interior ML lambda for every profile.
U12 <- "(((((E:0.02,I:0.02):0.03,F:0.05):0.03,D:0.08):0.73,((H:0.07,A:0.07):0.13,G:0.2):0.61):0.01,((((K:0.12,C:0.12):0.01,B:0.13):0.14,L:0.27):0.33,J:0.6):0.22);"
U12x <- c(E = -1.106, I = -0.65, F = -0.113, D = -0.815, H = 0.155, A = 0.127, G = 0.172, K = -0.022, C = -0.548, B = -0.628, L = -2.085, J = -1.841)
U12y <- c(E = -0.963, I = -0.116, F = 0.101, D = 0.396, H = -0.374, A = 0.233, G = 0.605, K = -0.721, C = -1.21, B = -1.038, L = -2.637, J = -1.085)
# Non-ultrametric 12-tip tree (rcoal, seed 18, rounded; one zero-length internal branch).
N12 <- "((((E:0.02,J:0.02):0,(B:0.01,A:0.01):0.01):1.04,(D:0.75,(I:0.07,L:0.07):0.69):0.31):0.03,((C:0.07,(H:0.02,G:0.02):0.05):0.26,(K:0.15,F:0.15):0.18):0.76);"
N12x <- c(E = 1.213, J = -0.715, B = 0.996, A = 0.913, D = -1.313, I = 0.394, L = 0.818, C = 0.725, H = 2.594, G = 1.64, K = 1.855, F = 1.174)
N12y <- c(E = 1.347, J = 0.139, B = 0.474, A = 0.759, D = -1.453, I = -0.407, L = -0.456, C = 0.943, H = 1.948, G = 1.334, K = 0.185, F = -0.028)
# Non-ultrametric 8-tip tree; its residual likelihood peaks at lambda = 0.
T8 <- "((((A:1,B:1):1.5,C:2.5):0.7,(D:0.9,E:0.9):2.3):0.4,((F:1.2,G:1.2):0.6,H:1.8):1.4);"
T8x <- c(A = 1.2, B = 0.8, C = 2.1, D = 3.4, E = 2.9, F = 0.3, G = 0.9, H = 1.7)
T8y <- c(A = 2.0, B = 1.9, C = 3.3, D = 5.1, E = 4.0, F = 1.1, G = 1.4, H = 2.2)
TOPO <- "((((A,B),C),(D,E)),((F,G),H));"
# Brownian data on U12 (seed 104) whose residual and joint likelihoods both peak at lambda = 1.
B12x <- c(E = -0.314, I = -0.181, F = -0.044, D = -0.259, H = 0.955, A = 0.991, G = 0.733, K = 1.311, C = 1.395, B = 0.989, L = 1.512, J = 0.218)
B12y <- c(E = 0.104, I = 0.178, F = 0.254, D = 0.026, H = 1.523, A = 1.066, G = 0.511, K = 0.708, C = 0.643, B = 0.376, L = 0.67, J = -0.926)

shuffle <- function(x) rev(names(x))   # data rows in an order different from the tips
xy_args <- function(x, y, extra = list()) {
  o <- shuffle(x)
  c(list(x = vec(x[o]), y = vec(y[o]), tree = "@t", labels = I(o)), extra)
}
run <- function(op, nw, x, y, extra = list()) list(step("t", "read_newick", source = nw), list(id = "r", op = op, args = xy_args(x, y, extra)))
tight <- function(path, value, rtol = 1e-9, atol = 1e-12, reason = "different linear algebra (eigendecomposition here, Cholesky or solve in R)")
  expect(path, value, rtol = rtol, atol = atol, reason = reason)
opt_reason <- "location of a smooth maximum: both optimisers stop within about sqrt(machine epsilon) in lambda"

# ---------------------------------------------------------------- read_newick
newick_cases <- list()
for (item in list(c("five-rooted", "(((A:0.5,B:1.5):1,C:2):0.25,(D:3,E:0):1.75);"),
                  c("eight-rooted", T8), c("u12-rooted", U12),
                  c("unrooted-trifurcation", "(A:1,B:2,(C:3,D:4):5);"),
                  c("rooted-polytomy-labels", "((A:1,B:2,C:0.5)x:1,(D:2,E:1)y:3);"))) {
  tr <- read.tree(text = item[2])
  m <- tr$Nnode + Ntip(tr)
  parent <- sapply(seq_len(m), function(i) if (i %in% tr$edge[, 2]) tr$edge[tr$edge[, 2] == i, 1] - 1 else -1)
  lengths <- lapply(seq_len(m), function(i) if (i %in% tr$edge[, 2]) tr$edge.length[tr$edge[, 2] == i] else NULL)
  ex <- list(expect("t.tips", I(tr$tip.label), compare = "exact"), expect("t.parent", I(as.integer(parent)), compare = "exact"),
             expect("t.lengths", lengths, compare = "exact"),
             expect("t.rooted", is.rooted(tr), compare = "exact"), expect("t.binary", is.binary(tr), compare = "exact"),
             expect("t.has_lengths", TRUE, compare = "exact"))
  ex <- lapply(ex, function(e) e[c("path", "value", "compare")])
  cs <- case(paste0("ape-", item[1]), list(step("t", "read_newick", source = item[2])), ex)
  cs$ape <- list(cophenetic = square(cophenetic.phylo(tr)[tr$tip.label, tr$tip.label]))
  if (is.rooted(tr)) cs$ape$vcv <- square(vcv.phylo(tr))
  newick_cases[[length(newick_cases) + 1]] <- cs
}
o <- list(class = "r", source = list(generator = gen, R = R.version.string, packages = versions("ape"),
          note = "Tips, parent links (ape node number - 1), branch lengths, rootedness and binarity from ape::read.tree. Each case's 'ape' key holds vcv.phylo (rooted trees) and cophenetic.phylo, compared in tests/test_cycle2_phylo.py because Tree.vcv() and Tree.patristic() are methods."),
          operation = "read_newick", pytest = I("tests/test_cycle2_phylo.py::test_read_newick_matrices_match_ape"), cases = newick_cases)
writeLines(toJSON(o, auto_unbox = TRUE, digits = I(17), pretty = TRUE, null = "null", na = "null"), paste0(out, "read_newick.r.json"))
cat("wrote read_newick.r.json\n")

# ---------------------------------------------------------------- pic
pic_case <- function(id, nw, x, y, unit = FALSE) {
  tr <- read.tree(text = nw)
  if (unit) tr <- compute.brlen(tr, 1)
  cx <- pic(x[tr$tip.label], tr, var.contrasts = TRUE); cy <- pic(y[tr$tip.label], tr)
  ax <- ace(x[tr$tip.label], tr, method = "pic")$ace; ay <- ace(y[tr$tip.label], tr, method = "pic")$ace
  fit <- summary(lm(cy ~ cx[, 1] - 1))
  ad <- function(c) cor.test(abs(c), sqrt(cx[, 2]))
  dx <- ad(cx[, 1]); dy <- ad(cy)
  co <- fit$coefficients
  pt <- function(path, value) expect(path, value, rtol = 1e-12, atol = 1e-14,
                                     reason = "double-precision arithmetic: the same pruning recursion and t distribution")
  case(id, run("pic", nw, x, y, if (unit) list(branch_lengths = "unit") else list()), list(
    pt("r.contrasts.x", vec(cx[, 1])), pt("r.contrasts.y", vec(cy)), pt("r.contrasts.variance", vec(cx[, 2])),
    pt("r.contrasts.x_node", vec(ax)), pt("r.contrasts.y_node", vec(ay)),
    pt("r.root.x", ax[[1]]), pt("r.root.y", ay[[1]]),
    pt("r.slope", co[1, 1]), pt("r.slope_se", co[1, 2]), pt("r.slope_test.t", co[1, 3]),
    pt("r.slope_test.p_value", co[1, 4]), pt("r.r_squared", fit$r.squared),
    pt("r.adequacy.x.correlation", unname(dx$estimate)), pt("r.adequacy.x.p_value", dx$p.value),
    pt("r.adequacy.y.correlation", unname(dy$estimate)), pt("r.adequacy.y.p_value", dy$p.value)))
}
write_oracle(paste0(out, "pic.r.json"), list(
  pic_case("ape-pic-eight-tips", T8, T8x, T8y), pic_case("ape-pic-u12", U12, U12x, U12y),
  pic_case("ape-pic-n12-zero-internal-branch", N12, N12x, N12y),
  pic_case("ape-pic-unit-lengths-topology-only", TOPO, T8x, T8y, unit = TRUE)),
  c("ape", "stats"), gen, operation = "pic",
  note = "Contrasts and their variances from ape::pic(var.contrasts = TRUE), nodal estimates from ape::ace(method = 'pic'), the contrast regression from lm(cy ~ cx - 1), Garland adequacy from cor.test(abs(contrast), sqrt(variance)). Rows are internal nodes in ape order (ape node number - 1 = palaeokit node number); data rows are passed in reverse tip order.")

# ---------------------------------------------------------------- pgls
dat <- function(x, y) data.frame(sp = names(x), x = unname(x), y = unname(y[names(x)]))
caper_fit <- function(tr, x, y, lam) {
  cd <- comparative.data(tr, dat(x, y), sp)
  pgls(y ~ x, cd, lambda = lam, bounds = list(lambda = c(0, 1), kappa = c(1e-6, 3), delta = c(1e-6, 3)))
}
coef_expect <- function(co, sigma2, ll, rtol = 1e-9, atol = 1e-12, reason = NULL) {
  r <- if (is.null(reason)) "different linear algebra (eigendecomposition here, Cholesky or solve in R)" else reason
  list(expect("r.intercept", co[1, 1], rtol, atol, r), expect("r.slope", co[2, 1], rtol, atol, r),
       expect("r.intercept_se", co[1, 2], rtol, atol, r), expect("r.slope_se", co[2, 2], rtol, atol, r),
       expect("r.intercept_test.t", co[1, 3], rtol, atol, r), expect("r.slope_test.t", co[2, 3], rtol, atol, r),
       expect("r.intercept_test.p_value", co[1, 4], max(rtol, 1e-8), atol, r), expect("r.slope_test.p_value", co[2, 4], max(rtol, 1e-8), atol, r),
       expect("r.sigma2", sigma2, rtol, atol, r), expect("r.log_likelihood", ll, rtol, atol, r))
}
pg <- list()
add <- function(cs) pg[[length(pg) + 1]] <<- cs
gls_pagel <- function(f, tr, d, lam, method = "ML", weighted = FALSE) {
  w <- if (weighted) varFixed(~h) else NULL
  d$h <- diag(vcv(tr))[d$sp]
  gls(f, data = d, correlation = corPagel(lam, tr, fixed = TRUE, form = ~sp), method = method, weights = w)
}
gls_summary <- function(tr, x, y, lam, weighted = FALSE) {
  d <- dat(x, y)
  reml <- gls_pagel(y ~ x, tr, d, lam, "REML", weighted); ml <- gls_pagel(y ~ x, tr, d, lam, "ML", weighted)
  co <- summary(reml)$tTable
  # gls models the correlation matrix; on an ultrametric tree of height h its sigma2 is h times the covariance-scale sigma2.
  list(co = co, sigma2 = reml$sigma^2 / (if (weighted) 1 else unname(diag(vcv(tr))[1])), ll = as.numeric(logLik(ml)))
}
# Default tuple (lam = 1.0): phylolm BM, caper lambda = 1 and nlme gls corBrownian on the ultrametric tree.
tr <- read.tree(text = U12)
f <- phylolm(y ~ x, data = `rownames<-`(dat(U12x, U12y), names(U12x)), phy = tr, model = "BM")
cf <- summary(caper_fit(tr, U12x, U12y, 1))
add(case("phylolm-bm-u12", run("pgls", U12, U12x, U12y),
         coef_expect(summary(f)$coefficients, cf$sigma^2, f$logLik)))
g <- gls_summary(tr, U12x, U12y, 1)
add(case("nlme-gls-corbrownian-u12", run("pgls", U12, U12x, U12y), coef_expect(g$co, g$sigma2, g$ll)))
tr <- read.tree(text = N12)
p <- caper_fit(tr, N12x, N12y, 1)
add(case("caper-pgls-lambda1-n12", run("pgls", N12, N12x, N12y), coef_expect(summary(p)$coefficients, summary(p)$sigma^2, as.numeric(logLik(p)))))
# Fixed lambda = 0.5 (float), 0 and 1 (the endpoints) on non-ultrametric trees: caper and gls with tip-variance weights.
for (lam in list(0.5, 0L, 1L)) {
  for (nm in c("T8", "N12")) {
    nw <- get(nm); x <- get(paste0(nm, "x")); y <- get(paste0(nm, "y")); tr <- read.tree(text = nw)
    p <- caper_fit(tr, x, y, lam)
    add(case(sprintf("caper-pgls-lambda%s-%s", lam, tolower(nm)), run("pgls", nw, x, y, list(lam = lam)),
             coef_expect(summary(p)$coefficients, summary(p)$sigma^2, as.numeric(logLik(p)))))
    g <- gls_summary(tr, x, y, lam, weighted = TRUE)
    add(case(sprintf("nlme-gls-pagel-varfixed-lambda%s-%s", lam, tolower(nm)), run("pgls", nw, x, y, list(lam = lam)),
             coef_expect(g$co, g$sigma2, g$ll)))
  }
}
# lambda = 0 is weighted least squares with weights 1 / tip depth.
tr <- read.tree(text = T8); d <- dat(T8x, T8y); d$w <- 1 / diag(vcv(tr))[d$sp]
wl <- lm(y ~ x, data = d, weights = w)
add(case("lm-weighted-lambda0-t8", run("pgls", T8, T8x, T8y, list(lam = 0L)),
         coef_expect(summary(wl)$coefficients, summary(wl)$sigma^2, as.numeric(logLik(wl)))))
# ML lambda and the four profiles on the ultrametric tree: nlme ML likelihoods, optimised with optimize(tol = 1e-12).
tr <- read.tree(text = U12); d <- dat(U12x, U12y)
llg <- function(f, l) as.numeric(logLik(gls_pagel(f, tr, d, l)))
X <- cbind(U12x, U12y); C <- vcv(tr)[names(U12x), names(U12x)]; n <- nrow(X)
# phytools evaluates the bivariate likelihood at R = S / (n - 1); the ML value at S / n differs by m (n log(n / (n - 1)) - 1) / 2.
llj <- function(l) as.numeric(phytools:::likMlambda(l, X, C)) + 2 * (n * log(n / (n - 1)) - 1) / 2
grid <- seq(0, 1, by = 0.01)
prof <- function(fun) {
  best <- optimize(fun, c(0, 1), maximum = TRUE, tol = 1e-12)
  ends <- c(fun(0), fun(1))
  if (max(ends) > best$objective) best <- list(maximum = c(0, 1)[which.max(ends)], objective = max(ends))
  best
}
targets <- list(x = function(l) llg(x ~ 1, l), y = function(l) llg(y ~ 1, l), joint = llj, residuals = function(l) llg(y ~ x, l))
ex <- list()
for (nm in names(targets)) {
  b <- prof(targets[[nm]])
  ex <- c(ex, list(expect(sprintf("r.profiles.%s.lam", nm), b$maximum, 0, 1e-6, opt_reason),
                   expect(sprintf("r.profiles.%s.log_likelihood", nm), b$objective, 1e-10, 0, "likelihood at a smooth maximum"),
                   expect(sprintf("r.profiles.%s.boundary", nm), FALSE, compare = "exact")[c("path", "value", "compare")],
                   tight(sprintf("r.profile.%s", nm), vec(sapply(grid, targets[[nm]])))))
  if (nm == "residuals") lam_hat <- b$maximum
}
g <- gls_summary(tr, U12x, U12y, lam_hat)
ex <- c(ex, list(expect("r.lam", lam_hat, 0, 1e-6, opt_reason), expect("r.lambda_boundary", FALSE, compare = "exact")[c("path", "value", "compare")]),
        coef_expect(g$co, g$sigma2, g$ll, rtol = 1e-6, atol = 1e-9, reason = "coefficients at an optimised lambda known to about 1e-7"))
add(case("nlme-ml-lambda-profiles-u12", run("pgls", U12, U12x, U12y, list(lam = "ml")), ex))
# ML lambda on the non-ultrametric tree: caper likelihoods; phylolm's lambda model as an independent optimiser.
tr <- read.tree(text = N12)
b <- prof(function(l) as.numeric(logLik(caper_fit(tr, N12x, N12y, l))))
p <- caper_fit(tr, N12x, N12y, b$maximum)
fl <- phylolm(y ~ x, data = `rownames<-`(dat(N12x, N12y), names(N12x)), phy = tr, model = "lambda", lower.bound = 0, upper.bound = 1)
add(case("caper-ml-lambda-n12", run("pgls", N12, N12x, N12y, list(lam = "ml")), c(
  list(expect("r.lam", b$maximum, 0, 1e-6, opt_reason), expect("r.profiles.residuals.log_likelihood", b$objective, 1e-10, 0, "likelihood at a smooth maximum")),
  coef_expect(summary(p)$coefficients, summary(p)$sigma^2, as.numeric(logLik(p)), rtol = 1e-6, atol = 1e-9, reason = "coefficients at an optimised lambda known to about 1e-7"))))
add(case("phylolm-lambda-n12", run("pgls", N12, N12x, N12y, list(lam = "ml")), list(
  expect("r.lam", fl$optpar, 0, 1e-4, "phylolm's optimiser stops at a looser tolerance than optimize(tol = 1e-12)"),
  expect("r.log_likelihood", fl$logLik, 1e-8, 0, "likelihood at a smooth maximum, phylolm optimiser tolerance"))))
# Boundary: the residual likelihood on T8 peaks at lambda = 0 (weighted least squares there).
tr <- read.tree(text = T8); d <- dat(T8x, T8y); d$w <- 1 / diag(vcv(tr))[d$sp]
b <- prof(function(l) as.numeric(logLik(caper_fit(tr, T8x, T8y, l))))
wl <- lm(y ~ x, data = d, weights = w)
add(case("boundary-ml-lambda0-t8", run("pgls", T8, T8x, T8y, list(lam = "ml")), c(
  list(expect("r.lam", b$maximum, 0, 0, "the endpoint is evaluated exactly"), expect("r.lambda_boundary", TRUE, compare = "exact")[c("path", "value", "compare")],
       expect("r.profiles.residuals.boundary", TRUE, compare = "exact")[c("path", "value", "compare")]),
  coef_expect(summary(wl)$coefficients, summary(wl)$sigma^2, as.numeric(logLik(wl))))))
# Upper boundary: on U12 with the B12 data the residual likelihood peaks at lambda = 1 (the Brownian fit there).
tr <- read.tree(text = U12); d <- dat(B12x, B12y)
b <- prof(function(l) as.numeric(logLik(gls_pagel(y ~ x, tr, d, l))))
f <- phylolm(y ~ x, data = `rownames<-`(d, d$sp), phy = tr, model = "BM")
cf <- summary(caper_fit(tr, B12x, B12y, 1))
add(case("boundary-ml-lambda1-u12", run("pgls", U12, B12x, B12y, list(lam = "ml")), c(
  list(expect("r.lam", b$maximum, 0, 0, "the endpoint is evaluated exactly"), expect("r.lambda_boundary", TRUE, compare = "exact")[c("path", "value", "compare")],
       expect("r.profiles.residuals.boundary", TRUE, compare = "exact")[c("path", "value", "compare")]),
  coef_expect(summary(f)$coefficients, cf$sigma^2, f$logLik))))
# Unit branch lengths on a topology-only tree: every lambda form.
tr <- compute.brlen(read.tree(text = TOPO), 1)
for (lam in list(NULL, 0L, 1L, 0.25)) {
  p <- caper_fit(tr, T8x, T8y, if (is.null(lam)) 1 else lam)
  add(case(sprintf("caper-unit-lengths-lambda%s", if (is.null(lam)) "default" else lam),
           run("pgls", TOPO, T8x, T8y, c(list(branch_lengths = "unit"), if (is.null(lam)) list() else list(lam = lam))),
           coef_expect(summary(p)$coefficients, summary(p)$sigma^2, as.numeric(logLik(p)))))
}
b <- prof(function(l) as.numeric(logLik(caper_fit(tr, T8x, T8y, l))))
add(case("caper-unit-lengths-ml", run("pgls", TOPO, T8x, T8y, list(branch_lengths = "unit", lam = "ml")), list(
  expect("r.lam", b$maximum, 0, 1e-6, opt_reason), expect("r.log_likelihood", b$objective, 1e-10, 0, "likelihood at a smooth maximum"))))
write_oracle(paste0(out, "pgls.r.json"), pg, c("ape", "nlme", "caper", "phylolm", "phytools", "stats"), gen, operation = "pgls",
             note = "phylolm::phylolm, caper::pgls, nlme::gls with ape::corPagel/corBrownian (weights = varFixed(~tip depth) on non-ultrametric trees, where gls otherwise models only the correlation) and weighted lm for lambda = 0. ML lambda by optimize(tol = 1e-12) over the comparator's likelihood with both endpoints evaluated; the joint profile uses phytools' bivariate likelihood shifted to the ML constant. Data rows are passed in reverse tip order.")

# ---------------------------------------------------------------- phylo_rma
rma_expect <- function(res, tr, lam, X, rtol = 1e-9, atol = 1e-12, reason = NULL) {
  r <- if (is.null(reason)) "different linear algebra (eigendecomposition here, solve in R)" else reason
  n <- nrow(X)
  a <- phyl.vcv(X, vcv(tr), lam)$alpha
  ll <- as.numeric(phytools:::likMlambda(lam, X, vcv(tr)[rownames(X), rownames(X)])) + 2 * (n * log(n / (n - 1)) - 1) / 2
  list(expect("r.slope", res$RMA.beta[2], rtol, atol, r), expect("r.intercept", res$RMA.beta[1], rtol, atol, r),
       expect("r.r_squared", unname(res$test["r2"]), rtol, atol, r), expect("r.covariance", rows(res$V), rtol, atol, r),
       expect("r.means.x", a[1], rtol, atol, r), expect("r.means.y", a[2], rtol, atol, r),
       expect("r.log_likelihood", ll, rtol, atol, r),
       expect("r.slope_test.statistic", unname(res$test["T"]), rtol, atol, r), expect("r.slope_test.df", unname(res$test["df"]), rtol, atol, r),
       expect("r.slope_test.p_value", unname(res$test["P"]), max(rtol, 1e-8), atol, r))
}
rm <- list()
for (spec in list(list("U12", NULL), list("N12", NULL), list("T8", NULL), list("N12", 0.5), list("U12", 0L), list("T8", 1L), list("N12", 0L))) {
  nm <- spec[[1]]; lam <- spec[[2]]
  nw <- get(nm); x <- get(paste0(nm, "x")); y <- get(paste0(nm, "y")); tr <- read.tree(text = nw)
  X <- cbind(x, y)
  res <- if (is.null(lam)) phyl.RMA(x, y, tr) else phyl.RMA(x, y, tr, method = "lambda", lambda = lam, fixed = TRUE)
  rm[[length(rm) + 1]] <- case(sprintf("phytools-phyl-rma-%s-lambda%s", tolower(nm), if (is.null(lam)) "default" else lam),
                               run("phylo_rma", nw, x, y, if (is.null(lam)) list() else list(lam = lam)),
                               rma_expect(res, tr, if (is.null(lam)) 1 else lam, X))
}
# Null slope 0.5 and a null of opposite sign (T = 0).
tr <- read.tree(text = U12); res <- phyl.RMA(U12x, U12y, tr, h0 = 0.5)
rm[[length(rm) + 1]] <- case("phytools-phyl-rma-u12-h0-half", run("phylo_rma", U12, U12x, U12y, list(null_slope = 0.5)),
                             rma_expect(res, tr, 1, cbind(U12x, U12y)))
res <- suppressWarnings(phyl.RMA(U12x, U12y, tr, h0 = -1))
rm[[length(rm) + 1]] <- case("phytools-phyl-rma-u12-h0-opposite-sign", run("phylo_rma", U12, U12x, U12y, list(null_slope = -1L)),
                             rma_expect(res, tr, 1, cbind(U12x, U12y)))
# ML lambda: phytools' bivariate likelihood optimised with optimize(tol = 1e-12), endpoints compared.
for (nm in c("U12", "N12")) {
  nw <- get(nm); x <- get(paste0(nm, "x")); y <- get(paste0(nm, "y")); tr <- read.tree(text = nw); X <- cbind(x, y)
  C <- vcv(tr)[names(x), names(x)]
  b <- prof(function(l) as.numeric(phytools:::likMlambda(l, X, C)))
  res <- phyl.RMA(x, y, tr, method = "lambda", lambda = b$maximum, fixed = TRUE)
  rm[[length(rm) + 1]] <- case(sprintf("phytools-phyl-rma-ml-%s", tolower(nm)), run("phylo_rma", nw, x, y, list(lam = "ml")),
                               c(list(expect("r.lam", b$maximum, 0, 1e-6, opt_reason),
                                      expect("r.lambda_boundary", b$maximum %in% c(0, 1), compare = "exact")[c("path", "value", "compare")]),
                                 rma_expect(res, tr, b$maximum, X, rtol = 1e-6, atol = 1e-9, reason = "values at an optimised lambda known to about 1e-7")))
}
# Upper boundary: the joint likelihood of the B12 data on U12 peaks at lambda = 1 (phyl.RMA's Brownian fit).
tr <- read.tree(text = U12); X <- cbind(B12x, B12y)
b <- prof(function(l) as.numeric(phytools:::likMlambda(l, X, vcv(tr)[names(B12x), names(B12x)])))
rm[[length(rm) + 1]] <- case("phytools-phyl-rma-ml-boundary-lambda1-u12", run("phylo_rma", U12, B12x, B12y, list(lam = "ml")),
                             c(list(expect("r.lam", b$maximum, 0, 0, "the endpoint is evaluated exactly"),
                                    expect("r.lambda_boundary", TRUE, compare = "exact")[c("path", "value", "compare")]),
                               rma_expect(phyl.RMA(B12x, B12y, tr), tr, 1, X)))
# Unit branch lengths on the topology-only tree.
tr <- compute.brlen(read.tree(text = TOPO), 1); X <- cbind(T8x, T8y)
for (lam in list(NULL, 0L, 1L, 0.25, "ml")) {
  l <- if (is.null(lam)) 1 else if (identical(lam, "ml")) prof(function(l) as.numeric(phytools:::likMlambda(l, X, vcv(tr)[names(T8x), names(T8x)])))$maximum else lam
  res <- phyl.RMA(T8x, T8y, tr, method = "lambda", lambda = l, fixed = TRUE)
  ok <- is.null(lam) || !identical(lam, "ml")
  rm[[length(rm) + 1]] <- case(sprintf("phytools-phyl-rma-unit-lengths-lambda%s", if (is.null(lam)) "default" else lam),
                               run("phylo_rma", TOPO, T8x, T8y, c(list(branch_lengths = "unit"), if (is.null(lam)) list() else list(lam = lam))),
                               c(if (ok) list() else list(expect("r.lam", l, 0, 1e-6, opt_reason)),
                                 rma_expect(res, tr, l, X, rtol = if (ok) 1e-9 else 1e-6, atol = if (ok) 1e-12 else 1e-9,
                                            reason = if (ok) NULL else "values at an optimised lambda known to about 1e-7")))
}
write_oracle(paste0(out, "phylo_rma.r.json"), rm, c("ape", "phytools"), gen, operation = "phylo_rma",
             note = "phytools::phyl.RMA (method = 'BM', or method = 'lambda' with fixed = TRUE at the given or optimised lambda); means from phytools::phyl.vcv; log-likelihood from phytools' likMlambda shifted by m (n log(n / (n - 1)) - 1) / 2 to the strict ML constant. ML lambda by optimize(tol = 1e-12) over likMlambda with both endpoints evaluated.")
