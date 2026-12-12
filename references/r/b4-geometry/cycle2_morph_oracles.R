# Cycle 2 MORPH package: Bookstein registration, size removal, multivariate allometry, thin-plate splines,
# shape regression, disparity and the 3-D / full-GPA procrustes upgrade, against shapes, Morpho, geomorph and base R.
# Run from the repository root:  Rscript references/r/cycle2_morph_oracles.R
# Writes oracles/morphometrics/{bookstein,remove_size,multivariate_allometry,tps,shape_regression,disparity,
# procrustes-cycle2}.r.json.
source(file.path("references", "r", "oracle_helpers.R"))
suppressPackageStartupMessages({ library(shapes); library(Morpho); library(geomorph) })
generator <- "references/r/cycle2_morph_oracles.R"
out_dir <- file.path("oracles", "morphometrics")
flat <- function(m) as.numeric(t(m))
rows_of <- function(lst) lapply(lst, function(m) I(flat(m)))
unit <- function(m) { c0 <- scale(m, scale = FALSE); attr(c0, "scaled:center") <- NULL; c0 / sqrt(sum(c0^2)) }
rot2 <- function(a) matrix(c(cos(a), sin(a), -sin(a), cos(a)), 2)
rot3 <- function(a, b, c) {
  rx <- matrix(c(1, 0, 0, 0, cos(a), sin(a), 0, -sin(a), cos(a)), 3)
  ry <- matrix(c(cos(b), 0, -sin(b), 0, 1, 0, sin(b), 0, cos(b)), 3)
  rz <- matrix(c(cos(c), sin(c), 0, -sin(c), cos(c), 0, 0, 0, 1), 3)
  rx %*% ry %*% rz
}
similar <- function(m, s, R, shift) t(t(s * m %*% R) + shift)
tie <- sqrt(.Machine$double.eps)
all_perms <- function(n) {
  if (n == 1) return(matrix(1L, 1, 1))
  sub <- all_perms(n - 1)
  do.call(rbind, lapply(seq_len(n), function(i) cbind(i, matrix(setdiff(seq_len(n), i)[sub], nrow(sub)))))
}
set.seed(20261206)

# ---------------------------------------------------------------------------------------------------------------------
# Procrustes: 3-D (procGPA scale = FALSE on unit-size configurations = partial GPA) and full GPA (procGPA scale = TRUE)
tangent_pca <- function(rot, m) {
  tan <- rot - (rot %*% flat(m)) %*% t(flat(m))
  pc <- prcomp(tan, center = TRUE, scale. = FALSE)
  ev <- pc$sdev^2
  keep <- ev > 1e-12 * max(ev)
  list(ev = ev[keep], scores = pc$x[, keep, drop = FALSE])
}
gpa_case <- function(id, spec, d, reflect, scale) {
  k <- nrow(spec[[1]])
  arr <- array(unlist(lapply(spec, unit)), c(k, d, length(spec)))
  gpa <- procGPA(arr, scale = scale, reflect = reflect, tol1 = 1e-14, tol2 = 1e-14, distances = TRUE, pcaoutput = FALSE)
  m <- gpa$mshape / sqrt(sum(gpa$mshape^2))
  rho <- sapply(seq_along(spec), function(i) riemdist(gpa$rotated[, , i], m, reflect = reflect))
  # The mirror cases must exercise reflection: the mirrored specimen lies closer once reflection is allowed.
  if (reflect) stopifnot(rho[length(spec)] < riemdist(arr[, , length(spec)], m, reflect = FALSE) - 0.1)
  rot <- t(sapply(seq_along(spec), function(i) {
    z <- gpa$rotated[, , i] / sqrt(sum(gpa$rotated[, , i]^2))
    flat(z) * (if (scale) cos(rho[i]) else 1)
  }))
  tp <- tangent_pca(rot, m)
  args <- list(id = "r", op = "procrustes", args = list(x = "@lm", reflection = reflect, tolerance = 1e-13,
                                                        scaling = if (scale) "full" else "partial"))
  lm_args <- list(x = rows_of(spec))
  if (d == 3) lm_args$dimensions <- 3
  case(id, list(list(id = "lm", op = "landmarks", args = lm_args), args), list(
    expect("r.distances.rho", rho, rtol = 1e-8, atol = 1e-11, reason = "shapes riemdist to the procGPA mean (tol1 = tol2 = 1e-14)"),
    expect("r.coordinates", rows(rot), compare = "gram", rtol = 1e-8, atol = 1e-11,
           reason = if (scale) "procGPA(scale = TRUE) unit-size rotations times cos(rho): the full Procrustes fits; Gram removes the common rotation"
                    else "procGPA(scale = FALSE) on unit-size configurations; Gram removes the common rotation"),
    expect("r.consensus", rows(m), compare = "gram", rtol = 1e-8, atol = 1e-11, reason = "procGPA mean shape at unit size"),
    expect("r.centroid_sizes.centroid_size", sapply(spec, centroid.size), reason = "shapes centroid.size"),
    expect("r.eigenvalues", tp$ev, rtol = 1e-6, atol = 1e-12, reason = "prcomp of tangent coordinates X(I - mm') from procGPA's alignment"),
    expect("r.scores", rows(tp$scores), compare = "column_sign", rtol = 1e-6, atol = 1e-8,
           reason = "prcomp scores up to axis sign; procGPA stops at its own convergence criterion")), operation = "procrustes")
}
base3 <- matrix(c(0, 0, 0, 3, 0.2, 0.1, 4, 2, 0.5, 2, 3.5, 1.5, -0.5, 2.2, 0.3, 1.5, 1, 2.5), ncol = 3, byrow = TRUE)
spec3 <- lapply(1:6, function(i) similar(base3 + matrix(rnorm(18, sd = 0.15), ncol = 3), runif(1, 0.5, 3),
                                         rot3(runif(1, -pi, pi), runif(1, -pi, pi), runif(1, -pi, pi)), rnorm(3, 0, 5)))
mirror3 <- c(spec3[1:4], list(spec3[[5]] %*% diag(c(-1, 1, 1))))
base2 <- matrix(c(0, 0, 3, 0.2, 4, 2, 2, 3.5, -0.5, 2.2), ncol = 2, byrow = TRUE)
spec2 <- lapply(1:7, function(i) similar(base2 + matrix(rnorm(10, sd = 0.2), ncol = 2), runif(1, 0.5, 3), rot2(runif(1, -pi, pi)), rnorm(2, 0, 5)))
mirror2 <- c(spec2[1:4], list(spec2[[5]] %*% diag(c(-1, 1))))
pcases <- list(
  gpa_case("shapes-procGPA-3d-partial", spec3, 3, FALSE, FALSE),
  gpa_case("shapes-procGPA-3d-partial-reflect", mirror3, 3, TRUE, FALSE),
  gpa_case("shapes-procGPA-3d-full", spec3, 3, FALSE, TRUE),
  gpa_case("shapes-procGPA-2d-full", spec2, 2, FALSE, TRUE),
  gpa_case("shapes-procGPA-2d-full-reflect", mirror2, 2, TRUE, TRUE),
  gpa_case("shapes-procGPA-3d-full-reflect", mirror3, 3, TRUE, TRUE))
write_oracle(file.path(out_dir, "procrustes-cycle2.r.json"), pcases, c("shapes"), generator,
             note = paste("shapes::procGPA on unit-size configurations: scale = FALSE is partial GPA, scale = TRUE full GPA (its",
                          "rotated output is rescaled to unit size; palaeokit's full fits are those times cos(rho), rho = riemdist to the",
                          "mean). Tangent PCA by prcomp from procGPA's alignment."))

# ---------------------------------------------------------------------------------------------------------------------
# Bookstein registration: shapes::bookstein2d puts the baseline at (-1/2, 0) and (1/2, 0); palaeokit at (0, 0) and (1, 0)
bspec <- lapply(1:4, function(i) base2 + matrix(rnorm(10, sd = 0.3), ncol = 2))
barr <- array(unlist(bspec), c(5, 2, 4))
book <- function(l1, l2) t(sapply(1:4, function(i) flat(sweep(bookstein2d(barr, l1, l2)$bshpv[, , i], 2, c(-0.5, 0)))))
bcases <- list(
  case("shapes-bookstein2d-default", list(step("lm", "landmarks", x = rows_of(bspec)), step("b", "bookstein", x = "@lm")), list(
    expect("b.values", lapply(1:4, function(i) rows(matrix(book(1, 2)[i, ], ncol = 2, byrow = TRUE))), rtol = 1e-12, atol = 1e-14,
           reason = "shapes bookstein2d(l1 = 1, l2 = 2) shifted by +1/2 in x"))),
  case("shapes-bookstein2d-baseline-3-1", list(step("lm", "landmarks", x = rows_of(bspec)),
                                               step("b", "bookstein", x = "@lm", baseline = list(`$tuple` = c(2, 0)))), list(
    expect("b.values", lapply(1:4, function(i) rows(matrix(book(3, 1)[i, ], ncol = 2, byrow = TRUE))), rtol = 1e-12, atol = 1e-14,
           reason = "shapes bookstein2d(l1 = 3, l2 = 1) shifted by +1/2 in x"))))
write_oracle(file.path(out_dir, "bookstein.r.json"), bcases, c("shapes"), generator, operation = "bookstein",
             note = "shapes::bookstein2d (bookstein.shpv: baseline at (-1/2, 0), (1/2, 0)); expected values shifted by (+1/2, 0).")

# ---------------------------------------------------------------------------------------------------------------------
# Remove size and multivariate allometry: prcomp and lm in base R (stats)
size <- exp(rnorm(9, 1, 0.5))
meas <- cbind(L = size, a = 0.6 * size^1.1 * exp(rnorm(9, 0, 0.04)), b = 0.3 * size^0.85 * exp(rnorm(9, 0, 0.05)),
              c = 1.2 * size * exp(rnorm(9, 0, 0.03)))
meas <- round(meas, 4)
pc1 <- function(X) { p <- prcomp(X); v <- p$rotation[, 1]; list(v = v * sign(sum(v)), ev = p$sdev^2) }
burnaby <- function(X) { a <- pc1(X); list(adj = X - (X %*% a$v) %*% t(a$v), v = a$v, explained = a$ev[1] / sum(a$ev)) }
iso <- burnaby(meas); allo <- burnaby(log(meas))
slopes <- sapply(2:4, function(j) coef(lm(log(meas[, j]) ~ log(meas[, 1])))[2])
elliott <- meas[, 2:4] * outer(mean(meas[, 1]) / meas[, 1], slopes, `^`)
rs <- function(id, method, adj, coef, explained) {
  ex <- list(expect("r.adjusted", rows(adj), rtol = 1e-10, atol = 1e-12, reason = "base R prcomp / lm and matrix algebra"),
             expect("r.coefficients.coefficient", vec(coef), rtol = 1e-10, atol = 1e-12, reason = "prcomp PC1 loadings (sign: positive sum) or lm slopes"))
  if (!is.null(explained)) ex[[3]] <- expect("r.explained", explained, rtol = 1e-10, atol = 0, reason = "prcomp sdev^2 share")
  case(id, list(step("m", "measurements", x = rows(meas), variables = colnames(meas)), step("r", "remove_size", x = "@m", method = method)), ex)
}
write_oracle(file.path(out_dir, "remove_size.r.json"), list(
  rs("stats-burnaby-isometric", "burnaby_isometric", iso$adj, iso$v, iso$explained),
  rs("stats-burnaby-allometric", "burnaby_allometric", allo$adj, allo$v, allo$explained),
  rs("stats-elliott", "elliott", elliott, slopes, NULL)), c("stats"), generator, operation = "remove_size",
  note = "Direct evaluation: prcomp(X) or prcomp(log X) PC1 projection X(I - vv'); Elliott slopes from lm(log M ~ log L).")
ma <- pc1(log(meas))
write_oracle(file.path(out_dir, "multivariate_allometry.r.json"), list(
  case("stats-prcomp-log", list(step("m", "measurements", x = rows(meas), variables = colnames(meas)),
                                step("r", "multivariate_allometry", x = "@m", n_boot = 0)), list(
    expect("r.coefficients.loading", vec(ma$v), rtol = 1e-10, atol = 1e-13, reason = "prcomp(log X) PC1, sign with positive sum"),
    expect("r.coefficients.coefficient", vec(ma$v / mean(ma$v)), rtol = 1e-10, atol = 0, reason = "loading / mean loading (PAST)"),
    expect("r.eigenvalues", vec(ma$ev), rtol = 1e-10, atol = 1e-16, reason = "prcomp sdev^2"),
    expect("r.explained", ma$ev[1] / sum(ma$ev), rtol = 1e-12, atol = 0, reason = "prcomp share")))),
  c("stats"), generator, operation = "multivariate_allometry", note = "Jolicoeur PC1 of log measurements by prcomp.")

# ---------------------------------------------------------------------------------------------------------------------
# Thin-plate spline: Morpho CreateL (lambda = 0) and tps3d, shapes bendingenergy; Jacobian by central differences of tps3d
tps_case <- function(id, src, tgt, g) {
  k <- nrow(src)
  L <- CreateL(src, lambda = 0, output = c("Lsubk", "Linv"))
  be <- as.matrix(L$Lsubk); Linv <- as.matrix(L$Linv)
  sol <- Linv %*% rbind(tgt, matrix(0, 3, 2))
  A <- sol[(k + 1):(k + 3), ]
  shp <- bendingenergy(src)
  e <- eigen(be, symmetric = TRUE)
  idx <- order(e$values)[4:k]
  vals <- e$values[idx]; vecs <- e$vectors[, idx, drop = FALSE]
  vecs <- sweep(vecs, 2, sign(vecs[cbind(apply(abs(vecs), 2, which.max), seq_along(idx))]), `*`)
  sc <- t(vecs) %*% tgt
  lo <- apply(src, 2, min); hi <- apply(src, 2, max); side <- 1.2 * max(hi - lo)
  ax <- seq(-side / 2, side / 2, length.out = g)
  nodes <- as.matrix(expand.grid(x = ax + (lo[1] + hi[1]) / 2, y = ax + (lo[2] + hi[2]) / 2))
  f <- function(p) tps3d(p, src, tgt, lambda = 0)
  h <- 1e-5
  jac <- function(p) lapply(seq_len(nrow(p)), function(i) {
    q <- p[i, , drop = FALSE]
    cbind(as.numeric(f(q + c(h, 0)) - f(q - c(h, 0))), as.numeric(f(q + c(0, h)) - f(q - c(0, h)))) / (2 * h)
  })
  jn <- jac(nodes); jl <- jac(src)
  sv <- t(sapply(jl, function(J) svd(J)$d))
  angle <- sapply(jl, function(J) { v <- svd(J)$v[, 1]; (atan2(v[2], v[1]) * 180 / pi) %% 180 })
  gt <- f(nodes)
  grid_target <- lapply(seq_len(g), function(i) rows(gt[(i - 1) * g + seq_len(g), ]))
  case(id, list(step("t", "tps", source = rows(src), target = rows(tgt), grid = g)), list(
    expect("t.bending_energy", sum(diag(t(tgt) %*% be %*% tgt)), rtol = 1e-10, atol = 1e-14, reason = "Morpho CreateL Lsubk, tr(Y' Be Y)"),
    expect("t.warp_eigenvalues", vec(sort(eigen(shp$gamma11, symmetric = TRUE)$values)[4:k]), rtol = 1e-8, atol = 1e-12,
           reason = "shapes bendingenergy gamma11 eigenvalues (same kernel r^2 log r^2)"),
    expect("t.principal_warps", rows(vecs), compare = "column_sign", rtol = 1e-8, atol = 1e-10, reason = "eigenvectors of Morpho Lsubk"),
    expect("t.partial_warps.x", vec(sc[, 1]), rtol = 1e-8, atol = 1e-10, reason = "E'Y with the largest loading of E positive"),
    expect("t.partial_warps.y", vec(sc[, 2]), rtol = 1e-8, atol = 1e-10, reason = "E'Y with the largest loading of E positive"),
    expect("t.partial_warps.energy", vec(vals * rowSums(sc^2)), rtol = 1e-8, atol = 1e-12, reason = "eigenvalue |score|^2"),
    expect("t.translation", vec(A[1, ]), rtol = 1e-9, atol = 1e-11, reason = "Morpho CreateL Linv applied to (Y, 0)"),
    expect("t.linear", rows(A[2:3, ]), rtol = 1e-9, atol = 1e-11, reason = "Morpho CreateL Linv applied to (Y, 0)"),
    expect("t.nonaffine", rows(tgt - cbind(1, src) %*% A), rtol = 1e-9, atol = 1e-11, reason = "target minus the affine part"),
    expect("t.grid_target", grid_target, rtol = 1e-9, atol = 1e-11, reason = "Morpho tps3d(lambda = 0) at the grid nodes"),
    expect("t.grid_expansion", lapply(seq_len(g), function(i) vec(sapply(jn[(i - 1) * g + seq_len(g)], det))), rtol = 1e-6, atol = 1e-8,
           reason = "central differences (h = 1e-5) of Morpho tps3d"),
    expect("t.landmark_strains.expansion", vec(sapply(jl, det)), rtol = 1e-6, atol = 1e-8, reason = "central differences (h = 1e-5) of tps3d"),
    expect("t.landmark_strains.major", vec(sv[, 1]), rtol = 1e-6, atol = 1e-8, reason = "singular values of the differenced Jacobian"),
    expect("t.landmark_strains.minor", vec(sv[, 2]), rtol = 1e-6, atol = 1e-8, reason = "singular values of the differenced Jacobian"),
    expect("t.landmark_strains.angle", vec(angle), rtol = 1e-5, atol = 1e-5, reason = "major right singular vector of the differenced Jacobian")),
    operation = "tps")
}
src6 <- matrix(c(0, 0, 3, 0.4, 4.2, 2.1, 2.3, 3.6, -0.4, 2.5, 1.6, 1.3), ncol = 2, byrow = TRUE)
tgt6 <- src6 %*% matrix(c(1.05, 0.1, -0.08, 0.95), 2) + matrix(c(0.1, -0.05, -0.2, 0.15, 0.3, -0.1, 0, 0.2, -0.15, 0, 0.12, 0.25), ncol = 2, byrow = TRUE)
src5 <- matrix(c(-1, -0.5, 1.2, -0.7, 1, 1.1, -0.9, 0.8, 0.1, 0.05), ncol = 2, byrow = TRUE)
tgt5 <- src5 + matrix(c(0, 0, 0.1, 0, 0, 0.05, 0, 0, 0.2, -0.15), ncol = 2, byrow = TRUE)
write_oracle(file.path(out_dir, "tps.r.json"), list(tps_case("morpho-shapes-tps-6", src6, tgt6, 7), tps_case("morpho-shapes-tps-5", src5, tgt5, 4)),
             c("Morpho", "shapes"), generator,
             note = paste("Morpho::CreateL(lambda = 0) gives L^-1 and the bending-energy matrix; Morpho::tps3d(lambda = 0) maps the",
                          "grid; shapes::bendingenergy gives the principal-warp eigenvalues; Jacobians by central differences of tps3d."))

# ---------------------------------------------------------------------------------------------------------------------
# Shape regression: tangent coordinates built from procGPA, geomorph procD.lm, Morpho CAC and RegScore, exact permutations
reg_case <- function(id, spec, d, covariate, cov_arg) {
  k <- nrow(spec[[1]]); n <- length(spec)
  arr <- array(unlist(lapply(spec, unit)), c(k, d, n))
  gpa <- procGPA(arr, scale = FALSE, reflect = FALSE, tol1 = 1e-14, tol2 = 1e-14, pcaoutput = FALSE)
  m <- gpa$mshape / sqrt(sum(gpa$mshape^2))
  rot <- t(sapply(seq_len(n), function(i) flat(gpa$rotated[, , i])))
  Y <- rot - (rot %*% flat(m)) %*% t(flat(m))
  s <- covariate
  fit <- procD.lm(Y ~ s, data = geomorph.data.frame(Y = Y, s = s), iter = 0, print.progress = FALSE)
  aov <- fit$aov.table
  sc <- s - mean(s); Yc <- scale(Y, scale = FALSE)
  ssm <- function(v) sum((t(Yc) %*% (v - mean(v)))^2) / sum(sc^2)
  obs <- ssm(s)
  perms <- all_perms(n)
  p_exact <- mean(apply(perms, 1, function(o) ssm(s[o])) / sum(Yc^2) >= obs / sum(Yc^2) - tie)
  cac <- CAC(Y, size = s)
  W <- cac$x - cac$sc
  rsc_ev <- svd(crossprod(W))$d / (n - 1)
  rsc_ev <- rsc_ev[rsc_ev > 1e-12 * sum(Yc^2) / (n - 1)]
  lm_args <- list(x = rows_of(spec))
  if (d == 3) lm_args$dimensions <- 3
  case(id, list(list(id = "lm", op = "landmarks", args = lm_args),
                step("r", "shape_regression", x = "@lm", covariate = cov_arg, permutations = 999)), list(
    expect("r.percent_predicted", 100 * aov$Rsq[1], rtol = 1e-8, atol = 1e-10, reason = "geomorph procD.lm Rsq x 100"),
    expect("r.statistic", aov$F[1], rtol = 1e-7, atol = 1e-10, reason = "geomorph procD.lm F"),
    expect("r.ss_model", aov$SS[1], rtol = 1e-8, atol = 1e-14, reason = "geomorph procD.lm SS"),
    expect("r.p_value", p_exact, rtol = 0, atol = 1e-12, reason = sprintf("complete enumeration of all %d orders in base R", nrow(perms))),
    expect("r.exact", TRUE, compare = "exact"),
    expect("r.scores.regression_score", vec(RegScore(lm(Y ~ s))), compare = "column_sign", rtol = 1e-7, atol = 1e-10,
           reason = "Morpho RegScore of lm(Y ~ s) (= Morpho CAC scores; tangent coordinates are centred)"),
    expect("r.residual_scores", rows(cac$RSCscores[, seq_along(rsc_ev), drop = FALSE]), compare = "column_sign", rtol = 1e-6, atol = 1e-9,
           reason = "Morpho CAC residual shape components (procGPA convergence limits agreement)"),
    expect("r.residual_eigenvalues", vec(rsc_ev), rtol = 1e-6, atol = 1e-14, reason = "Morpho CAC svd(crossprod(W))$d / (n - 1)")),
    operation = "shape_regression")
}
grow <- function(m, s) m + (s - 1) * 0.15 * cbind(m[, 2], matrix(0, nrow(m), ncol(m) - 1)) + matrix(rnorm(length(m), sd = 0.04), ncol = ncol(m))
cs <- c(1, 1.4, 1.9, 2.5, 2.8, 3.6)
rspec2 <- lapply(cs, function(s) similar(grow(base2, s) * s, 1, rot2(runif(1, -pi, pi)), rnorm(2)))
csize2 <- sapply(rspec2, centroid.size)
rspec3 <- lapply(cs[1:5], function(s) similar(grow(base3, s), s, rot3(runif(1, -1, 1), runif(1, -1, 1), runif(1, -1, 1)), rnorm(3)))
age <- c(2, 3.5, 3, 6, 7.5)
write_oracle(file.path(out_dir, "shape_regression.r.json"), list(
  reg_case("geomorph-morpho-2d-logcs", rspec2, 2, log(csize2), "log_centroid_size"),
  reg_case("geomorph-morpho-3d-covariate", rspec3, 3, age, vec(age))), c("shapes", "geomorph", "Morpho"), generator,
  note = paste("Tangent coordinates X(I - mm') from shapes::procGPA(scale = FALSE) on unit-size configurations; geomorph::procD.lm",
               "(iter = 0) for SS, Rsq and F; p by complete enumeration of all n! orders in base R; Morpho::RegScore and CAC."))

# ---------------------------------------------------------------------------------------------------------------------
# Disparity: base-R evaluation, geomorph morphol.disparity (Procrustes variance, divisor N), combn rarefaction
scores <- round(rbind(matrix(rnorm(14, 0, 1), ncol = 2), matrix(rnorm(12, 1, 2), ncol = 2)), 4)
colnames(scores) <- c("PC1", "PC2")
grp <- rep(c("a", "b"), c(7, 6))
metric_of <- function(X, metric) switch(metric,
  sum_variance = sum(apply(X, 2, var)), mean_variance = mean(apply(X, 2, var)),
  sum_range = sum(apply(X, 2, function(v) diff(range(v)))), mean_pairwise_distance = mean(dist(X)))
pv <- morphol.disparity(scores ~ grp, groups = ~grp, data = data.frame(grp = grp), iter = 0, print.progress = FALSE)
pv <- if (is.list(pv)) pv$Procrustes.var else pv
dcases <- lapply(c("sum_variance", "mean_variance", "sum_range", "mean_pairwise_distance"), function(metric) {
  ex <- list(expect("r.table.disparity", vec(sapply(c("a", "b"), function(g) metric_of(scores[grp == g, ], metric))),
                    rtol = 1e-12, atol = 1e-14, reason = "base R var, range and dist"))
  if (metric == "sum_variance")
    ex[[2]] <- expect("r.table.disparity", vec(pv[c("a", "b")] * c(7, 6) / c(6, 5)), rtol = 1e-10, atol = 0,
                      reason = "geomorph morphol.disparity Procrustes variance x N/(N - 1)")
  case(paste0("base-", metric), list(step("r", "disparity", x = rows(scores), groups = grp, metric = metric)), ex)
})
rare <- function(metric, r) {
  out <- lapply(c("a", "b"), function(g) {
    X <- scores[grp == g, ]
    v <- apply(combn(nrow(X), r), 2, function(i) metric_of(X[i, , drop = FALSE], metric))
    c(mean(v), quantile(v, c(0.025, 0.975), type = 7))
  })
  do.call(rbind, out)
}
for (metric in c("sum_range", "mean_pairwise_distance")) {
  rr <- rare(metric, 4)
  dcases[[length(dcases) + 1]] <- case(paste0("combn-rarefied-", metric),
    list(step("r", "disparity", x = rows(scores), groups = grp, metric = metric, rarefy = 4, n_boot = 100)), list(
      expect("r.table.mean", vec(rr[, 1]), rtol = 1e-12, atol = 1e-14, reason = "mean over all combn(n, 4) subsets"),
      expect("r.table.lower", vec(rr[, 2]), rtol = 1e-12, atol = 1e-14, reason = "quantile type 7 (= numpy linear)"),
      expect("r.table.upper", vec(rr[, 3]), rtol = 1e-12, atol = 1e-14, reason = "quantile type 7 (= numpy linear)"),
      expect("r.table.exact", list(TRUE, TRUE), compare = "exact")))
}
write_oracle(file.path(out_dir, "disparity.r.json"), dcases, c("geomorph"), generator, operation = "disparity",
             note = "Base-R var/range/dist per group; geomorph::morphol.disparity (sum(d)/N) rescaled by N/(N - 1); rarefaction by combn.")
