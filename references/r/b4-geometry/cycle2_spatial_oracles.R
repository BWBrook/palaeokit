# Cycle 2 SPATIAL package: clark_evans tuples and torus edges (spatstat), ripley_k fractal slope (spatstat Kest + lm),
# quadrat_dispersion (vegan dispindmorisita), moran_correlogram (ncf correlog, ape Moran.I).
# Run from the repository root:  Rscript references/r/cycle2_spatial_oracles.R
source(file.path("references", "r", "oracle_helpers.R"))
suppressPackageStartupMessages({
  library(spatstat.geom); library(spatstat.explore); library(vegan); library(ncf); library(ape)
})
generator <- "references/r/cycle2_spatial_oracles.R"
out_dir <- file.path("oracles", "morphometrics")

# ---------------------------------------------------------------------------------------------------------------------
# clark_evans: the nine v1.0.0 tuples without a direct case, against spatstat clarkevans.test
set.seed(2024)
cx <- runif(40, 0, 12); cy <- runif(40, 0, 9)
cx[1:10] <- 4 + rnorm(10, sd = 0.5); cy[1:10] <- 5 + rnorm(10, sd = 0.5)
clu <- round(cbind(cx, cy), 6)
stopifnot(all(clu[, 1] > 0 & clu[, 1] < 12 & clu[, 2] > 0 & clu[, 2] < 9))
set.seed(7)
reg <- as.matrix(expand.grid(x = seq(0.6, 11.4, by = 1.8), y = seq(0.6, 8.4, by = 1.56)))
reg <- round(reg + matrix(runif(length(reg), -0.35, 0.35), ncol = 2), 6)
alt <- function(a) switch(a, two_sided = "two.sided", clustered = "clustered", regular = "regular")
ce_case <- function(id, m, window, wargs, correction, alternative) {
  X <- ppp(m[, 1], m[, 2], window = window)
  test <- clarkevans.test(X, correction = if (correction == "donnelly") "Donnelly" else "none", alternative = alt(alternative))
  case(id, list(step("r", "clark_evans", points = rows(m), window = wargs, correction = correction, alternative = alternative)), list(
    expect("r.statistic", unname(test$statistic), rtol = 1e-12, atol = 0, reason = "spatstat clarkevans.test statistic"),
    expect("r.p_value", test$p.value, rtol = 1e-9, atol = 1e-15, reason = "spatstat clarkevans.test asymptotic Z-test p"),
    expect("r.area", area(window), rtol = 1e-12, atol = 0, reason = "spatstat area.owin")), operation = "clark_evans")
}
rect <- owin(c(0, 12), c(0, 9)); rarg <- I(c(0, 12, 0, 9))
cbox <- owin(range(clu[, 1]), range(clu[, 2])); rbox <- owin(range(reg[, 1]), range(reg[, 2]))
chull <- convexhull.xy(clu[, 1], clu[, 2]); rhull <- convexhull.xy(reg[, 1], reg[, 2])
cases <- list(
  ce_case("spatstat-ce-bbox-donnelly-clustered", clu, cbox, "bounding_box", "donnelly", "clustered"),
  ce_case("spatstat-ce-rect-donnelly-regular", reg, rect, rarg, "donnelly", "regular"),
  ce_case("spatstat-ce-bbox-donnelly-regular", reg, rbox, "bounding_box", "donnelly", "regular"),
  ce_case("spatstat-ce-rect-donnelly-two", clu, rect, rarg, "donnelly", "two_sided"),
  ce_case("spatstat-ce-rect-none-clustered", clu, rect, rarg, "none", "clustered"),
  ce_case("spatstat-ce-bbox-none-clustered", clu, cbox, "bounding_box", "none", "clustered"),
  ce_case("spatstat-ce-hull-none-clustered", clu, chull, "convex_hull", "none", "clustered"),
  ce_case("spatstat-ce-bbox-none-regular", reg, rbox, "bounding_box", "none", "regular"),
  ce_case("spatstat-ce-hull-none-regular", reg, rhull, "convex_hull", "none", "regular"),
  ce_case("spatstat-ce-bbox-none-two-default", clu, cbox, "bounding_box", "none", "two_sided")
)

# clark_evans(correction="torus"): spatstat has no periodic Clark-Evans test. Nearest-neighbour distances are the row
# minima of spatstat pairdist(periodic = TRUE) (minimum-image distances to the other points; a point's own images are
# not its neighbours). Where every nearest-neighbour distance is below the shorter side this equals nndist on the
# 3 x 3 periodic replicate, which is checked. R, z and p then follow Clark & Evans (1954) with spatstat's SE.
torus_case <- function(id, m, bounds, wargs, alternative) {
  w <- bounds[2] - bounds[1]; h <- bounds[4] - bounds[3]; n <- nrow(m)
  D <- pairdist(ppp(m[, 1], m[, 2], window = owin(bounds[1:2], bounds[3:4])), periodic = TRUE)
  diag(D) <- Inf
  nn <- apply(D, 1, min)
  if (max(nn) < min(w, h)) {
    shifts <- expand.grid(dx = c(0, -w, w), dy = c(0, -h, h))
    big <- do.call(rbind, lapply(seq_len(nrow(shifts)), function(k) sweep(m, 2, c(shifts$dx[k], shifts$dy[k]), "+")))
    X <- ppp(big[, 1], big[, 2], window = owin(c(bounds[1] - w, bounds[2] + w), c(bounds[3] - h, bounds[4] + h)))
    stopifnot(isTRUE(all.equal(nn, nndist(X)[seq_len(n)], tolerance = 1e-12)))
  }
  A <- w * h
  expected <- 1 / (2 * sqrt(n / A))
  R <- mean(nn) / expected
  se <- sqrt(((4 - pi) * A) / (4 * pi)) / n / expected
  z <- (R - 1) / se
  p <- switch(alternative, two_sided = 2 * pnorm(-abs(z)), clustered = pnorm(z), regular = pnorm(z, lower.tail = FALSE))
  case(id, list(step("r", "clark_evans", points = rows(m), window = wargs, correction = "torus", alternative = alternative)), list(
    expect("r.nearest_neighbour_distances", vec(nn), rtol = 1e-12, atol = 1e-14, reason = "spatstat pairdist(periodic = TRUE) row minima"),
    expect("r.statistic", R, rtol = 1e-12, atol = 0, reason = "mean periodic nearest-neighbour distance / Poisson expectation"),
    expect("r.z", z, rtol = 1e-10, atol = 1e-12, reason = "Clark-Evans z with spatstat's SE constant"),
    expect("r.p_value", p, rtol = 1e-9, atol = 1e-15, reason = "R pnorm")), operation = "clark_evans")
}
bb <- function(m) c(range(m[, 1]), range(m[, 2]))
cases <- c(cases, list(
  torus_case("spatstat-ce-rect-torus-two", clu, c(0, 12, 0, 9), rarg, "two_sided"),
  torus_case("spatstat-ce-rect-torus-clustered", clu, c(0, 12, 0, 9), rarg, "clustered"),
  torus_case("spatstat-ce-rect-torus-regular", reg, c(0, 12, 0, 9), rarg, "regular"),
  torus_case("spatstat-ce-bbox-torus-two", clu, bb(clu), "bounding_box", "two_sided"),
  torus_case("spatstat-ce-bbox-torus-clustered", clu, bb(clu), "bounding_box", "clustered"),
  torus_case("spatstat-ce-bbox-torus-regular", reg, bb(reg), "bounding_box", "regular"),
  torus_case("spatstat-ce-thin-torus-two", rbind(c(0, 0.5), c(1, 0), c(2.5, 1), c(4, 0.3)), c(0, 4, 0, 1), "bounding_box",
             "two_sided")
))
write_oracle(file.path(out_dir, "clark_evans-cycle2.r.json"), cases, c("spatstat.explore", "spatstat.geom"), generator,
             note = paste("spatstat clarkevans.test for the nine v1.0.0 tuples (convex hulls from convexhull.xy); torus edges",
                          "from spatstat pairdist(periodic = TRUE) with a point's own images excluded (equal to nndist on the",
                          "3 x 3 replicate where checked), with R, z and p evaluated from Clark & Evans (1954)."))

# ---------------------------------------------------------------------------------------------------------------------
# ripley_k(fractal_range=...): least-squares slope of log K on log r over the stated radii, K from spatstat Kest.
set.seed(31)
fx <- round(c(runif(30, 0, 10), 7 + rnorm(20, sd = 0.6)), 6); fy <- round(c(runif(30, 0, 8), 3 + rnorm(20, sd = 0.6)), 6)
stopifnot(all(fx > 0 & fx < 10 & fy > 0 & fy < 8))
FX <- ppp(fx, fy, window = owin(c(0, 10), c(0, 8)))
fradii <- seq(0, 2, by = 0.125)
fk <- Kest(FX, r = fradii, correction = c("none", "border", "isotropic"))
frac_case <- function(id, correction, column, range) {
  K <- fk[[column]]
  use <- fradii >= range[1] & fradii <= range[2] & fradii > 0 & K > 0
  slope <- unname(coef(lm(log(K[use]) ~ log(fradii[use])))[2])
  case(id, list(step("r", "ripley_k", points = rows(cbind(fx, fy)), radii = vec(fradii), window = I(c(0, 10, 0, 8)),
                     correction = correction, simulations = 0, fractal_range = I(range))), list(
    expect("r.fractal_dimension", slope, rtol = 1e-9, atol = 0, reason = "lm slope of log Kest on log r"),
    expect("r.fractal_radii", sum(use), compare = "exact"),
    expect("r.K", vec(K), rtol = 1e-10, atol = 1e-12, reason = paste0("spatstat Kest correction '", column, "'"))),
    operation = "ripley_k")
}
fcases <- list(
  frac_case("spatstat-kest-fractal-isotropic", "isotropic", "iso", c(0.25, 1.5)),
  frac_case("spatstat-kest-fractal-border", "border", "border", c(0.5, 2)),
  frac_case("spatstat-kest-fractal-none", "none", "un", c(0, 1))
)
write_oracle(file.path(out_dir, "ripley_k-fractal.r.json"), fcases, c("spatstat.explore", "spatstat.geom"), generator,
             note = "Fractal dimension: base-R lm slope of log(K) on log(r) over the stated radii (r > 0, K > 0), K from spatstat Kest.")

# ---------------------------------------------------------------------------------------------------------------------
# quadrat_dispersion against vegan dispindmorisita (Morisita index, clumped and uniform indices, Smith-Gill index,
# upper-tail chi-squared p). The other tails are pchisq of the same statistic.
quad <- cbind(clumped = c(0, 0, 14, 1, 0, 9, 0, 0, 2, 0, 11, 0),
              mild = c(3, 1, 4, 2, 6, 0, 3, 5, 1, 2, 4, 3),
              even = c(3, 4, 3, 4, 3, 3, 4, 3, 4, 3, 3, 4),
              spaced = c(2, 3, 2, 3, 3, 2, 2, 3, 2, 3, 2, 2),
              subrandom = c(1, 3, 5, 2, 4, 3, 3, 2, 4, 5, 1, 3))
mor <- dispindmorisita(quad)
qcases <- list()
for (j in seq_len(ncol(quad))) {
  x <- quad[, j]; n <- length(x); N <- sum(x)
  stat <- mor$imor[j] * (N - 1) + n - N
  for (a in c("clustered", "regular", "two_sided")) {
    p <- switch(a, clustered = mor$pchisq[j], regular = pchisq(stat, n - 1),
                two_sided = min(1, 2 * min(pchisq(stat, n - 1), pchisq(stat, n - 1, lower.tail = FALSE))))
    qcases[[length(qcases) + 1]] <- case(paste0("vegan-morisita-", colnames(quad)[j], "-", a),
      list(step("r", "quadrat_dispersion", counts = vec(x), alternative = a)), list(
        expect("r.index", mor$imor[j], reason = "vegan dispindmorisita imor"),
        expect("r.clumped_index", mor$mclu[j], rtol = 1e-10, reason = "vegan mclu (qchisq)"),
        expect("r.uniform_index", mor$muni[j], rtol = 1e-10, reason = "vegan muni (qchisq)"),
        expect("r.standardized_index", mor$imst[j], rtol = 1e-10, reason = "vegan imst"),
        expect("r.statistic", stat, rtol = 1e-12, reason = "imor (N - 1) + n - N"),
        expect("r.p_value", p, rtol = 1e-9, atol = 1e-300, reason = if (a == "clustered") "vegan pchisq" else "R pchisq")),
      operation = "quadrat_dispersion")
  }
}
write_oracle(file.path(out_dir, "quadrat_dispersion.r.json"), qcases, c("vegan"), generator,
             note = "vegan dispindmorisita (crit = 0.05); lower and two-sided tails from pchisq of imor (N - 1) + n - N.")

# ---------------------------------------------------------------------------------------------------------------------
# moran_correlogram. ncf correlog averages products of population-standardised values over the unordered pairs in
# each class (ceiling(d / increment)), which equals the binary-weight Moran's I of Legendre & Legendre (1998).
# ape Moran.I row-standardises its weights, so it equals the binary-weight I (and gives the same randomisation
# variance) only when every point has the same number of partners in the class: points on a regular polygon.
set.seed(17)
mx <- round(runif(24, 0, 10), 6); my <- round(runif(24, 0, 10), 6)
mz <- round(mx + 0.5 * my + rnorm(24, sd = 2), 6)
inc <- 2.5
md <- as.matrix(dist(cbind(mx, my)))
dd <- md[lower.tri(md)]
stopifnot(min(abs(dd / inc - round(dd / inc))) > 1e-6)
nk <- ceiling(max(dd) / inc)
mcases <- list()
cg <- correlog(mx, my, mz, increment = inc, resamp = 0, quiet = TRUE)
stopifnot(identical(names(cg$correlation), as.character(seq_len(nk))))
mcases[[1]] <- case("ncf-correlog-irregular", list(
  step("r", "moran_correlogram", points = rows(cbind(mx, my)), values = vec(mz), classes = vec(seq(0, nk * inc, by = inc)))), list(
  expect("r.table.I", vec(cg$correlation), rtol = 1e-10, atol = 1e-12, reason = "ncf correlog class means of standardised products"),
  expect("r.table.pairs", vec(cg$n), compare = "exact"),
  expect("r.table.mean_distance", vec(cg$mean.of.class), rtol = 1e-12, atol = 0, reason = "ncf mean.of.class")),
  operation = "moran_correlogram")
cg2 <- correlog(mx, my, mz, increment = max(dd) / 5, resamp = 0, quiet = TRUE)
stopifnot(length(cg2$correlation) == 5)
mcases[[2]] <- case("ncf-correlog-five-classes", list(
  step("r", "moran_correlogram", points = rows(cbind(mx, my)), values = vec(mz), classes = 5)), list(
  expect("r.table.I", vec(cg2$correlation), rtol = 1e-10, atol = 1e-12, reason = "ncf correlog, increment = max distance / 5"),
  expect("r.table.pairs", vec(cg2$n), compare = "exact")), operation = "moran_correlogram")

polygon <- function(n) cbind(cos(2 * pi * (0:(n - 1)) / n), sin(2 * pi * (0:(n - 1)) / n))
ape_case <- function(id, n, z, breaks, alternative, as_distance = FALSE) {
  P <- polygon(n); D <- as.matrix(dist(P))
  cls <- matrix(findInterval(D, breaks, left.open = TRUE), n)
  res <- lapply(seq_len(length(breaks) - 1), function(k) {
    w <- (cls == k) * 1; diag(w) <- 0
    Moran.I(z, w, alternative = switch(alternative, two_sided = "two.sided", positive = "greater", negative = "less"))
  })
  points <- if (as_distance) "@d" else rows(P)
  steps <- list(step("r", "moran_correlogram", points = points, values = vec(z), classes = vec(breaks), alternative = alternative))
  if (as_distance) steps <- c(list(step("d", "as_distance", x = rows(D))), steps)
  case(id, steps, list(
    expect("r.table.I", vec(sapply(res, `[[`, "observed")), rtol = 1e-10, atol = 1e-12, reason = "ape Moran.I, equal in-class degree"),
    expect("r.table.expected", vec(sapply(res, `[[`, "expected")), rtol = 1e-12, atol = 0, reason = "ape -1/(n - 1)"),
    expect("r.table.variance", vec(sapply(res, `[[`, "sd")^2), rtol = 1e-10, atol = 1e-14, reason = "ape Moran.I randomisation variance"),
    expect("r.table.p_value", vec(sapply(res, `[[`, "p.value")), rtol = 1e-9, atol = 1e-15, reason = "ape normal p")),
    operation = "moran_correlogram")
}
mcases <- c(mcases, list(
  ape_case("ape-heptagon-two", 7, c(2.1, 3.4, 1.0, 5.5, 4.2, 0.3, 2.8), c(0, 1.2, 1.8, 2.1), "two_sided"),
  ape_case("ape-heptagon-positive", 7, c(1, 2, 3, 4, 3, 2, 1.5), c(0, 1.2, 1.8, 2.1), "positive"),
  ape_case("ape-octagon-negative", 8, c(5, 1, 6, 2, 7, 1, 4, 0), c(0, 1, 1.6, 1.9, 2.1), "negative"),
  ape_case("ape-nonagon-distance-two", 9, c(3, 1, 4, 1, 5, 9, 2, 6, 5), c(0, 0.8, 1.5, 1.8, 2.0), "two_sided", TRUE)
))
write_oracle(file.path(out_dir, "moran_correlogram.r.json"), mcases, c("ncf", "ape"), generator,
             note = paste("ncf correlog (resamp = 0) for Moran's I by class on irregular points; ape Moran.I for I, expectation,",
                          "randomisation variance and normal p on regular polygons, where every point has equal in-class degree",
                          "so ape's row standardisation leaves the binary-weight statistic unchanged."))
