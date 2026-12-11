# Cycle 2 (v1.1.0) CIRC package: circular and spherical statistics against R circular, base R and stats.
# Run from the repository root:  Rscript references/r/cycle2_circ_oracles.R
# Writes new files only: oracles/morphometrics/{watson_u2-axial,mardia_watson_wheeler,circular_correlation,
# circular_summary-upgrade,spherical_summary}.r.json. Never sources morphometrics_oracles.R (that would rewrite v1.0.0 oracles).
source(file.path("references", "r", "oracle_helpers.R"))
suppressPackageStartupMessages(library(circular))
generator <- "references/r/cycle2_circ_oracles.R"
out_dir <- file.path("oracles", "morphometrics")
deg <- function(x) x * 180 / pi
rad <- function(x) x * pi / 180
A1_base <- function(k) besselI(k, 1, expon.scaled = TRUE) / besselI(k, 0, expon.scaled = TRUE)
kappa_ml <- function(rbar) uniroot(function(k) A1_base(k) - rbar, c(1e-12, 1e5), tol = 1e-15, maxiter = 5000)$root
rbar_of <- function(theta) sqrt(sum(cos(theta))^2 + sum(sin(theta))^2) / length(theta)
mean_of <- function(theta) atan2(sum(sin(theta)), sum(cos(theta)))
mc_tol <- function(p, m_pk, m_r) 4 * sqrt(max(p * (1 - p), 1e-4) * (1 / (m_pk + 1) + 1 / m_r)) + 1 / (m_pk + 1)
circ <- function(theta) circular(theta, units = "radians", template = "none")

# ---------------------------------------------------------------------------------------------------------------------
# A. watson_u2 with axial = TRUE: the three tuples v1.0.0 left without a direct oracle.
u2_vonmises <- function(theta, k) {
  n <- length(theta)
  mu <- mean_of(theta)
  z <- sort(as.numeric(pvonmises(circ((theta - mu) %% (2 * pi)), circular(0), k)))
  i <- 1:n
  sum((z - (2 * i - 1) / (2 * n))^2) - n * (mean(z) - 0.5)^2 + 1 / (12 * n)
}
watson1_axial_case <- function(id, d, unit = "degrees", simulations = 999, m_r = 4000) {
  theta <- (2 * rad(d)) %% (2 * pi)
  stopifnot(!anyDuplicated(theta))
  n <- length(theta)
  k <- kappa_ml(rbar_of(theta))
  u2 <- u2_vonmises(theta, k)
  mu <- mean_of(theta)
  set.seed(6)
  sims <- replicate(m_r, { th <- as.numeric(rvonmises(n, circular(mu), k)) %% (2 * pi); u2_vonmises(th, kappa_ml(rbar_of(th))) })
  p <- mean(sims >= u2 - 1e-12)
  half <- (mu %% (2 * pi)) / 2
  arg <- if (unit == "degrees") d else rad(d)
  case(id, list(step("r", "watson_u2", x = vec(arg), unit = unit, axial = TRUE, simulations = simulations, seed = 3)), list(
    expect("r.statistic", u2, rtol = 1e-8, atol = 1e-10,
           reason = "U^2 of the doubled angles from circular pvonmises (series, tol 1e-20) at the exact ML kappa"),
    expect("r.kappa", k, rtol = 1e-9, atol = 0, reason = "base-R uniroot on the Bessel ratio, doubled angles"),
    expect("r.mean_direction", if (unit == "degrees") deg(half) else half, rtol = 1e-12, atol = 1e-12,
           reason = "half the circular mean direction of the doubled angles, reduced to [0, 180) or [0, pi)"),
    expect("r.p_value", p, rtol = 0, atol = mc_tol(p, simulations, m_r),
           reason = paste0("R parametric bootstrap on doubled angles (", m_r, " draws, circular rvonmises/pvonmises, exact ML refits); tolerance = 4 binomial SEs of both + 1/(m+1)"))),
    operation = "watson_u2")
}
watson2_axial_case <- function(id, x, y, unit = "radians") {
  rx <- (2 * rad(x)) %% (2 * pi); ry <- (2 * rad(y)) %% (2 * pi)
  stopifnot(!anyDuplicated(c(rx, ry)))
  obs <- watson.two.test(circ(rx), circ(ry))$statistic
  pooled <- c(rx, ry)
  splits <- combn(length(pooled), length(rx))
  all <- apply(splits, 2, function(s) circular:::WatsonTwoTestRad(pooled[s], pooled[-s])$statistic)
  p <- mean(all >= obs - 1e-12)
  ax <- if (unit == "degrees") x else rad(x)
  ay <- if (unit == "degrees") y else rad(y)
  case(id, list(step("r", "watson_u2", x = vec(ax), y = vec(ay), unit = unit, axial = TRUE)), list(
    expect("r.statistic", obs, rtol = 1e-12, atol = 1e-15, reason = "circular watson.two.test on doubled angles (no ties)"),
    expect("r.p_value", p, rtol = 1e-12, atol = 0, reason = paste0("exact enumeration in R of all ", ncol(splits), " label splits with circular's WatsonTwoTestRad on doubled angles")),
    expect("r.exact", TRUE, compare = "exact")), operation = "watson_u2")
}
set.seed(611)
ax1 <- round((deg(c(as.numeric(rvonmises(16, circular(rad(80)), 3)), as.numeric(rvonmises(6, circular(rad(250)), 3)))) / 2) %% 180, 2)
set.seed(612)
ax2 <- round((deg(as.numeric(rvonmises(18, circular(rad(140)), 1.5))) / 2) %% 180, 2)
wcases <- list(
  watson1_axial_case("watson-u2-axial-one-sample-degrees", ax1),
  watson1_axial_case("watson-u2-axial-one-sample-radians", ax2, unit = "radians"),
  watson2_axial_case("watson-u2-axial-two-sample-radians", c(8, 31, 52, 160, 175), c(70, 95, 118, 132, 141, 20)),
  watson2_axial_case("watson-u2-axial-two-sample-degrees-wrap", c(2, 178, 15, 170, 30, 164), c(60, 80, 95, 110, 128, 140, 100.5),
                     unit = "degrees"))
write_oracle(file.path(out_dir, "watson_u2-axial.r.json"), wcases, c("circular"), generator,
             note = paste("Axial watson_u2 tuples: circular watson.two.test / WatsonTwoTestRad and pvonmises/rvonmises on doubled angles.",
                          "One-sample U^2 is recomputed from circular's pvonmises at the exact ML kappa (circular's watson.test uses the Best-Fisher approximation)."))

# ---------------------------------------------------------------------------------------------------------------------
# mardia_watson_wheeler. circular's watson.wheeler.test reports, for k = 2 only, W_R = 2 (N - 1)(C1^2 + S1^2)/(n1 n2);
# Mardia's (1972b) k-sample W = 2 sum (C_j^2 + S_j^2)/n_j, which PAST prints, equals W_R * N/(N - 1) at k = 2 because
# C2 = -C1 and S2 = -S1. For k >= 3 the package statistic is compared directly. R breaks ties at random, so tie-free inputs
# go to the package and the tied case is evaluated directly in base R with midranks.
mww_case <- function(id, d, g, unit = "degrees") {
  theta <- rad(d) %% (2 * pi)
  stopifnot(!anyDuplicated(theta))
  test <- suppressWarnings(watson.wheeler.test(circ(theta), factor(g, levels = unique(g))))
  N <- length(theta); k <- length(unique(g))
  w <- if (k == 2) as.numeric(test$statistic) * N / (N - 1) else as.numeric(test$statistic)
  p <- if (k == 2) pchisq(w, 2, lower.tail = FALSE) else test$p.value
  arg <- if (unit == "degrees") d else rad(d)
  why <- if (k == 2) "circular watson.wheeler.test W times N/(N - 1) (its k = 2 form uses N - 1; Mardia's k-sample form uses N)" else
    "circular watson.wheeler.test W (k-sample form)"
  case(id, list(step("r", "mardia_watson_wheeler", angles = vec(arg), groups = g, unit = unit)), list(
    expect("r.statistic", w, rtol = 1e-12, atol = 1e-12, reason = why),
    expect("r.df", as.numeric(test$parameter), compare = "exact"),
    expect("r.p_value", p, rtol = 1e-10, atol = 1e-15, reason = if (k == 2) "pchisq of the rescaled W on 2 df" else "circular watson.wheeler.test p")),
    operation = "mardia_watson_wheeler")
}
mww_ties_case <- function(id, d, g) {
  theta <- rad(d) %% (2 * pi)
  N <- length(theta)
  sc <- 2 * pi * rank(theta, ties.method = "average") / N
  C <- tapply(cos(sc), g, sum); S <- tapply(sin(sc), g, sum); ns <- tapply(sc, g, length)
  w <- 2 * sum((C^2 + S^2) / ns); df <- 2 * (length(ns) - 1)
  case(id, list(step("r", "mardia_watson_wheeler", angles = vec(d), groups = g)), list(
    expect("r.statistic", w, rtol = 1e-12, atol = 1e-12, reason = "direct base-R evaluation of Mardia's W with midrank uniform scores"),
    expect("r.p_value", pchisq(w, df, lower.tail = FALSE), rtol = 1e-10, atol = 1e-15, reason = "pchisq on 2(k - 1) df"),
    expect("r.diagnostics", "tied_angles", compare = "contains_code")), operation = "mardia_watson_wheeler")
}
set.seed(701)
m1 <- round(as.numeric(rvonmises(12, circular(rad(40)), 2)) * 180 / pi, 2) %% 360
m2 <- round(as.numeric(rvonmises(11, circular(rad(95)), 2)) * 180 / pi, 2) %% 360
m3 <- round(as.numeric(rvonmises(10, circular(rad(60)), 0.6)) * 180 / pi, 2) %% 360
stopifnot(!anyDuplicated(c(m1, m2, m3)))
mcases <- list(
  mww_case("mww-three-groups-degrees", c(m1, m2, m3), rep(c("a", "b", "c"), c(12, 11, 10))),
  mww_case("mww-two-groups-degrees", c(m1, m2), rep(c("north", "east"), c(12, 11))),
  mww_case("mww-two-groups-radians", c(m1, m3), rep(c("p", "q"), c(12, 10)), unit = "radians"),
  mww_case("mww-three-groups-radians", c(m2, m3, m1[1:6]), rep(c("x", "y", "z"), c(11, 10, 6)), unit = "radians"),
  mww_ties_case("mww-ties-midranks", c(10, 20, 20, 30, 45, 350, 60, 70, 70, 90, 100, 30, 200, 210, 220, 20, 240, 250),
                rep(c("a", "b", "c"), each = 6)))
write_oracle(file.path(out_dir, "mardia_watson_wheeler.r.json"), mcases, c("circular"), generator,
             note = "circular watson.wheeler.test; the k = 2 statistic is rescaled by N/(N - 1) to Mardia's k-sample form (ledgered). Tied case by direct evaluation.")

# ---------------------------------------------------------------------------------------------------------------------
# circular_correlation: circular cor.circular(test = TRUE) (Jammalamadaka-SenGupta) and Mardia's circular-linear R^2 as the
# R^2 of lm(y ~ cos(a) + sin(a)) with its F-test p.
cc_case <- function(id, a, b, unit = "degrees") {
  res <- cor.circular(circ(rad(a)), circ(rad(b)), test = TRUE)
  conv <- function(v) if (unit == "degrees") v else rad(v)
  case(id, list(step("r", "circular_correlation", x = vec(conv(a)), y = vec(conv(b)), kind = "circular_circular", unit = unit)), list(
    expect("r.statistic", res$cor, rtol = 1e-12, atol = 1e-14, reason = "circular cor.circular coefficient"),
    expect("r.z", res$statistic, rtol = 1e-11, atol = 1e-13, reason = "circular cor.circular test statistic"),
    expect("r.p_value", 2 * pnorm(-abs(res$statistic)), rtol = 1e-9, atol = 1e-15,
           reason = "2 pnorm(-|T|) from circular's T (circular's own 2(1 - pnorm) loses digits for small p)")),
    operation = "circular_correlation")
}
cl_case <- function(id, a, y, unit = "degrees") {
  th <- rad(a)
  fit <- summary(lm(y ~ cos(th) + sin(th)))
  f <- fit$fstatistic
  conv <- function(v) if (unit == "degrees") v else rad(v)
  case(id, list(step("r", "circular_correlation", x = vec(conv(a)), y = vec(y), kind = "circular_linear", unit = unit)), list(
    expect("r.statistic", fit$r.squared, rtol = 1e-11, atol = 1e-14, reason = "summary(lm(y ~ cos(a) + sin(a)))$r.squared"),
    expect("r.f", as.numeric(f["value"]), rtol = 1e-10, atol = 1e-12, reason = "summary(lm)$fstatistic"),
    expect("r.df", c(2, as.numeric(f["dendf"])), compare = "exact"),
    expect("r.p_value", pf(f["value"], f["numdf"], f["dendf"], lower.tail = FALSE), rtol = 1e-9, atol = 1e-15, reason = "pf of the lm F statistic")),
    operation = "circular_correlation")
}
set.seed(801)
ca <- round(as.numeric(rvonmises(25, circular(1), 1.5)) * 180 / pi, 2) %% 360
cb <- round((ca + as.numeric(rvonmises(25, circular(0.6), 2)) * 180 / pi) %% 360, 1)
cb2 <- round(as.numeric(rvonmises(25, circular(2), 1)) * 180 / pi, 2) %% 360
cy <- round(3 + 2 * cos(rad(ca) - 0.4) + rnorm(25, 0, 1.2), 2)
cy2 <- round(rnorm(25, 10, 2), 2)
ccases <- list(
  cc_case("cor-circular-circular-degrees", ca, cb),
  cc_case("cor-circular-circular-radians-weak", ca, cb2, unit = "radians"),
  cl_case("cor-circular-linear-degrees", ca, cy),
  cl_case("cor-circular-linear-radians-null", ca, cy2, unit = "radians"))
write_oracle(file.path(out_dir, "circular_correlation.r.json"), ccases, c("circular"), generator,
             note = "circular cor.circular(test = TRUE); circular-linear R^2 and F from stats::lm.")

# ---------------------------------------------------------------------------------------------------------------------
# circular_summary additions: von Mises kernel density (circular density.circular, kernel = "vonmises", bw = kappa),
# PAST's binned chi-squared uniformity test (stats::chisq.test) and the bootstrap interval for the mean direction.
d1 <- c(12, 25, 38, 355, 4, 47, 18, 330, 61, 28, 9, 341, 22, 15, 73, 2, 33, 350, 40, 19)
d2 <- c(10, 15, 22, 190, 197, 205, 30, 185, 5, 200, 12, 210, 18, 195, 26, 183)
set.seed(20261205)
d3 <- round(deg(as.numeric(rvonmises(64, circular(rad(120)), 1.2)) %% (2 * pi)), 3) %% 360
kde_case <- function(id, d, kappa, unit = "degrees", axial = FALSE) {
  m <- if (axial) 2 else 1
  grid <- (0:359) * 2 * pi / 360
  y <- density.circular(circ((m * rad(d)) %% (2 * pi)), z = circ(grid), bw = kappa, kernel = "vonmises")$y
  scale <- m * if (unit == "degrees") pi / 180 else 1
  arg <- if (unit == "degrees") d else rad(d)
  case(id, list(step("r", "circular_summary", angles = vec(arg), unit = unit, axial = axial, kde_kappa = kappa)), list(
    expect("r.kde.density", y * scale, rtol = 1e-10, atol = 1e-15,
           reason = "circular density.circular (von Mises kernel, bw = kappa) on the analysed circle, times the Jacobian to the input unit (x2 for axial, pi/180 for degrees)"),
    expect("r.kde.grid", grid / scale, rtol = 1e-12, atol = 1e-12, reason = "360 equally spaced points of the full range in the input unit")),
    operation = "circular_summary")
}
chi_case <- function(id, d, unit = "degrees", axial = FALSE) {
  arg <- if (unit == "degrees") d else rad(d)
  full <- (if (axial) 0.5 else 1) * (if (unit == "degrees") 360 else 2 * pi)
  bins <- if (axial || length(d) < 40) 4 else 8
  counts <- table(factor(pmin(floor((arg %% full) / (full / bins)), bins - 1), levels = 0:(bins - 1)))
  test <- suppressWarnings(chisq.test(as.numeric(counts)))
  case(id, list(step("r", "circular_summary", angles = vec(arg), unit = unit, axial = axial, chi2 = TRUE)), list(
    expect("r.chi2_uniformity.statistic", as.numeric(test$statistic), rtol = 1e-12, atol = 1e-12, reason = "stats chisq.test against equal bin probabilities"),
    expect("r.chi2_uniformity.p_value", test$p.value, rtol = 1e-10, atol = 1e-15, reason = "stats chisq.test p"),
    expect("r.chi2_uniformity.counts", as.numeric(counts), compare = "exact")),
    operation = "circular_summary")
}
boot_case <- function(id, d, reps_pk = 2000, unit = "degrees") {
  theta <- rad(d)
  set.seed(31)
  ref <- as.numeric(mle.vonmises.bootstrap.ci(circ(theta), alpha = 0.05, reps = 50000)$mu.ci)
  mu <- mean_of(theta)
  ref <- ((ref - mu + pi) %% (2 * pi)) - pi + mu
  set.seed(32)
  spread <- t(replicate(200, {
    dev <- replicate(reps_pk, { s <- sample(theta, replace = TRUE); ((mean_of(s) - mu + pi) %% (2 * pi)) - pi })
    quantile(dev, c(0.025, 0.975)) }))
  tol <- 4 * apply(spread, 2, sd) * sqrt(1 + reps_pk / 50000)
  conv <- function(v) { v <- v %% (2 * pi); if (unit == "degrees") deg(v) else v }
  arg <- if (unit == "degrees") d else rad(d)
  case(id, list(step("r", "circular_summary", angles = vec(arg), unit = unit, bootstrap = reps_pk, seed = 3)), list(
    expect("r.bootstrap_ci.interval.0", conv(ref[1]), rtol = 0, atol = if (unit == "degrees") deg(tol[1]) else tol[1],
           reason = "circular mle.vonmises.bootstrap.ci (50000 reps, largest-gap percentile); tolerance = 4 SDs of the 2.5% bootstrap quantile at 2000 resamples, estimated from 200 base-R replicate runs"),
    expect("r.bootstrap_ci.interval.1", conv(ref[2]), rtol = 0, atol = if (unit == "degrees") deg(tol[2]) else tol[2],
           reason = "as the lower endpoint, for the 97.5% quantile")),
    operation = "circular_summary")
}
atom_case <- function(id) {
  set.seed(33)
  ci <- deg(as.numeric(mle.vonmises.bootstrap.ci(circ(rad(c(0, 20))), alpha = 0.05, reps = 4000)$mu.ci)) %% 360
  case(id, list(step("r", "circular_summary", angles = vec(c(0, 20)), bootstrap = 999, seed = 5)), list(
    expect("r.bootstrap_ci.interval", ci, rtol = 1e-9, atol = 1e-9,
           reason = "circular mle.vonmises.bootstrap.ci: the bootstrap means of {0, 20} are atoms 0, 10, 20 with masses 1/4, 1/2, 1/4, so both percentile endpoints are atoms")),
    operation = "circular_summary")
}
scases <- list(
  kde_case("summary-kde-degrees", d1, 4),
  kde_case("summary-kde-radians-axial", d2, 2.5, unit = "radians", axial = TRUE),
  kde_case("summary-kde-degrees-axial", d2, 8, axial = TRUE),
  chi_case("summary-chi2-four-bins", d1),
  chi_case("summary-chi2-eight-bins", d3),
  chi_case("summary-chi2-axial-radians", d2, unit = "radians", axial = TRUE),
  chi_case("summary-chi2-eight-bins-on-edges", c(rep(seq(0, 315, 45), 5), 90, 180, 360)),
  boot_case("summary-bootstrap-degrees", d1),
  atom_case("summary-bootstrap-atoms"))
write_oracle(file.path(out_dir, "circular_summary-upgrade.r.json"), scases, c("circular"), generator,
             note = "circular density.circular and mle.vonmises.bootstrap.ci; stats chisq.test on PAST's bins.")

# ---------------------------------------------------------------------------------------------------------------------
# spherical_summary: no CRAN package in the shared library implements the Bingham/Jupp test or stereonet coordinates, so
# they are evaluated directly in base R from the published formulas (Mardia & Jupp 2000 pp. 232-233; Jupp 2001; PAST p. 252).
sph_case <- function(id, m, format) {
  az <- m[, 1]; an <- m[, 2]
  tr <- switch(format, trend_plunge = az, dip_direction = az + 180, strike_dip = az + 270) %% 360
  pl <- if (format == "trend_plunge") an else 90 - an
  X <- cbind(cos(rad(pl)) * cos(rad(tr)), cos(rad(pl)) * sin(rad(tr)), sin(rad(pl)))
  n <- nrow(X)
  Tm <- crossprod(X) / n
  e <- eigen(Tm, symmetric = TRUE)
  v1 <- e$vectors[, 1]; if (v1[3] < 0) v1 <- -v1
  s <- 15 * n / 2 * (sum(diag(Tm %*% Tm)) - 1 / 3)
  sj <- s * (1 - (31 / 42 - 41 / 294 * s + 5 / 1323 * s^2) / n)
  p <- pchisq(if (n <= 50 && s <= 30) sj else s, 5, lower.tail = FALSE)
  R <- colSums(X)
  cl <- rad(90 - pl)
  case(id, list(step("r", "spherical_summary", x = rows(m), format = format)), list(
    expect("r.table.trend", tr, rtol = 1e-12, atol = 1e-10, reason = "pole or line trend from the format's rule"),
    expect("r.table.schmidt_x", sqrt(2) * sin(cl / 2) * sin(rad(tr)), rtol = 1e-12, atol = 1e-12, reason = "equal-area radius sqrt(2) sin(c/2), east"),
    expect("r.table.schmidt_y", sqrt(2) * sin(cl / 2) * cos(rad(tr)), rtol = 1e-12, atol = 1e-12, reason = "equal-area radius, north"),
    expect("r.table.wulff_x", tan(cl / 2) * sin(rad(tr)), rtol = 1e-12, atol = 1e-12, reason = "equal-angle radius tan(c/2), east"),
    expect("r.eigenvalues", e$values, rtol = 1e-10, atol = 1e-12, reason = "base R eigen() of the orientation matrix"),
    expect("r.mean_axis", c(deg(atan2(v1[2], v1[1])) %% 360, deg(asin(v1[3]))), rtol = 1e-8, atol = 1e-8,
           reason = "leading eigenvector of base R eigen(), lower hemisphere"),
    expect("r.bingham_statistic", s, rtol = 1e-10, atol = 1e-12, reason = "15 n/2 (tr T^2 - 1/3)"),
    expect("r.jupp_statistic", sj, rtol = 1e-10, atol = 1e-12, reason = "Jupp (2001) S*"),
    expect("r.p_value", p, rtol = 1e-9, atol = 1e-15, reason = "pchisq(5) of S* (n <= 50, S <= 30) or of S"),
    expect("r.mean_resultant_length", sqrt(sum(R^2)) / n, rtol = 1e-12, atol = 1e-14, reason = "length of the summed lower-hemisphere vectors / n"),
    expect("r.mean_direction", c(deg(atan2(R[2], R[1])) %% 360, deg(asin(R[3] / sqrt(sum(R^2))))), rtol = 1e-10, atol = 1e-10,
           reason = "direction of the summed vectors")),
    operation = "spherical_summary")
}
set.seed(901)
lin <- cbind(round((35 + rnorm(14, 0, 18)) %% 360, 1), round(pmin(pmax(30 + rnorm(14, 0, 12), 1), 89), 1))
bed <- cbind(round((120 + rnorm(11, 0, 25)) %% 360, 1), round(pmin(pmax(25 + rnorm(11, 0, 10), 1), 89), 1))
sd_ <- cbind(round(runif(12, 0, 360), 1), round(runif(12, 5, 85), 1))
big <- cbind(round(runif(60, 0, 360), 1), round(deg(asin(runif(60))), 1))
tight <- cbind(round((200 + rnorm(25, 0, 6)) %% 360, 1), round(60 + rnorm(25, 0, 4), 1))
pcases <- list(
  sph_case("spherical-trend-plunge", lin, "trend_plunge"),
  sph_case("spherical-dip-direction", bed, "dip_direction"),
  sph_case("spherical-strike-dip-dispersed", sd_, "strike_dip"),
  sph_case("spherical-uniform-n60-bingham-s", big, "trend_plunge"),
  sph_case("spherical-tight-s-over-30", tight, "trend_plunge"))
write_oracle(file.path(out_dir, "spherical_summary.r.json"), pcases, c("stats"), generator,
             note = "Direct base-R evaluation (eigen, pchisq) of the orientation-matrix, Bingham/Jupp and stereonet formulas.")
