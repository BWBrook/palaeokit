# Shared helpers for the R oracle generators. Run every generator from the repository root:
#   Rscript references/r/run_all.R
# Packages that are not in the host library are looked up in the git-ignored
# references/r/renv/library/b2 (install.packages(..., lib = that path)).
b2 <- file.path("references", "r", "renv", "library", "b2")
if (dir.exists(b2)) .libPaths(c(b2, .libPaths()))
suppressPackageStartupMessages(library(jsonlite))

versions <- function(packages) {
  setNames(lapply(packages, function(p) as.character(packageVersion(p))), packages)
}

# Row lists that keep their shape through auto_unbox.
rows <- function(m) {
  m <- as.matrix(m)
  lapply(seq_len(nrow(m)), function(i) I(as.numeric(m[i, ])))
}
vec <- function(x) I(as.numeric(x))
square <- function(d) rows(as.matrix(d))

step <- function(id, op, ...) list(id = id, op = op, args = list(...))
expect <- function(path, value, rtol = 1e-12, atol = 0, reason = "double-precision arithmetic", compare = NULL, scale = NULL) {
  out <- list(path = path, value = value, rtol = rtol, atol = atol, reason = reason)
  if (!is.null(compare)) out$compare <- compare
  if (!is.null(scale)) out$scale <- scale
  out
}
case <- function(id, steps, expect, operation = NULL) {
  out <- list(id = id, steps = steps, expect = expect)
  if (!is.null(operation)) out$operation <- operation
  out
}

write_oracle <- function(path, cases, packages, generator, note = NULL, operation = NULL, shared = FALSE) {
  if (shared) cases <- lapply(cases, function(row) { row$evidence <- "shared-definition"; row })
  out <- list(class = "r",
              source = list(generator = generator, R = R.version.string, packages = versions(packages), note = note),
              cases = cases)
  if (!is.null(operation)) out$operation <- operation
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  writeLines(toJSON(out, auto_unbox = TRUE, digits = I(17), pretty = TRUE, null = "null", na = "null"), path)
  cat("wrote", path, "with", length(cases), "cases\n")
}
