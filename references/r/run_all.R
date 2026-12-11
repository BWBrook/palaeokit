# Regenerate every R oracle file under oracles/. Run from the repository root:
#   Rscript references/r/run_all.R
# The older references (community-vegan.json, coniss-reference.json, permanova-reference.json,
# rma-inference-reference.json) have their own generators and are not rewritten here.
generators <- sort(list.files(file.path("references", "r"), pattern = "(_oracles|^cycle2_[a-z_]+)\\.R$", full.names = TRUE))
for (generator in generators) {
  cat("==", generator, "\n")
  sys.source(generator, envir = new.env())
}
