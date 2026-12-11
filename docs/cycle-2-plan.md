# Cycle 2 analytical inventory

Charter `palaeokit-1.1-charter-2026-12-06` enumerates 66 additions to the 90 existing operations. The inventory below lists the contracted public names in their domains. The Cycle 1 inventory remains the record of the v1.0.0 release.

The B3 amendment retains four legacy option surfaces above 15 reachable combinations. Their caps are 24 for `distance`, 21 for `clark_evans`, 18 for `mann_whitney` and 16 for `read_table`. Every other operation has a cap of 15. The index check requires evidence for every reachable combination.

```inventory
data: counts abundance occurrences measurements as_distance read_past read_table neotoma_extract select exclude exclude_taxa map_taxa join_metadata set_positions check_table relative hellinger chord sqrt log1p wisconsin clr distance log10 detrend box_cox alr ilr replace_zeros interpolate_series read_tps
diversity: richness shannon simpson fisher_alpha berger_parker chao1 ace hill diversity rarefy coverage accumulation sqs beta_diversity count_homogeneity incidence_richness taxonomic_distinctness she diversity_test sad_fit
ordination: pca pcoa nmds ca cca rda lda hclust kmeans seriate dca kmedoids neighbor_joining
multivariate: permanova anosim permdisp mantel partial_mantel simper indval manova hotelling box_m mv_normality two_way_permanova two_way_anosim network_stats
univariate: t_test permutation_test mann_whitney kruskal_wallis anova ols major_axis rma rma_groups rma_paired summary_stats one_sample_test paired_test normality_test outlier_test variance_test distribution_test anova_two_way anova_rm friedman ancova correlation contingency linear_model ar1_regression glm nonlinear_fit mixture survival
stratigraphy: coniss ranges range_through_diversity range_ci turnover lomb_scargle acf ccf mann_kendall loess running_smooth redfit fourier_spectrum time_frequency runs_test smoothing_spline fir_filter smooth_series markov_chain
morphometrics: landmarks outlines circular_summary rayleigh rao_spacing watson_u2 watson_williams procrustes efa clark_evans ripley_k bookstein remove_size multivariate_allometry tps shape_regression disparity mardia_watson_wheeler circular_correlation spherical_summary quadrat_dispersion moran_correlogram cla
calibration: mat wa wapls
phylogenetics: read_newick pic pgls phylo_rma
```
