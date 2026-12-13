# Cycle 3 analytical inventory

Version 1.2.0 adds 43 operations across the existing nine domains. The [Cycle 2 inventory](cycle-2-plan.md) and [Cycle 1 inventory](cycle-1-plan.md) remain frozen. The four inherited option caps are unchanged. Every new operation requires direct evidence for each reachable combination, at most 15 per operation.

```inventory
data: counts abundance occurrences measurements as_distance read_past read_table neotoma_extract select exclude exclude_taxa map_taxa join_metadata set_positions check_table relative hellinger chord sqrt log1p wisconsin clr distance log10 detrend box_cox alr ilr replace_zeros interpolate_series read_tps read_nts
diversity: richness shannon simpson fisher_alpha berger_parker chao1 ace hill diversity rarefy coverage accumulation sqs beta_diversity count_homogeneity incidence_richness taxonomic_distinctness she diversity_test sad_fit
ordination: pca pcoa nmds ca cca rda lda hclust kmeans seriate dca kmedoids neighbor_joining cabfac factor_analysis two_block_pls
multivariate: permanova anosim permdisp mantel partial_mantel simper indval manova hotelling box_m mv_normality two_way_permanova two_way_anosim network_stats
univariate: t_test permutation_test mann_whitney kruskal_wallis anova ols major_axis rma rma_groups rma_paired summary_stats one_sample_test paired_test normality_test outlier_test variance_test distribution_test anova_two_way anova_rm friedman ancova correlation contingency linear_model ar1_regression glm nonlinear_fit mixture survival species_packing
stratigraphy: coniss ranges range_through_diversity range_ci turnover lomb_scargle acf ccf mann_kendall loess running_smooth redfit fourier_spectrum time_frequency runs_test smoothing_spline fir_filter smooth_series markov_chain sections read_sections convert_sections exclude_horizons unitary_associations rasc casc conop graphic_correlation appearance_event_ordination sequence_slotting arma arma_intervention changepoints wwz walsh_spectrum laplace_trend prahl_test event_spectrum sinusoidal_regression matching_pursuit autoassociation mantel_correlogram grain_size
morphometrics: landmarks outlines circular_summary rayleigh rao_spacing watson_u2 watson_williams procrustes efa clark_evans ripley_k bookstein remove_size multivariate_allometry tps shape_regression disparity mardia_watson_wheeler circular_correlation spherical_summary quadrat_dispersion moran_correlogram cla hangle eigenshapes polar_fourier slide_semilandmarks fit_spiral
calibration: mat wa wapls imbrie_kipp
phylogenetics: read_newick pic pgls phylo_rma characters read_characters parsimony ancestral_states consensus character_bootstrap bremer_support stratigraphic_congruence
```
