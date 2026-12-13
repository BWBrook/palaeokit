# Conventions ledger

Every mathematical convention `palaeokit` uses, set beside what PAST 5.4 and the R comparators do, with each
intentional difference explained. Nothing is tuned silently to match a comparator: where two sources disagree the
choice is stated here, the oracle case compares against the stated convention, and its tolerance carries a reason.

How to read it:

- **palaeokit** is what the function computes; the same sentence appears in `result.record.conventions`.
- **PAST 5.4** is taken from the reference manual (`past5manual.pdf`, not redistributed). "Not offered" means the
  manual has no such option; "not compared" means no capture was made.
- **R comparator** names the function that generated the committed oracle values in `oracles/`.
- A row marked **intentional difference** means a user comparing outputs will see different numbers, by design.
- Statements about published papers that were not opened during this build are marked *unverified*.

Open discrepancies: none. A real, unexplained disagreement would be recorded here and would block the `verified`
tier through `"open_discrepancy": true` in the oracle file.

The catalog rates the default options. Where a method choice is mandatory, it gives the lowest tier among
the applicable choices. `describe(name).variants` reports the oracle classes for each checked combination.
A result earns `verified` only when two independent classes checked that combination and the operation
has an edge battery. Intermediate WA-PLS components and isotropic Ripley K have R evidence alone.
An option combination with no direct reference case returns `experimental` and emits a maturity warning.
R calculations from a common generator count once. Pure invariance checks carry no independent class.
Deterministic paths retain a null seed. Stochastic paths record the seed used for replay.


The [Cycle 3 ledger](#cycle-3--section-records-and-unitary-associations) follows the two historical baselines. It also covers the specialist readers, search and sampling limits, validation folds and deliberate comparator differences.

## Cycle 2 additions and comparator choices

The sections below give the conventions for v1.1.0. The [v1.0.0 ledger](#v100-baseline-conventions) records the defaults used by archived bundles. Opt-in extensions are identified here. The [Cycle 2 inventory](cycle-2-plan.md) lists the operations by domain.

### Compositions, interpolation and distance

- **Transformations.** `log10` requires positive entries. `detrend` fits a separate intercept and slope for each column against the supplied position or row order. Box–Cox estimates a column power on [−4, 4] by Gaussian profile likelihood including the Jacobian, or by maximizing Shapiro–Wilk W. A supplied power fixes it. Inputs must be positive after the caller's explicit shift. PAST p. 17 shifts the minimum to one automatically.
- **Log ratios.** ALR returns one coordinate for each part except the reference part. PAST can display the reference part's identically zero log ratio. ILR returns orthonormal sequential Helmert balances with positive signs for the preceding parts. For a row of total mass c and z zeros, place the caller's δ in each zero and multiply each positive part by (1 − zδ/c). A replacement that exhausts the positive mass is inadmissible. The same transformation precedes multiplicative CLR. This restores δ to the subtraction printed on PAST p. 19. [Martín-Fernández et al. (2003), equation 6](https://doi.org/10.1023/A:1023866030544)
- **Resampling a series.** Linear and not-a-knot cubic interpolation accept irregular positions within the observed interval. Sinc interpolation requires equally spaced input and output grids. Its 50-point Hamming window narrows the passband at the output Nyquist frequency on downsampling. At an endpoint the surviving weights sum to one. A constant, a central impulse and a signal above the new Nyquist frequency exercise these choices.
- **Dissimilarities.** For binary Simpson and Ochiai divide the shared richness by the smaller richness or the geometric mean richness respectively, then take the complement. Pearson and midrank Spearman use 1 − r. Constant profiles have undefined correlation. Mahalanobis uses the square root of the quadratic form with the sample covariance (PAST p. 162). A singular feature covariance is refused. Computing whitened coordinates from the centred design's SVD preserves accuracy under near collinearity. The similarity ratio is the complement of the quantitative Tanimoto overlap, dot(a,b)/(a·a + b·b − a·b).
- **Morisita and Horn.** Integer Morisita uses each row's factorial concentration, Σx(x−1)/[N(N−1)]. Two count profiles (2,1) and (1,2) yield similarity 4/3. Their stored distance is zero, with a warning giving the number of clamped pairs and the smallest raw distance. An undefined denominator is refused. Horn's entropy overlap weights the two communities by their census sizes. The v1.0 `morisita_horn` retains its squared-abundance convention. [Horn (1966)](https://doi.org/10.1086/282436)

### Abundance, richness and sampling

- **Indices.** Unbiased Gini–Simpson uses 1 − Σnᵢ(nᵢ−1)/[N(N−1)] for integer censuses. Squares estimates S + f₁²Σnᵢ²/(N²−f₁S). iChao1 adds the tripleton/quadrupleton correction to classic finite-sample Chao1. The other six additions are Margalef, Menhinick, Pielou J, exp(H)/S, Brillouin's log-multinomial per specimen and Chao–Shen entropy. Chao–Shen corrects for inclusion probability with sample coverage 1−f₁/N. All-singleton samples have zero estimated coverage. The table flags undefined or unbounded values.
- **Analytical intervals.** Shannon, dominance and Gini–Simpson use the Hutcheson or Simpson sampling variance and a two-sided normal quantile. Fisher alpha uses Fisher, Corbet and Williams's log-series variance. Chao1 intervals use the multiplicative interval for estimated unseen richness in PAST pp. 197–198. At zero estimated unseen richness the interval uses the Poisson frequency calculation, also for the inherited bias-corrected point estimate with a single singleton. The upper endpoint uses the positive normal quantile. The manual repeats the minus sign. Bootstrap intervals retain the original multinomial percentile convention. [Fisher, Corbet and Williams (1943)](https://www.math.mcgill.ca/dstephens/556-old/Papers/Fisher1943.pdf)
- **Rarefaction and coverage.** In a size-m draw without replacement, Hill order one is exp(E[Hₘ]) and order two is 1/E[Σpᵢ²]. The estimates use the univariate hypergeometric marginals or the exact probability that two specimens share a taxon. For richness, unconditional variance adds the Coleman inclusion-probability expression with a classic finite-sample Chao1 pool estimate. The original conditional variance remains attached to expected richness. Hill profile sampling intervals use multinomial bootstrap percentiles. SQS can remove singletons before sampling. The dominant taxon may count toward richness while contributing zero to the quorum. Tied dominants follow input order. Original N, richness, singleton count and Good's u describe the submitted sample, with explicitly named effective values after exclusions. [Colwell et al. (2012), equation 7](https://doi.org/10.1093/jpe/rtr044)
- **Incidence and gradients.** Across m sampling units, incidence Chao2 uses (m−1)/m times Q₁(Q₁−1)/[2(Q₂+1)] as the unseen contribution. The other estimates are the first and second jackknife and the incidence bootstrap. SHE accumulates samples in their submitted order, with ln E = H − ln S. Wilson–Shmida sums gains and losses across successive positions and divides by twice mean alpha. Mourelle divides this result by the number of transitions. Harrison 1 gives (γ/mean α − 1)/(m−1). Each describes the entire gradient.
- **Taxonomic distance.** Hierarchy levels define pair distances. Δ averages over all specimen pairs including conspecifics at distance zero. Δ* conditions on heterospecific pairs. Δ+ and Λ+ are the mean and population variance over unordered pairs of observed taxa. The simulation funnel draws sets of observed richness without replacement from the supplied taxonomic pool. The R reference checks the Δ statistics with the same explicit distances.
- **Comparing two communities.** Hutcheson's statistic uses the PAST p. 214 small-sample subtraction from Shannon and its sampling variance. Brower's statistic compares Simpson diversity. Both use a variance-weighted t reference. The permutation option fixes both census sizes and pooled taxon counts, with enumeration for small feasible sets and a plus-one Monte Carlo tail otherwise.
- **Rank-abundance models.** Geometric fit estimates the slope of log abundance on rank, then normalises fitted abundances to total N. It exposes the original regression intercept and the intercept of the normalised curve. MacArthur's expected ranks are harmonic sums from the random broken stick. Fisher's log-series solves S = α log(1+N/α). Preston's lognormal uses the mean and population SD of log₂ abundances. The last two models report species per doubling octave, with tails pooled into the outside classes. The model output identifies the units and residual degrees of freedom. Sparse expected frequencies limit asymptotic inference. For broken sticks, the fixed-mean Pearson reference is named separately. The model probability enumerates positive labelled compositions, conditional on observing every taxon, when the enumeration fits the work budget. Larger censuses retain the statistic and reference probability with the model probability absent.

### Sample tests, regression and factorial designs

- **Descriptive statistics and one-sample tests.** Sample variance uses n−1. Skew and excess kurtosis are bias corrected. Quartiles interpolate at p(n+1), CV is expressed as a percentage and the mode requires a unique answer. Percentile and basic bootstrap intervals use empirical quantiles. BCa uses midrank bias and jackknife acceleration. Undefined acceleration leaves the affected interval missing. Crawford–Howell includes the single case's contribution to predictive variance. Binomial results give an exact tail, a null-based test and both Clopper–Pearson and untruncated Wald limits. Signed ranks omit zero differences and give tied absolute differences their midranks. Exact signed-rank inference counts the sign assignments.
- **Paired tests, effect sizes and Bayes factors.** Paired t sign permutations enumerate feasible sign assignments or use a seeded Monte Carlo tail. The JZS t integral uses the two-sided Cauchy scale 1/√2. For an independent two-group comparison the Bayes factor and Cohen's d use the pooled statistic and pooled SD, including when the frequentist result uses Welch's test. The one-way fixed-effect JZS ANOVA uses orthonormal sum contrasts and scale 0.5. The one-way result also reports untruncated omega squared, Welch F and a random-intercept ICC with unequal-group effective replication. A two-group fixture gives BF₁₀ = 1.4630372 by both integrations.
- **Normality, outliers, variance and distributions.** Normality tests use Royston's Shapiro–Wilk, Stephens' fitted-normal Anderson–Darling adjustment, a refitted parametric Lilliefors null, and moment-based Jarque–Bera. Grubbs uses a two-tailed extremum. Dixon simulates the two-ended null for the sample-size-specific r10/r11/r21/r22 statistic. Rosner retains removals through the last critical exceedance. The F variance permutation re-centres each group first. Levene centres on the mean and Brown–Forsythe on the median. Relative dispersion uses Fligner–Killeen on observations divided by the group mean and returns a one-df chi-square. PAST p. 61 displays the rank-score sum and its asymptotic z. Two-sample AD uses pooled midranks and SciPy's tabulated asymptotic tail. Brunner–Munzel permutations recompute the studentized statistic. Mood assigns ties to the lower median group.
- **Crossed, nested and repeated designs.** Empty crossed cells are refused. Unequal replication requires an explicit Type II or III SS choice. Type II tests each additive main effect after the other. Type III uses sum contrasts in the interaction model. A×B is always tested against A+B. Freedman–Lane fits the reduced model and permutes its residuals within the declared strata. In balanced crossed random models, the interaction mean square tests the main effects. B(A) tests A in a nested design. Unequal replication uses expected mean-square coefficients and a Satterthwaite denominator df. An inadmissible denominator refuses inference. Repeated-measures tests use complete subject-by-condition arrays and subject-by-effect errors with Greenhouse–Geisser and Huynh–Feldt corrections. Friedman has a tie correction and adjusted paired signed-rank contrasts. ANCOVA reports estimates at the pooled covariate mean and compares parallel slopes to a model with interaction.
- **Associations and contingency tables.** Pearson's Jeffreys BF follows Ly et al.'s integrated form. Partial correlations condition on all other supplied columns. Lovell's directional φ divides the log-ratio variance by the reference CLR variance. Fisher's exact r×c tail uses conditional fixed-margin table probabilities and explicitly bounds enumeration. Cramér's V and adjusted residuals use Pearson's statistic. The Escarguel/Suchéras-Marx ratio interval simulates the arcsine-normal estimate in PAST p. 101.
- **Regression and GLMs.** OLS, RMA and MA origin fits use uncentred moments. Diagnostics use ordered vertical residuals for Durbin–Watson and the auxiliary nR² for Breusch–Pagan. OLS uses Working–Hotelling mean bands and t-based prediction bands. RMA and MA use delta-method slope variances for approximate bands. Multiple-response OLS reports residual covariance and Wilks' lambda with Rao's F transformation. Polynomial AIC uses raw powers through degree five. Prais–Winsten keeps the first residual with stationary weight and iterates its AR coefficient. IRLS fits an intercept and one or more predictors. The Gaussian and Gamma families admit identity, reciprocal and log links, binomial admits logit, identity and log, and Poisson admits log, identity and square root. IRLS tests changes in the linear predictor. Binomial separation and separation of zero counts under a log-linked Poisson model raise `separation`. The Gaussian omnibus F uses the residual dispersion. Coefficient tables use t tails for estimated dispersion and normal tails for fixed dispersion. Gamma AIC profiles the shape by maximum likelihood. R's default GLM AIC uses a dispersion approximation.
- **Growth, mixture and survival.** The ten nonlinear curves follow PAST pp. 178–180. Bootstrap fits retain predictor–response pairing and report the number of identifiable fits. EM starts from distinct observed values and orders fitted components by their means. For normal and lognormal mixtures, `min_scale` bounds the otherwise unbounded likelihood as a component SD approaches zero. EM prefers the highest-likelihood converged start clear of the floor and falls back to a floor solution only if every converged start touches it. The default floor is the larger of 10⁻¹² and 10⁻⁴ times the pooled SD, measured on log observations for lognormal fits. A `singular_component` warning names each component on the floor, with fewer than three effective observations (sample size × weight), or with SD below 5% of the pooled SD. For a flagged fit, `log_likelihood`, `aic` and `aicc` are not comparable across component counts. For a floor fit all three depend directly on `min_scale`. Exponential means retain their input scale. Lognormal likelihood includes its Jacobian. AICc is undefined for n ≤ p+1, where p is the number of fitted parameters. Kaplan–Meier counts events before censoring at a tied time. Log-rank, Breslow and Tarone–Ware weight pooled event scores by one, risk-set size and its square root, with finite-population covariance.

### Ordination, clustering and phylogenetics

- DCA follows Hill and Gauch (1980) with the stability corrections of Oksanen and Minchin (1997). DECORANA detrends over previous axes in forward and reverse order, visiting the turning axis once. Turnover rescaling starts with 20 segments and makes four nonlinear stretches by default. For site range L, each stretch uses ⌊1 + 5L⌋ segments bounded by 10 and 45 and adds 0.2/L to the local variance. Empty segments receive neighbour estimates before three further smoothing passes. [Hill and Gauch (1980)](https://doi.org/10.1007/BF00048870) · [Oksanen and Minchin (1997)](https://doi.org/10.2307/3237336)
- A disconnected axis has no finite turnover SD. The `disconnected_axis_unscaled` diagnostic identifies its `gradient_lengths` entry, computed after scaling species scores to a maximum absolute value of one. Multiplying scores in turnover SD units by 100 gives the PAST display scale. The `eigenvalues` field gives the site-to-species weighted variance ratios after rescaling (vegan `evals`). `decorana_values` are the reciprocal-averaging eigenvalues before rescaling. `additive_eigenvalues` apportion inertia to orthogonalised species directions (vegan `evals.ortho`). The rare-species option downweights columns by their effective number of occurrences relative to the most frequent species. Detrending segments and the final stretching of rare species can amplify small changes in an iteratively estimated axis. [vegan DECORANA conventions](https://vegandevs.github.io/vegan/reference/decorana.html)
- PAM applies deterministic BUILD followed by the best improving SWAP. Ties use input order. Its objective sums dissimilarities to assigned medoids. The `mean_dissimilarity` field reports the per-observation objective used by `cluster::pam`. PAM is locally optimal under single swaps. Silhouettes exclude self from within-cluster distances and set singletons to zero. Constrained hierarchical clustering only merges adjacent groups and can have decreasing heights. K-means silhouettes use Euclidean distances.
- Within-group PCA centres observations within each group. Between-group PCA gives each group mean equal weight. Both project the original observations. PCA and CA supplementary variables correlate with site scores. KMO requires a nonsingular correlation fit. Bartlett's covariance and correlation sphericity tests use their respective likelihood-ratio corrections. PCoA centres −dᶜ/2. Lingoes corrects squared effective distances and Cailliez adds to effective distances. In CA, contributions use masses and squared standard scores. Squared cosines divide each axis's squared principal score by the full squared point distance. CCA/RDA project passive community rows as WA scores and environmental rows as LC scores. LDA accepts explicit priors and classifies labelled new observations.
- Newick retains quoted labels, literal underscores, internal names, zero and missing lengths, and the root stem. An unmarked basal bifurcation implies a root. A basal multifurcation is unrooted unless explicitly marked. Both readers accept inline source text and record its UTF-8 bytes. Canonical edge ordering supports topology hashes and bundle replay. Neighbor joining uses Saitou–Nei Q, stable tip-label ties, transfer of a negative daughter limb to its sister and a diagnostic when a nonmetric intercluster distance needs clamping. It returns an unrooted tree. [Published Newick example](https://doi.org/10.7717/peerj.2038)
- PIC, PGLS and phylogenetic RMA align every terminal by its exact ID and exclude the root stem from crown covariance. Missing lengths require explicit permission to assign unit lengths. PAST p. 140 treats row one as an outgroup in its comparative workflow. PIC signs follow canonical clade order. PGLS refits coefficients at each residual ML λ, evaluates endpoints 0 and 1 and flags flat or boundary fits. λ=0 gives weighted least squares on non-ultrametric trees. Joint x–y profiling estimates a bivariate trait covariance. Fixed λ may take any value in [0,1]. Coefficient SEs use the square roots of the diagonal of (X′V⁻¹X)⁻¹ RSS/(n−2), as in GLS. The comparative fit has no tip-prediction interval. RMA uses the signed ratio of GLS-centred trait SDs. The fixed-λ comparators are `caper::pgls` and `nlme::gls` with `ape::corPagel` and tip-depth variance weights.

### Multivariate tests and networks

- MANOVA projects into the supported response subspace. Rank deficiency requires explicit `constraints=`. Planar unit-size GPA consumes four degrees of freedom. Three-dimensional unit-size GPA consumes seven (three translations, three rotations and one scale). The six printed on PAST p. 143 apply when size is retained. Centred SVD keeps the leading p−constraints axes. A diagnostic records the fraction of discarded variance and a warning identifies losses above 1%. Pairwise Hotelling uses within-group pooled covariance, with raw and adjusted probabilities. One-sample and paired Hotelling flip entire vectors. Independent Hotelling exchanges whole group assignments. Box's M uses the first-order chi-square correction.
- Mardia uses ML covariance. Doornik–Hansen standardises variables and whitens using the symmetric inverse square root of the correlation matrix. The transformed skewness and conditional kurtosis on the authors' Iris setosa example give 24.41449386 against the printed 24.4145. [Doornik and Hansen, numerical example](https://www.doornik.com/research/normal2.pdf)
- Two-way PERMANOVA requires replication, nonempty cells and named marginal or sequential SS for unequal counts. Sequential order is A then B. Marginal main effects compare additive and one-factor fits. A×B compares the full model to A+B. Reduced-model residual coordinates are permuted within strata, and each pseudo-F uses full-model residual inertia. Signed coordinates retain negative eigenvalues of a non-Euclidean distance. Replicated crossed ANOSIM averages one-way R within blocks of the other factor. Unreplicated ANOSIM compares the ranks of treatment dissimilarities between blocks. An unestimable factor gets its own status. [Clarke and Warwick, crossed ANOSIM](https://learninghub.primer-e.com/books/change-in-marine-communities/page/65-anosim-for-two-way-layouts)
- Pairwise PERMANOVA and ANOSIM refit each distance submatrix. Pairwise PERMDISP retains distances to centres from the full ordination (PAST p. 148). Permutation blocks survive subsetting. Mantel's two-sided option counts absolute correlations. For Euclidean and chord SIMPER, squared variable differences divided by the pair distance sum to the dissimilarity. Cosine uses half squared differences of unit vectors. Eight graph statistics use simple unweighted undirected networks. Isolates and leaves have local clustering zero. Disconnected components retain their local eccentricities. Whole-graph path summaries that require connectedness are absent.

### Landmarks, shape and spatial statistics

- Planar flat rows contain adjacent pairs. A flat XYZ row requires `dimensions=3`. Tensor input supplies the dimension directly. Each XYZ specimen requires four or more landmarks spanning three dimensions. Reflection requires permission in either dimension. PAST p. 21 permits 3-D mirroring. Full GPA scales each optimally rotated preshape by its projection onto the unit consensus. Partial GPA retains its historical scaling. Rohlf LM/LM3 select dimensions and SCALE multiplies the coordinates by default. CURVES denotes open semilandmark curves. OUTLINES/POINTS defines a closed contour. Bookstein fixes two chosen landmarks at (0,0) and (1,0) by a direct planar similarity.
- Burnaby removes the centred covariance PC1 from the supplied distance measurements in isometric mode and from their logarithms in allometric mode. Elliott fits log slopes against a size standard. Jolicoeur divides each PC1 loading by its mean. Shape regression projects each GPA preshape onto the tangent plane at the unit consensus before fitting a scalar covariate or log centroid size. Grouped analysis centres both response and covariate within group. Residual shape PCs are orthogonal to the unit common allometric component.
- The planar TPS uses Bookstein’s r² log(r²) kernel with value zero at the origin. The bending energy is the trace of the radial-weight quadratic form in that kernel, in the units used by Morpho and shapes. Principal warps lie in the affine complement. Output includes the affine map, partial warp scores, signed Jacobian area and principal stretches and strains. Coordinate disparity uses sample variances, ranges and Euclidean distances. Discrete disparity uses equal-weight Hamming distances and the positive PCoA axes, reporting negative inertia. When eigenvalues tie, rotations within their common eigenspace change coordinate ranges. Pairwise distances and summed variances are invariant to these rotations. Rarefaction samples without replacement and bootstrap intervals sample with replacement.
- Angular KDE reports density in the supplied angle units, including the axial Jacobian. Bootstrap confidence arcs unwrap about the observed mean. Mardia–Watson–Wheeler averages occupied rank vectors for ties and standardises by pooled covariance. Circular correlation uses sine deviations. Stereonets use a lower hemisphere and a clockwise trend from north. Schmidt is equal-area and Wulff equal-angle. The Kamb density uses a standardised exponential kernel on absolute pole dot products. Jupp's S* correction applies for n≤50 and Bingham S≤30.
- Toroidal Clark–Evans wraps both axes of a rectangle. A window estimated from the observations carries a warning because its opposite edges identify sample extremes. Convex hulls with torus or Donnelly correction are refused. Ripley fractal dimension uses a fitted slope over selected positive finite log(r), log(K) pairs. Quadrat dispersion reports Morisita and Smith–Gill with explicit lower uniform and upper clumped chi-square quantiles. Moran classes use (lower, upper] distance bins, symmetric binary weights, and two-sided normal tails. A zero randomisation variance leaves the tail probability undefined. CLA uses pointwise envelopes for the histogram. Its global test compares mean interpoint distance under conditional complete spatial randomness. A bounding box estimated from the observed extremes conditions both comparisons on a fitted window.

### Spectra, series and stratigraphic endpoints

- REDFIT removes intercept and trend in each approximately 50%-overlapping WOSA segment. It fits interval-dependent AR(1) persistence by least squares, applies the finite-sample correction and matches the theoretical red spectrum's area to observed power. It exposes raw power, τ, ρ, null density and chi-square levels separately. Surrogates sampled on the observed irregular grid provide optional bias correction and empirical cutoffs. A fixed ρ permits a specified null. Time runs forward for `time_type="time"` and from larger to smaller ages for `"age"`. Only Hann offers two grids. Its interior `hann` taper samples (j+1)/(m+1) for j = 0 … m−1 and can differ appreciably from dplR on short segments. The `hann_dplr`, `welch`, `triangular` and `blackman_harris` tapers use j/m, with fractional j proportional to elapsed time on irregular grids, so their first and last weights differ. The first weight is zero for the first three and 0.0053188 before normalisation for Blackman–Harris. Only `rectangular` and interior `hann` are symmetric under time reversal. For Blackman–Harris the spectrum and Harris overlap integral use the same coefficients (0.4243801, 0.4973406, 0.0782793). dplR 1.9.0 uses that taper for power and a different tabulated overlap for inference. At four segments its 7.891925 degrees of freedom become 7.888803 under the power taper, with the corresponding change in the chi-square cutoff. [Schulz and Mudelsee (2002)](https://www.manfredmudelsee.com/publ/pdf/redfit.pdf)
- DFT returns one-sided power density with the real Fourier endpoints counted once. Adaptive MTM uses orthonormal DPSS tapers, Thomson's harmonic F and a power threshold to select on-grid lines. The continuous spectrum is re-estimated after removing selected harmonics. The default background fits the running median of reshaped power on a linear scale. The `background="ml96"` option uses the astrochron log-power background on the unreshaped spectrum. Effective degrees of freedom come from the adaptive weights and halve at real endpoints. Nearby or off-grid lines can remain unresolved. [Mann and Lees (1996)](https://doi.org/10.1007/BF00142586)
- STFT uses windowed, amplitude-normalised coefficients. The zero-padded CWT uses Morlet (6), Paul (4) or DOG (2). Local significance multiplies the sample variance, the AR(1) background at the Fourier-equivalent period and the chi-square quantile per degree of freedom. This corrects the MA(1) label on PAST p. 223. The scale-specific bandpass divides the real coefficient by its sinusoidal response at the Fourier-equivalent period, giving a reconstruction in the input amplitude units. Biwavelet 0.20.22 uses the Morlet e-folding radius for the Paul cone. The toolkit uses the published Paul radius scale/√2. [Torrence and Compo (1998), Table 1](https://pangea.stanford.edu/research/Oceans/GES290/Torrence1998.pdf)
- Binary runs condition on the two sign counts. Up/down runs permute the original multiset and count ties as non-increasing. Their centre is the exact turn expectation for that multiset. For tied Monte Carlo draws the normal approximation is absent when its variance is unavailable. Ordinary Markov chains include self-transitions. Embedded chains collapse consecutive repetitions and fit independence with structural zeros. Tight margins can force additional zeros. Pearson and likelihood-ratio statistics use the same fitted table and attainable support. A saturated table has zero degrees of freedom and undefined asymptotic tails.
- Natural cubic smoothing normalises positive weights to mean one and minimises weighted residual sums of squares plus λ times integrated squared curvature. Ordinary CV uses the individual diagonal leverages and GCV uses their mean. New positions must lie within the observed interval. The equiripple FIR uses explicit pass and transition bands in cycles per position unit, odd tap count and reflected boundaries. Savitzky–Golay uses polynomial edge fits, Gaussian uses reflection, EMA starts at the first observation, non-local means compares reflected patches, and Hampel replaces outliers using a local scaled MAD.
- Solow's two endpoint limits use the nearest distinct spacing at each end multiplied by C/(1−C) at confidence C. A single horizon has no estimable local spacing. Foote's endpoint-adjusted standing diversity counts through-ranging taxa fully, arrivals and departures by halves and, in Hammer's extension, single-bin taxa by thirds. [Solow (2003)](https://www.cambridge.org/core/journals/paleobiology/article/abs/estimation-of-stratigraphic-ranges-when-fossil-finds-are-not-randomly-distributed/6F5BF79DDD71D7C77EB66A1CB6BFC019)

### Calibration, extraction and historical replay

The analytical calibration fixtures exercise WA's four missing combinations and both saturated WA-PLS choices. Neotoma fixtures check eight extraction combinations including sample IDs and chronology. Exact Mann–Whitney rank enumeration, axial Watson U² and Clark–Evans window/tail calculations cover the other reachable historical gaps. A refused window/correction combination has no numerical estimand. Historical replay re-hashes the archive, maps lineage IDs and compares the archived arguments, seeds and scientific values. Additive result fields are reported individually. Historical and current software labels in permutation, bootstrap and randomisation metadata are verified against their respective environments. The replay report lists library version changes. Integers, random seeds, bit generators and scientific outputs retain their original checks. Identical-version replay also requires identical IDs and keys.

## v1.0.0 baseline conventions

The entries up to the Cycle 3 ledger record v1.0.0 defaults and capabilities. The sections above specify the 1.1.0 extensions to those methods.

## Data, transforms and dissimilarities

| Topic | palaeokit | PAST 5.4 (manual) | R comparator | Note |
| --- | --- | --- | --- | --- |
| What a table is | Declared once: `counts`, `abundance(basis=)`, `occurrences`, `measurements`. Integer arrays pass as counts after strict validation; floats must be declared. | Untyped spreadsheet; the user chooses a module. | Untyped matrix. | A guardrail, not a numerical difference. Count-only methods refuse abundances (`requires_counts`). |
| Integer-valued floats | Accepted by `counts()` because that call is the declaration; any fractional, negative, NaN, Inf or boolean cell is refused. | Not checked. | Not checked. | Nothing is rounded or rescaled into counts. |
| Closed abundances | `basis="proportion"` or `"percent"` must sum to 1 or 100 within 1e-6 relative unless `partial=True`; `"quantity"` is open. | Not checked. | Not checked. | Catches percentages passed as proportions. |
| Missing values | Assemblage tables: refused (`missing_counts`); absence is never invented. Measurements: `None` is missing; NaN only with `missing="nan"`; Inf never. | `?` cells, pairwise deletion or mean substitution by module. | `NA` handled per function. | A masked cell or a nested row with unspecified columns is refused. Analyses then need an explicit policy (`missing="drop_pairs"`); only `gower` skips missing cells pairwise. |
| Empty samples | Kept in the table, reported by `check_table`, refused by anything that divides by a sample total (`empty_samples`); removed only by `exclude(x, empty=True, reason=)`. | Division by zero yields blanks. | NaN with a warning. | |
| Orientation | Rows are samples. `orientation="taxa_by_samples"` transposes at intake. | Either, per module. | Rows are sites in vegan. | |
| Duplicate file IDs | `read_past` and `read_table` default to `duplicate_ids="error"`. With `"disambiguate"`, the first occurrence keeps its name. Later occurrences take the first available suffix starting at `__2`. | | | The reader reserves every original label before assigning suffixes. The `disambiguated_ids` warning and table attribute record the original label, replacement and position on the input axis. |
| Positions | Strictly increasing or strictly decreasing finite numbers in table order, else `order_mismatch`. | Row order. | Row order. | Unordered covariates belong in metadata. |
| Table hygiene | Identical records, repeated blocks of three or more consecutive records, and near-duplicate labels are reported at intake and by `check_table`; never repaired. | None. | None. | `dielasma.dat` L2 rows 64–70 repeat rows 57–63: reported by `rma` on the pairs it uses and by `check_table(m, columns=("L2", "W2"))`; whole-row comparison of the six-column table cannot see it because L1 differs. |
| `relative` | x / row total. | "Row percentage" is ×100. | `decostand(x, "total")`. | Agrees with vegan to 1e-12. |
| `hellinger` | sqrt(x / row total). | Not offered as a transform. | `decostand(x, "hellinger")`. | |
| `chord` | x / row Euclidean norm. | Inside the Chord distance only. | `decostand(x, "normalize")`. | |
| `log1p` | Natural log of 1 + x. | "Log" is log10; zeros are set aside. | `log1p`. | `decostand(x, "log")` is a different transform (Anderson et al. 2006) and is not offered. |
| `wisconsin` | Taxa by their maxima, then samples by totals. | Not offered. | `vegan::wisconsin`. | All-zero taxa stay zero. |
| `clr` | log x − mean log x; zeros refused unless `zeros="pseudocount"` with a declared value added to every cell. | Not offered. | `decostand(x, "clr", pseudocount=)`. | The zero policy is always recorded. |
| Implicit standardisation | None. `distance(c, "bray_curtis")` uses the values given. | None. | None. | Compose `relative()` explicitly. |
| Similarity or distance | Always dissimilarity d. | Similarity s = 1 − d for the bounded indices. | Dissimilarity. | Compare with PAST as 1 − d. |
| `jaccard` | Binary: 1 − shared / union. | Binary similarity M/(M+N). | `vegdist(method="jaccard", binary=TRUE)`. | vegan's default `"jaccard"` is quantitative; that form is `ruzicka` here. |
| Transform before a binary index | Refused (`unsupported_combination`): a transform cannot change presence/absence, so the request signals a misunderstanding. | Computed. | Computed. | Same refusal as the previous implementation; blind fixture C05 expects it. |
| `sorensen` | Binary Dice: 1 − 2·shared/(n_a + n_b). | Dice similarity. | `vegdist("bray", binary=TRUE)`. | |
| `bray_curtis` | Σ\|a − b\| / Σ(a + b). | Same, as similarity. | `vegdist("bray")`. | PAST captures c1 and c4 match to their printed precision. |
| `kulczynski` | Quantitative: 1 − ½(Σmin/Σa + Σmin/Σb). | Listed among the presence/absence similarities (binary form). | `vegdist("kulczynski")`. | We follow vegan's quantitative form; on an `Occurrences` table it reduces to the binary index. |
| `chord` distance | Euclidean distance between unit-norm rows, 0..√2. | Same formula. | `vegdist("chord")`. | |
| `hellinger` distance | Euclidean distance between sqrt-proportions, 0..√2. | Not offered. | `vegdist("hellinger")`. | |
| `squared_chord` | Σ(√p_a − √p_b)², 0..2 (Overpeck et al. 1985). | Not offered. | Square of `vegdist("hellinger")`. | The MAT literature uses this scale; rioja's `sq.chord` uses the same definition on proportions. |
| `chi_square` | Euclidean distance after x·√N/(row·√col); taxa with zero total dropped. | Not a standalone index; chi-squared distances underlie its correspondence analysis. | `vegdist("chisq")`. | We follow vegan's scaling. |
| `canberra` | Mean over taxa present in either sample of \|a − b\|/(\|a\| + \|b\|), 0..1. | Not offered. | `vegdist("canberra")`. | `scipy.spatial.distance.canberra` returns the unnormalised sum. |
| `gower` | Mean over variables of \|a − b\|/range; categorical mismatch counts 1; missing cells skipped pairwise; a constant variable contributes 0 and stays in the denominator. | Range-normalised Manhattan distance. | `vegdist("gower")`, `cluster::daisy(metric="gower")`. | Matches `daisy` on mixed data with a missing cell and a constant column. |
| `morisita_horn` | 1 − 2Σab / ((Σa²/N_a² + Σb²/N_b²) N_a N_b). | "Morisita" uses the x(x − 1) form; "Horn" (1966) is a separate overlap index. | `vegdist("horn")`. | **Not the same as either PAST index.** The x(x − 1) Morisita form is defined only for integer counts and is not offered. |
| `raup_crick` | Analytic: 1 − P(shared < observed) under the hypergeometric distribution given both richnesses and the pool of taxa observed at least once in the table. Empty columns do not enter the pool. | Monte Carlo, 1,000 replicates, similarity. | `vegdist("raup")` (same analytic form). | **Intentional difference from PAST**: deterministic, and equal to the limit that the equiprobable Monte Carlo approaches. PAST values will differ by Monte Carlo noise and by 1 − d. |
| `cosine` | 1 − cosine of the angle between rows. | Cosine similarity. | Closed form in base R. | |

### Diversity trio and principal coordinates (ported kernels)

| Topic | palaeokit | PAST 5.4 | R comparator | Note |
| --- | --- | --- | --- | --- |
| `shannon` | −Σ p ln p, plug-in. | Same (natural log). | `diversity(x, "shannon")`. | Capture c2 matches. |
| `simpson` | `gini_simpson` 1 − Σp² by default; `dominance` Σp²; `inverse` 1/Σp². Plug-in p = n/N. | "Simpson" is 1 − D with D = Σ(n/N)²; "Dominance" is D. | `"simpson"` is 1 − D; `"invsimpson"` is 1/D. | The unbiased n(n−1)/N(N−1) form is not used by either comparator and is not offered. |
| `richness` | Number of positive cells. | "Taxa S". | `specnumber`. | |
| `pcoa` centring | Gower double centring of −d²/2. | Transformation exponent c = 2 (the default). | `cmdscale`, `wcmdscale`. | Other exponents are not offered. |
| `pcoa` scores | Eigenvector × √eigenvalue. | "Eigenvalue scaling" on (recommended). | Same. | Axis signs are arbitrary; oracles compare Gram matrices or use sign-free modes. |
| Negative eigenvalues | Reported with their inertia; never corrected. | Not reported. | `wcmdscale` reports them; Cailliez/Lingoes optional. | Axis proportions are of positive inertia. |
| Tied eigenvalues | A cutoff that splits a pair closer than 1e-8 relative is refused (`nonidentifiable_axes`). | Arbitrary axes returned. | Arbitrary axes returned. | The retained plane would not be reproducible. |
| Variance denominators | Sample statistics use N − 1 (Bessel) unless a field says otherwise. | N − 1 for SD. | N − 1. | |

### Reduced major axis regression (ported kernel)

| Topic | palaeokit | PAST 5.4 | R comparator | Note |
| --- | --- | --- | --- | --- |
| Slope | sign(r)·sd(y)/sd(x). | Same. | `smatr::sma`. | Captures c3 match at three levels, raw and log10. |
| Slope interval | Exact for sd(y)/sd(x) under bivariate normality (Warton et al. 2006; Pitman–Morgan). | Fitting, standard errors and slope comparison follow Warton et al. 2006 (manual, linear regression). | `smatr` uses the same exact interval. | PAST's printed standard errors and any bootstrap interval were not captured or compared; only slope, intercept and r were. |
| Direction | Separate correlation t-test; no joint signed confidence set. | p(uncorrelated). | `cor.test`. | RMA magnitude does not depend on correlation strength. |
| Missing pairs | Refused unless `missing="drop_pairs"`. | Pairwise deletion. | `na.action`. | Exclusions are listed in the result. |

### Cross-cutting

- **Random numbers.** Stochastic operations take `seed`; when it is `None` a 63-bit seed is drawn and recorded in `.record.rng`. Generators are NumPy `default_rng` (PCG64) or the kernel's `SeedSequence` scheme. Monte Carlo results do not match R's or PAST's random streams and are not expected to.
- **Monte Carlo p-values** are (b + 1)/(m + 1). Small designs are enumerated exactly and say so.
- **Tolerances** in `oracles/` are stated with their reason. Against PAST captures the bound is half a unit in the last printed digit (see `docs/past-validation.md`).

## Diversity and assemblages

What each operation computes, which comparator convention it follows, and every known difference
from R (vegan 2.7.6, divDyn 0.8.3) and PAST 5.4. Evidence: `oracles/diversity/`; R generator
`references/r/diversity_oracles.R`; exact generator `oracles/diversity/exact_generator.py`.

### Alpha indices

| Operation | palaeokit | Comparators |
| --- | --- | --- |
| `richness`, `shannon` | count of positive cells; H' = -sum p ln p, plug-in, natural log | vegan `specnumber`, `diversity("shannon")` agree. PAST's optional bias-corrected and log2 Shannon are not offered. |
| `simpson(form=)` | D = sum p^2 (plug-in). `gini_simpson` = 1 - D, `dominance` = D, `inverse` = 1/D | vegan `"simpson"` = 1 - D, `"invsimpson"` = 1/D; PAST "Simpson" = 1 - D, "Dominance" = D. PAST's optional unbiased D = sum n(n-1)/(N(N-1)) is not offered. |
| `berger_parker` | max p | The PAST manual defines it the same way; no vegan function (base-R closed form). |
| `fisher_alpha` | root of S = a ln(1 + N/a) by Brent's method to machine precision | vegan `fisher.alpha` runs `uniroot` at its default tolerance (about 1.2e-4) and does not forward `tol`, so it differs from the converged root in the fourth to seventh digit (0.8957674 against 0.8957671 for [20, 30, 15, 12]). The R oracle calls `fisherfit(row, tol = 1e-13)` instead. S = N (all singletons) has no finite root: vegan warns and returns an arbitrary large value; palaeokit returns inf with the warning `fisher_alpha_unbounded`. |
| `chao1(form=, small_sample=)` | With `small_sample=True` (default), c = (n − 1)/n. With `False`, c = 1. The bias-corrected estimate is S + c f1(f1 − 1)/(2(f2 + 1)). The classic estimate is S + c f1²/(2 f2), or S + c f1(f1 − 1)/2 when f2 = 0. | PAST 5.4 includes the small-sample factor. The default bias-corrected formula gives S when f1 = 1, where the PAST manual specifies a switch to the classic form. With `small_sample=False`, the bias-corrected estimate matches vegan's `estimateR` directly. |
| `ace` | Chao & Lee (1992) exactly as vegan `estimateR`: rare = at most 10 individuals, gamma² = max(S_rare/C sum k(k-1)f_k / (N_rare(N_rare-1)) - 1, 0) | Agrees with vegan where vegan is finite. **No rare taxa:** vegan gives NaN (0/0); palaeokit returns S_abund = S (the rare term is absent), with diagnostic `no_rare_taxa`. **Every rare individual a singleton** (C = 0): undefined in both; palaeokit returns NaN with warning `ace_undefined`. |
| `hill(q=)` | (sum p^q)^(1/(1-q)); q = 1 as exp(H'); q = inf as 1/max p | vegan `renyi(hill = TRUE)` agrees, including q = inf. |
| `diversity` | one column per index, identical to the single operations (chao1 is the bias-corrected form) | Bootstrap: each sample's N individuals redrawn from a multinomial with the observed proportions, as PAST; percentile interval with NumPy's linear quantiles. PAST can centre the interval on the observed value; palaeokit does not, and says that richness-type intervals are biased low. Replicates with a non-finite index (Fisher's alpha when a replicate is all singletons, undefined ACE) are left out and counted in a warning. |

### Rarefaction and coverage (ported, verified kernel)

- `rarefy` is the legacy kernel, numerically unchanged (54 golden-master records pass bit for bit):
  Hurlbert expectation, Heck et al. conditional variance from exact pairwise absence probabilities in
  50-digit decimals, taxa summed in sorted taxon-ID order, and the whole-call budget (200 000 product
  factors, 100 000 pair terms) checked before any product.
- vegan `rarefy(se = TRUE)` agrees with the expectation to 1e-12 relative. Its standard error is the
  square root of a difference of `lchoose` terms, so its variance carries absolute rounding error near
  1e-14: at m = 1, where the exact variance is 0, vegan reports an SD of 8.7e-8. The R oracle therefore
  compares variances (atol 1e-13), not SDs. PAST 5.4 agrees to its six exported digits.
- New `sizes="curve"`: per-sample grid `round(linspace(1, N, min(points, N)))`, unique; fixed sizes
  still refuse anything above the smallest total (`size_exceeds_total`), as before.
- `coverage` and the rarefied coverage are the Chao & Jost (2012) estimator as coded in iNEXT
  `Chat.Ind`, not plain Good's u = 1 - f1/N. f1 = 0 gives 1.0 flagged as a boundary. For a single
  specimen iNEXT's raw value is 1; palaeokit reports NaN with `coverage_unavailable_single_specimen`.

### Accumulation

- `method="exact"` expectation is Mao Tau, identical to vegan `specaccum(method = "exact")` (and to
  enumeration of every site subset).
- **`sd` is vegan's conditioned SD, an approximation.** vegan replaces each pairwise covariance of
  taxon absences with cor(incidence_i, incidence_j) sqrt(V_i V_j). It equals the exact SD at k = 1 and
  k = N - 1 but not between: on the 6-site oracle table vegan gives 1.127, 0.935, 0.639 at k = 2..4
  where enumeration gives 1.063, 0.853, 0.618. palaeokit reports vegan's value as `sd` (for
  comparability, as asked) and the exact SD over subsets as `sd_exact`, verified by enumeration.
- `method="random"`: mean and N-1 SD over seeded random orders; cannot match vegan's stream, so it is
  checked against the enumerated expectation within 6 Monte Carlo standard errors.

### SQS (declared variant)

The default individual-based SQS for each sample follows divDyn `subtrialSQS` with one
bin of occurrences, one occurrence per specimen, `singleton = "occ"`, `fcorr = "good"`,
`excludeDominant = FALSE`, `largestColl = FALSE`, `byList = FALSE`:

- share_i = (x_i / N) * u with Good's u = 1 - f1/N (f1 = taxa with one specimen);
- specimens are drawn in random order; a taxon's share is added at its first appearance;
- `approximation="under"` (divDyn default) counts taxa whose cumulative share is at most the quorum
  (at least one); `"over"` adds the taxon that crosses it;
- a sample with u at or below the quorum fails (divDyn returns no rows); palaeokit reports NaN with
  the warning `quorum_not_reached` instead of refusing the whole table;
- comparisons are exact: integer specimen sums against quorum x N² / (N - f1), with the quorum read
  as the decimal it was written as. A cumulative share equal to the quorum counts as within it. divDyn
  compares floating-point sums, which can resolve such ties either way: for five taxa of 2 specimens at
  quorum 0.6 the third share brings the sum to 0.6000000000000001 in floating point, so divDyn keeps 2
  taxa where palaeokit keeps 3. The oracle tables avoid ties; the tie itself is an exact case;
- Monte Carlo over `trials` orders. Only the order of first appearance matters, and for a random
  shuffle of specimens it is the order of Exp(1)/x_i keys, so palaeokit draws those keys directly (an
  exact equivalence, not an approximation). All quorums share the draws, so curves are monotone.

With `exclude_dominant=True`, the most abundant taxon stays in the draw pool and adds one to richness
when drawn. Its quorum share is zero. For a census of N specimens, f₁ singleton taxa and D specimens of
the dominant taxon, each other taxon's share is (xᵢ/N)(N−f₁−D)/(N−D). The maximum attainable share
is (N−f₁−D)/N. With `ignore_singletons=True`, the initial census for this calculation omits singletons.
Exact small-census enumeration and frozen `divDyn::subtrialSQS` trials check both approximations.
Batches consume the same draws in input order across all quorum targets.

### Beta diversity

- `global_whittaker` = gamma / mean(alpha) - 1, PAST's Whittaker beta (no vegan function; base-R
  closed form plus exact cases).
- Pairwise indices use Koleff et al.'s a, b, c and match vegan `betadiver` codes: whittaker `w`
  (also `-1`, `t`, `me`, `hk`), cody `c`, routledge `r`, colwell_coddington `cc` (= binary Jaccard
  dissimilarity), harrison `-2`, williams `-3`, lennon_sim `sim`, lennon_gl `gl`. Similarity-type codes
  (`j`, `sor`, `rlb`) are excluded so every matrix is a dissimilarity with zero diagonal and can be
  passed to `pcoa` or `permanova`. PAST's multi-sample Cody, Routledge and Wilson-Shmida values are
  gradient-ordered global measures and are not the pairwise quantities here.

### Count homogeneity (ported, verified kernel)

- Numerically unchanged legacy kernel; golden masters pass bit for bit.
- **Random stream:** `SeedSequence(seed).spawn(n_pairs)` with one PCG64 generator per pair, as the
  legacy kernel, not `np.random.default_rng(seed)` as `docs/adding-operations.md` suggests; the kernel
  wins so that saved results replay exactly.
- Fisher tests use SciPy's tie tolerance (1 + 1e-14); R uses 1 + 1e-7. The committed R reference
  asserts that no tested table has a near-tie between the two.
- Simulations are bounded to 999..99 999, as before; the seed is no longer bounded to 32 bits.

## Ordination and clustering

Domain 3: `pca`, `pcoa`, `nmds`, `ca`, `cca`, `rda`, `lda`, `hclust`, `kmeans` and `seriate`.
Evidence is in `oracles/ordination/`. The R oracles come from `references/r/ordination_oracles.R`,
run under R 4.6.2 with vegan 2.7.6, MASS 7.3.66, stats 4.6.2 and permute. That script also reads
the PAST capture `c4-bray-raw` and runs the brute-force seriation enumeration. The hand-derived
exact and edge files are written by `oracles/ordination/exact_edge_oracles.py`, which does not
import palaeokit, and each states its derivation in `source`. No expected value comes from palaeokit
output.

### Shared rules

- **Axis signs.** Signs are arbitrary in every SVD or eigen solver. palaeokit makes them
  deterministic by flipping each axis so that its largest-magnitude loading or species score is
  positive (for `nmds`, its largest-magnitude site score). Oracles compare column by column up to
  sign (`column_sign`).
- **Euclidean methods on raw counts.** `pca`, `rda`, `kmeans` and `lda` refuse raw `Counts` with
  `raw_counts`, pointing to `hellinger()`, unless `counts_reason=` states why. The reason is
  recorded as a diagnostic.
- **Missing cells** are refused (`missing_values`). Nothing is imputed.
- **Quadratic allocations** in `pcoa`, `nmds` and `hclust` go through `square_guard` and fail with
  `resource_limit`.

### PCA (`stats::prcomp`)

- PCA is the SVD of the column-centred table, scaled to unit variance when `matrix="correlation"`.
- Eigenvalues are component variances with denominator N - 1 (`prcomp` sdev²). `scores` = U·S, as
  `prcomp$x`. `loadings` are unit eigenvectors, as `rotation`.
- `explained` is each eigenvalue over the sum of all eigenvalues. Only the min(n - 1, p) possible
  eigenvalues are reported; R's extra zero sdev when n ≤ p is not.
- `matrix` has no default because the choice is not neutral.
- Under correlation scaling a constant or all-zero column has no defined correlation. It is refused
  (`constant_columns`) unless `constant="drop"`, which records the drop. Under covariance scaling
  such a column is kept with zero loadings.
- The default `dimensions` is the numerical rank. An explicit cutoff inside a tied eigenvalue pair
  is refused with `nonidentifiable_axes`, using the same eigengap rule as `pcoa`.

### PCoA (ported kernel, unchanged)

- Oracle: vegan `wcmdscale` and `cmdscale`, PAST 5.4 capture c4 (Bray–Curtis, c = 2, eigenvalue
  scale on), exact geometry and edge cases including the near-tied C04 cutoff.
- PAST's "Percent" column is not the positive-inertia proportion `axis_positive_inertia`, so it is
  not compared.
- PAST exports 5 significant digits. The tolerance is rtol 5e-5, which bounds a half unit in the
  last place.

### NMDS (`vegan::monoMDS`, `MASS::isoMDS`)

- Stress is Kruskal stress-1 as a fraction: sqrt(Σ(d - d̂)² / Σd²). `MASS::isoMDS` prints 100 times
  this. monoMDS with `stress = 1` reports the fraction.
- Ties: `primary` lets tied dissimilarities take different disparities, the same as monoMDS
  `weakties = TRUE`. `secondary` forces them equal (`weakties = FALSE`). Both agree with monoMDS to
  about 1e-16 on configurations monoMDS produced, including a Jaccard matrix with 20 tied pairs. The
  isoMDS case has two tied pairs and agreed under `primary`. That is one observation, not a general
  claim about isoMDS's tie rule.
- The optimiser differs from monoMDS. palaeokit uses non-metric SMACOF (Guttman transform with
  pool-adjacent-violators disparities); monoMDS uses Kruskal's gradient method. Configurations are
  therefore not compared, only stress:
  - (a) the stress of R's own configurations, evaluated with `max_iter=0`;
  - (b) palaeokit's best of 10 starts must lie within 1% of the best of 50 monoMDS starts. It came
    within 0.0001% on Bray–Curtis and equalled it on tied Jaccard;
  - (c) exactly embeddable distances reach stress < 1e-3. Hand-computed three-point stresses check
    each tie rule.
- Start 1 is classical scaling (or `init`); the other starts are seeded uniform configurations. The
  final configuration is centred, rotated to principal axes, sign-fixed and scaled so that its
  distances best match the dissimilarities in least squares. monoMDS scales differently, so its raw
  scores are not comparable.

### CA, CCA, RDA (`vegan::cca`, `vegan::rda`)

- The algebra is vegan's `initCA`/`initPCA`, `ordConstrain` and `ordResid`, read from vegan 2.7.6.
  - CA standardises (P - rc')/√(rc') with row and column masses.
  - CCA weights the centring of the explanatory variables by the row masses.
  - RDA uses the centred response divided by √(n - 1), so its eigenvalues are variances.
- Eigenvalues count as zero when they fall below √ε times the largest. vegan also applies an
  absolute floor of √ε, which drops every axis when the response is in very small units: vegan
  would refuse `rda(y × 1e-5)`. palaeokit uses the relative threshold only, so results do not
  depend on the response's units. On the oracle data both rules keep the same axes.
- Scaling names map to vegan's: `sites` = 1, `species` = 2 (the default), `symmetric` = 3. For CA
  and CCA the multipliers are √λ (vegan `scores.cca`). For RDA they are √(λ/total) times the
  constant ((n - 1)·total)^(1/4) (vegan `scores.rda`); RDA biplot scores omit the constant, as vegan
  does. All three scalings are oracled for every score type.
- `scores` are weighted-average (WA) site scores, vegan's default "sites"; `lc_scores` are linear
  combinations. `biplot_scores` are (weighted) correlations of the kept explanatory variables with
  the LC scores.
- **Aliased constraints.** A constant or collinear explanatory variable is dropped with a warning.
  Columns are tested in their given order: a column is dropped when its residual on the earlier
  kept columns is below 1e-7 of its norm. This imitates R's LINPACK `qr` (limited pivoting), which
  vegan uses. Near-collinear cases at the tolerance edge are not compared.
- **Categorical predictors** are not supported in Cycle 1. `env` must be a `Measurements` table;
  code factors as 0/1 columns.
- CA and CCA refuse numerical independence when the Frobenius norm of the chi-square standardised
  matrix is at most ε times its larger dimension. RDA centres differences from the first response row
  to avoid creating variance through round-off in a constant column.
- CCA and RDA compute observed and permuted pseudo-F from the projected response and its explicit
  residual. A residual norm within ε times the larger matrix dimension times the response norm
  gives F = +∞. A finite F* counts as extreme when F* ≥ F − √ε max(1, F). Only +∞ ties a perfect fit.
- Permutations shuffle response rows against the fixed explanatory table and update the CCA row
  weights. For M admissible row orders (the product of block factorials with `strata`), all M
  are enumerated when M ≤ 10,000 and M − 1 ≤ `permutations`, giving p = b/M. Otherwise B seeded
  draws give p = (b + 1)/(B + 1). The free-permutation oracle uses vegan `permutest` with
  `allPerms(6)`. Ordered positions in either response or predictors require `strata` or literal
  `exchangeable=True` when a permutation test is requested.

### LDA / CVA (`MASS::lda`, `predict.lda`, `lda(CV = TRUE)`)

- The pooled within-group covariance has denominator N - g. Coefficients equal MASS's `scaling`
  (within-group covariance of the scores is the identity). Scores are centred on the prior-weighted
  mean of the group means.
- Priors are the group proportions, MASS's default. The oracle passes them explicitly.
- `eigenvalues` are those of W⁻¹B from SSCP matrices, the convention in PAST and SPSS. They equal
  MASS svd² × (g - 1)/(N - g). `singular_values` are MASS's `svd`. `proportion_of_trace` is
  svd²/Σsvd² in both conventions.
- Leave-one-out refits the group means and pooled covariance without each sample and keeps the
  priors fixed. Classes and posteriors agree with MASS `CV = TRUE`, which uses an equivalent
  rank-one update.
- **Deliberate refusal:** groups of size one (`group_too_small`). MASS fits them, but they have no
  within-group spread and cannot be left out. Also refused: fewer than two groups, too few
  within-group degrees of freedom (N - g - 1 < p, because every leave-one-out refit would then
  have a singular covariance even when the full fit does not), collinear variables (including
  closed proportions) and variables constant within groups.
- Groups are ordered by sorted label, as R factor levels are.

### Hierarchical clustering (`stats::hclust`, `cophenetic`, `cutree`)

- Clustering uses SciPy `linkage`. `average` is UPGMA.
- **Ward:** `ward` is Ward.D2, the Lance–Williams update on the distances as given (R
  `hclust(d, "ward.D2")`). It gives the same merges as R's `ward.D` on squared distances, with
  heights equal to their square roots; both forms are oracled. PAST's manual says its Ward is
  Euclidean-only and "identical to Stata"; Stata's Ward on squared Euclidean distances corresponds
  to `ward.D` on d². The expectation is the same topology with heights on the squared scale. There
  is no PAST capture, so this is unverified. `ward` warns (`ward_non_euclidean`) for
  non-Euclidean-type metrics.
- `merge` uses SciPy's numbering (leaves 0..n - 1, node n + i) rather than R's negative singletons.
  `leaf_order` may differ from R's `order` by child orientation. The oracles therefore compare
  order-free quantities only: heights, the cophenetic matrix, the cophenetic correlation, and
  `cutree` memberships numbered by first appearance.
- Ties follow SciPy's merge order, with a `tied_dissimilarities` diagnostic. The R cases on
  Euclidean distances are tie-free. The Bray–Curtis table case has two tied pairs and still agrees
  with R, so those ties do not change its merges. Exact cases cover ties whose result does not
  depend on tie order, such as single-linkage cophenetic distances. When the cophenetic distances
  are constant, `cophenetic_correlation` is `None` with a `constant_cophenetic` diagnostic.
- **Bootstrap** (table input with `metric=`) resamples taxa with replacement, as PAST resamples
  columns. Support is the percentage of valid replicates containing the node's exact leaf set.
  Replicates with an undefined dissimilarity are excluded and counted in a warning. Supports are
  not compared with PAST.

### k-means (`stats::kmeans(algorithm = "Lloyd")`)

- The algorithm is Lloyd's: nearest centre with the lowest index on ties, until no assignment
  changes. `iterations` counts assignment passes, matching R's `iter`.
- R's default algorithm is Hartigan–Wong, not Lloyd; compare with R only under `algorithm =
  "Lloyd"`.
- Starts are seeded k-means++ (R draws random rows), and those solutions are renumbered by first
  appearance. With `init=`, the given centres are the only start and keep their order.
- An empty cluster under `init` is refused. R only warns.

### Seriation (exact enumeration oracle; no R or PAST comparator)

- PAST's manual describes Brower & Kile (1988) seriation but states no criterion formula, so
  palaeokit does not claim PAST's criterion. It minimises **embedded absences**: zeros between the
  first and last presence of each sample and of each taxon. Zero means a perfect two-way
  consecutive arrangement.
- The criterion is separable: taxon order affects only the sample term and sample order only the
  taxon term, so each order is optimised on its own.
- PAST seriates taxa in rows. palaeokit tables have samples in rows, so PAST's constrained mode
  (taxa move) is `mode="constrained"` here, with samples fixed.
- Orders of at most 8 items are optimised exactly by enumeration (`exact=True`). Longer orders use
  reciprocal-averaging (Brower–Kile style mean position) and first/last-appearance starts, improved
  by insertion and reversal moves to a local optimum. Forced onto random tables of 3–7 samples by
  4–7 taxa, the shipped heuristic missed the enumerated optimum in 3 of 400 (seed 2026, measured
  once). `tests/test_cluster.py` holds it to at most 3 misses in 60.
- Equally optimal orders are separated by closeness of presences to the main diagonal, then
  oriented so the presences run down from the top-left.
- PAST's constrained-mode Monte Carlo comparison (30 random matrices) is not reproduced.

## Multivariate tests and indicators

The following conventions apply to `permanova`, `anosim`, `permdisp`, `mantel`, `partial_mantel` and `indval`.

- M is the number of group allocations with fixed group sizes, or the number of row orders for
  Mantel and PERMDISP. With blocks, count distinct outcomes within blocks and multiply. When
  M − 1 ≤ `permutations` and M ≤ 10,000, enumeration gives p = b/M, except for the PERMDISP
  residual test described below. Otherwise B draws with replacement from NumPy `Generator(PCG64(seed))`
  give p = (b + 1)/(B + 1). Scalar tests report a 95% Clopper–Pearson interval for the tail probability.
- **Ties.** A permuted statistic counts as at least as extreme when it is ≥ observed − √ε (ε = float64 machine
  epsilon), vegan's absolute tolerance. All tests are one-sided in the direction of the named alternative.
- **Budget.** `permutations` above `limits()["permutations"]` is refused (`resource_limit`) before anything is
  allocated; the stored schedule is guarded by `limits()["matrix_bytes"]`.
- Free permutation of samples carrying ordered positions requires literal `exchangeable=True`.
  Without that declaration or `strata`, the test refuses with `ordered_design`. The check includes
  every Mantel operand. With `strata`, a diagnostic records the within-block exchangeability assumption.
  Single-group strata cannot change a group allocation. Group tests refuse if every stratum holds one group.
- **Groups.** `permanova`, `anosim` and `permdisp` need at least two groups of at least two samples
  (`small_groups`). vegan accepts singleton groups; palaeokit refuses them because a singleton contributes no
  within-group replication, and the ported PERMANOVA contract and blind fixture P17 require the refusal.
  `simper` and `indval` accept singletons.

| Topic | palaeokit | PAST 5.4 (manual) | R comparator | Note |
| --- | --- | --- | --- | --- |
| PERMANOVA statistic | Anderson (2001) one-way pseudo-F from squared distances; SS by exactly rounded sums (`math.fsum`); signed SS_between, F and R² kept for semimetrics. | Same F. | `adonis2(d ~ g)`. | Ported kernel, bit-identical to the 0dae926 golden masters. PAST capture `sprint2-permanova` matches SS_total, SS_within and F to export precision. |
| PERMANOVA undefined cases | SS_total = 0 refuses; observed SS_within ≤ 64ε·SS_total refuses; a permuted allocation with zero residual and positive SS_between is F = +∞ and counts as extreme. | Not documented. | adonis2 returns NaN/Inf. | Contract fixed in `docs/permanova-contract.md`; blind judgment fixture P15 agrees. |
| PERMANOVA `strata` | Permutation within blocks only; F unchanged. | "Repeated measures" changes the F itself (subtracts a between-subjects SS from the error term) and permutes within subjects. | `adonis2(..., permutations = how(blocks = b))`: F unchanged. | **We follow vegan.** palaeokit's strata are not PAST's repeated-measures PERMANOVA. Checked against adonis2 with every within-block permutation. |
| PERMANOVA dispersion | Descriptive vegan `betadisper` centroid distances, full eigensystem, axes with \|λ\| > max(√ε, √ε·λ₁). | — | `betadisper(type = "centroid")`. | Use `permdisp` for a test. |
| Blind fixture P20 | Not scored. | — | — | It declared dependent sampling units and expected the retired specification to refuse the declaration. palaeokit has no design declaration; dependence is expressed with `strata=`, and the fixture has no block labels. |
| ANOSIM R | (r̄_between − r̄_within)/(M/2), average ranks for ties. | Same formula. | `vegan::anosim`. | |
| PERMDISP distances | vegan `betadisper`: positive-axis minus negative-axis squared distance to the group centre, truncated at zero; `bias.adjust = FALSE`. | Euclidean distance to the centroid in PCoA space; negative eigenvalues not discussed. | `betadisper`. | |
| PERMDISP `centre="median"` | Spatial median by Weiszfeld iteration (Vardi–Zhang step at data points) to 1e-13, separately in the positive and negative axis subspaces. | Centroid only. | `betadisper(type = "median")`: `ordimedian` uses `optim` BFGS, which stops early. | vegan's median distances differ from a converged median by up to ~1.5e-6 here; the oracle tolerance is that gap, measured in R against an independent Weiszfeld median, plus 1e-10. palaeokit agrees with the converged median to 1e-11. A two-sample group's median is not unique; the midpoint is used (as vegan's starting point) and noted. |
| PERMDISP permutation test | Fit the observed F to distances from each group's centre. Subtract the mean distance within each group, shuffle those residuals across fixed group slots within the allowed blocks and recompute F. | Permutation test, scheme unspecified. | `vegan::permutest.betadisper` via `vegan::permutest`. | Each of B shuffled residual vectors contributes one F. Add the observed F separately, giving p = (b + 1)/(B + 1). Complete enumeration uses all M − 1 nonidentity orders because the identity residual vector has F = 0. The parametric F test is also reported. |
| Mantel | Pearson r, or Spearman (Pearson on average ranks), of the upper triangles; rows and columns of `x` permuted together; one-sided (greater). | Pearson only, one-tailed. | `vegan::mantel`. | |
| Partial Mantel | (r_xy − r_xz r_yz)/√((1 − r_xz²)(1 − r_yz²)); `x` permuted, r_yz fixed. | Same formula, A permuted. | `vegan::mantel.partial`. | Inflated type I error under spatial structure (Guillot & Rousset 2013) is stated in a diagnostic. |
| SIMPER | Contribution \|x_ik − x_jk\| / Σ_k(x_ik + x_jk) averaged over all between-group pairs, on the values as given; sd with N − 1; ratio = average/sd; cumulative over decreasing averages; `overall` = mean between-group Bray–Curtis. | Bray–Curtis similarity ×100; contributions as percentages. | `vegan::simper(permutations = 0)`. | palaeokit reports dissimilarity units (as vegan); PAST percentages are 100 × average/overall. No permutation p-values (vegan's are optional and not reproduced). A pair of singleton groups has one sample pair, so sd and ratio are NaN with a `single_pair` warning; zero-sd ratios are NaN or ∞ with a diagnostic. |
| IndVal specificity | A = group mean / Σ group means (Dufrêne & Legendre 1997; group-equalised). | Same, A = 0 when the denominator is 0. | `indicspecies::multipatt(func = "IndVal.g")`. | indicspecies `"IndVal"` (site mode) uses raw sums and differs with unequal group sizes; we follow D&L. Taxa absent everywhere are refused (`empty_taxa`) rather than set to 0. |
| IndVal scale | IndVal = A·B on 0..1. | 100·A·B. | indicspecies `stat` = √(A·B). | Compare indicspecies as stat², PAST as /100. |
| IndVal test | Per taxon, the maximum IndVal over groups against free or within-stratum relabelling; p unadjusted plus Holm (`p_holm`) across taxa. | Per indicator value, optional Bonferroni. | multipatt: maximum over groups, unadjusted. | We follow indicspecies for the statistic; Holm replaces PAST's Bonferroni as the family-wise option. |

### Evidence

- `permanova` (verified): committed vegan 2.7.6 reference (10 cases, explicit schedules), new adonis2 oracles with
  and without strata, PAST 5.4 capture, Fraction-arithmetic enumeration, the frozen blind archive (23 objective
  fixtures and the P15 judgment), 82 golden-master records replayed exactly, and an edge battery.
- `anosim`, `mantel`, `partial_mantel` and `indval` have R comparisons and enumeration fixtures.
  PERMDISP has direct `vegan::permutest` comparisons for each centre and a five-point closed-form
  example. Its 72 exceedances over 119 nonidentity residual shuffles give p = 73/120 for each centre.
  SIMPER uses vegan's between-group contributions. The default and selected-option tiers are available
  from `catalog()` and `result.record.maturity`.
- R 4.6.2, vegan 2.7.6, permute 0.9.10, indicspecies 1.8.0; generator `references/r/multivariate_oracles.R`.

## Univariate, bivariate and allometry

Domain 5. Each entry says what palaeokit computes, what each comparator computes, which one palaeokit
follows and why. Oracles live in `oracles/univariate/`; the R generator is
`references/r/univariate_oracles.R` (R 4.6.2, smatr 3.5.2, dunn.test 1.4.3, base `stats`); the
hand-derived exact and edge files state their derivations in `source.note` (they were written by a
one-off script that is not kept; each value is a stated closed form or hand enumeration). Regenerate
in this order: `uv run python references/r/univariate/rma_paired_indices.py`, then
`Rscript references/r/univariate_oracles.R`. No comparator discrepancy is open.

### Shared

- Groups are ordered by sorted label, as R orders factor levels. Pairwise tables name a pair
  `"b - a"` and report `b` minus `a`, as `TukeyHSD` does.
- Assumption checks (Shapiro–Wilk, F ratio of variances, Levene) warn at p < 0.01. They are
  reported as checks, not used as gates, because they have little power in small samples and too
  much in large ones. Shapiro–Wilk is `scipy.stats.shapiro`. It agrees with R's `shapiro.test` to
  about 1e-15, since both implement Royston's AS R94. It is skipped, with a note, outside 3 to 5000
  values or when all values are equal.
- Declared missing values are refused with a hint, never dropped silently. Bivariate fits take
  `missing="drop_pairs"`. The k-sample tests refuse `data=` columns that contain missing cells, and
  `exclude()` removes those samples first. NaN, Inf and integers beyond float range are refused as
  `invalid_numeric`.

### `rma` (ported, verified)

The kernel is unchanged; the golden masters pass bit for bit. The new `rma.r.json` reruns smatr
`sma(y ~ x, slope.test = k sign(r))` on the committed `.dat` fixtures, on dielasma L1, L2 and L3
and on the limpet table, and adds one inline case with declared missing pairs. It covers
`transform` none and log10 and `missing` error and drop_pairs, at 1e-10. smatr's slope interval is
the sample-sign interval. palaeokit's magnitude interval is compared with its absolute values.
smatr computes its slope-test p as `1 - pf()`, so p-values are compared with an absolute tolerance
of 1e-12. The direction p-value comes from base R `pt()`. The committed sprint-13 reference,
including the underflowing 500-pair tails, is still checked by
`tests/test_rma.py::test_inference_matches_smatr_and_base_r_tails`.

### `rma_paired` (ported, verified)

Ported from the 0.2 kernel (`rma_paired.py` at baseline `0dae926`) with Pydantic removed. The following are byte for
byte the same as the legacy kernel:

- the single PCG64 `integers(0, n, size=(replicates, n), int64)` draw and the chunked refits;
- the percentile interval (numpy `linear`, which is R type 7);
- the 99% binomial endpoint bands;
- the resolution rule;
- the refusal order: `insufficient_pairs`, then `resource_limit` before any allocation, then
  `degenerate_bootstrap`.

The 15 golden masters pass exactly. The API now takes four variables
(`a_x, a_y, b_x, b_y`) and the seed is drawn and recorded when omitted. `replicates` must lie
between 999 and 100,000, and replicates × n must not exceed 2,000,000; both limits are legacy.

**Not ported.** The legacy result validator `_check_saved`, which recomputed fits, summaries and the
sign-change warning from a saved `results.json`, and its rehashed-tampering tests. They guarded the
retired run-bundle format. palaeokit's `inspect_bundle` checks only manifest hashes, and `replay`
reruns the whole analysis from the pairs and seed, which subsumes the recomputation. The legacy
`scope` string, which promised that inspection checks internal consistency, is therefore dropped from
the result.

**How independent the R reference is.** `references/r/univariate/rma_paired_indices.py` writes the
specimen table and the resample index matrix, which is exactly the draw palaeokit makes with seed 7.
The test `test_r_fixture_indices_are_the_seeded_draw` pins the two together. The R generator then
refits every replicate with smatr `line.cis(method = "SMA")`, asserts agreement with a base-R closed
form, and computes the difference, `quantile(type = 7)`, `sd` and `qbinom` bands. The reference
therefore independently checks:

- the slope estimator;
- the pairing of the a and b refits on the same rows;
- the interval, standard error, bands and resolution;
- both `transform` options and both `missing` options.

It does not check the random draw itself. R cannot reproduce NumPy's PCG64 stream, so the draw is
an input shared by both sides. It is pinned by the golden masters and by the legacy pure-Python
recomputation (the `exact` pointer). The exact class adds three closed-form controls:

- identical fits give the interval [0, 0];
- log10(10 y) = 1 + log10 y leaves every replicate slope unchanged;
- doubling both raw b columns leaves every slope unchanged.

### `ols`

Matches R `lm`, `summary.lm` and `confint` at 1e-9 to 1e-10. The two differ only in algorithm (QR
in R, centred sums of squares here). `r_squared` is MSS/(MSS + RSS), as in `summary.lm`. A perfect
fit returns zero standard errors, infinite t and p = 0, with a `perfect_fit` warning. R prints an
"essentially perfect fit" warning in the same case. Constant x or y is refused.

### `major_axis`

The slope is the first principal axis of the covariance matrix. The slope interval is the exact
interval of Warton et al. (2006, Biol. Rev. 81:259), computed as smatr 3.5.2 `slope.test` and
`line.cis` compute it. Equivalence with the Jolicoeur (1990) construction has not been checked, so
it is not claimed. smatr returns the two raw roots in every case and only warns when the region
passes through the vertical. palaeokit names the shape instead:

- `bounded`: the slope lies between the roots, given as `slope_interval`;
- `through_vertical`: the two rays slope ≤ low and slope ≥ high. `slope_interval` is None, the
  roots are in `slope_bounds`, and a warning is raised;
- `unbounded`: the discriminant is negative and every slope is plausible.

The intercept interval is smatr's large-sample form a ± sqrt(F(conf; 1, n−2) var_a). The test of a
declared slope is smatr's correlation between the residual and fitted axes,
F = r²/(1−r²)(n−2), with p from `scipy.stats.f.sf` rather than `1 - pf()`. MA depends on the
measurement scale, which is always stated in a diagnostic. A perfect line returns the degenerate
interval [b, b], no test and a `perfect_fit` warning.

### `rma_groups`

Implements Warton et al. (2006) as smatr implements it:

- **Common-slope test** (`slope.com`): LR = Σ (n_i − 2.5) log(l1b l2b / det_i), the Bartlett-type
  −0.5 correction, χ² on g − 1 df.
- **Common slope**: the weighted maximum-likelihood fixed point, using smatr's iteration and weights.
- **Common-slope interval**: the roots of the corrected LR at χ²(conf; 1).
- **Elevation test** (`elev.com`): Wald χ² on g − 1 df for equal intercepts along the common slope.

**Difference by design.** smatr stops its fixed-point iteration at |Δb| < 1e-6 and finds the
interval roots with `uniroot(tol = 1e-4)`. palaeokit iterates to |Δb| ≤ 1e-14 and solves the roots
with `brentq` to 1e-14. The R oracle evaluates smatr's own `slope.com` and `elev.com` with only
those two tolerances tightened, to 1e-13. The generator substitutes the text in smatr's internal
`b.com.est` and `com.ci` and re-evaluates them. On the four oracle data sets the stock `sma()`
output differs from the converged values by up to 9e-7 in the common slope and 1.4e-6 in the LR.
The generator also checks each case against the stock `sma(y ~ x * g)` and
`sma(y ~ x + g, type = "elevation")` to 1e-4 (LR) and 1e-3 (Wald).

**Further differences.** smatr accepts groups of one pair and removes them from the degrees of
freedom. palaeokit refuses any group with fewer than three pairs (`group_too_small`), because a
per-group slope interval needs n − 2 ≥ 1. smatr's robust (Huber) option and its
measurement-error matrices `V` are not implemented. When the slope test rejects at 1 − confidence,
the result warns that the common slope and the elevation test should not be interpreted. The
default `method` is `rma`; `major_axis` uses λ = 1 throughout, as smatr's `method = "MA"` does.

For both methods, opposite within-group covariance signs give `discordant_slope_signs` before
common-slope or elevation inference. The RMA likelihood can assign equal slopes in magnitude to
groups with opposite directions. A zero group covariance, or zero pooled covariance during MA
iteration, gives `zero_covariance`.

### `t_test`

Identical to R `t.test`:

- `less` and `greater` refer to mean(x) − mean(y);
- one-sided intervals are half-open, so the infinite end is reported as ±inf;
- the refusal rule for essentially constant data is R's: SE < 10 ε max(|mean_x|, |mean_y|).

The variance check is R's `var.test`, an F test of var(x)/var(y) = 1. It warns only under
`variance="student"`, where unequal variances matter. PAST documents the same Welch
(unequal-variance) and Student tests; no PAST capture was compared.

### `permutation_test`

Oracle: every one of the choose(11, 5) = 462 splits enumerated with `combn` in R, written
independently of palaeokit, for both statistics and all three alternatives.

- **Statistic:** mean(x) − mean(y) or median(x) − median(y), named by `statistic`.
- **Two-sided:** compares |T|.
- **Ties:** "at least as extreme" allows a relative tolerance of 1e-9 × max(1, |T_obs|). Permuted
  sums in a different order can otherwise miss exact ties by one unit in the last place. The R
  enumeration applies the same rule as part of the definition.
- **Exact or Monte Carlo:** exact when choose(n, n_x) ≤ `permutations`, with p = count / splits;
  otherwise seeded Monte Carlo with p = (b + 1)/(m + 1). The Monte Carlo path is checked by its
  determinism, by the (b + 1)/(m + 1) arithmetic and by its agreement with a larger run
  (`tests/test_univariate.py`).

PAST's exact test is only available when the number of permutations is small, and it uses the same
null distribution.

### `mann_whitney`

- **Statistic:** U for x, which is the sum of x's mid-ranks minus n_x(n_x + 1)/2. This is R's `W`.
  PAST reports min(U_x, U_y) instead; the p-value is unchanged.
- **Exact distribution:** palaeokit counts it in exact integers with a generating function.
  R's `pwilcox` normalises `cwilcox` counts (Löffler 1983 formula, R ≥ 4.6.0) in floating point; the
  oracle allows 1e-10 relative.
- **`method="auto"`:** uses R's rule, exact when there are no ties and both samples have fewer than
  50 values.
- **Exact with ties:** `method="exact"` with ties is refused (`ties_present`). R falls back to the
  normal approximation with a warning. PAST's exact test (n ≤ 26) enumerates group assignments and
  so admits ties; palaeokit offers `permutation_test` for that.
- **Normal approximation:** as R computes it, with the tie-corrected variance and, unless
  `correct=False`, a continuity correction of 0.5 sign(U − n_x n_y/2) in the two-sided case.
- **Effect sizes:** U/(n_x n_y), which equals PAST's Vargha–Delaney A, and the rank-biserial
  correlation 2A − 1.

### `kruskal_wallis`

H with the tie correction, χ² on k − 1 df, as R `kruskal.test` and PAST compute it. Dunn's z uses
the pooled mid-ranks and the tie-corrected variance, as `dunn.test` and PAST do. The p-value is two-sided.
`dunn.test` reports one-sided p by default, so the oracle uses `altp = TRUE`. palaeokit's pair
`"b - a"` has z = −Z(`"a - b"`) in dunn.test's table.

**Holm adjustment: comparator discrepancy, explained.** `dunn.test`'s Holm column is not monotone.
It multiplies each sorted p-value by (m − i + 1) without carrying the running maximum. The generator
prints both columns on every run. On the oracle data the raw two-sided p-values are
(0.0506, 0.0821, 0.000165). dunn.test's Holm column is (0.1013, 0.0821, 0.000496), while
`p.adjust(method = "holm")` gives (0.1013, 0.1013, 0.000496). On a smaller example, with raw p
(0.1301, 0.00494, 0.2249), the columns are (0.2603, 0.0148, 0.2249) and (0.2603, 0.0148, 0.2603).
In both, a larger raw p-value receives a smaller adjusted value. palaeokit follows `p.adjust`, the
standard monotone step-down form. The oracle takes z and raw p from `dunn.test` and adjusted p from
`p.adjust`. Under dunn.test's own stopping rule the rejections coincide, but only the monotone
values are valid as adjusted p-values.

### `anova`

F, the sums of squares and eta² = SS_between/SS_total match `aov`. Tukey HSD matches `TukeyHSD`
in its differences, its adjusted p-values (`studentized_range.sf` against R's `ptukey`, about
1e-10 apart; `?Tukey` documents a 16-point Legendre quadrature) and its interval form. `?Tukey`
says `qtukey` is accurate only to the 4th decimal place, so the oracle re-solves the quantile with `uniroot` on `ptukey` to 1e-14 and asserts that `TukeyHSD`'s
own bounds agree with it to 1e-6.

The variance checks are Levene's test in its median-centred (Brown–Forsythe) form, the default of
`car::leveneTest` and one of PAST's two variants, and Bartlett's test. car is not installed, so the
Levene oracle is its definition evaluated in base R: `anova(lm(|x − group median| ~ g))`. A group
with a single value is allowed and warned. All-singleton designs, and designs with no within-group
variation, are refused. Welch's ANOVA, which PAST offers, is not provided; `kruskal_wallis` is the
suggested alternative.

### Plots

`regression:line` serves `rma`, `ols`, `major_axis`, `rma_groups` and `rma_paired`:

- raw points with the fitted line or lines, on log axes when `transform="log10"`;
- for `rma_groups`, each group's own line (solid) and the common slope through each group's
  elevation (dashed);
- for `rma_paired`, fits a and b, with the bootstrap interval in the legend.

`univariate:groups` draws a box or strip plot of the compared samples, titled with the test and its
p-value. All five plots are smoke-tested with the Agg backend.

## Stratigraphy, ranges and time series

Domain `stratigraphy`. Oracles live in `oracles/stratigraphy/`; R values are written by
`references/r/stratigraphy_oracles.R` (R 4.6.2; divDyn 0.8.3, lomb 2.5.0, Kendall 2.2.2, stats 4.6.2);
the CONISS rioja reference is the frozen `references/r/coniss-reference.json` (rioja 1.0.7).

### Time direction (`ranges`, `range_through_diversity`, `turnover`)

Origination and extinction swap if time runs the other way, so the direction is never inferred.
`older="larger"` declares depths or ages before present (larger is older); `older="smaller"` declares
bin numbers or calendar years running forward. Tables may be in either order; results stay in table
order. Checked both ways against divDyn: forward bin numbers, and a youngest-first table with ages
against `divDyn(..., revtime = TRUE)`.

### CONISS (`coniss`, ported kernel)

- The kernel of palaeo-agent 0.2 (sprint 14) is unchanged: coordinates are the nearest binary64 values
  to exact proportions or their square roots, every merge decision is exact rational arithmetic, and
  every reported number is the nearest binary64 value of an exact rational. All 25 golden-master
  records (including refusals) reproduce exactly through `tests/legacy_adapters/coniss.py`.
- **Positions.** 0.2 required strictly increasing positions. palaeokit accepts the strictly monotonic
  positions that the `Positions` container guarantees, increasing or decreasing: adjacency is table
  order and positions only label levels and zones. A reversed table need not give the mirrored
  hierarchy, because exact ties break towards the lowest table index. Positions are required
  (`missing_positions`), so the caller always declares the order being zoned.
- The adapter keeps 0.2's position grammar (plain decimal tokens, strictly increasing). palaeokit's
  `Positions` parses tokens with `float()`, which accepts `"1_0"` as 10; golden record 5 refuses it
  only because the adapter applies the old regular expression.
- Merge cost is Ward's increase in within-zone sum of squares on squared Euclidean distance, as
  `rioja::chclust(dist(X)^2, "coniss")`. Dendrogram heights are the cumulative dispersion (rioja's
  heights); individual merge costs are not monotone.
- Retention is 1 + the longest prefix of split ranks whose gain exceeds the broken-stick expectation
  (Bennett 1996), as in 0.2. Later exceedances are reported, not used.
- Result fields keep 0.2's record names inside the tables (`left_first_id`, `split_rank`,
  `within_ss`, ...). The last merge has no runner-up: `runner_up_cost` is NaN in the table.
- Not ported: 0.2's saved-result tamper checks. palaeokit's generic `save`/`inspect_bundle`/`replay`
  replace them (`test_save_and_replay_reproduce_exactly`, zero tolerance).

### Ranges and range-through diversity

- First appearance is the oldest level with the taxon present, last appearance the youngest. Any
  positive cell is an occurrence; Counts and Abundance reduce to presence. `horizons` counts levels
  with the taxon present; `range_length` is |last - first| in position units. Taxa present nowhere
  are listed in an `absent_taxa` diagnostic and have no row.
- `range_through_diversity` follows divDyn: `range_through` = divRT, `sampled` = divSIB,
  `first_appearances` = tOri + tSing and `last_appearances` = tExt + tSing (single-level taxa
  included), `through` = tThrough. divDyn reports NA for categories that are impossible at an edge bin
  (for example tExt in the oldest bin); palaeokit reports 0, their value by definition.

### Turnover rates

Bins below run from oldest to youngest. Rates use natural logarithms. Each three-timer correction
uses the observed sampling probability `s[i] = t3[i] / (t3[i] + tPart[i])`. The lower two-timers
`t2d` cross the older boundary and the upper two-timers `t2u` cross the younger boundary.

| Estimator | Origination in bin i | Extinction in bin i |
| --- | --- | --- |
| Foote per capita | ln((tThrough + tOri) / tThrough) | ln((tThrough + tExt) / tThrough) |
| Three-timer, `correction="none"` | ln(t2u / t3) | ln(t2d / t3) |
| Three-timer, `"adjacent"` (default) | ln((t2u / t3) × s[i−1]) | ln((t2d / t3) × s[i+1]) |
| Three-timer, `"focal"` | ln((t2u / t3) × s[i]) | ln((t2d / t3) × s[i]) |
| Gap-filler | ln((t2u + tPart) / (t3 + tPart + tGFd)) | ln((t2d + tPart) / (t3 + tPart + tGFu)) |

Foote uses range-through boundary crossers and excludes single-bin taxa. The adjacent convention
follows divDyn's corrected three-timer rates. PAST 5.4 uses focal-bin sampling (manual pp. 293–294).
The raw three-timer, Foote and gap-filler fixtures retain their original divDyn values. A hand-counted
seven-taxon assemblage checks both sampling corrections. [divDyn rate definitions](https://divdyn.github.io/reference/divDyn.html)

Rates default to per bin. Supplying positive `durations` in input row order divides each estimate
by its own bin's duration. A scalar gives all bins that duration. Negative corrected rates are
retained. Missing neighbours, zero denominators and logarithms of zero give NaN with an
`undefined_rate` diagnostic. Gap-filler origination needs bin i−2 and extinction needs bin i+2.

### Range confidence intervals (`range_ci`)

- Under uniform recovery, `single_endpoint` extends the observed range by a fraction
  α = (1 − C)^(−1/(H−1)) − 1. For `total_range`, α solves C = 1 − 2(1 + α)^(−(H−1)) +
  (1 + 2α)^(−(H−1)). PAST 5.4 (p. 290) attributes these formulas to Strauss & Sadler (1989) and
  Marshall (1990). Rational truth tables check the inversion and simulation checks coverage.
  A single horizon gives NaN and the `single_horizon` diagnostic.
- `method="marshall"` uses the gaps between successive fossil horizons. Supply a `ranges()` result
  or explicit `gaps`. The assumption is continuous sampling with independent gaps drawn from a
  common continuous distribution throughout the section. The population gap `quantile` q gives
  the extension length for either endpoint separately. The second probability, `confidence` C,
  specifies how confidently the observed gaps bracket that length. Both default to 0.95.
  [Marshall (1994)](https://doi.org/10.1017/S0094837300012938)
- For N gaps and B distributed as Binomial(N, q), choose the largest lower rank l with
  P(B < l) ≤ (1−C)/2 and the smallest upper rank u with P(B ≥ u) ≤ (1−C)/2. The ordered gaps
  at those ranks are the extension limits. Rank 0 supplies the physical lower limit of zero.
  Rank N+1 gives an open upper limit (`upper_unbounded=True`, NaN, `unbounded_gap_interval`).
  At q = C = 0.95, 72 gaps are needed for a finite upper limit. Five gaps bracket the median
  with confidence 20/32 between the second and fourth ordered gaps.

### Lomb-Scargle periodogram

- **Comparator discrepancy (explained).** lomb 2.5.0's `lsp` computes the time offset as
  tau = atan2(sum sin(w t), sum cos(w t)) / (2 w), where Scargle (1982) and Press et al. (1992) use
  2 w t inside the sums. For uneven times its power is therefore not the least-squares periodogram
  (differences up to 0.03 in standard power on the oracle data). palaeokit follows Scargle. The
  generator shows that lsp's own loop with 2 w equals an explicit least-squares fit to 1e-12, and the
  power oracle is that fit (base R `lm(y ~ 0 + cos(wt) + sin(wt))`) on lsp's grid. lsp's grid and false-alarm
  functions are used as they are.
- Grid as lsp: from 1/span in steps of 1/(span * oversampling) to floor(n * oversampling / 2) steps,
  limited by `min_frequency` and `max_frequency`. Frequencies are in cycles per position unit.
- `standard` normalisation divides by sum((y - mean)^2) (power in [0, 1]); `press` divides by 2 var(y).
- `p_value`: for `standard`, Baluev's (2008) false-alarm probability as `lomb:::pbaluev`; for `press`,
  1 - (1 - exp(-z))^M with M = 2 n_frequencies / oversampling. lsp switches to the approximation
  M exp(-z) when that is below 0.01; palaeokit always uses the full form, computed stably.
  `significance_level` is the power whose false-alarm probability equals `alpha` (for `standard`, the
  root of pbaluev; lsp's own golden-section search is approximate, so the oracle uses `uniroot`).
  At four observations the exponent (n−4)/2 is zero. If the endpoint probabilities on [0, 1]
  do not bracket α, the spectrum and peak probability are reported with
  `significance_level=None` and a `threshold_unavailable` diagnostic.
- `detrend` is explicit: "mean" (lsp, PAST), "linear" (least-squares line, checked by feeding lm
  residuals to the oracle), "none" (checked by exact pure-sinusoid cases). A sine or cosine term that
  vanishes at every sample (for example the sine at the Nyquist frequency of evenly spaced data)
  contributes zero instead of 0/0. A series whose detrended residuals are at most 1e-12 of max |y| is
  refused (`constant_series`), so an exactly linear series under `detrend="linear"` gives no spectrum
  of rounding noise.

### ACF and CCF

- As `stats::acf` and `stats::ccf`: the biased estimator (sums divided by n); the white-noise band is
  qnorm((1 + confidence)/2)/sqrt(n); default `max_lag` floor(10 log10(n / m)) with m = 1 or 2 series.
  The value of `ccf(x, y)` at lag k estimates cor(x[t + k], y[t]).
- Positions must be evenly spaced to 1e-9 relative; uneven series are refused (`uneven_spacing`), with
  `lomb_scargle` suggested. PAST's autocorrelation was not compared.

### Mann-Kendall

- S, the tie-corrected variance and tau are checked against `Kendall::MannKendall`, which computes in
  single precision (tolerance 1e-6 relative on varS and tau). Z and the two-sided normal p-value with
  continuity correction, Z = (S - sign S)/sqrt(var S), are checked in double precision against base R
  at 1e-12. Kendall's own `sl` uses the same definition; it agreed to 2e-5 relative (1.2e-9 absolute
  at p = 5.4e-5), the size of its single-precision tail arithmetic, and is not an oracle value. tau is
  S / sqrt((n0 - n1) n0), the tau-b of Kendall's `D`.
- The trend is of y against increasing position value: with decreasing positions (ages listed
  youngest first, say) S changes sign relative to table order.
- A series whose values are all tied is refused (`constant_series`); Kendall returns tau = 1 and
  p = 1 with an IFAULT 12 warning.
- `sen_slope` is the median of pairwise slopes (base R oracle); `sen_intercept` = median(y - slope t)
  is a convention checked only by an exact case.

### LOESS and running smoothers

- `loess` matches `stats::loess(y ~ t, span, degree, family, control = loess.control(surface =
  "direct", iterations = k + 1))` to about 1e-14 for degrees 0, 1, 2 and robustness on and off.
  R's default `surface = "interpolate"` gives slightly different values. `span` is limited to (0, 1].
  For span > 1 loess widens the neighbourhood beyond the data, and that rule was not checked.
  floor(n * span) must be at least degree + 2, because the farthest neighbour gets zero tricube weight;
  R only warns ("span too small") there. A local fit left rank-deficient by robustness weights is
  refused (`degenerate_local_fit`), where R would continue with a pseudo-inverse.
- Robustness weights are bisquare on residuals over 6 * median |residual|, as loess's `lowesw`.
  When that scale is at rounding level (below 64 eps of max |y|) palaeokit treats the fit as exact and
  keeps unit weights. R's threshold is the smallest normal double. Without the guard, rounding-level
  residuals of an exact parabola set arbitrary bisquare weights here and wrecked the local fits; R
  returns the parabola to 4e-14 on the same data (its residuals are presumably exactly zero more
  often), and so does palaeokit with the guard.
- PAST's smoother is LOWESS (Cleveland 1979, degree 1); `stats::lowess` was not matched.
- `running_smooth`: windows are odd numbers of samples, not distances; uneven spacing gives a warning.
  Edge rules: `nan` = `stats::filter(sides = 2)`, `keep` and `constant` = `stats::runmed` endrules,
  `tukey` = `runmed(endrule = "median")`, which applies `smoothEnds` to the running median with kept
  ends (not to the raw data), and `shrink`, checked by base-R loops.

## Morphometrics, spatial and directional statistics

Operations: `circular_summary`, `rayleigh`, `rao_spacing`, `watson_u2`, `watson_williams`
(`_circular.py`); `landmarks`, `outlines`, `procrustes`, `efa` (`_morphometrics.py`); `clark_evans`,
`ripley_k` (`_spatial.py`).

Comparators, run by `references/r/morphometrics_oracles.R` (R 4.6.2): `circular` 0.5.2, `shapes`
1.2.8, `vegan` 2.7.6, `Momocs` 1.4.1, `spatstat.explore` 3.8.5 and `spatstat.geom` 3.8.4. Momocs is no
longer on CRAN for R 4.6, so 1.4.1 was installed from the CRAN archive with
`remotes::install_version()`. `shapes`, `Momocs` and `remotes` were added to the git-ignored b2
library for this domain. The script writes `oracles/morphometrics/{circular,procrustes,efa,spatial}.r.json`.
Separately, `oracles/morphometrics/closed_forms.py` derives the values in `morphometrics.exact.json`
from polygon and lattice geometry, circular symmetries and coordinate-layout truth tables.
The Procrustes similarity-copy check is an invariant in `tests/test_morphometrics.py`.
The numerical Procrustes comparator is R. Refusals are in `morphometrics.edge.json`.

Three cases use the 2001 PAST case-study data through `$file` references (`directions.dat`,
`outlines.dat`, `paradox.dat` in `benchmarks/past/legacy-data/`) and are skipped when those files have
not been fetched. The case-study pages (studies 2, 4 and 11) print no numbers, only screenshots that the
offline copies do not include. So there is no `published` oracle, and these cases compare palaeokit
with R on the same file.

No discrepancy is open. Every difference below is deliberate.

### Directional statistics

| Topic | Comparator | palaeokit | Why |
| --- | --- | --- | --- |
| Reference frame | PAST: mathematical (0 = east, anticlockwise) by default, geographic optional. circular: `zero` and `rotation` attributes. | No frame is imposed. Every statistic is invariant to the zero direction and the sense of rotation, so the mean is returned in the input's own frame, reduced to [0, 360) or [0, 2π). The rose plot takes `orientation="mathematical"` or `"geographic"`. | Nothing numerical depends on the frame, and a silent conversion would be wrong for half of all users. |
| Axial data | PAST "Orientations": tests on doubled angles. circular: `modulo`/`type="axes"`. | `axial=True` doubles the angles. Rbar, circular variance and kappa describe the doubled angles. The mean, circular SD and CI half-width are halved back, so means lie in [0, 180). | The doubling trick the PAST manual describes (Davis 1986). R oracles double the angles explicitly. |
| Kappa | circular `A1inv`: a piecewise approximation (its help page cites Best & Fisher 1981). PAST: iterative solution of I1/I0 = Rbar. | Exact maximum likelihood: Newton iterations on A1(κ) = Rbar, with a Brent fallback, to 1e-12. Checked against base-R `uniroot` on `besselI`. circular's internals are never patched. | The approximation is off by about 0.5% (for example, Best-Fisher 3.1383 against the exact ML 3.1525 for the `circular-watson1-degrees` sample). It enters U², the Watson-Williams correction and the CI. |
| CI for the mean | PAST: Fisher (1983), and a bootstrap. circular: `mle.vonmises.bootstrap.ci`. | Von Mises large-sample normal interval: mean ± z/√(nκ̂Rbar), the observed Fisher information at the ML estimates. A warning when the half-width exceeds 45°. The interval is omitted (`interval_undefined`) when it would cover the circle. | A closed form with a named method, checked against circular's `mle.vonmises(x, kappa = κ̂)$se.mu`. |
| Rayleigh p | circular `rayleigh.test`: the second-order expansion for n < 50 and plain exp(−Z) from n = 50. PAST: the expansion (Mardia 1972, per its manual) at every n. | The expansion at every n, clipped to [0, 1], as in PAST. The statistic reported is Z = nRbar². Rbar is also given, because it is what circular reports. | The expansion is more accurate at every n. For n ≥ 50 the R case evaluates the expansion from circular's Rbar. |
| Rao's spacing p | PAST: linear interpolation in Russell & Levitin (1995). circular: a table bracket only. | Seeded Monte Carlo under uniformity, (b + 1)/(m + 1), with resolution 1/(m + 1) (default m = 9999). U is always in degrees of the analysed circle. | A continuous p-value at a stated resolution, with no copied table. R simulates 200,000 samples per case. Tolerance: 4 binomial SEs of both estimates plus 1/(m + 1). Test p-values were chosen near 0.23 and 0.07, where the comparison discriminates. |
| Watson's U² (one sample) | PAST 5.4 offers only the one-sample fit to a von Mises distribution, with critical values from Lockhart & Stephens (1985). circular `watson.test(dist="vonmises")` uses the same statistic with the Best-Fisher κ and prints a bracket. | Same statistic at the exact ML κ. The p-value comes from a parametric bootstrap: draws from the fitted von Mises distribution, with μ and κ re-estimated each time. | The R oracle recomputes U² from circular's exported `pvonmises` at the exact κ: 0.069080 against circular's 0.0684 with the approximate κ. For that sample the table bracket is p > 0.10, and both the palaeokit and R bootstraps give p ≈ 0.22. |
| Watson's U² (two samples) | circular `watson.two.test`: a bracket p. Its tie handling depends on input order. | Statistic n₁n₂/N² Σ t_k(d_k − d̄)² over distinct pooled values, which is identical to circular without ties. Permutation p: exact enumeration when C(N, n₁) ≤ 20,000, otherwise seeded Monte Carlo. | An order-free tie rule (diagnostic `tied_angles`). The R cases contain no ties. Exact p is checked against full enumeration in R (1716 and 462 splits), and Monte Carlo p against an R simulation. |
| Watson-Williams | circular: F = g(n − k)(ΣR_j − R)/((k − 1)(n − ΣR_j)) with g = 1 + 3/(8κ) and the Best-Fisher κ of the combined sample. PAST (two samples): Mardia's (1972) correction, which depends on Rbar. | circular's form with the exact ML κ of the combined sample (the estimate under H0). `uncorrected_statistic` = F/g. | The kappa-free part is compared with circular's F divided by its own g. In the `circular-ww-two` case palaeokit gives F = 40.394 and circular 40.395. PAST's correction is not reproduced. |
| Concentration check | `circular::equal.kappa.test` (GPL-2 offline numerical comparator), which `watson.williams.test` runs and warns on at p < 0.05. Low-κ warning below 2 (two groups) or 1. | Clean-room implementation of the three-regime equal-concentration test of Mardia & Jupp (1999, §7.4) and Jammalamadaka & SenGupta (2001, §5.3), reported as `concentration_test`, with warnings `unequal_concentration` and `low_concentration`. It is skipped (diagnostic) when a group has fewer than 5 angles, because the transformed weights 4(n − 4)/3 and (n − 3)/0.798 are then not positive. | Matches the offline `circular::equal.kappa.test` comparator's statistic and p-value across all three regimes: Rbar < 0.45, 0.45 to 0.7, and > 0.7. |
| Minimum sizes | circular warns. | Refused (`insufficient_angles`): summary and Rayleigh need n ≥ 2, Rao n ≥ 4, one-sample U² n ≥ 5, and each two-sample group n ≥ 2. Watson-Williams needs at least two groups of two. | Below these sizes the statistic is undefined or degenerate. |

### Landmarks and Procrustes

| Topic | Comparator | palaeokit | Why |
| --- | --- | --- | --- |
| Input layout | PAST: specimens in rows, x1 y1 x2 y2 .... shapes: a k × 2 × n array. | Accepts (n, k, 2) arrays and PAST rows (array, DataFrame or `measurements`). At least 3 landmarks are needed. A specimen whose landmarks all coincide is refused. Collinear specimens are accepted with a warning. | Collinear shapes are valid points in shape space and the optimal rotation stays unique. Coincident ones have no size. |
| Superimposition | PAST: Rohlf & Slice (1990) iterative fit. shapes `procGPA(scale = TRUE)`: full GPA with optimal scaling. | Partial GPA: each specimen is scaled to unit centroid size and rotated to the consensus. The consensus is re-estimated as the mean rescaled to unit size, until it changes by less than `tolerance` (1e-10). | Partial superimposition at unit centroid size, as specified for this toolkit. The oracle runs `procGPA(scale = FALSE)` on configurations pre-scaled to unit size, which is the same fixed point. Full GPA (optimal β_i) gives a slightly different mean and is not offered. |
| Consensus | procGPA(scale = FALSE): the raw mean of the aligned configurations (size < 1). | Rescaled to unit size. | Aligned coordinates and ρ are unaffected. Compare consensus shapes, not sizes. |
| Reflection | shapes: off by default. PAST: optional. vegan `procrustes`: always allowed. | `reflection=False` by default. | Reflection is a different biological statement. The vegan identities assert which case each test exercises: the R script stops if det(R) has the wrong sign. |
| Distances | shapes `riemdist`: ρ. vegan symmetric: ss = sin²ρ. | `procrustes_distance` = ‖Z_i − M‖ (partial Procrustes distance between unit-size shapes) and `rho` = 2 asin(d/2) (Riemannian). | Both are standard. ρ matches `riemdist`. For two specimens each lies ρ/2 from the consensus, which gives the vegan identity. |
| Orientation | procGPA picks its own final orientation. | The aligned set keeps the first specimen's orientation. | The common orientation is arbitrary. Oracles compare Gram matrices and distances. |
| Tangent PCA | PAST: projection X(I − mm′). prcomp/procGPA: various tangent coordinates. | X(I − mm′) at the unit consensus. PCA of the centred tangent coordinates with N − 1 divisor. At most min(n − 1, 2k − 4) non-zero axes. Each eigenvector's largest loading is positive. | Matches prcomp built from procGPA's alignment. Measured agreement: ρ 1e-10, eigenvalues 4e-8 relative, scores 4e-9 absolute. One further rotation step moves procGPA's output by 4.6e-9 (measured in the generator), and that limits the agreement. |

### Outlines and elliptic Fourier analysis

| Topic | Comparator | palaeokit | Why |
| --- | --- | --- | --- |
| Outline input | PAST 5.4: specimens in rows. Case study 4 (2001): an x and a y column per specimen, with the repeated header label "y". Momocs: a list of m × 2 matrices. | `outlines()` takes lists of m × 2 arrays (ragged allowed), (n, m, 2) arrays, tables with `layout="specimens_by_coordinates"` or `"points_by_specimens"`, and PAST .dat files (path or bytes) with repeated coordinate labels (`read_past` requires explicit disambiguation). A repeated closing point is dropped. Repeated consecutive points are dropped with a warning. At least 3 distinct non-collinear points are needed. | One container for both PAST layouts and real files. |
| Coefficients | Momocs `efourier`: the Kuhl & Giardina formulas with t = 0 at the last listed point. | The same formulas with t = 0 at the first listed point. | The natural reading of a point list. The R oracle hands Momocs each outline rotated by one point, and the raw coefficients then agree to 9e-16. |
| Harmonic limit | Momocs silently caps `nb.h` at m/2. PAST: "only the first N/2 harmonics should be used". | Refused above floor(m/2) (`too_many_harmonics`). | The Nyquist limit, stated rather than silently applied. |
| Centre (A0, C0) | Momocs `ao`, `co` = 2 Σ x_p Δt_p / T, a vertex average weighted by the preceding segment. | The exact arc-length mean of the polygon. | Checked by base-R midpoint quadrature (2^18 nodes; measured agreement 4e-11). Momocs's DC terms are not compared. |
| Normalisation | Momocs `efourier_norm`, after Kuhl & Giardina (1982), can return A1 = −1 when Aa·Cc < 0. | `"kuhl_giardina"` takes θ = ½ atan2(2(a1b1 + c1d1), a1² − b1² + c1² − d1²), rotates by ψ = atan2(c1*, a1*) and divides by first-harmonic semi-major axis E, giving A1 = +1. `"size"` divides the raw coefficients by E. `"none"` reports raw coefficients directly. | The R oracle multiplies Momocs's coefficients by sign(A1). The choice of either major-axis endpoint can still reverse the signs of even harmonics (`starting_point_ambiguity`). |
| Tracing direction | Momocs retains the supplied traversal. | Kuhl–Giardina normalisation uses the signed polygon area to choose anticlockwise traversal. Reversing the trace about the first vertex changes the sign of sine coefficients B and D and preserves chirality. Raw and size-only modes retain the digitised traversal. | The R oracle applies the same reversal to the 51 clockwise cephala. Normalised coefficient differences are below 1e-15 on the cephala and the four synthetic outlines. |
| Unidentified size or phase | | Scale division requires E > 64 ε × perimeter. Full normalisation requires (E − minor axis)/E > √ε and a resolvable signed area, where ε is binary64 machine epsilon. | A vanishing first harmonic admits raw coefficients. A circular first ellipse admits raw or size-only coefficients. |
| Exact check | | A diamond of circumradius 3 produces two triangular coordinate waves a quarter-cycle apart. Their first amplitude is 24/π² and their second harmonics vanish. | An independent closed form checks the raw and size-only EFA outputs. |

### Point patterns

| Topic | Comparator | palaeokit | Why |
| --- | --- | --- | --- |
| Window | PAST: bounding rectangle or convex hull, user-adjustable area. spatstat: an explicit `owin`. | `window=` an explicit `(xmin, xmax, ymin, ymax)`, `"bounding_box"` or `"convex_hull"` (Clark-Evans only). Points outside an explicit window are refused. | The area drives every statistic. Data-derived windows are flagged (diagnostic `derived_window`), because they shrink the area and bias toward regularity. |
| Clark-Evans SE | spatstat `clarkevans.test`: SE = 0.26136 √A / n divided by the (Donnelly-corrected) expectation. Donnelly's own variance formula is not used. | Same as spatstat. | Verifiable against spatstat. Donnelly's (1978) variance would change z slightly. |
| Donnelly correction | spatstat: rectangles only (silently dropped otherwise). | Refused for convex hulls (`donnelly_needs_rectangle`). | The formula is derived for rectangles. |
| Two-sided p | spatstat: 2(1 − Φ(\|z\|)), which underflows to 0 below about 1e-16. | 2Φ(−\|z\|) through the survival function. | The same value where spatstat's is representable. The case-study-2 test (very regular tubercles) compares R and the expected distance, not the underflowed p. |
| Coincident points | spatstat: a warning. | Kept, with warning `coincident_points`. | They are data, but they distort nearest-neighbour statistics. |
| K normalisation | spatstat Kest: K = A Σ w_ij 1(d_ij ≤ r) / (n(n − 1)). PAST: n² in place of n(n − 1). | spatstat's n(n − 1). | Unbiased λ² under CSR. PAST's K is smaller by a factor (n − 1)/n. |
| Edge corrections | spatstat supplies `none`, `border` (reduced sample, λ = n/A) and `isotropic` (Ripley). PAST uses Ripley's correction. | The three estimators agree with the spatstat references to 1e-10 relative tolerance. Border K is NaN when no point lies at least r from the edge. Isotropic K requires r below half the window diagonal and a visible arc fraction above 64 ε for every counted pair. The refusal code is `unsupported_radius`. | At half the diagonal a circle centred in the rectangle touches only its corners. The default maximum radius is min(shorter side / 4, √(1000/(πλ))). The independent lattice count covers the uncorrected estimator. |
| Envelope | PAST: 1000 CSR simulations, a 95% interval. spatstat `envelope`. | The pointwise minimum and maximum of L(r) − r over `simulations` (default 99) binomial CSR patterns, seeded. | It is pointwise and is not a global test. The docstring says so. |

## Palaeoenvironmental calibration (`mat`, `wa`, `wapls`)

Comparator: `rioja` 1.0.7 (R 4.6.2), via `references/r/calibration_oracles.R`, which writes
`oracles/calibration/{mat,wa,wapls}.r.json`. Hand-computed cases are in `*.exact.json`. Bootstrap
bookkeeping is checked by enumerating every resample in `tests/test_calibration.py`
(`bootstrap.exact.json`), and refusals are in `calibration.edge.json`. The training data are
synthetic (seeded Gaussian responses) and committed inline. rioja's bundled datasets were not used,
because their upstream terms are unclear and rioja itself is GPL-2. WA-PLS was written from
ter Braak & Juggins (1993), not from rioja's C source.

No discrepancy is open. Every difference below is deliberate. Each states what rioja does, what
palaeokit does, and why.

### Shared to all three methods

Calibration matches a sample-labelled environmental vector to the training assemblage by exact
sample ID and reorders it to the assemblage. Missing, extra or duplicate IDs are errors. Plain
sequences follow training row order. Each performance row reports `n_predicted` (also `n`) and
`n_withheld`. The top-level counts describe the selected validation, or the apparent fit under
`validation="none"`. For bootstrap these are counts of distinct training sites. A site with any
finite out-of-bag prediction contributes one site-level mean squared error.

| Topic | rioja | palaeokit | Why |
| --- | --- | --- | --- |
| Input scale | Uses the species data as given. `paldist` squared chord on percentages is 100 times the proportion value. WA optima depend on row totals, and so do WA-PLS site weights. | Every training and fossil sample is closed to proportions first (diagnostic `closed_to_proportions`). Counts and the same data as proportions give identical results. | The cutoff gets a fixed scale (squared chord in 0..2), and results do not depend on how a table was declared. The oracles feed rioja proportions, which makes the two agree exactly. |
| Residual sign | `residuals()` and `performance()` use observed − predicted. `crossval.MAT` stores `residuals.cv` as predicted − observed. | `average_bias` is mean(observed − predicted). Positive bias means underprediction. Each result labels the sign in `average_bias_direction`. | Matches rioja's `performance`. |
| RMSE, R², biases | `.performance`: RMSE with no df correction; R² = cor²; average bias = mean residual; maximum bias = largest \|mean residual\| over 10 equal-width bins of the observed range (`cut(..., include.lowest = TRUE)`, right-closed). | Same definitions. When predictions are withheld, each bin averages the residuals it has. rioja's `tapply(mean)` would instead return NA for that bin and drop it. | Identical when nothing is withheld, which is every rioja comparison. Withholding exists only in palaeokit. |
| Bootstrap RMSEP | `sqrt(mean_i mean_b (x_i − x̂_ib)²)` over out-of-bag predictions. The predicted value is the mean out-of-bag prediction. | Same. Replicate *b* draws `numpy.random.default_rng(seed).integers(0, n, n)`. | rioja's definition. Random streams cannot match, so the RMSEP is compared in distribution: one palaeokit run against the mean of 20 rioja runs, within 4 measured Monte Carlo SDs. The bookkeeping is checked exactly by enumerating all 27 resamples of a three-sample set. |
| Fossil SEP | `predict(..., sse = TRUE)`: `sqrt(v1² + v2²)`, with v1 the SD of bootstrap fossil predictions and v2 the RMSE of observed − mean out-of-bag prediction. | Same, under `validation="bootstrap"`. LOO gives no sample-specific error; `rmsep` is the model error. | Birks et al. (1990), as in rioja. |
| Taxon alignment | MAT `predict` merges to the union of taxa. WA and WA-PLS `predict` keep the model's taxa. | MAT keeps fossil-only taxa in the distance, so they raise dissimilarity. WA and WA-PLS drop them and re-close over the shared taxa. Both lists and each fossil sample's `unmatched_fraction` are reported. A fossil sample with no shared taxon is withheld (`no_shared_taxa`). | Follows rioja's behaviour, written down as a rule. Dropping fossil-only taxa in MAT would hide the no-analogue signal. |
| Taxa absent from a fold | In WA and WA-PLS leave-one-out folds, a taxon with no occurrence in the fold has no optimum or coefficient and drops out of the prediction. Verified with a singleton taxon. | Same. | Identical numbers. |
| Training taxa with zero total | `WA` and `WAPLS` refuse (`check.data`). | Treated as absent from the training set, and listed in diagnostic `empty_training_taxa`. | They carry no information, and a fossil table often brings the full taxon list. |
| Constant environment | WA deshrinking divides by zero. | Refused (`constant_environment`). | No gradient to calibrate. |

### MAT

| Topic | rioja | palaeokit | Why |
| --- | --- | --- | --- |
| Cutoff and abstention | Always uses the *k* nearest. | A query must share at least one observed taxon with its training set, including the in-bag sites of each bootstrap replicate. Of the *k* nearest analogues, only those with *d* ≤ `cutoff` contribute. Failure of either condition withholds the prediction. The same rule applies to fossil, leave-one-out and bootstrap queries. | The rioja comparisons use `cutoff=2`, the squared-chord maximum. A disjoint assemblage still has no analogue at that cutoff. |
| Apparent fit | `fitted.values` skip the rank-1 neighbour, assumed to be the sample itself. With duplicated samples, a later duplicate can keep itself as an analogue. | Each sample is excluded by identity, so the apparent fit equals the leave-one-out prediction (diagnostic `mat_apparent_is_loo`). | Self-exclusion by identity is exact. Duplicate cases are compared with rioja's `crossval`, where the two agree. |
| Leave-one-out | `crossval.MAT` has no `"loo"`. The oracle uses `cv.method = "lgo", ngroups = 1:n`, which is deterministic. | `validation="loo"`. | Same numbers. |
| Zero distances | Distances below 1e-6 are floored to 1e-6 for inverse-distance weights, with a warning. | Same floor. Warning `zero_distances` lists the identical pairs. | Matches rioja. The floor approximates the limit in which a duplicate dominates. |
| Ties | `order()` is stable, so ties go to training order. | `argsort(kind="stable")`. | Same. |
| `analogue_sd` | `Stdev`: SD of the *k* analogues' values. | SD of the qualifying analogues (all *k* when nothing is cut off). | Same when nothing is excluded. |

### WA

Optima, the inverse and classical deshrinking regressions, and tolerance down-weighting follow rioja
`WA(tolDW = TRUE, use.N2 = TRUE, tol.cut = min_tolerance)`:

- t² = Σ p (x − u)² / Σ p / (1 − 1/N2);
- an undefined t, or one below `min_tolerance`, is replaced by the mean tolerance (or 1 if that is
  itself below the cutoff);
- weights are p/t².

`min_tolerance` defaults to rioja's `tol.cut` = 0.01, which is in environmental units.

### WA-PLS

Components are made by two-way weighted averaging of the current residuals, orthogonalised against
earlier components and regressed on the residuals. Site weights are equal because rows are closed.
This matches rioja `WAPLS` to 1e-10 on fitted, leave-one-out and fossil values for three components.
One component equals WA with inverse deshrinking, an identity that `wapls.exact.json` checks.

At most min(n − 1, taxa − 1) components are allowed. If a component cannot be extracted in the full
fit, palaeokit refuses with `insufficient_components`. In a cross-validation fold, predictions
for every component already extracted remain usable. The unavailable component and those above
it are withheld. Each component's `n`, `n_predicted` and `n_withheld` report its own coverage.

The caller declares the number of components. `component_performance` reports apparent and
cross-validated statistics and the percentage change in RMSEP per component.

## Cycle 3 • Section records and unitary associations

`Sections` groups consecutive rows. `direction` describes row order within
each block. All heights increase upwards, including paired FAD, LAD columns.
Negate positive-down depths first. A zero is an observed height. A null is
an unobserved endpoint. Converting incidence to events uses the first and
last observed height and preserves ties. The reverse conversion needs both
endpoints for each observed taxon and fills ranges at the union of endpoint
heights. It marks the output inferred. It loses barren levels, within-range
absences, original IDs and non-endpoint samples. Exclusion keeps original
heights, records a reason and removes a section if all its samples go.

### Supported text profiles

Pass paths, bytes or multiline UTF-8. Every file gets a separate input
hash. Explicit keyword companions replace PAST's directory search. PAST 5.4
pp. 14–16 name the families without specifying every vendor dialect.
These are the accepted exchange subsets. No claim of full archival coverage.

* PAST legacy whitespace tables start with a dot and taxon names. Each
  sample starts with its full colour-prefixed ID, e.g. `_0_1-4`. The modern
  tab form uses a colon, two header rows and colour, symbol and name fields.
  Each contiguous colour run forms a new section, including recycled colours.
  Section IDs come from unique common prefixes before the last hyphen when
  possible, otherwise from one-based run numbers. Cells are binary.
* BioGraph uses a standalone `SAMPLES` header followed by rows of section,
  horizon and present taxon codes, or `DATUM` followed by section, taxon,
  FAD and LAD (dot or question mark for missing). Optional `dictionary=`
  supplies DCT codes and names. In this delimited subset plain names without
  codes are numbered from one. Quote text containing spaces.
* RASC follows the coded sequences in [GSC Open File 922, p. 39](https://publications.gc.ca/collections/collection_2018/rncan-nrcan/m183-2/M183-2-922-eng.pdf#page=44).
  Each DAT row gives the well ID then event numbers joined with hyphens at
  ties. Each DEP row (`depths=`) gives the same ID then one height per
  distinct level. DIC (`dictionary=`) uses the same numbered layout as DCT.
  Prefix event names with FAD or LAD to pair them. A bare name occupies
  the first slot only. This is a whitespace profile without punch-card
  continuations or implicit depth direction.
* [CONOP9 Quick Reference, 2003](https://paperzz.com/doc/7442507/quickreference.pdf)
  DAT gives taxon number, type (1 FAD or 2 LAD), section number, height,
  increasing level number, allowed move (same as type) and optionally one
  or two unit weights. EVT (`events=`) gives number, nickname, name.
  SCT (`sites=`) gives number, abbreviation, fence order, name and inclusion
  flag 1. Only these standard unweighted range endpoints are representable.

### Guex (1991), steps 1–9

Fill occurrence ranges within sections and remove proper subsets locally
before tallying taxon superpositions, at most once per section and ordered
pair. Co-occurrence takes priority. Opposed orders imply virtual overlap.
Enumerate all maximal cliques by pivoted Bron–Kerbosch, retaining the full
list as `maximal_cliques`. Candidates for ordering (`cliques`) must contain
a globally maximal range-through horizon. Clique indices are zero-based
in lexical membership order. UAs and horizons in charts use geological
order with UA 1 oldest. Compare named sets across implementations.

Following [Monnet (2016), Fig. 2 and discussion](https://pepite-depot.univ-lille.fr/LIBRE/HDR/2016/HDR2016LIL104_Version_partielle.pdf#page=62),
sum distinct supporting taxon arcs plus their section frequencies in each
direction. Each pair with two positive totals contributes one contradiction.
Equal votes leave the pair unordered. Preserve the graph votes and Tarjan
components before any deletion. For each cyclic component remove its
weakest fractional majority, breaking ties by smaller supporting total,
then named clique order. Repeat until acyclic. PAST pp. 283–285 leave
details of weakness, path merging and tie handling open. We retain counts
and predecessor lists for longest paths and one representative path.
Merge off-path cliques into feasible positions of greatest Jaccard similarity
to that path, preferring earlier levels. Reinstate separated virtual pairs
and reversals of residual superpositions by extending both ranges to meet
at the intervening midpoint rounded down. Fill intervals and compact
adjacent subsets until maximal. Report adjacent D as the sum of the two
directional proportions lost. Correlate original nonempty samples by set
containment. Reproducibility codes are 2 for a unique identification, 1 for
a possible assignment and 0 for no evidence. Null endpoints mark barren beds.

The Case 14 target is the PAST 5.4 p. 285 chart. Its third UA includes
*subpyreneica* (six species), consistent with range-through repair. The
earlier 2001 illustration has five there. The [2001 numerical exercise](https://palaeo-electronica.org/2001_1/past/pastprog/study14tips.html)
checks reproducibility, cycle and contradiction counts. The Monnet check
uses four constructed sections encoding the illustrated graph relationships
and tests the printed cliques, opposing votes and merger. It does not claim
to reconstruct every drawn sample.

## Cycle 3 • Cladistics

`Characters` preserves distinct missing (?), gap (-), uncertain ({01}) and
polymorphic ((01)) cells. Commas separate longer state symbols within sets.
Specify alphabets if order differs from numeric 0 through max or lexical
symbol order. `gap="extra_state"` appends a terminal state to each affected
alphabet. Otherwise a gap permits any state, like ?. Actual polymorphism
requires explicit recoding before analysis. NEXUS reads one discrete
STANDARD DATA or CHARACTERS matrix with labelled rows, NTAX and NCHAR,
MISSING, GAP, SYMBOLS and optional interleaving in taxon order. CHARLABELS
override A, B, ... . NEXUS state symbols are folded to uppercase unless
RESPECTCASE is present. Plain TNT xread uses NCHAR then NTAX, one taxon per
line and bracketed polymorphism. Supply character types and weights to
the reader. No external commands, molecular ambiguity translation or
step-matrix programs are interpreted.

`disparity(data_type="discrete")` also accepts a Characters matrix.
Hamming comparisons require complete, unordered, equally weighted single
states. Missing data, gaps (including extra-state gaps), uncertainty and
polymorphism all require a prior scientific recoding decision.

### Parsimony and support

Fitch (1971) costs one per change. Wagner (Farris 1970) costs absolute
differences in alphabet indices. Matrix mode honours individual order flags.
Supply whole weights as integers. They remain exact through hashing,
resampling, search and constrained subtraction. Whole-valued floats
canonicalise to integers. Refuse nonfinite floats and values at or above
the consecutive-integer limit of the input precision (at most 2⁵³).
Other floats use their short decimal representations. Python `Fraction`
inputs retain their numerator and denominator. A common denominator
puts all costs on one integer scale. JSON encodes integers wider than
2,048 bits as tagged hexadecimal to avoid decimal conversion limits.
Binary threshold decomposition applies to ordered interval states. Disjoint
ordered alternatives use Sankoff minimisation. The per-site table uses
unweighted steps on the first retained topology. Ensemble indices use
weights. Farris (1989) CI is sum(m)/sum(s), RI is sum(g-s)/sum(g-m), RC is
their product and informative CI retains sites where g exceeds m. Here s
is the realised cost. Unordered m and g are observed richness minus one
and the count outside the modal state. Ordered m spans the observed states.
Ordered g sums distances to a median, equivalently the sum of minority counts
across all binary thresholds. Alternating low and high leaves attains this
bound. This corrects the unordered-only approximation noted on PAST p. 138.
Unconstrained tips drop out. For nontrivial uncertainty enumerate the extrema
on the remaining tips, subject to the exact budgets. Zero denominators
give null.

Fix the outgroup (first row if unspecified) and insert labelled leaves on
every edge of the rooted ingroup, including the stem. The tree set comprises
resolved unrooted topologies displayed with an outgroup root. Retain all
resolutions of zero-change branches, including distinct placements of
identical tips. Missing lengths in the Tree mean topology only. Exhaustive
g1 is population central skewness of lengths over all (2n−5)!! trees.
Branch-and-bound uses partial-tree length as a lower bound by the triangle
inequality. Equality stays in the search. Exact search and constrained
Bremer fail on budget exhaustion. The latter excludes each nontrivial split,
assigning zero to those absent from at least one shortest tree.
Report the difference in the original weight units. Scores at or above
2⁵³ retain their integer or rational values. Use named table columns to
retrieve these scores, since the floating matrix view omits object columns.

Seeded heuristic replicates start with random greedy additions and then
apply steepest descent to complete trees. NNI exchanges incident subtrees,
SPR permits either component to change attachment, TBR both. Randomise tied
improvements and retain unique best topologies plus adjacent terminal ties.
No exhaustive walk of plateaus is implied. Move-limit truncation is separate
from heuristic status. Strict consensus requires unanimity, majority more
than half. Each character bootstrap replicate draws as many columns as
the input with replacement, multiplying original weights by multiplicity.
One majority-rule consensus per replicate votes on each clade. The ingroup
always votes 100%. Clade keys encode sorted names as JSON arrays.

ACCTRAN uses a bottom-up conditional cost table and a top-down pass through
all globally optimal choices. Prefer an admissible outgroup state among root
ties, then maximise the current edge change among conditional optima,
breaking remaining ties in alphabet order. Ambiguity refers to the full
optimal set before this trace. Reconstructions ignore weights on a fixed
tree, including zero-weight sites. The 2001 Case 6 recipe tests the pictured
H history, strict mammal clades and bootstrap majorities. The latter are a
small seeded demonstration. Number of heuristic ties is search-dependent.

For independent bootstrap checks, enumerate all 4⁴ draws on a conflicting
quartet and compare named clades on five tips and Case 6 to phangorn.
For each clade use five combined Monte Carlo standard errors plus one
vote, with SE = √[p(1−p)(1/B_R + 1/B_python)] for the R proportion p.
On the Case 6 matrix the split containing Anopolenus, Centropleura and
Clarella received 2,046 of 2,048 phangorn votes (99.90%). Six columns
(D, E, F, P, Q, T) distinguish these three from all other taxa. The
chance of missing all six is (18/24)²⁴ ≈ 0.001003. This calculation
concerns column inclusion alone. Other characters and ties can affect
the tree vote. The unseeded 100-replicate NNI illustration in the 2001
PAST 1.x `cladboot.gif` (50, 64, 38, 37, 37, 32%) cannot be reproduced
by these searches. Its percentages are unsuitable as numerical targets.

### Fossil fit

On a rooted binary tree use larger ages for older appearances. Date each
node by its oldest descendant. MIG sums parent minus child ages. SCI is the
fraction of nonroot internal nodes no older than their sister. Minimum
ghost time is the age span and maximum is summed age deficits from the
oldest tip. GER is (maximum − MIG)/(maximum − minimum) and MSM* is
minimum/MIG. See [Pol et al., stratigraphic fit](https://doi.org/10.1111/j.1096-0031.2003.00002.x).
The optional permutation test compares the lower tail of MIG over exchangeable
age allocations, with ties included and the standard Monte Carlo correction.
Exact enumeration visits each distinct assignment of the age multiset once.
Apply the common square-root-epsilon tie tolerance to MIG divided by maximum
ghost time so a change of time units leaves the tail unchanged.

With outgroup a fixed on `(a,((b,c),(d,e)));` and first appearances
50, 40, 30, 20, 10, strap 1.6-1 and palaeokit give MIG 50, GMin 40,
GMax 100, GER 5/6 and MSM* 4/5. SCI is 1/3 in strap and 2/3 here.
The ladder `(a,(b,(c,(d,e))));` gives 0 in strap and 1 here, reversing
when the ages reverse. A tie between a and the oldest ingroup tip gives
1/3 in strap. Tied sister cherries on the first tree count twice. These
probes support an older-or-equal internal node test in strap, including
terminal sisters. We retain the younger-or-equal test above. See
`phylogenetics/congruence.r.json` for raw SCI and tested gap indices.

## Cycle 3 • Composite event scales and geological correlations

### RASC, CASC and graphic correlation

Follow [Agterberg & Gradstein (1999)](https://doi.org/10.1016/S0012-8252(99)00007-0)
and the numerical development in [GSC Open File 922, pp. 6–20](https://publications.gc.ca/collections/collection_2018/rncan-nrcan/m183-2/M183-2-922-eng.pdf#page=11).
Use observed firsts, lasts or both. A tied pair gives half a vote in each
direction. Exclude events below the well threshold, then presort on the
fraction of other observed events outranked, counting a tie as half and
multiplying by the number of other events. Apply the ranking pair threshold
and absolute vote tolerance. Break each cyclic component at its weakest
absolute lead, then by relative lead and name. Modified Hay interchanges
rows and columns until no retained majority is reversed. Earliest/latest
ranks bound placements under the retained partial order.

Restore votes for scaling with its separate threshold. Distance units
are standard deviations of a difference. For each pair with support r and
earlier fraction p, compute z = Φ⁻¹(p), censoring at ±1.645 by default.
Weight uncensored direct distances by r exp(−z²)/(2πp(1−p)). Pool with
differences through each third event, weighting those by inverse summed
variances. The interval SE is a working independence approximation.
If no estimate survives, mark the fallback and omit its SE. Use the clipped
direct bound if available, otherwise a connected least-squares embedding
with low weight for censored links. Disconnected scales fail. Repeatedly
swap negative adjacent contrasts and accumulate distances from zero.
Coincident events can retain zero separation. PAST's additional options
and the original GSC normality tests are outside this scale definition.

CASC fits each well's height on scaled position with intercept, using
OLS or reduced major axis. Unusable wells have status codes. The Shaw
(1964) line of correlation takes explicitly ordered (reference, local)
ties for piecewise interpolation, with linear end extrapolation flagged.
Two automatic straight-line options use common events. Project heights
back to the reference axis and extend the union of observed ranges.

### Composite orders

[Alroy (1994)](https://doi.org/10.1017/S0094837300012677) requires each
FAE observed at or below an LAE to precede that LAE. Minimise additional
implied statements. Alternate earliest feasible last-event scores with
latest first-event ranks. For up to 16 taxa solve the criterion exactly
by subset DP. After a prefix of firsts, every last still open incurs one
more incidence when the next first is added. Close each last as soon as
its required firsts have occurred. Count tied optimal first orders. Larger
problems retain the deterministic iterative solution with a diagnostic.
These are rank scores for the parsimony objective, without likelihood fitting.

CONOP follows Kemple, Sadler & Strauss (1989) and the [CONOP course notes,
p. 26](https://www.paleosoc.org/assets/docs/extended-CONOP-COURSE-NOTES.pdf#page=26).
Honour all observed FAD-before-LAD relationships including co-occurrences.
For each proposed order, a within-well dynamic program minimises outward
extensions over nondecreasing occupied event levels, ignoring absent taxa.
Charge distance in distinct levels, event midranks (half weight at each
boundary of a crossed interval) or local height. Propose moving a random
event to another uniformly chosen admissible gap. Accept improvements and
ties, otherwise accept with probability exp(−increase/temperature).
Geometric cooling, best and current penalties and accepted versus feasible
proposals are reported separately. A complete schedule does not certify
global optimality. Unobserved placements remain null.

### Sequence slotting

Minimise the sum of distances between consecutive rows in an interleaving,
preserving each original order. See [Gordon, Clark & Thompson, eqs. 2–7](https://www.geos.ed.ac.uk/~thompson/assets/Gordon.pdf#page=4)
and [Clark (1985)](https://doi.org/10.1016/0098-3004(85)90089-5).
Use commensurate variables. Delta = 2 CPL/(APL+BPL) − 1, where APL and
BPL measure the original paths, following [Hounslow et al., supplement](https://kclpure.kcl.ac.uk/ws/files/66204638/revised_manuscript_with_figs_and_the_SI.pdf#page=81).
Reject infeasible paths, tied minima (16 machine epsilons relative) and
a zero denominator. Prefix states retain two sequence identities so that
neighbour restrictions survive traceback. Each constraint is a record with
a named `type` and the indicated one-based indices.

| PAST p. 292 | type | keys | meaning |
|---|---|---|---|
| 1 | near_neighbors | a,b | at most one intervening row |
| 2 | adjacent | a,b | consecutive in either order |
| 3 | a_before_b | a,b | A earlier |
| 4 | a_after_b | a,b | B earlier |
| 5 | a_b_a | a,b | consecutive A[a], B[b], A[a+1] |
| 6 | b_a_b | a,b | consecutive B[b], A[a], B[b+1] |
| 7, 8 | start_a, start_b | | first sequence |
| 9, 10 | end_a, end_b | | final sequence |
| 11 | no_b_between_a | a | forbid B before the next A after A[a] |
| 12 | no_a_between_b | b | forbid A before the next B after B[b] |

The code 1 distance is our explicit convention. PAST names the relation
without defining its radius. The oracle enumerates interleavings for all
twelve meanings. Tests also check the printed prefix cells from Gordon,
Clark & Thompson p. 357 on a constructed unit-spaced path, and the reduction
of adjacency to four precedences on p. 358. The well logs in their figure
are not a source of measured CPL values for these checks.

## Cycle 3 • Stationary noise, interventions and abrupt changes

### Exact Gaussian ARMA and `arma_intervention`

Use 1 − Σ φᵢBⁱ for AR and 1 + Σ θᵢBⁱ for MA. Report the unconditional
mean, zero if excluded. Constrain both sets of reflection coefficients
by a hyperbolic tangent (raw search box ±6) and check polynomial root
moduli after fitting. Optimise the exact stationary likelihood, conditional
on the selected orders, with a scalar grid and local refinement in one
dimension and bounded quasi-Newton searches otherwise. Multiple starts
for mixed models reduce local optimum risk. Check the convergence and
near-unit-root diagnostics. ARMA orders are limited to 16 in total.
For mixed fits, `min_root_distance` is the minimum complex-plane distance
between an AR and an MA root. Below 0.05, `redundant_factors` flags
potential cancellation and weak identification. This is a diagnostic
threshold. Opposite roots can have equal moduli and remain far apart.

In the companion representation the first column contains AR coefficients,
the superdiagonal ones and the shock loading is (1, θ₁, …) with zero
padding. The initial covariance solves the discrete Lyapunov equation.
Apply the same Kalman innovations filter to data and the constant, profiling
the mean by GLS. Divide each innovation by the square root of its prediction
variance for unit noise. Estimate innovation variance by mean squared
filtered residual. Count that variance in AIC and BIC. Ljung–Box uses
demeaned innovation residuals and lag − p − q degrees of freedom.

[Box & Tiao (1975)](https://doi.org/10.1080/01621459.1975.10480264)
intervention starts at the specified zero-based onset. Estimate all noise
parameters only on earlier observations. Filter the complete centred series
and each response r[t] = δ r[t−1] + indicator[t] on a closed uniform grid
from zero through one. Minimise residual sum of squares over δ after fitting
the response coefficient through the origin. This coefficient is magnitude,
which can differ from the asymptotic level shift. Flag a profile spanning
less than one conditional deviance unit. The conditional standard error
omits noise estimation and decay selection. As on PAST p. 239, no effect
p-value is assigned.

### Shared changepoints and detailed balance

Following [Gallagher et al. (2011), §§3–4.1](https://perso.ens-lyon.fr/thomas.bodin/Publi/Gallagher_EPSL11.pdf#page=4),
share breaks across columns while estimating channel means by segment.
Our discrete formulation conditions on observed order. A break at g leaves
g rows to its left, regardless of physical gap width. By default
`prior_mean=None` and `noise_scale=None` use each channel's empirical
mean and population SD. This empirical-Bayes choice makes partition
probabilities invariant to translation and positive rescaling per channel.
Constant channels use unit scale with a `constant_channel` diagnostic.
Either parameter may be set separately in physical units, as a scalar or
one value per channel. The result records the resolved priors. Sampling
uses centred, scaled coordinates and restores signal, bands and noise
variances to observation units.
Gaussian errors are independent through time and across channels. Within
each channel all segments share variance v. Fix v to noise_scale² or use
inverse gamma(shape, scale = noise_scale²), with density proportional to
v^(−shape−1) exp(−scale/v). Under `noise="fixed"` with `noise_scale=None`,
the fixed SD is the whole-series empirical SD (which includes any step signal
and therefore overstates within-segment noise unless an explicit `noise_scale`
is supplied). Independent segment means conditional on v
have normal priors centred at prior_mean with variance v/κ, where κ is
mean_precision. K is uniform on 0 through max_changes. Given K, each
legal gap set has mass 1/C(n − (K+1)m + K, K) for minimum length m.
On pure white noise the posterior over K is sensitive to `mean_precision`
(default 0.25 can place moderate mass on K > 0); treat the per-gap
change-probability profile as the primary diagnostic summary alongside `posterior_k`.

For length l and sum T after subtracting the prior centre, the conditional
mean shifts by T/(κ+l), with conditional SD s = √(v/(κ+l)). Integrating
out this mean contributes √(κ/(κ+l)) exp(−E/(2v)), omitting factors common
across partitions, where E = sum of centred squares − T²/(κ+l). The
partition sampler collapses over segment means. When inferring variance,
each sweep first draws v by Gibbs with shape + n/2 and scale + Σ E/2.
At this v the log acceptance ratio is the change in summed log marginal
likelihood plus the log partition prior ratio and reverse-to-forward log
proposal odds. After the partition update, draw means from their
conditional normals for retained samples only.

* In the interior birth and death probabilities are each 1/4. At a boundary
  the available direction gets 1/2. Choose among all legal birth sites or
  existing cuts uniformly. With S legal sites, a birth includes reverse to
  forward odds d(K+1) S / [b(K)(K+1)]. A death uses the reciprocal computed
  at the proposed smaller partition. An unavailable move stays put.
* To see the equivalent reversible jump, rotate the standardised parent z and independent
  standard normal u to (z+u)/√2 and (z−u)/√2 per channel. This map is its
  own inverse. In physical coordinates the absolute Jacobian is the product
  of daughter SDs divided by the parent SD, multiplied across channels.
  The log ratio contains the change in log joint target, log proposal odds,
  minus the auxiliary normal log density for a birth, plus log Jacobian.
  Reverse the terms for death. The conditional normal and auxiliary factors
  cancel the Jacobian by conservation of squared norm. Thus no auxiliary
  draw or Jacobian enters the implemented acceptance step. Tests check
  this cancellation, boundary probability flow and small-sample partition
  probabilities against a dense covariance calculation.
* The remaining half relocates one break or, with probability 0.4 when
  possible, two adjacent breaks jointly inside the same flanking limits.
  Uniform sampling on the compressed minimum-spacing grid is symmetric.
  Paired moves help resolve two nearby boundaries bracketing a sharp step.

Steps include burn-in for each independent PCG64 subsequence. Return
pointwise equal-tailed bands for latent means, posterior counts and gap
occupancy. ESS uses paired positive monotone autocorrelations and split
R-hat compares half-chain means and within-chain variance. Inspect K and
the strongest gap separately. A constant trace yields null R-hat and
zero reported ESS, with a caution. No finite run guarantees convergence.
The 150-row, three-channel, four-break experiments follow the paper's
design using new data. One uses the published noise SDs 8, 3 and 5 (Fig. 2),
checking mean and variance recovery within four sampling standard errors.
The paper's 80% example posterior mass is specific to its original sample,
priors and proposals.


### Periods and events

- Fixed harmonic regression (PAST 5.4 p. 181) fits one intercept and all cosine
  and sine pairs by SVD. Requested periods need positive residual df and a
  full-rank design. With u measured from the first sample, phase is in radians
  in A cos(2πfu − phase). AIC includes the residual variance and counts fixed
  periods as known. Matching pursuit greedily projects successive residuals,
  allowing revisits. An explicit dictionary stays discrete. Otherwise screen
  a regular frequency grid (one cycle per span to mean-spacing Nyquist),
  then refine in the best bracket. Count searched periods in descriptive AIC,
  omit the post-selection F test and return the loss path. The search need
  not find a global joint optimum.
- [Foster (1996)](https://articles.adsabs.harvard.edu/pdf/1996AJ....112.1709F)
  uses local intercept, cos and sin of θ = 2πf(t−τ), weights exp(−cθ²),
  effective n = (Σw)²/Σw² and Z = (n_eff−3) Var_w(fit)/(2 Var_w(residual)).
  Return the local semi-amplitude, positions and support alongside Z. The
  default c=1/72 follows PAST p. 224. Our reconstruction of Foster's
  401-point example uses c=.0125 and a chosen initial phase. It checks
  the definition only. Mask n_eff ≤ 3, rank loss and zero
  local variance. A residual-to-signal ratio ≤ 1e−26 means infinite power.
  The grid is linear by default. Uneven sampling has no universal Nyquist.
- Walsh (PAST p. 220) recodes integer x to 2x−1 **before** padding with zeros.
  Divide Hadamard coefficients by padded length N, order by sign changes
  and pair counts 2j−1 and 2j by cyclic sign changes. DC and Nyquist stand
  alone. Squared coefficients sum to padded mean square.
- Point tests sort the times. Laplace U centres the mean in a known
  observation window or extends the sample range by half a mean wait on
  each side (the origin convention on p. 235 is ambiguous). Prahl M uses
  n−1 internal waits and the α=.189, β=.2427 normal approximation. Report
  two-sided normal and optional separate simulated tails, conditional on
  count. Simulate uniform event times for a fixed window, uniform interior
  points given estimated endpoints otherwise. Exponential waits normalised
  by their mean give the Prahl null. Coincident events are retained with
  a diagnostic. Inference presumes continuous observations.
- The Lutz circular spectrum (PAST pp. 225–226) uses a fixed interval
  from the earliest to the latest event. At every trial period P retain
  both endpoints and all events in the last incomplete turn. Apply no
  wrap correction, endpoint shift, trimming or partial-turn subtraction.
  Report the mean phasor magnitude and phase time in [0,P), undefined at
  zero magnitude. An incomplete turn can itself favour some phases.
  Simulated gamma gaps condition on the same span and count via Dirichlet
  normalisation and use the identical period grid and wrapping rule.
  Shape 1 gives exponential gaps. Distinguish the
  pointwise 95% line from the simultaneous maximum and its plus-one tail.
  Simulations in all three functions are opt-in.
- For Davis autoassociation compare complete pairs at each positive lag.
  Estimate the without-replacement null from distinct participating
  positions. Apply Yates' correction to absolute departures, floored at
  zero. The approximate two-sided tests share observations. The exact
  transition option instead counts the upper tail over all distinct
  fixed-count sequences without adjacent repeats. No across-lag correction.
- [Hammer (2007)](https://doi.org/10.1016/j.palaeo.2006.08.009) and
  PAST p. 231 motivate the mean-similarity correlogram. To specify the
  otherwise ambiguous window and scaling, use all lags and the symmetric,
  pair-count weighted transform. At frequency k/n in sample units this is
  (Σᵢⱼ Sᵢⱼ cos(2πk(i−j)/n))/n. Omit DC. For inner products this equals
  the sum of column Fourier powers divided by n. Cosine normalises rows
  first. Use 1−Bray–Curtis or negative Euclidean/user distance. Indefinite
  similarities can give signed estimates. No experimental scalogram.
  For positive lag k, `mantel_r` is the Pearson correlation of the
  distinct off-diagonal similarities Sᵢⱼ with the indicator j−i=k (i<j).
  A positive value means greater similarity within that lag. Compare
  `vegan::mantel.correlog` on max(S)−S with half-integer class boundaries
  and no cutoff. The table uses NaN at lag zero. Constant similarities
  give undefined correlations and a `constant_pairs` diagnostic.


### Sieve statistics

Use consecutive **boundaries** and retained mass per interval. Diameters
increase from fine to coarse. Phi = −log₂(diameter in mm) can run either
way with explicit boundaries. For example, `[0, 1, 2, None]` with
`unit="phi", pan=4` closes the fine tail at 4 phi. The `upper` argument
is the coarse bound (largest diameter, smallest phi). For PAST-style retained masses the last,
empty upper sieve closes the coarse tail. An occupied largest sieve needs
an upper bound. At a missing fine boundary or zero diameter specify a pan
bound in the input units, e.g. 2⁻¹⁰ mm for exactly 10 phi. PAST p. 300
rounds this to .001 mm. No extrapolation beyond measured or supplied limits.

Accumulate percent coarser from large to small diameter and interpolate
linearly in phi. At a plateau take the coarser end. The [Blott & Pye (2001)
Table II](https://doi.org/10.1002/esp.261) graphic summaries use Folk & Ward
inclusive sorting, skewness and kurtosis with 6.6 and 2.44 denominators.
Use population moments at bin midpoints (phi for log moments, diameter
for arithmetic µm), taking the square root for sorting and retaining
Pearson kurtosis. For geometric µm, back-transform the phi mean, use
2^σ as a multiplicative sorting factor, reverse skew and retain kurtosis.
A single occupied midpoint has zero variance and undefined standardised
moments. Graphic estimates still assume a uniform within-bin phi density.

Report graphic descriptors on the phi scale and the 15 [Folk texture
classes](https://pubs.usgs.gov/of/1996/0120/report.pdf#page=62). Split
at 2 and .0625 mm. Use gravel thresholds 0.01, 5, 30 and 80 percent and
sand fractions of .1, .5 and .9 in non-gravel as appropriate, assigning
equalities to the higher group. The Mablethorpe example in Fig. 2 tests
published aggregate texture and size class. Its coarse grouped masses
cannot reproduce the fine-resolution published moments.


### Factors, transfer and unimodal responses

**Rotation.** For each row divide the unrotated loadings by their length
(Kaiser normalisation), omitting zero rows from rotation. Maximise the sum
over columns of Σl⁴ − γ(Σl²)²/n by cyclic plane rotations. γ is 1 for
varimax, 0 for quartimax. Apply the orthogonal matrix to the original
loadings. Order by descending rotated sums of squares with the largest
absolute loading positive. Signs and bases within degenerate subspaces
remain conventional. Rotation may attain a local maximum.

**CABFAC.** Unit-length rows make the uncentred row Gram matrix the cosine
matrix. In X = U S Vᵀ retain k columns, rotate sample loadings U S R and
taxon vectors V R together (Klovan & Imbrie 1971). Sample scores are the
Q-mode loadings and squared norms are communalities. The unrotated
eigenvalues sum to n. Refuse a dimension cutoff through a tied block.

**Imbrie–Kipp REGRESS.** Fit the environment by OLS with intercept,
all k sample loadings, and optionally all squares and pairwise products
(PAST p. 119). With all taxon axes retained, unit norm identifies the
last square with one minus the other squares. Remove just this structural
dependence. Refuse other rank deficiencies. Report conditioning and
observed-on-predicted reduced major axis, where defined. Use complete
assemblages. Align taxa by exact ID, remove unrepresented training taxa,
project unit vectors on the shared part and withhold unmatched samples.
Estimate this basis, rotation and regression anew after each exclusion.
Leave-one-out or user-defined folds avoid reuse of held-out responses.
An integer k-fold count denotes cyclic assignment in input order. Choose
appropriate fold labels for the sampling design. Squared correlation,
observed minus predicted bias and RMSEP follow the calibration definitions
above. Validation assesses a prechosen model. It does not account for
searching over factor counts.

**Common factors.** Standardise complete measurements using sample SD.
Principal axes replace the diagonal of the correlation matrix by squared
multiple correlations and iterate to maximum absolute communality change
below tolerance. Refuse a Heywood solution. ML profiles common loadings
from the eigensystem whitened by trial uniquenesses (Jöreskog 1967).
Minimise the residual sum of λ−log λ−1 over diagonal uniquenesses in
[.005,1], flagging boundary fits. Report regression scores Z R⁻¹ L and
the Bartlett-corrected asymptotic ML test with ((p−k)²−p−k)/2 df where
positive. The full-rank, positive definite correlation requirement
precludes automatic smoothing or mean imputation. The offline principal
axis comparison uses psych, ML uses stats, orthogonal rotations use stats
and GPArotation with explicit Kaiser normalisation.

**Two-block PLS.** Align exact sample IDs, centre (optionally divide by
sample SD), take the SVD of AᵀB/(n−1) and project each block. Axis shares
use squared singular values. PAST p. 122 squared covariance percent uses
100 times the mean squared cross-correlation. The global RV statistic
is the Frobenius cosine of AAᵀ and BBᵀ. Relabel the second block by
whole rows, with the standard exact/Monte Carlo upper-tail convention.
This adds a global permutation test to the Rohlf & Corti analysis.
`geomorph::two.b.pls` checks singular values and paired score correlations
in both scalings. RV and squared covariance use separate shared-definition
checks. No agreement of permutation p-values is implied.

**Species packing.** Following PAST p. 190, fit each taxon's abundance
on its supplied scale to A exp(−(x−μ)²/(2σ²)) by unweighted nonlinear
least squares. Initialise location and width from abundance-weighted
moments and height from the observed maximum. Levenberg–Marquardt uses
log height and log width. R² is 1−RSS/TSS without clipping. Report
extrapolated optima and refuse unidentifiable responses. The external
stats::nls check uses symbolic derivatives, starts at the observed peak
with width one quarter of the gradient range and verifies convergence.


The additional rioja 1.0-7 comparison sets IKFA's case-sensitive
**nFact** to the intended retained dimension before rotation and **IsPoly**
to the requested degree. Taking the first two columns of a larger rotated
fit estimates a different subspace. Predictions use the last column of
each two-factor model. The comparator rejected a single-row quadratic
query, so each held-out sample is evaluated in a prediction batch with
three fossil rows. Only the corresponding training subset enters the fit.

### Planar coordinates and file boundaries

- `read_tps` retains the v1.1.0 landmark coordinates and hashes by default.
  Use `include_curves=True` to append planar CURVES blocks after the LM
  points in file order, with the same SCALE treatment. Each chain needs
  at least three points and specimens must share the layout. Pass the
  zero-based chains in `attrs["curves"]` directly to `slide_semilandmarks`.
- [Rohlf's NTSYSpc 2.2 guide, pp. 23–26](https://www.appliedbiostat.com/ntsyspc/downloads/GetStartedGuide22.pdf)
  defines rectangular type 1 and dissimilarity type 2. Read one matrix
  from UTF-8, ignoring whole-line comments beginning with a double quote,
  apostrophe or hash. Accept space or comma separation, L lists before
  data (rows then columns), B/E inline row labels and a declared numeric
  missing code or dot. Symmetric data take one label list and the lower
  triangle **including** its diagonal. A complete square rectangular
  table needs explicit distance kind. Dim=2/3 denotes interleaved
  landmarks. Retain coordinate labels as metadata. Missing observations
  are permitted only for measurements. Extra matrices and trees are refused.
- Give homologous starts for contours. Traverse counterclockwise, reversing
  around the first vertex as necessary. [Haines & Crampton (2000),
  Appendix pp. 780–782](https://www.math.ucdavis.edu/~saito/data/morphometrics/haines-crampton_fourier_morphometrics.pdf#page=16)
  define the circular tangent through each triple. Optional smoothing uses
  cyclic 1:2:1 weights divided by four. Between vertices interpolate angle
  quadratically in fractional arc length t. Determine the coefficient of
  t(1−t) by zero integrated normal displacement in the chord frame, then
  recover arc length by matching the parallel integral. Use 24-point
  Gauss–Legendre quadrature. For normalised arc s in [0,2π), integrate
  the Fourier series of θ(s)−s via its piecewise constant second derivative
  and first-derivative jumps. Drop DC (orientation) and the first harmonic
  (closure). Return the paper's complex coefficient a+ib as two real
  arrays and the corresponding real pair (2a,−2b). Power is 4(a²+b²).
  Keep modes 2 through 24 by default. A selected mode k sets its coefficient
  real and positive. Among k equivalent origins prefer the lexicographically
  greatest ordered coefficient pairs rounded to 11 decimal places. No
  interspecimen matching is undertaken. Negligible reference modes fail.
- Eigenshapes use linear arc interpolation at a user-controlled resolution
  (default 128), each incoming chord, unwrapped angles minus the first
  angle and 2πj/m at zero-based j (PAST p. 278). Centre columns, use
  covariance PCA, and give the largest absolute loading positive sign.
  Duplicate profiles have no resolved shape variation.
- Polar Fourier uses the area centroid where all edges are visible.
  Otherwise intersect inward edge half-planes and use the mean of the
  resulting kernel vertices, reporting the change. A supplied origin
  must work as given. Require strict positive angular increments for
  every edge and a single winding. Intersect rays at equal angles from
  the first vertex, normalise by mean radius, and report cosine, sine and
  squared amplitude without DC or Nyquist. Momocs agrees on the common
  test case of equally spaced vertex bearings with known origin.
- For [sliding semilandmarks](https://doi.org/10.4404/hystrix-24.1-6292)
  give zero-based indices or names in curve order. Adjacent triples give
  unit tangents along the neighbour chord. Off-curve points, specified
  anchors and open endpoints remain fixed in the original frame. Each
  closed chain needs a fixed phase anchor. Re-centre, scale and properly
  rotate to a given reference or the current GPA mean. With the reference
  and alignment held fixed for a step, minimise the quadratic energy of
  the difference by solving the simultaneous tangent-restricted normal
  equations. Use identity for Procrustes distance and the leading block
  of the reference TPS inverse (r² log r² kernel) for bending. Use a
  least-norm solution for redundant directions. With a mean reference
  there is no external origin along a curve. For each slider subtract
  the across-specimen mean signed step in centroid-size units, then apply
  the remaining displacements along each specimen's own oriented chord.
  This removes common drift and preserves tangency. A supplied fixed
  reference retains the full solution. Halve unsafe steps until
  chord order, non-reversal of edges and intersection checks pass.
  This is planar tangent sliding, with no imposed projection onto straight
  polygon edges. Inspect the last change in unit centroid coordinates,
  discarded common displacement, backtracking, convergence and before/after
  energies in `attrs["sliding"]`. Stop on the largest accepted displacement
  at or below tolerance. A geometry-blocked large step prevents convergence.
  Undo alignment and scale on the displacements, leaving fixed points
  untouched. Original units and pose survive. Relocating a digitised point
  can change the centroid size computed over all landmarks, so report both
  sizes. Rescaling the entire output would displace the anchors.
  An updated reference can change the energy between iterations.
- **Comparator difference.** In a symmetric midpoint test, the single
  slider has a horizontal tangent and four fixed anchors. Its normal
  displacement must vanish. Morpho 2.13 and both package criteria recover
  the midpoint. A geomorph 4.1.2 gpagen probe gave normal offsets about
  .1782 (Procrustes) and .1231 (bending) for a length-two chord. Rotating
  the inputs 45 degrees made these offsets vanish even after mapping back
  to the same chord frame. The numerical output violates rotation
  equivariance in this example, so it cannot serve as tangent truth.
  The reproducible probe for this horizontal-chord (uᵧ=0) artefact is in
  `references/r/cycle3_sliders_oracles.R`. No inference about comparator
  internals is needed. Its NTS reader is checked separately.
- **Reference scale.** With unit partial-GPA configurations Yᵢ the
  arithmetic mean Ȳ has Frobenius norm cos ρ < 1 for distinct shapes.
  The first `geomorph::gpagen(ProcD=TRUE)` update is consistent with
  targeting Ȳ. Here the GPA target is μ̂ = Ȳ/‖Ȳ‖F. Projecting that radial
  difference onto a chord can change the Procrustes shift. On six
  specimens with straight sliding edges, using Ȳ (norm 0.993732)
  reduced the first specimen's first slider error from 0.00172 to
  0.00000353 chord lengths at step one. Centring and scaling once,
  rotating initially to specimen one and then to the previous target,
  and dividing each subsequent mean by its centroid size without moving
  its origin gave maximum centred unit Gram errors below 3×10⁻¹⁶
  across all specimens at steps one and nine.
  This comparison isolates the raw update, before removing common drift.
  Reference scale cancels from the bending solve because the TPS metric
  annihilates affine terms. Morpho checks individual curved specimens with
  three contiguous sliders, both for a single update and for the converged
  bending solution on opposite shears. On those symmetric fixtures the
  across-specimen mean-shift gauge correction is zero, so the Morpho oracle
  verifies the coupled tangent-sliding step while the default mean-reference
  gauge constraint on asymmetric curves has no external comparator. General iterative trajectories can
  differ when packages update their reference or specimens differently.
- Spiral growth (PAST p. 191) uses increasing angle in radians from the
  fitted inner endpoint, irrespective of input order or handedness.
  Regress log radius or radius on angle with an intercept. At an unknown
  centre minimise radial RSS over five deterministic starts (centroid,
  bounding box and three algebraic circle fits), bounded to three trace
  spans from the centroid in each direction. Require a converged interior
  fit and consistent signed increments below π. This is a local estimate.
  Return a as the fitted initial radius and b as the outward rate,
  Raup W = exp(2πb) for a logarithmic spiral or increment 2πb per turn
  for Archimedes. R² uses observed radii in the original units.
