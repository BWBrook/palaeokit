# Source observations

Checked 30 October 2026. This is an initial source map, not an exhaustive
dataset inventory. URLs and observed versions may change.

| Source | Observation | Consequence |
| --- | --- | --- |
| [Official PAST page](https://www.nhm.uio.no/english/research/resources/past/) | Lists current Windows version 5.4 (October 2026), Mac download labelled 5.2, manual and help links. | Record actual application version for comparisons. |
| [PAST manual](https://www.nhm.uio.no/english/research/resources/past/downloads/past5manual.pdf) | Cover identifies version 5.4; 321 PDF pages. | Primary method documentation; not a numerical reference-run archive. |
| [Version history](https://www.nhm.uio.no/english/research/resources/past/version-history.html) | Records changes to methods and numerical bug fixes as well as UI changes. | Version-specific comparisons are necessary. |
| [Official terms](https://www.nhm.uio.no/english/research/resources/past/terms-reference-etc.html) | States PAST is Copyright Hammer 2024 and redistribution requires permission. | Do not bundle PAST; dataset rights need separate evidence. |
| [Original 2001 software page](https://palaeo-electronica.org/2001_1/past/pastprog/index.html) | Lists the original toolbox and links documentation/case studies. | Historical scope, distinct from current PAST. |
| [Original case-study index](https://palaeo-electronica.org/2001_1/past/pastprog/doc1.html) | Links fourteen numbered case studies. | Legacy source, not a count of current examples. |
| [Current help index](https://www.nhm.uio.no/english/research/resources/past/help/index.html) and [PCA help](https://www.nhm.uio.no/english/research/resources/past/help/pca.html) | PCA help illustrates gorilla-skull landmarks but supplies no matrix download on that page. No separate example-data collection was identified on the inspected current landing/help pages. | Current examples need a source-by-source inventory; documentation figures alone cannot supply benchmark inputs. |
| [Legacy Dielasma case](https://palaeo-electronica.org/2001_1/past/pastprog/study1.html), [data](https://palaeo-electronica.org/2001_1/past/pastprog/dielasma.dat) and [suggested answers](https://palaeo-electronica.org/2001_1/past/pastprog/study1tips.html) | Data content is accessible as text, with labels and `.` missing values; procedures and rounded answers are public. | A candidate legacy fixture, not a PAST 5 reference execution. Historical inferential interpretations are not automatically endorsed. |
| [SciPy statistics](https://docs.scipy.org/doc/scipy/reference/stats.html) | Extensive probability distributions, statistics and tests. | Candidate numerical dependency, not proof of method equivalence. |
| [scikit-bio diversity](https://scikit.bio/docs/latest/diversity.html) | Alpha/beta diversity and labelled community-table workflows. | Candidate foundation for initial community analyses. |
| [scikit-bio ordination](https://scikit.bio/docs/latest/generated/skbio.stats.ordination.html) | Documents PCoA, CA, CCA and RDA. | Assess selected methods and scaling against chosen references. |
| [scikit-bio PERMANOVA](https://scikit.bio/docs/latest/generated/skbio.stats.distance.permanova.html) | Interface accepts a grouping factor, permutations and seed. | Do not infer support for all experimental designs or PAST options. |
| [MCP tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools) | Documents tool discovery and structured inputs/outputs. | Possible later transport, independent of scientific core. |

## Cycle 2 ordination

DCA uses the segment detrending and nonlinear gradient rescaling of Hill and
Gauch (1980), with the stability work of Oksanen and Minchin (1997). The
DECORANA settings for segment counts, local variance smoothing and detrending
order are recorded in [the conventions](conventions.md#ordination-clustering-and-phylogenetics).
The numerical comparisons use frozen `vegan::decorana` outputs.
[Hill and Gauch (1980)](https://doi.org/10.1007/BF00048870) ·
[Oksanen and Minchin (1997)](https://doi.org/10.2307/3237336)

## Open evidence work

The initial reconnaissance found twelve readable case pages and fifteen linked
filenames; that partial snapshot is superseded by the acquired corpus. On
30 October 2026 all fourteen case pages, ten linked answer pages and forty-nine
images were captured, and all seventeen data files were obtained. Case 4
supplies `outlines.dat`; case 11 supplies `directions.dat`, accounting for the
two previously unobserved files. The captured pages, images and the PAST manual
are not redistributed in this repository; the
[original index](https://palaeo-electronica.org/2001_1/past/pastprog/doc1.html)
and the PAST download page remain the sources.

The [case inventory](../benchmarks/past/legacy-cases.json) maps each case to its
dataset URL and SHA-256. `scripts/fetch_past.py` downloads the data files from
the original site and verifies those checksums.

- Enumerate current official worked examples and their actual downloadable data.
- Establish whether examples are separate downloads, embedded in documentation,
  shipped with the application, or linked to original publications.
- Determine which current examples reproduce legacy cases.
- Record data-specific attribution and redistribution terms.
- Determine where expected numerical outputs and complete settings are available.
- Freeze the bounded source inventory before reporting coverage percentages.

The manual, ZIP, captured pages and most data files were archived privately during development and were removed from the published history (see `THIRD_PARTY.md`).
Barry installed the Mac PAST app separately. CUA inspection of Help > About on
30 October 2026 shows Past 5.4, October 2026; the App Store bundle version is
not used as the scientific version. No numerical PAST reference analysis has
been executed for this project.
The first numerical reference is an independent calculation, described in
[first-comparison.md](first-comparison.md), not a PAST 5 run.
