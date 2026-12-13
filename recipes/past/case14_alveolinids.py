"""PAST Case 14. What changes if section 1's upper bed was reworked?

The matching keys are taxon sets, independent of clique numbering. Compare the
PAST 5.4 range chart and the original 2001 reproducibility and cycle exercise.
"""

import palaeokit as pk
from _data import legacy


def main():
    s = pk.read_sections(legacy("alveolinid.dat"), direction="top_down")
    fit = pk.unitary_associations(s)
    reduced = pk.exclude_horizons(s, "_0_1-4", reason="sensitivity to possible reworking")
    clean = pk.unitary_associations(reduced)
    identified = {str(i+1): [k for k in s.sections if fit.reproducibility[k][i] == 2]
                  for i, n in enumerate(fit.identified) if n == 1}
    cycle = [sorted(fit.cliques[i]) for component in fit.cycles for i in component]
    return {"dimensions": [len(s.sections), *s.shape], "weak": identified,
            "associations": [sorted(ua) for ua in fit.uas], "cycle": sorted(cycle),
            "contradictions": [fit.n_contradictions, clean.n_contradictions],
            "components": [fit.n_cycles, clean.n_cycles], "difference": list(fit.difference)}


if __name__ == "__main__":
    print(main())
