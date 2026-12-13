"""PAST Case 6. Trilobite characters and the strict consensus of mammal trees.

Keep resolved ties, including alternative placements of identical mammal rows.
The character resampling exercise is exploratory, with one vote per replicate.
"""

import palaeokit as pk
from _data import legacy


def main():
    c = pk.read_characters(legacy("paradoxididae.nex"), outgroup="Elrathia")
    all_trees = pk.parsimony(c, method="exhaustive", model="fitch")
    best = pk.parsimony(c, model="fitch")
    ordered = pk.parsimony(c, model="wagner")
    h = pk.ancestral_states(best, character="H")
    gains = [h.tree.tip_labels[a.child] for a in h.apomorphies if a.derived == "3"]
    boot = pk.character_bootstrap(c, replicates=50, seed=17, model="fitch")
    support = dict(zip(boot.members, boot.clades["percent"]))
    pair = ("Centropleura", "Clarella")
    m = pk.read_characters(legacy("eutheria.nex"), outgroup="Monotremata")
    trees = pk.parsimony(m, method="tbr", model="fitch", replicates=3, seed=7)
    groups = pk.consensus(trees, rule="strict").accepted
    return {"matrix": list(c.shape), "mpts": all_trees.n_trees, "length": all_trees.best_length,
            "searched": all_trees.evaluated, "same_optimum": best.n_trees == 1 and
            best.best_length == all_trees.best_length and best.tree.hash == all_trees.tree.hash,
            "wagner": ordered.best_length, "same_topology": best.tree.hash == ordered.tree.hash,
            "H_gains": sorted(gains), "H_steps": h.steps, "bootstrap": boot.replicates,
            "majorities": bool(min(support[pair], support[("Anopolenus", *pair)]) > 50),
            "mammals": list(m.shape), "length_tbr": trees.best_length,
            "shared": all(tuple(sorted(g)) in groups for g in [("Sirenia", "Proboscidea"),
                ("Chiroptera", "Dermoptera", "Primates", "Scandentia"), ("Edentata", "Pholidota")])}


if __name__ == "__main__":
    print(main())
