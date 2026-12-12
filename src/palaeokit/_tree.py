"""Immutable labelled phylogenies shared by Newick, neighbour joining and comparative methods."""

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np

from ._data import square_guard
from ._errors import Diagnostic, PalaeoError
from ._result import Provenanced, freeze, plain


def _node(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise PalaeoError("invalid_tree", "Node IDs must be nonnegative integers")
    return int(value)


def _length(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise PalaeoError("invalid_branch_length", "A branch length must be a finite nonnegative number or None")
    try:
        length = float(value)
    except OverflowError as exc:
        raise PalaeoError("invalid_branch_length", "A branch length must be finite") from exc
    if not math.isfinite(length) or length < 0:
        raise PalaeoError("invalid_branch_length", "A branch length must be finite and nonnegative")
    return 0.0 if length == 0 else length


def _label(value):
    if not isinstance(value, str) or not value.strip():
        raise PalaeoError("invalid_tree_label", "Node labels must be nonblank strings")
    return value


def _topology(tips, edges, rooted, root):
    adjacency = {node: {} for node in range(len(tips))}
    incoming = set()
    try:
        for source, target, length in edges:
            source, target = _node(source), _node(target)
            length = _length(length)
            neighbors = adjacency.setdefault(source, {})
            if source == target or target in neighbors:
                raise PalaeoError("invalid_tree", "A tree cannot have self-edges or repeated edges")
            neighbors[target] = length
            adjacency.setdefault(target, {})[source] = length
            if rooted and target in incoming:
                raise PalaeoError("invalid_tree", "Every nonroot node must have exactly one parent")
            incoming.add(target)
    except (TypeError, ValueError) as exc:
        raise PalaeoError("invalid_tree", "Pass edges as triples of parent, child and branch length") from exc
    if rooted:
        roots = adjacency.keys() - incoming
        if len(roots) != 1 or (root is not None and _node(root) not in roots):
            raise PalaeoError("invalid_tree", "A rooted tree must have one root consistent with its edges")
        anchor = roots.pop()
    else:
        if root is not None:
            raise PalaeoError("invalid_tree", "An unrooted tree cannot specify an evolutionary root")
        first_tip = tips.index(min(tips))
        neighbors = adjacency[first_tip]
        anchor = next(iter(neighbors)) if len(neighbors) == 1 and len(adjacency) > 2 else first_tip

    parent = {anchor: None}
    children = {node: [] for node in adjacency}
    order = [anchor]
    for node in order:
        for other in adjacency[node]:
            if other == parent[node]:
                continue
            if other in parent:
                raise PalaeoError("invalid_tree", "Tree edges contain a cycle")
            parent[other] = node
            children[node].append(other)
            order.append(other)
    if len(order) != len(adjacency):
        raise PalaeoError("invalid_tree", "All nodes must belong to one connected tree")
    for node, descendants in children.items():
        if rooted:
            is_tip = not descendants
        else:
            is_tip = len(adjacency[node]) <= 1
            if len(adjacency[node]) == 2:
                raise PalaeoError("invalid_tree", "An unrooted internal node must connect at least three branches")
        if is_tip != (node < len(tips)):
            raise PalaeoError("invalid_tree", "Tip labels must match exactly the terminal nodes")

    minimum_tip = {}
    for node in reversed(order):
        if node < len(tips):
            minimum_tip[node] = tips[node]
        else:
            minimum_tip[node] = min(minimum_tip[c] for c in children[node])
        children[node].sort(key=minimum_tip.__getitem__)
    canonical_tips = tuple(sorted(tips))
    tip_id = {label: index for index, label in enumerate(canonical_tips)}
    ids = {old: tip_id[label] for old, label in enumerate(tips)}
    canonical_edges = []
    stack = [anchor]
    while stack:
        node = stack.pop()
        if node not in ids:
            ids[node] = len(ids)
        if node != anchor:
            p = parent[node]
            canonical_edges.append((ids[p], ids[node], adjacency[p][node]))
        stack.extend(reversed(children[node]))
    return canonical_tips, tuple(canonical_edges), ids[anchor], ids


def _notes(items):
    result = []
    try:
        for item in items:
            note = Diagnostic.of(item)
            if not isinstance(note.code, str) or not isinstance(note.message, str):
                raise PalaeoError("invalid_tree", "Tree diagnostics need a string code and message")
            result.append(Diagnostic(note.code, note.message, freeze(note.details)))
    except (KeyError, TypeError, ValueError) as exc:
        raise PalaeoError("invalid_tree", "Malformed tree diagnostic") from exc
    return tuple(result)


class Tree(Provenanced):
    """A rooted or unrooted tree with unique string tip labels and optional branch lengths.

    In the input, tips are indexed from zero in the supplied label order. Other nonnegative
    integer IDs denote internal nodes. Edges are (parent, child, length) triples. For a rooted
    tree directions identify the root; for an unrooted tree the edge directions are immaterial.
    The returned tip IDs follow sorted labels and the edges have deterministic preorder.
    On an unrooted tree `root` identifies a traversal anchor only. A missing branch length
    is None, distinct from a measured zero. A Newick stem belongs above the root.
    """

    __slots__ = ("tip_labels", "edges", "rooted", "root", "node_labels", "stem_length",
                 "warnings", "diagnostics", "record", "_digest")
    kind = "tree"

    def __init__(self, tip_labels, edges, *, rooted, root=None, node_labels=None, stem_length=None,
                 warnings=(), diagnostics=()):
        if type(rooted) is not bool:
            raise PalaeoError("invalid_tree", "Declare rooted=True or rooted=False")
        if isinstance(tip_labels, (str, bytes)):
            raise PalaeoError("invalid_tree_label", "Pass a sequence of tip labels")
        try:
            tips = tuple(_label(tip) for tip in tip_labels)
        except TypeError as exc:
            raise PalaeoError("invalid_tree_label", "Pass a sequence of tip labels") from exc
        if not tips:
            raise PalaeoError("invalid_tree", "A tree needs at least one tip")
        if len(set(tips)) != len(tips):
            raise PalaeoError("duplicate_tip", "Each tip must have a unique label")
        tips, canonical_edges, anchor, ids = _topology(tips, edges, rooted, root)
        labels = {}
        if node_labels is not None:
            pairs = node_labels.items() if isinstance(node_labels, Mapping) else node_labels
            try:
                for node, text in pairs:
                    node = _node(node)
                    if node not in ids or node < len(tips) or ids[node] in labels:
                        raise PalaeoError("invalid_tree", "Internal labels must each identify one existing internal node")
                    labels[ids[node]] = _label(text)
            except (TypeError, ValueError) as exc:
                raise PalaeoError("invalid_tree", "Internal labels must be (node ID, label) pairs") from exc
        object.__setattr__(self, "tip_labels", tips)
        object.__setattr__(self, "edges", canonical_edges)
        object.__setattr__(self, "root", anchor)
        object.__setattr__(self, "rooted", rooted)
        object.__setattr__(self, "node_labels", tuple(sorted(labels.items())))
        object.__setattr__(self, "stem_length", _length(stem_length))
        object.__setattr__(self, "warnings", _notes(warnings))
        object.__setattr__(self, "diagnostics", _notes(diagnostics))
        object.__setattr__(self, "record", None)
        structural_edges = [(p, c, None if length is None else length.hex()) for p, c, length in canonical_edges]
        stem = self.stem_length
        state = json.dumps([self.kind, rooted, anchor, tips, structural_edges, self.node_labels,
                            None if stem is None else stem.hex()], separators=(",", ":"))
        object.__setattr__(self, "_digest", hashlib.sha256(state.encode()).hexdigest())

    def __setattr__(self, name, value):
        raise TypeError("palaeokit trees are immutable")

    def __delattr__(self, name):
        raise TypeError("palaeokit trees are immutable")

    @property
    def hash(self):
        return self._digest

    @property
    def values(self):
        """Canonical immutable edge triples (parent, child, branch length)."""
        return self.edges

    @property
    def operation(self):
        return None if self.record is None else self.record.operation

    def __len__(self):
        return len(self.tip_labels)

    def summary(self):
        status = "rooted" if self.rooted else "unrooted"
        missing = sum(length is None for _, _, length in self.edges)
        return f"{status} tree with {len(self)} tips and {len(self.edges)} branches ({missing} lengths unspecified)"

    def to_newick(self):
        """Write one canonical Newick tree with rooting, quoted labels and full-precision branch lengths."""
        def quote(label):
            return "'" + label.replace("'", "''") + "'" if any(c.isspace() or c in "()[],:;'" for c in label) else label

        def branch(length):
            return "" if length is None else ":" + repr(length)

        labels = dict(enumerate(self.tip_labels)) | dict(self.node_labels)
        if not self.rooted and len(self) == 2:
            a, b, length = self.edges[0]
            first = quote(labels[a]) + branch(None if length is None else 0.0)
            body = "(" + first + "," + quote(labels[b]) + branch(length) + ")"
        else:
            children = [[] for _ in range(len(self.edges) + 1)]
            lengths = {child: length for parent, child, length in self.edges}
            for parent, child, _ in self.edges:
                children[parent].append(child)
            rendered = {}
            for node in reversed([self.root, *lengths]):
                group = "(" + ",".join(rendered.pop(c) for c in children[node]) + ")" if children[node] else ""
                rendered[node] = group + quote(labels.get(node, "")) + branch(lengths.get(node))
            body = rendered[self.root]
        return ("[&R]" if self.rooted else "[&U]") + body + branch(self.stem_length) + ";"

    def _branches(self, unit_lengths=False):
        if type(unit_lengths) is not bool:
            raise PalaeoError("invalid_option", "unit_lengths must be True or False")
        children = [[] for _ in range(len(self.edges) + 1)]
        lengths = np.zeros(len(children))
        missing = []
        for parent, child, length in self.edges:
            children[parent].append(child)
            if length is None:
                missing.append(child)
                length = 1.0
            lengths[child] = length
        if missing and not unit_lengths:
            raise PalaeoError("missing_branch_lengths", "The tree has unspecified branch lengths", nodes=missing)
        return children, lengths

    def _tip_matrix(self, children, lengths, *, distances=False):
        n = len(self)
        square_guard(n, 2, "tip path matrix")
        order = [self.root, *(child for _, child, _ in self.edges)]
        tips = np.array([node for node in order if node < n])
        start = np.zeros(len(order), dtype=int)
        stop = np.zeros_like(start)
        start[tips] = np.arange(n)
        stop[tips] = start[tips] + 1
        matrix = np.zeros((n, n))
        depth = np.zeros(len(order))
        if not distances:
            for parent, child, _ in self.edges:
                depth[child] = depth[parent] + lengths[child]
            np.fill_diagonal(matrix, depth[:n])
        height = np.zeros(n)
        for node in reversed(order):
            clade = children[node]
            if not clade:
                continue
            lo = start[node] if node < n else start[clade[0]]
            hi = lo + int(node < n)
            for child in clade:
                end = stop[child]
                if distances:
                    height[hi:end] += lengths[child]
                if lo < hi:
                    left, right = tips[lo:hi], tips[hi:end]
                    block = height[lo:hi, None] + height[None, hi:end] if distances else depth[node]
                    matrix[np.ix_(left, right)] = block
                    matrix[np.ix_(right, left)] = block.T
                hi = end
            start[node], stop[node] = lo, hi
        return matrix

    def vcv(self):
        """Brownian covariance in tip-label order from shared path lengths below the crown root."""
        if not self.rooted:
            raise PalaeoError("requires_rooted_tree", "Shared ancestry requires a rooted tree")
        return self._tip_matrix(*self._branches())

    def patristic(self):
        """Return pairwise tip-to-tip path lengths in tip-label order for a rooted or unrooted tree."""
        return self._tip_matrix(*self._branches(), distances=True)

    def to_dict(self):
        return {"kind": self.kind, "tip_labels": list(self.tip_labels), "edges": [list(e) for e in self.edges],
                "rooted": self.rooted, "root": self.root, "node_labels": [list(item) for item in self.node_labels],
                "stem_length": self.stem_length, "warnings": plain(self.warnings), "diagnostics": plain(self.diagnostics)}

    @classmethod
    def from_dict(cls, state):
        if not isinstance(state, dict) or state.get("kind") != "tree":
            raise PalaeoError("invalid_tree", "Expected a tree state with kind='tree'")
        try:
            tree = cls(state["tip_labels"], state["edges"], rooted=state["rooted"],
                       root=state["root"] if state["rooted"] else None, node_labels=state["node_labels"],
                       stem_length=state["stem_length"], warnings=state["warnings"], diagnostics=state["diagnostics"])
        except KeyError as exc:
            raise PalaeoError("invalid_tree", "Incomplete serialized tree state") from exc
        if tree.to_dict() != state:
            raise PalaeoError("invalid_tree", "Serialized tree state must be canonical")
        return tree

    def __reduce__(self):
        return _restore_tree, (self.to_dict(), self.record)

    def __repr__(self):
        return f"Tree({self.summary()})"


def _restore_tree(state, record):
    return Tree.from_dict(state)._with_record(record)
