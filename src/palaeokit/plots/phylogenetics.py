"""Phylogenetic and partition displays."""

from ._base import PALETTE, axes, tidy


def tree(result, ax=None, *, tree_index=0):
    """Draw a cladogram or a fitted tree with optional support at each node."""
    from matplotlib.collections import LineCollection
    import json
    from .._errors import PalaeoError
    from .._result import Result
    fit = result if isinstance(result, Result) else None
    if fit is not None:
        choices = fit.trees if "trees" in fit else (fit.tree,)
        if type(tree_index) is not int or not 0 <= tree_index < len(choices):
            raise PalaeoError("invalid_tree_index", "Choose a fitted tree by zero-based index")
        result = choices[tree_index]
    fig, ax = axes(ax)
    n = len(result)
    children = [[] for _ in range(len(result.edges)+1)]
    depth = [0.0] * len(children)
    missing = any(length is None for _, _, length in result.edges)
    tip_order = [result.root] if result.root < n else []
    for parent, child, length in result.edges:
        children[parent].append(child)
        depth[child] = depth[parent] + (1 if missing else length)
        if child < n:
            tip_order.append(child)
    y = {tip: i for i, tip in enumerate(tip_order)}
    for node in reversed(range(n, len(children))):
        ys = [y[child] for child in children[node]]
        y[node] = (min(ys)+max(ys))/2
    lines = []
    for node, group in enumerate(children):
        if group:
            ys = [y[i] for i in group]
            lines.append([(depth[node], min(ys+[y[node]])), (depth[node], max(ys+[y[node]]))])
            lines.extend([[(depth[node], y[i]), (depth[i], y[i])] for i in group])
    ax.add_collection(LineCollection(lines, colors=PALETTE[0]))
    if fit is not None:
        value = next(k for k in ("decay", "percent", "frequency") if k in fit.clades.columns)
        support = dict(zip(fit.clades.index, fit.clades[value]))
        leaves = {i: [name] for i, name in enumerate(result.tip_labels)}
        for node in reversed(range(n, len(children))):
            leaves[node] = sorted(s for c in children[node] for s in leaves[c])
            key = json.dumps(leaves[node], ensure_ascii=False, separators=(",", ":"))
            if key in support:
                label = f"{support[key]:.3g}" + ("%" if value == "percent" else "")
                ax.annotate(label, (depth[node], y[node]), xytext=(3, 3),
                            textcoords="offset points", fontsize=8, color=PALETTE[1])
    ax.autoscale()
    ax.set_yticks(range(n), [result.tip_labels[i] for i in tip_order])
    tidy(ax, "Edges from display origin" if missing else "Branch length from display origin")
    return fig, ax


def contrasts(result, ax=None):
    """Show each trait's standardized contrast at successive internal nodes."""
    fig, ax = axes(ax)
    for label, values in result.contrasts.columns.items():
        ax.plot(result.contrasts.index, values, "o", label=label)
    ax.axhline(0, linewidth=0.6, color="0.5")
    ax.legend(frameon=False)
    tidy(ax, "Internal node", "Standardized contrast")
    return fig, ax


def regression(result, ax=None):
    fig, ax = axes(ax)
    x = result.pairs["x"]
    ax.scatter(x, result.pairs["y"], color=PALETTE[0])
    xx = [x.min(), x.max()]
    ax.plot(xx, [result.slope*v + result.intercept for v in xx], color=PALETTE[1])
    tidy(ax, result.x, result.y)
    return fig, ax


def silhouette(result, ax=None):
    fig, ax = axes(ax)
    widths = result.silhouette
    if widths is None:
        from .._errors import PalaeoError
        raise PalaeoError("too_few_clusters", "Silhouette widths require at least two clusters")
    start = 0
    for level in sorted(set(widths["cluster"])):
        values = sorted(widths["width"][widths["cluster"] == level])
        ax.barh(range(start, start+len(values)), values, color=PALETTE[(level-1) % len(PALETTE)])
        start += len(values)
    ax.axvline(result.mean_silhouette, color="0.3", linestyle="--")
    tidy(ax, "Silhouette width", "Samples by cluster")
    return fig, ax
