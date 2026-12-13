"""palaeokit: ecology and palaeontology statistics on data that knows what it is.

    import palaeokit as pk
    c = pk.read_past("counts.dat", kind="counts")
    d = pk.distance(pk.relative(c), "bray_curtis")
    r = pk.permanova(d, groups, permutations=9999)
    r.summary(); r.record

`pk.catalog()` lists every operation, `pk.find("question")` searches them, `pk.describe(name)`
documents one, and `pk.guide()` prints the short agent guide.
"""

import importlib

from ._index import INDEX

__version__ = "1.2.0"

_INFRASTRUCTURE = {
    "catalog": "_registry", "find": "_registry", "describe": "_registry",
    "capture": "_provenance", "save": "_provenance", "inspect_bundle": "_provenance", "replay": "_provenance",
    "guide": "_guide", "limits": "_errors",
    "PalaeoError": "_errors", "PalaeoWarning": "_errors", "MaturityWarning": "_errors", "Diagnostic": "_errors",
    "Result": "_result", "Table": "_result", "Record": "_result",
    "Counts": "_data", "Abundance": "_data", "Occurrences": "_data", "Measurements": "_data", "Transformed": "_data",
    "Distance": "_data", "Positions": "_data", "Landmarks": "_morphometrics", "Outlines": "_morphometrics",
    "Tree": "_tree", "Characters": "_specialist_data", "Sections": "_specialist_data",
}
__all__ = sorted([*INDEX, *_INFRASTRUCTURE])


def __getattr__(name):
    module = INDEX[name]["module"] if name in INDEX else _INFRASTRUCTURE.get(name)
    if module is None:
        raise AttributeError(f"module 'palaeokit' has no attribute {name!r}; see palaeokit.catalog() or palaeokit.find('...')")
    value = getattr(importlib.import_module(f"palaeokit.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
