"""Discrete character matrices from Maddison, Swofford & Maddison (1997) NEXUS
and Goloboff & Catalano (2016) TNT, standard xread data. PAST 5.4 pp. 16, 136.
Only data declarations are interpreted. No command language is evaluated.
"""

import re
from typing import Literal

from ._errors import PalaeoError, guard_bytes, option
from ._registry import operation
from ._specialist_data import Characters


Gap = Literal["missing", "extra_state"]


@operation(
    domain="phylogenetics",
    summary="Declare a discrete character matrix with taxon names and state alphabets",
    keywords=("encode morphological character states", "uncertainty", "polymorphism", "gap"),
    conventions=(
        "? unknown, - gap, braces uncertainty, parentheses polymorphism",
        "alphabet order defines ordered cost",
    ),
    variants=("gap",),
)
def characters(
    values: object,
    taxa: object,
    *,
    names: object = None,
    alphabets: object = None,
    ordered: object = False,
    weights: object = None,
    outgroup: str | None = None,
    gap: Gap = "missing",
):
    """Encode characters without losing distinctions among ambiguous observations.

    Supply one row per taxon, with separate cells. Ordered flags and weights
    refer to columns. A gap can be missing or a new last state. Explicit
    alphabets preserve unobserved intermediate states. Supply large weights
    as integers. Floats beyond consecutive integer precision are refused.

    >>> import palaeokit as pk
    >>> c = pk.characters([[0, "?"], [2, "{10}"]], ["x", "y"], ordered=[True, False])
    >>> c.values[1]
    ('2', '{0,1}')
    """
    return Characters(
        values, taxa, names=names, alphabets=alphabets, ordered=ordered, weights=weights, outgroup=outgroup, gap=gap
    )


def _comments(s):
    level, quote, out = 0, None, []
    for c in s:
        if quote:
            out.append(c)
            if c == quote:
                quote = None
        elif c == "[":
            level += 1
        elif c == "]":
            level -= 1
            if level < 0:
                raise ValueError("Unmatched closing bracket")
        elif not level:
            out.append(c)
            if c in "\"'":
                quote = c
    if quote or level:
        raise ValueError("Unclosed comment or quoted token")
    return "".join(out)


def _words(row):
    return [
        part[1:-1].replace("''", "'") if part.startswith("'") else part
        for part in re.findall(r"'(?:[^']|'')*'|[^\s']+", row)
    ]


def _dimensions(text, field):
    match = re.search(r"\b" + field + r"\s*=\s*(\d+)", text, re.I)
    if not match or not int(match[1]):
        raise ValueError(f"Missing or invalid {field}")
    return int(match[1])


def _setting(fmt, key, default):
    match = re.search(r"\b" + key + r"""\s*=\s*("[^"]*"|'[^']*'|\S+)""", fmt, re.I)
    return match[1].strip("\"'") if match else default


def _cells(text, missing, gap, tnt):
    result, pos = [], 0
    while pos < len(text):
        symbol = text[pos]
        if symbol == missing:
            result.append("?")
        elif symbol == gap:
            result.append("-")
        elif symbol in ("[", "{", "("):
            end = text.index({"[": "]", "{": "}", "(": ")"}[symbol], pos + 1)
            if symbol == "[":
                if not tnt:
                    raise ValueError("Unexpected bracket")
                result.append("(" + text[pos + 1 : end] + ")")
            else:
                result.append(text[pos : end + 1])
            pos = end
        elif symbol.isalnum():
            result.append(symbol)
        else:
            raise ValueError(f"Unexpected state {symbol!r}")
        pos += 1
    return result


def _matrix(matrix, ntax, nchar, missing, gap, interleave, tnt=False, labels=None, fold=False):
    guard_bytes(ntax * nchar * 64, "character matrix")
    lines = [line for line in matrix.splitlines() if line.strip()]
    if len(lines) < ntax or len(lines) % ntax or (len(lines) > ntax and not interleave):
        raise ValueError("Expected complete blocks of NTAX lines")
    rows, ids = [[] for _ in range(ntax)], []
    for offset in range(0, len(lines), ntax):
        widths = set()
        for i, line in enumerate(lines[offset : offset + ntax]):
            parts = _words(line)
            if not offset:
                ids.append(parts.pop(0))
            elif parts[0] == ids[i]:
                parts.pop(0)
            elif parts[0] in ids:
                raise ValueError("Taxon order changed between blocks")
            data = "".join(parts)
            chunk = _cells(data.upper() if fold else data, missing, gap, tnt)
            rows[i].extend(chunk)
            widths.add(len(chunk))
        if len(widths) != 1 or 0 in widths:
            raise ValueError("Unequal or empty segments within a matrix block")
    if any(len(v) != nchar for v in rows) or (labels and sorted(labels) != sorted(ids)):
        raise ValueError("Matrix does not match declared character count or taxon labels")
    return rows, ids


def _nexus(raw):
    text = _comments(raw)
    blocks = re.findall(r"\bbegin\s+(?:data|characters)\s*;(.*?)\bend(?:block)?\s*;", text, re.I | re.S)
    if len(blocks) != 1:
        raise ValueError("Supply one DATA or CHARACTERS block")
    block = blocks[0]
    taxblocks = re.findall(r"\bbegin\s+taxa\s*;(.*?)\bend(?:block)?\s*;", text, re.I | re.S)
    if len(taxblocks) > 1:
        raise ValueError("More than one TAXA block")
    context = (taxblocks[0] if taxblocks else "") + block
    dimensions = re.findall(r"\bdimensions\s+([^;]+);", context, re.I)
    sizes = {_dimensions(line, "ntax") for line in dimensions if re.search(r"\bntax\b", line, re.I)}
    widths = {_dimensions(line, "nchar") for line in dimensions if re.search(r"\bnchar\b", line, re.I)}
    if len(sizes) != 1 or len(widths) != 1:
        raise ValueError("Supply consistent NTAX and NCHAR dimensions")
    ntax, nchar = sizes.pop(), widths.pop()
    taxa = re.search(r"\btaxlabels\s+([^;]+);", context, re.I)
    labels = _words(taxa[1]) if taxa else None
    fmt = re.search(r"\bformat\s+([^;]+);", block, re.I)
    fmt = fmt[1] if fmt else ""
    if _setting(fmt, "datatype", "standard").lower() != "standard" or re.search(
        r"\b(?:transpose|nolabels|equate|tokens|matchchar)\b", fmt, re.I
    ):
        raise ValueError("Only labelled discrete STANDARD matrices without recoding are supported")
    missing, gap = _setting(fmt, "missing", "?"), _setting(fmt, "gap", "-")
    symbols = "".join(_setting(fmt, "symbols", "").split())
    fold = not re.search(r"\brespectcase\b", fmt, re.I)
    if fold:
        missing, gap, symbols = missing.upper(), gap.upper(), symbols.upper()
    if len(missing) != 1 or len(gap) != 1 or missing == gap or missing in symbols or gap in symbols:
        raise ValueError("MISSING, GAP and SYMBOLS must be distinct")
    flag = _setting(fmt, "interleave", "yes" if re.search(r"\binterleave\b", fmt, re.I) else "no")
    if flag.lower() not in ("yes", "no"):
        raise ValueError("INTERLEAVE takes YES or NO")
    matrices = re.findall(r"(?:^|(?<=;))\s*matrix\b([^;]*);", block, re.I)
    if len(matrices) != 1:
        raise ValueError("Expected one MATRIX")
    rows, ids = _matrix(matrices[0], ntax, nchar, missing, gap, flag.lower() == "yes", labels=labels, fold=fold)
    named = re.search(r"\bcharlabels\s+([^;]+);", block, re.I)
    names = _words(named[1]) if named else None
    return rows, ids, [symbols] * nchar if symbols else None, names


def _tnt(raw):
    data = re.search(r"\bxread\s+(?:'(?:[^']|'')*'\s*)?(\d+)\s+(\d+)\s+([^;]+);", raw, re.I)
    if not data or not int(data[1]) or not int(data[2]) or re.search(r"\bxread\b", raw[data.end() :], re.I):
        raise ValueError("Expected xread, NCHAR NTAX and terminated matrix")
    if re.search(r"\b(?:ccode|costs|cnames|tread|nstates\s+(?:dna|prot|cont))\b", raw, re.I):
        raise ValueError("Supply a plain discrete xread matrix and specify analysis metadata separately")
    nchar, ntax = int(data[1]), int(data[2])
    rows, ids = _matrix(data[3], ntax, nchar, "?", "-", False, tnt=True)
    return rows, ids, None, None


def _name(j):
    name = ""
    while j:
        j, r = divmod(j - 1, 26)
        name = chr(65 + r) + name
    return name


@operation(
    domain="phylogenetics",
    summary="Parse NEXUS characters or import a TNT xread matrix",
    keywords=("read nexus", "interleave", "TNT xread", "cladistics"),
    conventions=("labelled discrete matrices", "TNT brackets preserve polymorphism", "one data block"),
    variants=("format", "gap"),
    files=("source",),
    text=lambda s: "\n" in s or "\r" in s,
)
def read_characters(
    source: object,
    *,
    format: Literal["nexus", "tnt"] = "nexus",
    outgroup: str | None = None,
    gap: Gap = "missing",
    ordered: object = False,
    weights: object = None,
):
    r"""Read a standard discrete NEXUS DATA or CHARACTERS block, or a TNT xread matrix.

    Supply a path, bytes or multiline text. Character names default to A, B,
    ... AA, AB, etc. No analysis commands are run. Set order and weights here.

    >>> import palaeokit as pk
    >>> pk.read_characters("xread 2 2\nA 01\nB 10;", format="tnt").names
    ('A', 'B')
    """
    option(format, ("nexus", "tnt"), "format")
    if not isinstance(source, (bytes, bytearray)):
        raise PalaeoError("invalid_character_file", "Supply a path, bytes or multiline text")
    try:
        raw = source.decode("utf-8-sig")
        rows, ids, alphabets, names = _nexus(raw) if format == "nexus" else _tnt(raw)
    except (IndexError, ValueError, OverflowError) as exc:
        raise PalaeoError("invalid_character_file", f"Invalid {format} input. {exc}") from exc
    names = names or [_name(i + 1) for i in range(len(rows[0]))]
    return Characters(
        rows, ids, names=names, alphabets=alphabets, ordered=ordered, weights=weights, outgroup=outgroup, gap=gap
    )
