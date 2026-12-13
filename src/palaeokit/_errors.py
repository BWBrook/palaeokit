"""Coded errors, warnings and diagnostics shared by every operation."""

from dataclasses import dataclass, field


class PalaeoError(Exception):
    """A refusal with a stable machine-readable code, a reason and, where one exists, what to do instead."""

    def __init__(self, code: str, message: str, hint: str | None = None, **details):
        joiner = " " if message.rstrip().endswith((".", "?", "!", ":", ";")) else ". "
        super().__init__(message if hint is None else f"{message.rstrip()}{joiner}{hint}")
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details

    def as_dict(self):
        return {"status": "error", "code": self.code, "message": self.message, "hint": self.hint,
                "details": self.details}


class PalaeoWarning(UserWarning):
    """A scientific caution attached to a result and also raised through the warnings module."""


class MaturityWarning(PalaeoWarning):
    """Raised when an operation below the cross-checked tier is called."""


@dataclass(frozen=True)
class Diagnostic:
    """One labelled caution or observation: a stable code, a sentence and structured details."""

    code: str
    message: str
    details: dict = field(default_factory=dict)

    def as_dict(self):
        return {"code": self.code, "message": self.message, "details": dict(self.details)}

    @classmethod
    def of(cls, item):
        if isinstance(item, cls):
            return item
        return cls(item["code"], item["message"], dict(item.get("details", {})))


def option(value, allowed, name):
    """Refuse an option outside its declared set."""
    if not isinstance(value, str) or value not in allowed:
        raise PalaeoError("invalid_option", f"{name} must be one of {', '.join(map(repr, allowed))}; got {value!r}")
    return value


LIMITS = {"matrix_bytes": 1024**3, "permutations": 10_000_000,
          "exhaustive_taxa": 10, "search_nodes": 5_000_000, "retained_trees": 10_000,
          "cliques": 10_000, "mcmc_steps": 5_000_000, "annealing_trials": 2_000_000,
          "work_units": 500_000_000}


def guard_work(requested, key, what):
    """Check an integer cost before allocation or as enumeration advances."""
    if requested > LIMITS[key]:
        raise PalaeoError("resource_limit", f"{what} exceeds the {key} budget",
                          hint=f"Reduce the problem size or deliberately raise pk.limits({key}=...).",
                          limit=LIMITS[key], requested=int(requested), budget=key)


def limits(**changes):
    """Return the resource limits, after applying any changes (memory, permutations and specialist work)."""
    for key, value in changes.items():
        if key not in LIMITS or not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise PalaeoError("invalid_option", f"Unknown or invalid limit {key}={value!r}; limits are {sorted(LIMITS)}")
        LIMITS[key] = value
    return dict(LIMITS)


def guard_bytes(estimated, what):
    """Refuse an allocation before it is made."""
    if estimated > LIMITS["matrix_bytes"]:
        raise PalaeoError("resource_limit", f"{what} would need about {estimated / 1024**2:.0f} MiB",
                          hint=f"The limit is {LIMITS['matrix_bytes'] / 1024**2:.0f} MiB; raise it deliberately with "
                               "palaeokit.limits(matrix_bytes=...) or reduce the table.",
                          estimated_bytes=int(estimated), limit_bytes=LIMITS["matrix_bytes"])
