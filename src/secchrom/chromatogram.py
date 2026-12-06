"""In-memory model of one SEC run: numeric curves plus fraction and injection marks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Curve:
    """One numeric curve. ``x`` is retention volume (mL), ``y`` the signal."""

    name: str
    unit: str
    x: np.ndarray
    y: np.ndarray

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.x.shape != self.y.shape:
            raise ValueError(f"curve {self.name!r}: x and y lengths differ")
        order = np.argsort(self.x, kind="stable")
        self.x, self.y = self.x[order], self.y[order]

    def on_grid(self, x: np.ndarray) -> np.ndarray:
        """Signal linearly interpolated onto another volume grid (NaN outside)."""
        return np.interp(x, self.x, self.y, left=np.nan, right=np.nan)


_UV_RE = re.compile(r"uv\s*\d?\s*[_\s-]?\s*(\d{3})", re.IGNORECASE)


def classify_curve(name: str, unit: str = "") -> str:
    """Map a UNICORN curve name to a canonical kind.

    Returns ``uv280``-style keys for UV curves with a wavelength, ``uv`` for a UV
    curve without one, ``cond``, ``conc_b``, ``pressure``, ``ph``, ``temp``,
    ``fraction``, ``injection``, ``logbook`` or ``other``.
    """
    n = name.lower()
    u = unit.lower()
    if "fraction" in n or "fraction" in u:
        return "fraction"
    if "inject" in n or "inject" in u:
        return "injection"
    if "logbook" in n or "run log" in n or "logbook" in u:
        return "logbook"
    m = _UV_RE.search(name)
    if m:
        return f"uv{m.group(1)}"
    if re.search(r"\buv", n) or "mau" in u:
        return "uv"
    if "cond" in n and "%" not in n:
        return "cond"
    if "conc" in n or re.search(r"\b%b\b", n):
        return "conc_b"
    if "press" in n:
        return "pressure"
    if re.search(r"\bph\b", n):
        return "ph"
    if "temp" in n:
        return "temp"
    return "other"


@dataclass
class Chromatogram:
    curves: dict[str, Curve] = field(default_factory=dict)
    fractions: list[tuple[float, str]] = field(default_factory=list)
    injections: list[float] = field(default_factory=list)
    events: list[tuple[float, str]] = field(default_factory=list)  # run log / logbook text
    source: str | None = None

    def kinds(self) -> dict[str, str]:
        return {name: classify_curve(name, c.unit) for name, c in self.curves.items()}

    def get(self, kind: str) -> Curve:
        """Return the first curve of a canonical kind (e.g. ``uv280``, ``cond``).

        ``uv280`` falls back to an unlabelled UV curve when no 280 nm curve exists.
        """
        kinds = self.kinds()
        for name, k in kinds.items():
            if k == kind:
                return self.curves[name]
        if kind == "uv280":
            for name, k in kinds.items():
                if k == "uv":
                    return self.curves[name]
        raise KeyError(f"no {kind!r} curve; available: {kinds}")

    def has(self, kind: str) -> bool:
        try:
            self.get(kind)
            return True
        except KeyError:
            return False

    def fraction_intervals(self) -> list[tuple[str, float, float]]:
        """(label, start, end) for each fraction; the last one ends at the next mark.

        Marks labelled ``Waste`` close the previous fraction but are not returned.
        """
        out = []
        marks = sorted(self.fractions)
        for (v, lab), nxt in zip(marks, marks[1:] + [(np.inf, "")]):
            if lab.strip().lower() in {"waste", ""}:
                continue
            end = nxt[0]
            if not np.isfinite(end):
                uv = self.get("uv280") if self.has("uv280") else None
                end = float(uv.x[-1]) if uv is not None else v
            out.append((lab.strip(), float(v), float(end)))
        return out
