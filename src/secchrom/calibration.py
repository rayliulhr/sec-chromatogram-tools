"""Column calibration: log10(MW) against the partition coefficient Kav."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np


def kav(ve, v0: float, vt: float):
    """Kav = (Ve - V0) / (Vt - V0)."""
    if vt <= v0:
        raise ValueError("Vt must be larger than V0")
    return (np.asarray(ve, float) - v0) / (vt - v0)


@dataclass
class Calibration:
    """Linear calibration ``log10(MW / Da) = intercept + slope * Kav``."""

    v0: float
    vt: float
    slope: float
    intercept: float
    r2: float = np.nan
    standards: list[dict] = field(default_factory=list)

    def mw(self, ve):
        """Apparent molecular weight (Da) at elution volume(s) ``ve``."""
        return 10 ** (self.intercept + self.slope * kav(ve, self.v0, self.vt))

    def ve(self, mw):
        """Expected elution volume (mL) for molecular weight(s) ``mw`` (Da)."""
        k = (np.log10(np.asarray(mw, float)) - self.intercept) / self.slope
        return self.v0 + k * (self.vt - self.v0)

    @property
    def range_mw(self) -> tuple[float, float]:
        """MW range spanned by the standards; outside it the line is extrapolated."""
        if not self.standards:
            return (np.nan, np.nan)
        m = [s["mw_da"] for s in self.standards]
        return (min(m), max(m))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text()))


def fit_calibration(ve, mw, v0: float, vt: float, names=None) -> Calibration:
    """Least-squares fit of log10(MW) on Kav for a set of standards."""
    ve = np.asarray(ve, float)
    mw = np.asarray(mw, float)
    if ve.size < 2 or ve.size != mw.size:
        raise ValueError("need at least two standards with matching Ve and MW")
    k = kav(ve, v0, vt)
    logm = np.log10(mw)
    slope, intercept = np.polyfit(k, logm, 1)
    pred = intercept + slope * k
    ss_res = float(np.sum((logm - pred) ** 2))
    ss_tot = float(np.sum((logm - logm.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    names = list(names) if names is not None else [f"std{i + 1}" for i in range(ve.size)]
    standards = [
        {"name": n, "mw_da": float(m), "ve_ml": float(v), "kav": float(kk),
         "mw_fit_da": float(10 ** p), "error_pct": float(100 * (10 ** p - m) / m)}
        for n, m, v, kk, p in zip(names, mw, ve, k, pred)
    ]
    return Calibration(v0=float(v0), vt=float(vt), slope=float(slope), intercept=float(intercept),
                       r2=float(r2), standards=standards)


def match_standards(apex_ml, mw_da) -> list[tuple[float, float]]:
    """Pair detected apexes with standards by elution order (largest MW first).

    Takes the ``len(mw_da)`` apexes given (already filtered to the standards' peaks)
    and pairs the earliest-eluting with the largest standard.
    """
    apex = sorted(float(a) for a in apex_ml)
    mws = sorted((float(m) for m in mw_da), reverse=True)
    if len(apex) != len(mws):
        raise ValueError(f"found {len(apex)} peaks for {len(mws)} standards")
    return list(zip(apex, mws))
