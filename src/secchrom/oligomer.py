"""Oligomer-state calls from apparent molecular weight."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_NAMES = {1: "monomer", 2: "dimer", 3: "trimer", 4: "tetramer", 5: "pentamer", 6: "hexamer",
          7: "heptamer", 8: "octamer", 10: "decamer", 12: "dodecamer"}


def state_name(n: int) -> str:
    return _NAMES.get(n, f"{n}-mer")


@dataclass
class OligomerCall:
    label: str        # e.g. "dimer", "void/aggregate", "HMW aggregate", "fragment/LMW"
    n: int | None     # nearest integer state, None for void/fragment
    ratio: float      # apparent MW / monomer MW
    confident: bool   # ratio within tolerance of n


def call_oligomer(mw_app: float, mw_monomer: float, *, ve: float | None = None,
                  v0: float | None = None, void_margin_ml: float = 0.3, max_n: int = 12,
                  tol: float = 0.25) -> OligomerCall:
    """Nearest oligomeric state for an apparent MW.

    * A peak eluting within ``void_margin_ml`` of V0 is excluded from the pores and
      is called ``void/aggregate``; its MW cannot be read from the calibration.
    * ``ratio > max_n + 0.5`` is called ``HMW aggregate``.
    * ``ratio < 0.5`` is called ``fragment/LMW``.
    * Otherwise the nearest integer n is reported; ``confident`` is True when
      ``|ratio - n| / n <= tol``. SEC MW of non-globular or elongated proteins can be
      off by much more than this, so treat calls as hypotheses (see README).
    """
    if mw_monomer <= 0:
        raise ValueError("monomer MW must be positive")
    ratio = float(mw_app / mw_monomer) if np.isfinite(mw_app) else np.nan
    if ve is not None and v0 is not None and ve <= v0 + void_margin_ml:
        return OligomerCall("void/aggregate", None, ratio, False)
    if not np.isfinite(ratio):
        return OligomerCall("unknown", None, ratio, False)
    if ratio < 0.5:
        return OligomerCall("fragment/LMW", None, ratio, False)
    if ratio > max_n + 0.5:
        return OligomerCall("HMW aggregate", None, ratio, False)
    n = max(1, int(round(ratio)))
    return OligomerCall(state_name(n), n, ratio, abs(ratio - n) / n <= tol)
