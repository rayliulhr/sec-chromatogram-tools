"""Synthetic SEC runs with known ground truth (for tests, examples and benchmarks).

Nothing here is instrument data. The column, standards' elution volumes and protein
species are invented; standards use the nominal molecular weights printed for common
commercial gel-filtration standard kits (thyroglobulin 670 kDa, gamma-globulin 158 kDa,
ovalbumin 44 kDa, myoglobin 17 kDa, vitamin B12 1.35 kDa).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .chromatogram import Chromatogram, Curve
from .peaks import emg


@dataclass
class Column:
    """Invented analytical column (geometry loosely like a 24 mL 10/300 column)."""

    v0: float = 8.8
    vt: float = 24.0
    intercept: float = 6.30   # log10(MW/Da) at Kav = 0
    slope: float = -3.9

    def ve(self, mw_da: float) -> float:
        k = (np.log10(mw_da) - self.intercept) / self.slope
        return self.v0 + k * (self.vt - self.v0)


STANDARDS = [
    ("thyroglobulin", 670_000.0),
    ("gamma-globulin", 158_000.0),
    ("ovalbumin", 44_000.0),
    ("myoglobin", 17_000.0),
    ("vitamin B12", 1_350.0),
]


@dataclass
class Species:
    name: str
    area: float                 # true UV280 area, mAU*mL
    mw_da: float | None = None  # elutes per calibration; None needs ``ve``
    ve: float | None = None     # explicit apex volume (e.g. void aggregate at V0)
    sigma: float = 0.30         # Gaussian width, mL
    tau: float = 0.12           # exponential tail, mL
    r260: float = 0.57          # A260/A280 (0.57 ~ pure protein)
    shape_error: float = 1.0    # multiplies the MW used for elution (non-globular shape)


@dataclass
class Truth:
    species: list[Species]
    apex_ml: list[float]
    area_pct: dict[str, float]
    column: Column
    params: dict = field(default_factory=dict)


def simulate_run(species: list[Species], column: Column | None = None, *, dx: float = 0.01,
                 end_ml: float = 26.0, noise_sd: float = 0.15, drift: tuple[float, float, float] = (0.5, 0.04, 0.002),
                 frac_start: float = 7.0, frac_end: float = 22.0, frac_size: float = 0.5,
                 cond_ms: float = 15.0, seed: int | None = 0) -> tuple[Chromatogram, Truth]:
    """Simulate UV280, UV260, conductivity and fraction marks for a list of species.

    ``drift`` = (offset, linear, quadratic) baseline coefficients in mAU over volume (mL).
    """
    column = column or Column()
    rng = np.random.default_rng(seed)
    x = np.round(np.arange(0.0, end_ml + dx / 2, dx), 6)
    base = drift[0] + drift[1] * x + drift[2] * x ** 2
    u280 = base.copy()
    u260 = 0.6 * base.copy()
    apexes = []
    for s in species:
        ve = s.ve if s.ve is not None else column.ve(s.mw_da * s.shape_error)
        apexes.append(float(ve))
        shape = emg(x, s.area, ve, s.sigma, s.tau)
        u280 += shape
        u260 += s.r260 * shape
    u280 += rng.normal(0, noise_sd, x.size)
    u260 += rng.normal(0, noise_sd, x.size)
    # conductivity: running buffer with a small sample-buffer salt mismatch near Vt
    cond = cond_ms + 0.8 * np.exp(-0.5 * ((x - (column.vt - 1.0)) / 0.4) ** 2)
    cond = cond * (1 - np.exp(-x / 0.3))  # ramps up from the injection
    cond += rng.normal(0, 0.005, x.size)

    chrom = Chromatogram(source="synthetic")
    chrom.curves["UV 1_280"] = Curve("UV 1_280", "mAU", x, u280)
    chrom.curves["UV 2_260"] = Curve("UV 2_260", "mAU", x, u260)
    chrom.curves["Cond"] = Curve("Cond", "mS/cm", x, cond)
    chrom.injections = [0.0]
    marks = np.arange(frac_start, frac_end + 1e-9, frac_size)
    rows = "ABCDEFGH"
    labels = [f"{rows[(i // 12) % 8]}{i % 12 + 1}" for i in range(len(marks) - 1)]
    chrom.fractions = [(float(v), lab) for v, lab in zip(marks[:-1], labels)] + [(float(marks[-1]), "Waste")]

    total = sum(s.area for s in species)
    truth = Truth(species=species, apex_ml=apexes,
                  area_pct={s.name: 100 * s.area / total for s in species}, column=column,
                  params={"noise_sd": noise_sd, "dx": dx, "drift": drift, "seed": seed})
    return chrom, truth


def standards_run(column: Column | None = None, **kw) -> tuple[Chromatogram, Truth]:
    """Synthetic calibration run of the five standards (V0 and Vt supplied separately)."""
    column = column or Column()
    sp = [Species(n, area=40.0, mw_da=m, sigma=0.25, tau=0.08) for n, m in STANDARDS]
    return simulate_run(sp, column, **kw)


def sample_run(monomer_mw: float = 52_000.0, *, monomer=60.0, dimer=12.0, aggregate=5.0,
               column: Column | None = None, **kw) -> tuple[Chromatogram, Truth]:
    """Synthetic protein: void aggregate + dimer + monomer."""
    column = column or Column()
    sp = [
        Species("aggregate", area=aggregate, ve=column.v0 + 0.05, sigma=0.22, tau=0.10, r260=0.9),
        Species("dimer", area=dimer, mw_da=2 * monomer_mw),
        Species("monomer", area=monomer, mw_da=monomer_mw),
    ]
    return simulate_run(sp, column, **kw)
