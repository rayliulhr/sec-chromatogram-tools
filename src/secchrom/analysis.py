"""End-to-end analysis of one SEC run."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from . import baseline as bl
from .calibration import Calibration, kav
from .chromatogram import Chromatogram
from .oligomer import call_oligomer
from .peaks import Peak, find_peaks, fit_peaks


def _baseline(x, y, method, kw, window, margin):
    if method != "als" or window is None:
        return bl.correct(x, y, method, **(kw or {}))
    m = (x >= window[0] - margin) & (x <= window[1] + margin)
    if m.sum() < 10:
        return bl.correct(x, y, method, **(kw or {}))
    _, b_in = bl.correct(x[m], y[m], method, **(kw or {}))
    base = np.interp(x, x[m], b_in)  # held constant outside the fitted range
    return y - base, base


@dataclass
class AnalysisResult:
    chrom: Chromatogram
    x: np.ndarray
    raw: np.ndarray
    baseline: np.ndarray
    signal: np.ndarray
    peaks: list[Peak]
    table: pd.DataFrame
    summary: dict
    calibration: Calibration | None = None
    window: tuple[float, float] | None = None
    settings: dict = field(default_factory=dict)


def analyze(chrom: Chromatogram, *, calibration: Calibration | None = None,
            monomer_mw: float | None = None, baseline: str = "als", baseline_kw: dict | None = None,
            window: tuple[float, float] | None = None, integration: str = "drop",
            min_prominence: float = 0.02, ext_coeff: float | None = None,
            pathlength_cm: float | None = None, oligomer_tol: float = 0.25,
            void_margin_ml: float = 0.3, baseline_margin_ml: float = 2.0,
            fit_misfit_warn: float = 2.0) -> AnalysisResult:
    """Baseline-correct UV280, find and integrate peaks, then add MW, oligomer, purity.

    Parameters
    ----------
    calibration : column calibration; without it no MW or oligomer call is made.
    monomer_mw : monomer molecular weight in Da (e.g. from sequence).
    baseline : ``als`` (default), ``linear`` (``baseline_kw={'anchors': [...]}``) or ``none``.
    window : (lo, hi) mL range for peaks. Default: V0 - 1 mL to Vt when calibrated.
        With a window, the ALS baseline is fitted only on the window +/- ``baseline_margin_ml``
        so that injection transients at the start of a run do not bend it.
    integration : ``drop`` (valley drop lines) or ``fit`` (EMG deconvolution).
    ext_coeff : absorbance of a 1 mg/mL solution at 280 nm (1 cm), for mass per peak.
    pathlength_cm : UV flow-cell path length, needed with ``ext_coeff``.
    """
    uv = chrom.get("uv280")
    x, raw = uv.x, uv.y
    if window is None and calibration is not None:
        window = (calibration.v0 - 1.0, calibration.vt)
    sig, base = _baseline(x, raw, baseline, baseline_kw, window, baseline_margin_ml)
    peaks = find_peaks(x, sig, window=window, min_prominence=min_prominence)
    if integration == "fit":
        peaks = fit_peaks(x, sig, peaks)
    elif integration != "drop":
        raise ValueError("integration must be 'drop' or 'fit'")

    # A260/A280 over each peak's bounds
    s260 = None
    if chrom.has("uv260"):
        c260 = chrom.get("uv260")
        y260 = c260.on_grid(x)
        good = np.isfinite(y260)
        y260c = np.full_like(x, np.nan)
        y260c[good], _ = _baseline(x[good], y260[good], baseline, baseline_kw, window,
                                   baseline_margin_ml)
        s260 = y260c

    rows = []
    for i, p in enumerate(peaks, start=1):
        row = {"peak": i, "apex_ml": p.apex_ml, "start_ml": p.start_ml, "end_ml": p.end_ml,
               "height_mau": p.height, "fwhm_ml": p.fwhm_ml, "area_mau_ml": p.area,
               "area_pct": p.area_pct, "shoulder": p.shoulder}
        if integration == "fit":
            row["fit_misfit_pct"] = p.fit_misfit_pct
        if s260 is not None:
            m = (x >= p.start_ml) & (x <= p.end_ml) & np.isfinite(s260)
            m280 = (x >= p.start_ml) & (x <= p.end_ml)
            a280 = trapezoid(sig[m280], x[m280])
            row["a260_a280"] = float(trapezoid(s260[m], x[m]) / a280) if a280 > 0 else np.nan
        if calibration is not None:
            row["kav"] = float(kav(p.apex_ml, calibration.v0, calibration.vt))
            mw = float(calibration.mw(p.apex_ml))
            if p.apex_ml <= calibration.v0 + void_margin_ml:
                mw = np.nan  # excluded from the pores: MW not measurable
            row["mw_app_kda"] = mw / 1000
            lo, hi = calibration.range_mw
            row["in_cal_range"] = bool(lo <= mw <= hi) if np.isfinite(lo) else np.nan
            if monomer_mw:
                c = call_oligomer(mw, monomer_mw, ve=p.apex_ml, v0=calibration.v0,
                                  void_margin_ml=void_margin_ml, tol=oligomer_tol)
                row.update({"mw_ratio": c.ratio, "call": c.label, "n": c.n, "confident": c.confident})
        if ext_coeff and pathlength_cm:
            # area (mAU*mL) / 1000 -> AU*mL; / (eps * l) -> mg
            row["mass_mg"] = p.area / 1000.0 / (ext_coeff * pathlength_cm)
        row["fractions"] = ",".join(
            lab for lab, a, b in chrom.fraction_intervals() if b > p.start_ml and a < p.end_ml)
        rows.append(row)
    table = pd.DataFrame(rows)

    summary: dict = {"n_peaks": len(peaks), "integration": integration, "baseline": baseline}
    if integration == "fit" and peaks:
        worst = float(np.nanmax([p.fit_misfit_pct for p in peaks] + [0.0]))
        summary["fit_misfit_pct"] = worst
        if worst > fit_misfit_warn:
            summary["warning"] = (f"EMG fit misfit {worst:.1f}% > {fit_misfit_warn}%: peaks are not "
                                  "single-species shapes; prefer integration='drop'")
    if peaks:
        areas = np.array([max(p.area, 0.0) for p in peaks])
        total = areas.sum()
        main = int(np.argmax(areas))
        table["class"] = ["HMW" if i < main else "main" if i == main else "LMW"
                          for i in range(len(peaks))]
        summary.update({
            "total_area_mau_ml": float(total),
            "main_peak": main + 1,
            "main_apex_ml": peaks[main].apex_ml,
            "hmw_pct": float(100 * areas[:main].sum() / total),
            "main_pct": float(100 * areas[main] / total),
            "lmw_pct": float(100 * areas[main + 1:].sum() / total),
        })
        if calibration is not None:
            summary["main_mw_app_kda"] = float(table.loc[main, "mw_app_kda"])
        if "call" in table:
            n = table["n"].fillna(0).astype(int).to_numpy()
            calls = table["call"].to_numpy()
            bigger = (n >= 2) | np.isin(calls, ["void/aggregate", "HMW aggregate"])
            summary["monomer_pct"] = float(100 * areas[n == 1].sum() / total)
            summary["aggregate_pct"] = float(100 * areas[bigger].sum() / total)
            summary["state_pct"] = {str(k): float(100 * v) for k, v in
                                    (table.assign(a=areas / total).groupby("call")["a"].sum()).items()}
            summary["main_call"] = str(calls[main])
        if "mass_mg" in table:
            summary["total_mass_mg"] = float(table["mass_mg"].sum())
    return AnalysisResult(chrom=chrom, x=x, raw=raw, baseline=base, signal=sig, peaks=peaks,
                          table=table, summary=summary, calibration=calibration, window=window,
                          settings={"monomer_mw": monomer_mw, "min_prominence": min_prominence})
