"""Matplotlib figures for an analysed run and a calibration."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import AnalysisResult  # noqa: E402
from .calibration import Calibration, kav  # noqa: E402

_COLORS = ["#2a6f97", "#c44536", "#5a8f29", "#8e5ea2", "#d98e04", "#3d5a80", "#7b2d26"]


def plot_run(res: AnalysisResult, path=None, *, title: str | None = None, show_260: bool = True,
             show_cond: bool = True, show_fractions: bool = True, xlim=None, step_labels: int = 4):
    """UV trace with baseline, shaded integrated peaks, labels, conductivity and fractions."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    x = res.x
    uv_name = res.chrom.get("uv280").name
    ax.plot(x, res.raw, color="#222222", lw=1.1, label=uv_name)
    if show_260 and res.chrom.has("uv260"):
        c = res.chrom.get("uv260")
        ax.plot(c.x, c.y, color="#b07aa1", lw=0.9, alpha=0.9, label=c.name)
    ax.plot(x, res.baseline, color="#888888", lw=0.9, ls="--", label="baseline")
    for i, p in enumerate(res.peaks):
        m = (x >= p.start_ml) & (x <= p.end_ml)
        col = _COLORS[i % len(_COLORS)]
        ax.fill_between(x[m], res.baseline[m], res.raw[m], color=col, alpha=0.30, lw=0)
        row = res.table.iloc[i]
        lab = f"{i + 1}"
        if "call" in row and isinstance(row["call"], str):
            lab += f"\n{row['call']}"
        if "mw_app_kda" in row and np.isfinite(row["mw_app_kda"]) and row.get("call") != "void/aggregate":
            lab += f"\n{row['mw_app_kda']:.0f} kDa"
        lab += f"\n{p.area_pct:.1f}%"
        ytop = np.interp(p.apex_ml, x, res.raw)
        ax.annotate(lab, (p.apex_ml, ytop), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=col)
    cal = res.calibration
    if cal is not None:
        for v, name in ((cal.v0, "V0"), (cal.vt, "Vt")):
            ax.axvline(v, color="#999999", lw=0.8, ls=":")
            ax.text(v, 1.0, f" {name}", transform=ax.get_xaxis_transform(), fontsize=8,
                    color="#666666", va="top")
    ymin, ymax = ax.get_ylim()
    if show_fractions and res.chrom.fractions:
        ymin = min(ymin, -0.12 * ymax)  # empty strip at the bottom for fraction marks
    ax.set_ylim(ymin, ymax * 1.18)
    if show_fractions and res.chrom.fractions:
        trans = ax.get_xaxis_transform()
        for v, lab in res.chrom.fractions:
            ax.plot([v, v], [0, 0.035], color="#c0392b", lw=0.8, transform=trans, clip_on=False)
        for lab, a, b in res.chrom.fraction_intervals()[::step_labels]:
            ax.text(a, 0.045, lab, transform=trans, fontsize=6.5, ha="center",
                    color="#7f1d1d", va="bottom")
    handles, labels = ax.get_legend_handles_labels()
    if show_cond and res.chrom.has("cond"):
        c = res.chrom.get("cond")
        ax2 = ax.twinx()
        (h,) = ax2.plot(c.x, c.y, color="#e1a95f", lw=0.9, label="conductivity")
        lo, hi = float(np.nanmin(c.y[c.x > 1])), float(np.nanmax(c.y))
        ax2.set_ylim(lo - 2.5 * (hi - lo + 1e-9), hi + 0.3 * (hi - lo + 1e-9))
        ax2.set_ylabel(f"conductivity ({c.unit})", color="#b5762b")
        ax2.tick_params(axis="y", colors="#b5762b")
        ax2.spines["top"].set_visible(False)
        handles.append(h)
        labels.append("conductivity")
    ax.set_xlabel("volume (mL)")
    ax.set_ylabel("absorbance (mAU)")
    if xlim is not None:
        ax.set_xlim(*xlim)
    elif res.window is not None:
        ax.set_xlim(max(x[0], res.window[0] - 1.5), min(x[-1], res.window[1] + 1.5))
    ax.legend(handles, labels, loc="upper left", fontsize=8, frameon=False)
    ax.set_title(title or "SEC chromatogram", fontsize=11)
    ax.spines["top"].set_visible(False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def plot_calibration(cal: Calibration, path=None, *, peaks_ve=None, peak_labels=None):
    """log10(MW) vs Kav with the fitted line; optional sample peaks on the line."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    k = np.array([s["kav"] for s in cal.standards])
    m = np.array([s["mw_da"] for s in cal.standards])
    ax.scatter(k, np.log10(m), color="#2a6f97", zorder=3, label="standards")
    for s in cal.standards:
        ax.annotate(s["name"], (s["kav"], np.log10(s["mw_da"])), xytext=(4, 3),
                    textcoords="offset points", fontsize=7)
    kk = np.linspace(min(0, k.min()), max(1, k.max()), 50)
    ax.plot(kk, cal.intercept + cal.slope * kk, color="#555555", lw=1,
            label=f"fit: log MW = {cal.intercept:.3f} {cal.slope:+.3f} Kav (R² {cal.r2:.4f})")
    if peaks_ve is not None:
        pk = kav(np.asarray(peaks_ve, float), cal.v0, cal.vt)
        ax.scatter(pk, cal.intercept + cal.slope * pk, marker="x", color="#c44536", zorder=4,
                   label="sample peaks")
        for i, kv in enumerate(pk):
            lab = peak_labels[i] if peak_labels is not None else str(i + 1)
            ax.annotate(lab, (kv, cal.intercept + cal.slope * kv), xytext=(4, -10),
                        textcoords="offset points", fontsize=7, color="#c44536")
    ax.set_xlabel("Kav = (Ve − V0) / (Vt − V0)")
    ax.set_ylabel("log10(MW / Da)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Column calibration", fontsize=11)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
