"""End-to-end example on SYNTHETIC data (no instrument data are used).

1. Simulate a five-standard calibration run and a protein run (void aggregate,
   dimer, monomer) in the UNICORN paired-column text layout.
2. Read both files back with the parser.
3. Calibrate the column from the standards run.
4. Analyse the protein run (drop-line and EMG-fit integration) and compare with
   the known truth.

Run:  python examples/run_example.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from secchrom import analyze, baseline, find_peaks, fit_calibration, read_unicorn, write_unicorn
from secchrom import synthetic
from secchrom.plot import plot_calibration, plot_run

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "output"
MONOMER_MW = 52_000.0  # Da, invented


def main() -> None:
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    col = synthetic.Column()

    std_chrom, std_truth = synthetic.standards_run(col, seed=0)
    smp_chrom, smp_truth = synthetic.sample_run(MONOMER_MW, column=col, seed=1)
    write_unicorn(std_chrom, DATA / "synthetic_standards_run.csv")
    write_unicorn(smp_chrom, DATA / "synthetic_sample_run.csv")

    # --- calibration from the standards run --------------------------------------
    std = read_unicorn(DATA / "synthetic_standards_run.csv")
    uv = std.get("uv280")
    sig, _ = baseline.correct(uv.x, uv.y)
    peaks = find_peaks(uv.x, sig, window=(col.v0 - 1, col.vt + 0.5))
    names = [n for n, _ in synthetic.STANDARDS]
    mws = [m for _, m in synthetic.STANDARDS]
    cal = fit_calibration([p.apex_ml for p in peaks], mws, col.v0, col.vt, names=names)
    cal.to_json(OUT / "calibration.json")
    print(f"Calibration: log10(MW) = {cal.intercept:.3f} {cal.slope:+.3f} Kav, R2 = {cal.r2:.5f}")
    print(pd.DataFrame(cal.standards)[["name", "mw_da", "ve_ml", "kav", "error_pct"]].round(3).to_string(index=False))

    # --- sample run ------------------------------------------------------------------
    smp = read_unicorn(DATA / "synthetic_sample_run.csv")
    print("\nTrue area %:", {k: round(v, 2) for k, v in smp_truth.area_pct.items()})
    for method in ("drop", "fit"):
        res = analyze(smp, calibration=cal, monomer_mw=MONOMER_MW, integration=method,
                      ext_coeff=1.0, pathlength_cm=0.2)
        cols = ["peak", "apex_ml", "area_pct", "mw_app_kda", "call", "a260_a280", "fractions"]
        print(f"\nIntegration = {method}")
        print(res.table[cols].round(3).to_string(index=False))
        s = res.summary
        print(f"monomer {s['monomer_pct']:.2f}%  aggregate (all > monomer) {s['aggregate_pct']:.2f}%  "
              f"HMW vs main peak {s['hmw_pct']:.2f}%")
        res.table.to_csv(OUT / f"sample_peaks_{method}.csv", index=False)
        if method == "drop":
            plot_run(res, OUT / "sample_chromatogram.png",
                     title="Synthetic protein run (aggregate, dimer, monomer)")
            plot_calibration(cal, OUT / "calibration.png", peaks_ve=res.table["apex_ml"],
                             peak_labels=[str(c) for c in res.table["call"]])

    # Apex accuracy for the record
    err = np.array(res.table["apex_ml"]) - np.array(smp_truth.apex_ml)
    print(f"\nApex error vs truth (mL): {np.round(err, 3).tolist()}")
    print(f"Figures and tables written to {OUT}")


if __name__ == "__main__":
    main()
