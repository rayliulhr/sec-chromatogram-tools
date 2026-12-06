"""Monte Carlo benchmark on SYNTHETIC runs with known ground truth.

Each simulated run has a void aggregate, a dimer and a monomer with random amounts and
random monomer MW, on the synthetic column of ``secchrom.synthetic``. The column is
first calibrated from a simulated standards run at the same noise level, so the MW
error includes calibration error. Grid: 3 noise levels x 3 peak widths x N replicates.

Measures, per run: monomer apex error, monomer apparent-MW error, whether all three
oligomer calls are right, and the absolute error of monomer % and aggregate % for
drop-line and EMG-fit integration. A separate block shows what a non-globular shape
(apparent size x1.4 / x1.8) does to the calls.

Run:  python benchmarks/benchmark.py [--reps 25]   (needs pandas >= 2.2)
Writes benchmarks/results/benchmark_runs.csv and benchmark_summary.csv / .md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from secchrom import analyze, baseline, find_peaks, fit_calibration, synthetic

OUT = Path(__file__).resolve().parent / "results"
NOISE = {"low": 0.1, "medium": 0.5, "high": 1.5}   # mAU white noise (monomer apex ~25-110 mAU)
SIGMA = {"narrow": 0.25, "typical": 0.32, "broad": 0.40}  # mL; sets monomer/dimer resolution


def calibrate(col, noise, seed):
    ch, _ = synthetic.standards_run(col, noise_sd=noise, seed=seed)
    uv = ch.get("uv280")
    sig, _ = baseline.correct(uv.x, uv.y)
    pk = find_peaks(uv.x, sig, window=(col.v0 - 1, col.vt + 0.5))
    pk = sorted(sorted(pk, key=lambda p: p.area, reverse=True)[:5], key=lambda p: p.apex_ml)
    return fit_calibration([p.apex_ml for p in pk], [m for _, m in synthetic.STANDARDS], col.v0, col.vt)


def one_run(rng, col, cal, noise, sigma, seed, shape_error=1.0):
    mono_mw = float(rng.uniform(25_000, 120_000))
    mono = float(rng.uniform(30, 80))
    dimer = float(rng.uniform(0.05, 0.30)) * mono
    agg = float(rng.uniform(0.01, 0.10)) * mono
    sp = [
        synthetic.Species("aggregate", agg, ve=col.v0 + 0.05, sigma=0.22, tau=0.10),
        synthetic.Species("dimer", dimer, mw_da=2 * mono_mw, sigma=sigma, shape_error=shape_error),
        synthetic.Species("monomer", mono, mw_da=mono_mw, sigma=sigma, shape_error=shape_error),
    ]
    ch, truth = synthetic.simulate_run(sp, col, noise_sd=noise, seed=seed)
    total = agg + dimer + mono
    true_mono_pct, true_agg_pct = 100 * mono / total, 100 * (agg + dimer) / total
    rec = {"mono_mw_kda": mono_mw / 1000, "true_monomer_pct": true_mono_pct,
           "true_aggregate_pct": true_agg_pct}
    resolution = (truth.apex_ml[2] - truth.apex_ml[1]) / (2 * sigma * 2.0)  # Rs = dV / (4 sigma), tail ignored
    rec["resolution_rs"] = resolution
    for method in ("drop", "fit"):
        try:
            res = analyze(ch, calibration=cal, monomer_mw=mono_mw, integration=method)
        except Exception as e:  # noqa: BLE001
            rec[f"{method}_error"] = repr(e)
            continue
        t = res.table
        rec[f"{method}_n_peaks"] = len(t)
        ok3 = len(t) == 3 and list(t["call"]) == ["void/aggregate", "dimer", "monomer"]
        rec[f"{method}_calls_ok"] = ok3
        rec[f"{method}_monomer_err"] = res.summary.get("monomer_pct", np.nan) - true_mono_pct
        rec[f"{method}_aggregate_err"] = res.summary.get("aggregate_pct", np.nan) - true_agg_pct
        if len(t):
            main = t.iloc[int(np.argmax(t["area_mau_ml"]))]
            rec[f"{method}_mono_apex_err_ml"] = main["apex_ml"] - truth.apex_ml[2]
            rec[f"{method}_mono_mw_err_pct"] = 100 * (main["mw_app_kda"] * 1000 - mono_mw) / mono_mw
            rec[f"{method}_mono_confident"] = bool(main.get("confident", False))
    return rec


def main(reps: int) -> None:
    OUT.mkdir(exist_ok=True)
    col = synthetic.Column()
    rng = np.random.default_rng(2026)
    rows = []
    t0 = time.time()
    seed = 1000
    for nname, noise in NOISE.items():
        cal = calibrate(col, noise, seed=seed)
        seed += 1
        for sname, sigma in SIGMA.items():
            for r in range(reps):
                rec = one_run(rng, col, cal, noise, sigma, seed)
                seed += 1
                rec.update({"block": "globular", "noise": nname, "noise_sd": noise, "width": sname,
                            "sigma_ml": sigma, "rep": r})
                rows.append(rec)
    # shape-factor block: protein looks larger than it is (elongated / disordered)
    cal = calibrate(col, NOISE["low"], seed=seed)
    for shape in (1.4, 1.8):
        for r in range(reps):
            rec = one_run(rng, col, cal, NOISE["low"], SIGMA["typical"], seed, shape_error=shape)
            seed += 1
            rec.update({"block": f"shape x{shape}", "noise": "low", "noise_sd": NOISE["low"],
                        "width": "typical", "sigma_ml": SIGMA["typical"], "rep": r})
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark_runs.csv", index=False)

    def summ(g):
        out = {"n_runs": len(g), "mean_rs": g["resolution_rs"].mean()}
        for m in ("drop", "fit"):
            out[f"{m}_calls_ok_pct"] = 100 * g[f"{m}_calls_ok"].mean()
            out[f"{m}_monomer_mae"] = g[f"{m}_monomer_err"].abs().mean()
            out[f"{m}_aggregate_mae"] = g[f"{m}_aggregate_err"].abs().mean()
            out[f"{m}_aggregate_maxae"] = g[f"{m}_aggregate_err"].abs().max()
        out["mono_apex_mae_ml"] = g["drop_mono_apex_err_ml"].abs().mean()
        out["mono_mw_mae_pct"] = g["drop_mono_mw_err_pct"].abs().mean()
        out["mono_mw_max_err_pct"] = g["drop_mono_mw_err_pct"].abs().max()
        out["mono_flagged_unconfident_pct"] = 100 * (~g["drop_mono_confident"].astype(bool)).mean()
        return pd.Series(out)

    by = df.groupby(["block", "noise", "width"], sort=False).apply(summ, include_groups=False).reset_index()
    glob = df[df.block == "globular"]
    overall = summ(glob)
    resolved = summ(glob[(glob.width != "broad") & (glob.noise != "high")])
    by.to_csv(OUT / "benchmark_summary.csv", index=False)
    lines = ["# Benchmark summary (synthetic data, known ground truth)", "",
             f"Runs: {len(df)} ({len(glob)} globular + {len(df) - len(glob)} shape-factor). "
             f"Runtime {time.time() - t0:.0f} s. Generated by `benchmarks/benchmark.py --reps {reps}`.", "",
             "Errors are absolute errors in percentage points of total UV280 area (MAE = mean, max = worst run).",
             "`calls_ok` = all three peaks found and called void/aggregate, dimer, monomer.", "",
             by.round(3).to_markdown(index=False) if _has_tabulate() else by.round(3).to_string(index=False), "",
             "## Globular runs pooled", "", overall.round(3).to_string(), "",
             "## Globular runs with Rs >= 0.92 and noise <= 0.5 mAU (narrow/typical, low/medium)", "",
             resolved.round(3).to_string()]
    (OUT / "benchmark_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=25)
    main(ap.parse_args().reps)
