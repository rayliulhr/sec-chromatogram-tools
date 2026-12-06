import json

import numpy as np
import pytest

from secchrom import analyze, fit_calibration
from secchrom.cli import main
from secchrom.synthetic import STANDARDS, Column, sample_run

MONO = 52_000.0


@pytest.fixture(scope="module")
def cal():
    col = Column()
    mw = [m for _, m in STANDARDS]
    return fit_calibration([col.ve(m) for m in mw], mw, col.v0, col.vt)


@pytest.fixture(scope="module")
def run():
    return sample_run(MONO, monomer=60, dimer=12, aggregate=5, seed=7)


def test_calls_and_purity_against_truth(cal, run):
    chrom, truth = run
    for method, tol in (("drop", 2.0), ("fit", 0.5)):
        res = analyze(chrom, calibration=cal, monomer_mw=MONO, integration=method)
        t = res.table
        assert list(t["call"]) == ["void/aggregate", "dimer", "monomer"]
        assert t["confident"].iloc[1:].all()
        np.testing.assert_allclose(t["apex_ml"], truth.apex_ml, atol=0.03)
        np.testing.assert_allclose(t["area_pct"], list(truth.area_pct.values()), atol=tol)
        s = res.summary
        assert s["monomer_pct"] == pytest.approx(truth.area_pct["monomer"], abs=tol)
        assert s["aggregate_pct"] == pytest.approx(100 - truth.area_pct["monomer"], abs=tol)
        assert s["main_call"] == "monomer" and s["lmw_pct"] == 0
        assert list(t["class"]) == ["HMW", "HMW", "main"]
        assert np.isnan(t["mw_app_kda"].iloc[0])  # void peak: no MW reported
        assert t["mw_app_kda"].iloc[2] == pytest.approx(52.0, rel=0.02)


def test_a260_ratio_fractions_and_mass(cal, run):
    chrom, _ = run
    res = analyze(chrom, calibration=cal, monomer_mw=MONO, ext_coeff=1.2, pathlength_cm=0.2)
    t = res.table
    assert t["a260_a280"].iloc[0] == pytest.approx(0.9, abs=0.05)   # simulated nucleic-acid-rich aggregate
    assert t["a260_a280"].iloc[2] == pytest.approx(0.57, abs=0.03)
    assert "B5" in t["fractions"].iloc[2].split(",")
    np.testing.assert_allclose(t["mass_mg"], t["area_mau_ml"] / 1000 / (1.2 * 0.2))


def test_without_calibration(run):
    res = analyze(run[0])
    assert res.summary["n_peaks"] == 3 and "mw_app_kda" not in res.table
    with pytest.raises(ValueError):
        analyze(run[0], integration="magic")


def test_cli_end_to_end(tmp_path, capsys):
    d = tmp_path / "demo"
    assert main(["simulate", str(d)]) == 0
    assert main(["info", str(d / "synthetic_sample_run.csv")]) == 0
    assert "uv280" in capsys.readouterr().out
    cal = tmp_path / "cal.json"
    assert main(["calibrate", str(d / "synthetic_standards_run.csv"), "--standards", str(d / "standards.csv"),
                 "--v0", "8.8", "--vt", "24.0", "--out", str(cal), "--plot", str(tmp_path / "cal.png")]) == 0
    assert json.loads(cal.read_text())["r2"] > 0.999
    out = tmp_path / "res"
    assert main(["analyze", str(d / "synthetic_sample_run.csv"), "--calibration", str(cal),
                 "--monomer-mw", "52000", "--integration", "fit", "--out", str(out)]) == 0
    summary = json.loads((out / "synthetic_sample_run_summary.json").read_text())
    truth = json.loads((d / "synthetic_truth.json").read_text())
    assert summary["monomer_pct"] == pytest.approx(truth["sample_area_pct"]["monomer"], abs=1.0)
    assert (out / "synthetic_sample_run_chromatogram.png").stat().st_size > 10_000
    assert (out / "synthetic_sample_run_peaks.csv").exists()


def test_cli_linear_baseline(tmp_path):
    d = tmp_path / "demo"
    main(["simulate", str(d)])
    out = tmp_path / "lin"
    run = str(d / "synthetic_sample_run.csv")
    assert main(["analyze", run, "--window", "7", "24", "--baseline", "linear", "--anchors", "3", "7.5",
                 "--anchors", "22", "26", "--no-plot", "--out", str(out)]) == 0
    s = json.loads((out / "synthetic_sample_run_summary.json").read_text())
    assert s["n_peaks"] == 3 and s["baseline"] == "linear"
    assert main(["analyze", run, "--baseline", "linear", "--no-plot", "--out", str(out)]) == 2
