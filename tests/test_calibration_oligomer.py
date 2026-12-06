import numpy as np
import pytest

from secchrom import call_oligomer, fit_calibration, kav
from secchrom.calibration import Calibration, match_standards
from secchrom.synthetic import STANDARDS, Column


def test_kav():
    assert kav(8.8, 8.8, 24.0) == 0
    assert kav(24.0, 8.8, 24.0) == 1
    with pytest.raises(ValueError):
        kav(10, 24, 8)


def test_fit_recovers_known_line_exactly():
    col = Column()
    mw = np.array([m for _, m in STANDARDS])
    ve = np.array([col.ve(m) for m in mw])
    cal = fit_calibration(ve, mw, col.v0, col.vt, names=[n for n, _ in STANDARDS])
    assert cal.slope == pytest.approx(col.slope, rel=1e-9)
    assert cal.intercept == pytest.approx(col.intercept, rel=1e-9)
    assert cal.r2 == pytest.approx(1.0)
    np.testing.assert_allclose(cal.mw(ve), mw, rtol=1e-9)
    np.testing.assert_allclose(cal.ve(mw), ve, rtol=1e-9)
    assert cal.range_mw == (1350.0, 670000.0)
    assert all(abs(s["error_pct"]) < 1e-6 for s in cal.standards)


def test_json_roundtrip(tmp_path):
    cal = fit_calibration([11, 14, 17], [3e5, 6e4, 1.2e4], 8.8, 24.0)
    cal.to_json(tmp_path / "c.json")
    back = Calibration.from_json(tmp_path / "c.json")
    assert back.mw(15.0) == pytest.approx(cal.mw(15.0))
    assert back.standards == cal.standards


def test_fit_needs_two_points():
    with pytest.raises(ValueError):
        fit_calibration([10], [1e5], 8.8, 24)


def test_match_standards_by_order():
    pairs = match_standards([16.9, 10.6, 13.1], [44_000, 670_000, 158_000])
    assert pairs == [(10.6, 670_000), (13.1, 158_000), (16.9, 44_000)]
    with pytest.raises(ValueError):
        match_standards([1, 2], [1e5])


@pytest.mark.parametrize("mw,label,n,confident", [
    (52_000, "monomer", 1, True),
    (101_000, "dimer", 2, True),
    (160_000, "trimer", 3, True),
    (215_000, "tetramer", 4, True),
    (20_000, "fragment/LMW", None, False),
    (900_000, "HMW aggregate", None, False),
])
def test_oligomer_calls(mw, label, n, confident):
    c = call_oligomer(mw, 52_000)
    assert (c.label, c.n, c.confident) == (label, n, confident)


def test_in_between_ratio_is_not_confident():
    c = call_oligomer(75_000, 52_000)  # ratio 1.44
    assert c.n == 1 and c.label == "monomer" and not c.confident


def test_void_peak_is_aggregate_regardless_of_mw():
    c = call_oligomer(2e6, 52_000, ve=8.9, v0=8.8)
    assert c.label == "void/aggregate" and c.n is None
    with pytest.raises(ValueError):
        call_oligomer(1e5, 0)
