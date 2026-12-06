import numpy as np
import pytest
from scipy.integrate import trapezoid

from secchrom import baseline as bl
from secchrom.peaks import emg, find_peaks, fit_peaks

X = np.round(np.arange(0, 26.0001, 0.01), 6)


def gauss(x, area, mu, sigma):
    return area / (sigma * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def test_emg_area_and_apex():
    y = emg(X, 10.0, 12.0, 0.3, 0.2)
    assert trapezoid(y, X) == pytest.approx(10.0, rel=1e-4)
    assert X[np.argmax(y)] == pytest.approx(12.0, abs=0.011)


def test_als_recovers_drift_under_peaks():
    drift = 0.5 + 0.08 * X - 0.002 * X ** 2
    y = drift + gauss(X, 30, 12, 0.3) + gauss(X, 10, 16, 0.4)
    b = bl.als_baseline(X, y)
    assert np.max(np.abs(b - drift)) < 0.15  # mAU, vs peak heights of 10-40 mAU


def test_als_is_not_biased_low_on_noise():
    rng = np.random.default_rng(1)
    y = 2.0 + rng.normal(0, 1.0, X.size)
    b = bl.als_baseline(X, y)
    assert abs(np.mean(b) - 2.0) < 0.1  # plain ALS would sit ~2 SD low


def test_linear_baseline_and_noise_sd():
    rng = np.random.default_rng(0)
    y = 1 + 0.1 * X + gauss(X, 20, 13, 0.3) + rng.normal(0, 0.2, X.size)
    corr, b = bl.correct(X, y, "linear", anchors=[(2, 8), (20, 25)])
    np.testing.assert_allclose(b, 1 + 0.1 * X, atol=0.05)
    assert bl.noise_sd(y) == pytest.approx(0.2, rel=0.1)
    with pytest.raises(ValueError):
        bl.correct(X, y, "spline")


def test_single_peak_area_apex_width():
    y = gauss(X, 25.0, 14.0, 0.3)
    (p,) = find_peaks(X, y)
    assert p.apex_ml == pytest.approx(14.0, abs=0.006)
    assert p.area == pytest.approx(25.0, rel=0.01)
    assert p.fwhm_ml == pytest.approx(2.3548 * 0.3, rel=0.02)
    assert not p.shoulder


def test_resolved_peaks_and_window():
    y = gauss(X, 10, 10, 0.25) + gauss(X, 30, 15, 0.3)
    ps = find_peaks(X, y)
    assert [round(p.apex_ml, 2) for p in ps] == [10.0, 15.0]
    assert [p.area for p in ps] == pytest.approx([10, 30], rel=0.01)
    assert sum(p.area_pct for p in ps) == pytest.approx(100)
    ps = find_peaks(X, y, window=(12, 20))
    assert len(ps) == 1 and ps[0].apex_ml == pytest.approx(15, abs=0.01)


def test_shoulder_detected_and_fit_splits_it():
    # Rs = 1.1 / (4 * 0.35) = 0.79: the dimer is a shoulder, not a local maximum
    y = gauss(X, 8, 13.9, 0.35) + gauss(X, 40, 15.0, 0.35)
    ps = find_peaks(X, y)
    assert len(ps) == 2
    assert ps[0].shoulder and not ps[1].shoulder
    fitted = fit_peaks(X, y, ps)
    assert [p.area for p in fitted] == pytest.approx([8, 40], rel=0.03)
    assert fitted[0].apex_ml == pytest.approx(13.9, abs=0.02)


def test_no_false_shoulder_on_tailing_peak():
    rng = np.random.default_rng(2)
    for tau in (0.05, 0.2, 0.4):
        y = emg(X, 40, 15.0, 0.3, tau) + rng.normal(0, 0.1, X.size)
        ps = find_peaks(X, y)
        assert len(ps) == 1, tau


def test_fit_recovers_overlapping_emg_areas():
    y = emg(X, 12, 13.8, 0.3, 0.12) + emg(X, 60, 15.0, 0.3, 0.12)
    drop = find_peaks(X, y)
    fit = fit_peaks(X, y, drop)
    assert [p.area for p in fit] == pytest.approx([12, 60], rel=0.01)
    # drop line under-counts the smaller, earlier peak
    assert drop[0].area < fit[0].area


def test_flat_input_gives_no_peaks():
    assert find_peaks(X, np.zeros_like(X)) == []
    assert find_peaks(X[:3], X[:3]) == []
    assert fit_peaks(X, X, []) == []


def test_fit_misfit_flags_non_emg_peaks():
    rng = np.random.default_rng(4)
    noise = rng.normal(0, 1.0, X.size)
    good = emg(X, 12, 13.8, 0.3, 0.12) + emg(X, 60, 15.0, 0.3, 0.12) + noise
    fit = fit_peaks(X, good, find_peaks(X, good))
    assert max(p.fit_misfit_pct for p in fit) < 1.0  # noise alone is not misfit
    # a broad, flat-topped (polydisperse) main peak is not one EMG species
    bad = gauss(X, 12, 13.3, 0.3) + sum(gauss(X, 12, c, 0.3) for c in np.linspace(14.3, 15.9, 5))
    fit = fit_peaks(X, bad, find_peaks(X, bad))
    assert max(p.fit_misfit_pct for p in fit) > 2.0


def test_dense_sampling_baseline():
    # ÄKTA exports log UV every ~0.001 mL; the ALS solve must stay well conditioned
    x = np.arange(0, 26, 0.0008)
    drift = 0.3 + 0.02 * x
    y = drift + gauss(x, 30, 12, 0.3)
    b = bl.als_baseline(x, y)
    assert np.max(np.abs(b - drift)) < 0.1
