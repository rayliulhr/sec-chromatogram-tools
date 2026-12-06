"""Peak detection and integration on a baseline-corrected UV trace."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import optimize, signal, stats
from scipy.integrate import trapezoid

from .baseline import noise_sd


@dataclass
class Peak:
    apex_ml: float
    height: float
    start_ml: float
    end_ml: float
    area: float           # signal x mL (mAU*mL for UV)
    fwhm_ml: float = np.nan
    area_pct: float = np.nan
    shoulder: bool = False  # found from curvature, not a local maximum
    fit_misfit_pct: float = np.nan  # EMG fit only: noise-corrected RMS residual / cluster max x 100

    def as_dict(self) -> dict:
        return asdict(self)


def _savgol(x: np.ndarray, y: np.ndarray, window_ml: float, deriv: int = 0) -> np.ndarray:
    dx = float(np.median(np.diff(x)))
    w = int(round(window_ml / dx)) | 1
    w = min(w, y.size if y.size % 2 else y.size - 1)
    if w < 5:
        return y.copy() if deriv == 0 else np.gradient(y, dx, edge_order=1) if deriv == 1 else \
            np.gradient(np.gradient(y, dx), dx)
    return signal.savgol_filter(y, w, 3 if deriv else 2, deriv=deriv, delta=dx)


def _sg_gain(x: np.ndarray, window_ml: float) -> float:
    """White-noise SD reduction of the order-2 Savitzky-Golay smoother used here."""
    dx = float(np.median(np.diff(x)))
    w = int(round(window_ml / dx)) | 1
    if w < 5:
        return 1.0
    return float(np.sqrt(np.sum(signal.savgol_coeffs(w, 2) ** 2)))


def _fwhm(x: np.ndarray, ys: np.ndarray, i_apex: int, i0: int, i1: int) -> float:
    half = ys[i_apex] / 2
    left = np.nan
    for i in range(i_apex, i0, -1):
        if ys[i - 1] < half <= ys[i]:
            left = np.interp(half, [ys[i - 1], ys[i]], [x[i - 1], x[i]])
            break
    right = np.nan
    for i in range(i_apex, i1):
        if ys[i + 1] < half <= ys[i]:
            right = np.interp(half, [ys[i + 1], ys[i]], [x[i + 1], x[i]])
            break
    return float(right - left)


def _shoulders(xs, ys, d2, apexes, *, min_sep_pts, min_height, rel_curv, noise_d2) -> list[int]:
    """Indices of curvature minima (d2 < 0) that are not near a true apex."""
    neg = -d2
    thr = max(4 * noise_d2, rel_curv * float(neg.max()))
    cand, _ = signal.find_peaks(neg, height=thr, distance=min_sep_pts)
    out = []
    for c in cand:
        if ys[c] < min_height:
            continue
        if apexes.size and np.min(np.abs(apexes - c)) < min_sep_pts:
            continue
        out.append(int(c))
    return out


def find_peaks(x: np.ndarray, y: np.ndarray, *, window: tuple[float, float] | None = None,
               min_prominence: float = 0.02, min_separation_ml: float = 0.5,
               smooth_ml: float = 0.15, edge_threshold: float = 0.005,
               shoulders: bool = True, shoulder_curvature: float = 0.015) -> list[Peak]:
    """Detect and integrate peaks with drop-line boundaries.

    Parameters
    ----------
    x, y : volume (mL) and baseline-corrected signal.
    window : only peaks with apex inside (lo, hi) are kept; integration is clipped to it.
    min_prominence : minimum prominence (and shoulder height) as a fraction of the
        largest signal in the window.
    min_separation_ml : minimum spacing between apexes / shoulders.
    smooth_ml : Savitzky-Golay window for detection and boundaries; areas are
        integrated on the unsmoothed signal.
    edge_threshold : an isolated peak edge ends where the smoothed signal falls below
        ``max(noise, edge_threshold * height)``, where noise is that of the smoothed
        trace. Apexes and shoulders must exceed 4 x that noise (detection limit).
    shoulders : also report shoulders, i.e. minima of the second derivative that are
        not local maxima of the signal (an unresolved species on the flank of a peak).
        They must exceed ``shoulder_curvature`` x the strongest curvature in the window.
        A drop line is placed at the curvature maximum between a shoulder and its
        neighbour.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    lo, hi = window if window is not None else (x[0], x[-1])
    idx = np.flatnonzero((x >= lo) & (x <= hi))
    if idx.size < 5:
        return []
    xs, yr = x[idx], y[idx]
    ys = _savgol(xs, yr, smooth_ml)
    ymax = float(np.max(ys))
    if ymax <= 0:
        return []
    dx = float(np.median(np.diff(xs)))
    # noise of the smoothed trace = raw noise x Savitzky-Golay noise gain
    noise = noise_sd(yr) * _sg_gain(xs, smooth_ml)
    sep = max(1, int(min_separation_ml / dx))
    apexes, _ = signal.find_peaks(ys, prominence=max(min_prominence * ymax, 4 * noise),
                                  distance=sep, height=4 * noise)
    sh: list[int] = []
    d2 = None
    if apexes.size:
        # curvature window ~ FWHM of the tallest peak: wide enough to beat the noise,
        # narrow enough to keep a shoulder one peak-width away
        top = int(apexes[np.argmax(ys[apexes])])
        fw = _fwhm(xs, ys, top, 0, ys.size - 1)
        d2_win = float(np.clip(fw if np.isfinite(fw) else 0.6, 0.4, 2.0))
    else:
        d2_win = 0.6
    d2 = _savgol(xs, yr, d2_win, deriv=2)
    # curvature noise = raw white noise x gain of the second-derivative filter
    w2 = min(int(round(d2_win / dx)) | 1, yr.size if yr.size % 2 else yr.size - 1)
    noise_d2 = noise_sd(yr) * float(np.sqrt(np.sum(signal.savgol_coeffs(w2, 3, deriv=2, delta=dx) ** 2))) \
        if w2 >= 5 else np.inf
    if shoulders:
        sh = _shoulders(xs, ys, d2, apexes, min_sep_pts=sep,
                        min_height=max(4 * noise, min_prominence * ymax), rel_curv=shoulder_curvature,
                        noise_d2=noise_d2)
    items = sorted([(int(a), False) for a in apexes] + [(s, True) for s in sh])
    if not items:
        return []

    # boundaries between neighbours: valley for two maxima, curvature max otherwise
    cuts = []
    for (a, sa), (b, sb) in zip(items[:-1], items[1:]):
        if not sa and not sb:
            cuts.append(a + int(np.argmin(ys[a:b + 1])))
        else:
            cuts.append(a + int(np.argmax(d2[a:b + 1])))
    peaks: list[Peak] = []
    for k, (a, is_sh) in enumerate(items):
        h = ys[a]
        thr = max(noise, edge_threshold * h)
        left_lim = cuts[k - 1] if k > 0 else 0
        right_lim = cuts[k] if k < len(cuts) else ys.size - 1
        i0 = a
        while i0 > left_lim and ys[i0] > thr:
            i0 -= 1
        i1 = a
        while i1 < right_lim and ys[i1] > thr:
            i1 += 1
        area = float(trapezoid(yr[i0:i1 + 1], xs[i0:i1 + 1]))
        peaks.append(Peak(apex_ml=float(xs[a]), height=float(h), start_ml=float(xs[i0]),
                          end_ml=float(xs[i1]), area=area,
                          fwhm_ml=np.nan if is_sh else _fwhm(xs, ys, a, i0, i1), shoulder=is_sh))
    _set_pct(peaks)
    return peaks


def _set_pct(peaks: list[Peak]) -> None:
    total = sum(max(p.area, 0.0) for p in peaks)
    for p in peaks:
        p.area_pct = 100.0 * max(p.area, 0.0) / total if total > 0 else np.nan


# --- deconvolution by fitting exponentially modified Gaussians -----------------------

def emg(x: np.ndarray, area: float, apex: float, sigma: float, tau: float) -> np.ndarray:
    """Exponentially modified Gaussian with total ``area`` and its *apex* (mode) at ``apex``.

    ``sigma`` is the Gaussian width and ``tau`` the exponential tail (both mL);
    tau -> 0 gives a Gaussian.
    """
    tau = max(tau, 1e-4)
    K = tau / sigma
    mode_offset = _emg_mode_offset(K) * sigma
    return area * stats.exponnorm.pdf(x, K, loc=apex - mode_offset, scale=sigma)


_MODE_CACHE: dict[float, float] = {}


def _emg_mode_offset(K: float) -> float:
    """Mode of a standard exponnorm(K) (scale 1, loc 0)."""
    key = round(float(K), 4)
    if key not in _MODE_CACHE:
        res = optimize.minimize_scalar(lambda t: -stats.exponnorm.pdf(t, key),
                                       bounds=(-3, 3 + 3 * key), method="bounded",
                                       options={"xatol": 1e-7})
        _MODE_CACHE[key] = float(res.x)
    return _MODE_CACHE[key]


def _clusters(peaks: list[Peak], gap_ml: float = 0.05) -> list[list[int]]:
    """Group peaks whose integration ranges touch (they share a drop line)."""
    groups: list[list[int]] = [[0]]
    for i in range(1, len(peaks)):
        if peaks[i].start_ml - peaks[i - 1].end_ml <= gap_ml:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def fit_peaks(x: np.ndarray, y: np.ndarray, peaks: list[Peak]) -> list[Peak]:
    """Split overlapping peaks by least-squares fitting of one EMG per peak.

    Each cluster of touching peaks is fitted on its own range with a shared tail
    ``tau``; apexes may move by at most 0.3 mL and widths stay within 0.4-2.5x the
    starting estimate. Isolated peaks keep their drop-line area. Returns new Peak
    objects (boundaries from detection, ``area`` from the fit). ``fit_misfit_pct``
    is the RMS residual as % of the cluster maximum: a large value means the peaks
    are not single EMG-shaped species (e.g. a heterogeneous or polydisperse peak)
    and the drop-line areas should be preferred.
    """
    if not peaks:
        return []
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = [Peak(**p.as_dict()) for p in peaks]
    for grp in _clusters(peaks):
        if len(grp) < 2:
            continue
        ps = [peaks[i] for i in grp]
        m = (x >= ps[0].start_ml) & (x <= ps[-1].end_ml)
        xf, yf = x[m], y[m]
        n = len(ps)
        widths = [p.fwhm_ml / 2.355 for p in ps if np.isfinite(p.fwhm_ml) and p.fwhm_ml > 0]
        sig_ref = float(np.median(widths)) if widths else 0.3
        p0, lb, ub = [], [], []
        for p in ps:
            sig0 = p.fwhm_ml / 2.355 if np.isfinite(p.fwhm_ml) and p.fwhm_ml > 0 else sig_ref
            sig0 = min(sig0, 1.5 * sig_ref)
            a0 = max(float(trapezoid(y[(x >= p.start_ml) & (x <= p.end_ml)],
                                     x[(x >= p.start_ml) & (x <= p.end_ml)])), 1e-6)
            p0 += [a0, p.apex_ml, sig0]
            lb += [0.0, p.apex_ml - 0.3, 0.4 * sig0]
            ub += [np.inf, p.apex_ml + 0.3, 2.5 * sig0]
        p0.append(0.1)
        lb.append(1e-3)
        ub.append(1.0)

        def resid(th, xf=xf, yf=yf, n=n):
            model = np.zeros_like(xf)
            for i in range(n):
                model += emg(xf, th[3 * i], th[3 * i + 1], th[3 * i + 2], th[-1])
            return model - yf

        th = optimize.least_squares(resid, p0, bounds=(lb, ub), x_scale="jac").x
        # systematic misfit: RMS residual with the white-noise part removed
        ms = float(np.mean(resid(th) ** 2)) - noise_sd(yf) ** 2
        misfit = float(100 * np.sqrt(max(ms, 0.0)) / max(np.max(yf), 1e-12))
        for j, i in enumerate(grp):
            a, c, s = th[3 * j:3 * j + 3]
            out[i] = Peak(apex_ml=float(c), height=float(emg(np.array([c]), a, c, s, th[-1])[0]),
                          start_ml=peaks[i].start_ml, end_ml=peaks[i].end_ml, area=float(a),
                          fwhm_ml=peaks[i].fwhm_ml, shoulder=peaks[i].shoulder,
                          fit_misfit_pct=misfit)
    _set_pct(out)
    return out
