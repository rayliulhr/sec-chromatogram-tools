"""Baseline estimation for UV traces."""
from __future__ import annotations

import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve


def als_baseline(x: np.ndarray, y: np.ndarray, smooth_ml: float = 4.0, p: float = 0.005,
                 n_iter: int = 15, pre_smooth_ml: float = 0.5,
                 grid_ml: float = 0.01) -> np.ndarray:
    """Asymmetric least squares baseline (Eilers & Boelens, 2005).

    ``smooth_ml`` sets the stiffness in volume units: features much narrower than
    this (peaks) are ignored, slower drift is followed. It is converted to the
    penalty ``lam = (smooth_ml / dx) ** 4`` for the median point spacing ``dx``.
    ``p`` is the weight given to points above the baseline. The fit is done on a
    Savitzky-Golay-smoothed copy (``pre_smooth_ml``) and then shifted by the median
    residual of the points lying on the baseline, which removes the downward bias
    that plain ALS shows on noisy data.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = y.size
    if n < 4:
        return np.full_like(y, np.median(y))
    dx = float(np.median(np.diff(x)))
    # Plain ALS on a noisy trace hugs the lower noise envelope (biased ~2 SD low).
    # Fit it to a lightly smoothed trace, then re-centre on the baseline points.
    win = int(round(pre_smooth_ml / dx)) | 1
    ys = signal.savgol_filter(y, win, 2) if 5 <= win < n else y
    # Dense exports (ÄKTA logs UV every ~0.001 mL) make the penalty ~1e14 and the
    # solve ill-conditioned; fit on a grid of at least ``grid_ml`` and interpolate.
    if dx < grid_ml and x[-1] - x[0] > 10 * grid_ml:
        xc = np.arange(x[0], x[-1] + grid_ml / 2, grid_ml)
        yc = np.interp(xc, x, ys)
        dxc = grid_ml
    else:
        xc, yc, dxc = x, ys, dx
    m = xc.size
    lam = (smooth_ml / dxc) ** 4
    D = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m))
    P = lam * (D.T @ D)
    w = np.ones(m)
    zc = yc
    for _ in range(n_iter):
        W = sparse.diags(w)
        zc = spsolve((W + P).tocsc(), w * yc)
        w_new = np.where(yc > zc, p, 1.0 - p)
        if np.array_equal(w_new, w):
            break
        w = w_new
    z = np.interp(x, xc, np.asarray(zc))
    sd = noise_sd(y)
    flat = np.abs(ys - z) < 3 * max(sd, 1e-12)
    if flat.sum() > 20:
        z = z + float(np.median((y - z)[flat]))
    return z


def linear_baseline(x: np.ndarray, y: np.ndarray, anchors: list[tuple[float, float]]) -> np.ndarray:
    """Straight line fitted by least squares to the points inside the anchor windows.

    ``anchors`` are (start, end) volume ranges known to be free of protein, e.g.
    just before the void volume and just after the total volume.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.zeros(x.size, bool)
    for lo, hi in anchors:
        mask |= (x >= lo) & (x <= hi)
    if mask.sum() < 2:
        raise ValueError("anchor windows contain fewer than two points")
    slope, intercept = np.polyfit(x[mask], y[mask], 1)
    return slope * x + intercept


def correct(x: np.ndarray, y: np.ndarray, method: str = "als", **kw) -> tuple[np.ndarray, np.ndarray]:
    """Return (corrected signal, baseline). ``method`` is ``als``, ``linear`` or ``none``."""
    if method == "als":
        b = als_baseline(x, y, **kw)
    elif method == "linear":
        b = linear_baseline(x, y, **kw)
    elif method == "none":
        b = np.zeros_like(np.asarray(y, float))
    else:
        raise ValueError(f"unknown baseline method {method!r}")
    return np.asarray(y, float) - b, b


def noise_sd(y: np.ndarray) -> float:
    """Robust white-noise estimate from first differences (MAD / 0.6745 / sqrt 2)."""
    d = np.diff(np.asarray(y, float))
    return float(np.median(np.abs(d - np.median(d))) / 0.6745 / np.sqrt(2))
