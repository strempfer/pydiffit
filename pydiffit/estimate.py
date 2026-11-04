"""Automatic starting values (replacement for diffit's ES command)."""

import numpy as np
from scipy.signal import find_peaks, peak_widths


def estimate_background(x, y, frac=0.1):
    """Straight line through the median of the outer ``frac`` of points."""
    n = max(2, int(len(x) * frac))
    xl, yl = np.median(x[:n]), np.median(y[:n])
    xr, yr = np.median(x[-n:]), np.median(y[-n:])
    slope = (yr - yl) / (xr - xl) if xr != xl else 0.0
    return yl - slope * xl, slope  # intercept, slope (absolute x)


def _gauss(x, h, c, w):
    return h * np.exp(-np.log(2) * (x - c) ** 2 / w**2)


def find_peak_guesses(x, y, npeaks=0, min_prominence=0.01, err=None):
    """Return background (b0 at x[0], slope) and a list of (height, center, hwhm).

    npeaks = 0: the routine decides.  A peak counts when its prominence exceeds
    5 error bars and ``min_prominence`` (1%) of the data span, so weak peaks
    next to strong ones are found while noise wiggles are not.
    npeaks > 0: the npeaks most prominent peaks are returned.  A peak is accepted
    when its prominence exceeds 3 error bars (``err``, default sqrt(|y|)), so weak
    peaks next to strong ones are found too.  If there are still fewer than
    npeaks, further peaks are placed at the largest maxima of the residual
    after subtracting the peaks found so far.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if err is None:
        err = np.sqrt(np.clip(np.abs(y), 1.0, None))
    err = np.asarray(err, float)
    a, slope = estimate_background(x, y)
    bg = a + slope * x
    yy = y - bg
    span = np.ptp(yy) or 1.0
    dxmin = np.min(np.abs(np.diff(x))) if len(x) > 1 else 1e-3
    ii = np.arange(len(x))

    def smooth(v):
        return np.convolve(v, np.ones(3) / 3, mode="same") if len(v) > 7 else v

    def guesses_from(v, idx):
        widths, _, left, right = peak_widths(v, idx, rel_height=0.5)
        out = []
        for k, i in enumerate(idx):
            fw = np.interp(right[k], ii, x) - np.interp(left[k], ii, x)
            out.append((float(yy[i] if v is yy_s else v[i]), float(x[i]),
                        float(max(abs(fw) / 2, dxmin))))
        return out

    yy_s = smooth(yy)
    if npeaks > 0:
        idx, props = find_peaks(yy_s, prominence=0)
        prom = props["prominences"]
        ok = prom > 3 * err[idx] / np.sqrt(3)  # noise of the 3-point average
        idx, prom = idx[ok], prom[ok]
    else:
        idx, props = find_peaks(yy_s, prominence=min_prominence * span)
        prom = props["prominences"]
        ok = prom > 5 * err[idx] / np.sqrt(3)
        idx, prom = idx[ok], prom[ok]
    if len(idx) == 0:
        idx = np.array([int(np.argmax(yy_s))])
        prom = np.array([span])
    order = np.argsort(prom)[::-1]
    if npeaks > 0:
        order = order[:npeaks]
    idx = np.sort(idx[order])
    peaks = guesses_from(yy_s, idx)

    # not enough peaks: look in the residual
    while npeaks > 0 and len(peaks) < npeaks:
        model = sum((_gauss(x, h, c, w) for h, c, w in peaks), np.zeros_like(x))
        res = smooth(yy - model)
        i = int(np.argmax(res / err))
        if res[i] <= 0:
            break
        w = peak_widths(res, [i], rel_height=0.5)
        fw = np.interp(w[3][0], ii, x) - np.interp(w[2][0], ii, x)
        peaks.append((float(res[i]), float(x[i]), float(max(abs(fw) / 2, dxmin))))
    peaks.sort(key=lambda p: p[1])
    return (float(a + slope * x[0]), float(slope)), peaks
