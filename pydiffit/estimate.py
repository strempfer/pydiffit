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


def edge_guess(x, y, center=None, rise=1.1456):
    """Start values for a knife-edge step (models.edge): (left level, step height,
    center, hwhm).  Levels from the outer fifth of the points on each side; center
    where the step crosses half height (or ``center``); hwhm from the 25 %–75 %
    rise, which is `rise` w (1.1456 for the error function, 2 for the arctan), but
    at least half the point spacing so that the fit can still change it."""
    order = np.argsort(x)
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
    n = len(x)
    k = max(2, n // 5)
    lo, hi = float(np.median(y[:k])), float(np.median(y[-k:]))
    h = hi - lo
    dx = float(np.median(np.diff(x))) if n > 1 else 1.0
    if h == 0 or n < 3:
        return lo, h, float(np.mean(x)) if center is None else center, 0.05 * np.ptp(x) or dx
    f = (y - lo) / h  # 0 left of the edge, 1 right of it
    steep = int(np.argmax(np.abs(np.diff(f))))

    def crossing(level):
        idx = np.nonzero((f[:-1] - level) * (f[1:] - level) <= 0)[0]
        if not len(idx):
            return None
        i = idx[np.argmin(np.abs(idx - steep))]  # the crossing at the steep part
        if f[i + 1] == f[i]:
            return float(x[i])
        return float(x[i] + (level - f[i]) * (x[i + 1] - x[i]) / (f[i + 1] - f[i]))

    c = crossing(0.5) if center is None else center
    if c is None:
        c = float(x[steep] + x[steep + 1]) / 2
    x25, x75 = crossing(0.25), crossing(0.75)
    w = abs(x75 - x25) / rise if x25 is not None and x75 is not None else 2 * dx
    return lo, h, c, max(w, 0.5 * abs(dx))


def _crossings(x, f, level, near):
    """x where f crosses level, the crossing closest to index `near`, or None."""
    idx = np.nonzero((f[:-1] - level) * (f[1:] - level) <= 0)[0]
    if not len(idx):
        return None
    i = idx[np.argmin(np.abs(idx - near))]
    if f[i + 1] == f[i]:
        return float(x[i])
    return float(x[i] + (level - f[i]) * (x[i + 1] - x[i]) / (f[i + 1] - f[i]))


def edge_guesses(x, y, nedges=0, err=None, rise=1.1456):
    """Start values for a sum of knife edges (models.edge), e.g. a slit, a wire or
    a gap scanned through the beam: (left level, [(height, center, hwhm), ...]).

    Runs of points that keep rising or falling are edges when their total change
    exceeds 10 % of the data span and 3 error bars; small runs in between (noise)
    are bridged.  nedges = 0: all such edges, else the nedges largest.  Height is
    the signed step, center the half-height crossing, hwhm from the 25 %-75 % rise
    (`rise` w: 1.1456 for the error function, 2 for the arctan), at least half the
    point spacing."""
    order = np.argsort(x)
    x, y = np.asarray(x, float)[order], np.asarray(y, float)[order]
    n = len(x)
    dx = float(np.median(np.diff(x))) if n > 1 else 1.0
    lo = float(np.median(y[: max(1, min(3, n))]))
    if n < 3 or np.ptp(y) == 0:
        return lo, []
    noise = 3 * np.sqrt(2) * (float(np.median(np.asarray(err, float)[order]))
                             if err is not None else 0.0)
    thresh = max(0.1 * np.ptp(y), noise)
    dy = np.diff(y)
    # runs of equal sign: [start, end] in dy indices, total change
    runs, s = [], 0
    for i in range(1, n):
        if i == n - 1 or np.sign(dy[i]) != np.sign(dy[s]):
            runs.append([s, i - 1, float(dy[s:i].sum())])
            s = i
    # significant runs; merge neighbours of the same sign with only noise between
    big = []
    for r in runs:
        if abs(r[2]) < thresh:
            continue
        if big and np.sign(big[-1][2]) == np.sign(r[2]) and \
                all(abs(q[2]) < thresh for q in runs if big[-1][1] < q[0] < r[0]):
            between = float(dy[big[-1][1] + 1:r[0]].sum())
            big[-1] = [big[-1][0], r[1], big[-1][2] + between + r[2]]
        else:
            big.append(list(r))
    if nedges > 0:
        big = sorted(sorted(big, key=lambda r: -abs(r[2]))[:nedges], key=lambda r: r[0])
    if big:  # level left of the first edge
        lo = float(np.median(y[: max(1, min(n // 5, big[0][0] + 1))]))
    out = []
    for a, b, h in big:
        seg_x, seg_y = x[a:b + 2], y[a:b + 2]  # the points from before to after the edge
        f = (seg_y - seg_y[0]) / h
        steep = int(np.argmax(np.abs(np.diff(seg_y))))
        c = _crossings(seg_x, f, 0.5, steep)
        c = float(seg_x[steep] + seg_x[steep + 1]) / 2 if c is None else c
        x25, x75 = _crossings(seg_x, f, 0.25, steep), _crossings(seg_x, f, 0.75, steep)
        w = abs(x75 - x25) / rise if x25 is not None and x75 is not None else dx
        out.append((h, c, max(w, 0.5 * abs(dx))))
    # nedges larger than the edges found: split the largest edge into components
    while 0 < len(out) < nedges:
        k = max(range(len(out)), key=lambda i: abs(out[i][0]))
        out[k:k + 1] = split_edge(x, y, *out[k], dx=dx)
    return lo, out


def split_edge(x, y, h, c, w, dx=None):
    """Split one edge (height h, center c, hwhm w) into a narrow and a broad
    component by fitting two Gaussians to the derivative around the edge (the
    derivative of an error-function edge is a Gaussian with the same hwhm).
    Heights from the Gaussian areas.  If that fit fails or is degenerate: two
    edges at c with half the height each, hwhm w/2 and 2w."""
    from scipy.optimize import curve_fit
    dx = abs(dx) if dx else w / 10
    fallback = [(h / 2, c, max(w / 2, 0.5 * dx)), (h / 2, c, 2 * w)]
    near = np.abs(x - c) < 8 * w
    xs, ys = x[near], y[near]
    if len(xs) < 8:
        return fallback
    xm, d = (xs[1:] + xs[:-1]) / 2, np.diff(ys) / np.diff(xs)
    a = h / (w * np.sqrt(np.pi / np.log(2)))  # Gaussian peak height for area h

    def two(x, a1, c1, w1, a2, c2, w2):
        return _gauss(x, a1, c1, w1) + _gauss(x, a2, c2, w2)

    lo, hi = (min(0, 4 * a), -1.5 * w, 0.2 * dx), (max(0, 4 * a), 1.5 * w, 10 * w)
    try:
        p, _ = curve_fit(lambda x, a1, s1, w1, a2, s2, w2: two(x, a1, c + s1, w1, a2, c + s2, w2),
                         xm, d, p0=[1.2 * a, 0, w / 2, 0.4 * a, 0, 2 * w],
                         bounds=(lo[:3] * 2, hi[:3] * 2), maxfev=5000)
    except (RuntimeError, ValueError):
        return fallback
    area = [p[0] * p[2], p[3] * p[5]]
    tot = sum(area)
    if tot == 0 or min(abs(v / tot) for v in area) < 0.05 or \
            max(p[2], p[5]) < 1.3 * min(p[2], p[5]):
        return fallback  # one component carries everything, or both the same
    comps = [(float(h * area[0] / tot), float(c + p[1]), float(p[2])),
             (float(h * area[1] / tot), float(c + p[4]), float(p[5]))]
    return sorted(comps, key=lambda q: q[2])  # narrow first


def power_guess(x, y, below=True, center=None, err=None):
    """Start values (height, c, exponent) for a power law h*(c - x)^w below c
    (below=True, models.power_below) or h*(x - c)^w above c (models.power_law).

    For the right c, log y is linear in log|x - c|: try c on a grid (or use
    ``center``), fit that line through the positive points on the power-law side,
    weighted with the errors, and keep the best c.  Slope = exponent, intercept =
    log h.  Returns None if there are fewer than 3 usable points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w8 = 1 / np.maximum(np.asarray(err, float) / np.maximum(np.abs(y), 1e-300), 1e-3) \
        if err is not None else np.ones_like(y)
    span = np.ptp(x) or 1.0
    xs = np.sort(x)
    dx = float(np.median(np.diff(xs))) if len(xs) > 1 else span / 10
    if center is not None:
        cands = [float(center)]
    elif below:  # c beyond the last strong point, possibly beyond the data
        cands = np.linspace(xs[len(xs) // 2], xs[-1] + 0.5 * span, 400)
    else:
        cands = np.linspace(xs[0] - 0.5 * span, xs[len(xs) // 2], 400)
    best = None
    for c in cands:
        u = (c - x) if below else (x - c)
        ok = (u > 0.05 * dx) & (y > 0) & np.isfinite(y)
        if ok.sum() < 3:
            continue
        lu, ly, ww = np.log(u[ok]), np.log(y[ok]), w8[ok] ** 2
        A = np.vstack([np.ones(ok.sum()), lu]).T * np.sqrt(ww)[:, None]
        coef, *_ = np.linalg.lstsq(A, ly * np.sqrt(ww), rcond=None)
        sse = float(np.sum(ww * (ly - coef[0] - coef[1] * lu) ** 2)) / ok.sum()
        if best is None or sse < best[0]:
            best = (sse, float(np.exp(coef[0])), float(c), float(coef[1]))
    return None if best is None else best[1:]


def kiessig_guess(q, y, qc=0.0, err=None):
    """Start values (height, thickness, roughness, contrast) of models.kiessig for
    reflectivity y(q) above the critical edge, or None.

    Envelope: log(y q^4) is linear in q^2 (slope -roughness^2).  Thickness: the
    strongest fringe frequency of log(y q^4) against q' = sqrt(q^2 - qc^2), a slow
    quadratic trend fitted along (a fine periodogram from one fringe in the range
    up to a fringe every 4 points).
    The sign of the contrast is taken from the fringe phase; a short least-squares
    refinement of all four from both signs keeps the better one."""
    import lmfit

    from .models import kiessig

    q, y = np.asarray(q, float), np.asarray(y, float)
    e = np.asarray(err, float) if err is not None else np.sqrt(np.maximum(np.abs(y), 1.0))
    e = np.where(np.isfinite(e) & (e > 0), e, np.nan)
    ok = np.isfinite(q) & (q > qc) & np.isfinite(y) & (y > 0) & np.isfinite(e)
    if ok.sum() < 8:
        return None
    q, y, e = q[ok], y[ok], e[ok]
    o = np.argsort(q)
    q, y, e = q[o], y[o], e[o]
    qp = np.sqrt(q**2 - qc**2)
    # envelope: weighted line through log(y (q/0.1)^4) against q^2
    z = np.log(y * (q / 0.1) ** 4)
    wz = np.clip(y / e, 0, None)
    a, b = np.polyfit(q**2, z, 1, w=wz)
    rough = float(np.sqrt(max(-a, 0.0)))
    height = float(np.exp(b))
    # periodogram of log(y q^4): the envelope is a slow trend there, fitted along;
    # equal weights for the points well above the noise
    good = y / e > 3
    if good.sum() < 8:
        good = np.ones_like(y, bool)
    qg, rg = qp[good], z[good]
    span = qg[-1] - qg[0]
    if span <= 0:
        return None
    dq = np.median(np.diff(qg))
    d_lo, d_hi = 2 * np.pi / span, 2 * np.pi / (4 * max(dq, 1e-12))
    ds = np.arange(d_lo, d_hi, 0.2 / span)
    u = (qg - qg.mean()) / span
    trend = np.vstack([np.ones_like(u), u, u**2])  # 3 x N
    best = (np.inf, d_lo, 0.0, 0.0)
    for i in range(0, len(ds), 200):
        ph = np.outer(ds[i:i + 200], qg)
        basis = np.concatenate([np.broadcast_to(trend, (len(ph),) + trend.shape),
                                np.cos(ph)[:, None], np.sin(ph)[:, None]], axis=1)
        ata = basis @ basis.transpose(0, 2, 1)
        atb = basis @ rg
        try:
            coef = np.linalg.solve(ata, atb[..., None])[..., 0]
        except np.linalg.LinAlgError:
            continue
        sse = np.sum((rg[None, :] - np.einsum("dk,dkn->dn", coef, basis)) ** 2, axis=1)
        j = int(np.argmin(sse))
        if sse[j] < best[0]:
            best = (float(sse[j]), float(ds[i + j]), float(coef[j, 3]), float(coef[j, 4]))
    _, d0, bc0, bs0 = best
    amp = np.hypot(bc0, bs0)
    sign = 1.0 if bc0 >= 0 else -1.0
    m0 = float(np.clip(amp, 0.05, 0.95))

    def resid(p):
        return (y - kiessig(q, p["h"].value, p["d"].value, p["w"].value, p["m"].value, qc)) / e

    fits = []
    dd = np.pi / span  # half the periodogram resolution
    for sg in (sign, -sign):
        p = lmfit.Parameters()
        p.add("h", height, min=0)
        p.add("d", d0, min=max(d0 - dd, 0.5 * d0), max=d0 + dd, vary=False)
        p.add("w", rough, min=0)
        p.add("m", sg * m0, min=0 if sg > 0 else -1, max=1 if sg > 0 else 0)
        try:  # envelope and contrast at the periodogram thickness, then all four
            res = lmfit.minimize(resid, p, method="leastsq", nan_policy="omit", max_nfev=200)
            res.params["d"].set(vary=True)
            res = lmfit.minimize(resid, res.params, method="leastsq", nan_policy="omit",
                                 max_nfev=400)
            fits.append((res.chisqr, res.params))
        except Exception:
            continue
    if not fits:
        return height, d0, rough, sign * m0
    _, p = min(fits, key=lambda f: f[0])
    return tuple(float(p[k].value) for k in ("h", "d", "w", "m"))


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
