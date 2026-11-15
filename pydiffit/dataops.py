"""Data manipulation, as offered by diffit's GD dialogue (AS, AP, MU, XA, AV, TA)."""

import numpy as np

from .models import eval_expression

COMBINE_OPS = ("none", "add (sum)", "average", "subtract", "multiply", "divide", "append")


def transform(x, y, e, xexpr="x", yexpr="y"):
    """Pocket calculator: new x = f(x, y), new y = g(x, y); errors propagated
    numerically through g.  Covers XA (zero shift / factor) and MU."""
    xexpr = (xexpr or "x").strip()
    yexpr = (yexpr or "y").strip()
    ny = np.asarray(eval_expression(yexpr, x=x, y=y), float) + 0 * y
    if yexpr != "y":
        dy = np.where(e > 0, e, 1.0) * 1e-3
        dg = (np.asarray(eval_expression(yexpr, x=x, y=y + dy), float) - ny) / dy
        e = np.abs(dg) * e
    nx = np.asarray(eval_expression(xexpr, x=x, y=y), float) + 0 * x
    order = np.argsort(nx, kind="stable")
    return nx[order], ny[order], e[order]


def average(x, y, e, npoints):
    """diffit AV: average adjacent points down to ``npoints`` points; first and
    last interval have half width and sit at the x extremes."""
    n = int(npoints)
    if n < 2 or n >= len(x):
        return x, y, e
    centers = np.linspace(x.min(), x.max(), n)
    step = centers[1] - centers[0]
    nx, ny, ne = [], [], []
    for c in centers:
        sel = (x >= c - step / 2) & (x < c + step / 2)
        if c == centers[-1]:
            sel |= x == c
        if sel.any():
            nx.append(c)
            ny.append(y[sel].mean())
            ne.append(np.sqrt((e[sel] ** 2).sum()) / sel.sum())
    return np.array(nx), np.array(ny), np.array(ne)


def interp_err(x, xp, yp, ep):
    """Linear interpolation of yp onto x with its error propagated:
    y = (1-t) y1 + t y2  ->  e = sqrt((1-t)^2 e1^2 + t^2 e2^2).  Outside xp the
    end values are used, as np.interp does."""
    y = np.interp(x, xp, yp)
    if len(xp) < 2:
        return y, np.full(len(x), float(ep[0]))
    k = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    dx = xp[k + 1] - xp[k]
    t = np.clip(np.where(dx > 0, (x - xp[k]) / np.where(dx > 0, dx, 1), 0), 0, 1)
    return y, np.hypot((1 - t) * ep[k], t * ep[k + 1])


def combine(a, b, op):
    """Combine data sets a=(x,y,e) and b=(x,y,e).  b is interpolated onto
    a's x values when the points differ."""
    xa, ya, ea = a
    xb, yb, eb = b
    if op == "append":
        x = np.concatenate([xa, xb])
        order = np.argsort(x, kind="stable")
        return x[order], np.concatenate([ya, yb])[order], np.concatenate([ea, eb])[order]
    if len(xa) != len(xb) or not np.allclose(xa, xb, rtol=0, atol=1e-9 * (np.ptp(xa) + 1)):
        order = np.argsort(xb, kind="stable")
        yb, eb = interp_err(xa, xb[order], yb[order], eb[order])
    if op == "add (sum)":
        return xa, ya + yb, np.hypot(ea, eb)
    if op == "average":
        return xa, (ya + yb) / 2, np.hypot(ea, eb) / 2
    if op == "subtract":
        return xa, ya - yb, np.hypot(ea, eb)
    if op == "multiply":
        return xa, ya * yb, np.hypot(ea * yb, ya * eb)
    if op == "divide":  # points where b is 0 give inf/nan
        with np.errstate(divide="ignore", invalid="ignore"):
            return xa, ya / yb, np.hypot(ea / yb, ya * eb / yb ** 2)
    return a


def average_scans(sets):
    """Point-by-point average of several data sets (x, y, e) on the x grid of
    the first one, restricted to the x range all sets cover; the others are
    interpolated where their points differ (errors propagated through the
    interpolation).  Errors: sqrt(sum e^2) / N."""
    srt = []
    for sx, sy, se in sets:
        sx, sy, se = (np.asarray(v, float) for v in (sx, sy, se))
        if len(sx):
            order = np.argsort(sx, kind="stable")
            srt.append((sx[order], sy[order], se[order]))
    if not srt:
        raise ValueError("no data to average")
    lo = max(s[0][0] for s in srt)
    hi = min(s[0][-1] for s in srt)
    x0 = srt[0][0]
    keep = (x0 >= lo) & (x0 <= hi)
    if keep.sum() < 2:
        raise ValueError("the marked scans do not overlap in x")
    x = x0[keep]
    tol = 1e-9 * (np.ptp(x) + 1)
    ys, es = [], []
    for sx, sy, se in srt:
        if len(sx) == len(x0) and np.allclose(sx[keep], x, rtol=0, atol=tol):
            ys.append(sy[keep])
            es.append(se[keep])
        else:
            iy, ie = interp_err(x, sx, sy, se)
            ys.append(iy)
            es.append(ie)
    return x, np.mean(ys, axis=0), np.sqrt(np.sum(np.square(es), axis=0)) / len(srt)
