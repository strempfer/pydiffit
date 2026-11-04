"""Data manipulation, as offered by diffit's GD dialogue (AS, AP, MU, XA, AV, TA)."""

import numpy as np

from .models import eval_expression

COMBINE_OPS = ("none", "add (sum)", "average", "subtract", "append")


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
        yb = np.interp(xa, xb, yb)
        eb = np.interp(xa, xb, eb)
    if op == "add (sum)":
        return xa, ya + yb, np.hypot(ea, eb)
    if op == "average":
        return xa, (ya + yb) / 2, np.hypot(ea, eb) / 2
    if op == "subtract":
        return xa, ya - yb, np.hypot(ea, eb)
    return a
