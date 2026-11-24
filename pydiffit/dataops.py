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


def mu_from_fluorescence(E, IF, eIF, E1, E2, mu1, mu2, muF, g=1.0, self_absorption=True):
    """Absorption coefficient mu(E) from a fluorescence scan IF(E) through an edge
    (Th. Brückel et al., Eur. Phys. J. B 19, 475 (2001), Appendix A).

    mu(E) = mu1 f(E) + muX(E) with f = (E1/E)^3; mu1 = mu(E1) below and mu2 = mu(E2)
    above the edge are tabulated, muF = mu at the fluorescence energy, g = sin(alpha)/
    sin(beta) of the fluorescence geometry.  IF = (C1 f + C2 muX)/(mu1 f + muX + muF g)
    (A.7); C1, C2 follow from IF at E1 and E2.  Returns mu and its error, from eIF
    and the errors of C1, C2 (summed linearly).

    self_absorption=False: thin or dilute sample, IF = A f + B muX without the
    denominator (A, B from IF at E1 and E2; muF and g are not used)."""
    E, IF, eIF = (np.asarray(v, float) for v in (E, IF, eIF))
    tol = 1e-5 * (abs(E).max() + np.ptp(E))  # rounded end points, e.g. from a dialog
    if not (E.min() - tol <= E1 <= E.max() + tol and E.min() - tol <= E2 <= E.max() + tol):
        raise ValueError("E1 and E2 must lie inside the scan")
    E1, E2 = (float(np.clip(v, E.min(), E.max())) for v in (E1, E2))
    i1, i2 = np.interp(E1, E, IF), np.interp(E2, E, IF)
    f2 = (E1 / E2) ** 3
    mux2 = mu2 - mu1 * f2
    if mux2 <= 0:
        raise ValueError("mu(E2) must be larger than mu(E1) (E1/E2)^3 (edge jump)")
    f = (E1 / E) ** 3
    e1, e2 = np.interp(E1, E, eIF), np.interp(E2, E, eIF)
    if not self_absorption:
        b = (i2 - i1 * f2) / mux2
        if b <= 0:
            raise ValueError("the fluorescence must rise from E1 to E2 (edge step)")
        m = mu1 * f + (IF - i1 * f) / b
        # dmu/dIF, dmu/dI1 (through A and B) and dmu/dI2 (through B), summed linearly
        mux = (IF - i1 * f) / b
        err = (eIF + np.abs(f - mux * f2 / mux2) * e1 + np.abs(mux / mux2) * e2) / b
        return m, err
    c1 = i1 * (mu1 + muF * g)
    c2 = (i2 * (mu2 + muF * g) - c1 * f2) / mux2
    k = int(np.argmax(IF))
    if IF[k] >= c2:  # IF -> C2 for muX -> infinity: no solution above it
        raise ValueError(
            f"the fluorescence reaches {IF[k]:.4g} at E = {E[k]:.6g}, above the saturation "
            f"limit C2 = {c2:.4g} of A.7, so mu(E) would diverge and turn negative. Choose "
            "E1 and E2 further from the edge, where mu is smooth and tabulated (E2 not in "
            "the dip after the white line), or check formula, density and sin(alpha)/sin(beta). "
            "A thin or dilute sample without self-absorption needs the thin sample option.")
    d = mu1 * f + muF * g
    with np.errstate(divide="ignore", invalid="ignore"):
        m = mu1 * f + (c1 * f - IF * d) / (IF - c2)
        # errors as in the abscor macro (hp 1998): IF, then C1 and C2 from IF(E1), IF(E2)
        dc1 = abs(mu1 + muF * g) * e1
        dc2 = abs((mu2 + muF * g) / mux2) * e2 + abs(f2 * (mu1 + muF * g) / mux2) * e1
        err = (np.abs(d * (c2 - IF) + IF * d - c1 * f) / (c2 - IF) ** 2 * eIF
               + np.abs(f / (c2 - IF)) * dc1
               + np.abs((IF * d - c1 * f) / (c2 - IF) ** 2) * dc2)
    return m, err


def tabulated_mu(formula, density, energies_ev):
    """mu in 1/cm of a material at the given energies (eV), from xraydb."""
    try:
        import xraydb
    except ImportError:
        raise ValueError("tabulated mu needs the xraydb package (pip install xraydb)")
    return np.atleast_1d(xraydb.material_mu(formula, np.asarray(energies_ev, float), density))
