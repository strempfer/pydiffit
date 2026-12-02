"""Simultaneous (global) fit of a series of scans with shared parameters.

Every scan has its own copy of the model parameters, named ``s<j>_<name>``; a shared
parameter is one ``g_<name>`` that all copies follow (``expr``).  Constraint
expressions of the model are renamed per scan.  The residuals of all scans are
fitted together; a parameter of one scan only affects that scan's residuals, which
is passed to the solver as the Jacobian sparsity (fast for long series).
"""

import fnmatch
import re

import lmfit
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import issparse, lil_matrix
from types import SimpleNamespace


def expand_shared(patterns, names):
    """Parameter names matched by `patterns` (wildcards, e.g. 'p*_hwhm'; 'bg' for
    all background terms).  A wildcard that matches nothing is skipped (e.g.
    'p*_shape' with Gaussians only); an exact name that does not exist raises
    ValueError, as does a list that matches nothing at all."""
    out = []
    pats = [p.strip() for p in patterns if p.strip()]
    for pat in pats:
        wild = pat == "bg" or any(ch in pat for ch in "*?[")
        pat = "bg*" if pat == "bg" else pat
        hit = [n for n in names if fnmatch.fnmatchcase(n, pat)]
        if not hit and not wild:
            raise ValueError(f"There is no parameter {pat!r} in this model. Parameters: "
                             f"{', '.join(names)}")
        out += [n for n in hit if n not in out]
    if pats and not out:
        raise ValueError(f"None of {', '.join(pats)} is a parameter of this model. "
                         f"Parameters: {', '.join(names)}")
    return out


def _prefix(expr, pre):
    """Rename the parameters in a constraint expression: p1_center -> s0_p1_center."""
    return re.sub(r"\b(p\d+_\w+|bg\d)\b", lambda m: pre + m.group(1), expr)


def build_params(starts, shared):
    """One Parameters for all scans from the per-scan start `starts` (list of lmfit
    Parameters with the same names); names in `shared` get one common g_<name>."""
    p = lmfit.Parameters()
    names = list(starts[0])
    for name in shared:
        ref = starts[0][name]
        vals = [s[name].value for s in starts if np.isfinite(s[name].value)]
        p.add(f"g_{name}", value=float(np.mean(vals)) if vals else ref.value,
              min=ref.min, max=ref.max, vary=ref.vary and not ref.expr)
    for j, s in enumerate(starts):
        pre = f"s{j}_"
        for name in names:
            par = s[name]
            if name in shared:
                p.add(pre + name, expr=f"g_{name}")
            else:
                p.add(pre + name, value=par.value, min=par.min, max=par.max,
                      vary=par.vary and not par.expr)
        for name in names:
            if name not in shared and s[name].expr:
                p[pre + name].set(expr=_prefix(s[name].expr, pre))
    return p


def split_params(params, j, template):
    """Parameters of scan j (names as in `template`), with values and errors of the
    global fit, for FitModel.evaluate / integrals."""
    out = lmfit.Parameters()
    pre = f"s{j}_"
    for name, t in template.items():
        g = params[pre + name]
        out.add(name, value=g.value, min=t.min, max=t.max, vary=t.vary and not t.expr)
        out[name].stderr = g.stderr
    for name, t in template.items():  # height-width correlation for the integral error
        g = params[pre + name]
        if g.correl:
            out[name].correl = {k[len(pre):]: v for k, v in g.correl.items()
                                if k.startswith(pre)}
    return out


def _result(params, free, sol, ndata):
    """lmfit-like result: values, errors (covariance scaled by the reduced chi2, as
    lmfit) and correlations of all parameters; expression parameters (shared, or
    constrained) get theirs through the gradient of the expression."""
    jac = sol.jac.toarray() if issparse(sol.jac) else np.asarray(sol.jac)
    chisqr = float(np.sum(sol.fun ** 2))
    nfree = len(free)
    redchi = chisqr / max(ndata - nfree, 1)
    names = list(params)
    cov = None
    try:
        cov = np.linalg.inv(jac.T @ jac) * redchi
    except np.linalg.LinAlgError:
        pass
    if cov is not None and np.all(np.isfinite(cov)):
        # gradient of every parameter with respect to the free ones
        grad = np.zeros((len(names), nfree))
        base = np.array([params[n].value for n in names])
        for col, name in enumerate(free):
            v = params[name].value
            dv = 1e-6 * max(abs(v), 1e-6)
            params[name].value = v + dv
            params.update_constraints()
            grad[:, col] = (np.array([params[n].value for n in names]) - base) / dv
            params[name].value = v
        params.update_constraints()
        full = grad @ cov @ grad.T
        err = np.sqrt(np.clip(np.diag(full), 0, None))
        for a, name in enumerate(names):
            par = params[name]
            par.stderr = float(err[a]) if err[a] > 0 else None
            if par.stderr:
                par.correl = {names[b]: float(full[a, b] / (err[a] * err[b]))
                              for b in range(len(names)) if b != a and err[b] > 0}
    return SimpleNamespace(params=params, success=bool(sol.success), message=sol.message,
                           nfev=sol.nfev, chisqr=chisqr, redchi=redchi, nvarys=nfree,
                           ndata=ndata, errorbars=cov is not None)


def fit(model, datasets, params, template, method="leastsq", max_nfev=None):
    """Fit all scans together.  datasets: list of (x, y, err, counts) of the points
    to fit (fit range, exclusions applied); counts only for method 'poisson'.
    Returns (lmfit result, per-scan [(chi2, npoints)])."""
    data = []
    for x, y, e, counts in datasets:
        x, y = np.asarray(x, float), np.asarray(y, float)
        e = np.where(np.asarray(e, float) > 0, e, 1.0)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
        c = np.asarray(counts, float)[ok] if method == "poisson" and counts is not None else None
        data.append((x[ok], y[ok], e[ok], c))

    def block(j, p):
        x, y, e, c = data[j]
        mod = model.evaluate(split_params(p, j, template), x)
        if method == "poisson" and c is not None:
            scale = np.where(c > 0, y / np.where(c > 0, c, 1), 1.0)
            if np.any(c > 0):
                scale[c <= 0] = np.median(scale[c > 0])
            mu = np.clip(mod / scale, 1e-12, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(c > 0, c * np.log(c / mu), 0.0)
            return np.sign(c - mu) * np.sqrt(np.clip(2 * (mu - c + t), 0, None))
        return (y - mod) / e

    def resid(p):
        return np.concatenate([block(j, p) for j in range(len(data))])

    # Jacobian sparsity: rows of scan j depend on its own free parameters and the shared
    free = [n for n, par in params.items() if par.vary and not par.expr]
    sizes = [len(d[0]) for d in data]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    sparsity = lil_matrix((int(starts[-1]), len(free)), dtype=int)
    for col, name in enumerate(free):
        m = re.match(r"s(\d+)_", name)
        if m:
            j = int(m.group(1))
            sparsity[starts[j]:starts[j + 1], col] = 1
        else:
            sparsity[:, col] = 1
    params = params.copy()

    def put(v):
        for name, val in zip(free, v):
            params[name].value = float(val)
        params.update_constraints()

    def f(v):
        put(v)
        return resid(params)

    x0 = np.array([params[n].value for n in free], float)
    lo = np.array([params[n].min for n in free], float)
    hi = np.array([params[n].max for n in free], float)
    x0 = np.clip(x0, lo, hi)
    sol = least_squares(f, x0, bounds=(lo, hi), jac_sparsity=sparsity, x_scale="jac",
                        max_nfev=int(max_nfev) if max_nfev else None)
    put(sol.x)
    res = _result(params, free, sol, int(starts[-1]))
    stats = []
    for j in range(len(data)):
        r = block(j, params)
        stats.append((float(np.sum(r * r)), len(r)))
    return res, stats
