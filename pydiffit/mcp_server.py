"""MCP server: pydiffit's reading and fitting as tools for an LLM client.

Headless, no Qt.  The tool functions are plain Python (tested directly); the
``mcp`` package is only needed to serve them:

    pip install mcp
    claude mcp add pydiffit -- python -m pydiffit.mcp_server

With --gui it serves instead the tools of the open pydiffit window (as in its
Ask Claude panel), so that Claude in a terminal works live in the window:

    claude mcp add pydiffit-gui -- python -m pydiffit.mcp_server --gui
"""

import os

import numpy as np

from .batch import match_peaks
from .common import scan_number
from .dataops import COMBINE_OPS, combine
from .dichro import pattern, pol_key
from .estimate import find_peak_guesses
from .models import PEAK_TYPES, SHAPE_PARAMS, FitModel
from .readers import get_xy, read_file, read_folder, temperature_columns

_cache = {}  # path -> (mtime, scans)


def _scans(path):
    path = os.path.abspath(os.path.expanduser(path))
    mtime = os.path.getmtime(path)
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    scans = read_folder(path) if os.path.isdir(path) else read_file(path)
    _cache[path] = (mtime, scans)
    return scans


def _find(path, scan):
    """Scan by number (SPEC #S / trailing digits of the entry name) or by name."""
    scans = _scans(path)
    for i, s in enumerate(scans):
        if str(scan) == s.name or (str(scan).isdigit() and scan_number(s, i) == int(scan)):
            return s
    raise ValueError(f"scan {scan!r} not found in {path}")


def _num(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _xy(s, x=None, y=None, monitor=None, xmin=None, xmax=None, polarization="xmcd"):
    xc, yc = x or s.default_x, y or s.default_y
    mc = s.default_mon if monitor is None else (monitor or None)
    xs, ys, es = get_xy(s, xc, yc, mc, pol=polarization)
    m = np.ones(len(xs), bool)
    if xmin is not None:
        m &= xs >= xmin
    if xmax is not None:
        m &= xs <= xmax
    return xs[m], ys[m], es[m], (xc, yc, mc)


# ---------------------------------------------------------------- tools
def list_scans(path):
    """List the scans of a data file (SPEC, ASCII, HDF5/NeXus, FIO) or scan folder.
    dichro: the helicities of each point ('+--+', '+-') of a dichro scan, else ''."""
    out = []
    for i, s in enumerate(_scans(path)):
        meta = getattr(s, "meta", {}) or {}
        temps = {}
        for c in temperature_columns(s):
            v = np.asarray(s.columns[c], float)
            if v.size and np.any(np.isfinite(v)):
                temps[c] = _num(np.nanmean(v))
        out.append({"number": scan_number(s, i), "name": s.name,
                    "title": str(meta.get("title", "")), "npts": len(next(iter(s.columns.values()), [])),
                    "x": s.default_x, "y": s.default_y, "monitor": s.default_mon,
                    "dichro": pattern(s), "columns": s.labels(), "temperatures": temps})
    return out


def get_scan_data(path, scan, x=None, y=None, monitor=None, xmin=None, xmax=None,
                  polarization="xmcd"):
    """x, y, error arrays of one scan, monitor-normalized (monitor="" for none).
    A dichro scan (both helicities at each point, e.g. + - - +) gives one point
    per group of rows, each row divided by its monitor first: polarization
    "xmcd" (P - M, + where the phase retarder's positioner is high), "xas"
    ((P + M)/2), "asym", "plus", "minus", or "all" (off: every row, the plain
    scan).  Other scans ignore it; the reply's polarization is then ""."""
    s = _find(path, scan)
    xs, ys, es, (xc, yc, mc) = _xy(s, x, y, monitor, xmin, xmax, polarization)
    return {"x_column": xc, "y_column": yc, "monitor": mc,
            "polarization": pattern(s) and pol_key(polarization),
            "x": xs.tolist(), "y": ys.tolist(), "err": es.tolist()}


def peak_types():
    """The peak shapes fit_peaks accepts."""
    return {k: v[0] for k, v in PEAK_TYPES.items() if k not in ("uf", "kiessig")}


def _fit(xs, ys, es, kind, npeaks, bg_order, method):
    if len(xs) < 4:
        raise ValueError("fewer than 4 points in the range")
    (b0, slope), guesses = find_peak_guesses(xs, ys, npeaks, err=es)
    model = FitModel(peaks=[kind] * min(len(guesses), 10), bg_order=bg_order, xl=xs[0])
    p = model.make_params()
    p["bg0"].value = b0
    if bg_order >= 1:
        p["bg1"].value = slope
    for k, (h, c, w) in enumerate(guesses[:10], start=1):
        p[f"p{k}_height"].value = h
        p[f"p{k}_center"].value = c
        p[f"p{k}_hwhm"].value = w
    res = model.fit(p, xs, ys, es, method=method)
    peaks = []
    for k, (integ, integ_err) in enumerate(model.integrals(res.params), start=1):
        d = {"type": model.peaks[k - 1]}
        for s in ("height", "center", "hwhm") + (("shape",) if model.peaks[k - 1] in SHAPE_PARAMS else ()):
            par = res.params[f"p{k}_{s}"]
            d[s], d[s + "_err"] = _num(par.value), _num(par.stderr) if par.stderr else None
        d["integral"], d["integral_err"] = _num(integ), _num(integ_err)
        peaks.append(d)
    bg = [_num(res.params[f"bg{i}"].value) for i in range(bg_order + 1)]
    return {"ok": bool(res.success), "redchi": _num(res.redchi), "npts": len(xs),
            "background": bg, "background_x0": _num(xs[0]), "peaks": peaks}


def fit_peaks(path, scan, peak_type="gauss", npeaks=0, xmin=None, xmax=None, x=None, y=None,
              monitor=None, bg_order=1, method="leastsq", polarization="xmcd"):
    """Fit peaks to one scan with automatic starting values.

    npeaks=0 lets the peak finder decide.  bg_order: 0 constant, 1 linear,
    2 quadratic, polynomial in (x - background_x0).  method: "leastsq" or "poisson".
    polarization: dichro scans only, as get_scan_data ("all": every row).
    """
    if peak_type not in PEAK_TYPES or peak_type in ("uf", "kiessig"):
        raise ValueError(f"unknown peak_type {peak_type!r}; see peak_types")
    xs, ys, es, cols = _xy(_find(path, scan), x, y, monitor, xmin, xmax, polarization)
    out = _fit(xs, ys, es, peak_type, int(npeaks), int(bg_order), method)
    out["x_column"], out["y_column"], out["monitor"] = cols
    return out


def batch_fit(path, scans=None, peak_type="gauss", npeaks=0, xmin=None, xmax=None, x=None,
              y=None, monitor=None, bg_order=1, method="leastsq", temperature=None,
              polarization="xmcd"):
    """Fit many scans the same way; peaks are matched across scans into tracks
    (p1 = leftmost track ...).  scans: list of numbers/names, default all.
    temperature: column whose mean is reported per scan (default: first found).
    polarization: dichro scans only, as get_scan_data ("all": every row)."""
    all_scans = _scans(path)
    if scans is None:
        chosen = list(enumerate(all_scans))
    else:
        chosen = [(all_scans.index(_find(path, s)), _find(path, s)) for s in scans]
    rows = []
    for i, s in chosen:
        row = {"scan": scan_number(s, i), "name": s.name}
        tcol = temperature or next(iter(temperature_columns(s)), None)
        if tcol and tcol in s.columns:
            row["temperature"] = _num(np.nanmean(np.asarray(s.columns[tcol], float)))
        try:
            xs, ys, es, _ = _xy(s, x, y, monitor, xmin, xmax, polarization)
            r = _fit(xs, ys, es, peak_type, int(npeaks), int(bg_order), method)
        except Exception as exc:
            row.update(ok=False, error=str(exc), peaks="")
            rows.append(row)
            continue
        row.update(ok=r["ok"], redchi=r["redchi"], peaks=" ".join(p["type"] for p in r["peaks"]))
        for k, p in enumerate(r["peaks"], start=1):
            for key, val in p.items():
                if key != "type":
                    row[f"p{k}_{key}"] = val
        if int(npeaks):  # fixed number: at most that many tracks (as the GUI batch)
            row["_max_peaks"] = int(npeaks)
        rows.append(row)
    new_rows, track_types, _ = match_peaks(rows)
    new_rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in new_rows]
    return {"track_types": track_types, "rows": new_rows}


def combine_scans(path, scan_a, scan_b, op, x=None, y=None, monitor=None, fit=False,
                  peak_type="gauss", npeaks=0, xmin=None, xmax=None, polarization="xmcd"):
    """Combine two scans (b interpolated onto a's x): op is one of
    add (sum), average, subtract, multiply, divide, append.  With fit=True the
    result is fitted like fit_peaks, otherwise the data are returned.
    polarization: dichro scans only, as get_scan_data ("all": every row)."""
    if op not in COMBINE_OPS or op == "none":
        raise ValueError(f"op must be one of {COMBINE_OPS[1:]}")
    a = _xy(_find(path, scan_a), x, y, monitor, polarization=polarization)[:3]
    b = _xy(_find(path, scan_b), x, y, monitor, polarization=polarization)[:3]
    xs, ys, es = combine(a, b, op)
    m = np.isfinite(ys) & np.isfinite(es)
    if xmin is not None:
        m &= xs >= xmin
    if xmax is not None:
        m &= xs <= xmax
    xs, ys, es = xs[m], ys[m], es[m]
    if fit:
        return _fit(xs, ys, es, peak_type, int(npeaks), 1, "leastsq")
    return {"x": xs.tolist(), "y": ys.tolist(), "err": es.tolist()}


TOOLS = (list_scans, get_scan_data, peak_types, fit_peaks, batch_fit, combine_scans)


def main():
    import sys

    if "--gui" in sys.argv[1:]:
        from .agent import gui_bridge_main

        return gui_bridge_main()
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP as MCPServer  # mcp 1.x
        except ImportError:
            raise SystemExit("The MCP server needs the 'mcp' package: pip install mcp")
    server = MCPServer("pydiffit")
    for func in TOOLS:
        server.tool()(func)
    server.run()


if __name__ == "__main__":
    main()
