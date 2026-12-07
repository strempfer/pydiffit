"""pydiffit in Jupyter notebooks (or any Python script), without the window.

    from pydiffit import nb
    nb.scans("data.h5")                          # the scans of a file or folder
    s = nb.load("data.h5", 3)                    # one scan, by number or name
    x, y, e = nb.data(s, xmin=10, xmax=12)       # monitor-normalized, with errors
    f = nb.fit(x, y, e, "gauss")                 # automatic start values, then the fit
    print(f.report()); f.plot()
    nb.batch("data.h5", "1-10", "gauss")         # one row per scan, peaks matched

Same models, start values and fits as the window (models.FitModel, estimate).
"""

import json
import os
import re

import numpy as np

from .batch import match_peaks
from .dataops import average as average_points
from .dataops import average_scans, combine, transform
from .common import scan_number
from .estimate import edge_guesses, find_peak_guesses, kiessig_guess, power_guess
from .mcp_server import _scans
from .models import PEAK_TYPES, SHAPE_PARAMS, STEP_RISE, STEP_TYPES, FitModel
from .models import summation as _summation
from .readers import get_xy, list_scan_files, read_folder_file, temperature_columns

NO_WIDTH = ("power", "powerbelow", "ba", "uf", "harm", "harmc", "kiessig")


class Rows(list):
    """A list of dicts (one per scan) that prints as a short table: the first and
    last rows when there are many.  rows[k], len(rows), loops: as any list."""

    SHOW = 10  # rows printed at each end

    def __repr__(self):
        if not self:
            return "(no rows)"
        keys = []
        for r in self:
            keys += [k for k in r if k not in keys]
        keys = keys[:8]

        def cell(v):
            if isinstance(v, float):
                return f"{v:.6g}"
            v = str(v)
            return v if len(v) <= 40 else v[:37] + "..."

        rows = list(self)
        cut = len(rows) > 2 * self.SHOW + 1
        if cut:
            rows = rows[:self.SHOW] + [None] + rows[-self.SHOW:]
        cells = [[cell(r.get(k, "")) for k in keys] if r else ["..."] + [""] * (len(keys) - 1)
                 for r in rows]
        width = [max([len(k)] + [len(c[j]) for c in cells]) for j, k in enumerate(keys)]
        line = lambda c: "  ".join(t.ljust(w) for t, w in zip(c, width)).rstrip()  # noqa: E731
        out = [line(keys)] + [line(c) for c in cells]
        if cut:
            out.append(f"[{len(self)} rows]")
        return "\n".join(out)


def _table(rows):
    """A pandas DataFrame when pandas is installed, else Rows (a list of dicts)."""
    try:
        import pandas as pd
    except ImportError:
        return Rows(rows)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data
def numbers(path):
    """The scan numbers of a file or folder, sorted.  In a folder from the file
    names alone: nothing is read, so it is quick for thousands of scans."""
    if os.path.isdir(os.path.expanduser(path)):
        index = _folder_index(path)
        if index:
            return sorted(index)
    return sorted(scan_number(s, i) for i, s in enumerate(_scans(path)))


def count(path):
    """How many scans a file or folder holds (a folder: from the file names)."""
    return len(numbers(path))


def scans(path, scans=None, first=None, last=None):
    """The scans of a data file (SPEC, ASCII, HDF5/NeXus, FIO, MDA) or scan folder:
    number, name, title, points, default columns and mean temperatures.

    scans: '740-760', 'start,end,step,...' or a list of numbers; first=n / last=n:
    the first / last n scans (by number).  In a folder only these scans' files are
    read; without any of them every file is read, which takes a while for 1000s."""
    rows = []
    for i, s in _choose(path, scans, first, last):
        meta = getattr(s, "meta", {}) or {}
        row = {"number": scan_number(s, i), "name": s.name,
               "title": str(meta.get("title", "")),
               "npts": len(next(iter(s.columns.values()), [])),
               "x": s.default_x, "y": s.default_y, "monitor": s.default_mon}
        for c in temperature_columns(s):
            v = np.asarray(s.columns[c], float)
            if v.size and np.any(np.isfinite(v)):
                row[c] = float(np.nanmean(v))
        rows.append(row)
    return _table(rows)


_files = {}  # folder -> (mtime, {number: file name})


def _folder_file(path, number):
    """In a scan folder, the file whose name holds `number` (scan_000742_master.hdf,
    name_00742.fio), or None: reading one file instead of the whole folder."""
    path = os.path.abspath(os.path.expanduser(path))
    fn = _folder_index(path).get(int(number))
    return os.path.join(path, fn) if fn else None


def _folder_index(path):
    """{scan number: file name} of a scan folder, from the names (cached)."""
    path = os.path.abspath(os.path.expanduser(path))
    mtime = os.path.getmtime(path)
    hit = _files.get(path)
    if not hit or hit[0] != mtime:
        index = {}
        for fn in list_scan_files(path):
            m = re.search(r"(\d+)(?:_master)?\.[A-Za-z0-9]+$", fn)
            if m:
                index.setdefault(int(m.group(1)), fn)
        hit = _files[path] = (mtime, index)
    return hit[1]


def _load(path, scan):
    """(index or None, Scan) by number or name, see load."""
    if os.path.isdir(os.path.expanduser(path)) and str(scan).strip().isdigit() \
            and _folder_index(path):
        # numbered scan files: that file only, never the whole folder
        f = _folder_file(path, int(scan))
        got = read_folder_file(f) if f else []
        for s in got if isinstance(got, list) else []:  # EMPTY: still being written
            if scan_number(s, 0) == int(scan):
                return None, s
        raise ValueError(f"scan {scan!r} not found in {path}"
                         + (" (no data yet)" if f else ""))
    scans = _scans(path)
    for i, s in enumerate(scans):
        if str(scan) in (s.name, s.name.split()[0] if s.name.split() else "") or \
                (str(scan).strip().isdigit() and scan_number(s, i) == int(scan)):
            return i, s
    raise ValueError(f"scan {scan!r} not found in {path}")


def load(path, scan):
    """One scan (readers.Scan: .columns, .meta, .name) of a file or folder, by number
    (SPEC #S, the digits of a scan file or entry name) or by name ('scan_000742'
    or the full name).  In a folder, a number reads only that scan's file."""
    return _load(path, scan)[1]


OPS = {"+": "add (sum)", "add": "add (sum)", "-": "subtract", "subtract": "subtract",
       "*": "multiply", "multiply": "multiply", "/": "divide", "divide": "divide",
       "avg": "average", "average": "average", "append": "append", "add (sum)": "add (sum)"}


def _xy(scan, x, y, mon, err, mon_norm):
    xc, yc = x or scan.default_x, y or scan.default_y
    mc = scan.default_mon if mon is None else (mon or None)
    if err is None and scan.meta.get("error_column") == f"{yc}_err" and f"{yc}_err" in scan.columns:
        err = f"{yc}_err"  # an ROI column brings its errors (as in the window)
    return get_xy(scan, xc, yc, mc, err or None, mon_norm)


def data(scan, x=None, y=None, mon=None, err=None, xmin=None, xmax=None, mon_norm=1.0,
         average=None, other=None, op="-", xexpr="x", yexpr="y", avg=0):
    """x, y, error of a scan as in the window: sorted in x, y divided by the monitor
    (times mon_norm), Poisson errors unless an error column is given (an ROI column
    brings its own).  Default columns: the scan's; mon="" for no monitor.

    Data operations, in the window's order (Data menu):
      average=[s2, s3, ...]  point-by-point average with these scans (Average marked)
      other=s2, op="-"       combine with another scan: '+', '-', '*', '/', 'avg',
                             'append'; s2 interpolated onto x, errors propagated
                             (e.g. the difference of two helicities)
      xexpr, yexpr           new x and y from x and y, e.g. yexpr="y/1000",
                             xexpr="x - 0.05" (errors carried through)
      avg=n                  average adjacent points down to n points
    then the range xmin..xmax on the final x."""
    xs, ys, es = _xy(scan, x, y, mon, err, mon_norm)
    if average:
        sets = [(xs, ys, es)] + [_xy(o, x, y, mon, err, mon_norm) for o in average]
        xs, ys, es = average_scans(sets)
    if other is not None:
        if op not in OPS:
            raise ValueError(f"op {op!r}: one of " + ", ".join(sorted(set(OPS))))
        xs, ys, es = combine((xs, ys, es), _xy(other, x, y, mon, err, mon_norm), OPS[op])
    if (xexpr or "x").strip() != "x" or (yexpr or "y").strip() != "y":
        xs, ys, es = transform(xs, ys, es, xexpr, yexpr)
    if avg:
        xs, ys, es = average_points(xs, ys, es, avg)
    m = np.ones(len(xs), bool)
    if xmin is not None:
        m &= xs >= xmin
    if xmax is not None:
        m &= xs <= xmax
    return xs[m], ys[m], es[m]


# ------------------------------------------------------------------ PAD and Vortex ROIs
_stacks, _cubes = {}, {}  # detector file -> open ImageStack / SpectraCube (a few kept)


def _cached(cache, path, make, close=None):
    obj = cache.pop(path, None) or make(path)
    cache[path] = obj
    while len(cache) > 4:
        old = cache.pop(next(iter(cache)))
        if close:
            close(old)
    return obj


def _scan_path(scan):
    path = getattr(scan, "path", None)
    if not path:
        raise ValueError(f"{scan.name}: not read from an HDF5 scan file, no detector files")
    return path


def _put_column(scan, name, values, errors, what):
    values = np.asarray(values, float)
    n = len(next(iter(scan.columns.values()), ()))
    if len(values) != n:
        raise ValueError(f"The {what} file has {len(values)} frames but {scan.name.split()[0]} "
                         f"has {n} points, so the ROI sums cannot be used as a column.")
    scan.columns[name] = values
    scan.columns[name + "_err"] = (np.sqrt(np.maximum(values, 1.0)) if errors is None
                                   else np.maximum(np.asarray(errors, float), 1e-12))
    scan.meta["error_column"] = name + "_err"
    return name


def pad_frames(scan):
    """The PAD (Eiger, Lambda) frames of a scan: an images.ImageStack with
    .n_frames, .nx, .ny, .frame(i) (hot pixels zeroed), .beam_center, .default_roi(),
    .roi_sums(cx, cy, w, h).  Read lazily."""
    from .images import ImageStack, image_path_for_scan

    found = image_path_for_scan(_scan_path(scan))
    if not found:
        raise ValueError(f"{scan.name.split()[0]} has no PAD frames")
    return _cached(_stacks, found, ImageStack, lambda st: st.close())


def pad_roi(scan, center=None, width=20):
    """Sum a rectangle of every PAD frame into a column of the scan, as 'use PAD
    ROI': eiger_roi / lamb_roi (+ _err, Poisson).  center (x, y) in pixels:
    default the ROI saved in the file, else the beam centre, else the middle;
    width: one number or (w, h).  Returns the column name; nb.data(s, y=name)."""
    from .images import image_path_for_scan, roi_column

    st = pad_frames(scan)
    cx, cy, w0, h0 = st.default_roi()
    if center is not None:
        cx, cy = (float(v) for v in center)
    w, h = (width, width) if np.isscalar(width) else width
    sums = st.roi_sums(cx, cy, float(w), float(h))
    name = roi_column(image_path_for_scan(_scan_path(scan)), _scan_path(scan))
    scan.meta["roi"] = f"PAD x {cx:.0f} y {cy:.0f} w {float(w):.0f} h {float(h):.0f}"
    return _put_column(scan, name, sums, None, "detector")


def pad_show(scan, i=0, center=None, width=20, log=True, ax=None):
    """Frame i of the PAD with the ROI box (matplotlib).  Returns the axes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    st = pad_frames(scan)
    f = st.frame(i)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    shown = np.log10(np.maximum(f, 0) + 1) if log else f
    measured = shown[f > 0]
    hi = np.percentile(measured, 99.5) if measured.size else 1
    im = ax.imshow(shown, origin="upper", cmap="viridis", vmin=0, vmax=hi)
    plt.colorbar(im, ax=ax, label="log10(counts + 1)" if log else "counts")
    cx, cy, _, _ = st.default_roi()
    if center is not None:
        cx, cy = center
    w, h = (width, width) if np.isscalar(width) else width
    x0, x1, y0, y1 = st.bbox(cx, cy, w, h)
    ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, color="r"))
    ax.set_title(f"{scan.name.split()[0]}  frame {i} of {st.n_frames}")
    return ax


def vortex_spectra(scan):
    """The fluorescence spectra of a scan: a spectra.SpectraCube with .n_frames,
    .n_elements, .n_bins, .spectrum(i) (elements x bins), .summed(), .peak_kev().
    Bin k is at (k + 0.5) * 10 eV."""
    from .spectra import SpectraCube, spectra_path_for_scan

    found = spectra_path_for_scan(_scan_path(scan))
    if not found:
        raise ValueError(f"{scan.name.split()[0]} has no fluorescence spectra")
    return _cached(_cubes, found, SpectraCube)


def _elements(text, n):
    from .core import Core
    return Core.parse_elements(str(text), n)


def vortex_roi(scan, band=None, elements="all", deadtime=True):
    """Counts in an energy band of the chosen elements, each dead-time corrected,
    into a column of the scan, as 'use Vortex ROI': vortex_roi (+ _err).
    band (lo, hi) in keV: default the tallest line +- 0.15 keV; elements 'all',
    '1,3' or '1-4'.  Returns the column name."""
    from .images import roi_column
    from .spectra import DEFAULT_EV_PER_BIN, spectra_path_for_scan

    cube = vortex_spectra(scan)
    if band is None:
        c = cube.peak_kev(DEFAULT_EV_PER_BIN)
        band = (c - 0.15, c + 0.15)
    b0, b1 = cube.bin_range(*band, DEFAULT_EV_PER_BIN)
    sums, errors = cube.roi_sums(b0, b1, _elements(elements, cube.n_elements), deadtime)
    name = roi_column(spectra_path_for_scan(_scan_path(scan)), _scan_path(scan))
    scan.meta["roi"] = f"Vortex {band[0]:.3f}-{band[1]:.3f} keV el {elements}"
    return _put_column(scan, name, sums, errors, "spectra")


def vortex_show(scan, i=None, band=None, elements="all", log=True, ax=None):
    """Spectra against energy, one line per chosen element (frame i, or summed
    over the frames), the band shaded.  Returns the axes."""
    import matplotlib.pyplot as plt

    from .spectra import DEFAULT_EV_PER_BIN

    cube = vortex_spectra(scan)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    data = cube.data().sum(axis=0) if i is None else cube.spectrum(i)
    e = (np.arange(cube.n_bins) + 0.5) * DEFAULT_EV_PER_BIN / 1000
    top = cube.display_top_kev()
    for k in _elements(elements, cube.n_elements):
        ax.plot(e, data[k], lw=0.8, label=f"element {k + 1}")
    if band is not None:
        ax.axvspan(*band, color="orange", alpha=0.3)
    ax.set_xlim(0, top)
    if log:
        ax.set_yscale("log")
    ax.set(xlabel="energy (keV)", ylabel="counts",
           title=f"{scan.name.split()[0]}  " + ("all frames" if i is None else f"frame {i}"))
    ax.legend(fontsize="small")
    return ax


# ------------------------------------------------------------------ fit
def _pm(par):
    e = par.stderr
    txt = f"{par.value:.6g}" + (f"±{e:.2g}" if e is not None and np.isfinite(e) and e > 0 else "")
    return txt + ("=" if par.expr else "" if par.vary else "*")


class Fit:
    """Result of nb.fit: values, errors, report, plot.  `model` and `result` are
    the pydiffit FitModel and the lmfit result, for anything beyond."""

    def __init__(self, model, params, x, y, err, method, result=None):
        self.model, self.params = model, params
        self.x, self.y, self.err = x, y, err
        self.method, self.result = method, result

    # ---- numbers
    @property
    def ok(self):
        return bool(self.result is not None and self.result.success)

    @property
    def redchi(self):
        return float(self.result.redchi) if self.result is not None else np.nan

    @property
    def values(self):
        return {n: p.value for n, p in self.params.items() if self._shown(n)}

    @property
    def errors(self):
        return {n: (p.stderr if p.stderr is not None else np.nan)
                for n, p in self.params.items() if self._shown(n)}

    @property
    def integrals(self):
        """[(integral, error), ...] per peak (NaN where not defined)."""
        return self.model.integrals(self.params)

    def _shown(self, name):
        return not (name.startswith("bg") and int(name[2]) > self.model.bg_order)

    def state(self, columns=None):
        """The model as the window's parameter file holds it (state_dict)."""
        from . import __version__

        m = self.model
        return {"version": __version__, "peaks": list(m.peaks), "bg_order": m.bg_order,
                "hw": m.hw, "uf_expr": m.uf_expr, "udfa": list(m.udfa),
                "xrr": m.xrr.to_dict(), "range": [float(m.xl), float(self.x.max())],
                "excluded": [], "columns": list(columns) if columns else [None] * 4,
                "params": json.loads(self.params.dumps())}

    def save(self, path, columns=None):
        """Write the model and parameters (values, fixed, limits, constraints) as a
        pydiffit parameter file, the same as File > Save parameters: it can be read
        back with nb.load_params / nb.fit(..., params=path), or in the window with
        File > Load parameters.  columns: (x, y, monitor, error) names, optional."""
        with open(os.path.expanduser(path), "w") as f:
            json.dump(self.state(columns), f, indent=1, default=float)
        return path

    def row(self):
        """One flat dict: values, errors, integrals, chi2 (as a batch row)."""
        r = {"ok": self.ok, "redchi": self.redchi, "peaks": " ".join(self.model.peaks)}
        for n, v in self.values.items():
            r[n], r[n + "_err"] = v, self.errors[n]
        for k, (v, e) in enumerate(self.integrals, start=1):
            r[f"p{k}_integral"], r[f"p{k}_integral_err"] = v, e
        return r

    # ---- curves
    def curve(self, x=None):
        """The model (background + peaks) on x (default: the fitted x)."""
        return self.model.evaluate(self.params, self.x if x is None else np.asarray(x, float))

    def components(self, x=None):
        """[(label, curve), ...]: background, then each peak on top of nothing."""
        x = self.x if x is None else np.asarray(x, float)
        out = [("background", self.model.background(self.params, x) + 0 * x)]
        for k, kind in enumerate(self.model.peaks):
            out.append((f"p{k + 1} {kind}", self.model.peak_curve(k, self.params, x)))
        return out

    def refit(self, fix=(), free=(), **values):
        """Fit again, e.g. refit(fix=["p1_hwhm"], p1_hwhm=0.02): parameters in `fix`
        are held, those in `free` fitted again, keyword arguments set start values
        first.  Returns self."""
        for n, v in values.items():
            self.params[n].value = v
        for n in fix:
            self.params[n].vary = False
        for n in free:
            self.params[n].set(vary=True, expr="")
        res = self.model.fit(self.params, self.x, self.y, self.err, method=self.method)
        self.params, self.result = res.params, res
        return self

    def set(self, name, value=None, vary=None, min=None, max=None, expr=None):
        """Change one parameter (as in the parameter table): value, vary (False =
        fixed), limits, or a constraint expression, e.g.
        set("p2_center", expr="p1_center + 0.5").  Refit afterwards.  Returns self."""
        p = self.params[name]
        kw = {k: v for k, v in (("value", value), ("vary", vary), ("min", min),
                                ("max", max), ("expr", expr)) if v is not None}
        p.set(**kw)
        self.params.update_constraints()
        return self

    def add(self, kind="gauss", center=None, height=None, hwhm=None, link=None, fit=True):
        """Add a peak (as 'Add (click plot)' in the window) at `center`: height from
        the data there minus the current model (negative at a dip), hwhm 5 % of the x range unless given.
        link=k ties its center to peak k.  Fits again unless fit=False.  Returns self."""
        if kind not in PEAK_TYPES or kind == "uf":
            raise ValueError(f"unknown peak type {kind!r}")
        if center is None:
            if link is None:
                raise ValueError("give the center of the new peak (or link=k)")
            center = self.params[f"p{link}_center"].value
        if height is None:
            here = float(np.interp(center, self.x, self.y))
            # signed: a dip (e.g. in the difference of two scans) starts negative
            height = here - float(self.model.evaluate(self.params, np.array([center]))[0])
            if height == 0:
                height = 0.1 * (self.y.max() - self.y.min())
        if hwhm is None:
            hwhm = 0.05 * float(np.ptp(self.x))
        self.model.peaks.append(kind)
        self.params = self.model.make_params(self.params)
        k = len(self.model.peaks)
        for s, v in (("height", height), ("center", center), ("hwhm", hwhm)):
            self.params[f"p{k}_{s}"].value = float(v)
        if link:
            self.params[f"p{k}_center"].set(expr=f"p{link}_center")
        return self.refit() if fit else self

    def add_component(self, k=1, kind=None, link=True, fit=True):
        """Second component on peak k (as 'Add component'), e.g. a broad diffuse
        peak under a narrow Bragg peak: 5x broader, 10x lower, its center tied to
        peak k (link=False: free).  Fits again unless fit=False.  Returns self."""
        h, c, w = (self.params[f"p{k}_{s}"].value for s in ("height", "center", "hwhm"))
        return self.add(kind or self.model.peaks[k - 1], c, 0.1 * h, 5 * abs(w),
                        link=k if link else None, fit=fit)

    def clear(self, fit=False):
        """Remove all peaks (Clear model): the data and the background stay, peaks
        are then added with add(); fit=True fits the background alone.  Returns self."""
        self.model.peaks = []
        self.params = self.model.make_params(self.params)
        self.result = None
        return self.refit() if fit else self

    def remove(self, k):
        """Remove peak k (constraints pointing at it are dropped).  Fits again."""
        n = len(self.model.peaks)
        order = [j for j in range(1, n + 1) if j != k] + [k]
        self.params = self.model.reorder(self.params, order)
        self.model.peaks.pop()
        for p in self.params.values():
            if p.expr and f"p{n}_" in p.expr:
                p.set(expr="", vary=True)
        self.params = self.model.make_params(self.params)
        return self.refit()

    # ---- text and plot
    def report(self):
        P, r = self.params, self.result
        lines = []
        if r is not None:
            lines.append(f"chi2_red = {r.redchi:.5g}   npts = {r.ndata}   nvary = {r.nvarys}"
                         f"   {'converged' if r.success else 'NOT converged: ' + str(r.message)}")
        else:
            lines.append("(not fitted: start values; f.refit() fits)")
        lines.append(f"{'pk':<3}{'type':<11}{'center':<22}{'height':<20}{'hwhm':<20}"
                     f"{'fwhm':<11}integral")
        for k, (kind, (val, err)) in enumerate(zip(self.model.peaks, self.integrals), start=1):
            c, h, w = P[f"p{k}_center"], P[f"p{k}_height"], P[f"p{k}_hwhm"]
            integ = (f"{val:.6g}" + (f"±{err:.2g}" if np.isfinite(err) else "")
                     if np.isfinite(val) else "-")
            fwhm = "-" if kind in NO_WIDTH else f"{2 * w.value:.4g}"
            lines.append(f"{k:<3}{kind:<11}{_pm(c):<22}{_pm(h):<20}{_pm(w):<20}{fwhm:<11}{integ}")
        shapes = [f"p{k} {SHAPE_PARAMS[kind][0]} = {_pm(P[f'p{k}_shape'])}"
                  for k, kind in enumerate(self.model.peaks, start=1) if kind in SHAPE_PARAMS]
        if shapes:
            lines.append("shape: " + ",  ".join(shapes))
        for k, kind in enumerate(self.model.peaks, start=1):
            if kind == "kiessig":
                lines.append(f"p{k} XRR film: thickness = {_pm(P[f'p{k}_center'])} A,"
                             f"  roughness = {_pm(P[f'p{k}_hwhm'])} A")
        bg = [f"bg{i} = {_pm(P[f'bg{i}'])}" for i in range(self.model.bg_order + 1)]
        lines.append("background: " + ",  ".join(bg)
                     + f"   (in powers of x - xl, xl = {self.model.xl:.6g})")
        return "\n".join(lines)

    def __repr__(self):
        return self.report()

    def plot(self, ax=None, logy=False, peaks=True, resid=True, npts=500):
        """Data with error bars, the fit on a fine grid, the peaks (each on the
        background) and the residual (y - fit)/err below.  Returns the main axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            if resid:
                _, (ax, axr) = plt.subplots(2, 1, sharex=True, figsize=(7, 5),
                                            gridspec_kw={"height_ratios": [3, 1]})
            else:
                _, ax = plt.subplots(figsize=(7, 4))
                axr = None
        else:
            axr = None
        xf = np.linspace(self.x.min(), self.x.max(), npts)
        ax.errorbar(self.x, self.y, self.err, fmt="o", ms=3, lw=0.8, label="data")
        ax.plot(xf, self.curve(xf), "r-", label="fit")
        if peaks:
            comps = self.components(xf)
            bg = comps[0][1]
            ax.plot(xf, bg, ":", color="gray", label="background")
            if len(self.model.peaks) > 1:
                for label, c in comps[1:]:
                    ax.plot(xf, bg + c, "--", lw=1, label=label)
        if logy:
            ax.set_yscale("log")
        ax.legend(fontsize="small")
        if axr is not None:
            axr.plot(self.x, (self.y - self.curve()) / self.err, "o", ms=2)
            axr.axhline(0, color="gray", lw=0.8)
            axr.set_ylabel("(y-fit)/err")
        return ax


def _types(peaks, n):
    if isinstance(peaks, (list, tuple)):
        types = list(peaks)
    else:
        types = [peaks] * n if n else [peaks]
    for t in types:
        if t not in PEAK_TYPES or t == "uf":
            raise ValueError(f"unknown peak type {t!r}; one of: "
                             + ", ".join(k for k in PEAK_TYPES if k != "uf"))
    return types


def start_values(model, x, y, err, peaks="gauss", n=0, at=None):
    """Model and Parameters with start values from the data, as Estimate in the
    window: peaks found (n = 0: as many as found), steps for edge/atan, the power-law
    line for power/powerbelow, the fringe period for kiessig.  at = [x1, x2, ...]:
    one peak at each of these positions instead (height from the data there, width
    from the nearest peak found)."""
    if peaks is None or (isinstance(peaks, (list, tuple)) and not peaks):
        (b0, slope), _ = find_peak_guesses(x, y, 0, err=err)  # background only
        model.peaks = []
        params = model.make_params()
        params["bg0"].value = float(b0)
        if model.bg_order >= 1:
            params["bg1"].value = float(slope)
        return params
    explicit = isinstance(peaks, (list, tuple))
    if at is not None:
        at = [float(a) for a in np.atleast_1d(at)]
        if explicit and len(peaks) != len(at):
            raise ValueError("give one peak type per position in `at`")
        n = len(at)
    types = _types(peaks, n)
    kind = types[0]
    vals = {}
    if at is not None:
        if kind in ("kiessig", "power", "powerbelow"):
            raise ValueError(f"`at` is for peaks and steps, not {kind}")
        (b0, slope), guesses = find_peak_guesses(x, y, 0, err=err)
        dx = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
        model.peaks = types[:10]
        vals.update(bg0=b0, bg1=slope if model.bg_order >= 1 else 0.0)
        for k, c in enumerate(at[:10], start=1):
            near = min(guesses, key=lambda g: abs(g[1] - c)) if guesses else None
            w = abs(near[2]) if near else 0.05 * float(np.ptp(x))
            base = b0 + (slope if model.bg_order >= 1 else 0.0) * (c - x[0])
            h = float(np.interp(c, x, y)) - base
            if kind in STEP_TYPES:
                h = float(y[x >= c][:3].mean() - y[x < c][-3:].mean()) if \
                    (x < c).any() and (x >= c).any() else h
                vals["bg0"] = float(y[:3].mean())
            vals.update({f"p{k}_height": h, f"p{k}_center": c,
                         f"p{k}_hwhm": max(w, dx)})
    elif kind == "kiessig":
        if not model.xrr.ready():
            raise ValueError("kiessig: give the X-ray energy (energy=... keV) or x_unit='q'")
        g = kiessig_guess(model.xrr.q(x), y, model.xrr.qc, err)
        if g is None:
            raise ValueError("kiessig: no fringes found above qc")
        model.peaks = ["kiessig"]
        vals = dict(zip(("p1_height", "p1_center", "p1_hwhm", "p1_shape"), g))
        vals.update(bg0=0.0, bg1=0.0, bg2=0.0)
    elif kind in ("power", "powerbelow"):
        g = power_guess(x, y, below=kind == "powerbelow", err=err)
        if g is None:
            raise ValueError("no power law found (needs 3 positive points)")
        model.peaks = [kind]
        vals = dict(zip(("p1_height", "p1_center", "p1_hwhm"), g))
        vals.update(bg0=0.0, bg1=0.0, bg2=0.0)
    elif kind in STEP_TYPES:
        lo, guesses = edge_guesses(x, y, len(types) if explicit or n else 0, err=err,
                                   rise=STEP_RISE[kind])
        if not guesses:
            raise ValueError("no edge found")
        guesses = guesses[:10]
        model.peaks = types[:len(guesses)] if explicit else [kind] * len(guesses)
        vals["bg0"] = lo
        for k, (h, c, w) in enumerate(guesses, start=1):
            vals.update({f"p{k}_height": h, f"p{k}_center": c, f"p{k}_hwhm": w})
    else:
        (b0, slope), guesses = find_peak_guesses(x, y, len(types) if explicit or n else 0,
                                                 err=err)
        if not guesses:
            raise ValueError("no peak found")
        guesses = guesses[:10]
        model.peaks = [types[i] if i < len(types) else kind for i in range(len(guesses))]
        vals.update(bg0=b0, bg1=slope if model.bg_order >= 1 else 0.0)
        for k, (h, c, w) in enumerate(guesses, start=1):
            vals.update({f"p{k}_height": h, f"p{k}_center": c, f"p{k}_hwhm": w})
    params = model.make_params()
    for name, v in vals.items():
        if name in params and params[name].vary:
            params[name].value = float(v)
    return params


def load_params(path):
    """A parameter file (File > Save parameters in the window, or Fit.save; also
    the model of a procedure or session file) as
    (FitModel, lmfit Parameters): peaks, background order, resolution, user
    function, XRR settings, values, fixed parameters, limits and constraints."""
    with open(os.path.expanduser(path)) as f:
        st = json.load(f)
    if "peaks" not in st and isinstance(st.get("model"), dict):
        st = st["model"]  # a procedure or session file: its model
    return _from_state(st)


def _from_state(st):
    import lmfit

    model = FitModel(peaks=list(st["peaks"]), bg_order=int(st["bg_order"]),
                     hw=float(st.get("hw", 0.0)))
    model.uf_expr = st.get("uf_expr", model.uf_expr)
    model.udfa = tuple(st.get("udfa", model.udfa))
    model.xrr.update(st.get("xrr"))
    rng = st.get("range") or [None, None]
    if rng[0] is not None:
        model.xl = float(rng[0])  # the background is a polynomial in x - xl
    params = st["params"]
    loaded = lmfit.Parameters().loads(params if isinstance(params, str) else json.dumps(params))
    return model, model.make_params(loaded)


def _start(params):
    """(model, Parameters) copies from a path, a (model, params) pair or a Fit."""
    import copy

    if isinstance(params, (str, os.PathLike)):
        return load_params(params)
    if isinstance(params, Fit):
        return copy.deepcopy(params.model), copy.deepcopy(params.params)
    model, p = params
    return copy.deepcopy(model), copy.deepcopy(p)


def fit(x, y=None, err=None, peaks="gauss", n=0, bg=1, method="leastsq", at=None,
        energy=None, qc=None, x_unit="2theta", scan=None, params=None, fix=(), **values):
    """Fit peaks with automatic start values (as Estimate + FIT in the window):
    nb.estimate(...) followed by Fit.refit(fix, **values).

    peaks: a type ('gauss', 'lorentz', 'pvoigt', 'edge', 'atan', 'powerbelow',
    'kiessig', ...; see nb.peak_types()) with n peaks (0 = as many as found), or a
    list of types, one per peak; peaks=None: background only (add peaks with
    Fit.add).  at=[x1, x2, ...]: start one peak at each position
    (as 'Add (click plot)'), instead of searching.  bg: 0 constant, 1 linear,
    2 quadratic.
    method: 'leastsq' or 'poisson' (y must be counts then).  err: default sqrt(|y|).
    kiessig (X-ray reflectivity): energy in keV (or from `scan`), qc of the film,
    x_unit '2theta', 'theta' or 'q'.  fix / keyword values: as Fit.refit.
    params: start from a parameter file (path), another Fit or (model, params)
    instead of estimating: its peaks, values, fixed parameters, limits, constraints.
    `x` may also be a Scan: its default columns are used."""
    return estimate(x, y, err, peaks, n, bg, method, at, energy, qc, x_unit, scan,
                    params).refit(fix=fix, **values)


def estimate(x, y=None, err=None, peaks="gauss", n=0, bg=1, method="leastsq", at=None,
             energy=None, qc=None, x_unit="2theta", scan=None, params=None):
    """Start values only, not fitted (the Estimate button): the same arguments as
    nb.fit, e.g. estimate(x, y, e, "gauss", n=0) for as many peaks as found, n=1
    for the strongest, n=3 for the three strongest.  Look at it (f.report(),
    f.plot()), change it (f.add, f.set, ...), then f.refit() fits (FIT)."""
    if hasattr(x, "columns"):  # a Scan
        scan = x
        x, y, err = data(scan)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.sqrt(np.maximum(np.abs(y), 1.0)) if err is None else np.asarray(err, float)
    o = np.argsort(x)
    x, y, err = x[o], y[o], err[o]
    if params is not None:
        model, p = _start(params)
        if model.xl < x[0] or model.xl > x[-1]:
            model.xl = float(x[0])  # range of other data: background reference here
        if energy:
            model.xrr.energy_kev = float(energy)
        if scan is not None:
            from .spectra import incident_kev
            model.xrr.energy_scan = incident_kev(scan) or 0.0
        return Fit(model, p, x, y, err, method)
    model = FitModel(peaks=[], bg_order=int(bg), xl=float(x[0]))
    model.xrr.x_unit = x_unit
    if qc is not None:
        model.xrr.qc = float(qc)
    if energy:
        model.xrr.energy_kev = float(energy)
    elif scan is not None:
        from .spectra import incident_kev
        model.xrr.energy_scan = incident_kev(scan) or 0.0
    params = start_values(model, x, y, err, peaks, n, at)
    return Fit(model, params, x, y, err, method)


FUNCTIONS = """\
Scans and data
  nb.count(path)                      number of scans (folder: from the file names, instant)
  nb.numbers(path)                    the scan numbers
  nb.scans(path, scans, first, last)  table of scans: number, title, points, columns, T
  nb.load(path, 742)                  one scan, by number or name
  nb.data(s, x, y, mon, xmin, xmax)   x, y, err as in the window; other/op, average,
                                      xexpr/yexpr, avg: data operations
PAD and Vortex ROIs
  nb.pad_roi(s, center, width)        PAD ROI sums -> column 'eiger_roi' / 'lamb_roi'
  nb.pad_show(s, i, center, width)    frame i with the ROI box
  nb.pad_frames(s)                    the frames (numpy, read lazily)
  nb.vortex_roi(s, band, elements)    Vortex band sums -> column 'vortex_roi'
  nb.vortex_show(s, i, band)          spectra per element against energy
  nb.vortex_spectra(s)                the spectra (frames x elements x bins)
Fits
  nb.estimate(x, y, e, peaks, n, at)  start values only (Estimate) -> f; f.refit() fits
  nb.fit(x, y, e, peaks, n, at, bg)   start values (Estimate) and fit -> f; params=file:
                                      start from saved parameters; peaks=None: background
  nb.batch(path, scans, ...)          many scans -> one row per scan; start=f / file,
                                      chain=True, pad_roi=, vortex_roi=
  nb.summation(x, y, e, left, right)  integral by summation (SUM), plot=True: show it
  nb.batch_summation(path, scans, left, right, ...)   summation of many scans
  nb.peak_types()                     the peak types
  nb.load_params(file)                a parameter file -> (model, parameters)
  nb.functions()                      this list
A fit f
  f.report()  f.plot(logy)            peak table; data, fit, peaks, residual
  f.values  f.errors  f.integrals     results (dicts, list); f.ok, f.redchi
  f.row()  f.curve(x)  f.components() all in one dict; model on any x; each peak
  f.add(kind, center)                 add a peak and fit (Add (click plot))
  f.add_component(k)                  broad component under peak k, center tied
  f.remove(k)  f.clear()              remove peak k; remove all peaks (Clear model)
  f.set(name, value, vary, min, max, expr)   change a parameter; then f.refit()
  f.refit(fix=[...], free=[...])      fit (again), parameters held / freed (FIT)
  f.save(file)                        parameter file, also for the window
  f.model  f.params  f.result         pydiffit model, lmfit parameters and result
Details: help(nb.fit), help(nb.Fit.add), ... and the pydiffit help, Jupyter notebooks."""


def functions():
    """Print the functions of pydiffit.nb and the methods of a fit, one line each
    (details: help(nb.fit), help(nb.Fit.add), ...)."""
    print(FUNCTIONS)


def peak_types():
    """{type: description} of the peak types nb.fit accepts."""
    return {k: v[0] for k, v in PEAK_TYPES.items() if k != "uf"}


# ------------------------------------------------------------------ batch
def _choose(path, which, first=None, last=None):
    if which is None and (first or last):
        nums = numbers(path)
        which = (nums[:int(first)] if first else []) + (nums[-int(last):] if last else [])
    if which is None:
        return list(enumerate(_scans(path)))
    if isinstance(which, str):
        if re.fullmatch(r"\s*\d+\s*-\s*\d+\s*", which):
            a, b = (int(v) for v in which.split("-"))
            nums = list(range(min(a, b), max(a, b) + 1))
        else:
            from .core import parse_ranges
            nums = [m for ns, _ in parse_ranges(which) for m in ns]
    else:
        nums = list(which)
    out = []
    for v in nums:
        try:
            i, s = _load(path, v)
        except ValueError:
            continue
        out.append((0 if i is None else i, s))
    return out


def _row_start(s, i, temperature=None):
    """Scan number, name and mean temperature: the start of a batch row."""
    row = {"scan": scan_number(s, i), "name": s.name}
    tcol = temperature or next(iter(temperature_columns(s)), None)
    if tcol and tcol in s.columns:
        row["temperature"] = float(np.nanmean(np.asarray(s.columns[tcol], float)))
    return row


def _scan_xy(s, row, x, y, mon, xmin, xmax, pad_roi, vortex_roi, xexpr, yexpr, avg,
             other, op):
    """x, y, err of one scan of a batch: its ROI column made first (row gets 'roi'),
    then nb.data with the data operations."""
    yc = y
    for roi, func in ((pad_roi, globals()["pad_roi"]), (vortex_roi, globals()["vortex_roi"])):
        if roi:
            args = roi if isinstance(roi, dict) else {}
            yc = func(s, **args)
            row["roi"] = s.meta.get("roi", "")
            if other is not None:  # combined on the same ROI
                func(other, **args)
    return data(s, x, yc, mon, xmin=xmin, xmax=xmax, xexpr=xexpr, yexpr=yexpr, avg=avg,
                other=other, op=op)


def summation(x, y=None, err=None, left=5, right=5, xmin=None, xmax=None, plot=False,
              ax=None):
    """Integrated intensity by summation (the SUM button, diffit SU): background
    = the mean of the `left` / `right` outer points, joined by a straight line;
    integral = trapezoidal sum of y - background between them, with its error.
    xmin/xmax: the range (as the fit range).  x may be a Scan.  plot=True draws the
    data, the background line and the summed area.  Returns a dict: su_integral,
    su_integral_err, su_bg_left, su_bg_right."""
    if hasattr(x, "columns"):
        x, y, err = data(x)
    x, y = np.asarray(x, float), np.asarray(y, float)
    err = np.sqrt(np.maximum(np.abs(y), 1.0)) if err is None else np.asarray(err, float)
    o = np.argsort(x)
    x, y, err = x[o], y[o], err[o]
    m = np.ones(len(x), bool)
    if xmin is not None:
        m &= x >= xmin
    if xmax is not None:
        m &= x <= xmax
    x, y, err = x[m], y[m], err[m]
    if left < 1 or right < 1 or len(x) < left + right + 2:
        raise ValueError("summation: left and right at least 1, and more points than "
                         "left + right + 1 in the range")
    val, e, bl, br = _summation(x, y, err, int(left), int(right))
    if plot:
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        xl, xr = x[:left].mean(), x[-right:].mean()
        ax.errorbar(x, y, err, fmt="o", ms=3, lw=0.8, label="data")
        mid = slice(left, len(x) - right)
        bg = bl + (br - bl) * (x[mid] - xl) / (xr - xl) if xr != xl else np.full(len(x[mid]), bl)
        ax.plot(x[mid], bg, "r-", label="background")
        ax.fill_between(x[mid], bg, y[mid], alpha=0.3, label=f"sum = {val:.6g} ± {e:.2g}")
        ax.plot(x[:left], y[:left], "s", mfc="none", color="gray", label="background points")
        ax.plot(x[-right:], y[-right:], "s", mfc="none", color="gray")
        ax.legend(fontsize="small")
    return {"su_integral": float(val), "su_integral_err": float(e), "su_bg_left": float(bl),
            "su_bg_right": float(br)}


def batch_summation(path, scans=None, left=5, right=5, x=None, y=None, mon=None, xmin=None,
                    xmax=None, temperature=None, pad_roi=None, vortex_roi=None, xexpr="x",
                    yexpr="y", avg=0, other=None, op="-", first=None, last=None):
    """Summation (nb.summation) of many scans, as the window's Summation run: one
    row per scan with its number, mean temperature, su_integral(_err) and the
    backgrounds.  scans, first, last, columns, range, ROIs and data operations as
    nb.batch.  A pandas DataFrame if pandas is installed, else Rows."""
    rows = []
    for i, s in _choose(path, scans, first, last):
        row = _row_start(s, i, temperature)
        try:
            xs, ys, es = _scan_xy(s, row, x, y, mon, xmin, xmax, pad_roi, vortex_roi,
                                  xexpr, yexpr, avg, other, op)
            row.update(summation(xs, ys, es, left, right))
            row["ok"] = bool(np.isfinite(row["su_integral"]))
        except Exception as exc:
            row.update(ok=False, error=str(exc), su_integral=np.nan, su_integral_err=np.nan)
        row["su_points_left_right"] = f"{left}+{right}"
        rows.append(row)
    return _table(rows)


def batch(path, scans=None, peaks="gauss", n=0, x=None, y=None, mon=None, xmin=None,
          xmax=None, bg=1, method="leastsq", temperature=None, start=None, chain=False,
          pad_roi=None, vortex_roi=None, xexpr="x", yexpr="y", avg=0, other=None, op="-",
          first=None, last=None, **kw):
    """Fit many scans the same way; one row per scan with its number, mean
    temperature and the fit values, the peaks matched across scans into tracks
    (p1 = leftmost, as the batch results window).

    scans: list of numbers or names, 'a-b', or 'start,end,step,...'; first=n /
    last=n: the first / last n scans; default all.
    x, y, mon, xmin, xmax: columns and range as nb.data.  Without `start`: start
    values from each scan (peaks, n, bg, at, energy, qc ... as nb.fit).
    start=f (a Fit, or a parameter file): every scan starts from that model - its peaks, fixed
    parameters, limits and constraints (e.g. a component tied to a peak), as the
    window's 'same start values'; chain=True starts each scan from the previous
    result instead ('previous result', for a slowly changing series).
    pad_roi=True or dict(center=(x, y), width=20), vortex_roi=True or
    dict(band=(lo, hi), elements="all"): the ROI sums of each scan are made and
    fitted (y = that column).  xexpr, yexpr, avg, other, op: as nb.data.
    Returns a pandas DataFrame if pandas is installed, else a list of dicts."""
    import copy

    rows = []
    prev = None
    start0 = _start(start) if start is not None else None
    for i, s in _choose(path, scans, first, last):
        row = _row_start(s, i, temperature)
        try:
            xs, ys, es = _scan_xy(s, row, x, y, mon, xmin, xmax, pad_roi, vortex_roi,
                                  xexpr, yexpr, avg, other, op)
            if start is None:
                f = fit(xs, ys, es, peaks, n, bg, method, scan=s, **kw)
            else:
                f = fit(xs, ys, es, method=method, scan=s,
                        params=(start0[0], prev) if chain and prev is not None else start0)
                prev = copy.deepcopy(f.params) if f.ok else prev
            row.update(f.row())
        except Exception as exc:
            row.update(ok=False, error=str(exc), peaks="")
        if start is not None:
            row["_max_peaks"] = len(start0[0].peaks)
        elif n or isinstance(peaks, (list, tuple)) or kw.get("at") is not None:
            row["_max_peaks"] = n or len(np.atleast_1d(kw.get("at", peaks)))
        rows.append(row)
    rows, _, _ = match_peaks(rows)
    return _table([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
