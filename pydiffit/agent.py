"""Ask panel: requests in plain language, carried out in the running GUI by Claude Code.

The GUI serves its actions as MCP tools (streamable HTTP on localhost, a random
token in the URL) from a background thread.  Every tool call is handed to the
GUI thread (GuiBridge), since Core works on widgets.  Claude Code runs as
``claude -p`` (the user's own login, no API key) with only these tools allowed;
follow-up requests resume the same conversation.

The same server is announced in ~/.pydiffit_gui.json (publish), so that Claude
in a terminal can work in the open window through ``python -m
pydiffit.mcp_server --gui`` (gui_bridge_main).
"""

import concurrent.futures
import json
import os
import secrets
import shutil
import socket
import threading
from typing import Optional

import numpy as np
from PySide6 import QtCore

from . import common
from .batch import match_peaks
from .common import BG_NAMES, scan_number
from .dataops import COMBINE_OPS
from .dichro import pattern
from .models import PEAK_TYPES
from .readers import temperature_columns
from .results import SUM_KEY

SERVER = "pydiffit"
GUI_FILE = os.path.expanduser("~/.pydiffit_gui.json")
SYSTEM_PROMPT = """You operate pydiffit, a peak fitting program for diffraction scans
(APS POLAR beamline), through its mcp__pydiffit__ tools.  Everything you do is shown
live in the user's window, so work in the GUI with these tools, step by step.
When the user names a file, folder or experiment without a full path (e.g. "open
the smith data"), look it up with recent_files first, then open_path.
Typical flow: open_path -> list_scans (pick scans by motor, points, title) ->
set_columns if needed -> estimate/fit one scan to check the model -> batch_fit ->
results_plot -> results_to_main -> set_user_function / estimate / fit.
Without a peak model, summation integrates the data above a straight background.
save_file writes sessions, parameters, data + fit, reports and results; put files
next to the data unless the user names a place.
Peak types: {types}.  A user function 'uf' is f(x, h, c, w, u1..u10) with numpy
names (sin, cos, exp, pi ...); h, c, w are fitted, u1..u10 fixed constants.
Answer briefly at the end with the numbers the user asked for."""


def find_claude():
    """Path of the claude executable (also when the GUI was started from Finder
    with a short PATH), or None."""
    exe = shutil.which("claude")
    if exe:
        return exe
    for p in ("~/.local/bin/claude", "~/.claude/local/claude", "/opt/homebrew/bin/claude",
              "/usr/local/bin/claude"):
        p = os.path.expanduser(p)
        if os.access(p, os.X_OK):
            return p
    return None


def _json(v):
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> float."""
    if isinstance(v, dict):
        return {k: _json(x) for k, x in v.items() if not str(k).startswith("_")}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


class AgentBackend:
    """Dialog backend while a tool runs: messages are collected for Claude instead
    of blocking the GUI in a modal box; forms and questions cannot be answered.
    File dialogs return `path`, set by the tool that writes or reads a file."""

    def __init__(self, inner):
        self.inner = inner
        self.messages = []
        self.path = ""

    def showinfo(self, title, msg, **kw):
        self.messages.append(f"{title}: {msg}")

    def showerror(self, title, msg, **kw):
        self.messages.append(f"ERROR {title}: {msg}")

    def askyesno(self, title, msg, **kw):
        self.messages.append(f"(answered no) {title}: {msg}")
        return False

    def askstring(self, title, prompt, **kw):
        return None

    def askopenfilename(self, *a, **kw):
        return self.path

    asksaveasfilename = askdirectory = askopenfilename

    def form(self, master, title, fields, note=""):
        raise RuntimeError(f"the '{title}' dialog cannot be used here; use the matching tool")

    def __getattr__(self, name):  # text and batch windows: the real ones
        return getattr(self.inner, name)


class GuiBridge(QtCore.QObject):
    """Runs callables on the GUI thread and returns their result to the caller's thread."""

    request = QtCore.Signal(object)

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.request.connect(self._run, QtCore.Qt.QueuedConnection)

    def _run(self, job):
        fn, fut = job
        if not fut.set_running_or_notify_cancel():
            return
        inner = common._Backend.impl
        rec = AgentBackend(inner)
        common.set_backend(rec)
        try:
            out = fn()
            fut.set_result((out, rec.messages, self.app.status_text()))
        except Exception as exc:
            fut.set_exception(RuntimeError(f"{type(exc).__name__}: {exc}"
                                           + "".join(f"\n{m}" for m in rec.messages)))
        finally:
            common.set_backend(inner)

    def call(self, fn):
        fut = concurrent.futures.Future()
        self.request.emit((fn, fut))
        out, messages, status = fut.result()
        result = {"result": _json(out)} if out is not None else {}
        if messages:
            result["messages"] = messages
        result["status"] = status
        return json.dumps(result, indent=1)


# ---------------------------------------------------------------- tools
class GuiTools:
    """The actions Claude can take; each runs on the GUI thread (via the bridge)."""

    def __init__(self, app):
        self.app = app

    # -- data
    def open_path(self, path: str):
        """Open a data file (SPEC, ASCII, HDF5, FIO), a scan folder or a saved
        session from recent_files (~ allowed)."""
        a = self.app
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        kinds = {p: k for k, p in a.settings.get("recent", [])}
        if kinds.get(path) == "session":
            a.open_session(path)
        else:
            a.open_path(path)
        return {"scans": len(a.scans)}

    def recent_files(self, filter: str = ""):
        """The "Open recent" list (newest first): kind (file, folder, session), path
        and whether it still exists.  filter: case-insensitive part of the path,
        e.g. an experiment or user name."""
        f = filter.lower()
        return [{"kind": k, "path": p, "exists": os.path.exists(p)}
                for k, p in self.app.settings.get("recent", []) if f in p.lower()]

    def list_scans(self, first: Optional[int] = None, last: Optional[int] = None,
                   metadata_filter: str = ""):
        """Scans with number, name, title, scanned motor (x), detector (y), points and
        mean temperatures, optionally limited to scan numbers first..last.
        dichro: the helicities of each point ('+--+') of a dichro scan, else ''.
        metadata_filter (e.g. "phi" or "energy") adds the matching metadata and
        column means (the keys usable as x in results_plot)."""
        a = self.app
        nums = [scan_number(sc, i) for i, sc in enumerate(a.scans)]
        want = [i for i, n in enumerate(nums) if (first is None or n >= first)
                and (last is None or n <= last)]
        for i in sorted(want, reverse=True):  # read pending folder files
            a.resolve_scan(i)
        out = []
        for i, sc in enumerate(a.scans):
            n = scan_number(sc, i)
            if (first is not None and n < first) or (last is not None and n > last):
                continue
            cols = sc.columns
            d = {"number": n, "name": sc.name, "title": str(sc.meta.get("title", "")),
                 "x": sc.default_x, "y": sc.default_y, "monitor": sc.default_mon,
                 "npts": len(next(iter(cols.values()), [])), "dichro": pattern(sc)}
            if cols and sc.default_x in cols:
                x = np.asarray(cols[sc.default_x], float)
                if x.size:
                    d["x_range"] = [float(np.nanmin(x)), float(np.nanmax(x))]
            temps = {c: float(np.nanmean(cols[c])) for c in temperature_columns(sc)}
            if temps:
                d["temperatures"] = temps
            if metadata_filter:
                f = metadata_filter.lower()
                d["metadata"] = {k: v for k, v in a.meta_row(sc, i).items()
                                 if f in k.lower() and k not in ("scan", "_source")}
            out.append(d)
        return out

    def select_scans(self, scans: str):
        """Mark scans in the list by number: "260,344" (a range), "260,344,2" (step),
        several ranges "260,300,1,310,344,1", as in the select field."""
        found = self.app.select_range(scans)
        return {"selected": len(found or [])}

    def set_columns(self, x: Optional[str] = None, y: Optional[str] = None,
                    monitor: Optional[str] = None):
        """Choose the x, y and monitor columns (monitor "" for none); kept for the
        following scans."""
        a = self.app
        for key, val in (("x", x), ("y", y), ("mon", monitor)):
            if val is None:
                continue
            val = val or common.NONE
            if val not in a.cb[key]["values"]:
                raise ValueError(f"no column {val!r}; columns: {a.cb[key]['values']}")
            a.cb[key].set(val)
            a.column_chosen(key)
        return dict(zip(("x", "y", "monitor", "error"), a.current_columns()))

    def set_polarization(self, mode: str = "xmcd"):
        """Dichro scans (both helicities at each point, e.g. + - - +): how the
        rows of a point are combined, each divided by its monitor first.  mode:
        "xmcd" (P - M, the default), "xas" ((P + M)/2), "asym" ((P - M)/(P + M)),
        "plus" or "minus" (one helicity), "all" (off: every row as it is, the plain
        scan).  P / M: the mean of the + / - rows, + where the phase retarder's
        positioner is high (Bluesky's sign).  Kept for the following scans; scans
        that are not dichro are not affected (pattern "" says so)."""
        a = self.app
        a.set_pol_mode(mode)
        return {"polarization": a.pol_mode(),
                "pattern": pattern(a.scan) if a.scan is not None else ""}

    def show_scan(self, scan: int):
        """Show one scan (by number) in the main window."""
        a = self.app
        a.select_range(str(scan))
        return {"scan": a.scan.name if a.scan else None}

    def set_fit_range(self, xmin: Optional[float] = None, xmax: Optional[float] = None):
        """Fit range in x; both None = full range of the scan."""
        a = self.app
        if xmin is None and xmax is None:
            a.full_range()
        else:
            lo, hi = a.get_range()
            a.var_xmin.set(repr(float(xmin if xmin is not None else lo)))
            a.var_xmax.set(repr(float(xmax if xmax is not None else hi)))
            a.user_range()
        return dict(zip(("xmin", "xmax"), a.get_range()))

    # -- model and fit
    def peak_types(self):
        """The peak types and what they are."""
        return {k: v[0] for k, v in PEAK_TYPES.items()}

    def estimate(self, npeaks: int = 0, peak_type: Optional[str] = None,
                 bg_order: Optional[int] = None, keep_model: bool = False):
        """Automatic starting values for the shown scan: npeaks peaks of peak_type
        (0 = as many as found).  bg_order 0/1/2 = constant/linear/quadratic.
        keep_model: keep the current peaks, constraints and fixed parameters."""
        a = self.app
        if peak_type:
            if peak_type not in PEAK_TYPES:
                raise ValueError(f"unknown peak type {peak_type!r}")
            a.cb_type.set(peak_type)
        if bg_order is not None:
            a.cb_bg.set(BG_NAMES[int(bg_order)])
            a.change_bg()
        a.estimate(quiet=True, n=int(npeaks), keep=keep_model)
        return self._params()

    def set_parameter(self, name: str, value: Optional[float] = None,
                      vary: Optional[bool] = None, min: Optional[float] = None,
                      max: Optional[float] = None, expr: Optional[str] = None):
        """Change one fit parameter (bg0..bg2, p1_height, p1_center, p1_hwhm, p1_shape
        ...): start value, fixed (vary=False), bounds, or a constraint expression
        such as "p1_hwhm" for p2_hwhm (expr "" removes it)."""
        a = self.app
        if name not in a.params:
            raise ValueError(f"no parameter {name!r}; parameters: {list(a.params)}")
        a.push_undo()
        p = a.params[name]
        if expr is not None:
            p.set(expr=expr or None, vary=True if not expr else p.vary)
        kw = {k: v for k, v in (("value", value), ("vary", vary), ("min", min), ("max", max))
              if v is not None}
        p.set(**kw)
        a.refresh_tree()
        a.redraw()
        return self._params()

    def set_user_function(self, expression: str, constants: Optional[list[float]] = None):
        """Expression of peak type 'uf': f(x, h, c, w, u1..u10), e.g.
        "h*sin((x-c)*pi/180)**2" for a sin^2 of an angle in degrees.  constants are
        u1..u10.  Then use estimate(npeaks=1, peak_type="uf") or set_parameter + fit."""
        self.app.set_user_function(expression, constants or ())
        return {"expression": expression}

    def fit(self):
        """Fit the current model to the shown scan; returns the fit report."""
        a = self.app
        res = a.do_fit(quiet=True)
        if res is None:
            raise RuntimeError("no fit: open a scan and define peaks (estimate) first")
        return {"success": bool(res.success), "report": a.report_text(with_header=False)}

    def report(self):
        """The fit report of the shown scan."""
        return self.app.report_text()

    def _params(self):
        a = self.app
        return {"peaks": list(a.model.peaks), "bg_order": a.model.bg_order,
                "params": {n: {"value": p.value, "vary": p.vary, "expr": p.expr or None}
                           for n, p in a.params.items()
                           if not (n.startswith("bg") and int(n[2]) > a.model.bg_order)}}

    def add_peak(self, peak_type: str, center: float, height: Optional[float] = None,
                 hwhm: Optional[float] = None, center_of: Optional[int] = None):
        """Add one peak at center (height above background: from the data if None;
        hwhm: 5 % of the range if None).  center_of=k constrains its center to peak k
        (a component under peak k)."""
        a = self.app
        if a.x is None:
            raise RuntimeError("no scan shown")
        if peak_type not in PEAK_TYPES:
            raise ValueError(f"unknown peak type {peak_type!r}")
        if len(a.model.peaks) >= 10:
            raise ValueError("at most 10 peaks")
        ytop = float(a.y[int(np.nanargmin(np.abs(a.x - float(center))))])
        a.add_peak(peak_type, float(center), ytop, hwhm=hwhm, link_to=center_of,
                   height=height)
        return self._params()

    def remove_peak(self, peak: int):
        """Remove peak number `peak`; the later ones move down by one."""
        a = self.app
        if not 1 <= peak <= len(a.model.peaks):
            raise ValueError(f"no peak {peak}; peaks: {a.model.peaks}")
        a.select_peak_row(peak)
        a.remove_peak()
        return self._params()

    def reorder_peaks(self, order: list[int]):
        """New order of the peaks, e.g. [2, 1] swaps two peaks."""
        a = self.app
        if sorted(order) != list(range(1, len(a.model.peaks) + 1)):
            raise ValueError(f"give each of the {len(a.model.peaks)} peak numbers once")
        a.apply_order([int(k) for k in order])
        return self._params()

    def clear_model(self):
        """Remove all peaks and parameter values (undo restores them)."""
        self.app.clear_model_button()
        return self._params()

    def cancel_constraints(self):
        """Remove all constraint expressions (the parameters become free)."""
        self.app.cancel_constraints()
        return self._params()

    def set_corrections(self, bose_temperature: Optional[float] = None,
                        bose_unit: Optional[str] = None,
                        form_factor: Optional[list[float]] = None,
                        form_factor_x: Optional[str] = None,
                        wavelength: Optional[float] = None):
        """Corrections applied to the peaks (not the background).
        bose_temperature in K (0 = off), x in bose_unit "THz" or "meV".
        form_factor: <j0> coefficients [A, a, B, b, C, c, D] ([] = off), with x
        form_factor_x "Q", "s" or "2theta" (then wavelength in Angstrom)."""
        a = self.app
        c = a.model.corr
        if bose_temperature is not None:
            c.bose_T = float(bose_temperature)
        if bose_unit is not None:
            if bose_unit not in ("THz", "meV"):
                raise ValueError('bose_unit must be "THz" or "meV"')
            c.bose_unit = bose_unit
        if form_factor is not None:
            if form_factor and len(form_factor) != 7:
                raise ValueError("form_factor needs 7 coefficients A, a, B, b, C, c, D")
            c.ff_coeffs = tuple(float(v) for v in form_factor)
        if form_factor_x is not None:
            if form_factor_x not in ("Q", "s", "2theta"):
                raise ValueError('form_factor_x must be "Q", "s" or "2theta"')
            c.ff_xtype = form_factor_x
        if wavelength is not None:
            c.ff_wavelength = float(wavelength)
        if a.corr_to_data:
            a.load_xy()
        else:
            a.redraw()
        return {"bose_temperature": c.bose_T, "bose_unit": c.bose_unit,
                "form_factor": list(c.ff_coeffs), "form_factor_x": c.ff_xtype,
                "wavelength": c.ff_wavelength, "active": bool(c.active())}

    def absorption_from_fluorescence(self, e1: Optional[float] = None,
                                     e2: Optional[float] = None, unit: str = "keV",
                                     sin_ratio: float = 1.0, ef: Optional[float] = None,
                                     formula: str = "", density: Optional[float] = None,
                                     mu1: Optional[float] = None, mu2: Optional[float] = None,
                                     mu_f: Optional[float] = None,
                                     self_absorption: bool = True):
        """Absorption coefficient mu(E) from the shown fluorescence energy scan
        (Brückel et al., Eur. Phys. J. B 19, 475 (2001), Appendix A).  e1 below and
        e2 above the edge (default: first and last point of the scan), ef the fluorescence line energy, all in the x unit
        ("keV" or "eV").  mu at e1, e2, ef from xraydb with a chemical formula and
        density (g/cm^3), else give mu1, mu2, mu_f.  sin_ratio = sin(alpha)/sin(beta)
        of the fluorescence geometry.  self_absorption=False: thin or dilute sample,
        I_F = A f + B mu_X (ef, mu_f, sin_ratio not needed).  Adds the scan
        'mu(E) from <scan>' to the scan list; transform_data(absorption_scan=...) then corrects scans with it."""
        a = self.app
        if a.scan is None or a.x is None:
            raise ValueError("show the fluorescence scan first")
        if unit not in ("keV", "eV"):
            raise ValueError('unit must be "keV" or "eV"')
        mus = a.absorption_from_fluorescence(e1, e2, unit, sin_ratio, ef=ef, formula=formula,
                                             density=density, mu1=mu1, mu2=mu2, muf=mu_f,
                                             self_absorption=self_absorption)
        return {"scan": a.scan.name, "mu1": mus[0], "mu2": mus[1], "mu_f": mus[2],
                "npts": len(a.x)}

    # -- batch
    def batch_fit(self, scans: str, start: str = "estimate before each fit", npeaks: int = 0,
                  keep_model: bool = False, average_groups: str = "", shared: str = ""):
        """Fit many scans (numbers as in select_scans, e.g. "260,344"), results go to
        the batch results window.  start: "previous result", "same starting
        parameters", "estimate before each fit", "estimate first scan, then previous
        result", "estimate first scan, then same starting parameters".  npeaks: peaks
        per estimate (0 = as found); the peak type is the one of the last estimate.
        Set the model on one scan first (estimate/fit) to use keep_model=True.
        shared (e.g. "p*_hwhm, p1_shape", "bg"): a simultaneous fit of all scans with
        the current model, these parameters with one common value (start is then
        ignored; set the model on one scan first)."""
        a = self.app
        if start not in a.BATCH_START:
            raise ValueError(f"start must be one of {a.BATCH_START}")
        sel = a.select_range(scans) or []
        if not sel:
            raise ValueError("none of these scans in the list")
        avg = a.ops.get("avg_scans")
        a.ops["avg_scans"] = []
        try:
            a.batch_link = None
            units = a.batch_units(sel, average_groups)
            if units is None:
                raise ValueError("average groups not understood")
            # with an ROI ticked (PAD or Vortex) every scan is fitted on its ROI sums, and a scan
            # without frames refuses the run rather than being fitted on another column
            if shared.strip():
                rows = a.run_with_roi(units, a.roi_kind(), None,
                                      lambda: a.run_global(sel, units, shared))
            else:
                rows = a.run_with_roi(units, a.roi_kind(), None,
                                      lambda: a.run_batch(sel, units, start, int(npeaks),
                                                          keep_model))
        finally:
            a.ops["avg_scans"] = avg
        rows, tracks, _ = match_peaks(rows)
        keep = ("scan_number", "ok", "redchi", "peaks")
        short = [{k: v for k, v in r.items() if k in keep or (k[:1] == "p" and k[1:2].isdigit())
                  and k.split("_", 1)[1] in ("height", "center", "hwhm", "integral",
                                             "center_err", "integral_err")} for r in rows]
        return {"tracks": tracks, "rows": short}

    def _win(self):
        win = self.app.fit_results_window()
        if win is None:
            raise RuntimeError("no batch results yet: run batch_fit first")
        return win

    def results_table(self, filter: str = ""):
        """Rows of the batch results window.  Without filter: scan, ok, chi2 and peak
        parameters; filter (e.g. "phi", "temp") adds matching metadata columns.
        Also lists x_choices, the columns usable as x in results_plot."""
        win = self._win()
        f = filter.lower()
        rows = [{k: v for k, v in r.items() if k in ("scan_number", "ok", "redchi", "peaks")
                 or (k[:1] == "p" and k[1:2].isdigit()) or (f and f in k.lower())}
                for r in win.rows]
        return {"x_choices": win.x_choices, "rows": rows}

    def results_edit(self, action: str, scan: str = "", key: str = "scan_number",
                     descending: bool = False, minimum: Optional[float] = None,
                     maximum: Optional[float] = None, path: str = ""):
        """Change the batch results window.  action:
        "show"    show the row of `scan` (number or name) with its fitted model
        "remove"  remove the row of `scan`
        "clear"   remove all rows
        "sort"    sort the rows by `key` (scan_number, a temperature, metadata or
                  peak quantity, see results_table), optionally descending
        "select"  only scans with minimum <= key <= maximum (None: open end) are
                  plotted, sent and written (e.g. key "redchi", maximum 5); key ""
                  selects all scans again
        "compare" draw saved batch results (`path`, from save_file batch_results) of
                  another run in the same plot; path "" removes the comparisons"""
        win = self._win()
        if action == "select":
            n = win.set_row_filter(key or None, minimum, maximum)
            return {"selected": n, "of": len(win.rows)}
        if action == "compare":
            if not path:
                win.clear_compare()
                return {"compared": []}
            p = os.path.abspath(os.path.expanduser(path))
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            if win.compare_with(p) is None:
                raise ValueError(f"{p} is not a pydiffit batch results file")
            return {"compared": [c["label"] for c in win.compare]}
        if action == "clear":
            a = self.app
            if a.batch_link and a.batch_link[0] is win:
                a.batch_link = None
            win.set_rows([])
            return {"rows": 0}
        if action == "sort":
            if key not in win.sort_choices():
                raise ValueError(f"cannot sort by {key!r}; choices: {win.sort_choices()}")
            win.sort_by(key, descending)
        elif action in ("show", "remove"):
            want = str(scan).strip()
            i = next((j for j, r in enumerate(win.raw_rows)
                      if str(r.get("scan_number")) == want or r.get("scan") == want), None)
            if i is None:
                raise ValueError(f"no row for scan {scan!r}")
            if action == "show":
                win.show_row(i)
            else:
                win.select_list_row(i)
                win = win.remove_row() or self._win()
        else:
            raise ValueError('action must be "show", "remove", "clear", "sort", "select" or '
                             '"compare"')
        return {"scans": [r.get("scan") for r in self._win().raw_rows]}

    def stokes_fit(self):
        """Polarization analysis of the shown data of the main window (x = η′ in
        degrees): fit I(η′) = I0 (1 + P1 cos 2η′ + P2 sin 2η′) and give P1, P2, P_lin,
        psi and |P3| = sqrt(1 − P1² − P2²) with errors.  For a series of analyzer
        scans: batch fit, results_plot(x="<...ana_eta...>", y=["p1_integral"]),
        results_to_main, then stokes_fit."""
        res = self.app.stokes_fit_shown(show=False)
        if res is None:
            raise RuntimeError("Stokes fit not possible (see the messages)")
        return {k: v for k, v in res.items() if k != "curve"}

    def results_plot(self, x: str, y: list[str]):
        """Plot quantities of the results window (e.g. ["p1_integral"]) against x
        (one of x_choices, e.g. "<phi>", "scan_number", a temperature key)."""
        win = self._win()
        if x not in win.x_choices:
            match = [k for k in win.x_choices if x.lower() in k.lower()]
            if len(match) != 1:
                raise ValueError(f"x {x!r} not unique/found; x_choices: {win.x_choices}")
            x = match[0]
        win.var_xfilter.set("")
        win.filter_x()
        win.var_xmode.set("other")
        win.cx.set(x)
        unknown = [k for k in y if k not in win.sel and k not in win.all_others
                   and k != SUM_KEY]
        if unknown:
            raise ValueError(f"unknown quantities {unknown}; peak quantities: {list(win.sel)}")
        for k, v in win.sel.items():
            v.set(k in y)
        win.var_show_fit.set(any(k in win.sel for k in y))
        if win.has_sum:
            win.var_show_sum.set(SUM_KEY in y)
        win.other_sel = {k for k in y if k in win.all_others}
        win.fill_others()
        win.plot()
        win.raise_window()
        return {"x": x, "y": y}

    def results_to_main(self, x: str, y: list[str]):
        """Send y (good fits only) against x from the results window to the main
        window as a new scan, to fit it there (e.g. a sin^2 or power law)."""
        self.results_plot(x, y)
        self._win().send_to_main()
        a = self.app
        return {"scan": a.scan.name, "x": a.current_columns()[0], "y": a.current_columns()[1],
                "npts": 0 if a.x is None else len(a.x)}

    def summation(self, left: int = 5, right: int = 5, scans: str = "",
                  average_groups: str = ""):
        """Integral of the data in the fit range above a straight background through
        the mean of `left` and `right` outer points (no fit).  Without scans: the
        shown scan (also added to the batch results).  With scans (as in
        select_scans): a batch run, results go to the batch results window;
        average_groups as in batch_fit."""
        a = self.app
        a.var_su_left.set(str(int(left)))
        a.var_su_right.set(str(int(right)))
        if not scans:
            if a.x is None:
                raise RuntimeError("no scan shown")
            m = a.mask()
            if m.sum() < left + right + 2:
                raise ValueError(f"only {int(m.sum())} points in the fit range")
            a.run_summation()
            a.add_sum_to_results()
            return a.summation_values(int(left), int(right))
        sel = a.select_range(scans) or []
        if not sel:
            raise ValueError("none of these scans in the list")
        avg = a.ops.get("avg_scans")
        try:
            units = a.batch_units(sel, average_groups)
            if units is None:
                raise ValueError("average groups not understood")
            a.run_with_roi(units, a.roi_kind(), None,
                           lambda: a.batch_summation(units, (int(left), int(right))))
        finally:
            a.ops["avg_scans"] = avg
        return {"rows": [{k: r.get(k) for k in ("scan", "scan_number", "ok", "su_integral",
                                                 "su_integral_err")}
                         for r in self._win().rows]}

    def add_to_results(self):
        """Put the fit of the shown scan into the batch results window (replaces the
        scan's row if it is there)."""
        a = self.app
        if a.result is None:
            raise RuntimeError("fit the scan first")
        a.add_to_results()
        return {"rows": len(self._win().raw_rows)}

    # -- data
    def average_scans(self, scans: str = ""):
        """Show (and fit) the point-by-point average of scans (as in select_scans,
        e.g. "12,15"); "" switches the average off."""
        a = self.app
        if scans:
            sel = a.select_range(scans) or []
            if len(sel) < 2:
                raise ValueError("give two or more scans to average")
        else:
            a.lst.selection_clear(0, "end")
        a.average_marked()
        return {"averaged": list(a.ops.get("avg_scans") or [])}

    def exclude_region(self, xmin: float, xmax: float):
        """Leave the points with xmin <= x <= xmax out of fits and summations (kept
        for the following scans until clear_exclusions)."""
        a = self.app
        a.span_mode = "exclude"
        a.on_span(float(xmin), float(xmax))
        return {"excluded": [list(e) for e in a.excluded]}

    def clear_exclusions(self):
        """Remove all excluded regions and removed points."""
        self.app.clear_exclusions()
        return {"excluded": []}

    def remove_points(self, x: list[float], restore: bool = False):
        """Leave single points out of fits and summations: the points of the shown
        scan nearest to the given x values (restore=True puts them back)."""
        a = self.app
        if a.x is None:
            raise RuntimeError("no scan shown")
        for v in x:
            key = round(float(a.x[int(np.nanargmin(np.abs(a.x - float(v))))]), 10)
            (a.removed.discard if restore else a.removed.add)(key)
        a.redraw()
        return {"removed": sorted(a.removed)}

    def transform_data(self, x_expr: Optional[str] = None, y_expr: Optional[str] = None,
                       average_points: Optional[int] = None, combine_scan: Optional[int] = None,
                       operation: Optional[str] = None,
                       corrections_to_data: Optional[bool] = None,
                       absorption_scan: Optional[str] = None,
                       bragg_sin_ratio: Optional[float] = None):
        """Data > Transform / combine, applied whenever a scan is loaded (also in batch
        runs).  x_expr / y_expr: new x, y from x, y with numpy names, e.g. "(x-0.1)*2",
        "4*pi*sin(radians(x/2))/1.54", "y/x" ("x" / "y" = unchanged).
        average_points: average to N points (0 = off).  combine_scan: scan number
        combined with each scan by `operation` (0 = none).  corrections_to_data:
        Bose / form factor corrections divide the data instead of entering the fit.
        absorption_scan: name of a 'mu(E) from ...' scan (absorption_from_fluorescence)
        or a file with it (save_file data_fit of the mu(E) scan; "" = off): y is multiplied by mu(E) (1 + bragg_sin_ratio), with
        bragg_sin_ratio = sin(alpha)/sin(beta) of the Bragg reflection (1 = symmetric).
        Order: average of scans, combine, transform, absorption, average to N points."""
        a = self.app
        o = dict(a.ops)
        if x_expr is not None:
            o["xexpr"] = x_expr or "x"
        if y_expr is not None:
            o["yexpr"] = y_expr or "y"
        if average_points is not None:
            o["avg"] = int(average_points)
        if operation is not None:
            if operation not in COMBINE_OPS:
                raise ValueError(f"operation must be one of {COMBINE_OPS}")
            o["op"] = operation
        if combine_scan is not None:
            if not combine_scan:
                o["other"] = None
            else:
                index = {scan_number(sc, i): i for i, sc in enumerate(a.scans)}
                if int(combine_scan) not in index:
                    raise ValueError(f"no scan {combine_scan}")
                o["other"] = index[int(combine_scan)]
        if corrections_to_data is not None:
            a.corr_to_data = bool(corrections_to_data)
        if absorption_scan is not None or bragg_sin_ratio is not None:
            ab = o.get("abs")
            name = absorption_scan if absorption_scan is not None else (ab or {}).get("name")
            g = bragg_sin_ratio if bragg_sin_ratio is not None else (ab or {}).get("g", 1.0)
            o["abs"] = a.absorption_op(name, float(g))
        a.ops = o
        a.load_xy(keep_range=False)
        other = a.scans[o["other"]].name if o.get("other") is not None else None
        return {"x_expr": o["xexpr"], "y_expr": o["yexpr"], "average_points": o["avg"],
                "combine_with": other, "operation": o["op"],
                "absorption": (o.get("abs") or {}).get("name"),
                "npts": 0 if a.x is None else len(a.x)}

    # -- files
    SAVE_KINDS = ("session", "parameters", "data_fit", "report", "procedure",
                  "batch_results", "batch_table", "batch_plot", "fit_results", "plot")

    def save_file(self, kind: str, path: str, overwrite: bool = False):
        """Write a file (~ allowed).  kind:
        session        everything (data path, model, settings, batch results), .json
        parameters     the model of the shown scan, .json (load_file reads it)
        data_fit       x, y, err, fit, background and each peak in the fit range, .dat
        report         fit report, appended to a text file
        batch_results  the batch results with their fitted models, .json (load_file)
        batch_table    the batch results table as CSV
        batch_plot     the plot of the batch results window (.png, .pdf, .svg)
        procedure      model, data settings and the last batch settings, .json
                       (run_procedure repeats it on other scans or data)
        fit_results    the plotted batch quantities against x, with errors, as a column
                       file that opens like a scan (diffit FITRES), .dat
        plot           the main plot (.png, .pdf, .svg)
        An existing file is only replaced with overwrite=True (except the appending
        kinds)."""
        a = self.app
        if kind not in self.SAVE_KINDS:
            raise ValueError(f"kind must be one of {self.SAVE_KINDS}")
        path = os.path.abspath(os.path.expanduser(path))
        append = kind == "report"
        if os.path.exists(path) and not append and not overwrite:
            raise FileExistsError(f"{path} exists; use overwrite=True to replace it")
        if not os.path.isdir(os.path.dirname(path)):
            raise FileNotFoundError(f"no folder {os.path.dirname(path)}")
        if kind in ("parameters", "data_fit", "report") and a.x is None:
            raise RuntimeError("no scan shown")
        common._Backend.impl.path = path
        if kind == "session":
            a.save_session(path)
        elif kind == "parameters":
            a.save_params()
        elif kind == "data_fit":
            a.export_curve()
        elif kind == "report":
            a.save_report()
        elif kind == "procedure":
            a.save_procedure(path)
        elif kind == "plot":
            a.fig.savefig(path, dpi=200)
        else:
            win = self._win()
            {"batch_results": win.save_results, "batch_table": win.save,
             "batch_plot": win.save_plot,
             "fit_results": lambda: win.write_fit_results(path)}[kind]()
        if not os.path.exists(path):
            raise RuntimeError(f"{path} was not written")
        return {"written": path}

    def run_procedure(self, path: str, scans: str = "", average_groups: str = ""):
        """Apply a saved procedure (save_file kind "procedure") to the open data and run
        its batch (fit, summation or simultaneous fit) on `scans` (numbers as in
        select_scans; "" = the procedure's scans).  Results go to the batch results."""
        a = self.app
        p = os.path.abspath(os.path.expanduser(path))
        st = a.read_procedure(p)
        rows = a.run_procedure_on(st, scans or None, average_groups or None)
        return {"scans": len(rows), "good": sum(bool(r.get("ok")) for r in rows),
                "run": st.get("batch", {}).get("run"),
                "peaks": st["model"].get("peaks"), "range": st["model"].get("range")}

    def load_file(self, kind: str, path: str):
        """Read a file written by save_file: kind "parameters" (model onto the shown
        scan), "batch_results" (into the batch results window), "session" (as
        File > Open session) or "procedure" (model and settings into the window, batch
        settings as the defaults of the next batch run; nothing is run)."""
        a = self.app
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if kind == "parameters":
            a.load_params(path)
            return self._params()
        if kind == "batch_results":
            a.load_batch_results(path)
            return {"rows": len(self._win().raw_rows)}
        if kind == "session":
            a.open_session(path)
            return self.status()
        if kind == "procedure":
            st = a.load_procedure(path)
            if st is None:
                raise ValueError(f"{path} could not be loaded as a procedure")
            return {"peaks": list(a.model.peaks), "range": a.get_range(),
                    "batch": st.get("batch", {})}
        raise ValueError('kind must be "parameters", "batch_results", "session" or '
                         '"procedure"')

    # -- plot
    def plot_options(self, log_y: Optional[bool] = None, log_x: Optional[bool] = None,
                     derivative: Optional[bool] = None, show_peaks: Optional[bool] = None,
                     show_residuals: Optional[bool] = None, x_label: Optional[str] = None,
                     y_label: Optional[str] = None, title: Optional[str] = None,
                     autoscale: bool = False):
        """Main plot: log axes, derivative of the data (beam profile of a knife edge),
        individual peaks, residuals, labels and title ("" = default), autoscale."""
        a = self.app
        for var, val in ((a.var_logy, log_y), (a.var_logx, log_x), (a.var_deriv, derivative),
                         (a.var_peaks, show_peaks), (a.var_resid, show_residuals)):
            if val is not None:
                var.set(val)
        for k, val in (("x", x_label), ("y", y_label), ("title", title)):
            if val is not None:
                a.labels[k] = val
        a.redraw(rescale_y=True, autoscale=bool(autoscale))
        return {"log_y": a.var_logy.get(), "log_x": a.var_logx.get(),
                "derivative": a.var_deriv.get(), "show_peaks": a.var_peaks.get(),
                "show_residuals": a.var_resid.get(), "labels": dict(a.labels)}

    # -- misc
    def undo(self):
        """Undo the last model change."""
        self.app.undo()

    def status(self):
        """What is shown: file, scan, columns, fit range, model."""
        a = self.app
        d = {"path": a.path, "scans": len(a.scans), "scan": a.scan.name if a.scan else None,
             "columns": dict(zip(("x", "y", "monitor", "error"), a.current_columns())),
             "polarization": {"mode": a.pol_mode(),
                              "pattern": pattern(a.scan) if a.scan is not None else ""},
             "range": dict(zip(("xmin", "xmax"), a.get_range()))}
        d.update(self._params())
        return d

    NAMES = ("open_path", "recent_files", "list_scans", "select_scans", "show_scan",
             "set_columns", "set_polarization", "set_fit_range", "average_scans", "exclude_region",
             "remove_points", "clear_exclusions", "transform_data", "peak_types",
             "estimate", "add_peak", "remove_peak", "reorder_peaks", "clear_model",
             "set_parameter", "cancel_constraints", "set_user_function", "set_corrections",
             "absorption_from_fluorescence", "run_procedure", "stokes_fit",
             "fit", "report", "summation", "add_to_results", "batch_fit", "results_table",
             "results_edit", "results_plot", "results_to_main", "plot_options",
             "save_file", "load_file", "undo", "status")


def _wrap(bridge, method, error):
    """Tool function for the MCP server: same signature and docstring, runs on the GUI
    thread; failures go to Claude as `error` (the SDK's ToolError) with their message."""
    import functools

    @functools.wraps(method)
    def tool(*args, **kw):
        try:
            return bridge.call(lambda: method(*args, **kw))
        except Exception as exc:
            raise error(str(exc)) from exc

    return tool


# ---------------------------------------------------------------- MCP server in the GUI
class GuiServer:
    """The MCP server in a daemon thread; ``url`` once started."""

    def __init__(self, app):
        self.bridge = GuiBridge(app)
        self.tools = GuiTools(app)
        self.url = None

    def start(self):
        if self.url:
            return self.url
        try:  # mcp >= 2
            from mcp.server.mcpserver import MCPServer
            from mcp.server.mcpserver.exceptions import ToolError
        except ImportError:  # mcp 1.x
            from mcp.server.fastmcp import FastMCP as MCPServer
            from mcp.server.fastmcp.exceptions import ToolError
        import logging

        import uvicorn

        server = MCPServer(SERVER, log_level="WARNING")
        for log in ("mcp", "httpx", "uvicorn"):
            logging.getLogger(log).setLevel(logging.WARNING)
        for name in GuiTools.NAMES:
            server.tool()(_wrap(self.bridge, getattr(self.tools, name), ToolError))
        path = f"/{secrets.token_urlsafe(16)}/mcp"
        try:
            web = server.streamable_http_app(streamable_http_path=path)
        except TypeError:  # mcp 1.x: path in the settings
            server.settings.streamable_http_path = path
            web = server.streamable_http_app()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        srv = uvicorn.Server(uvicorn.Config(web, host="127.0.0.1", port=port, log_level="warning",
                                            lifespan="on"))
        threading.Thread(target=srv.run, daemon=True, name="pydiffit-mcp").start()
        self.url = f"http://127.0.0.1:{port}{path}"
        return self.url

    def publish(self, file=None):
        """Start the server and write its address to `file` (only the user can read
        it: the token in the URL is the access key); removed again at exit."""
        import atexit

        file = file or GUI_FILE
        url = self.start()
        fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"url": url, "pid": os.getpid()}, f)
        atexit.register(unpublish, file, url)
        return url


def unpublish(file, url):
    """Remove the address file if it is still the one of this window."""
    try:
        with open(file) as f:
            if json.load(f).get("url") == url:
                os.remove(file)
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------- terminal bridge
def _gui_url(file):
    try:
        with open(file) as f:
            info = json.load(f)
        os.kill(info["pid"], 0)  # still running?
        return info["url"]
    except (OSError, ValueError, KeyError):
        raise RuntimeError("pydiffit is not running: start it (pydiffit or pydiffit.sh), "
                           "then try again") from None


async def _forward(file, name, arguments):
    """One tool call to the running GUI; returns the text of the result."""
    from mcp import ClientSession

    try:
        from mcp.client.streamable_http import streamable_http_client as client
    except ImportError:  # mcp 1.x
        from mcp.client.streamable_http import streamablehttp_client as client
    async with client(_gui_url(file)) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            res = await session.call_tool(name, arguments)
    text = "\n".join(getattr(c, "text", "") for c in res.content)
    if getattr(res, "is_error", getattr(res, "isError", False)):  # mcp 2 / 1
        raise RuntimeError(text)
    return text


def _forwarding_tool(method, file, error):
    """Tool with the signature and docstring of a GuiTools method that runs the call
    in the open pydiffit window."""
    import functools
    import inspect

    sig = inspect.signature(method)

    @functools.wraps(method)
    async def tool(*args, **kw):
        bound = sig.bind(*args, **kw)
        try:
            return await _forward(file, method.__name__, dict(bound.arguments))
        except Exception as exc:
            raise error(str(exc)) from exc

    return tool


def gui_bridge_main(file=None):
    """stdio MCP server for Claude in a terminal: the GUI tools, carried out in the
    pydiffit window that is open (``python -m pydiffit.mcp_server --gui``)."""
    try:  # mcp >= 2
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as MCPServer
        from mcp.server.fastmcp.exceptions import ToolError
    server = MCPServer("pydiffit-gui", instructions=SYSTEM_PROMPT.format(
        types=", ".join(PEAK_TYPES)).replace("mcp__pydiffit__", "mcp__pydiffit-gui__"))
    tools = GuiTools(None)
    for name in GuiTools.NAMES:
        server.tool()(_forwarding_tool(getattr(tools, name), file or GUI_FILE, ToolError))
    server.run()


# ---------------------------------------------------------------- Claude Code process
class AgentRunner(QtCore.QObject):
    """One request at a time to ``claude -p``; the conversation continues with --resume."""

    line = QtCore.Signal(str, str)  # kind (you, claude, tool, info, error), text
    finished = QtCore.Signal()

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.server = getattr(app, "gui_server", None) or GuiServer(app)
        self.session = None
        self.proc = None
        self._buf = b""

    def busy(self):
        return self.proc is not None and self.proc.state() != QtCore.QProcess.NotRunning

    def new_conversation(self):
        self.session = None

    def ask(self, text):
        exe = find_claude()
        if exe is None:
            self.line.emit("error", "Claude Code (claude) not found: install it from "
                                    "https://claude.com/claude-code and log in once.")
            self.finished.emit()
            return
        url = self.server.start()
        cfg = json.dumps({"mcpServers": {SERVER: {"type": "http", "url": url}}})
        args = ["-p", text, "--output-format", "stream-json", "--verbose",
                "--mcp-config", cfg, "--strict-mcp-config",
                "--tools", "", "--allowedTools", f"mcp__{SERVER}",
                "--append-system-prompt",
                SYSTEM_PROMPT.format(types=", ".join(PEAK_TYPES))]
        if self.session:
            args += ["--resume", self.session]
        self.proc = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PATH", os.path.dirname(exe) + os.pathsep + env.value("PATH", ""))
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(os.path.expanduser("~"))
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.readyReadStandardError.connect(
            lambda: self._stderr(bytes(self.proc.readAllStandardError()).decode(errors="replace")))
        self.proc.finished.connect(self._done)
        self._buf = b""
        self.line.emit("you", text)
        self.proc.start(exe, args)

    def stop(self):
        self.app.stop_batch = True
        if self.busy():
            self.proc.kill()
            self.line.emit("info", "stopped")

    def _stderr(self, text):
        text = text.strip()
        if text:
            self.line.emit("error", text)

    def _read(self):
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for raw in lines:
            if raw.strip():
                try:
                    self._event(json.loads(raw))
                except ValueError:
                    self.line.emit("info", raw.decode(errors="replace"))

    def _event(self, ev):
        if ev.get("session_id"):
            self.session = ev["session_id"]
        kind = ev.get("type")
        if kind == "assistant":
            for part in ev.get("message", {}).get("content", []):
                if part.get("type") == "text" and part["text"].strip():
                    self.line.emit("claude", part["text"].strip())
                elif part.get("type") == "tool_use":
                    name = part.get("name", "").replace(f"mcp__{SERVER}__", "")
                    args = ", ".join(f"{k}={v!r}" for k, v in part.get("input", {}).items())
                    self.line.emit("tool", f"{name}({args})")
        elif kind == "user":
            for part in ev.get("message", {}).get("content", []):
                if isinstance(part, dict) and part.get("type") == "tool_result" \
                        and part.get("is_error"):
                    c = part.get("content")
                    text = c if isinstance(c, str) else " ".join(
                        x.get("text", "") for x in c or [] if isinstance(x, dict))
                    self.line.emit("error", text[:500])
        elif kind == "result" and ev.get("is_error"):
            self.line.emit("error", str(ev.get("result") or ev.get("subtype")))

    def _done(self, *a):
        self._read()
        self.finished.emit()

