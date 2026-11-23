"""Ask panel: requests in plain language, carried out in the running GUI by Claude Code.

The GUI serves its actions as MCP tools (streamable HTTP on localhost, a random
token in the URL) from a background thread.  Every tool call is handed to the
GUI thread (GuiBridge), since Core works on widgets.  Claude Code runs as
``claude -p`` (the user's own login, no API key) with only these tools allowed;
follow-up requests resume the same conversation.
"""

import concurrent.futures
import json
import os
import secrets
import shutil
import socket
import threading

import numpy as np
from PySide6 import QtCore

from . import common
from .batch import match_peaks
from .common import BG_NAMES, scan_number
from .models import PEAK_TYPES
from .readers import temperature_columns
from .results import SUM_KEY

SERVER = "pydiffit"
SYSTEM_PROMPT = """You operate pydiffit, a peak fitting program for diffraction scans
(APS POLAR beamline), through its mcp__pydiffit__ tools.  Everything you do is shown
live in the user's window, so work in the GUI with these tools, step by step.
Typical flow: open_path -> list_scans (pick scans by motor, points, title) ->
set_columns if needed -> estimate/fit one scan to check the model -> batch_fit ->
results_plot -> results_to_main -> set_user_function / estimate / fit.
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
    of blocking the GUI in a modal box; forms and questions cannot be answered."""

    def __init__(self, inner):
        self.inner = inner
        self.messages = []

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
        return ""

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
        """Open a data file (SPEC, ASCII, HDF5, FIO) or a scan folder (~ allowed)."""
        a = self.app
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        a.open_path(path)
        return {"scans": len(a.scans)}

    def list_scans(self, first: int = None, last: int = None, metadata_filter: str = ""):
        """Scans with number, name, title, scanned motor (x), detector (y), points and
        mean temperatures, optionally limited to scan numbers first..last.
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
                 "npts": len(next(iter(cols.values()), []))}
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

    def set_columns(self, x: str = None, y: str = None, monitor: str = None):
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

    def show_scan(self, scan: int):
        """Show one scan (by number) in the main window."""
        a = self.app
        a.select_range(str(scan))
        return {"scan": a.scan.name if a.scan else None}

    def set_fit_range(self, xmin: float = None, xmax: float = None):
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

    def estimate(self, npeaks: int = 0, peak_type: str = None, bg_order: int = None,
                 keep_model: bool = False):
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

    def set_parameter(self, name: str, value: float = None, vary: bool = None,
                      min: float = None, max: float = None, expr: str = None):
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

    def set_user_function(self, expression: str, constants: list[float] = None):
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

    # -- batch
    def batch_fit(self, scans: str, start: str = "estimate before each fit", npeaks: int = 0,
                  keep_model: bool = False, average_groups: str = ""):
        """Fit many scans (numbers as in select_scans, e.g. "260,344"), results go to
        the batch results window.  start: "previous result", "same starting
        parameters", "estimate before each fit", "estimate first scan, then previous
        result", "estimate first scan, then same starting parameters".  npeaks: peaks
        per estimate (0 = as found); the peak type is the one of the last estimate.
        Set the model on one scan first (estimate/fit) to use keep_model=True."""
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
            rows = a.run_batch(sel, units, start, int(npeaks), keep_model)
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

    # -- misc
    def undo(self):
        """Undo the last model change."""
        self.app.undo()

    def status(self):
        """What is shown: file, scan, columns, fit range, model."""
        a = self.app
        d = {"path": a.path, "scans": len(a.scans), "scan": a.scan.name if a.scan else None,
             "columns": dict(zip(("x", "y", "monitor", "error"), a.current_columns())),
             "range": dict(zip(("xmin", "xmax"), a.get_range()))}
        d.update(self._params())
        return d

    NAMES = ("open_path", "list_scans", "select_scans", "show_scan", "set_columns",
             "set_fit_range", "peak_types", "estimate", "set_parameter", "set_user_function",
             "fit", "report", "batch_fit", "results_table", "results_plot", "results_to_main",
             "undo", "status")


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


# ---------------------------------------------------------------- Claude Code process
class AgentRunner(QtCore.QObject):
    """One request at a time to ``claude -p``; the conversation continues with --resume."""

    line = QtCore.Signal(str, str)  # kind (you, claude, tool, info, error), text
    finished = QtCore.Signal()

    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.app = app
        self.server = GuiServer(app)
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

