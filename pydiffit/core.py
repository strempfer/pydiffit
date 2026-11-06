"""GUI-independent core of pydiffit.

``Core`` holds the state and all logic of the main window (data, model, fitting,
report, summation, batch runs, plotting with matplotlib) and ``BatchCore`` the logic
of the batch results window.  The Qt interface (gui_qt.py) subclasses them and
provides the widgets.  The logic talks to widgets only through a few duck-typed
objects with Tk-style calls (from the earlier Tk interface), which small Qt
adapters in gui_qt.py implement:

  self.var_<name>.get()/.set()        entry fields and check boxes
  self.cb[k], self.cb_type, ...       combo boxes: .get(), .set(), ["values"]
  self.lst                            scan list: curselection, selection_set/clear, see,
                                      delete, insert, get, size
  self.txt                            report: insert, delete, see
  self.lbl_file, self.lbl_ops         labels: configure(text=...)
  self.fig, self.ax, self.axr, self.canvas, self.toolbar, self.span   matplotlib

and through hooks the GUI implements: set_status, refresh_tree, process_events,
set_busy, bind_escape, select_peak_row, selected_peak, update_recent_menu.
Message boxes, file dialogs, forms and extra windows go through ``set_backend``.
"""

import copy
import csv
import datetime
import json
import os
import re
import sys

import lmfit
import matplotlib
import numpy as np

from . import __version__
from .batch import match_peaks
from .dataops import COMBINE_OPS, average, combine, transform
from .estimate import edge_guess, edge_guesses, find_peak_guesses, power_guess
from .models import (PARAM_SUFFIXES, SHAPE_PARAMS, FitModel, compile_user_function, edge_derivative,
                     peak_suffixes, summation)
from .readers import (
    FIO_EXT,
    Scan,
    HDF5_EXT,
    TEMP_PATTERN,
    get_xy,
    hdf5_tree,
    is_hdf5,
    is_scan_folder_file,
    read_file,
    read_folder,
    temperature_columns,
)

END = "end"
BG_NAMES = ["constant", "linear", "quadratic"]
NONE = "<none>"
METHODS = {"least squares": "leastsq", "max. likelihood (Poisson)": "poisson"}
CHECK, UNCHECK = "\u2611", "\u2610"
QUANTITIES = [("height", "height"), ("center", "center"), ("hwhm", "width (hwhm)"),
              ("shape", "shape"), ("integral", "integral")]
MARKERS = {"height": "o", "center": "s", "hwhm": "^", "shape": "v", "integral": "D"}
LAYOUTS = ("one panel per quantity", "single plot", "single plot, normalized to first good fit")

# platform: macOS uses Command; Linux/Windows use Control.
# PYDIFFIT_PLATFORM=linux can be set to try the non-mac behaviour on a Mac.
IS_MAC = os.environ.get("PYDIFFIT_PLATFORM", sys.platform).startswith("darwin")
SETTINGS_FILE = os.path.expanduser("~/.pydiffit.json")


def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings, f, indent=1)
    except OSError:
        pass


def fmt(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.6g}"


def scan_number(scan, index):
    """SPEC scan number ('#S 63 ...' -> 63), else the trailing digits of an HDF5
    entry name ('scan0063' -> 63), else the 1-based position in the file."""
    parts = scan.name.split()
    if len(parts) > 1 and parts[0] == "#S" and parts[1].isdigit():
        return int(parts[1])
    m = re.search(r"(\d+)\s*$", parts[0] if parts else "")
    return int(m.group(1)) if m else index + 1


def peak_of(name):
    """'p3_hwhm' -> 3, 'bg0' -> None."""
    if name.startswith("p") and "_" in name:
        return int(name[1:].split("_")[0])
    return None


# ------------------------------------------------------------------ GUI backend
class _Backend:
    """Set by the GUI with set_backend(): showerror/showinfo(title, msg),
    askopenfilename/asksaveasfilename/askdirectory(**kw), askstring(title, prompt,
    initialvalue=, parent=), form(master, title, fields, note) -> list or None,
    text_window(master, title, text), batch_window(master, rows, peaks, **kw)."""

    impl = None

    def __getattr__(self, name):
        if _Backend.impl is None:
            raise RuntimeError("no GUI backend set")
        return getattr(_Backend.impl, name)


messagebox = filedialog = simpledialog = _Backend()


def set_backend(impl):
    _Backend.impl = impl


class _FormResult:
    def __init__(self, result):
        self.result = result


def FormDialog(master, title, fields, note=""):  # noqa: N802 (keeps the old call style)
    """fields: (label, default) or (label, (default, choices)); .result is a list of
    strings or None when cancelled."""
    return _FormResult(_Backend.impl.form(master, title, fields, note))


def TextWindow(master, title, text):  # noqa: N802
    return _Backend.impl.text_window(master, title, text)


def BatchWindow(master, rows, peaks=None, raw_rows=None, assignments=None,  # noqa: N802
                title="Batch fit results"):
    return _Backend.impl.batch_window(master, rows, peaks, raw_rows=raw_rows,
                                      assignments=assignments, title=title)


def batch_rows(raw):
    """Rows for a batch results window from the rows of the fits (in list order):
    (rows, track types, assignments).  Fit results get their peaks matched between
    scans (match_peaks); every row gets its 1-based list_position."""
    if any(r.get("_state") for r in raw):
        rows, types, assign = match_peaks(raw)
    else:  # summation results
        rows, types, assign = [dict(r) for r in raw], [], None
    for n, r in enumerate(rows, start=1):
        r["list_position"] = n
    return rows, types, assign


def sort_raw(raw, key, desc=False):
    """Rows of the fits ordered by the value of `key` in the batch rows (peak keys
    after matching); rows without a value last, ties keep their order."""
    rows, _, _ = batch_rows(raw)
    vals = [rows[i].get(key, np.nan) for i in range(len(raw))]

    def rank(i):
        v = vals[i]
        ok = isinstance(v, (int, float)) and np.isfinite(v)
        return (not ok, (-v if desc else v) if ok else 0)

    return [raw[i] for i in sorted(range(len(raw)), key=rank)]


def same_scan(a, b):
    """Two result rows of the same scan: same name and, where known, same file."""
    if a.get("scan") != b.get("scan"):
        return False
    sa, sb = a.get("_source"), b.get("_source")
    return not (sa and sb) or os.path.abspath(sa) == os.path.abspath(sb)


class Core:
    """State and logic of the main window (see module docstring)."""

    def init_state(self):
        self.scans = []
        self.scan = None
        self.path = None
        self.batch_link = None  # (batch window, row dict) shown via a click in batch results
        self.results_window = None  # the one batch fit results window
        self.x = self.y = self.e = self.counts = None
        self.model = FitModel(peaks=[], bg_order=1)
        self.params = self.model.make_params()
        self.undo_stack = []
        self.result = None
        self.mode = None  # None | "addpeak" | "remove"
        self.span_mode = None  # "range" | "exclude"
        self.excluded = []  # list of (x0, x1)
        self.removed = set()  # x values of removed points
        self.ops = {"xexpr": "x", "yexpr": "y", "avg": 0, "op": "none", "other": None}
        self.corr_to_data = False
        self.labels = {"x": "", "y": "", "title": ""}
        self.results_path = None
        self.range_user = False  # True once the user set the fit range explicitly
        self.folder_mode = False  # True: one scan file per scan, path is the folder
        self.show_model = False  # model curve hidden until estimate / add / fit / load
        self.settings = load_settings()
        self.user_cols = set()  # columns (x/y/mon/err) chosen by hand in the dropdowns

    # hooks with harmless defaults
    def process_events(self):
        pass

    def set_busy(self, busy):
        pass

    def bind_escape(self, func):
        pass

    def select_peak_row(self, k):
        pass

    def status_text(self):
        return ""

    def quit_app(self):
        pass

    HISTORY = [
        ("1986", "First routines of the fitting program by Thomas Brückel "
                 "(parameter input and fixing, curve types)."),
        ("1988–1991", "DIFFIT at the Institut Laue-Langevin, Grenoble, for single-crystal "
                      "neutron diffractometer data, by Thomas Brückel and Mary Vrtis."),
        ("20 Aug 1990", "DIFFIT help file, Brückel and Vrtis, ILL."),
        ("14 Mar 1994", "Framework FITFAX and new data input, Brückel and Vrtis."),
        ("Mar 1996", "HASYLAB version, DIFFIT 03/96 by Brückel and Vrtis, linked with "
                     "xSPECTRA (Thorsten Kracht); FIO reader, AUTO_FIT and FITRES."),
        ("1999–2002", "Extensions by Jörg Strempfer: SPEC "
                      "reader (1999), plain ASCII (2001) "
                      "and Igor data (2002)."),
        ("Nov 2026", "pydiffit by Jörg Strempfer, Argonne National Laboratory: Python "
                     "port with interactive model building, Bluesky HDF5, SPEC and FIO "
                     "support, batch fitting with peak matching, plots against temperature "
                     "and metadata."),
        ("Nov 2026", "pydiffit 0.4.0: Qt interface (PySide6) for macOS and Linux."),
        ("Nov 2026", "pydiffit 0.5.0: Qt only (Tk interface removed); batch results can be "
                     "saved and loaded and follow re-fits of a scan; Duplicate peak; "
                     "application icon."),
        ("Nov 2026", "pydiffit 0.6.0: one batch results window with scan list, sorting and "
                     "Add to results; knife-edge type 'edge' with estimate for one or more "
                     "edges; batch runs estimating only the first scan; step for Prev/Next."),
    ]

    def open_help(self, anchor=""):
        import pathlib
        import webbrowser

        page = pathlib.Path(__file__).with_name("help.html")
        url = page.resolve().as_uri() + (f"#{anchor}" if anchor else "")
        if not webbrowser.open(url):
            messagebox.showinfo("Help", f"Open this file in a web browser:\n{page}")

    def ask_open(self):
        p = filedialog.askopenfilename(
            title="Open data file (SPEC, ASCII, HDF5)",
            initialdir=self.start_dir("last_file_dir"),
            filetypes=[("All files", "*"), ("HDF5 / NeXus", "*.h5 *.hdf5 *.hdf *.nxs"),
                       ("FIO (SPECTRA)", "*.fio"),
                       ("SPEC", "*.spec *.spc *.dat"), ("ASCII", "*.dat *.txt *.csv")])
        if not p:
            return
        if is_scan_folder_file(p):
            # one scan per HDF5 file: show the whole folder, select this file
            self.open_folder(os.path.dirname(p), select_path=p)
        else:
            self.open_file(p)

    def ask_open_folder(self):
        d = filedialog.askdirectory(
            title="Open folder of scan files (HDF5 or FIO, one scan per file)",
            initialdir=self.start_dir("last_folder"))
        if d:
            self.open_folder(d)

    def data_dir(self):
        """Folder of the current data (the folder itself in folder mode), else the
        last folder a file was opened from."""
        if self.path:
            d = self.path if self.folder_mode else os.path.dirname(os.path.abspath(self.path))
            if os.path.isdir(d):
                return d
        return self.start_dir("last_file_dir")

    def start_dir(self, key):
        """Folder for a file dialog: the remembered one if it still exists."""
        d = self.settings.get(key)
        while d and not os.path.isdir(d):
            parent = os.path.dirname(d)
            d = parent if parent != d else None
        return d or os.path.expanduser("~")

    def remember(self, kind, path):
        """Store last folder / file location and the recent list in ~/.pydiffit.json."""
        path = os.path.abspath(path)
        if kind == "folder":
            self.settings["last_folder"] = path
        else:
            self.settings["last_file_dir"] = os.path.dirname(path)
        recent = [r for r in self.settings.get("recent", []) if r[1] != path]
        self.settings["recent"] = ([[kind, path]] + recent)[:10]
        save_settings(self.settings)
        self.update_recent_menu()

    def open_recent(self, kind, path):
        if not os.path.exists(path):
            messagebox.showerror("Open recent", f"{path}\nno longer exists.")
            return
        if kind == "folder":
            self.open_folder(path)
        elif kind == "session":
            self.open_session(path)
        else:
            self.open_file(path)

    def open_path(self, path):
        """Start-up argument: a folder, one scan file of a folder, or a file."""
        if os.path.isdir(path):
            self.open_folder(path)
        elif is_scan_folder_file(path):
            self.open_folder(os.path.dirname(os.path.abspath(path)), select_path=path)
        else:
            self.open_file(path)

    def reload(self, quiet=False):
        if not self.path:
            return
        sel = self.lst.curselection()
        cur = self.scans[sel[0]].name if sel else None
        if self.folder_mode:
            self.open_folder(self.path, select_name=cur, quiet=quiet)
        else:
            self.open_file(self.path, keep_selection=sel, quiet=quiet)

    # ---------------------------------------------------------------- follow new scans
    def source_signature(self):
        """Names, sizes and times of the data files: changes when scans are added or
        written.  Cheap (no file is opened), so it can be checked every few seconds."""
        if not self.path:
            return None
        try:
            if self.folder_mode:
                return tuple(sorted((f, os.stat(os.path.join(self.path, f)).st_mtime_ns,
                                     os.stat(os.path.join(self.path, f)).st_size)
                                    for f in os.listdir(self.path)
                                    if f.lower().endswith(HDF5_EXT + FIO_EXT)
                                    and not f.startswith(".")))
            st = os.stat(self.path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def follow_tick(self):
        """Follow new scans (timer of the GUI): when the data files change, reload;
        show the newest new scan and, with 'fit + add', fit it with the current model
        (estimated if there is none) and add it to the batch results."""
        sig = self.source_signature()
        if sig is None or sig == getattr(self, "_follow_sig", None):
            return
        first = getattr(self, "_follow_sig", None) is None
        self._follow_sig = sig
        if first:  # just switched on: remember the current state
            self._follow_known = {(s.name, getattr(s, "path", None)) for s in self.scans}
            return
        known = getattr(self, "_follow_known", set())
        self.reload(quiet=True)
        new = [i for i, s in enumerate(self.scans) if (s.name, getattr(s, "path", None)) not in known]
        self._follow_known = {(s.name, getattr(s, "path", None)) for s in self.scans}
        if not new:
            return
        self.show_scan_index(new[-1])
        msg = f"New scan {self.scan.name}"
        if self.var_follow_fit.get() and self.x is not None:
            if not self.model.peaks:
                self.estimate(quiet=True)
            res = self.do_fit(quiet=True) if self.model.peaks else None
            if res is not None and res.success:
                self.add_to_results()
                msg += f": fitted (chi2_red = {res.redchi:.3g}) and added to the batch results"
            else:
                msg += ": fit failed, not added"
        self.set_status(msg)

    def follow_changed(self, on):
        """Follow switched on or off: forget the old state, check at once."""
        self._follow_sig = None
        if on:
            self.follow_tick()

    def open_file(self, path, keep_selection=None, quiet=False):
        """SPEC, ASCII or multi-entry HDF5 file: all scans in one file."""
        try:
            scans = read_file(path)
        except Exception as exc:
            if quiet:
                self.set_status(f"Read error {path}: {exc}")
            else:
                messagebox.showerror("Read error", f"{path}\n\n{exc}")
            return
        self.folder_mode = False
        self.remember("file", path)
        idx = keep_selection[0] if keep_selection else 0
        self.set_scans(path, scans, os.path.basename(path), idx, reset=not keep_selection)
        self.set_status(f"Read {len(scans)} scan(s) from {path}")

    def open_folder(self, folder, select_path=None, select_name=None, quiet=False):
        """Folder of HDF5 files, one scan per file (APS POLAR / Bluesky).
        SPEC and other files in the folder are ignored; open them with Open file."""
        self.set_busy(True)
        try:
            scans = read_folder(folder)
        except Exception as exc:
            if quiet:
                self.set_status(f"Read error {folder}: {exc}")
            else:
                messagebox.showerror("Read error", f"{folder}\n\n{exc}")
            return
        finally:
            self.set_busy(False)
        if not scans:
            if not quiet:
                messagebox.showinfo("Open folder", f"No HDF5 or FIO scan files found in\n{folder}")
            return
        idx = len(scans) - 1  # newest scan by default
        for i, s in enumerate(scans):
            if (select_path and os.path.abspath(getattr(s, "path", "")) == os.path.abspath(select_path)) or \
                    (select_name and s.name == select_name):
                idx = i
                break
        reloading = select_name is not None and self.folder_mode and self.path == folder
        self.folder_mode = True
        self.remember("folder", folder)
        self.set_scans(folder, scans, f"{os.path.basename(folder)}/  (scan folder)", idx,
                       reset=not reloading)
        skipped = getattr(read_folder, "skipped", [])
        nfio = sum(getattr(sc, "meta", {}).get("format") == "fio"
                   for sc in scans if not hasattr(sc, "_meta"))
        kinds = ", ".join(t for t in (f"{len(scans) - nfio} HDF5" if len(scans) - nfio else "",
                                       f"{nfio} FIO" if nfio else "") if t)
        msg = f"Read {len(scans)} scans ({kinds}) from {folder}"
        if skipped:
            msg += f"; skipped {len(skipped)} file(s) without data"
        self.set_status(msg)

    def set_scans(self, path, scans, label, idx, reset=True):
        if reset:
            self.clear_model()
        self.path = path
        self.scans = scans
        self.lbl_file.configure(text=label)
        self.lst.delete(0, END)
        for s in scans:
            text = s.name
            meta = getattr(s, "_meta", None)  # lazy scans: do not load data here
            title = (meta if meta is not None else s.meta).get("title")
            if title and not self.folder_mode:
                text += f"  {title}"
            self.lst.insert(END, text)
        idx = min(max(idx, 0), len(scans) - 1)
        self.lst.selection_set(idx)
        self.lst.see(idx)
        self.select_scan(reset_columns=reset)

    def inspect_hdf5(self):
        path = getattr(self.scan, "path", None) or self.path
        if not path or not os.path.isfile(path) or not is_hdf5(path):
            messagebox.showinfo("HDF5 tree", "The current scan is not from an HDF5 file.")
            return
        TextWindow(self, f"HDF5 tree: {os.path.basename(path)}", hdf5_tree(path))

    def step_scan(self, d):
        """Prev (d = -1) / Next (d = 1), by the number of scans in the step field."""
        if not self.scans:
            return
        try:
            step = max(1, int(self.var_step.get()))
        except ValueError:
            step = 1
        sel = self.lst.curselection()
        self.show_scan_index((sel[0] if sel else 0) + d * step)

    def show_scan_index(self, i):
        i = min(max(i, 0), len(self.scans) - 1)
        self.lst.selection_clear(0, END)
        self.lst.selection_set(i)
        self.lst.see(i)
        self.select_scan()

    def select_range(self):
        """Select scans start..stop (inclusive) every step, by scan number, e.g. for a
        batch fit of 863 to 905 step 6."""
        try:
            a = int(self.var_rsel[0].get())
            b = int(self.var_rsel[1].get() or a)
            step = abs(int(self.var_rsel[2].get() or 1)) or 1
        except ValueError:
            messagebox.showinfo("Select scans", "Give scan numbers: from, to and step.")
            return
        if b < a:
            a, b = b, a
        wanted = list(range(a, b + 1, step))
        index = {scan_number(sc, i): i for i, sc in enumerate(self.scans)}
        found = [index[n] for n in wanted if n in index]
        missing = [n for n in wanted if n not in index]
        self.lst.selection_clear(0, END)
        for i in found:
            self.lst.selection_set(i)
        if found:
            self.lst.see(found[0])
            self.lst.activate(found[0])
        msg = f"Selected {len(found)} scans ({a} to {b}, step {step})"
        if missing:
            msg += f"; not in file: {', '.join(map(str, missing[:10]))}" + \
                   (" ..." if len(missing) > 10 else "")
        msg += ". Press 'Batch run' to fit or sum them." if len(found) > 1 else ""
        self.set_status(msg)
        return found

    def select_scan(self, reset_columns=False):
        sel = self.lst.curselection()
        if not sel:
            return
        scan = self.scans[sel[0]]
        old = {k: c.get() for k, c in self.cb.items()}
        labels = scan.labels()
        self.cb["x"]["values"] = labels
        self.cb["y"]["values"] = labels
        self.cb["mon"]["values"] = [NONE] + labels
        self.cb["err"]["values"] = [NONE] + labels
        defaults = {"x": scan.default_x, "y": scan.default_y,
                    "mon": scan.default_mon or NONE,
                    "err": scan.meta.get("error_column", NONE)}
        # Columns follow each scan's own defaults (Bluesky hints: scanned motor,
        # detector, monitor) unless chosen by hand; hand-picked columns are kept as
        # long as the scan has them.  x always follows when the scanned motor changes.
        if reset_columns:
            self.user_cols = set()
        new_motor = scan.default_x != getattr(self, "_last_default_x", scan.default_x)
        self._last_default_x = scan.default_x
        for k, c in self.cb.items():
            keep = old[k] if k in self.user_cols and old[k] in c["values"] else None
            if k == "x" and keep and (new_motor or np.ptp(scan.columns[keep]) == 0):
                keep = None  # different scanned motor, or the kept column does not move
            c.set(keep or defaults[k])
        if scan is not self.scan:
            self.removed = set()
        self.scan = scan
        self.load_xy(keep_range=not reset_columns)

    def column_chosen(self, key):
        """Column picked by hand in a dropdown: keep it for the following scans."""
        self.user_cols.add(key)
        self.load_xy()

    def current_columns(self):
        mon = self.cb["mon"].get()
        err = self.cb["err"].get()
        return (self.cb["x"].get(), self.cb["y"].get(),
                None if mon in ("", NONE) else mon, None if err in ("", NONE) else err)

    def _float(self, var, default):
        try:
            return float(var.get())
        except ValueError:
            var.set(str(default))
            return default

    def scan_data(self, scan):
        """x, y, err, counts for a scan with the current columns, weighting,
        data operations and data corrections applied."""
        xc, yc, mc, ec = self.current_columns()
        x, y, e, counts = get_xy(scan, xc, yc, mc, ec, self._float(self.var_norm, 1.0),
                                 self._float(self.var_wa, 1.0), self._float(self.var_wb, 0.0),
                                 return_counts=True)
        ops = self.ops
        modified = False
        if ops["op"] != "none" and ops["other"] is not None and ops["other"] < len(self.scans):
            b = get_xy(self.scans[ops["other"]], xc, yc, mc, ec,
                       self._float(self.var_norm, 1.0), self._float(self.var_wa, 1.0),
                       self._float(self.var_wb, 0.0))
            x, y, e = combine((x, y, e), b, ops["op"])
            modified = True
        if ops["xexpr"].strip() not in ("", "x") or ops["yexpr"].strip() not in ("", "y"):
            x, y, e = transform(x, y, e, ops["xexpr"], ops["yexpr"])
            modified = modified or ops["yexpr"].strip() not in ("", "y")
        if ops["avg"]:
            x, y, e = average(x, y, e, ops["avg"])
            modified = True
        if self.corr_to_data and self.model.corr.active():
            f = self.model.corr.factor(x)
            y, e = y / f, e / f
            modified = True
        if modified or len(counts) != len(x):
            counts = None
        return x, y, e, counts

    def load_xy(self, keep_range=True):
        if self.scan is None:
            return
        try:
            self.x, self.y, self.e, self.counts = self.scan_data(self.scan)
        except Exception as exc:
            messagebox.showerror("Data error", str(exc))
            return
        if len(self.x) == 0:
            self.set_status("no valid points")
            return
        self.update_ops_label()
        xmin, xmax = self.get_range()
        inside = xmin is not None and np.sum((self.x >= xmin) & (self.x <= xmax)) >= 5
        if not keep_range or not inside or not self.range_user:
            self.full_range(draw=False)
        self.result = None
        self.redraw(autoscale=True)

    def update_ops_label(self):
        o = self.ops
        parts = []
        if o["xexpr"].strip() not in ("", "x"):
            parts.append(f"x -> {o['xexpr']}")
        if o["yexpr"].strip() not in ("", "y"):
            parts.append(f"y -> {o['yexpr']}")
        if o["avg"]:
            parts.append(f"averaged to {o['avg']} pts")
        if o["op"] != "none" and o["other"] is not None:
            parts.append(f"{o['op']} {self.scans[o['other']].name}")
        if self.corr_to_data and self.model.corr.active():
            parts.append("corrections applied to data")
        self.lbl_ops.configure(text=("Data modified: " + "; ".join(parts)) if parts else "")

    def get_range(self):
        try:
            return float(self.var_xmin.get()), float(self.var_xmax.get())
        except ValueError:
            return None, None

    def full_range(self, draw=True):
        if self.x is None:
            return
        self.var_xmin.set(f"{self.x.min():.12g}")  # full precision: keep end points
        self.var_xmax.set(f"{self.x.max():.12g}")
        self.range_user = False
        self.change_range(draw)

    def change_range(self, draw=True):
        xmin, xmax = self.get_range()
        if xmin is None:
            return
        if xmin > xmax:
            self.var_xmin.set(fmt(xmax))
            self.var_xmax.set(fmt(xmin))
            xmin, xmax = xmax, xmin
        self.model.xl = xmin
        if draw:
            self.redraw()

    def user_range(self):
        self.range_user = True
        self.change_range()

    def start_span(self, mode):
        self.mode = None
        self.span_mode = mode
        self.span.set_active(True)
        what = "fit range" if mode == "range" else "region to EXCLUDE"
        self.set_status(f"Drag horizontally on the upper plot to select the {what}.")

    def on_span(self, x0, x1):
        self.span.set_active(False)
        if x1 == x0:
            return
        lo, hi = min(x0, x1), max(x0, x1)
        if self.span_mode == "exclude":
            self.excluded.append((lo, hi))
            self.set_status(f"Excluded {fmt(lo)} .. {fmt(hi)}")
            self.redraw()
        else:
            self.var_xmin.set(fmt(lo))
            self.var_xmax.set(fmt(hi))
            self.user_range()
            self.set_status("Fit range set (kept for following scans; 'Full' resets).")
        self.span_mode = None

    def start_remove(self):
        self.span.set_active(False)
        self.mode = "remove"
        self.set_status("Click on points to remove / restore them. Press Esc or click "
                        "outside the plot to stop.")
        self.bind_escape(self.stop_mode)

    def stop_mode(self):
        self.mode = None
        self.set_status("")

    def clear_exclusions(self):
        self.excluded = []
        self.removed = set()
        self.redraw()

    def mask(self):
        """Points used in the fit: inside the range, not excluded or removed."""
        if self.x is None:
            return None
        xmin, xmax = self.get_range()
        if xmin is None:
            m = np.ones_like(self.x, bool)
        else:
            tol = 1e-9 * (abs(xmax - xmin) + abs(xmax) + abs(xmin))
            m = (self.x >= xmin - tol) & (self.x <= xmax + tol)
        for lo, hi in self.excluded:
            m &= ~((self.x >= lo) & (self.x <= hi))
        if self.removed:
            m &= ~np.isin(np.round(self.x, 10), list(self.removed))
        return m

    def push_undo(self):
        self.show_model = True  # any change of the model makes it visible again
        self.undo_stack.append((copy.deepcopy(self.params), list(self.model.peaks)))
        del self.undo_stack[:-30]

    def clear_model(self, data_too=True):
        """Drop peaks and parameter values and hide the model; the old model stays
        on the undo stack.  On a new file or folder (data_too) the fit range,
        excluded regions and removed points are reset as well."""
        if self.model.peaks or any(p.value for p in self.params.values()):
            self.push_undo()
        self.model.peaks = []
        self.params = self.model.make_params()
        self.result = None
        if data_too:
            self.excluded = []
            self.removed = set()
            self.range_user = False
        self.show_model = False
        self.refresh_tree()
        self.txt.delete("1.0", END)

    def clear_model_button(self):
        self.clear_model(data_too=False)
        self.redraw()
        self.set_status("Model cleared (Undo restores it).")

    def undo(self):
        if not self.undo_stack:
            self.set_status("nothing to undo")
            return
        self.show_model = True
        self.params, self.model.peaks = self.undo_stack.pop()
        self.result = None
        self.refresh_tree()
        self.redraw()
        self.set_status("undone")

    def read_hw(self):
        self.model.hw = self._float(self.var_hw, self.model.hw)

    def change_hw(self):
        self.read_hw()
        self.redraw()

    def change_bg(self):
        self.model.bg_order = BG_NAMES.index(self.cb_bg.get())
        self.params = self.model.make_params(self.params)
        self.refresh_tree()
        self.redraw()

    def start_add_peak(self):
        if self.x is None:
            return
        if len(self.model.peaks) >= 10:
            messagebox.showinfo("Limit", "Maximum of 10 peaks (as in diffit).")
            return
        self.span.set_active(False)
        self.mode = "addpeak"
        self.set_status(f"Click on the peak maximum to add a {self.cb_type.get()} peak.")

    def on_click(self, ev):
        if self.toolbar.mode or self.span.active:
            return
        if self.mode == "addpeak" and ev.inaxes is self.ax:
            self.mode = None
            self.add_peak(self.cb_type.get(), ev.xdata, ev.ydata)
        elif self.mode == "remove":
            if ev.inaxes is not self.ax:
                self.stop_mode()
                return
            # nearest point in display coordinates
            pts = self.ax.transData.transform(np.column_stack([self.x, self.y]))
            d = np.hypot(pts[:, 0] - ev.x, pts[:, 1] - ev.y)
            i = int(np.nanargmin(d))
            if d[i] > 15:
                return
            key = round(float(self.x[i]), 10)
            if key in self.removed:
                self.removed.discard(key)
            else:
                self.removed.add(key)
            self.redraw()

    def add_peak(self, kind, center, ytop, hwhm=None, link_to=None, height=None):
        self.push_undo()
        self.model.peaks.append(kind)
        self.params = self.model.make_params(self.params)
        k = len(self.model.peaks)
        bg = float(self.model.background(self.params, np.array([center]))[0])
        if hwhm is None:
            m = self.mask()
            hwhm = 0.05 * np.ptp(self.x[m]) if m.sum() > 1 else 0.1
        self.params[f"p{k}_height"].value = height if height is not None else ytop - bg
        self.params[f"p{k}_center"].value = center
        self.params[f"p{k}_hwhm"].value = hwhm
        if kind == "edge" and height is None and self.x is not None:
            self.edge_start(k, center)
        if kind in ("power", "powerbelow") and height is None and self.x is not None:
            self.apply_power_guess(k, center)
        if link_to:
            self.params[f"p{k}_center"].set(expr=f"p{link_to}_center")
        self.result = None
        self.refresh_tree()
        self.redraw()
        self.set_status(f"Added peak {k} ({kind}).")

    def edge_start(self, k, center):
        """Start values for a knife edge added at `center` (apply_edge_guess)."""
        self.apply_edge_guess(k, center)
        return self.params[f"p{k}_hwhm"].value

    def apply_edge_guess(self, k, center=None):
        """Start values of edge k from the data (estimate.edge_guess): step height
        (negative for a falling edge), center, hwhm and, for a single peak, a flat
        background at the left level.  Fixed or constrained parameters stay."""
        m = self.mask()
        if m.sum() < 3:
            return
        lo, h, c, w = edge_guess(self.x[m], self.y[m], center)
        vals = {f"p{k}_height": h, f"p{k}_center": c, f"p{k}_hwhm": w}
        if len(self.model.peaks) == 1:
            vals.update(bg0=lo, bg1=0.0, bg2=0.0)
        for name, v in vals.items():
            par = self.params[name]
            if par.vary and not par.expr:
                par.value = v

    def apply_power_guess(self, k, center=None):
        """Start values of power law k from the data (estimate.power_guess): c on a
        grid (or the clicked x), exponent and height from the log-log line; for a
        single peak the background starts at zero.  Returns False if not possible."""
        m = self.mask()
        kind = self.model.peaks[k - 1]
        g = power_guess(self.x[m], self.y[m], below=kind == "powerbelow", center=center,
                        err=self.e[m])
        if g is None:
            return False
        vals = dict(zip((f"p{k}_height", f"p{k}_center", f"p{k}_hwhm"), g))
        if len(self.model.peaks) == 1:
            vals.update(bg0=0.0, bg1=0.0, bg2=0.0)
        for name, v in vals.items():
            par = self.params[name]
            if par.vary and not par.expr:
                par.value = v
        return True

    def add_component(self):
        """Second component at the position of the selected peak, e.g. a broad
        diffuse peak under a narrow Bragg peak.  The new one is 5x broader and 10x
        lower, its center optionally constrained to the selected peak."""
        k = self.selected_peak()
        if k is None:
            if len(self.model.peaks) == 1:
                k = 1
            else:
                messagebox.showinfo("Add component", "Select the peak in the peak list first.")
                return
        if len(self.model.peaks) >= 10:
            messagebox.showinfo("Limit", "Maximum of 10 peaks (as in diffit).")
            return
        p = self.params
        h, c, w = (p[f"p{k}_{s}"].value for s in PARAM_SUFFIXES)
        self.add_peak(self.cb_type.get(), c, None, hwhm=5 * abs(w), height=0.1 * h,
                      link_to=k if self.var_link.get() else None)

    def duplicate_peak(self):
        """New last peak with the type and parameters of the selected peak (values,
        fixed/free, limits and constraints)."""
        k = self.selected_peak()
        if k is None:
            if len(self.model.peaks) == 1:
                k = 1
            else:
                messagebox.showinfo("Duplicate peak", "Select the peak in the peak list first.")
                return
        if len(self.model.peaks) >= 10:
            messagebox.showinfo("Limit", "Maximum of 10 peaks (as in diffit).")
            return
        self.push_undo()
        self.model.peaks.append(self.model.peaks[k - 1])
        self.params = self.model.make_params(self.params)
        n = len(self.model.peaks)
        for sfx in peak_suffixes(self.params, k):
            o = self.params[f"p{k}_{sfx}"]
            self.params[f"p{n}_{sfx}"].set(value=o.value, min=o.min, max=o.max, vary=o.vary,
                                           expr=o.expr or "")
        self.result = None
        self.refresh_tree()
        self.select_peak_row(n)
        self.redraw()
        self.set_status(f"Peak {n} is a copy of peak {k} ({self.model.peaks[k - 1]}).")

    def set_type_selected(self):
        k = self.selected_peak()
        if k is None:
            messagebox.showinfo("Set type", "Select a peak in the peak list first.")
            return
        self.set_peak_type(k, self.cb_type.get())

    def set_peak_type(self, k, kind):
        self.push_undo()
        self.model.peaks[k - 1] = kind
        self.params = self.model.make_params(self.params)
        self.result = None
        self.refresh_tree()
        self.redraw()

    def remove_peak(self):
        k = self.selected_peak()
        if k is None:
            messagebox.showinfo("Remove peak", "Select a peak in the peak list first.")
            return
        self.push_undo()
        n = len(self.model.peaks)
        order = [j for j in range(1, n + 1) if j != k] + [k]
        self.params = self.model.reorder(self.params, order)
        self.model.peaks.pop()
        # drop constraints pointing at the removed peak
        for name, par in self.params.items():
            if par.expr and f"p{n}_" in par.expr:
                par.set(expr="", vary=True)
        self.params = self.model.make_params(self.params)
        self.result = None
        self.refresh_tree()
        self.redraw()

    def move_peak(self, d):
        k = self.selected_peak()
        n = len(self.model.peaks)
        if k is None or not 1 <= k + d <= n:
            return
        order = list(range(1, n + 1))
        order[k - 1], order[k - 1 + d] = order[k - 1 + d], order[k - 1]
        self.apply_order(order)
        self.select_peak_row(k + d)

    def apply_order(self, order):
        self.push_undo()
        self.params = self.model.reorder(self.params, order)
        self.refresh_tree()
        self.redraw()

    def reorder_dialog(self):
        n = len(self.model.peaks)
        if n < 2:
            return
        s = simpledialog.askstring("Reorder peaks",
                                   f"New order of the {n} peaks, e.g. '{' '.join(str(i) for i in range(n, 0, -1))}':",
                                   parent=self)
        if not s:
            return
        try:
            order = [int(v) for v in s.replace(",", " ").split()]
            assert sorted(order) == list(range(1, n + 1))
        except Exception:
            messagebox.showerror("Reorder", "Give each peak number exactly once.")
            return
        self.apply_order(order)

    def estimate(self, quiet=False, n=None, keep=None):
        if self.x is None:
            return
        m = self.mask()
        if m.sum() < 3:
            if not quiet:
                messagebox.showinfo("Estimate", "Fewer than 3 points in the fit range.")
            return
        if n is None:
            try:
                n = int(self.var_nest.get())
            except ValueError:
                n = 0
        kind = self.cb_type.get()
        self.push_undo()
        keep = self.var_keep.get() if keep is None else keep
        if keep and self.model.peaks:
            # diffit ES -N: keep current peaks and values, adjust the number
            cur = len(self.model.peaks)
            if n <= 0:
                n = cur
            if n < cur:
                self.model.peaks = self.model.peaks[:n]
                self.params = self.model.make_params(self.params)
            elif n > cur:
                resid = self.y[m] - self.model.evaluate(self.params, self.x[m])
                _, guesses = find_peak_guesses(self.x[m], resid, n - cur, err=self.e[m])
                for h, c, w in guesses[: n - cur]:
                    self.model.peaks.append(kind)
                    self.params = self.model.make_params(self.params)
                    k = len(self.model.peaks)
                    self.params[f"p{k}_height"].value = h
                    self.params[f"p{k}_center"].value = c
                    self.params[f"p{k}_hwhm"].value = w
        elif kind in ("power", "powerbelow"):  # power law, e.g. intensity vs T
            self.model.peaks = [kind]
            self.params = self.model.make_params()
            if not self.apply_power_guess(1):
                self.set_status("Estimate: no power law found (needs 3 positive points).")
                return
        elif kind == "edge":  # knife-edge scan: steps, estimated as steps
            lo, guesses = edge_guesses(self.x[m], self.y[m], n, err=self.e[m])
            if not guesses:
                self.set_status("Estimate: no edge found.")
                return
            self.model.peaks = ["edge"] * min(len(guesses), 10)
            self.params = self.model.make_params()
            self.params["bg0"].value = lo
            for k, (h, c, w) in enumerate(guesses[:10], start=1):
                self.params[f"p{k}_height"].value = h
                self.params[f"p{k}_center"].value = c
                self.params[f"p{k}_hwhm"].value = w
        else:
            (b0, slope), guesses = find_peak_guesses(self.x[m], self.y[m], n, err=self.e[m])
            old_types = list(self.model.peaks)
            self.model.peaks = [old_types[i] if i < len(old_types) else kind
                                for i in range(min(len(guesses), 10))]
            self.params = self.model.make_params()
            self.params["bg0"].value = b0
            if self.model.bg_order >= 1:
                self.params["bg1"].value = slope
            for k, (h, c, w) in enumerate(guesses[:10], start=1):
                self.params[f"p{k}_height"].value = h
                self.params[f"p{k}_center"].value = c
                self.params[f"p{k}_hwhm"].value = w
        self.result = None
        self.refresh_tree()
        self.redraw()
        self.set_status(f"Estimated: {len(self.model.peaks)} peak(s).")

    def cancel_constraints(self):
        self.push_undo()
        for p in self.params.values():
            if p.expr:
                p.set(expr="", vary=True)
        self.refresh_tree()

    def toggle_vary(self, name, state=None):
        p = self.params[name]
        self.push_undo()
        new = (not p.vary or bool(p.expr)) if state is None else state
        p.set(expr="") if p.expr else None
        p.vary = new
        self.refresh_tree()

    def set_vary_group(self, suffix, state):
        self.push_undo()
        for name, p in self.params.items():
            if (suffix == "all" or name.endswith(suffix)) and not p.expr:
                if name.startswith("bg") and int(name[2]) > self.model.bg_order:
                    continue
                p.vary = state
        self.refresh_tree()

    def set_bg_vary(self, state):
        self.push_undo()
        for i in range(self.model.bg_order + 1):
            p = self.params[f"bg{i}"]
            if not p.expr:
                p.vary = state
        self.refresh_tree()

    def clear_bounds(self, name):
        self.params[name].set(min=-np.inf, max=np.inf)
        self.refresh_tree()

    def ask_expr(self, name, initial=None):
        ex = simpledialog.askstring(
            f"Constraint for {name}", f"{name}:  expression of other parameters\n"
            "(e.g. p1_center + 0.1, 2*p1_hwhm, p1_height*0.5 + 3; empty removes)",
            initialvalue=initial if initial is not None else (self.params[name].expr or ""),
            parent=self)
        if ex is not None:
            self.set_expr(name, ex)

    PARAM_NAME = re.compile(r"\b(?:p\d+_(?:height|center|hwhm)|bg\d)\b")

    def constraint_cycle(self, name, ex):
        """Parameter chain if ``name = ex`` would make name depend on itself."""
        deps = {n: set(self.PARAM_NAME.findall(par.expr or ""))
                for n, par in self.params.items()}
        deps[name] = set(self.PARAM_NAME.findall(ex))
        stack = [(d, [name, d]) for d in deps[name]]
        seen = set()
        while stack:
            cur, path = stack.pop()
            if cur == name:
                return path
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend((d, path + [d]) for d in deps.get(cur, ()))
        return None

    def set_expr(self, name, ex):
        ex = ex.strip()
        # accept a full equation 'p2_center = p1_center + 0.1' (but not '==')
        m = re.match(r"^([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", ex)
        if m:
            if m.group(1) not in self.params:
                messagebox.showerror("Invalid constraint", f"Unknown parameter '{m.group(1)}'.")
                return
            name, ex = m.group(1), m.group(2).strip()
        unknown = [w for w in set(re.findall(r"\b[A-Za-z_]\w*\b", ex))
                   if re.fullmatch(r"p\d+_\w+|bg\d", w) and w not in self.params]
        if unknown:
            messagebox.showerror("Invalid constraint",
                                 f"Unknown parameter(s): {', '.join(sorted(unknown))}.")
            return
        cycle = self.constraint_cycle(name, ex) if ex else None
        if cycle:
            if len(cycle) == 2:
                msg = f"{name} cannot depend on itself."
            else:
                msg = ("This would make a circular constraint:\n" + " depends on ".join(cycle)
                       + f"\n\nRemove the constraint of {cycle[1]} first, or constrain the "
                       "other parameter instead.")
            messagebox.showerror("Invalid constraint", msg)
            return
        self.push_undo()
        p = self.params[name]
        try:
            if ex:
                p.set(expr=ex)
                self.params.update_constraints()
            else:
                p.set(expr="")
                p.vary = True
        except RecursionError:
            p.set(expr="")
            messagebox.showerror("Invalid constraint", "The constraint refers back to itself.")
        except Exception as exc:
            p.set(expr="")
            messagebox.showerror("Invalid expression", str(exc))
        self.refresh_tree()
        self.redraw()

    def lunch_reminder(self, now=None):
        """First FIT pressed between 12:00 and 12:30: a reminder, once a day (after
        DIFFIT's ZE command)."""
        now = now or datetime.datetime.now()
        if now.hour == 12 and now.minute < 30 and getattr(self, "_lunch_day", None) != now.date():
            self._lunch_day = now.date()
            messagebox.showinfo("pydiffit", "Lunch time!")

    def do_fit(self, quiet=False):
        if self.x is None:
            return None
        if not quiet:
            self.lunch_reminder()
        self.read_hw()
        self.change_range(draw=False)
        m = self.mask()
        nvary = sum(p.vary and not p.expr for p in self.params.values())
        if nvary == 0:
            if not quiet:
                messagebox.showinfo("Fit", "All parameters are fixed.")
            return None
        if m.sum() <= nvary:
            if not quiet:
                messagebox.showerror("Fit", "Not enough points in the fit range.")
            return None
        method = METHODS[self.cb_method.get()]
        if method == "poisson" and self.counts is None:
            if not quiet:
                messagebox.showerror(
                    "Fit", "Maximum likelihood needs raw counts: not possible after "
                    "combining, transforming or averaging data (as in diffit).")
            return None
        self.push_undo()
        try:
            res = self.model.fit(self.params, self.x[m], self.y[m], self.e[m], method=method,
                                 max_nfev=self._float(self.var_maxfev, 2000),
                                 counts=None if self.counts is None else self.counts[m])
        except Exception as exc:
            self.undo_stack.pop()
            if not quiet:
                messagebox.showerror("Fit failed", str(exc))
            return None
        self.result = res
        self.params = res.params
        self.refresh_tree()
        self.show_report()
        self.redraw(rescale_y=True)
        nwarn = len(self.fit_warnings())
        self.set_status(f"Fit done: reduced chi2 = {res.redchi:.4g}, {res.nfev} evaluations"
                        + (f"  ({nwarn} warning{'s' * (nwarn > 1)}, see report)" if nwarn else ""))
        self.update_batch_row()
        return res

    def update_batch_row(self):
        """After a fit of the scan last shown from a batch results window, put the
        new fit into that window (its row is replaced, peaks are matched again)."""
        link = getattr(self, "batch_link", None)
        if not link or self.scan is None:
            return
        win, row = link
        index = self.scans.index(self.scan) if self.scan in self.scans else None
        i = win.row_index(row) if win.is_open() else None
        if i is None or index != row.get("list_index"):
            return
        new_row = self.result_row(self.scan, index)
        new = win.replace_row(i, new_row)
        self.batch_link = (new, new_row)
        self.set_status(f"Batch results updated for {self.scan.name}")

    def fit_results_window(self):
        win = self.results_window
        return win if win is not None and win.is_open() else None

    def merge_rows(self, new_rows, sort=None, select=None):
        """Put fit results into the one batch results window: a row of a scan that is
        there already is replaced, other rows are added; their place follows the
        window's sorting (scan number by default), or the end in a hand-made order.
        Without a window a new one is opened, sorted by `sort` (key, descending)."""
        win = self.fit_results_window()
        if win is None:
            key, desc = sort or ("scan_number", False)
            raw = sort_raw(new_rows, key, desc) if key else list(new_rows)
            rows, types, assign = batch_rows(raw)
            win = BatchWindow(self, rows, types, raw_rows=raw, assignments=assign)
            win.set_sort_state(key, desc)
            if select is not None and win.row_index(select) is not None:
                win.select_list_row(win.row_index(select))
        else:
            raw = list(win.raw_rows)
            for r in new_rows:
                j = next((k for k, o in enumerate(raw) if same_scan(o, r)), None)
                if j is None:
                    raw.append(r)
                else:
                    raw[j] = r
            win = win.set_rows(raw, select=select)
        self.results_window = win
        return win

    def add_to_results(self):
        """Put the fit of the current scan into the batch results, as a batch run
        does (merge_rows)."""
        if self.scan is None or self.x is None:
            return
        if self.result is None:
            messagebox.showinfo("Add to results", "Fit the scan first.")
            return
        row = self.result_row(self.scan, self.scans.index(self.scan))
        old = self.fit_results_window()
        replaced = old is not None and any(same_scan(r, row) for r in old.raw_rows)
        win = self.merge_rows([row], select=row)
        self.batch_link = (win, row)
        self.set_status(f"{'Replaced' if replaced else 'Added'} {self.scan.name} in the batch "
                        f"results (row {win.row_index(row) + 1} of {len(win.raw_rows)})")

    def add_derived_scan(self, scan):
        """Put a scan made from results (batch window: Send to main window) at the end
        of the scan list and show it with an empty model, e.g. to fit a power law to
        an intensity against temperature.  Reload or opening data drops it again."""
        self.clear_model(data_too=True)  # the old model stays on the undo stack
        self.scans.append(scan)
        self.lst.insert(END, scan.name)
        self.user_cols = set()
        self.show_scan_index(len(self.scans) - 1)
        self.redraw(autoscale=True)
        self.set_status(f"Added '{scan.name}' to the scan list: choose a type and fit it")

    def find_scan(self, row):
        """Index in the scan list of the scan a batch row belongs to, or None.  The
        scan is recognized by its name (and its file in folder mode), so saved
        results find their scans again when the same data are loaded."""
        def same(scan):
            if scan.name != row.get("scan"):
                return False
            src = getattr(scan, "path", None)
            return not (src and row.get("_source")) or \
                os.path.abspath(src) == os.path.abspath(row["_source"])

        i = row.get("list_index")
        if isinstance(i, int) and 0 <= i < len(self.scans) and same(self.scans[i]):
            return i
        return next((j for j, sc in enumerate(self.scans) if same(sc)), None)

    def load_batch_results(self, path=None):
        """Open saved batch results (BatchCore.save_results).  If none of their scans
        is in the loaded data, the data they came from are opened (if they exist)."""
        p = path or filedialog.askopenfilename(
            title="Load batch results", initialdir=self.data_dir(),
            filetypes=[("pydiffit batch results", "*.json"), ("All files", "*")])
        if not p:
            return None
        try:
            with open(p) as f:
                st = json.load(f)
            rows = st["rows"]
            assert st.get("pydiffit_batch") and rows
        except Exception:
            messagebox.showerror("Load batch results", f"{p}\n\nis not a pydiffit batch results file.")
            return None
        src = st.get("source")
        if src and os.path.exists(src) and not any(self.find_scan(r) is not None for r in rows):
            if st.get("folder_mode"):
                self.open_folder(src)
            else:
                self.open_file(src)
            self.process_events()
        if any(r.get("_state") for r in rows):  # fit results: into the one window
            win = self.merge_rows(rows, sort=(st.get("sort", "scan_number"),
                                              st.get("sort_desc", False)))
        else:
            matched, _, _ = batch_rows(rows)
            win = BatchWindow(self, matched, [], raw_rows=rows,
                              title=st.get("title") or "Batch summation results")
        found = sum(self.find_scan(r) is not None for r in rows)
        self.set_status(f"Loaded batch results from {p}: {found} of {len(rows)} scans "
                        "found in the loaded data")
        return win

    @staticmethod
    def pm(par, value=None, err=None):
        """'value±error' with '*' for fixed and '=' for constrained parameters."""
        v = par.value if value is None else value
        e = par.stderr if err is None else err
        txt = f"{v:.6g}" + (f"±{e:.2g}" if e is not None and np.isfinite(e) and e > 0 else "")
        if par is not None and par.expr:
            txt += "="
        elif par is not None and not par.vary:
            txt += "*"
        return txt

    NO_WIDTH = ("power", "powerbelow", "ba", "uf", "harm", "harmc")  # w is not a width

    def fit_warnings(self):
        """Signs that the last fit is not trustworthy, as short texts for the report."""
        r = self.result
        if r is None:
            return []
        out = []
        if not r.success:
            out.append(f"fit did not converge: {r.message}")
        P = self.params
        free = [n for n, p in P.items() if p.vary and not p.expr]
        if not getattr(r, "errorbars", True):
            out.append("errors could not be estimated: some parameters are not determined "
                       "by the data (too many peaks, or a parameter at a limit?)")
        at_limit = []
        for n in free:
            p = P[n]
            for b in (p.min, p.max):
                if np.isfinite(b) and abs(p.value - b) <= 1e-6 * max(1.0, abs(b)):
                    at_limit.append(f"{n} = {fmt(b)}")
        if at_limit:
            out.append("at a limit: " + ", ".join(at_limit))
        m = self.mask()
        xs = np.sort(self.x[m])
        if len(xs) > 1:
            dx = float(np.median(np.diff(xs)))
            narrow = [f"p{k}_hwhm = {fmt(P[f'p{k}_hwhm'].value)}"
                      for k, kind in enumerate(self.model.peaks, start=1)
                      if kind not in self.NO_WIDTH and abs(P[f"p{k}_hwhm"].value) < 0.5 * dx]
            if narrow:
                out.append(f"width below half the point spacing ({fmt(dx / 2)}), not "
                           "determined: " + ", ".join(narrow))
        loose = [n for n in free if P[n].stderr is not None and np.isfinite(P[n].stderr)
                 and P[n].value != 0 and P[n].stderr > abs(P[n].value)
                 and not n.startswith("bg")]
        if loose:
            out.append("error larger than the value: " + ", ".join(loose))
        full = set()
        for n in free:
            for other, cval in (P[n].correl or {}).items():
                if abs(cval) > 0.99:
                    full.add("/".join(sorted((n, other))))
        if full:
            out.append("almost fully correlated (> 0.99): " + ", ".join(sorted(full)))
        return out

    def report_text(self, with_header=True):
        """Fit results: peak table first (center, height, width, integral with
        errors), then background, statistics and strong correlations."""
        lines = []
        if with_header and self.scan is not None:
            lines.append(f"file: {self.path}")
            lines.append(f"scan: {self.scan.name}")
            xc, yc, mc, ec = self.current_columns()
            lines.append(f"x={xc}  y={yc}  mon={mc}  err={ec}")
        if self.result is not None:
            r = self.result
            m = self.mask()
            w = 1 / self.e[m] ** 2
            f = self.model.evaluate(self.params, self.x[m])
            rw = np.sqrt(np.sum(w * (self.y[m] - f) ** 2) / np.sum(w * self.y[m] ** 2))
            lines.append(f"chi2_red = {r.redchi:.5g}   Rw = {100 * rw:.3g}%   npts = {r.ndata}"
                         f"   nvary = {r.nvarys}   {self.cb_method.get()}")
            lines += [f"! {w}" for w in self.fit_warnings()]
        elif self.model.peaks:
            lines.append("(not fitted: start values)")
        P = self.params
        if self.model.peaks:
            lines.append(f"{'pk':<3}{'type':<11}{'center':<22}{'height':<20}{'hwhm':<20}"
                         f"{'fwhm':<11}integral")
            ints = self.model.integrals(P)
            for k, kind in enumerate(self.model.peaks, start=1):
                c, h, wd = P[f"p{k}_center"], P[f"p{k}_height"], P[f"p{k}_hwhm"]
                val, err = ints[k - 1]
                integ = f"{val:.6g}" + (f"±{err:.2g}" if np.isfinite(err) else "") \
                    if np.isfinite(val) else "-"
                fwhm = "-" if kind in self.NO_WIDTH else f"{2 * wd.value:.4g}"
                lines.append(f"{k:<3}{kind:<11}{self.pm(c):<22}{self.pm(h):<20}{self.pm(wd):<20}"
                             f"{fwhm:<11}{integ}")
            shapes = [f"p{k} {SHAPE_PARAMS[kind][0]} = {self.pm(P[f'p{k}_shape'])}"
                      for k, kind in enumerate(self.model.peaks, start=1) if kind in SHAPE_PARAMS]
            if shapes:
                lines.append("shape: " + ",  ".join(shapes))
        bg = [f"bg{i} = {self.pm(P[f'bg{i}'])}" for i in range(self.model.bg_order + 1)]
        lines.append("background: " + ",  ".join(bg) + f"   (in powers of x - xl, xl = {fmt(self.model.xl)})")
        xmin, xmax = self.get_range()
        lines.append(f"range {fmt(xmin)} .. {fmt(xmax)}   excluded regions {len(self.excluded)}"
                     f"   removed points {len(self.removed)}   resolution HWHM {fmt(self.model.hw)}")
        if self.result is not None:
            corr = []
            done = set()
            for name, p in P.items():
                for other, cval in (p.correl or {}).items():
                    key = tuple(sorted((name, other)))
                    if abs(cval) > 0.7 and key not in done:
                        done.add(key)
                        corr.append(f"{key[0]}/{key[1]} {cval:+.2f}")
            if corr:
                lines.append("correlations > 0.7: " + ", ".join(corr))
        constrained = [f"{n} = {p.expr}" for n, p in P.items() if p.expr]
        if constrained:
            lines.append("constraints: " + ";  ".join(constrained))
        lines.append("* fixed   = constrained")
        return "\n".join(lines)

    def data_table(self, with_peaks=True):
        """x, y, err, fit, background, residual (and peaks) for the fitted points."""
        m = self.mask()
        x = self.x[m]
        cols = [("x", x), ("y", self.y[m]), ("err", self.e[m])]
        if self.model.peaks or self.result is not None:
            fit = self.model.evaluate(self.params, x)
            cols += [("fit", fit), ("background", self.model.background(self.params, x) + 0 * x),
                     ("(y-fit)/err", (self.y[m] - fit) / self.e[m])]
            if with_peaks:
                for k, kind in enumerate(self.model.peaks):
                    cols.append((f"p{k + 1}_{kind}", self.model.peak_curve(k, self.params, x)))
        head = "".join(f"{n:>15}" for n, _ in cols)
        rows = ["".join(f"{v:>15.7g}" for v in vals) for vals in zip(*(c for _, c in cols))]
        return head + "\n" + "\n".join(rows)

    def long_listing(self):
        """diffit LR SL: report plus the data table, in a window (copy / save)."""
        if self.x is None:
            return
        text = self.report_text() + "\n\n" + self.data_table()
        TextWindow(self, f"Long listing: {self.scan.name if self.scan else ''}", text)

    def show_report(self, extra=""):
        self.txt.delete("1.0", END)
        self.txt.insert("1.0", self.report_text(with_header=False) + extra)

    def redraw(self, autoscale=False, rescale_y=False):
        """autoscale: new data, fit x and y to the data.  rescale_y: keep the x view
        but fit y to the data (and the fitted curve).  A model that does not belong
        to the data (e.g. left over from another scan) never sets the scale."""
        ax, axr = self.ax, self.axr
        xlim = ax.get_xlim() if not autoscale else None
        ylim = ax.get_ylim() if not autoscale else None
        ax.cla()
        axr.cla()
        axr.set_visible(self.var_resid.get())
        if self.x is None:
            self.canvas.draw_idle()
            return
        m = self.mask()
        deriv = self.derivative_view()
        if deriv:  # knife edges: dy/dx shows the beam profile
            xd, yd, ed = self.derivative_data(m)
            ax.errorbar(xd, yd, ed, fmt="o", ms=3, color="tab:blue", ecolor="tab:blue",
                        elinewidth=0.6, label="data dy/dx", zorder=2)
        else:
            ax.errorbar(self.x[m], self.y[m], self.e[m], fmt="o", ms=3, color="tab:blue",
                        ecolor="tab:blue", elinewidth=0.6, label="data", zorder=2)
            if (~m).any():
                ax.plot(self.x[~m], self.y[~m], "x", ms=4, color="gray", zorder=1,
                        label="not fitted")
        for lo, hi in self.excluded:
            ax.axvspan(lo, hi, color="gray", alpha=0.15, lw=0)
        xmin, xmax = self.get_range()
        if xmin is not None and m.sum() > 1 and self.show_model:
            xf = np.linspace(xmin, xmax, max(500, 4 * int(m.sum())))
            try:
                yfit = self.model.evaluate(self.params, xf)
                bg = self.model.background(self.params, xf) + 0 * xf
                label = "fit" if self.result is not None else "model"
                if deriv:
                    ax.plot(xf, np.gradient(yfit, xf), "-", color="tab:red", lw=1.5,
                            label=f"{label} d/dx")
                    ax.plot(xf, np.gradient(bg, xf), ":", color="gray", lw=1, label="background")
                else:
                    ax.plot(xf, yfit, "-", color="tab:red", lw=1.5, label=label)
                    ax.plot(xf, bg, ":", color="gray", lw=1, label="background")
                if self.var_peaks.get() and (len(self.model.peaks) > 1 or deriv):
                    for k in range(len(self.model.peaks)):
                        ax.plot(xf, self.component_curve(k, xf, bg, deriv), "--",
                                lw=0.9, label=f"{k + 1}: {self.model.peaks[k]}")
                res = (self.y[m] - self.model.evaluate(self.params, self.x[m])) / self.e[m]
                axr.plot(self.x[m], res, "o", ms=2.5, color="tab:blue")
            except Exception as exc:
                self.set_status(f"model evaluation failed: {exc}")
        axr.axhline(0, color="gray", lw=0.8)
        axr.set_ylabel("(y-fit)/err")
        xc, yc, _, _ = self.current_columns()
        xl = self.labels["x"] or xc
        (axr if self.var_resid.get() else ax).set_xlabel(xl)
        ax.set_ylabel(f"d({self.labels['y'] or yc})/dx" if deriv else (self.labels["y"] or yc))
        ax.tick_params(labelbottom=not self.var_resid.get())
        ax.set_title(self.labels["title"] or (self.scan.name if self.scan else ""), fontsize=10)
        if self.var_logy.get():
            ax.set_yscale("log")
        if self.var_logx.get():
            ax.set_xscale("log")
        ax.legend(fontsize=8, loc="best")
        # cla() on axes sharing x does not reset their data limits (matplotlib), so
        # old residuals could stretch the x axis: recompute from the current artists.
        for a in (ax, axr):
            a.relim()
            a.autoscale_view()
        if autoscale and len(self.x):
            lo, hi = float(np.min(self.x)), float(np.max(self.x))
            pad = 0.025 * (hi - lo) if hi > lo else (abs(hi) * 0.05 or 1.0)
            if self.var_logx.get() and lo > 0:
                ax.set_xlim(lo / 1.05, hi * 1.05)
            else:
                ax.set_xlim(lo - pad, hi + pad)
        if xlim and not autoscale:
            ax.set_xlim(xlim)
            if not self.var_logy.get() and not rescale_y and not deriv:
                ax.set_ylim(ylim)
        if (autoscale or rescale_y) and not deriv:
            self.scale_y_to_data()
        self.fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.08)
        self.canvas.draw_idle()

    def derivative_view(self):
        var = getattr(self, "var_deriv", None)
        return bool(var is not None and var.get())

    def derivative_data(self, m):
        """dy/dx of the fitted points between neighbours (x at the midpoints), with
        the errors of both points."""
        order = np.argsort(self.x[m], kind="stable")
        x, y, e = self.x[m][order], self.y[m][order], self.e[m][order]
        dx = np.diff(x)
        ok = dx != 0
        d = np.diff(y)[ok] / dx[ok]
        err = np.sqrt(e[:-1] ** 2 + e[1:] ** 2)[ok] / np.abs(dx[ok])
        return (x[:-1] + x[1:])[ok] / 2, d, err

    def component_curve(self, k, xf, bg, deriv=False):
        """Curve of peak k for 'show individual peaks'.  Peaks sit on the background;
        an edge is drawn as a step through the fitted curve at its center, so steps of
        a slit or wire stay at their own levels.  deriv: their derivative, for an edge
        its Gaussian beam profile."""
        kind = self.model.peaks[k]
        P = self.params
        if kind == "edge":
            h, c, w = (P[f"p{k + 1}_{s}"].value for s in PARAM_SUFFIXES)
            if deriv:
                return edge_derivative(xf, h, c, w)
            base = float(self.model.evaluate(P, np.array([c]))[0]) - h / 2
            return base + self.model.peak_curve(k, P, xf)
        curve = self.model.peak_curve(k, P, xf)
        return np.gradient(curve, xf) if deriv else bg + curve

    def scale_y_to_data(self):
        """y limits from the data (with error bars) in the visible x range, plus the
        fitted curve if there is a fit result; 5 % margin."""
        lo_x, hi_x = self.ax.get_xlim()
        vis = (self.x >= min(lo_x, hi_x)) & (self.x <= max(lo_x, hi_x))
        if not vis.any():
            vis = np.ones_like(self.x, bool)
        vals = [self.y[vis] - self.e[vis], self.y[vis] + self.e[vis]]
        if self.result is not None and self.show_model:
            xs = self.x[vis]
            try:
                vals.append(self.model.evaluate(self.params, np.linspace(xs.min(), xs.max(), 400)))
            except Exception:
                pass
        v = np.concatenate([np.asarray(a, float).ravel() for a in vals])
        v = v[np.isfinite(v)]
        if self.var_logy.get():
            v = v[v > 0]
            if len(v):
                lo, hi = np.log10(v.min()), np.log10(v.max())
                pad = 0.05 * (hi - lo or 1)
                self.ax.set_ylim(10 ** (lo - pad), 10 ** (hi + pad))
            return
        if len(v):
            lo, hi = v.min(), v.max()
            pad = 0.05 * (hi - lo) if hi > lo else (abs(hi) * 0.1 or 1)
            self.ax.set_ylim(lo - pad, hi + pad)

    def labels_dialog(self):
        d = FormDialog(self, "Plot labels (empty = default)",
                       [("x label", self.labels["x"]), ("y label", self.labels["y"]),
                        ("title", self.labels["title"])])
        if d.result:
            self.labels = dict(zip(("x", "y", "title"), d.result))
            self.redraw()

    def data_dialog(self):
        names = [NONE] + [s.name for s in self.scans]
        o = self.ops
        other = names[o["other"] + 1] if o["other"] is not None else NONE
        d = FormDialog(self, "Transform / combine data", [
            ("new x =  (XA, TA; e.g. (x-0.1)*2, 4*pi*sin(radians(x/2))/1.54)", o["xexpr"]),
            ("new y =  (MU, TA; e.g. y*10, y/x)", o["yexpr"]),
            ("average to N points (AV, 0 = off)", str(o["avg"])),
            ("combine with scan (AS, AP)", (other, names)),
            ("operation", (o["op"], list(COMBINE_OPS))),
            ("apply corrections to data instead of fit",
             (str(self.corr_to_data), ["False", "True"])),
        ], note="Operations are applied in the order combine, transform, average, every "
                "time a scan is loaded (also in batch fits).")
        if not d.result:
            return
        xe, ye, avg, oth, op, ctd = d.result
        try:
            avg = int(avg or 0)
        except ValueError:
            avg = 0
        self.ops = {"xexpr": xe or "x", "yexpr": ye or "y", "avg": avg, "op": op,
                    "other": names.index(oth) - 1 if oth != NONE else None}
        self.corr_to_data = ctd == "True"
        self.load_xy(keep_range=False)

    def uf_dialog(self):
        fields = [("f(x, h, c, w, u1..u10) =", self.model.uf_expr)]
        fields += [(f"u{i + 1}", fmt(v) or "0") for i, v in enumerate(self.model.udfa)]
        d = FormDialog(self, "User function (peak type 'uf')", fields,
                       note="h, c, w are the fitted height, center and hwhm parameters. "
                            "u1..u10 are fixed constants (diffit HW command). numpy "
                            "functions such as exp, sqrt, sin, tanh, where are available.")
        if not d.result:
            return
        expr = d.result[0]
        try:
            f = compile_user_function(expr)
            f(np.linspace(0, 1, 3), 1.0, 0.5, 0.1)
            u = tuple(float(v or 0) for v in d.result[1:])
        except Exception as exc:
            messagebox.showerror("User function", str(exc))
            return
        self.model.uf_expr = expr
        self.model.udfa = u
        self.refresh_tree()
        self.redraw()

    def corr_dialog(self):
        c = self.model.corr
        ff = list(c.ff_coeffs) if len(c.ff_coeffs) == 7 else [""] * 7
        d = FormDialog(self, "Corrections applied to the peaks (not the background)", [
            ("Bose factor temperature in K (BO, 0 = off)", fmt(c.bose_T) or "0"),
            ("energy unit of x", (c.bose_unit, ["THz", "meV"])),
            ("form factor <j0>: A", fmt(ff[0]) if ff[0] != "" else ""),
            ("a", fmt(ff[1]) if ff[1] != "" else ""),
            ("B", fmt(ff[2]) if ff[2] != "" else ""),
            ("b", fmt(ff[3]) if ff[3] != "" else ""),
            ("C", fmt(ff[4]) if ff[4] != "" else ""),
            ("c", fmt(ff[5]) if ff[5] != "" else ""),
            ("D", fmt(ff[6]) if ff[6] != "" else ""),
            ("x is", (c.ff_xtype, ["Q", "s", "2theta"])),
            ("wavelength (for 2theta)", fmt(c.ff_wavelength)),
        ], note="Bose: arg/(1-exp(-arg)), arg = E/kT (diffit BO A).\n"
                "Form factor: f^2 with f = A exp(-a s^2) + B exp(-b s^2) + C exp(-c s^2) + D, "
                "s = sin(theta)/lambda (diffit FF A, coefficients from the International "
                "Tables). Leave A empty to switch it off.")
        if not d.result:
            return
        r = d.result
        try:
            c.bose_T = float(r[0] or 0)
            c.bose_unit = r[1]
            coeffs = r[2:9]
            c.ff_coeffs = tuple(float(v or 0) for v in coeffs) if coeffs[0].strip() else ()
            c.ff_xtype = r[9]
            c.ff_wavelength = float(r[10] or 1)
        except ValueError as exc:
            messagebox.showerror("Corrections", str(exc))
            return
        if self.corr_to_data:
            self.load_xy()
        else:
            self.redraw()
        self.set_status("Corrections: " + ("on" if c.active() else "off"))

    def su_points(self):
        """Background points (left, right) from the SU row, or None with a message."""
        try:
            nl, nr = int(self.var_su_left.get()), int(self.var_su_right.get())
            if nl < 1 or nr < 1:
                raise ValueError
            return nl, nr
        except ValueError:
            messagebox.showerror("Summation", "Background points left and right must be "
                                 "whole numbers of at least 1.")
            return None

    def summation_dialog(self):
        """Fit > Summation: the SU row's values; asks for short or long listing."""
        d = FormDialog(self, "Summation", [
            ("background points left", self.var_su_left.get()),
            ("background points right", self.var_su_right.get()),
            ("listing", ("short (SS)", ["short (SS)", "long, with data (SL)"]))],
            note="Uses the points in the current fit range. Background = mean of the outer "
                 "points, joined by a straight line.")
        if d.result:
            self.var_su_left.set(d.result[0])
            self.var_su_right.set(d.result[1])
            self.run_summation(long=d.result[2].startswith("long"))

    def run_summation(self, long=False):
        """diffit SU: integral of the data in the fit range above a straight
        background through the outer points (SS: report line, SL: data table)."""
        if self.x is None:
            return
        pts = self.su_points()
        if pts is None:
            return
        nl, nr = pts
        m = self.mask()
        if m.sum() < nl + nr + 2:
            messagebox.showerror("Summation", f"Only {int(m.sum())} points in the fit range, "
                                 f"not enough for {nl}+{nr} background points.")
            return
        val, err, bl, br = summation(self.x[m], self.y[m], self.e[m], nl, nr)
        msg = (f"SUMMATION ({nl}+{nr} bg points): integral = {val:.6g} ± {err:.3g}  "
               f"(bg left {bl:.4g}, right {br:.4g})")
        self.txt.insert(END, "\n" + msg)
        self.txt.see(END)
        self.set_status(msg)
        if long:
            x, y = self.x[m], self.y[m]
            xl, xr = x[:nl].mean(), x[-nr:].mean()
            bg = bl + (br - bl) * (x - xl) / (xr - xl) if xr != xl else np.full_like(x, bl)
            role = np.array(["peak"] * len(x), dtype=object)
            role[:nl] = "bg left"
            role[len(x) - nr:] = "bg right"
            rows = [f"{a:>14.7g}{b:>14.7g}{c:>14.7g}{dd:>14.7g}{e_:>14.7g}   {r_}"
                    for a, b, c, dd, e_, r_ in zip(x, y, self.e[m], bg, y - bg, role)]
            text = (f"scan: {self.scan.name}\n{msg}\n\n"
                    f"{'x':>14}{'y':>14}{'err':>14}{'background':>14}{'y - bg':>14}   used as\n"
                    + "\n".join(rows))
            TextWindow(self, f"Summation with all points: {self.scan.name}", text)

    def summation_values(self, nl, nr):
        """SU for the current scan and fit range, as batch result columns."""
        m = self.mask()
        val, err, bl, br = summation(self.x[m], self.y[m], self.e[m], nl, nr)
        return {"su_integral": val, "su_integral_err": err, "su_bg_left": bl,
                "su_bg_right": br}

    def state_dict(self):
        return {
            "version": __version__,
            "peaks": self.model.peaks,
            "bg_order": self.model.bg_order,
            "hw": self.model.hw,
            "uf_expr": self.model.uf_expr,
            "udfa": list(self.model.udfa),
            "range": self.get_range(),
            "excluded": self.excluded,
            "columns": self.current_columns(),
            "params": json.loads(self.params.dumps()),
        }

    def save_params(self):
        p = filedialog.asksaveasfilename(defaultextension=".json", initialdir=self.data_dir(),
                                         filetypes=[("pydiffit parameters", "*.json")])
        if p:
            with open(p, "w") as f:
                json.dump(self.state_dict(), f, indent=1)
            self.set_status(f"Saved parameters to {p}")

    def load_params(self, path=None):
        p = path or filedialog.askopenfilename(initialdir=self.data_dir(),
                                               filetypes=[("pydiffit parameters", "*.json")])
        if not p:
            return
        with open(p) as f:
            st = json.load(f)
        self.push_undo()
        self.apply_model_state(st)
        self.result = None
        self.refresh_tree()
        self.redraw()
        self.set_status(f"Loaded parameters from {p}")

    def apply_model_state(self, st):
        """Model from a state_dict (parameter file or session): peaks, background,
        resolution, user function, fit range, exclusions and parameters."""
        self.model.peaks = list(st["peaks"])
        self.model.bg_order = st["bg_order"]
        self.model.hw = st["hw"]
        self.model.uf_expr = st.get("uf_expr", self.model.uf_expr)
        self.model.udfa = tuple(st.get("udfa", self.model.udfa))
        self.excluded = [tuple(e) for e in st.get("excluded", [])]
        self.cb_bg.set(BG_NAMES[self.model.bg_order])
        self.var_hw.set(fmt(self.model.hw) or "0")
        if st.get("range") and st["range"][0] is not None:
            self.var_xmin.set(fmt(st["range"][0]))
            self.var_xmax.set(fmt(st["range"][1]))
            self.range_user = True
            self.change_range(draw=False)
        loaded = lmfit.Parameters().loads(json.dumps(st["params"]))
        self.params = self.model.make_params(loaded)

    # ---------------------------------------------------------------- sessions
    SESSION_FIELDS = ("var_norm", "var_wa", "var_wb", "var_nest", "var_keep", "var_link",
                      "cb_type", "cb_method", "var_maxfev", "var_su_left", "var_su_right",
                      "var_step", "var_logy", "var_logx", "var_deriv", "var_peaks", "var_resid")

    def session_dict(self):
        """Everything needed to continue later: data, scan and columns, data
        operations, model with range, exclusions and corrections, settings, plot
        options, the last report and the batch results window."""
        from dataclasses import asdict

        ops = dict(self.ops)
        if ops.get("other") is not None and ops["other"] < len(self.scans):
            ops["other_name"] = self.scans[ops["other"]].name
        st = {"pydiffit_session": 1, "version": __version__, "path": self.path,
              "folder_mode": bool(self.folder_mode),
              "scan": self.scan.name if self.scan else None,
              "scan_path": getattr(self.scan, "path", None),
              "columns": self.current_columns(), "user_cols": sorted(self.user_cols),
              "ops": ops, "corr": asdict(self.model.corr), "corr_to_data": self.corr_to_data,
              "labels": dict(self.labels), "removed": sorted(self.removed),
              "range_user": self.range_user, "show_model": self.show_model,
              "fields": {k: getattr(self, k).get() for k in self.SESSION_FIELDS
                         if hasattr(self, k)},
              "model": self.state_dict(),
              "report": self.report_text() if self.result is not None else None}
        win = self.fit_results_window()
        if win is not None:
            view = win.view_state()
            view.pop("geometry", None)
            view["other"] = sorted(view["other"])
            st["results"] = {"rows": win.raw_rows, "title": win.window_title(), "view": view}
        return st

    def save_session(self, path=None):
        name = os.path.splitext(os.path.basename((self.path or "pydiffit").rstrip("/")))[0]
        p = path or filedialog.asksaveasfilename(
            title="Save session", defaultextension=".json", initialdir=self.data_dir(),
            initialfile=f"{name}_session.json", filetypes=[("pydiffit session", "*.json")])
        if not p:
            return
        with open(p, "w") as f:
            json.dump(self.session_dict(), f, indent=1, default=float)
        self.remember("session", p)
        self.set_status(f"Saved session to {p}")

    def open_session(self, path=None):
        """Restore a saved session (save_session).  The data are opened again; if
        they are gone, model, settings and batch results are restored anyway."""
        p = path or filedialog.askopenfilename(
            title="Open session", initialdir=self.data_dir(),
            filetypes=[("pydiffit session", "*.json"), ("All files", "*")])
        if not p:
            return
        try:
            with open(p) as f:
                st = json.load(f)
            assert st.get("pydiffit_session")
        except Exception:
            messagebox.showerror("Open session", f"{p}\n\nis not a pydiffit session file.")
            return
        src = st.get("path")
        missing = ""
        if src and os.path.exists(src):
            if st.get("folder_mode"):
                self.open_folder(src, select_path=st.get("scan_path"), select_name=st.get("scan"))
            else:
                self.open_file(src)
                i = next((j for j, s in enumerate(self.scans) if s.name == st.get("scan")), None)
                if i is not None:
                    self.show_scan_index(i)
        elif src:
            missing = f"  (data not found: {src})"
        for k, v in st.get("fields", {}).items():
            if hasattr(self, k):
                getattr(self, k).set(v)
        ops = dict(st.get("ops") or self.ops)
        name = ops.pop("other_name", None)
        ops["other"] = next((j for j, s in enumerate(self.scans) if s.name == name), None) \
            if name else None
        self.ops = ops
        for key, val in zip(("x", "y", "mon", "err"), st.get("columns", ())):
            if val is not None and val in self.cb[key]["values"]:
                self.cb[key].set(val)
            elif val is None and key in ("mon", "err"):
                self.cb[key].set(NONE)
        self.user_cols = set(st.get("user_cols", []))
        corr = self.model.corr
        for k, v in st.get("corr", {}).items():
            setattr(corr, k, tuple(v) if isinstance(v, list) else v)
        self.corr_to_data = st.get("corr_to_data", False)
        self.labels = dict(st.get("labels", self.labels))
        self.push_undo()
        self.load_xy()
        self.apply_model_state(st["model"])
        self.removed = set(st.get("removed", []))
        self.range_user = st.get("range_user", self.range_user)
        self.show_model = st.get("show_model", True)
        self.result = None
        self.refresh_tree()
        if st.get("report"):
            self.txt.delete("1.0", END)
            self.txt.insert("1.0", "(restored session: report of the saved fit; press FIT "
                                   "to fit again)\n" + st["report"])
        else:
            self.show_report()
        self.redraw(rescale_y=True)
        res = st.get("results")
        if res and res.get("rows"):
            old = self.fit_results_window()
            if old is not None:
                old.close_window()
                self.results_window = None
            view = res.get("view", {})
            win = self.merge_rows(res["rows"], sort=tuple(view.get("sort", ("scan_number", False))))
            if view:
                view["other"] = set(view.get("other", []))
                win.apply_view_state(view)
        self.remember("session", p)
        self.set_status(f"Opened session {p}{missing}")

    def export_curve(self):
        if self.x is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".dat")
        if not p:
            return
        m = self.mask()
        x = self.x[m]
        cols = [x, self.y[m], self.e[m], self.model.evaluate(self.params, x),
                self.model.background(self.params, x) + 0 * x]
        names = ["x", "y", "err", "fit", "background"]
        for k in range(len(self.model.peaks)):
            cols.append(self.model.peak_curve(k, self.params, x))
            names.append(f"peak{k + 1}_{self.model.peaks[k]}")
        header = self.report_text() + "\n" + " ".join(names)
        np.savetxt(p, np.column_stack(cols), header=header, fmt="%.8g")
        self.set_status(f"Exported to {p}")

    def save_report(self):
        p = filedialog.asksaveasfilename(defaultextension=".txt")
        if p:
            with open(p, "a") as f:
                f.write(self.report_text() + "\n\n")
            self.set_status(f"Appended report to {p}")

    def result_row(self, scan, index):
        res = self.result
        row = self.meta_row(scan, index)
        row.update({"peaks": " ".join(self.model.peaks),
                    "ok": bool(res is not None and res.success),
                    "redchi": res.redchi if res is not None else np.nan})
        return self.fit_columns(row)

    def meta_row(self, scan, index):
        """Scan identification, column averages, temperatures and metadata."""
        row = {"scan": scan.name, "scan_number": scan_number(scan, index), "list_index": index,
               "_source": getattr(scan, "path", None) or self.path}
        temps = set(temperature_columns(scan))
        for col, arr in scan.columns.items():
            row[f"<{col}>"] = float(np.nanmean(arr))
            if col in temps:  # spread during the scan, used as x error bar
                row[f"<{col}>_err"] = float(np.nanstd(arr))
        for key, val in scan.meta.items():
            # temperatures and metadata (motor positions, field, energy, baseline ...)
            if key.startswith(("T_", "md:")) and isinstance(val, (float, int)) \
                    and not isinstance(val, bool):
                row[key] = float(val)
        return row

    def fit_columns(self, row):
        for name, p in self.params.items():
            if name.startswith("bg") and int(name[2]) > self.model.bg_order:
                continue
            row[name] = p.value
            row[name + "_err"] = p.stderr if p.stderr is not None else np.nan
        for k, (val, err) in enumerate(self.model.integrals(self.params), start=1):
            row[f"p{k}_integral"] = val
            row[f"p{k}_integral_err"] = err
        # complete fitted model of this scan, to show it again later (not exported)
        row["_state"] = {"peaks": list(self.model.peaks), "bg_order": self.model.bg_order,
                         "hw": self.model.hw, "params": self.params.dumps(),
                         "range": self.get_range(), "excluded": list(self.excluded),
                         "columns": self.current_columns()}
        return row

    def show_batch_result(self, row):
        """Show one scan of a batch with the model it was fitted with (its own
        peaks, types, values, range and columns)."""
        st = row.get("_state")
        self.show_scan_index(row["list_index"])
        if st:
            self.push_undo()
            xc, yc, mc, ec = st["columns"]
            for key, val in (("x", xc), ("y", yc), ("mon", mc or NONE), ("err", ec or NONE)):
                if val in self.cb[key]["values"]:
                    self.cb[key].set(val)
            self.load_xy()
            self.model.peaks = list(st["peaks"])
            self.model.bg_order = st["bg_order"]
            self.model.hw = st["hw"]
            self.cb_bg.set(BG_NAMES[self.model.bg_order])
            self.var_hw.set(fmt(self.model.hw) or "0")
            if st["range"][0] is not None:
                self.var_xmin.set(f"{st['range'][0]:.12g}")
                self.var_xmax.set(f"{st['range'][1]:.12g}")
                self.change_range(draw=False)
            self.excluded = [tuple(e) for e in st["excluded"]]
            self.params = self.model.make_params(lmfit.Parameters().loads(st["params"]))
        self.result = None
        if not st:  # summation run: just show the scan and its SU value
            self.redraw(autoscale=True)
            if "su_integral" in row:
                self.set_status(f"{row['scan']}: summation integral = "
                                f"{row['su_integral']:.6g} ± {row.get('su_integral_err', 0):.3g}")
            return
        self.show_model = True
        self.refresh_tree()
        self.show_report(f"\n(batch result, chi2_red = {row['redchi']:.4g})")
        self.redraw(rescale_y=True)
        self.set_status(f"Showing batch result for {row['scan']}: {len(self.model.peaks)} peak(s) "
                        f"(chi2_red = {row['redchi']:.4g}{'' if row['ok'] else ', FAILED'})")

    def append_results(self):
        """diffit LR RE: one line per fit in a CSV results table."""
        if self.scan is None:
            return
        if self.results_path is None:
            p = filedialog.asksaveasfilename(defaultextension=".csv",
                                             title="Results table (appended to)",
                                             confirmoverwrite=False)
            if not p:
                return
            self.results_path = p
        row = self.result_row(self.scan, self.scans.index(self.scan))
        new = not os.path.exists(self.results_path)
        with open(self.results_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        self.set_status(f"Appended to {self.results_path}")

    BATCH_START = ("previous result", "same starting parameters", "estimate before each fit",
                   "estimate first scan, then previous result",
                   "estimate first scan, then same starting parameters")

    def reestimate(self):
        """Refresh starting values from an estimate, keeping the model.

        Peak types, fixed parameters, bounds and constraints stay as they are.
        Peaks whose center is constrained (e.g. a broad component sharing the
        center of a narrow one) are not estimated separately: their height is
        scaled like the peak they are tied to.  Returns False if not possible.
        """
        m = self.mask()
        if m.sum() < 3:
            return False
        n = len(self.model.peaks)
        p = self.params
        free = [k for k in range(1, n + 1) if not p[f"p{k}_center"].expr]
        (b0, slope), guesses = find_peak_guesses(self.x[m], self.y[m], len(free) or 1,
                                                 err=self.e[m])
        ratio = {}
        # match guesses to free peaks in order of position
        free_sorted = sorted(free, key=lambda k: p[f"p{k}_center"].value)
        for k, (h, c, w) in zip(free_sorted, sorted(guesses, key=lambda g: g[1])):
            old_h = p[f"p{k}_height"].value
            for suffix, val in (("height", h), ("center", c), ("hwhm", w)):
                par = p[f"p{k}_{suffix}"]
                if par.vary and not par.expr:
                    par.value = float(np.clip(val, par.min, par.max))
            ratio[k] = p[f"p{k}_height"].value / old_h if old_h else 1.0
        for k in range(1, n + 1):
            if k in free:
                continue
            parent = [j for j in free if f"p{j}_center" in p[f"p{k}_center"].expr]
            par = p[f"p{k}_height"]
            if parent and par.vary and not par.expr:
                par.value *= ratio.get(parent[0], 1.0)
        for name, val in (("bg0", b0), ("bg1", slope)):
            par = p[name]
            if par.vary and not par.expr and int(name[2]) <= self.model.bg_order:
                par.value = val
        p.update_constraints()
        return True

    def batch_estimate(self, start, start_peaks, nfix=0):
        """Estimate for one scan of a batch.

        nfix = 0: use the peaks actually found.  If their number equals the number
        of independent peaks of the starting model (peaks whose center is not tied
        to another peak), keep that model and refresh its start values; otherwise
        make a fresh estimate with the found peaks.
        """
        m = self.mask()
        if m.sum() < 3:
            return
        self.params = copy.deepcopy(start)
        self.model.peaks = list(start_peaks)
        if start_peaks and set(start_peaks) == {"edge"}:  # knife-edge series: the steps
            lo, guesses = edge_guesses(self.x[m], self.y[m], len(start_peaks), err=self.e[m])
            if len(guesses) == len(start_peaks):
                vals = {"bg0": lo, "bg1": 0.0, "bg2": 0.0}
                for k, (h, c, w) in enumerate(guesses, start=1):
                    vals.update({f"p{k}_height": h, f"p{k}_center": c, f"p{k}_hwhm": w})
                for name, v in vals.items():
                    par = self.params[name]
                    if par.vary and not par.expr:
                        par.value = v
            return
        n_free = sum(1 for k in range(1, len(start_peaks) + 1)
                     if not start[f"p{k}_center"].expr)
        _, guesses = find_peak_guesses(self.x[m], self.y[m], nfix, err=self.e[m])
        if start_peaks and len(guesses) == n_free:
            self.reestimate()
            return
        # different number of peaks: fresh estimate, keep the types in order
        self.model.peaks = [t for k, t in enumerate(start_peaks, start=1)
                            if not start[f"p{k}_center"].expr]
        self.estimate(quiet=True, n=len(guesses), keep=False)

    BATCH_RUN = ("fit", "summation")

    def batch_fit(self):
        """Batch run over the selected scans: either fitting or summation (SU)."""
        self.batch_link = None  # fits of this run must not change an older window
        sel = list(self.lst.curselection())
        if len(sel) < 2:
            messagebox.showinfo("Batch run", "Select two or more scans in the list "
                                "(shift/cmd-click, or 'select from ... to ... step').")
            return
        count_choices = ["as found in each scan"] + [f"always {k}" for k in range(1, 11)]
        d = FormDialog(self, "Batch run", [
            ("run", (self.BATCH_RUN[0], list(self.BATCH_RUN))),
            ("fit: start each fit from", (self.BATCH_START[2], list(self.BATCH_START))),
            ("fit: number of peaks (estimates)", (count_choices[0], count_choices)),
            ("summation: background points left, right",
             f"{self.var_su_left.get()}, {self.var_su_right.get()}")],
            note="fit: the current model is fitted to every scan.\n"
                 "  previous result: each fit starts where the last one ended (slowly "
                 "changing series).\n  same starting parameters: every scan starts from the "
                 "current parameters.\n  estimate before each fit: every scan is estimated "
                 "first. If it shows as many peaks as the current model, the model is kept "
                 "(types, fixed parameters, bounds, constraints) and only the start values "
                 "are refreshed; otherwise the scan gets a fresh estimate with the peaks "
                 "actually found.\n  estimate first scan, then ...: only the first scan is "
                 "estimated (type and N from the Peaks box, or the number of peaks chosen "
                 "here); the following scans start from the previous result or from that "
                 "estimate.\n"
                 "summation: no fit; the data in the fit range are integrated above a "
                 "straight background through the given numbers of outer points.")
        if not d.result:
            return
        if d.result[0] == self.BATCH_RUN[1]:
            try:
                parts = [int(v) for v in re.split(r"[,\s]+", d.result[3].strip()) if v]
                su = (parts[0], parts[-1])
            except (ValueError, IndexError):
                messagebox.showerror("Batch run", "Summation: give the background points, "
                                     "e.g. '5, 5'.")
                return
            self.batch_summation(sel, su)
            return
        mode = d.result[1]
        nfix = 0 if d.result[2] == count_choices[0] else int(d.result[2].split()[1])
        # estimate the first scan: chosen, or no peaks defined yet (N and type from
        # the Peaks box); the later scans continue as 'previous' or 'same' mode
        first_est = mode in self.BATCH_START[3:]
        if first_est:
            mode = self.BATCH_START[0] if mode == self.BATCH_START[3] else self.BATCH_START[1]
        auto = not self.model.peaks
        start = copy.deepcopy(self.params)
        start_peaks = list(self.model.peaks)
        rows = []
        for i in sel:
            self.lst.selection_clear(0, END)
            self.lst.selection_set(i)
            self.select_scan()
            if mode != self.BATCH_START[0] or (rows and not rows[-1]["ok"]):
                self.params = copy.deepcopy(start)
                self.model.peaks = list(start_peaks)
            if mode == self.BATCH_START[2]:
                self.batch_estimate(start, start_peaks, nfix)
            elif (auto or first_est) and not rows:
                if auto:
                    self.model.peaks = []
                    self.params = self.model.make_params(self.params)
                self.estimate(quiet=True, n=nfix or None, keep=False)
                start = copy.deepcopy(self.params)
                start_peaks = list(self.model.peaks)
            res = self.do_fit(quiet=True)
            if res is None:
                self.result = None
            rows.append(self.result_row(self.scans[i], i))
            self.process_events()
        self.lst.selection_clear(0, END)
        for i in sel:
            self.lst.selection_set(i)
        self.merge_rows(rows)

    def batch_summation(self, sel, su):
        """Batch run of SU: integral above a straight background for every scan,
        using each scan's fit range (or its full range)."""
        rows = []
        for i in sel:
            self.lst.selection_clear(0, END)
            self.lst.selection_set(i)
            self.select_scan()
            row = self.meta_row(self.scans[i], i)
            try:
                vals = self.summation_values(*su)
            except Exception:
                vals = {"su_integral": np.nan, "su_integral_err": np.nan}
            row.update(vals)
            row["ok"] = bool(np.isfinite(vals["su_integral"]))
            row["su_points_left_right"] = f"{su[0]}+{su[1]}"
            rows.append(row)
            self.process_events()
        self.lst.selection_clear(0, END)
        for i in sel:
            self.lst.selection_set(i)
        self.set_status(f"Summation of {len(rows)} scans ({su[0]}+{su[1]} background points)")
        matched, _, _ = batch_rows(rows)
        BatchWindow(self, matched, [], raw_rows=rows, title="Batch summation results")




class BatchCore:
    """Logic of the batch results window.  Widgets used: self.sel {key: var},
    self.cx / self.ct (combos), self.var_xmode/var_xfilter/var_ofilter/var_err/
    var_line/var_logy/var_failed/var_xerr (vars), self.cb_layout (combo),
    self.lst_other (list), self.lbl_xcount (label), self.fig, self.canvas,
    self.master_app."""

    def init_batch(self, master, rows, peaks=None, raw_rows=None, assignments=None):
        self.master_app = master
        if not hasattr(self, "sort_key"):
            self.sort_key, self.sort_desc = "scan_number", False
        self.rows = rows
        self.raw_rows = raw_rows or rows
        self.assignments = assignments
        keys = []
        for r in rows:
            for k in r:
                if k not in keys and not k.startswith("_"):
                    keys.append(k)
        self.keys = keys
        self.peaks = peaks or []
        if not self.peaks:
            longest = max((r.get("peaks", "").split() for r in rows), key=len, default=[])
            self.peaks = longest
        self.npk = max([peak_of(k) or 0 for k in keys] + [0])
        self.numeric = [k for k in keys if k not in ("scan", "ok", "peaks", "su_points_left_right")
                        and not k.endswith("_err")]
        self.temps = self.temperature_keys(self.numeric)
        self.x_choices = [k for k in self.numeric if k in ("scan_number", "list_index")
                          or (not peak_of(k) and self.varies(k))]
        self.all_others = [k for k in self.numeric if not peak_of(k)
                           and k not in ("scan_number", "list_index", "list_position")
                           and (self.varies(k) or not k.startswith(("md:", "<", "T_")))]
        self.other_sel = set()
        self.others = []
        # peak-grid entries that exist: {key: default checked}
        has_int = any(f"p{j}_integral" in keys for j in range(1, self.npk + 1))
        self.grid_keys = {}
        for q, _ in QUANTITIES:
            for k in range(1, self.npk + 1):
                key = f"p{k}_{q}"
                if key in keys and any(np.isfinite(r.get(key, np.nan)) for r in rows):
                    self.grid_keys[key] = (q == "integral") if has_int else (q == "height")
        if not self.grid_keys and "su_integral" in self.all_others:  # summation run
            self.other_sel = {"su_integral"}

    PREFERRED_T = ("samp", "sample", "temp", "t_sample")

    def temperature_keys(self, numeric):
        """Batch columns holding temperatures, most likely sample sensor first."""
        keys = [k for k in numeric if k.startswith("T_")
                or (k.startswith("<") and TEMP_PATTERN.search(k.strip("<>").split("/")[-1]))]
        keys = [k for k in keys if np.nanstd(self.column(k)) > 0 or len(self.rows) == 1]

        def rank(k):
            name = k.strip("<>").lower()
            pref = next((i for i, p in enumerate(self.PREFERRED_T) if p in name), 9)
            if re.search(r"temp\w*_s$", name):  # FIO: temperature_s = sample sensor
                pref = 0
            return (k.startswith("T_"), pref, name)  # data columns before header values

        return sorted(keys, key=rank)

    def xkey(self):
        mode = self.var_xmode.get()
        if mode == "temp" and self.temps:
            return self.ct.get()
        if mode == "scan":
            return "scan_number" if "scan_number" in self.keys else self.cx.get()
        if mode == "pos":
            return "list_position"
        return self.cx.get()

    def toggle_row(self, q):
        vs = [v for k, v in self.sel.items() if k.endswith("_" + q)]
        state = not all(v.get() for v in vs)
        for v in vs:
            v.set(state)
        self.plot()

    def toggle_column(self, k):
        vs = [v for key, v in self.sel.items() if peak_of(key) == k]
        state = not all(v.get() for v in vs)
        for v in vs:
            v.set(state)
        self.plot()

    def varies(self, key):
        v = self.column(key)
        v = v[np.isfinite(v)]
        return len(v) > 0 and (len(self.rows) == 1 or np.ptp(v) > 1e-12 * (np.abs(v).max() + 1e-300))

    def filter_x(self):
        f = self.var_xfilter.get().strip().lower()
        vals = [k for k in self.x_choices if f in k.lower()] if f else self.x_choices
        self.cx["values"] = vals
        self.lbl_xcount.configure(text=f"{len(vals)} of {len(self.x_choices)}")
        if len(vals) == 1:
            self.cx.set(vals[0])
            self.var_xmode.set("other")
            self.plot()

    def fill_others(self):
        f = self.var_ofilter.get().strip().lower()
        self.others = [k for k in self.all_others if f in k.lower()] if f else list(self.all_others)
        self.lst_other.delete(0, END)
        for i, k in enumerate(self.others):
            self.lst_other.insert(END, k)
            if k in self.other_sel:
                self.lst_other.selection_set(i)

    def others_selected(self):
        shown = set(self.others)
        picked = {self.others[i] for i in self.lst_other.curselection()}
        self.other_sel = (self.other_sel - shown) | picked
        self.plot()

    def selected(self):
        keys = [k for k, v in self.sel.items() if v.get()]
        keys += [k for k in self.all_others if k in self.other_sel]
        return keys

    def column(self, key):
        return np.array([r.get(key, np.nan) for r in self.rows], float)

    # ---------------------------------------------------------------- plot
    def plot(self):
        if getattr(self, "_hold_plot", False):
            return
        self.fig.clf()
        keys = self.selected()
        xk = self.xkey()
        x = self.column(xk)
        xe = self.column(xk + "_err") if self.var_xerr.get() else np.full_like(x, np.nan)
        xe = np.where(np.isfinite(xe), xe, 0)
        ok = np.array([r["ok"] for r in self.rows])
        if not keys:
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, "select quantities on the left", ha="center", va="center",
                    transform=ax.transAxes, color="gray")
            self.canvas.draw_idle()
            return
        layout = self.cb_layout.get()
        groups = {}
        for k in keys:
            q = k.split("_", 1)[1] if peak_of(k) else k
            groups.setdefault(q if layout == LAYOUTS[0] else "all", []).append(k)
        n = len(groups)
        axes = self.fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0]
        colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        order = np.argsort(x, kind="stable")
        self.pick_map = {}
        for ax, (g, gkeys) in zip(axes, groups.items()):
            for j, k in enumerate(gkeys):
                pk = peak_of(k)
                q = k.split("_", 1)[1] if pk else None
                color = colors[(pk - 1) % len(colors)] if pk else colors[(j + 3) % len(colors)]
                marker = MARKERS.get(q, "o") if layout != LAYOUTS[0] else "o"
                y = self.column(k)
                e = self.column(k + "_err")
                if layout == LAYOUTS[2]:
                    first = next((v for v, good_fit in zip(y[order], ok[order])
                                  if good_fit and np.isfinite(v) and v != 0), 1.0)
                    y, e = y / first, e / abs(first)
                label = k
                if pk and pk <= len(self.peaks):
                    label = f"{k} ({self.peaks[pk - 1]})"
                show = ok | self.var_failed.get()
                xs, ys, es, xes = x[order], y[order], e[order], xe[order]
                good = ok[order] & show[order]
                if self.var_line.get():
                    ax.plot(xs[show[order]], ys[show[order]], "-", color=color, lw=0.8,
                            alpha=0.6)
                ax.errorbar(xs[good], ys[good],
                            np.where(np.isfinite(es[good]), es[good], 0)
                            if self.var_err.get() else None,
                            xerr=xes[good] if xes[good].any() else None,
                            fmt=marker, ms=5, color=color, label=label, capsize=2,
                            linestyle="none")
                bad = ~ok[order] & show[order]
                if bad.any():
                    ax.plot(xs[bad], ys[bad], marker, ms=6, mfc="none", color=color)
                pts = ax.plot(x, y, marker, ms=8, alpha=0, picker=6)[0]
                self.pick_map[pts] = k
            ylabel = {"hwhm": "width (hwhm)"}.get(g, g)
            if layout == LAYOUTS[2]:
                ylabel = "relative to first good fit"
            elif layout == LAYOUTS[1]:
                ylabel = "value"
            ax.set_ylabel(ylabel)
            if self.var_logy.get():
                ax.set_yscale("log")
            ax.legend(fontsize=8, loc="best", ncol=2 if len(gkeys) > 4 else 1)
            ax.grid(alpha=0.3)
        xlabel = xk.strip("<>")
        if self.var_xmode.get() == "temp":
            xlabel = f"temperature (K): {xlabel}"
        axes[-1].set_xlabel(xlabel)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def on_pick(self, ev):
        if ev.artist not in self.pick_map or not len(ev.ind):
            return
        self.show_row(int(ev.ind[0]))  # plotted in row order: index = row

    def show_row(self, i):
        """Show batch row i in the main window with its fitted model.  A new fit of
        that scan in the main window then replaces the row (replace_row)."""
        row = self.raw_rows[i]
        app = self.master_app
        index = app.find_scan(row)
        if index is None:
            messagebox.showinfo("Batch results", f"Scan {row['scan']} is not in the loaded "
                                f"data.\nOpen {row.get('_source') or 'its data file'}.",
                                parent=self)
            return
        row["list_index"] = index  # position in the scan list as loaded now
        self.select_list_row(i)
        app.show_batch_result(row)
        app.batch_link = (self, row) if row.get("_state") else None

    def is_fit(self):
        return self.assignments is not None

    def row_index(self, row):
        """Position of a row (the dict itself, rows move) in the list, or None."""
        return next((i for i, r in enumerate(self.raw_rows) if r is row), None)

    def row_intensity(self, i):
        """Intensity shown in the scan list: sum of the peak integrals of a fit, or
        the summation integral."""
        r = self.rows[i]
        vals = [v for k, v in r.items() if k.endswith("_integral") and peak_of(k)
                and isinstance(v, float) and np.isfinite(v)]
        if vals:
            return float(sum(vals))
        return r.get("su_integral", np.nan)

    def replace_row(self, i, row):
        """Batch results with row i replaced by a new fit (see set_rows)."""
        raw = list(self.raw_rows)
        raw[i] = row
        return self.set_rows(raw, select=row)

    def move_row(self, where):
        """Move the selected scan: 'up', 'down', 'top' or 'bottom'.  The order is
        then hand-made: new scans are added at the end."""
        i = self.selected_row()
        if i is None:
            return
        raw = list(self.raw_rows)
        row = raw.pop(i)
        j = {"up": max(i - 1, 0), "down": min(i + 1, len(raw)), "top": 0,
             "bottom": len(raw)}[where]
        raw.insert(j, row)
        if j != i:
            self.set_sort_state(None, self.sort_desc)
            self.set_rows(raw, select=row)

    def set_sort_state(self, key, desc):
        """key: quantity the scans are sorted by, None for a hand-made order."""
        self.sort_key, self.sort_desc = key, bool(desc)
        self.show_sort_state()

    def sort_by(self, key, desc):
        """Sort choice in the window: re-sort the scans now."""
        i = self.selected_row()
        sel = self.raw_rows[i] if i is not None else None
        self.set_sort_state(key, desc)
        if key:
            self.set_rows(self.raw_rows, select=sel)

    def sort_choices(self):
        """Quantities to sort by: scan number, temperatures, metadata and other
        values, peak parameters."""
        out = ["scan_number"] + list(self.temps) + list(self.all_others) + list(self.grid_keys)
        return [k for i, k in enumerate(out) if k in self.keys and k not in out[:i]]

    def remove_row(self):
        """Remove the selected scan from the batch results."""
        i = self.selected_row()
        if i is None:
            messagebox.showinfo("Remove scan", "Select the scan in the list first.", parent=self)
            return
        app = self.master_app
        row = self.raw_rows[i]
        if app.batch_link and app.batch_link[1] is row:
            app.batch_link = None
        raw = [r for r in self.raw_rows if r is not row]
        if not raw:  # last scan: nothing left to show
            if app.results_window is self:
                app.results_window = None
            self.close_window()
            return
        win = self.set_rows(raw, select=raw[min(i, len(raw) - 1)])
        app.set_status(f"Removed {row['scan']} from the batch results")
        return win

    def clear_results(self):
        if not messagebox.askyesno("Clear batch results",
                                   f"Remove all {len(self.raw_rows)} scans from the batch "
                                   "results?", parent=self):
            return
        app = self.master_app
        if app.results_window is self:
            app.results_window = None
        if app.batch_link and app.batch_link[0] is self:
            app.batch_link = None
        self.close_window()

    def grid_signature(self):
        """What the widgets of the window are built from (peak grid, x choices,
        Other list): if it stays the same, new rows need no rebuild."""
        return (frozenset(self.keys), frozenset(self.grid_keys), tuple(self.peaks), self.npk,
                frozenset(self.x_choices), tuple(self.temps), frozenset(self.all_others))

    def set_rows(self, raw, select=None):
        """Show new rows (a re-fit, an added scan, a new order).  Peaks are matched
        again; if the peak grid and the choices stay the same the window is updated
        in place, else it is rebuilt with the same view.  Returns the window that
        holds the rows; select (a row dict) is selected in the scan list."""
        app = self.master_app
        was_results = app.results_window is self
        if self.sort_key:
            raw = sort_raw(raw, self.sort_key, self.sort_desc)
        rows, types, assign = batch_rows(raw)
        state = self.view_state()
        old = self.grid_signature()
        self.init_batch(app, rows, types, raw, assign)
        if self.grid_signature() == old:
            win = self
            self.other_sel = state["other"] & set(self.all_others)
            self.fill_scan_list()
            self.update_info()
            self.plot()
        else:
            win = BatchWindow(app, rows, types, raw_rows=raw, assignments=assign,
                              title=self.window_title())
            win.apply_view_state(state)
            self.close_window()
        if select is not None and win.row_index(select) is not None:
            win.select_list_row(win.row_index(select))
        link = getattr(app, "batch_link", None)
        if link and link[0] is self:
            app.batch_link = (win, link[1])
        if was_results:
            app.results_window = win
        return win

    def view_state(self):
        """Plot choices and window geometry, to rebuild the window (replace_row)."""
        return {"xmode": self.var_xmode.get(), "cx": self.cx.get(), "ct": self.ct.get(),
                "sel": {k: v.get() for k, v in self.sel.items()},
                "other": set(self.other_sel), "layout": self.cb_layout.get(),
                "opts": {k: getattr(self, k).get() for k in self.VIEW_OPTS},
                "sort": (self.sort_key, self.sort_desc), "geometry": self.window_geometry()}

    VIEW_OPTS = ("var_err", "var_line", "var_logy", "var_failed", "var_xerr")

    def apply_view_state(self, st):
        self._hold_plot = True  # widget signals would replot after every change
        try:
            self._apply_view_state(st)
        finally:
            self._hold_plot = False
        self.plot()

    def _apply_view_state(self, st):
        for k, on in st["sel"].items():
            if k in self.sel:  # new peak tracks keep their defaults
                self.sel[k].set(on)
        self.other_sel = st["other"] & set(self.all_others)
        self.fill_others()
        self.other_sel = st["other"] & set(self.all_others)  # list signals may change it
        if st["cx"] in self.x_choices:
            self.cx.set(st["cx"])
        if st["ct"] in self.temps:
            self.ct.set(st["ct"])
        if st["xmode"] != "temp" or self.temps:
            self.var_xmode.set(st["xmode"])
        self.cb_layout.set(st["layout"])
        for k, on in st["opts"].items():
            getattr(self, k).set(on)
        self.set_sort_state(*st["sort"])
        if st.get("geometry") is not None:
            self.set_window_geometry(st["geometry"])

    # ---------------------------------------------------------------- output
    def send_to_main(self):
        """The quantities plotted now (good fits only) against the current x, with
        their errors, as a new scan in the main window, to fit them there."""
        keys = self.selected()
        if not keys:
            messagebox.showinfo("Send to main window", "Select the quantities to send first.",
                                parent=self)
            return
        xk = self.xkey()
        good = [r for r in self.rows if r.get("ok", True)]
        x = np.array([r.get(xk, np.nan) for r in good], float)
        order = np.argsort(x, kind="stable")
        cols = {xk: x[order]}
        for k in keys:
            cols[k] = np.array([r.get(k, np.nan) for r in good], float)[order]
            err = np.array([r.get(k + "_err", np.nan) for r in good], float)[order]
            if np.isfinite(err).any():
                cols[k + "_err"] = err
        # shown first: the quantity with the most values (other ones are columns too)
        main = max(keys, key=lambda k: int(np.isfinite(cols[k]).sum()))
        name = f"batch: {', '.join(keys)} vs {xk.strip('<>')}"
        err_col = main + "_err" if main + "_err" in cols else None
        scan = Scan(name, cols, default_x=xk, default_y=main,
                    meta={"error_column": err_col} if err_col else {})
        self.master_app.add_derived_scan(scan)

    def save_results(self):
        """All rows with their fitted models, to reopen with Load results."""
        app = self.master_app
        src = app.path
        name = os.path.splitext(os.path.basename(src.rstrip("/")))[0] if src else "batch"
        p = filedialog.asksaveasfilename(
            title="Save batch results", defaultextension=".json", parent=self,
            initialdir=app.data_dir(), initialfile=f"{name}_batch.json",
            filetypes=[("pydiffit batch results", "*.json")])
        if not p:
            return
        sources = {r.get("_source") for r in self.raw_rows}
        st = {"pydiffit_batch": 1, "version": __version__, "title": self.window_title(),
              "source": src, "folder_mode": bool(app.folder_mode), "sort": self.sort_key,
              "sort_desc": self.sort_desc, "rows": self.raw_rows}
        if src is None and len(sources) == 1:
            st["source"] = sources.pop()
        with open(p, "w") as f:
            json.dump(st, f, indent=1, default=float)
        app.set_status(f"Saved batch results to {p}")

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".csv", parent=self)
        if not p:
            return
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    def save_plot(self):
        p = filedialog.asksaveasfilename(defaultextension=".png", parent=self,
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"),
                                                    ("SVG", "*.svg")])
        if p:
            self.fig.savefig(p, dpi=200)



