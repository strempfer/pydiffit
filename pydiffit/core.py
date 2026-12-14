"""GUI-independent core of pydiffit.

``Core`` holds the state and all logic of the main window (data, model, fitting,
report, summation, batch runs, plotting with matplotlib) and ``BatchCore`` the logic
of the batch results window (results.py; sessions and following new scans are
mixins in session.py and follow.py).  The Qt interface (gui_qt.py) subclasses them and
provides the widgets.  The logic talks to widgets only through a few duck-typed
objects with Tk-style calls (from the earlier Tk interface), which small Qt
adapters in gui_qt.py implement:

  self.var_<name>.get()/.set()        entry fields and check boxes
  self.cb[k], self.cb_type, ...       combo boxes: .get(), .set(), ["values"]
  self.lst                            scan list: curselection, selection_set/clear, see,
                                      delete, insert, get, size
  self.txt                            report: insert, delete, see
  self.lbl_ops                        label: configure(text=...)
  self.fig, self.ax, self.axr, self.canvas, self.toolbar, self.span   matplotlib

and through hooks the GUI implements: set_status, refresh_tree, process_events,
set_busy, bind_escape, select_peak_row, selected_peak, update_recent_menu.
Message boxes, file dialogs, forms and extra windows go through ``set_backend``.
"""

import copy
import datetime
import json
import os
import re
import time

import lmfit
import matplotlib
import numpy as np

from . import __version__
from .common import _FormResult  # noqa: F401  (tests answer dialogs through core)
from .common import (
    BG_NAMES,
    END,
    METHODS,
    NONE,
    BatchWindow,
    FormDialog,
    ImageWindow,
    SpectraWindow,
    TextWindow,
    filedialog,
    fmt,
    load_settings,
    messagebox,
    save_settings,
    scan_number,
    simpledialog,
)
from .dbsource import DatabaseMixin
from .follow import FollowMixin
from .results import BatchCore, batch_rows, merge_row, same_scan, sort_raw  # noqa: F401  (tests)
from .procedure import ProcedureMixin
from .session import SessionMixin
from .dataops import (COMBINE_OPS, average, average_scans, combine, mu_from_fluorescence,
                      tabulated_mu, transform)
from .dichro import POL_LABELS, POL_MODES, POL_WHAT, dichro_unpaired, pattern, pol_key
from .estimate import edge_guess, edge_guesses, find_peak_guesses, kiessig_guess, power_guess
from .models import (PARAM_SUFFIXES, SHAPE_PARAMS, STEP_RISE, STEP_TYPES, FitModel,
                     atan_derivative, compile_user_function, edge_derivative,
                     peak_suffixes, summation)
from .readers import (
    EMPTY,
    PendingScan,
    prefetch,
    stop_prefetch,
    Scan,
    get_xy,
    list_scan_files,
    read_folder_file,
    hdf5_tree,
    is_hdf5,
    is_scan_folder_file,
    read_file,
    temperature_columns,
)

# The detector ROI sums go into a column named after the detector -- eiger_roi,
# lamb_roi (images.roi_column).  'use ROI' always writes that one name for a
# detector, so that every scan of a batch is fitted on the same quantity.


def letters(n):
    """0 -> 'a', 25 -> 'z', 26 -> 'aa', 27 -> 'ab' ...: suffixes of added columns."""
    out = ""
    n += 1
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(ord("a") + r) + out
    return out


def parse_ranges(txt):
    """Scan number ranges start1,end1,step1,start2,end2,step2,... (end and step
    of the last range may be left out) -> [(numbers, description), ...]."""
    vals = [int(v) for v in txt.replace(";", ",").replace(" ", ",").split(",") if v]
    if not vals:
        raise ValueError("no scan numbers")
    out = []
    for k in range(0, len(vals), 3):
        a, b, step = (vals[k:k + 3] + [None, None])[:3]
        b = a if b is None else b
        step = abs(step or 1)
        if b < a:
            a, b = b, a
        out.append((list(range(a, b + 1, step)),
                    f"{a}" if a == b else f"{a} to {b} step {step}"))
    return out


def format_ranges(numbers):
    """Scan numbers -> 'start1,end1,step1,start2,...' as read by parse_ranges."""
    nums = list(numbers)
    out, k = [], 0
    while k < len(nums):
        a = nums[k]
        if k + 1 < len(nums) and nums[k + 1] > a:
            step = nums[k + 1] - a
            j = k + 1
            while j + 1 < len(nums) and nums[j + 1] - nums[j] == step:
                j += 1
            out.append(f"{a},{nums[j]},{step}")
            k = j + 1
        else:
            out.append(f"{a},{a},1")
            k += 1
    return ",".join(out)


FROM_FILE = "from file..."
THICK, THIN = "thick (self-absorption, A.7)", "thin / dilute (no self-absorption)"


class Core(SessionMixin, FollowMixin, ProcedureMixin, DatabaseMixin):
    """State and logic of the main window (see module docstring)."""

    def init_state(self):
        self.scans = []
        self.scan = None
        self.path = None
        self.batch_link = None  # (batch window, row dict) shown via a click in batch results
        self.results_window = None  # the one batch fit results window
        self.image_window = None  # the detector image window, while it is open
        self.spectra_window = None  # the fluorescence spectra window, while it is open
        self.roi_sums_cache = {}  # (scan path, roi box) -> sums, for 'use ROI'
        self.roi_stacks = {}      # path -> open ImageStack, the ROI_STACKS most recent
        self._roi_override = None  # a batch run's own ROI choice while it runs
        self.spectra_cubes = {}    # path -> SpectraCube, the ROI_STACKS most recent
        self.vortex_deadtime = True  # set from the spectra window
        # every ROI column made in this session -> 'pad' or 'vortex': recognised
        # here, not by its spelling -- a beamline column may well end in 'roi'
        self.roi_columns = {}
        self.extra_roi_columns = {}  # '<det>_roi2' -> ('pad' | 'vortex', k): ROI k + 2
        self.x = self.y = self.e = self.counts = None
        # how the helicities of a dichro scan are combined: kept here, not in the
        # drop-down, which shows 'none' (greyed) while another scan is shown
        self.pol_choice = "xmcd"
        self.var_pol = _PolVar(self)
        self.model = FitModel(peaks=[], bg_order=1)
        self.params = self.model.make_params()
        self.undo_stack = []
        self.result = None
        self.mode = None  # None | "addpeak" | "remove"
        self.span_mode = None  # "range" | "exclude"
        self.excluded = []  # list of (x0, x1)
        self.removed = set()  # x values of removed points
        self.ops = {"xexpr": "x", "yexpr": "y", "avg": 0, "op": "none", "other": None}
        self.batch_scans = ""
        self.batch_groups = ""
        self.batch_shared = "p*_hwhm, p*_shape"  # simultaneous fit: shared parameters
        self.corr_to_data = False
        self.labels = {"x": "", "y": "", "title": ""}
        self.range_user = False  # True once the user set the fit range explicitly
        self.folder_mode = False  # True: one scan file per scan, path is the folder
        self.db_source = None  # the experiment shown from the database (dbsource)
        self.show_model = False  # model curve hidden until estimate / add / fit / load
        self.settings = load_settings()
        # ROIs 2-4 of each detector: placed in the PAD / spectra windows, used
        # with 'use PAD ROI' / 'use Vortex ROI' beside ROI 1 (the main window's)
        self.extra_rois = self.read_extra_rois(self.settings.get("extra_rois"))
        self.user_cols = set()  # columns (x/y/mon/err) chosen by hand in the dropdowns

    # hooks with harmless defaults
    def process_events(self):
        pass

    def set_busy(self, busy):
        pass

    def update_avg_button(self, n):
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
        ("Nov 2026", "pydiffit 0.4-0.7: Qt interface (PySide6); batch results window with "
                     "saving, sorting and re-fits; knife-edge type 'edge'; average of marked "
                     "scans; summation; Ask Claude panel."),
        ("Dec 2026", "pydiffit 0.8: absorption coefficient from fluorescence and absorption "
                     "correction; Claude Code in a terminal works in the open window; batch "
                     "results with scan selection, comparison of runs and FITRES output; "
                     "public repository on GitHub."),
        ("Dec 2026", "pydiffit 0.9: on PyPI; simultaneous fits and procedures; detector "
                     "images and ROIs (Eiger, Lambda); Vortex fluorescence spectra; Stokes "
                     "fit; peak types atan and kiessig (X-ray reflectivity); EPICS .mda "
                     "files; pydiffit.nb for notebooks and scripts; Windows."),
        ("", "All versions in detail: CHANGELOG.md on GitHub."),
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
            title="Open data file (SPEC, ASCII, HDF5, FIO, MDA)",
            initialdir=self.start_dir("last_file_dir"),
            filetypes=[("All files", "*"), ("HDF5 / NeXus", "*.h5 *.hdf5 *.hdf *.nxs"),
                       ("FIO (SPECTRA)", "*.fio"), ("EPICS scan files (MDA)", "*.mda"),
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

    RECENT_KINDS = ("file", "folder", "session", "database")

    def recent_entries(self):
        """(kind, path) of the Open recent list; entries of a kind this version does
        not know (another version's) are left out."""
        return [(r[0], r[1]) for r in self.settings.get("recent", [])
                if isinstance(r, (list, tuple)) and len(r) >= 2 and r[0] in self.RECENT_KINDS]

    def remember(self, kind, path, catalog=None):
        """Store last folder / file location and the recent list in ~/.pydiffit.json.
        A database entry keeps the folder as recorded, and its catalogue."""
        entry = [kind, path]
        if kind == "database":
            entry.append(catalog)
        else:
            entry[1] = path = os.path.abspath(path)
            if kind == "folder":
                self.settings["last_folder"] = path
            else:
                self.settings["last_file_dir"] = os.path.dirname(path)
        recent = [r for r in self.settings.get("recent", []) if r[1] != path]
        self.settings["recent"] = ([entry] + recent)[:10]
        save_settings(self.settings)
        self.update_recent_menu()

    def open_recent(self, kind, path, catalog=None):
        if kind == "database":  # its folder if this computer sees it, else the database
            self.open_experiment(path, catalog=catalog)
            return
        if kind == "folder" and not os.path.exists(path):  # a beamline folder: its runs
            self.open_experiment(path, from_db=True, quiet=True)
            if (self.db_source or {}).get("path") == path:
                return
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
        if self.db_source:
            self.reload_database(quiet=quiet)
            return
        sel = self.lst.curselection()
        cur = self.scans[sel[0]].name if sel else None
        if self.folder_mode:
            cur_path = getattr(self.scans[sel[0]], "path", None) if sel else None
            self.open_folder(self.path, select_path=cur_path, select_name=cur, quiet=quiet)
        else:
            self.open_file(self.path, keep_selection=sel, quiet=quiet)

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
        self.db_source = None
        self.remember("file", path)
        idx = keep_selection[0] if keep_selection else 0
        self.set_scans(path, scans, os.path.basename(path), idx, reset=not keep_selection)
        self.set_status(f"Read {len(scans)} scan(s) from {path}")

    def open_folder(self, folder, select_path=None, select_name=None, quiet=False):
        """Folder of scan files, one scan per file (APS POLAR / Bluesky HDF5, FIO).
        SPEC and other files in the folder are ignored; open them with Open file.

        Lazy: only the file names are listed, so the scans appear at once; the files
        are read in short slices while the GUI stays usable (fill_slice), visible
        rows and the newest scans first.  Files read before and unchanged since are
        taken from a cache (Reload, Follow new scans)."""
        try:
            names = list_scan_files(folder)
        except OSError as exc:
            if quiet:
                self.set_status(f"Read error {folder}: {exc}")
            else:
                messagebox.showerror("Read error", f"{folder}\n\n{exc}")
            return
        if not names:
            if not quiet:
                messagebox.showinfo("Open folder", f"No HDF5, FIO or MDA scan files found in\n{folder}")
            return
        scans = []
        for fn in names:
            path = os.path.join(folder, fn)
            got = self.cached_scans(path)
            if got is None or got == EMPTY:
                scans.append(PendingScan(path, empty=got == EMPTY))
            else:
                scans += got  # [] = not a scan file: left out
        idx = len(scans) - 1  # newest scan by default
        stem = select_name.split()[0] if select_name else None
        for i, sc in enumerate(scans):
            if (select_path and os.path.abspath(getattr(sc, "path", "")) == os.path.abspath(select_path)
                    and (select_name is None or getattr(sc, "pending", False) or sc.name == select_name)) \
                    or (not select_path and stem and sc.name.split()[0] == stem):
                idx = i
                break
        reloading = (select_path or select_name) is not None and self.folder_mode \
            and self.path == folder
        self._listed_names = set(names)  # also files that are no scans (Follow new scans)
        self._follow_retry = {}
        self._fill_gen = getattr(self, "_fill_gen", 0) + 1  # stops a fill still running
        self.folder_mode = True
        self.db_source = None
        self.remember("folder", folder)
        self.set_scans(folder, scans, f"{os.path.basename(folder)}/  (scan folder)", idx,
                       reset=not reloading)
        self.start_fill()

    # ---------------------------------------------------------------- lazy folder reading
    def cached_scans(self, path):
        """Scans of a folder file read before and unchanged since (same time and
        size): a list ([] = not a scan file), EMPTY for a file without data yet, or
        None if not known."""
        hit = getattr(self, "_scan_cache", {}).get(path)
        if hit is None:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        return hit[1] if hit[0] == (st.st_mtime_ns, st.st_size) else None

    def read_scan_file(self, path):
        """read_folder_file with the cache: list of scans, EMPTY, or []."""
        got = self.cached_scans(path)
        if got is not None:
            return got
        try:
            st = os.stat(path)
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            return []
        got = read_folder_file(path)
        if not hasattr(self, "_scan_cache"):
            self._scan_cache = {}
        self._scan_cache[path] = (key, got)  # read again only when the file changes
        return got

    def resolve_scan(self, i, retry=False):
        """Read the file of list entry i if it is still pending (retry: also files
        that had no data yet) and put its scan(s) in place; a file that is not a
        scan file is removed from the list.  Returns True if the entry now holds a
        scan with data."""
        sc = self.scans[i]
        if not getattr(sc, "pending", False):
            return True
        if sc.empty and not retry:
            return False
        if retry:
            getattr(self, "_scan_cache", {}).pop(sc.path, None)
            getattr(self, "_frame_verdicts", {}).pop(sc.path, None)  # its detector file too
        got = self.read_scan_file(sc.path)
        if isinstance(got, list) and not got:  # not a scan file
            del self.scans[i]
            self.lst.remove(i)
            return False
        new = got if got != EMPTY else [PendingScan(sc.path, empty=True)]
        self.scans[i:i + 1] = new
        self.lst.set_text(i, new[0].name)
        self.mark_frames(i, new[0], verify=True)
        for k, extra in enumerate(new[1:], start=1):  # several entries in one HDF5 file
            self.lst.insert(i + k, extra.name)
            self.mark_frames(i + k, extra, verify=True)
        return not getattr(new[0], "pending", False)

    def pending_count(self):
        return sum(getattr(s, "pending", False) and not s.empty for s in self.scans)

    def schedule(self, fn):
        """Run fn later from the event loop (GUI hook).  Without a GUI the queued
        calls run one after another here (no recursion, also for large folders)."""
        queue = self.__dict__.setdefault("_sched_queue", [])
        queue.append(fn)
        if getattr(self, "_sched_running", False):
            return
        self._sched_running = True
        try:
            while queue:
                queue.pop(0)()
        finally:
            self._sched_running = False

    def visible_rows(self):
        """Rows of the scan list on screen (GUI hook)."""
        vis = getattr(self.lst, "visible_rows", None)
        return vis() if vis else range(0)

    def start_fill(self):
        gen = self._fill_gen
        self._fill_next = len(self.scans) - 1  # newest first
        # the masters' first bytes read ahead in threads, in the order of the fill:
        # the network storage's wait for each file overlaps (readers.prefetch)
        stop_prefetch(getattr(self, "_prefetch", None))
        self._prefetch = prefetch(
            [s.path for s in reversed(self.scans)
             if getattr(s, "pending", False) and not s.empty])
        if self.pending_count():
            self.set_status(f"Reading {self.pending_count()} scan files of {self.path} ...")
            self.schedule(lambda: self.fill_slice(gen))
        else:
            self.fill_done()

    def next_pending(self, visible=()):
        for i in visible:
            if i < len(self.scans) and getattr(self.scans[i], "pending", False) \
                    and not self.scans[i].empty:
                return i
        while self._fill_next >= 0:
            i = self._fill_next
            self._fill_next -= 1
            if i < len(self.scans) and getattr(self.scans[i], "pending", False) \
                    and not self.scans[i].empty:
                return i
        return None

    def fill_slice(self, gen, budget=0.005):
        """Read pending folder files for about `budget` seconds, then give the GUI
        the time back; stops when another folder was opened (gen)."""
        if gen != getattr(self, "_fill_gen", None):
            return
        if getattr(self, "_batch_running", False):
            # a batch run selects scans by list position: reading on could remove
            # entries (files that are no scans) and shift them; wait until it is done
            self.schedule(lambda: self.fill_slice(gen))
            return
        t0 = time.monotonic()
        visible = self.visible_rows()  # once per slice: asking the widget is not free
        while time.monotonic() - t0 < budget:
            i = self.next_pending(visible)
            if i is None:
                self.fill_done()
                return
            self.resolve_scan(i)
        n = self.pending_count()
        self.set_status(f"Reading scan files of {self.path}: {len(self.scans) - n} of "
                        f"{len(self.scans)} ...")
        self.schedule(lambda: self.fill_slice(gen))

    def fill_done(self):
        empty = sum(getattr(s, "empty", False) for s in self.scans)
        fmts = [getattr(sc, "meta", {}).get("format") for sc in self.scans
                if not hasattr(sc, "_meta")]
        nfio, nmda = fmts.count("fio"), fmts.count("mda")
        n = len(self.scans) - empty
        nh5 = n - nfio - nmda
        kinds = ", ".join(t for t in (f"{nh5} HDF5" if nh5 else "", f"{nfio} FIO" if nfio else "",
                                       f"{nmda} MDA" if nmda else "") if t)
        msg = f"Read {n} scans ({kinds}) from {self.path}" if n else f"No scans read from {self.path}"
        if empty:
            msg += f"; {empty} file(s) without data (yet)"
        if self.folder_mode:  # MDA maps are left out of the list: say so
            try:
                nmaps = sum(f.lower().endswith(".mda") for f in list_scan_files(self.path)) - nmda
            except OSError:
                nmaps = 0
            if nmaps > 0:
                msg += f"; {nmaps} MDA map(s) (2-D) skipped: pydiffit reads 1-D scans"
        self.set_status(msg)

    def set_scans(self, path, scans, label, idx, reset=True):
        stop_prefetch(getattr(self, "_prefetch", None))  # files of the data shown before
        self._prefetch = None
        if reset:
            self.clear_model()
        self.path = path
        # mu(E) scans (absorption from fluorescence) stay, to correct scans of other folders
        names = {sc.name for sc in scans}
        keep = [sc for sc in self.scans if not hasattr(sc, "_meta")  # lazy: no data loads
                and sc.meta.get("mu_from_fluorescence") and sc.name not in names]
        self.scans = scans = list(scans) + keep
        self.show_directory(path if self.folder_mode else os.path.dirname(os.path.abspath(path)))
        lbl = getattr(self, "lbl_file", None)  # a GUI may show the file elsewhere
        if lbl is not None:
            lbl.configure(text=label)
        # Reload must see detector files written since: a scan found without
        # any is asked again, those found with them are kept
        self._frame_verdicts = {p: v for p, v in getattr(self, "_frame_verdicts", {}).items()
                                if any(v)}
        # Other data, or the same files re-read: the sums may be stale, and an
        # open stack of a file rewritten since holds the old frames.
        self.roi_sums_cache.clear()
        self.close_roi_stacks()
        self.lst.delete(0, END)
        for s in scans:
            text = s.name
            meta = getattr(s, "_meta", None)  # lazy scans: do not load data here
            title = (meta if meta is not None else s.meta).get("title")
            if title and not self.folder_mode:
                text += f"  {title}"
            self.lst.insert(END, text)
            self.mark_frames(END, s)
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

    def open_images(self):
        """Show the area-detector frames belonging to the current scan.

        The frames are not in the scan file: an areaDetector writer puts them in
        a file of its own beside it (eiger/scan_000310.h5), and the scan file
        keeps only the totals the EPICS stats plugins made of them while the scan
        ran, over an ROI that is recorded nowhere.  The window re-sums the frames
        over an ROI chosen here instead.
        """
        from .images import image_path_for_scan

        path = getattr(self.scan, "path", None) or self.path
        if not path or not os.path.isfile(path) or not is_hdf5(path):
            messagebox.showinfo("PAD images", "The current scan is not from an HDF5 file.")
            return
        images = image_path_for_scan(path)
        if not images:
            messagebox.showinfo(
                "PAD images",
                f"No PAD file belongs to {os.path.basename(path)}.\n\n"
                "The scan recorded no PAD frames, or the file they went "
                "to was left behind when the data was copied.")
            return
        old = self.image_window
        if old is not None and old.is_open() and old.stack.path == images:
            old.raise_window()  # already showing these frames
            return
        try:
            win = ImageWindow(self, self.scan, images)
        except Exception as exc:  # unreadable file, pyqtgraph missing, ...
            messagebox.showerror("PAD images", str(exc))
            return
        self.image_window = win
        win.raise_window()

    # 'use ROI' re-sums the frames of every scan it shows, so what it reads is
    # worth keeping.  The two caches hold very different things: the sums are
    # n_frames floats (about 1.3 kB for an 82-frame scan), while an open stack
    # holds a crop of every frame, about 10 MB.  Hence 64 against 4.
    ROI_SUMS = 64
    ROI_STACKS = 4

    # scans with detector files: camera frames blue, fluorescence spectra green,
    # both red -- each with a tooltip too, so the colour is not the only sign
    FRAME_COLOR = "#1a6fc4"
    SPECTRA_COLOR = "#1e8c3a"
    BOTH_COLOR = "#c0392b"
    DETECTOR_TIPS = {FRAME_COLOR: "PAD frames on disk (Ctrl+I to show them)",
                     SPECTRA_COLOR: "fluorescence spectra on disk (Ctrl+E to show them)",
                     BOTH_COLOR: "PAD frames and fluorescence spectra on disk "
                                 "(Ctrl+I, Ctrl+E)"}

    def mark_frames(self, i, scan, verify=False):
        """Colour row ``i`` by the detector files that scan can use: blue for
        camera frames, green for fluorescence spectra, red for both.

        From what the master records (images.detector_kinds): a detector file
        it links that is on disk.  Read when the background reading reaches the
        scan (``verify``), which opens the master anyway; until then a scan has
        no colour.  The answer is kept per file, so Reload need not ask again
        -- except a scan without detector files, whose file may have been
        written since (set_scans).  A run of the database is coloured from what
        the database records (LazyDBScan.detector_kinds), without its master.
        """
        color = getattr(self.lst, "set_color", None)
        path = getattr(scan, "path", None)
        if color is None or not path:
            return
        verdicts = self.__dict__.setdefault("_frame_verdicts", {})
        own = getattr(scan, "detector_kinds", None)  # a run of the database knows
        got = own() if own is not None else verdicts.get(path)
        if got is None:
            if not verify and getattr(scan, "pending", False):
                return  # coloured when its master is read
            from .images import detector_kinds

            got = verdicts[path] = detector_kinds(path)
        frames, spectra = got
        tone = (self.BOTH_COLOR if frames and spectra else self.FRAME_COLOR if frames
                else self.SPECTRA_COLOR if spectra else None)
        color(i, tone, tip=self.DETECTOR_TIPS.get(tone, ""))

    def roi_box(self):
        """The ROI as (centre x, centre y, width x, width y) from the GUI fields."""
        return (self._float(self.var_roi_cx, 0.0), self._float(self.var_roi_cy, 0.0),
                self._float(self.var_roi_w, 20.0), self._float(self.var_roi_h, 20.0))

    @staticmethod
    def roi_kind_of(value):
        """'pad', 'vortex' or None from a choice -- also the True/False that
        procedures and the agent of earlier versions give for the PAD ROI."""
        if value in (True, "pad"):
            return "pad"
        if value == "vortex":
            return "vortex"
        return None

    def roi_kind(self):
        """Which ROI makes Y: 'pad' (Eiger, Lambda), 'vortex', or None -- the
        main-window ticks, or a batch run's own choice while it runs."""
        override = getattr(self, "_roi_override", None)
        if override is not None:
            return self.roi_kind_of(override)
        if getattr(self, "var_use_roi", None) and self.var_use_roi.get():
            return "pad"
        if getattr(self, "var_use_vortex", None) and self.var_use_vortex.get():
            return "vortex"
        return None

    def use_roi(self):
        """The PAD ROI (Eiger, Lambda) makes Y."""
        return self.roi_kind() == "pad"

    def use_vortex(self):
        """The Vortex ROI (fluorescence spectra) makes Y."""
        return self.roi_kind() == "vortex"

    # ---- the Vortex ROI: an energy band and the elements summed
    def vortex_band(self):
        lo = self._float(self.var_vortex_lo, 0.0)
        hi = self._float(self.var_vortex_hi, 0.0)
        return (min(lo, hi), max(lo, hi))

    def vortex_is_set(self):
        lo, hi = self.vortex_band()
        return hi > lo and hi > 0

    def ev_per_bin(self):
        from .spectra import DEFAULT_EV_PER_BIN

        try:
            return float(self.settings.get("spectra_ev_per_bin", DEFAULT_EV_PER_BIN))
        except (TypeError, ValueError):
            return DEFAULT_EV_PER_BIN

    @staticmethod
    def parse_elements(text, n):
        """Element numbers (from 1) in 'all', '1,2,4' or '1-4' -> 0-based list,
        those beyond the detector's ``n`` dropped."""
        text = (text or "").strip().lower()
        if text in ("", "all"):
            return list(range(n))
        out = []
        for part in re.split(r"[,\s]+", text):
            if not part:
                continue
            a, _, b = part.partition("-")
            try:
                lo, hi = int(a), int(b or a)
            except ValueError:
                continue
            out += [k - 1 for k in range(min(lo, hi), max(lo, hi) + 1)
                    if 1 <= k <= n and k - 1 not in out]
        return sorted(out)

    def vortex_note(self):
        lo, hi = self.vortex_band()
        el = (self.var_vortex_el.get() or "all").strip()
        return f"{lo:.3f}-{hi:.3f} keV el {el}"

    def ensure_vortex(self, cube):
        """Give an unset Vortex band the tallest line of this detector, 0.3 keV wide."""
        if self.vortex_is_set():
            return
        c = cube.peak_kev(self.ev_per_bin())
        self.var_vortex_lo.set(f"{c - 0.15:.3f}")
        self.var_vortex_hi.set(f"{c + 0.15:.3f}")

    def spectra_cube(self, path):
        """An open SpectraCube for ``path``, keeping the ROI_STACKS most recent."""
        from .spectra import SpectraCube

        cube = self.spectra_cubes.pop(path, None)
        if cube is None:
            cube = SpectraCube(path)
        self.spectra_cubes[path] = cube
        while len(self.spectra_cubes) > self.ROI_STACKS:
            self.spectra_cubes.pop(next(iter(self.spectra_cubes)))
        return cube

    def vortex_key(self, path):
        return (path, "vortex", self.vortex_band(), (self.var_vortex_el.get() or "all").strip(),
                self.ev_per_bin(), bool(self.vortex_deadtime))

    def vortex_sums_for(self, scan):
        """(sums, column name, errors) of the Vortex ROI for ``scan``, or None if
        it has no fluorescence spectra; each element dead-time corrected."""
        from .images import roi_column
        from .spectra import spectra_path_for_scan

        path = getattr(scan, "path", None)
        if not path:
            return None
        if self.vortex_is_set() and self.vortex_key(path) in self.roi_sums_cache:
            return self.roi_sums_cache[self.vortex_key(path)]
        found = spectra_path_for_scan(path)
        if not found:
            return None
        try:
            cube = self.spectra_cube(found)
            self.ensure_vortex(cube)
            key = self.vortex_key(path)
            if key in self.roi_sums_cache:
                return self.roi_sums_cache[key]
            b0, b1 = cube.bin_range(*self.vortex_band(), self.ev_per_bin())
            elements = self.parse_elements(self.var_vortex_el.get(), cube.n_elements)
            sums, errors = cube.roi_sums(b0, b1, elements, self.vortex_deadtime)
            got = (sums, roi_column(found, path), errors)
        except Exception as exc:
            self.spectra_cubes.pop(found, None)
            self.set_status(f"{scan.name}: could not read the fluorescence spectra ({exc})")
            return None
        self.roi_sums_cache[key] = got
        while len(self.roi_sums_cache) > self.ROI_SUMS:
            del self.roi_sums_cache[next(iter(self.roi_sums_cache))]
        return got

    def vortex_changed(self, retake_y=False):
        """The Vortex band, elements or tick changed: sums are stale; re-show."""
        self.roi_sums_cache.clear()
        if retake_y:
            self.user_cols.discard("y")
            self.user_cols.discard("err")
        win = self.spectra_window
        if win is not None and win.is_open():
            win.follow_band(self.vortex_band(), self.var_vortex_el.get())
        if self.use_vortex() or retake_y:
            self.select_scan()

    def roi_ticked(self, which, on):
        """A 'use PAD ROI' / 'use Vortex ROI' tick: only one ROI can make Y, so
        ticking one unticks the other."""
        if getattr(self, "_ticking", False):
            return  # the other tick, unticked from here: nothing more to do
        other = self.var_use_vortex if which == "pad" else self.var_use_roi
        self._ticking = True
        try:
            if on and not other.get():
                self.remember_columns()  # no ROI in use until now: what to go back to
            if on and other.get():
                other.set(False)
                self.drop_roi_columns("vortex" if which == "pad" else "pad")
            if not on and not other.get():  # no ROI makes Y any more
                self.drop_roi_columns(which)
                if which == "pad":
                    self.roi_changed()
                else:
                    self.vortex_changed()
                self.restore_columns()
            elif which == "pad":
                self.roi_changed(retake_y=True)
            else:
                self.vortex_changed(retake_y=True)
        finally:
            self._ticking = False

    def drop_roi_columns(self, kind, ks=None):
        """Take the ROI columns 'use ROI' put in out of every loaded scan, once
        they are no longer kept up to date: those of ROI 1 and ROIs 2-4 of
        ``kind`` ('pad' or 'vortex'), or with ``ks`` only those of ROIs k + 2.
        Left in, they would hold the sums of wherever the ROI was last, ready
        to be picked as Y or monitor by mistake; ticking again brings them
        back.  The columns added by hand (<det>_roi1_a ...) stay.  Returns
        True if the shown scan lost a column."""
        shown = False
        for scan in self.scans:
            put = getattr(scan, "roi_put", None)
            if not put:
                continue
            copies = getattr(scan, "roi_copies", None) or {}
            for name in list(put):
                extra = self.extra_roi_columns.get(name)
                if name in copies or self.roi_columns.get(name) != kind:
                    continue
                if ks is not None and (extra is None or extra[1] not in ks):
                    continue
                put.discard(name)
                if scan.columns.pop(name, None) is not None and scan is self.scan:
                    shown = True
                scan.columns.pop(name + "_err", None)
        return shown

    def remember_columns(self):
        """Y, monitor and error as they are before an ROI is switched on, and
        whether each was picked by hand."""
        self._columns_before_roi = {k: (self.cb[k].get(), k in self.user_cols)
                                    for k in ("y", "mon", "err")}

    def restore_columns(self):
        """The ROI was switched off: Y, monitor and error go back to what they
        were before it was switched on -- a hand-picked column if it was one,
        else the scan's own default -- not left on ROI columns."""
        before = getattr(self, "_columns_before_roi", None) or {}
        self._columns_before_roi = None
        for k in ("y", "mon", "err"):
            value, by_hand = before.get(k, (None, False))
            self.user_cols.discard(k)
            if by_hand:
                self.user_cols.add(k)
                self.cb[k].set(value)  # kept by select_scan if the scan has it
        self.select_scan()

    def roi_note(self):
        cx, cy, w, h = (int(round(v)) for v in self.roi_box())
        bg = [str(k + 2) for k, r in enumerate(self.extra_rois["pad"])
              if r.get("bg") and r["v"] is not None]
        return f"{cx},{cy} {w}x{h}" + (f" - BG ROI {','.join(bg)}" if bg else "")

    def roi_base(self, name):
        """ROI 1's column of the detector an ROI column comes from: 'eiger_roi'
        for 'eiger_roi3', itself for ROI 1's own."""
        return name[:-1] if name in self.extra_roi_columns else name

    def extra_roi_note(self, kind, k):
        """ROI k + 2 as roi_note / vortex_note write ROI 1."""
        _, v = self.extra_roi(kind, k)
        if v is None:
            return f"ROI {k + 2}"
        if kind == "pad":
            cx, cy, w, h = (int(round(a)) for a in v)
            return f"ROI {k + 2}: {cx},{cy} {w}x{h}"
        el = (self.var_vortex_el.get() or "all").strip()
        return f"ROI {k + 2}: {v[0]:.3f}-{v[1]:.3f} keV el {el}"

    def roi_is_set(self):
        """False for the zeros a fresh session starts with, which are no ROI."""
        cx, cy, w, h = self.roi_box()
        return w >= 1 and h >= 1 and bool(cx or cy)

    def ensure_roi(self, stack):
        """Give an unset ROI this detector's default (a stored ROI, else 20 x 20
        on the beam centre), so 'use ROI' never sums the corner of the frame."""
        if self.roi_is_set():
            return
        for var, value in zip((self.var_roi_cx, self.var_roi_cy, self.var_roi_w,
                               self.var_roi_h), stack.default_roi()):
            var.set(str(int(round(value))))

    def reset_roi(self):
        """Put the ROI back to what the shown scan's detector file gives.

        A rectangle saved in the file if there is one, else 20 x 20 on the beam
        centre the detector recorded -- the same default an unset ROI takes.
        The ROI the beamline itself summed over (eiger_stats1) cannot be
        recovered from these files: they record no geometry for it.
        """
        from .images import image_path_for_scan

        path = getattr(self.scan, "path", None)
        images_path = image_path_for_scan(path) if path else None
        if not images_path:
            self.set_status("reset ROI: the shown scan has no PAD frames to take "
                            "the default from")
            return
        try:
            box = self.roi_stack(images_path).default_roi()
        except Exception as exc:
            self.set_status(f"reset ROI: could not read the PAD file ({exc})")
            return
        for var, value in zip((self.var_roi_cx, self.var_roi_cy, self.var_roi_w,
                               self.var_roi_h), box):
            var.set(str(int(round(value))))
        # ticked ROIs 2-4 go back to their default too, on ROI 1's new centre
        ticked = [k for k, r in enumerate(self.extra_rois["pad"]) if r["on"]]
        for k in ticked:
            self.set_extra_roi("pad", k, values=self.default_extra_roi("pad", k))
        if ticked:
            self.extra_rois_changed("pad", retake=False)
        self.roi_changed()  # re-sums with 'use ROI', and moves the image window's ROI
        self.set_status(f"ROI reset to {self.roi_note()}"
                        + (f" (and ROI {', '.join(str(k + 2) for k in ticked)})" if ticked else ""))

    # ---- ROIs 2-4: set in the detector windows, applied beside ROI 1
    N_EXTRA_ROIS = 3
    EXTRA_ROI_WIDTHS = (30, 40, 50)        # PAD ROI 2, 3, 4: square, on ROI 1's centre
    EXTRA_BAND_FACTORS = (1.5, 2.0, 2.5)   # Vortex: ROI 1's band widened, as 30/40/50 vs 20

    @classmethod
    def read_extra_rois(cls, saved):
        """{'pad': [...], 'vortex': [...]}, each N_EXTRA_ROIS of {'on', 'v'}; 'v' is
        (cx, cy, w, h) or (lo, hi), or None while unset.  Anything malformed
        (an old or hand-edited settings file) is taken as unset."""
        out = {}
        for kind, n in (("pad", 4), ("vortex", 2)):
            rows = []
            got = (saved or {}).get(kind) if isinstance(saved, dict) else None
            for k in range(cls.N_EXTRA_ROIS):
                item = got[k] if isinstance(got, list) and k < len(got) else None
                on, v, bg = False, None, False
                if isinstance(item, dict):
                    on = bool(item.get("on"))
                    bg = on and kind == "pad" and bool(item.get("bg"))
                    try:
                        v = [float(a) for a in item.get("v")]
                        v = v if len(v) == n else None
                    except (TypeError, ValueError):
                        v = None
                rows.append({"on": on, "v": v, "bg": bg})
            out[kind] = rows
        return out

    def store_extra_rois(self):
        """Into the settings, which are written when a window closes or at quit."""
        self.settings["extra_rois"] = {k: [dict(on=r["on"], v=r["v"], bg=bool(r.get("bg")))
                                           for r in rows]
                                       for k, rows in self.extra_rois.items()}

    def default_extra_roi(self, kind, k):
        """ROI k + 2's starting place: ROI 1's centre, wider."""
        if kind == "pad":
            cx, cy, _, _ = self.roi_box()
            w = float(self.EXTRA_ROI_WIDTHS[k])
            return [float(round(cx)), float(round(cy)), w, w]
        lo, hi = self.vortex_band()
        c, half = (lo + hi) / 2, (hi - lo) / 2 * self.EXTRA_BAND_FACTORS[k]
        return [round(max(0.0, c - half), 3), round(c + half, 3)]

    def ensure_extra_rois(self, kind):
        """Give unset ROIs 2-4 their default -- once ROI 1 itself is set, as it
        is where they start from."""
        if not (self.roi_is_set() if kind == "pad" else self.vortex_is_set()):
            return
        changed = False
        for k, r in enumerate(self.extra_rois[kind]):
            if r["v"] is None:
                r["v"] = self.default_extra_roi(kind, k)
                changed = True
        if changed:
            self.store_extra_rois()

    def extra_bands_on_lines(self, ks, lines):
        """{k: (lo, hi)} for Vortex ROIs ``ks`` (k + 2): each on the first of
        ``lines`` (energies, most prominent first) that ROI 1 and the other
        ROIs leave free, as wide as ROI 1.  Free means the new band would not
        overlap theirs.  A ROI with no line left keeps the old
        default, ROI 1's band widened."""
        lo, hi = self.vortex_band()
        half = (hi - lo) / 2 if hi > lo else 0.15
        taken = [(lo, hi)] + [tuple(r["v"]) for j, r in enumerate(self.extra_rois["vortex"])
                              if j not in ks and r["v"] is not None]
        out = {}
        for k in ks:
            c = next((e for e in lines
                      if all(not (min(b) - half < e < max(b) + half) for b in taken)), None)
            if c is None:
                out[k] = tuple(self.default_extra_roi("vortex", k))
                continue
            out[k] = (round(max(0.0, c - half), 3), round(c + half, 3))
            taken.append(out[k])
        return out

    def extra_roi(self, kind, k):
        """(on, values) of ROI k + 2 of ``kind``."""
        r = self.extra_rois[kind][k]
        return r["on"], (list(r["v"]) if r["v"] is not None else None)

    def extra_roi_bg(self, kind, k):
        """Whether ROI k + 2 of ``kind`` is a background ROI (BG)."""
        return bool(self.extra_rois[kind][k].get("bg"))

    def set_extra_roi(self, kind, k, on=None, values=None, bg=None):
        """Set ROI k + 2 (only what is given); True if anything changed.

        ``bg`` (PAD only): the ROI is background, subtracted from ROI 1.  A
        background ROI is a ticked one -- its own column comes too -- so
        ticking BG ticks the ROI, and unticking the ROI unticks BG."""
        r = self.extra_rois[kind][k]
        old = (r["on"], r["v"], bool(r.get("bg")))
        if on is not None:
            r["on"] = bool(on)
            if not on:
                r["bg"] = False
        if bg is not None and kind == "pad":
            r["bg"] = bool(bg)
            if bg:
                r["on"] = True
        if values is not None:
            r["v"] = [float(a) for a in values]
        if r["on"] and r["v"] is None:
            r["v"] = self.default_extra_roi(kind, k)
        if (r["on"], r["v"], bool(r.get("bg"))) == old:
            return False
        self.store_extra_rois()
        if old[0] and not r["on"] and self.drop_roi_columns(kind, [k]):
            self.select_scan()  # Y or monitor on that column goes back to the default
        return True

    def background_boxes(self):
        """(cx, cy, w, h) of the PAD ROIs 2-4 ticked as background (BG)."""
        return tuple(tuple(r["v"]) for r in self.extra_rois["pad"]
                     if r.get("bg") and r["v"] is not None)

    def roi1_sums(self, stack, box=None, progress=None):
        """(sums, errors) of PAD ROI 1 (``box``, else the main window's) in
        ``stack``, less the background of the BG ROIs if any are ticked;
        errors None for plain Poisson.  None if ``progress`` aborted."""
        from .images import background_subtracted

        box = tuple(self.roi_box() if box is None else box)
        bgs = self.background_boxes()
        if not bgs:
            got = stack.roi_sums(*box, progress=progress)
            return None if got is None else (got, None)
        return background_subtracted(stack, box, bgs, progress)

    def roi_key(self, path):
        """What ROI 1's sums for the scan file ``path`` depend on."""
        return (path, self.roi_box(), self.background_boxes())

    def extra_roi_boxes(self, kind):
        """[(k, values)] of the ticked ROIs 2-4 of ``kind``; column ``<base>{k + 2}``."""
        return [(k, tuple(r["v"])) for k, r in enumerate(self.extra_rois[kind])
                if r["on"] and r["v"] is not None]

    def restore_extra_rois(self, saved):
        """ROIs 2-4 from a session or procedure; one without them keeps the current."""
        if not saved:
            return
        self.extra_rois = self.read_extra_rois(saved)
        self.store_extra_rois()
        for kind in ("pad", "vortex"):
            self.extra_rois_changed(kind, retake=False)

    def extra_rois_changed(self, kind, retake=True):
        """ROIs 2-4 moved or were ticked: sums are stale; the window follows,
        and the scan is shown again when that detector's ROI is in use."""
        self.roi_sums_cache.clear()
        win = self.image_window if kind == "pad" else self.spectra_window
        if win is not None and win.is_open():
            win.follow_extra_rois()
        if retake and self.roi_kind() == kind:
            self.select_scan()

    def extra_key(self, path, kind, values):
        key = ("extra", path, kind, tuple(values))
        if kind == "vortex":
            key += ((self.var_vortex_el.get() or "all").strip(), self.ev_per_bin(),
                    bool(self.vortex_deadtime))
        return key

    def cache_sums(self, key, got):
        self.roi_sums_cache[key] = got
        while len(self.roi_sums_cache) > self.ROI_SUMS:
            del self.roi_sums_cache[next(iter(self.roi_sums_cache))]

    def extra_roi_sums(self, scan, kind, compute=True):
        """[(k, sums, errors)] of the ticked ROIs 2-4 for ``scan``; those not
        cached are left out with ``compute=False``.  Never raises."""
        from .images import image_path_for_scan
        from .spectra import spectra_path_for_scan

        path = getattr(scan, "path", None)
        if not path:
            return []
        self.ensure_extra_rois(kind)
        boxes = self.extra_roi_boxes(kind)
        out, missing = [], []
        for k, v in boxes:
            got = self.roi_sums_cache.get(self.extra_key(path, kind, v))
            if got is not None:
                out.append((k,) + got)
            else:
                missing.append((k, v))
        if not missing or not compute:
            return out
        try:
            if kind == "pad":
                found = image_path_for_scan(path)
                if not found:
                    return out
                stack = self.roi_stack(found)
                # with ROI 1, so the crop read once covers them all
                sums = stack.roi_sums_many([self.roi_box()] + [v for _, v in missing])[1:]
                got = [(k, v, s, None) for (k, v), s in zip(missing, sums)]
            else:
                found = spectra_path_for_scan(path)
                if not found:
                    return out
                cube = self.spectra_cube(found)
                elements = self.parse_elements(self.var_vortex_el.get(), cube.n_elements)
                got = []
                for k, v in missing:
                    b0, b1 = cube.bin_range(*v, self.ev_per_bin())
                    s, e = cube.roi_sums(b0, b1, elements, self.vortex_deadtime)
                    got.append((k, v, s, e))
        except Exception as exc:
            self.set_status(f"{scan.name}: could not sum ROIs 2-4 ({exc})")
            return out
        for k, v, s, e in got:
            self.cache_sums(self.extra_key(path, kind, v), (s, e))
            out.append((k, s, e))
        return sorted(out, key=lambda t: t[0])

    def apply_extra_rois(self, scan, kind, base, compute=True):
        """Put the ticked ROIs 2-4 into ``scan`` as ``<base>2`` .. ``<base>4``,
        beside ROI 1's ``base``; fixed names, overwritten, like ROI 1's.
        Returns the names put in."""
        names = []
        for k, sums, errors in self.extra_roi_sums(scan, kind, compute):
            name = self.put_roi_column(scan, sums, name=f"{base}{k + 2}", quiet=True,
                                       errors=errors, kind=kind)
            if name:
                self.extra_roi_columns[name] = (kind, k)
                names.append(name)
        return names

    def roi_changed(self, retake_y=False):
        """The ROI moved, or the tick was flipped: the cached sums are stale now.

        The open stacks are not: they hold the frames, not the sums, which is
        what makes nudging the ROI cheap.  ``retake_y`` forgets a hand-picked y
        column, so that ticking 'use ROI' actually shows the ROI rather than
        silently losing to a column chosen earlier.
        """
        self.roi_sums_cache.clear()
        if retake_y:
            self.user_cols.discard("y")
            self.user_cols.discard("err")
        win = self.image_window
        if win is not None and win.is_open():
            win.follow_roi(self.roi_box())  # the rectangle follows the numbers
        if self.use_roi() or retake_y:
            self.select_scan()

    def follow_image_window(self, scan):
        """Show this scan's frames / spectra in the windows that are open and
        follow the scan list.

        Not during a batch: reading a file per scan to draw it would slow the
        run down and flicker through the scans for no benefit.
        """
        if getattr(self, "_batch_running", False):
            return
        from .images import image_path_for_scan
        from .spectra import spectra_path_for_scan

        path = getattr(scan, "path", None)
        for win, finder in ((self.image_window, image_path_for_scan),
                            (self.spectra_window, spectra_path_for_scan)):
            if win is not None and win.is_open() and win.follows():
                win.show_scan(scan, finder(path) if path else None)

    def close_roi_stacks(self):
        for st in self.roi_stacks.values():
            st.close()
        self.roi_stacks.clear()

    def roi_stack(self, path):
        """An open ImageStack for ``path``, keeping the ROI_STACKS most recent.

        Holding a few open makes nudging the ROI on the scan being worked on
        instant, because the crop is already in memory; evicting the rest keeps
        that bounded at tens of MB rather than growing with the folder.
        """
        from .images import ImageStack

        st = self.roi_stacks.pop(path, None)
        if st is None:
            st = ImageStack(path)
        self.roi_stacks[path] = st  # reinserted last = most recently used
        while len(self.roi_stacks) > self.ROI_STACKS:
            self.roi_stacks.pop(next(iter(self.roi_stacks))).close()
        return st

    def roi_sums_for(self, scan):
        """(per-frame ROI sums, column name) for ``scan``, or None if it has no
        frames.  The name is the detector's: eiger_roi, lamb_roi.

        Raises nothing: a scan whose frames cannot be read is treated as a scan
        without frames, with the reason in the status bar, because this runs for
        every scan shown and a dialog per scan would be unusable.
        """
        from .images import image_path_for_scan, roi_column

        path = getattr(scan, "path", None)
        if not path:
            return None
        if self.roi_is_set():  # checked first: it saves opening the master
            key = self.roi_key(path)
            if key in self.roi_sums_cache:
                return self.roi_sums_cache[key]
        images_path = image_path_for_scan(path)
        if not images_path:
            return None
        try:
            stack = self.roi_stack(images_path)
            self.ensure_roi(stack)
            key = self.roi_key(path)
            if key in self.roi_sums_cache:
                return self.roi_sums_cache[key]
            values, errors = self.roi1_sums(stack)
            sums = (values, roi_column(images_path, path), errors)
        except Exception as exc:  # unreadable frames, missing filter, ...
            bad = self.roi_stacks.pop(images_path, None)
            if bad is not None:
                bad.close()
            self.set_status(f"{scan.name}: could not read the PAD frames ({exc})")
            return None
        self.roi_sums_cache[key] = sums
        while len(self.roi_sums_cache) > self.ROI_SUMS:
            del self.roi_sums_cache[next(iter(self.roi_sums_cache))]
        return sums

    def apply_roi(self, scan, compute=True):
        """With 'use ROI' on, put this scan's ROI sums in as <detector>_roi.

        ``compute=False`` uses only sums already cached, for drawing the other
        marked scans: reading every one of 50 marked scans on a click would hold
        the window for many seconds.

        Always the same column name for a detector, overwritten: the batch keeps
        the columns shown at the start for every scan, so a scan that ended up
        with 'eiger_roi_2' instead would quietly be fitted on its own detector
        column.
        Returns the name, or None when the scan has no frames (or spectra).
        """
        kind = self.roi_kind()
        path = getattr(scan, "path", None)
        if kind == "pad":
            got = self.roi_sums_for(scan) if compute else \
                self.roi_sums_cache.get(self.roi_key(path))
        elif kind == "vortex":
            got = self.vortex_sums_for(scan) if compute else \
                self.roi_sums_cache.get(self.vortex_key(path))
        else:
            return None
        if got is None:
            return None
        sums, name, errors = got
        name = self.put_roi_column(scan, sums, name=name, quiet=True, errors=errors, kind=kind)
        if name:
            self.apply_extra_rois(scan, kind, name, compute)
        return name

    def put_roi_column(self, scan, values, name, quiet=False, errors=None, kind="pad"):
        """Write ROI sums into ``scan`` as ``name``, with Poisson errors.

        The quiet half of add_roi_column: columns only, no dialogs and no column
        selection, so it can be called from select_scan without recursing.
        Returns the name, or None when the lengths do not match.  ``errors``:
        given by the caller (e.g. dead-time corrected sums), else Poisson.
        ``kind``: 'pad' or 'vortex', the ROI the column comes from.
        """
        values = np.asarray(values, float)
        n = len(next(iter(scan.columns.values()), ()))
        if len(values) != n:
            # 1:1 everywhere seen so far, including dichroic scans, where a
            # 41-point scan has 82 rows and 82 frames.  Where it is not, the
            # frames would have to be matched to the points by time.
            msg = (f"The detector file has {len(values)} frames but {scan.name} has "
                   f"{n} points, so the ROI sums cannot be used as a column.")
            if quiet:
                self.set_status(msg)
            else:
                messagebox.showerror("ROI column", msg)
            return None
        scan.columns[name] = values
        if not hasattr(scan, "roi_put"):
            scan.roi_put = set()
        scan.roi_put.add(name)  # for drop_roi_columns
        # Poisson errors of a sum of counts; a sum of 0 would give a zero error
        # and an infinite weight in the fit, so the floor is one count.
        scan.columns[name + "_err"] = (np.sqrt(np.maximum(values, 1.0)) if errors is None
                                       else np.maximum(np.asarray(errors, float), 1e-12))
        # scan.meta["error_column"] is left alone: it is the scan's own default
        # error column, which Y goes back to when the ROI is switched off (whoever
        # shows the ROI column picks its _err explicitly)
        self.roi_columns[name] = kind
        return name

    def open_spectra(self):
        """Show the fluorescence spectra (Vortex) belonging to the current scan."""
        from .spectra import spectra_path_for_scan

        path = getattr(self.scan, "path", None) or self.path
        if not path or not os.path.isfile(path) or not is_hdf5(path):
            messagebox.showinfo("Fluorescence spectra",
                                "The current scan is not from an HDF5 file.")
            return
        found = spectra_path_for_scan(path)
        if not found:
            messagebox.showinfo(
                "Fluorescence spectra",
                f"No fluorescence-spectra file belongs to {os.path.basename(path)}.\n\n"
                "The scan recorded no multi-element spectra, or the file they went to "
                "was left behind when the data was copied.")
            return
        old = self.spectra_window
        if old is not None and old.is_open() and old.path == found:
            old.raise_window()
            return
        try:
            win = SpectraWindow(self, self.scan, found)
        except Exception as exc:  # unreadable file, pyqtgraph missing, ...
            messagebox.showerror("Fluorescence spectra", str(exc))
            return
        self.spectra_window = win
        win.raise_window()

    def add_roi_column(self, scan, values, note="", base="det_roi", errors=None,
                       kind="pad", key=None):
        """Put per-frame ROI sums into ``scan`` as a new column and show them.

        The column goes into the scan's own columns dict, so it is offered in the
        drop-downs like any other and can be fitted.  It is never written to the
        file.  It survives Reload, which hands back the cached scan, but not a
        scan read afresh -- another folder, or the file changing on disk.  A
        session records the column shown, not its numbers, so it does not bring
        the column back either; 'Write data + fit' is what keeps the numbers.

        ``base`` is the detector's column name (eiger_roi, lamb_roi); the column
        is ``<base>1_a``, ``<base>1_b``, ... -- a copy of ROI 1, never to be
        mistaken for ROI 2's ``<base>2``.  ``key`` says what was summed (the
        ROI, the band ...): the same key on the same scan again shows the
        column made for it rather than adding an identical one.  Returns the
        name, or None.
        """
        copies = self.roi_copies(scan)
        if key is not None:
            for name, k in copies.items():
                if k == key and name in scan.columns:
                    self.show_roi_column(scan, name)
                    self.set_status(f"'{name}' already holds this ROI")
                    return name
        # A hand-added ROI gets its own column, so two can be compared.  The
        # automatic path (apply_roi) does the opposite and always overwrites.
        n = 0
        while True:
            name = f"{base}1_{letters(n)}"
            if name not in scan.columns and name not in copies:
                break
            n += 1
        if self.put_roi_column(scan, values, name=name, errors=errors,
                               kind=kind) is None:
            return None
        copies[name] = key
        self.show_roi_column(scan, name)
        self.set_status(f"Added column '{name}'{' (' + note + ')' if note else ''}; "
                        "it is not written to the file")
        return name

    @staticmethod
    def roi_copies(scan):
        """{column: what was summed} of the ROI columns added by hand to ``scan``."""
        copies = getattr(scan, "roi_copies", None)
        if copies is None:
            copies = scan.roi_copies = {}
        return copies

    def show_roi_column(self, scan, name):
        """Plot ROI column ``name`` (with its errors) if ``scan`` is shown."""
        if scan is not self.scan:
            return
        self.user_cols.discard("y")
        self.user_cols.discard("err")
        self.select_scan()
        self.cb["y"].set(name)
        self.cb["err"].set(name + "_err")
        self.column_chosen("y")

    def step_scan(self, d, step=1):
        """Previous (d = -1) / next (d = 1) scan, ``step`` scans at a time (the
        window steps with Up/Down in the scan list; this is for scripts)."""
        if not self.scans:
            return
        step = max(1, int(step))
        sel = self.lst.curselection()
        self.show_scan_index((sel[0] if sel else 0) + d * step)
        self.avg_off_if_changed()

    def avg_off_if_changed(self):
        """Switch 'Average marked' off when the marking no longer matches the
        averaged scans (selection changed by hand); True if it was switched off."""
        avg = self.avg_indices()
        if avg and set(avg) != set(self.lst.curselection()):
            self.ops["avg_scans"] = []
            self.load_xy()
            self.set_status("average of scans switched off")
            return True
        return False

    def scan_list_changed(self):
        """The user changed the selection in the scan list."""
        avg = self.avg_indices()
        if avg and set(avg) != set(self.lst.curselection()):
            self.ops["avg_scans"] = []
            self.select_scan()
            self.set_status("average of scans switched off")
            return
        self.select_scan()

    def show_scan_index(self, i):
        i = min(max(i, 0), len(self.scans) - 1)
        self.lst.selection_clear(0, END)
        self.lst.selection_set(i)
        self.lst.see(i)
        self.select_scan()

    SELECT_HISTORY = 20

    def remember_selection(self, text):
        """Put a selection at the top of the select field's history (kept in the
        settings, so it is there again at the next start)."""
        hist = [h for h in self.settings.get("select_history", []) if h != text]
        self.settings["select_history"] = ([text] + hist)[:self.SELECT_HISTORY]
        save_settings(self.settings)
        self.show_select_history()

    def select_range(self, text=None):
        """Select scans by scan number from several ranges given as
        start1,end1,step1,start2,end2,step2,... (end and step of the last range
        may be left out), e.g. 863,905,6,950,960,1 for a batch fit.  With `text`
        (scripted use) it goes into the select field and errors are raised."""
        if text is not None:
            self.var_rsel.set(text)
        try:
            ranges = parse_ranges(self.var_rsel.get())
        except ValueError:
            if text is not None:
                raise
            messagebox.showinfo("Select scans", "Give scan numbers as "
                                "start1,end1,step1,start2,end2,step2,...")
            return
        wanted, spans = [], []
        for nums, span in ranges:
            wanted += [n for n in nums if n not in wanted]
            spans.append(span)
        index = {scan_number(sc, i): i for i, sc in enumerate(self.scans)}
        found = [index[n] for n in wanted if n in index]
        missing = [n for n in wanted if n not in index]
        self.lst.selection_clear(0, END)
        for i in found:
            self.lst.selection_set(i)
        if found:
            self.lst.see(found[0])
            self.lst.activate(found[0])
            self.select_scan()  # programmatic selection sends no signal: show them
            self.avg_off_if_changed()
        if found:
            self.remember_selection(self.var_rsel.get().strip())
        msg = f"Selected {len(found)} scans ({'; '.join(spans)})"
        if missing:
            msg += f"; not in file: {', '.join(map(str, missing[:10]))}" + \
                   (" ..." if len(missing) > 10 else "")
        msg += ". Press 'Batch run' to fit or sum them." if len(found) > 1 else ""
        note = getattr(self, "overlay_note", "") if found and self.var_show_marked.get() else ""
        self.set_status(msg + (f" {note}." if note else ""))
        return found

    def select_scan(self, reset_columns=False):
        sel = self.lst.curselection()
        if not sel:
            return
        n = len(self.scans)
        if not self.resolve_scan(sel[0], retry=getattr(self.scans[sel[0]], "empty", False)):
            if len(self.scans) < n:  # not a scan file: removed, show the neighbour
                if self.scans:
                    self.show_scan_index(min(sel[0], len(self.scans) - 1))
                return
            self.scan = self.scans[sel[0]]  # file without data (yet): nothing to show
            self.x = self.y = self.e = self.counts = None
            self._overlay = []  # nor the scans marked with another one
            self.redraw()
            self.set_status(f"{os.path.basename(self.scan.path)}: no data (yet)")
            return
        scan = self.scans[sel[0]]
        if not scan.labels():  # a run of the database before its first point
            self.scan = scan
            self.x = self.y = self.e = self.counts = None
            self._overlay = []
            self.redraw()
            err = scan.meta.get("error")  # the database did not answer
            first = str(err).splitlines()[0] if err else ""
            self.set_status(f"{scan.name.split()[0]}: {first}  (Reload tries again)" if err
                            else f"{scan.name}: no points yet")
            return
        # 'use ROI': re-sum the detector frames into eiger_roi before the column
        # lists are built, so it is offered and can be picked like any column.
        # Every route that shows a scan comes through here, the batch loop too.
        roi_name = self.apply_roi(scan)
        kind = self.roi_kind()
        if kind and roi_name is None and not getattr(self, "_batch_running", False):
            what = "PAD frames" if kind == "pad" else "fluorescence spectra"
            self.set_status(f"{scan.name}: no {what}, showing its own columns")
        self.follow_image_window(scan)
        old = {k: c.get() for k, c in self.cb.items()}
        labels = scan.labels()
        self.cb["x"]["values"] = labels
        self.cb["y"]["values"] = labels
        self.cb["mon"]["values"] = [NONE] + labels
        self.cb["err"]["values"] = [NONE] + labels
        defaults = {"x": scan.default_x, "y": scan.default_y,
                    "mon": scan.default_mon or NONE,
                    "err": scan.meta.get("error_column", NONE)}
        if roi_name:  # the point of 'use ROI' is to plot and fit the ROI sums
            defaults["y"] = roi_name
            defaults["err"] = roi_name + "_err"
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
        if roi_name and getattr(self, "_batch_running", False):
            # run_batch keeps the columns shown at the start for every scan, which
            # would keep a detector column when the run was asked to use the ROI
            self.cb["y"].set(roi_name)
            self.cb["err"].set(roi_name + "_err")
        new_scan = scan is not self.scan
        if new_scan:
            self.removed = set()
        self.scan = scan
        self.load_xy(keep_range=not reset_columns)
        if new_scan and len(sel) == 1 and not getattr(self, "_no_auto", False):
            self.auto_estimate_fit()

    def auto_estimate_fit(self):
        """'auto estimate' / 'auto fit' on a newly shown scan."""
        if self.x is None or not (self.var_auto_est.get() or self.var_auto_fit.get()):
            return
        if self.var_auto_est.get() or not self.model.peaks:
            self.estimate(quiet=True)
        if self.var_auto_fit.get() and self.model.peaks:
            res = self.do_fit(quiet=True)
            self.set_status(f"{self.scan.name}: " + (f"fitted (chi2_red = {res.redchi:.3g})"
                            if res is not None and res.success else "auto fit failed"))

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

    def avg_indices(self):
        """List indices of the scans averaged by 'Average marked' (empty: off)."""
        names = self.ops.get("avg_scans") or []
        idx = {s.name: j for j, s in enumerate(self.scans)}
        return [idx[n] for n in names if n in idx]

    @staticmethod
    def other_columns(scan, xc, yc, mc, ec):
        """Columns of the scan to combine with: the current ones where it has them,
        else its own defaults, e.g. p2_integral (with p2_integral_err) when
        p1_integral is shown and both were sent from the batch results."""
        cols = scan.columns
        x = xc if xc in cols else scan.default_x
        y = yc if yc in cols else scan.default_y
        m = mc if mc in cols else None
        if ec in cols and y == yc:
            e = ec
        elif ec and y + "_err" in cols:
            e = y + "_err"
        else:
            e = scan.meta.get("error_column") if ec else None
            e = e if e in cols else None
        return x, y, m, e

    def scan_data(self, scan, use_avg=False):
        """x, y, err, counts for a scan with the current columns, weighting,
        data operations and data corrections applied.  use_avg: the shown data
        is the average of the marked scans (if set) instead of the scan alone."""
        xc, yc, mc, ec = self.current_columns()
        pol = self.pol_mode()
        x, y, e, counts = get_xy(scan, xc, yc, mc, ec, self._float(self.var_norm, 1.0),
                                 self._float(self.var_wa, 1.0), self._float(self.var_wb, 0.0),
                                 return_counts=True, pol=pol)
        ops = self.ops
        modified = False
        avg_idx = self.avg_indices() if use_avg else []
        if len(avg_idx) > 1:
            sets = []
            for j in avg_idx:
                if self.resolve_scan(j):
                    member = self.scans[j]
                    # get_xy takes the same y from every member and has no fallback,
                    # so a member without the ROI column would fail with a bare
                    # KeyError: give it the column, or say plainly why it cannot
                    if self.roi_columns.get(yc) and self.roi_columns[yc] == self.roi_kind():
                        got = self.apply_roi(member)
                        if got is None:
                            what = ("PAD frames" if self.roi_kind() == "pad"
                                    else "fluorescence spectra")
                            raise ValueError(f"{member.name.split()[0]} has no {what}, so it "
                                             "cannot be averaged on the ROI sums.")
                        if got != self.roi_base(yc):
                            raise ValueError(f"{member.name.split()[0]} was taken with "
                                             f"another detector ({got}, not {yc}): the ROI "
                                             "sums of two detectors cannot be averaged.")
                        if yc not in member.columns:
                            raise ValueError(f"{member.name.split()[0]}: {yc} could not be "
                                             "summed, so it cannot be averaged on it.")
                    elif self.roi_kind() and self.roi_columns.get(mc) == self.roi_kind():
                        self.apply_roi(member)  # normalised by an ROI: the member needs it too
                    sets.append(get_xy(member, xc, yc, mc, ec,
                                       self._float(self.var_norm, 1.0),
                                       self._float(self.var_wa, 1.0),
                                       self._float(self.var_wb, 0.0), pol=pol))
            x, y, e = average_scans(sets)
            modified = True
        if ops["op"] != "none" and ops["other"] is not None and ops["other"] < len(self.scans):
            other = self.scans[ops["other"]]
            b = get_xy(other, *self.other_columns(other, xc, yc, mc, ec),
                       self._float(self.var_norm, 1.0), self._float(self.var_wa, 1.0),
                       self._float(self.var_wb, 0.0), pol=pol)
            x, y, e = combine((x, y, e), b, ops["op"])
            modified = True
        if ops["xexpr"].strip() not in ("", "x") or ops["yexpr"].strip() not in ("", "y"):
            x, y, e = transform(x, y, e, ops["xexpr"], ops["yexpr"])
            modified = modified or ops["yexpr"].strip() not in ("", "y")
        if ops.get("abs"):
            y, e = self.absorption_corrected(x, y, e)
            modified = True
        if ops["avg"]:
            x, y, e = average(x, y, e, ops["avg"])
            modified = True
        if self.corr_to_data and self.model.corr.active():
            f = self.model.corr.factor(x)
            y, e = y / f, e / f
            modified = True
        if modified or counts is None or len(counts) != len(x):
            counts = None
        return x, y, e, counts

    def pol_mode(self):
        """'xmcd', 'xas', 'asym', 'plus', 'minus' or 'all': how the helicities of a
        dichro scan are combined (Polarization drop-down); other scans ignore it."""
        return self.pol_choice

    def set_pol_mode(self, mode, reload=True):
        """Choose how dichro scans are shown ('xmcd', 'all', or a drop-down text)."""
        self.pol_choice = pol_key(mode)
        self.show_pol_state(bool(self.scan is not None and pattern(self.scan)))
        if reload:
            self.load_xy()

    def pol_changed(self):
        """The drop-down was changed (it is enabled for dichro scans only)."""
        text = self.cb_pol.get()
        if text in POL_MODES:
            self.set_pol_mode(text)

    def show_pol_state(self, dichro):
        """The drop-down: the choice for a dichro scan, else greyed 'none'."""

    def load_xy(self, keep_range=True):
        if self.scan is None:
            return
        try:
            self.x, self.y, self.e, self.counts = self.scan_data(self.scan, use_avg=True)
        except Exception as exc:
            # said under the columns and in the status bar, no dialog to close: the
            # next scan is a click (or a key) away
            self.not_shown(f"cannot be shown: {exc}")
            return
        if len(self.x) == 0:
            self.not_shown("no valid points")
            return
        from .spectra import incident_kev
        self.model.xrr.energy_scan = incident_kev(self.scan) or 0.0  # XRR: q from 2theta
        self.update_ops_label()
        self._overlay = self.selection_overlay()
        xmin, xmax = self.get_range()
        inside = xmin is not None and np.sum((self.x >= xmin) & (self.x <= xmax)) >= 5
        if not keep_range or not inside or not self.range_user:
            self.full_range(draw=False)
        self.result = None
        self.redraw(autoscale=True)

    def not_shown(self, why):
        """The shown scan has no data to draw: an empty plot (not the scan before),
        and why, in red under the columns and in the status bar."""
        name = self.scan.name.split()[0] if self.scan is not None else "scan"
        msg = f"{name}: {why}"
        self.x = self.y = self.e = self.counts = None
        self._overlay = []
        self.result = None
        self.redraw()
        self.lbl_ops.configure(text=msg)
        self.set_status(msg)

    def selection_overlay(self):
        """(name, x, y) of the other selected scans, with the same columns and data
        operations as the shown scan, drawn behind it to check them before a batch run."""
        sel = self.lst.curselection()
        if len(sel) < 2:
            return []
        for i in sorted(sel, reverse=True):  # may insert/remove list entries
            if i < len(self.scans):
                self.resolve_scan(i)
        out = []
        yc = self.current_columns()[1]
        roi = self.roi_kind() is not None and self.roi_columns.get(yc) == self.roi_kind()
        not_yet = 0
        skipped = {}  # reason -> scan labels: marked, but not drawn
        for i in self.lst.curselection():
            sc = self.scans[i] if i < len(self.scans) else None
            if sc is None or sc is self.scan:
                continue
            if getattr(sc, "pending", False):  # a file still being written, or unreadable
                skipped.setdefault("no data yet", []).append(sc.name.split()[0])
                continue
            if roi:
                got = self.apply_roi(sc, compute=False)
                if got is None:
                    not_yet += 1  # sums not read yet: drawn once shown, or after a batch
                    continue
                if got != self.roi_base(yc) or yc not in sc.columns:
                    continue  # another detector: its sums are another quantity
            try:
                x, y, _, _ = self.scan_data(sc)
            except KeyError as exc:  # a temperature loop or count among theta scans
                skipped.setdefault(f"no column {exc.args[0]}", []).append(sc.name.split()[0])
                continue
            except Exception as exc:
                skipped.setdefault(str(exc).splitlines()[0][:60] or type(exc).__name__,
                                   []).append(sc.name.split()[0])
                continue
            if len(x):
                out.append((sc.name, np.asarray(x, float), np.asarray(y, float)))
            else:
                skipped.setdefault("no valid points", []).append(sc.name.split()[0])
        self.overlay_note = ""  # read by select_range, whose message would hide it
        if not_yet:
            self.overlay_note = (f"{not_yet} marked scans not drawn: their ROI sums are read "
                                 "when each is shown, or by the batch run")
        elif skipped:
            n = sum(len(v) for v in skipped.values())
            why = "; ".join(f"{reason}: {', '.join(names[:4])}"
                            + (f" and {len(names) - 4} more" if len(names) > 4 else "")
                            for reason, names in skipped.items())
            self.overlay_note = f"{n} marked scan{'s' if n > 1 else ''} not drawn ({why})"
        if self.overlay_note:
            self.set_status(self.overlay_note)
        return out

    def refresh_overlay(self):
        """Draw the marked scans again, after the marking was set without the
        scan being shown anew (the end of a batch run)."""
        self._overlay = self.selection_overlay()
        self.redraw()

    def avg_label(self):
        """'N scans: first … last' while 'Average marked' is on, else None."""
        names = [self.scans[j].name for j in self.avg_indices()]
        return f"{len(names)} scans: {names[0]} … {names[-1]}" if len(names) > 1 else None

    def shown_overlay(self):
        """The other marked scans as drawn: none with 'show marked scans' off."""
        return getattr(self, "_overlay", []) if self.var_show_marked.get() else []

    def update_ops_label(self):
        o = self.ops
        parts = []
        if o["xexpr"].strip() not in ("", "x"):
            parts.append(f"x -> {o['xexpr']}")
        if o["yexpr"].strip() not in ("", "y"):
            parts.append(f"y -> {o['yexpr']}")
        n = len(self.avg_indices())
        self.update_avg_button(n if n > 1 else 0)
        if n > 1:
            parts.append(f"average of {n} marked scans")
        pat = pattern(self.scan) if self.scan is not None else ""
        self.show_pol_state(bool(pat))
        if pat and self.pol_mode() != "all":
            parts.insert(0, f"{POL_WHAT[self.pol_mode()]} of the {pat} rows at each point")
        elif self.scan is not None and self.pol_mode() != "all" and dichro_unpaired(self.scan):
            pos = self.scan.meta.get("pol_positioner") or "the phase retarder"
            parts.insert(0, f"dichro scan, but the helicities ({pos}) do not repeat in "
                            "groups: all rows shown")
        if o["avg"]:
            parts.append(f"averaged to {o['avg']} pts")
        if o["op"] != "none" and o["other"] is not None:
            parts.append(f"{o['op']} {self.scans[o['other']].name}")
        if o.get("abs"):
            parts.append(f"absorption corrected with {o['abs']['name']}")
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
            # a fit range beyond the data widens the view to show how the fit
            # continues; Full (range_user off) returns to the default view
            beyond = self.range_beyond_data()
            self.redraw(autoscale=not self.range_user or beyond
                        or getattr(self, "_view_widened", False))
            self._view_widened = beyond

    def range_beyond_data(self):
        """The user's fit range reaches past the data on either side."""
        xmin, xmax = self.get_range()
        if not self.range_user or xmin is None or self.x is None or not len(self.x):
            return False
        return xmin < np.nanmin(self.x) or xmax > np.nanmax(self.x)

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
        if kind in STEP_TYPES and height is None and self.x is not None:
            self.edge_start(k, center)
        if kind in ("power", "powerbelow") and height is None and self.x is not None:
            self.apply_power_guess(k, center)
        if kind == "kiessig" and self.x is not None:
            self.apply_kiessig_guess(k)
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
        lo, h, c, w = edge_guess(self.x[m], self.y[m], center,
                                 STEP_RISE.get(self.model.peaks[k - 1], 1.1456))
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

    def xrr_missing(self):
        """Why reflectivity x cannot be turned into q (no energy), else ''."""
        if self.model.xrr.ready():
            return ""
        return ("XRR: the X-ray energy is not known (no energy column or md:energy in "
                "this scan). Give it in Model > XRR settings.")

    def apply_kiessig_guess(self, k):
        """Start values of the reflectivity film k (estimate.kiessig_guess) from the fit
        range: level, thickness, roughness and fringe contrast; for a single peak the
        background starts at zero.  Returns False (status message) if not possible."""
        if self.xrr_missing():
            self.set_status(self.xrr_missing())
            return False
        m = self.mask()
        x = self.model.xrr
        g = kiessig_guess(x.q(self.x[m]), self.y[m], x.qc, err=self.e[m])
        if g is None:
            self.set_status("Estimate: no fringes found above the critical edge "
                            f"(qc = {fmt(x.qc)} 1/A; needs 8 positive points).")
            return False
        vals = dict(zip((f"p{k}_height", f"p{k}_center", f"p{k}_hwhm", f"p{k}_shape"), g))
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
        elif kind == "kiessig":  # reflectivity of one film
            if self.xrr_missing():
                if not quiet:
                    messagebox.showinfo("Estimate", self.xrr_missing())
                self.set_status(self.xrr_missing())
                return
            self.model.peaks = [kind]
            self.params = self.model.make_params()
            if not self.apply_kiessig_guess(1):
                return
        elif kind in STEP_TYPES:  # knife-edge scan, XAS edge: estimated as steps
            lo, guesses = edge_guesses(self.x[m], self.y[m], n, err=self.e[m],
                                       rise=STEP_RISE[kind])
            if not guesses:
                self.set_status("Estimate: no edge found.")
                return
            self.model.peaks = [kind] * min(len(guesses), 10)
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
        if "kiessig" in self.model.peaks and self.xrr_missing():
            if not quiet:
                messagebox.showerror("Fit", self.xrr_missing())
            self.set_status(self.xrr_missing())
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

    def show_results_window(self):
        """Fit > Batch results window: the one results window, empty if there are no
        results yet, e.g. to place it on the screen before the first batch run."""
        win = self.fit_results_window()
        if win is None:
            win = self.results_window = BatchWindow(self, [], [], raw_rows=[])
        win.raise_window()
        return win

    def merge_rows(self, new_rows, sort=None, select=None, kind="fit"):
        """Put fit results into the one batch results window: a row of a scan that is
        there already is replaced, other rows are added; their place follows the
        window's sorting (scan number by default), or the end in a hand-made order.
        Without a window a new one is opened, sorted by `sort` (key, descending).
        kind "sum": summation columns are added to the row of the scan (merge_row)."""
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
                    merged = merge_row(raw[j], r, kind)
                    if select is r:
                        select = merged
                    raw[j] = merged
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

    def add_sum_to_results(self):
        """Put the summation of the current scan (background points of the SUM row)
        into the batch results: added to the scan's row if it is there."""
        if self.scan is None or self.x is None:
            return
        pts = self.su_points()
        if pts is None:
            return
        if self.mask().sum() < sum(pts) + 2:
            messagebox.showerror("Summation", f"Only {int(self.mask().sum())} points in the fit "
                                 f"range, not enough for {pts[0]}+{pts[1]} background points.")
            return
        row = self.meta_row(self.scan, self.scans.index(self.scan))
        row.update(self.summation_values(*pts))
        row["ok"] = bool(np.isfinite(row["su_integral"]))
        row["su_points_left_right"] = f"{pts[0]}+{pts[1]}"
        old = self.fit_results_window()
        replaced = old is not None and any(same_scan(r, row) for r in old.raw_rows)
        win = self.merge_rows([row], select=row, kind="sum")
        self.batch_link = None
        i = next((k for k, r in enumerate(win.raw_rows) if same_scan(r, row)), 0)
        self.set_status(f"{'Updated' if replaced else 'Added'} summation of {self.scan.name} "
                        f"in the batch results (row {i + 1} of {len(win.raw_rows)})")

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
        results find their scans again when the same data are loaded.  A row of
        averaged scans belongs to the first of them."""
        name = (row.get("_avg_scans") or [row.get("scan")])[0]

        def same(scan):
            src, rsrc = getattr(scan, "path", None), row.get("_source")
            if src and rsrc:  # folder files: by file (labels appear only once read)
                return os.path.abspath(src) == os.path.abspath(rsrc) and \
                    (getattr(scan, "pending", False) or scan.name == name)
            return scan.name == name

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
        if src and (st.get("database") or st.get("folder_mode")) and not os.path.exists(src) \
                and not any(self.find_scan(r) is not None for r in rows):
            # from the database: as saved, or a scan folder this computer does not see
            db = st.get("database") or {}
            self.open_experiment(src, db.get("name"), from_db=True, catalog=db.get("catalog"),
                                 quiet=True)
            self.process_events()
        elif src and os.path.exists(src) and not any(self.find_scan(r) is not None for r in rows):
            if st.get("folder_mode"):
                self.open_folder(src)
            else:
                self.open_file(src)
            self.process_events()
        win = self.merge_rows(rows, sort=(st.get("sort", "scan_number"),
                                          st.get("sort_desc", False)))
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

    NO_WIDTH = ("power", "powerbelow", "ba", "uf", "harm", "harmc",
                "kiessig")  # w is not a width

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
            for k, kind in enumerate(self.model.peaks, start=1):
                if kind == "kiessig":
                    lines.append(f"p{k} XRR film: thickness = {self.pm(P[f'p{k}_center'])} A,"
                                 f"  roughness = {self.pm(P[f'p{k}_hwhm'])} A,"
                                 f"  contrast = {self.pm(P[f'p{k}_shape'])}")
            if "kiessig" in self.model.peaks:
                lines.append(self.xrr_note())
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

    # ---- plot style: presets of the ticks above the plot
    PLOT_TICKS = ("var_connect", "var_errbars", "var_others_points", "var_scan_names")
    PLOT_PRESETS = {"Fit": (False, True, False, False),       # the shown scan to fit
                    "Compare": (True, False, True, True)}    # all scans alike
    # the other scans drawn as points: tab10 without the shown scan's blue and
    # the fit's red; past eight the colours come round again with another marker
    OTHER_COLORS = ("tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:pink",
                    "tab:gray", "tab:olive", "tab:cyan")
    OTHER_MARKERS = ("o", "s", "^", "D", "v")
    MAX_NAMED = 12  # scans named in the legend; the rest as '+ N more'

    def plot_ticks(self):
        """(connect, error bars, other scans as points, scan names); the Fit
        preset where there are no ticks (scripts, the notebook)."""
        if not all(hasattr(self, a) for a in self.PLOT_TICKS):
            return self.PLOT_PRESETS["Fit"]
        return tuple(bool(getattr(self, a).get()) for a in self.PLOT_TICKS)

    def apply_plot_style(self, saved):
        """Style and ticks from the settings (or a session): {'style', 'ticks'}."""
        saved = saved if isinstance(saved, dict) else {}
        style = saved.get("style") if saved.get("style") in self.PLOT_PRESETS else None
        ticks = saved.get("ticks")
        if not (isinstance(ticks, (list, tuple)) and len(ticks) == len(self.PLOT_TICKS)):
            ticks = self.PLOT_PRESETS[style or "Fit"]
        self._styling = True
        try:
            for attr, on in zip(self.PLOT_TICKS, ticks):
                getattr(self, attr).set(bool(on))
            self.cb_plot_style.set(self.style_of(ticks))
        finally:
            self._styling = False

    def style_of(self, ticks):
        """The preset these ticks are, or 'Custom'."""
        ticks = tuple(bool(t) for t in ticks)
        return next((name for name, p in self.PLOT_PRESETS.items() if p == ticks), "Custom")

    def plot_style_chosen(self, name):
        """A preset chosen above the plot: its ticks, and the plot drawn so."""
        if name in self.PLOT_PRESETS:
            self.apply_plot_style({"style": name})
        else:  # 'Custom' chosen by hand: nothing to set, show what the ticks are
            self.cb_plot_style.set(self.style_of(self.plot_ticks()))
        self.store_plot_style()
        self.redraw(rescale_y=True)

    def plot_tick_changed(self):
        """A tick above the plot: the drop-down says which preset that is now."""
        if getattr(self, "_styling", False):
            return
        self.cb_plot_style.set(self.style_of(self.plot_ticks()))
        self.store_plot_style()
        self.redraw(rescale_y=True)

    def store_plot_style(self):
        """Into the settings, written when pydiffit quits."""
        ticks = self.plot_ticks()
        self.settings["plot_style"] = {"style": self.style_of(ticks), "ticks": list(ticks)}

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
        overlay = self.shown_overlay()
        connect, errbars, as_points, names = self.plot_ticks()
        cmap = matplotlib.colormaps["viridis"]
        n_other = len(overlay)
        for k, (name, xo, yo) in enumerate(overlay):
            if deriv:
                o = np.argsort(xo, kind="stable")
                xo, yo = xo[o], yo[o]
                ok = np.diff(xo) != 0
                yo = np.diff(yo)[ok] / np.diff(xo)[ok]
                xo = (xo[:-1] + xo[1:])[ok] / 2
            if names:  # each named, up to MAX_NAMED; the rest in one entry
                label = (name.split()[0] if k < self.MAX_NAMED else
                         f"+ {n_other - self.MAX_NAMED} more" if k == self.MAX_NAMED else None)
            else:
                label = f"{n_other} other selected" if k == 0 else None
            if as_points:
                # open markers: told from the shown scan's filled ones at a glance
                ax.plot(xo, yo, ls="-" if connect else "none", lw=1, ms=4, zorder=1,
                        mfc="none", mew=1,
                        marker=self.OTHER_MARKERS[(k // len(self.OTHER_COLORS))
                                                  % len(self.OTHER_MARKERS)],
                        color=self.OTHER_COLORS[k % len(self.OTHER_COLORS)], label=label)
            else:
                ax.plot(xo, yo, "-", lw=0.8, alpha=0.6, zorder=1,
                        color=cmap(k / max(1, n_other - 1)), label=label)
        avg = self.avg_label()
        data_label = f"average ({len(self.avg_indices())} scans)" if avg else "data"
        if names and n_other and self.scan is not None and not avg:
            data_label = self.scan.name.split()[0]  # named like the others
        fmt = "o-" if connect else "o"
        if deriv:  # knife edges: dy/dx shows the beam profile
            xd, yd, ed = self.derivative_data(m)
            ax.errorbar(xd, yd, ed if errbars else None, fmt=fmt, ms=3, lw=1, color="tab:blue",
                        ecolor="tab:blue", elinewidth=0.6, label=f"{data_label} dy/dx", zorder=2)
        else:
            ax.errorbar(self.x[m], self.y[m], self.e[m] if errbars else None, fmt=fmt, ms=3,
                        lw=1, color="tab:blue", ecolor="tab:blue", elinewidth=0.6,
                        label=data_label, zorder=2)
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
        ax.set_title(self.labels["title"] or (f"average of {avg}" if avg else
                                              self.scan.name if self.scan else ""), fontsize=10)
        st = getattr(self, "stokes_main", None)
        if st and self.scan is not None and st["scan"] == self.scan.name and self.x is not None:
            xs = np.linspace(np.nanmin(self.x), np.nanmax(self.x), 400)
            ax.plot(xs, st["res"]["curve"](xs), "--", color="black", lw=1, label="Stokes fit")
        if self.var_logy.get():
            ax.set_yscale("log")
        if self.var_logx.get():
            ax.set_xscale("log")
        entries = len(ax.get_legend_handles_labels()[1])
        ax.legend(fontsize=8, loc="best", ncol=2 if entries > 6 else 1)
        # cla() on axes sharing x does not reset their data limits (matplotlib), so
        # old residuals could stretch the x axis: recompute from the current artists.
        for a in (ax, axr):
            a.relim()
            a.autoscale_view()
        if autoscale and len(self.x):
            allx = [self.x] + [o[1] for o in overlay]
            lo = float(min(np.nanmin(a) for a in allx))
            hi = float(max(np.nanmax(a) for a in allx))
            if self.range_beyond_data():
                xmin, xmax = self.get_range()
                lo, hi = min(lo, xmin), max(hi, xmax)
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
        self.fit_left_margin()
        self.canvas.draw_idle()

    def fit_left_margin(self):
        """Left margin wide enough for the y tick labels and the y label (long numbers
        such as 34000 were cut off with a fixed margin in a narrow plot pane)."""
        left = 0.1
        try:
            self.fig.subplots_adjust(left=left, right=0.98, top=0.95, bottom=0.08)
            renderer = self.canvas.get_renderer()
            width = self.fig.bbox.width
            need = max(a.bbox.x0 - a.get_tightbbox(renderer).x0
                       for a in (self.ax, self.axr) if a.get_visible())
            left = min(max((need + 6) / width, 0.06), 0.3)
        except Exception:  # no renderer yet (window not shown): keep the default
            pass
        self.fig.subplots_adjust(left=left, right=0.98, top=0.95, bottom=0.08)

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
        if kind in STEP_TYPES:
            h, c, w = (P[f"p{k + 1}_{s}"].value for s in PARAM_SUFFIXES)
            if deriv:
                return (edge_derivative if kind == "edge" else atan_derivative)(xf, h, c, w)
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
        for _, xo, yo in self.shown_overlay():
            vals.append(yo[(xo >= min(lo_x, hi_x)) & (xo <= max(lo_x, hi_x))])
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
        ab = o.get("abs")
        absnames = [NONE] + [s.name for s in self.scans if s.name.startswith("mu(E)")]
        absn = ab["name"] if ab else NONE
        if absn not in absnames:
            absnames.append(absn)
        absnames.append(FROM_FILE)
        absg = ab["g"] if ab else 1.0
        d = FormDialog(self, "Transform / combine data", [
            ("new x =  (XA, TA; e.g. (x-0.1)*2, 4*pi*sin(radians(x/2))/1.54)", o["xexpr"]),
            ("new y =  (MU, TA; e.g. y*10, y/x)", o["yexpr"]),
            ("average to N points (AV, 0 = off)", str(o["avg"])),
            ("combine with scan (AS, AP)", (other, names)),
            ("operation", (o["op"], list(COMBINE_OPS))),
            ("average of scans (names, comma separated; empty = off)",
             ", ".join(o.get("avg_scans") or [])),
            ("apply corrections to data instead of fit",
             (str(self.corr_to_data), ["False", "True"])),
            ("absorption correction: mu(E) scan (Model > Absorption from fluorescence)",
             (absn, absnames)),
            ("Bragg geometry sin(alpha)/sin(beta) (1 = symmetric)", fmt(absg)),
        ], note="Operations are applied in the order average of scans, combine, transform, "
                "absorption correction y*mu(E)*(1+sin(alpha)/sin(beta)), average to N points, every time a scan is loaded (also in batch fits; "
                "the average of scans is not used in batch runs). 'Average marked' "
                "below the scan list fills the scans from the list selection.")
        if not d.result:
            return
        xe, ye, avg, oth, op, avs, ctd, absn, absg = d.result
        try:
            avg = int(avg or 0)
        except ValueError:
            avg = 0
        if absn == FROM_FILE:
            absn = filedialog.askopenfilename(
                title="mu(E) file (Write data + fit, or columns energy and mu)",
                initialdir=self.data_dir(), filetypes=[("data", "*.dat *.txt"), ("all", "*")])
            if not absn:
                return
        try:
            ab = self.absorption_op(absn, float(absg or 1))
        except ValueError as exc:
            messagebox.showerror("Absorption correction", str(exc))
            return
        self.ops = {"xexpr": xe or "x", "yexpr": ye or "y", "avg": avg, "op": op,
                    "other": names.index(oth) - 1 if oth != NONE else None,
                    "avg_scans": [n.strip() for n in avs.split(",") if n.strip()],
                    "abs": ab}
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
        try:
            self.set_user_function(d.result[0], [float(v or 0) for v in d.result[1:]])
        except Exception as exc:
            messagebox.showerror("User function", str(exc))

    def set_user_function(self, expr, consts=()):
        """Expression of peak type 'uf' and its constants u1..u10 (raises if invalid)."""
        f = compile_user_function(expr)
        f(np.linspace(0, 1, 3), 1.0, 0.5, 0.1)
        u = tuple(float(v) for v in consts) + (0.0,) * 10
        self.model.uf_expr = expr
        self.model.udfa = u[:10]
        self.refresh_tree()
        self.redraw()

    XRR_UNITS = {"2theta": "2theta (deg)", "theta": "theta (deg)", "q": "q (1/A)"}

    def xrr_note(self):
        """One line on how x becomes q for the reflectivity peaks."""
        x = self.model.xrr
        unit = self.XRR_UNITS.get(x.x_unit, x.x_unit)
        if x.x_unit == "q":
            src = ""
        elif x.energy_kev > 0:
            src = f",  E = {fmt(x.energy_kev)} keV (set)"
        elif x.energy_scan > 0:
            src = f",  E = {fmt(round(x.energy_scan, 5))} keV (scan)"
        else:
            src = ",  E unknown"
        return f"XRR: x = {unit}{src},  qc = {fmt(x.qc)} 1/A"

    def xrr_dialog(self):
        x = self.model.xrr
        names = list(self.XRR_UNITS.values())
        d = FormDialog(self, "XRR settings (peak type 'kiessig')", [
            ("x is", (self.XRR_UNITS.get(x.x_unit, names[0]), names)),
            ("X-ray energy in keV (0 = from each scan)", fmt(x.energy_kev) or "0"),
            ("critical q of the film, qc (1/A)", fmt(x.qc)),
        ], note="q = 4 pi sin(theta) / lambda, lambda = 12.398 / E[keV]. Energy 0: the "
                "scan's energy column or md:energy. qc = 4 sqrt(pi rho), rho the film's "
                "scattering length density: e.g. Si 0.032, Ni 0.057, Au 0.079, "
                "polymers about 0.022 1/A.")
        if not d.result:
            return
        try:
            unit = next(k for k, v in self.XRR_UNITS.items() if v == d.result[0])
            energy, qc = float(d.result[1] or 0), float(d.result[2] or 0)
            if energy < 0 or qc < 0:
                raise ValueError("energy and qc must not be negative")
        except (ValueError, StopIteration) as exc:
            messagebox.showerror("XRR settings", str(exc))
            return
        x.x_unit, x.energy_kev, x.qc = unit, energy, qc
        self.result = None
        self.refresh_tree()
        self.redraw()
        self.set_status(self.xrr_missing() or self.xrr_note())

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

    # ------------------------------------------------------- absorption correction
    def absorption_op(self, name, g=1.0):
        """ops["abs"] for the mu(E) scan `name` in the list or a file with energy and
        mu (written by Write data + fit; none: None).  The curve is copied, so the
        correction stays when the scan list is reloaded or another folder opened."""
        if not name or name == NONE:
            return None
        old = self.ops.get("abs")
        if old and old["name"] == name and not any(s.name == name for s in self.scans):
            return dict(old, g=g)
        scan = next((s for s in self.scans if s.name == name), None)
        if scan is None and os.path.isfile(os.path.expanduser(name)):
            name = os.path.abspath(os.path.expanduser(name))
            scan = read_file(name)[0]
        if scan is None:
            raise ValueError(f"no scan or file '{name}'")
        cols = scan.columns
        xk = "energy" if "energy" in cols else scan.default_x
        yk = "mu" if "mu" in cols else ("y" if "y" in cols else scan.default_y)
        x = np.asarray(cols[xk], float)
        mu = np.asarray(cols[yk], float)
        good = np.isfinite(x) & np.isfinite(mu)
        order = np.argsort(x[good])
        return {"name": name, "E": x[good][order].tolist(), "mu": mu[good][order].tolist(),
                "g": float(g)}

    def absorption_corrected(self, x, y, e):
        """y, e times mu(E) (1 + sin(alpha)/sin(beta)), Appendix A (A.9) of Brückel
        et al., Eur. Phys. J. B 19, 475 (2001); mu interpolated at the scan's x."""
        ab = self.ops["abs"]
        f = np.interp(x, ab["E"], ab["mu"]) * (1 + ab["g"])
        return y * f, e * np.abs(f)

    def absorption_dialog(self):
        """mu(E) from the shown fluorescence scan, added to the scan list."""
        if self.scan is None or self.x is None:
            messagebox.showinfo("Absorption from fluorescence",
                                "Show the fluorescence energy scan first.")
            return
        if pattern(self.scan) and self.pol_mode() in ("xmcd", "asym"):
            # the edge step is in the sum of the helicities, not in their difference
            messagebox.showinfo("Absorption from fluorescence",
                                f"The shown data are the {POL_WHAT[self.pol_mode()]} of a "
                                "dichro scan, which has no edge step. Choose XAS (P+M)/2 "
                                "under Polarization first; the mu(E) found corrects the "
                                "XMCD of other scans afterwards.")
            return
        st = self.settings.get("absorption", {})
        x = self.x
        d = FormDialog(self, "Absorption coefficient from fluorescence", [
            ("x unit of the energy scan", (st.get("unit", "keV"), ["keV", "eV"])),
            ("E1 below the edge (x units; default first point)", fmt(x.min())),
            ("E2 above the edge (x units; default last point)", fmt(x.max())),
            ("fluorescence energy EF (x units)", st.get("EF", "")),
            ("material formula (xraydb; empty: enter mu below)", st.get("formula", "")),
            ("density g/cm^3", st.get("density", "")),
            ("mu(E1)", st.get("mu1", "")),
            ("mu(E2)", st.get("mu2", "")),
            ("mu(EF)", st.get("muF", "")),
            ("fluorescence geometry sin(alpha)/sin(beta)", st.get("g", "1")),
            ("sample", (st.get("sample", THICK), [THICK, THIN])),
        ], note="Th. Brückel et al., Eur. Phys. J. B 19, 475 (2001), Appendix A: the shown "
                "data are the fluorescence I_F(E). mu(E) = mu(E1)(E1/E)^3 + mu_X(E), "
                "I_F = (C1 f + C2 mu_X)/(mu(E1) f + mu_X + mu(EF) sin(alpha)/sin(beta)), "
                "C1 and C2 from I_F at E1 and E2, where mu is tabulated. Thin or dilute "
                "sample (no self-absorption): I_F = A f + B mu_X, without EF and geometry. "
                "With a formula "
                "and density mu (1/cm) comes from xraydb, else give the three mu values "
                "(any common unit). The result mu(E) is added to the scan list; choose it "
                "in Data > Transform / combine to correct scans.")
        if not d.result:
            return
        keys = ("unit", "E1", "E2", "EF", "formula", "density", "mu1", "mu2", "muF", "g",
                "sample")
        r = dict(zip(keys, d.result))
        self.settings["absorption"] = r
        save_settings(self.settings)
        try:
            mus = self.absorption_from_fluorescence(
                float(r["E1"]), float(r["E2"]), r["unit"], float(r["g"] or 1),
                ef=float(r["EF"]) if r["EF"].strip() else None, formula=r["formula"].strip(),
                density=float(r["density"]) if r["density"].strip() else None,
                mu1=float(r["mu1"]) if r["mu1"].strip() else None,
                mu2=float(r["mu2"]) if r["mu2"].strip() else None,
                muf=float(r["muF"]) if r["muF"].strip() else None,
                self_absorption=r["sample"] == THICK)
        except (ValueError, KeyError) as exc:
            messagebox.showerror("Absorption from fluorescence", str(exc))
            return
        self.set_status("mu(E1) = {}, mu(E2) = {}, mu(EF) = {}: choose the mu(E) scan in "
                        "Data > Transform / combine to correct scans".format(*map(fmt, mus)))

    def absorption_from_fluorescence(self, e1=None, e2=None, unit="keV", g=1.0, ef=None,
                                     formula="", density=None, mu1=None, mu2=None, muf=None,
                                     self_absorption=True):
        """mu(E) from the shown data (fluorescence against energy) added to the scan
        list as 'mu(E) from <scan>'.  mu at E1, E2, EF from xraydb with a formula and
        density, else mu1, mu2, muf.  E1, E2 default to the first and last point.
        self_absorption=False: thin or dilute sample (EF, muf and g are not needed).
        Returns (mu1, mu2, muf)."""
        e1 = float(self.x.min()) if e1 is None else e1
        e2 = float(self.x.max()) if e2 is None else e2
        if formula:
            if density is None or (ef is None and self_absorption):
                raise ValueError("a formula needs the density and EF")
            scale = 1000.0 if unit == "keV" else 1.0
            es = [e1, e2] + ([ef] if ef is not None else [])
            mus = [float(v) for v in tabulated_mu(formula, density, np.multiply(es, scale))]
            mu1, mu2 = mus[:2]
            muf = mus[2] if len(mus) > 2 else None
        elif None in (mu1, mu2) or (muf is None and self_absorption):
            raise ValueError("give mu(E1), mu(E2) and mu(EF), or a formula and density")
        mu, err = mu_from_fluorescence(self.x, self.y, self.e, e1, e2, mu1, mu2,
                                       muf or 0.0, g, self_absorption=self_absorption)
        self.add_derived_scan(self.mu_scan(self.scan.name, self.x, mu, err))
        return mu1, mu2, muf

    def mu_scan(self, name, x, mu, err):
        ok = np.isfinite(mu)
        return Scan(f"mu(E) from {name}", {"energy": x[ok], "mu": mu[ok], "mu_err": err[ok]},
                    default_x="energy", default_y="mu",
                    meta={"error_column": "mu_err", "mu_from_fluorescence": True})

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

    def stokes_fit_shown(self, show=True):
        """Fit > Stokes fit (η′ scan): I(η′) = I0 (1 + P1 cos 2η′ + P2 sin 2η′) fitted to
        the shown data (x = η′ in degrees; fit range and exclusions apply), e.g. data
        sent from the batch results window.  Returns the result dict or None."""
        from .stokes import report, stokes_fit

        if self.x is None:
            messagebox.showinfo("Stokes fit", "Show the η′ data first.")
            return None
        m = self.mask()
        try:
            res = stokes_fit(self.x[m], self.y[m], self.e[m])
        except ValueError as exc:
            messagebox.showerror("Stokes fit", str(exc))
            return None
        self.stokes_main = {"scan": self.scan.name, "res": res}
        self.redraw()
        xc, yc = self.current_columns()[:2]
        text = report(res, xc, yc)
        self.set_status(f"Stokes fit: P1 = {res['P1']:.4g}, P2 = {res['P2']:.4g}, "
                        f"|P3| = {res['P3']:.4g}")
        if show:
            TextWindow(self, f"Stokes fit: {self.scan.name}", text)
        return res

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
            "xrr": self.model.xrr.to_dict(),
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
        self.model.xrr.update(st.get("xrr"))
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
        kind = self.roi_kind()
        yc = self.current_columns()[1]
        if kind and self.roi_columns.get(yc) == kind:
            # which pixels, or which band of which elements, the intensity came from
            row["roi"] = self.roi_note() if kind == "pad" else self.vortex_note()
            extra = self.extra_roi_columns.get(yc)
            if extra and extra[0] == kind:
                row["roi"] = self.extra_roi_note(kind, extra[1])
        avg = [self.scans[j].name for j in self.avg_indices()]
        if len(avg) > 1 and scan is self.scan:
            # its own row in the results, apart from the single scan
            row["scan"] = f"avg {avg[0]}..{avg[-1]} ({len(avg)})"
            row["_avg_scans"] = avg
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
                         "columns": self.current_columns(), "xrr": self.model.xrr.to_dict()}
        if "kiessig" in self.model.peaks and self.model.xrr.x_unit != "q":
            row["xrr_energy"] = self.model.xrr.energy()  # keV, q of this scan's fit
        return row

    def show_batch_result(self, row):
        """Show one scan of a batch with the model it was fitted with (its own
        peaks, types, values, range and columns)."""
        st = row.get("_state")
        self.ops["avg_scans"] = list(row.get("_avg_scans") or [])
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
            self.model.xrr.update(st.get("xrr"))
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
        if "kiessig" in self.model.peaks:  # reflectivity: its own start values, no peaks
            ok = [self.apply_kiessig_guess(k) for k, kind in enumerate(self.model.peaks, 1)
                  if kind == "kiessig"]
            self.params.update_constraints()
            return all(ok)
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
        make a fresh estimate with the found peaks.  Edge models (or type edge with
        no model yet) count and estimate steps instead (estimate.edge_guesses).
        """
        m = self.mask()
        if m.sum() < 3:
            return
        self.params = copy.deepcopy(start)
        self.model.peaks = list(start_peaks)
        kinds = set(start_peaks) if start_peaks else {self.cb_type.get()}
        if "kiessig" in kinds:  # reflectivity: same model, start values from this scan
            if start_peaks:
                self.reestimate()
            else:
                self.estimate(quiet=True, keep=False)
            return
        step = next(iter(kinds)) if len(kinds) == 1 and kinds <= set(STEP_TYPES) else None
        if step:  # knife-edge or XAS series: count and estimate steps, not peaks
            lo, guesses = edge_guesses(self.x[m], self.y[m], nfix, err=self.e[m],
                                       rise=STEP_RISE[step])
            if not guesses:
                return
            if len(guesses) != len(start_peaks):  # other number: fresh model of steps
                self.model.peaks = [step] * min(len(guesses), 10)
                self.params = self.model.make_params()
            vals = {"bg0": lo, "bg1": 0.0, "bg2": 0.0}
            for k, (h, c, w) in enumerate(guesses[:10], start=1):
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

    def average_marked(self):
        """Show (and fit) the point-by-point average of the marked scans; with
        fewer than two scans marked, switch the average off."""
        sel = list(self.lst.curselection())
        if len(sel) < 2:
            if self.ops.get("avg_scans"):
                self.ops["avg_scans"] = []
                self.load_xy()
                self.set_status("average of scans switched off")
            else:
                messagebox.showinfo("Average marked", "Select two or more scans in the "
                                    "list (shift/cmd-click, or 'select start,end,step').")
            return
        for i in sorted(sel, reverse=True):
            if i < len(self.scans):
                self.resolve_scan(i)
        sel = [i for i in self.lst.curselection() if i < len(self.scans)]
        self.ops["avg_scans"] = [self.scans[i].name for i in sel]
        self.select_scan()
        self.set_status(f"showing the average of {len(sel)} scans; mark fewer than two "
                        "and press 'Average marked' again to switch it off")

    BATCH_RUN = ("fit", "summation", "simultaneous fit (shared parameters)")
    BATCH_MODEL = ("no: estimates may change the model",
                   "yes: keep current model, constraints, fixed parameters and bounds")
    BATCH_ROI = ("no: fit the columns shown",
                 "PAD: re-sum the PAD frames of every scan (eiger_roi, lamb_roi)",
                 "Vortex: re-sum the fluorescence spectra of every scan (vortex_roi)")
    BATCH_ROI_KIND = (None, "pad", "vortex")

    def roi_preflight(self, units, kind="pad"):
        """Scans of a batch run, averaged members included, that cannot have an
        ROI column of ``kind`` ('pad' or 'vortex'), as (no file, frame count
        differs) lists of names, and {ROI column: scans} for the detectors used.

        Not only 'is there a detector file': the column needs one frame per
        scan point, and a scan cut short, or a camera that wrote more or fewer
        frames, would quietly fall back to its own detector column in the run --
        the very mix this check is for.  The authoritative check (it opens each
        master and detector file, a few ms a scan): a batch is about to be
        fitted on the answer, so the file-name guess that colours the list is
        not good enough here.
        """
        from .images import image_file_frames, image_path_for_scan, roi_column
        from .spectra import spectra_file_frames, spectra_path_for_scan

        finder, frames_of = ((image_path_for_scan, image_file_frames) if kind == "pad"
                             else (spectra_path_for_scan, spectra_file_frames))
        none, mismatched, seen = [], [], set()
        detectors = {}  # ROI column -> scans, to refuse a run mixing detectors
        for i, group in units:
            index = {sc.name: j for j, sc in enumerate(self.scans)}
            for j in [i] + [index[n] for n in group if n in index]:
                # read it first: without average groups batch_units hands back
                # list positions only, and a scan the background fill has not
                # reached yet has no columns -- it would count as 0 points
                self.resolve_scan(j)
                sc = self.scans[j]
                label = sc.name.split()[0]
                if label in seen:
                    continue
                seen.add(label)
                path = getattr(sc, "path", None)
                images_path = finder(path) if path else None
                if not images_path:
                    none.append(label)
                    continue
                detectors.setdefault(roi_column(images_path, path), []).append(label)
                points = len(next(iter(sc.columns.values()), ()))
                frames = frames_of(images_path)
                if frames != points:
                    mismatched.append(f"{label} ({frames} frames, {points} points)")
        return none, mismatched, detectors

    def run_with_roi(self, units, roi, box, run, band=None):
        """Call ``run()`` with the ROI ``roi`` ('pad', 'vortex', or None; True and
        False of earlier versions mean PAD and none) making Y for its duration.
        ``box``: a PAD ROI (cx, cy, w, h), ``band``: a Vortex band (lo, hi keV),
        to set first; None keeps the main window's.

        Refuses, with ValueError, a run that would fit two different quantities
        under one heading.  The batch keeps the columns shown at the start for
        every scan *that has them*, and quietly gives the others their own
        default -- so a scan without frames would be fitted on the beamline's
        eiger_stats1_total next to rows of ROI sums, with nothing to tell them
        apart.  Hence: with the ROI, every scan must have frames; without it, y
        must not be an ROI column that only the scans visited so far carry.
        """
        kind = self.roi_kind_of(roi)
        y = self.current_columns()[1] or ""
        if kind is None and y in self.roi_columns:
            raise ValueError(
                f"Y is '{y}', an ROI column, but this run is set not to use an ROI.\n\n"
                "Only the scans already shown carry that column; the others would be "
                "fitted on their own detector column instead. Set 'ROI' to "
                f"{'PAD' if self.roi_columns[y] == 'pad' else 'Vortex'}, or choose another Y.")
        if kind == "vortex" and band is not None and tuple(band) != tuple(self.vortex_band()):
            self.var_vortex_lo.set(f"{min(band):.3f}")
            self.var_vortex_hi.set(f"{max(band):.3f}")
            self.roi_sums_cache.clear()
        if kind:
            if kind == "pad" and box is not None and tuple(box) != tuple(self.roi_box()):
                for var, value in zip((self.var_roi_cx, self.var_roi_cy, self.var_roi_w,
                                       self.var_roi_h), box):
                    var.set(str(int(round(value))))
                self.roi_sums_cache.clear()
            none, mismatched, detectors = self.roi_preflight(units, kind)
            if len(detectors) > 1:
                raise ValueError(
                    "These scans were taken with different detectors: " +
                    "; ".join(f"{col}: {len(names)} scans" for col, names in detectors.items()) +
                    ".\n\nTheir ROI sums are not one quantity and cannot be fitted as one "
                    "series. Run each detector's scans separately.")
            if none or mismatched:
                def listed(names):
                    return ", ".join(names[:12]) + (f" and {len(names) - 12} more"
                                                    if len(names) > 12 else "")
                parts = []
                what = "PAD frames" if kind == "pad" else "fluorescence spectra"
                if none:
                    parts.append((f"{len(none)} of the scans have" if len(none) > 1 else
                                  "One of the scans has") +
                                 f" no {what}: {listed(none)}.")
                if mismatched:
                    parts.append(("These scans have" if len(mismatched) > 1 else
                                  "This scan has") + " a different number of frames "
                                 f"than points: {listed(mismatched)}.")
                raise ValueError(
                    "\n".join(parts) + "\n\nThey cannot be fitted on the ROI, and fitting "
                    "them on another column would mix two quantities in one table. Leave "
                    "them out of the scan range (in the list, scans with frames are blue or "
                    "red, scans with spectra green or red).")
        self._roi_override = kind or "none"
        try:
            return run()
        finally:
            self._roi_override = None

    def batch_fit(self):
        """Batch run over the selected scans (one is enough, e.g. with average
        groups given as scan ranges): either fitting or summation (SU).
        Every scan is used alone, also while 'Average marked' is on."""
        avg = self.ops.get("avg_scans")
        self.ops["avg_scans"] = []
        try:
            self._batch_fit()
        finally:
            self.ops["avg_scans"] = avg

    def _batch_fit(self):
        self.batch_link = None  # fits of this run must not change an older window
        sel = list(self.lst.curselection())
        if len(sel) > 1:  # marked scans pre-fill the scans field, and the select field
            self.batch_scans = format_ranges(scan_number(self.scans[i], i) for i in sel)
            self.var_rsel.set(self.batch_scans)
        count_choices = ["as found in each scan"] + [f"always {k}" for k in range(1, 11)]
        last = getattr(self, "last_batch", None) or {}  # last run or a loaded procedure

        def pick(key, choices, default):
            return last.get(key) if last.get(key) in choices else default

        npk = int(last.get("npeaks", 0) or 0)
        d = FormDialog(self, "Batch run", [
            ("run", (pick("run", self.BATCH_RUN, self.BATCH_RUN[0]), list(self.BATCH_RUN))),
            ("fit: start each fit from", (pick("start", self.BATCH_START, self.BATCH_START[2]),
                                          list(self.BATCH_START))),
            ("fit: number of peaks (estimates)",
             (count_choices[npk] if 0 < npk <= 10 else count_choices[0], count_choices)),
            ("summation: background points left, right",
             f"{self.var_su_left.get()}, {self.var_su_right.get()}"),
            ("scans: start1,end1,step1,start2,... (empty = the marked scans)",
             self.batch_scans),
            ("average groups: N, or start1,end1,step1,start2,... (empty = single scans)",
             self.batch_groups),
            ("fit: keep the current model",
             (self.BATCH_MODEL[1] if last.get("keep_model") else self.BATCH_MODEL[0],
              list(self.BATCH_MODEL))),
            ("simultaneous: shared parameters (e.g. p*_hwhm, p1_shape, bg)",
             self.batch_shared),
            # defaults from the main window's ROI ticks and ROIs, which are the
            # session's; a run may differ without changing the ticks
            ("ROI",
             (self.BATCH_ROI[self.BATCH_ROI_KIND.index(self.roi_kind())],
              list(self.BATCH_ROI))),
            ("PAD ROI: centre x, centre y, width x, width y (empty = beam centre, 20 x 20)",
             ", ".join(str(int(round(v))) for v in self.roi_box())
             if self.roi_is_set() else ""),
            ("Vortex ROI: energy band low, high in keV (empty = the tallest line)",
             "{:.3f}, {:.3f}".format(*self.vortex_band()) if self.vortex_is_set() else "")],
            note="• previous result: each fit starts from the last one (slowly changing "
                 "series)\n"
                 "• same starting parameters: every fit starts from the current model\n"
                 "• estimate: new start values per scan (or only for the first scan)\n"
                 "• keep the current model: peaks, fixed parameters and constraints stay\n"
                 "• summation: no fit, integral above a straight background\n"
                 "• average groups: N consecutive scans, or one group per range\n"
                 "• simultaneous: all scans fitted together, the shared parameters with "
                 "one common value\n"
                 "• ROI: Y re-made from every scan's PAD frames (PAD: blue or red "
                 "scans) or fluorescence spectra (Vortex: green or red scans)\n"
                 "Details: Help > Batch fitting.")
        if not d.result:
            return
        self.batch_scans = d.result[4].strip()
        self.batch_groups = d.result[5].strip()
        if self.batch_scans:
            try:
                ranges = parse_ranges(self.batch_scans)
            except ValueError:
                messagebox.showerror("Batch run", "Scans: give scan numbers as "
                                     "start1,end1,step1,start2,end2,step2,...")
                return
            index = {scan_number(sc, i): i for i, sc in enumerate(self.scans)}
            sel = []
            for nums, _ in ranges:
                sel += [index[m] for m in nums if m in index and index[m] not in sel]
        if not sel and not (self.batch_groups and re.search(r"[,;\s]", self.batch_groups)):
            messagebox.showinfo("Batch run", "No scans: mark scans in the list, or give "
                                "scan numbers in the 'scans' field.")
            return
        units = self.batch_units(sel, self.batch_groups)
        if units is None:
            return
        su_txt = [v for v in re.split(r"[,\s]+", d.result[3].strip()) if v]
        shared_txt = d.result[7].strip() if len(d.result) > 7 else self.batch_shared
        self.last_batch = {  # recorded by Save procedure
            "run": d.result[0], "start": d.result[1],
            "npeaks": 0 if d.result[2] == count_choices[0] else int(d.result[2].split()[1]),
            "keep_model": d.result[6] == self.BATCH_MODEL[1], "shared": shared_txt,
            "su": su_txt[:1] + su_txt[-1:] if su_txt else [5, 5],
            "scans": self.batch_scans, "groups": self.batch_groups}
        roi = (self.BATCH_ROI_KIND[self.BATCH_ROI.index(d.result[8])]
               if len(d.result) > 8 and d.result[8] in self.BATCH_ROI else None)
        box = band = None
        roi_txt = d.result[9].strip() if len(d.result) > 9 else ""
        band_txt = d.result[10].strip() if len(d.result) > 10 else ""
        if roi == "vortex" and band_txt:
            try:
                band = [float(v) for v in re.split(r"[,\s]+", band_txt) if v]
                if len(band) != 2 or band[0] == band[1]:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Batch run", "Vortex ROI: give the energy band as low, "
                                     "high in keV, e.g. '4.06, 4.72'.")
                return
        if roi == "pad" and roi_txt:
            try:
                box = [float(v) for v in re.split(r"[,\s]+", roi_txt) if v]
                if len(box) != 4 or box[2] < 1 or box[3] < 1:
                    raise ValueError
            except ValueError:
                messagebox.showerror("Batch run", "ROI: give centre x, centre y, width x, "
                                     "width y in pixels, e.g. '854, 506, 20, 20'.")
                return
        self.last_batch["roi"] = roi or "none"
        self.last_batch["roi_box"] = box
        self.last_batch["roi_band"] = band

        def go(run):
            try:
                return self.run_with_roi(units, roi, box, run, band=band)
            except ValueError as exc:  # refused before anything was fitted
                messagebox.showerror("Batch run", str(exc))
        if d.result[0] == self.BATCH_RUN[1]:
            try:
                parts = [int(v) for v in re.split(r"[,\s]+", d.result[3].strip()) if v]
                su = (parts[0], parts[-1])
            except (ValueError, IndexError):
                messagebox.showerror("Batch run", "Summation: give the background points, "
                                     "e.g. '5, 5'.")
                return
            go(lambda: self.batch_summation(units, su))
            return
        if d.result[0] == self.BATCH_RUN[2]:
            self.batch_shared = shared_txt

            def simultaneous():
                try:
                    self.run_global(sel, units, self.batch_shared)
                except ValueError as exc:
                    messagebox.showerror("Simultaneous fit", str(exc))
            go(simultaneous)
            return
        nfix = 0 if d.result[2] == count_choices[0] else int(d.result[2].split()[1])
        go(lambda: self.run_batch(sel, units, d.result[1], nfix,
                                  d.result[6] == self.BATCH_MODEL[1]))

    def run_batch(self, sel, units, mode, nfix=0, keep_model=False):
        """See _run_batch; reading the folder in the background pauses meanwhile (it could
        remove list entries and shift the scans of the run); all scans are fitted with
        the columns (x, y, monitor, error) shown at the start."""
        self._batch_running = True
        user_cols = set(self.user_cols)
        self.user_cols = {"x", "y", "mon", "err"}  # every scan with the columns shown now
        try:
            return self._run_batch(sel, units, mode, nfix, keep_model)
        finally:
            self._batch_running = False
            self.user_cols = user_cols

    def _run_batch(self, sel, units, mode, nfix=0, keep_model=False):
        """Fit run of the batch dialog without the dialog: `units` from batch_units,
        `mode` one of BATCH_START, `nfix` peaks per estimate (0 = as found).  Returns
        the result rows; `stop_batch` set to True ends the run after the current scan."""
        keep_model = keep_model and bool(self.model.peaks)
        self.stop_batch = False
        # estimate the first scan: chosen, or no peaks defined yet (N and type from
        # the Peaks box); the later scans continue as 'previous' or 'same' mode
        first_est = mode in self.BATCH_START[3:]
        if first_est:
            mode = self.BATCH_START[0] if mode == self.BATCH_START[3] else self.BATCH_START[1]
        auto = not self.model.peaks
        start = copy.deepcopy(self.params)
        start_peaks = list(self.model.peaks)
        rows = []
        for i, group in units:
            self.ops["avg_scans"] = group
            self.lst.selection_clear(0, END)
            self.lst.selection_set(i)
            self.select_scan()
            if mode != self.BATCH_START[0] or (rows and not rows[-1]["ok"]):
                self.params = copy.deepcopy(start)
                self.model.peaks = list(start_peaks)
            if keep_model and (mode == self.BATCH_START[2] or (first_est and not rows)):
                self.reestimate()
                if not rows:
                    start = copy.deepcopy(self.params)
            elif mode == self.BATCH_START[2]:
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
            if self.stop_batch:
                break
        # fixed number of peaks: at most that many in the results (batch.match_peaks)
        if keep_model or mode != self.BATCH_START[2] or nfix:
            limit = max([len(r["peaks"].split()) for r in rows] + [nfix])
            for r in rows:
                r["_max_peaks"] = limit
        self.lst.selection_clear(0, END)
        for i in sel:
            self.lst.selection_set(i)
        self.refresh_overlay()
        self.merge_rows(rows)
        nok = sum(bool(r["ok"]) for r in rows)
        self.set_status(f"Batch fit: {nok} of {len(rows)} fits converged"
                        + (" (stopped)" if self.stop_batch else ""))
        return rows

    def run_global(self, sel, units, shared):
        """See _run_global; reading the folder in the background pauses meanwhile (it could
        remove list entries and shift the scans of the run); all scans are fitted with
        the columns (x, y, monitor, error) shown at the start."""
        self._batch_running = True
        user_cols = set(self.user_cols)
        self.user_cols = {"x", "y", "mon", "err"}  # every scan with the columns shown now
        try:
            return self._run_global(sel, units, shared)
        finally:
            self._batch_running = False
            self.user_cols = user_cols

    def _run_global(self, sel, units, shared):
        """Simultaneous fit of the scans of `units` with the current model: the
        parameters matching `shared` (comma separated, wildcards, 'bg') get one common
        value, the others one per scan (globalfit).  Each scan is first fitted alone,
        starting from the previous one, for the start values.  Returns the rows."""
        from types import SimpleNamespace

        from . import globalfit

        if not self.model.peaks:
            raise ValueError("Define and fit a model on one scan first.")
        names = [n for n in self.params
                 if not (n.startswith("bg") and int(n[2]) > self.model.bg_order)]
        shared = globalfit.expand_shared(re.split(r"[,;\s]+", shared or ""), names)
        if not shared:
            raise ValueError("Give the parameters to share, e.g. p*_hwhm.")
        if len(units) < 2:
            raise ValueError("A simultaneous fit needs at least two scans.")
        self.stop_batch = False
        start = copy.deepcopy(self.params)
        peaks = list(self.model.peaks)
        starts, sets, done, prev = [], [], [], None
        for i, group in units:  # start values: each scan alone, as 'previous result'
            self.ops["avg_scans"] = group
            self.lst.selection_clear(0, END)
            self.lst.selection_set(i)
            self.select_scan()
            if self.x is None:
                continue
            self.model.peaks = list(peaks)
            self.params = copy.deepcopy(prev if prev is not None else start)
            res = self.do_fit(quiet=True)
            if res is None or not res.success:
                self.params = copy.deepcopy(start)
            else:
                prev = copy.deepcopy(self.params)
            m = self.mask()
            sets.append((self.x[m], self.y[m], self.e[m],
                         None if self.counts is None else self.counts[m]))
            starts.append(copy.deepcopy(self.params))
            done.append((i, group))
            self.set_status(f"Simultaneous fit: start values {len(done)} of {len(units)}")
            self.process_events()
            if self.stop_batch:
                return []
        method = METHODS[self.cb_method.get()]
        if method == "poisson" and any(s[3] is None for s in sets):
            method = "leastsq"
        self.set_status(f"Simultaneous fit of {len(done)} scans ...")
        self.process_events()
        params = globalfit.build_params(starts, shared)
        res, stats = globalfit.fit(self.model, sets, params, start, method,
                                   self._float(self.var_maxfev, 2000) * len(done))
        # free parameters per scan: its own plus its share of the shared ones
        own = sum(p.vary and not p.expr for n, p in start.items() if n not in shared
                  and n in names)
        common = sum(start[n].vary and not start[n].expr for n in shared)
        rows = []
        for j, (i, group) in enumerate(done):
            self.ops["avg_scans"] = group
            self.lst.selection_clear(0, END)
            self.lst.selection_set(i)
            self.select_scan()
            self.model.peaks = list(peaks)
            self.params = globalfit.split_params(res.params, j, start)
            chi2, n = stats[j]
            self.result = SimpleNamespace(success=res.success,
                                          redchi=chi2 / max(n - own - common / len(done), 1))
            row = self.result_row(self.scans[i], i)
            row.update(_global=True, _shared=shared, _max_peaks=len(peaks))
            rows.append(row)
        self.result = None
        self.lst.selection_clear(0, END)
        for i in sel:
            self.lst.selection_set(i)
        self._overlay = self.selection_overlay()
        self.refresh_tree()
        self.redraw(rescale_y=True)
        self.merge_rows(rows)
        self.set_status(f"Simultaneous fit of {len(done)} scans "
                        f"{'converged' if res.success else 'FAILED: ' + str(res.message)}; "
                        f"shared: {', '.join(shared)}; global chi2_red = {res.redchi:.4g}")
        return rows

    def batch_units(self, sel, groups):
        """[(list index shown, names averaged or []), ...] for a batch run over the
        marked scans `sel`, with optional average groups (see batch dialog)."""
        if not groups:
            return [(i, []) for i in sel]
        try:
            vals = [int(v) for v in re.split(r"[,;\s]+", groups) if v]
            ranges = parse_ranges(groups) if len(vals) > 1 else None
        except ValueError:
            vals, ranges = [], None
        if not vals or (ranges is None and vals[0] < 1):
            messagebox.showerror("Batch run", "Average groups: give a group size N, or "
                                 "scan number ranges start1,end1,step1,start2,...")
            return None
        if ranges is None:
            n = vals[0]
            idx_groups = [sel[k:k + n] for k in range(0, len(sel), n)]
        else:
            index = {scan_number(sc, i): i for i, sc in enumerate(self.scans)}
            idx_groups = [[index[m] for m in nums if m in index] for nums, _ in ranges]
            idx_groups = [g for g in idx_groups if g]
        units = []
        for g in idx_groups:
            for i in sorted(g, reverse=True):
                self.resolve_scan(i)
            g = [i for i in g if i < len(self.scans)]
            if g:
                units.append((g[0], [self.scans[i].name for i in g] if len(g) > 1 else []))
        if not units:
            messagebox.showerror("Batch run", "Average groups: none of the scans found.")
            return None
        return units

    def batch_summation(self, units, su):
        """See _batch_summation; reading the folder in the background pauses meanwhile (it could
        remove list entries and shift the scans of the run); all scans are fitted with
        the columns (x, y, monitor, error) shown at the start."""
        self._batch_running = True
        user_cols = set(self.user_cols)
        self.user_cols = {"x", "y", "mon", "err"}  # every scan with the columns shown now
        try:
            return self._batch_summation(units, su)
        finally:
            self._batch_running = False
            self.user_cols = user_cols

    def _batch_summation(self, units, su):
        """Batch run of SU: integral above a straight background for every scan
        (or group of averaged scans), using the fit range (or the full range)."""
        rows = []
        sel = [i for i, _ in units]
        for i, group in units:
            self.ops["avg_scans"] = group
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
        self.refresh_overlay()
        self.set_status(f"Summation of {len(rows)} scans or groups ({su[0]}+{su[1]} background points)")
        self.merge_rows(rows, kind="sum")


class _PolVar:
    """get/set of the polarization choice as its drop-down text, for sessions and
    procedures (the drop-down itself shows 'none' while another scan is shown)."""

    def __init__(self, core):
        self.core = core

    def get(self):
        return POL_LABELS[self.core.pol_choice]

    def set(self, v):
        try:
            self.core.set_pol_mode(v, reload=False)
        except ValueError:
            pass
