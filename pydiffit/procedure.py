"""Recorded procedures (mixin of core.Core): the analysis of a series as a file.

A procedure holds what is needed to repeat a batch analysis on other data: columns,
monitor and weights, data operations and corrections, the model (peaks, parameters,
constraints, bounds, fit range, exclusions) and the settings of the last Batch run
(run type, start mode, number of peaks, keep model, shared parameters, summation
points, scans and average groups).  Fit > Save procedure / Run procedure, or without
a window:  pydiffit --run p63.json DATA [--scans 1,20,1] [--out DIR]
"""

import datetime
import json
import os
import re
from dataclasses import asdict

from . import __version__
from .common import NONE, FormDialog, filedialog, messagebox, scan_number

PROC_FIELDS = ("var_norm", "var_pol", "var_wa", "var_wb", "cb_type", "var_nest", "cb_method",
               "var_maxfev", "var_su_left", "var_su_right",
               "var_use_roi", "var_roi_cx", "var_roi_cy", "var_roi_w", "var_roi_h",
               "var_use_vortex", "var_vortex_lo", "var_vortex_hi", "var_vortex_el")


class ProcedureMixin:
    def batch_settings(self):
        """Settings of the last Batch run (defaults before the first one)."""
        st = dict(getattr(self, "last_batch", None) or {})
        st.setdefault("run", self.BATCH_RUN[0])
        st.setdefault("start", self.BATCH_START[0])
        st.setdefault("npeaks", 0)
        st.setdefault("keep_model", True)
        st.setdefault("shared", self.batch_shared)
        st.setdefault("su", [self.var_su_left.get(), self.var_su_right.get()])
        st.setdefault("scans", self.batch_scans)
        st.setdefault("groups", self.batch_groups)
        st.setdefault("roi", self.roi_kind() or "none")  # 'pad', 'vortex' or 'none'
        st.setdefault("roi_box", None)   # None: the session's PAD ROI (main window)
        st.setdefault("roi_band", None)  # None: the session's Vortex band
        return st

    def procedure_dict(self):
        ops = dict(self.ops)
        if ops.get("other") is not None and ops["other"] < len(self.scans):
            ops["other_name"] = self.scans[ops["other"]].name
        ops["other"] = None
        ops["avg_scans"] = []
        return {"pydiffit_procedure": 1, "version": __version__,
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "source": self.path, "scan": self.scan.name if self.scan else None,
                "columns": self.current_columns(), "user_cols": sorted(self.user_cols),
                "fields": {k: getattr(self, k).get() for k in PROC_FIELDS if hasattr(self, k)},
                "extra_rois": getattr(self, "extra_rois", None),
                "ops": ops, "corr": asdict(self.model.corr), "corr_to_data": self.corr_to_data,
                "model": self.state_dict(), "batch": self.batch_settings()}

    def save_procedure(self, path=None):
        """Fit > Save procedure: default name p<scan number>.json next to the data."""
        if self.scan is None or not self.model.peaks and \
                self.batch_settings()["run"] != self.BATCH_RUN[1]:
            messagebox.showinfo("Save procedure", "Set up the model on a scan first "
                                "(and run Batch run once to record its settings).")
            return None
        num = scan_number(self.scan, self.scans.index(self.scan))
        p = path or filedialog.asksaveasfilename(
            title="Save procedure", defaultextension=".json", initialdir=self.data_dir(),
            initialfile=f"p{num}.json", filetypes=[("pydiffit procedure", "*.json")])
        if not p:
            return None
        with open(p, "w") as f:
            json.dump(self.procedure_dict(), f, indent=1, default=float)
        self.set_status(f"Saved procedure to {p}")
        return p

    @staticmethod
    def read_procedure(path):
        with open(path) as f:
            st = json.load(f)
        if not st.get("pydiffit_procedure"):
            raise ValueError(f"{path} is not a pydiffit procedure file")
        return st

    def apply_procedure(self, st):
        """Columns, settings, data operations, corrections and model of a procedure
        on the shown scan."""
        for k, v in st.get("fields", {}).items():
            if hasattr(self, k):
                getattr(self, k).set(v)
        self.restore_extra_rois(st.get("extra_rois"))
        if self.scan is not None:
            for key, val in zip(("x", "y", "mon", "err"), st.get("columns", ())):
                if val is not None and val in self.cb[key]["values"]:
                    self.cb[key].set(val)
                elif val is None and key in ("mon", "err"):
                    self.cb[key].set(NONE)
        self.user_cols = set(st.get("user_cols", []))
        ops = dict(st.get("ops") or self.ops)
        name = ops.pop("other_name", None)
        ops["other"] = next((j for j, s in enumerate(self.scans) if s.name == name), None) \
            if name else None
        self.ops = ops
        corr = self.model.corr
        for k, v in st.get("corr", {}).items():
            setattr(corr, k, tuple(v) if isinstance(v, list) else v)
        self.corr_to_data = st.get("corr_to_data", False)
        self.push_undo()
        self.load_xy()
        self.apply_model_state(st["model"])
        self.show_model = True
        self.result = None
        self.refresh_tree()
        self.redraw(rescale_y=True)

    def load_procedure(self, path=None):
        """Fit > Load procedure: its columns, settings, data operations, corrections
        and model on the shown scan, and its batch settings as the defaults of the
        next Batch run (nothing is run)."""
        if self.scan is None:
            messagebox.showinfo("Load procedure", "Open the data and show a scan first.")
            return None
        p = path or filedialog.askopenfilename(
            title="Load procedure", initialdir=self.data_dir(),
            filetypes=[("pydiffit procedure", "*.json"), ("All files", "*")])
        if not p:
            return None
        try:
            st = self.read_procedure(p)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Load procedure", str(exc))
            return None
        self.apply_procedure(st)
        self.restore_batch_settings(st.get("batch", {}))
        self.set_status(f"Loaded procedure {os.path.basename(p)}: model "
                        f"{' '.join(self.model.peaks) or 'none'}; Batch run uses its settings")
        return st

    def restore_batch_settings(self, b):
        """Batch settings of a procedure as the defaults of the Batch run dialog."""
        if not b:
            return
        self.last_batch = dict(b)
        self.batch_scans = b.get("scans", self.batch_scans)
        self.batch_groups = b.get("groups", self.batch_groups)
        self.batch_shared = b.get("shared", self.batch_shared) or self.batch_shared
        su = b.get("su")
        if su:
            self.var_su_left.set(str(su[0]))
            self.var_su_right.set(str(su[-1]))

    def run_procedure_on(self, st, scans=None, groups=None):
        """Apply procedure `st` and run its batch on `scans` (numbers as in the select
        field; default: the procedure's scans).  Returns the result rows."""
        b = st.get("batch", {})
        scans = b.get("scans", "") if scans is None else scans
        groups = b.get("groups", "") if groups is None else groups
        sel = self.select_range(scans) if scans else list(self.lst.curselection())
        if not sel and not (groups and re.search(r"[,;\s]", groups)):
            raise ValueError("no scans: give scan numbers")
        self.show_scan_index(sel[0] if sel else 0)
        self.apply_procedure(st)
        self.restore_batch_settings(b)
        units = self.batch_units(sel, groups)
        if units is None:
            raise ValueError("average groups not understood")
        self.batch_link = None
        run = b.get("run", self.BATCH_RUN[0])
        if run == self.BATCH_RUN[1]:
            su = b.get("su") or [5, 5]

            def go():
                return self.batch_summation(units, (int(su[0]), int(su[-1])))
        elif run == self.BATCH_RUN[2]:
            def go():
                return self.run_global(sel, units, b.get("shared", ""))
        else:
            def go():
                return self.run_batch(sel, units, b.get("start", self.BATCH_START[0]),
                                      int(b.get("npeaks", 0)), bool(b.get("keep_model", True)))
        # same rules as the Batch run dialog: refused (ValueError) rather than
        # fitting scans without frames on some other column
        return self.run_with_roi(units, b.get("roi", False), b.get("roi_box"), go,
                                 band=b.get("roi_band"))

    def run_procedure(self, path=None):
        """Fit > Run procedure: apply a procedure to the open data and run its batch
        on the marked scans (or the scans given)."""
        p = path or filedialog.askopenfilename(
            title="Run procedure", initialdir=self.data_dir(),
            filetypes=[("pydiffit procedure", "*.json"), ("All files", "*")])
        if not p:
            return None
        try:
            st = self.read_procedure(p)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Run procedure", str(exc))
            return None
        b = st.get("batch", {})
        sel = list(self.lst.curselection())
        from .core import format_ranges

        marked = format_ranges(scan_number(self.scans[i], i) for i in sel) \
            if len(sel) > 1 else ""
        d = FormDialog(self, f"Run procedure {os.path.basename(p)}", [
            ("scans (start1,end1,step1,...)", marked or b.get("scans", "")),
            ("average groups (empty = single scans)", b.get("groups", ""))],
            note=f"Run: {b.get('run', 'fit')}"
                 + (f", start from {b.get('start')}" if b.get("run") == self.BATCH_RUN[0]
                    else "")
                 + (f", shared: {b.get('shared')}" if b.get("run") == self.BATCH_RUN[2]
                    else "")
                 + f"\nModel: {' '.join(st['model'].get('peaks', [])) or 'none'}, fit range "
                 f"{st['model'].get('range')}; recorded on {st.get('scan')}.")
        if not d.result:
            return None
        try:
            rows = self.run_procedure_on(st, d.result[0].strip(), d.result[1].strip())
        except ValueError as exc:
            messagebox.showerror("Run procedure", str(exc))
            return None
        self.set_status(f"Procedure {os.path.basename(p)}: {len(rows)} scans "
                        f"({sum(bool(r.get('ok')) for r in rows)} good)")
        return rows


def run_cli(argv):
    """pydiffit --run PROCEDURE DATA [--scans S] [--groups G] [--out DIR]: the batch of
    a procedure without a window; writes <data>_<procedure>_batch.json, .csv and the
    fit results (.dat).  Returns the exit code."""
    import argparse

    ap = argparse.ArgumentParser(prog="pydiffit --run")
    ap.add_argument("procedure")
    ap.add_argument("data", help="file or folder of scans")
    ap.add_argument("--scans", default=None, help="scan numbers, e.g. 1,20,1 (default: "
                                                  "the procedure's)")
    ap.add_argument("--groups", default=None, help="average groups")
    ap.add_argument("--out", default=None, help="folder for the results (default: data)")
    a = ap.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from . import common
    from .agent import AgentBackend
    from .gui_qt import make_app

    st = ProcedureMixin.read_procedure(a.procedure)
    w = make_app()
    inner = common._Backend.impl
    backend = AgentBackend(inner)
    common._Backend.impl = backend  # messages are printed, never block
    try:
        w.open_path(os.path.abspath(os.path.expanduser(a.data)))
        if not w.scans:
            print("\n".join(backend.messages) or f"no scans in {a.data}", file=sys_stderr())
            return 1
        rows = w.run_procedure_on(st, a.scans, a.groups)
        win = w.fit_results_window()
        data = os.path.abspath(os.path.expanduser(a.data)).rstrip("/")
        out = a.out or (data if os.path.isdir(data) else os.path.dirname(data))
        os.makedirs(out, exist_ok=True)
        stem = (f"{os.path.splitext(os.path.basename(data))[0]}_"
                f"{os.path.splitext(os.path.basename(a.procedure))[0]}")
        written = []
        for ext, fn in (("_batch.json", win.save_results), (".csv", win.save),
                        ("_fitres.dat", win.write_fit_results)):
            backend.path = os.path.join(out, stem + ext)
            if fn() is not False and os.path.exists(backend.path):
                written.append(backend.path)
        nok = sum(bool(r.get("ok")) for r in rows)
        print(f"{len(rows)} scans, {nok} good; wrote:\n  " + "\n  ".join(written))
        for m in backend.messages:
            print(m, file=sys_stderr())
        return 0 if rows else 1
    finally:
        common._Backend.impl = inner
        w.close()


def sys_stderr():
    import sys

    return sys.stderr
