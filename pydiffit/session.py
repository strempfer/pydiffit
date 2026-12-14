"""Save and open the whole session (mixin of core.Core)."""

import json
import os

from . import __version__
from .common import END, NONE, filedialog, messagebox


class SessionMixin:
    # ---------------------------------------------------------------- sessions
    SESSION_FIELDS = ("var_norm", "var_pol", "var_wa", "var_wb", "var_nest", "var_keep", "var_link",
                      "var_auto_est", "var_auto_fit",
                      "cb_type", "cb_method", "var_maxfev", "var_su_left", "var_su_right",
                      "var_logy", "var_logx", "var_deriv", "var_peaks", "var_resid",
                      "var_show_marked",
                      # the style first: the ticks restored after it are what counts
                      "cb_plot_style", "var_connect", "var_errbars", "var_others_points",
                      "var_scan_names",
                      "var_use_roi", "var_roi_cx", "var_roi_cy",
                      "var_roi_w", "var_roi_h",
                      "var_use_vortex", "var_vortex_lo", "var_vortex_hi", "var_vortex_el")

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
              "database": getattr(self, "db_source", None),
              "scan": self.scan.name if self.scan else None,
              "scan_path": getattr(self.scan, "path", None),
              "columns": self.current_columns(), "user_cols": sorted(self.user_cols),
              "ops": ops, "corr": asdict(self.model.corr), "corr_to_data": self.corr_to_data,
              "labels": dict(self.labels), "removed": sorted(self.removed),
              "range_user": self.range_user, "show_model": self.show_model,
              "fields": {k: getattr(self, k).get() for k in self.SESSION_FIELDS
                         if hasattr(self, k)},
              "extra_rois": getattr(self, "extra_rois", None),
              "model": self.state_dict(),
              "report": self.report_text() if self.result is not None else None}
        win = self.fit_results_window()
        if win is not None and win.raw_rows:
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
        db = st.get("database")
        if (db or st.get("folder_mode")) and src and not os.path.exists(src):
            # from the database: as saved, or a scan folder this computer does not see
            db = db or {}
            self.open_experiment(src, db.get("name"), from_db=True, catalog=db.get("catalog"),
                                 select_path=st.get("scan_path"), select_name=st.get("scan"),
                                 quiet=True)
            if (self.db_source or {}).get("path") != src:
                missing = f"  (data not found: {src})"
        elif src and os.path.exists(src):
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
        self.restore_extra_rois(st.get("extra_rois"))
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
