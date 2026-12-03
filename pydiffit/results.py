"""Logic of the batch results window (BatchCore) and the helpers that build,
sort and merge its rows.  The widgets are in gui_qt.BatchWindowQt."""

import csv
import json
import os
import re

import matplotlib
import numpy as np

from . import __version__
from .batch import match_peaks
from .common import (END, LAYOUTS, MARKERS, QUANTITIES, BatchWindow, TextWindow, filedialog,
                     messagebox, peak_of)
from .readers import TEMP_PATTERN, Scan


def add_intensity(row):
    """Total intensity of a row: sum of the peak integrals of a fit (error: root of
    the summed squares), else the summation integral; as 'intensity' and
    'intensity_err'."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)

    vals = [(v, row.get(k + "_err", np.nan)) for k, v in row.items()
            if k.endswith("_integral") and peak_of(k) and num(v)]
    if vals:
        row["intensity"] = float(sum(v for v, _ in vals))
        errs = [e for _, e in vals if num(e)]
        row["intensity_err"] = float(np.sqrt(sum(e * e for e in errs))) if errs else np.nan
    elif num(row.get("su_integral")):
        row["intensity"] = float(row["su_integral"])
        row["intensity_err"] = row.get("su_integral_err", np.nan)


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


SUM_KEY = "su_integral"  # the summation quantity that is plotted and sent
SU_KEYS = ("su_integral", "su_integral_err", "su_bg_left", "su_bg_right",
           "su_points_left_right")


def merge_row(old, new, kind):
    """The row of a scan after `new` results arrive for it.  kind "sum": the
    summation columns of `new` are added to the old row (a fit stays); kind "fit":
    `new` replaces the old row but keeps its summation columns."""
    if kind == "sum":
        out = dict(old)
        out.update({k: new[k] for k in SU_KEYS if k in new})
        if "_state" not in old:  # summation-only row: ok means a finite integral
            out["ok"] = new.get("ok", True)
        return out
    new.update({k: old[k] for k in SU_KEYS if k in old and k not in new})
    return new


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
        self.row_filter = getattr(self, "row_filter", None)  # (key, lo, hi): Select scans
        self.compare = getattr(self, "compare", [])  # other runs drawn for comparison
        self.stokes = getattr(self, "stokes", None)  # last Stokes fit: x, key, result
        for r in rows:
            add_intensity(r)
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
                           and k not in ("scan_number", "list_index", "list_position", SUM_KEY)
                           and (self.varies(k) or not k.startswith(("md:", "<", "T_")))]
        cand = [k for k in set(self.x_choices) | set(self.all_others)
                if k not in ("scan_number", "list_index") and not k.startswith("<")]
        # data columns (<col>: averages of the scan's columns) are always offered
        self.fluct = {k for k in cand if self.fluctuates(k)}
        self.weak = {k for k in cand if self.fluctuates(k, strict=True)}  # incl. fluct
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
        self.has_fit = bool(self.grid_keys)
        self.has_sum = SUM_KEY in keys and bool(np.isfinite(self.column(SUM_KEY)).any())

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

    FLUCT_MIN_SCANS, FLUCT_RATIO, FLUCT_WITHIN, FLUCT_DIGITS = 8, 10, 3, 1e-3  # 0.1 %
    STRICT_RATIO, STRICT_WITHIN, STRICT_DIGITS = 100, 100, 0.1  # 'only strong changes': 10 %
    ENERGY_DIGITS = 1e-5  # energies (name contains 'energy'): 0.03 eV at 3 keV, both modes

    def fluctuates(self, key, strict=False):
        """True for values that only fluctuate between scans (e.g. encoder readbacks),
        not changed on purpose.  Hidden when the spread over the scans is
        - below FLUCT_DIGITS of the value (0.1 %: e.g. a rail at 609.25 mm moving by
          microns; values below 1, e.g. angles near 0, are compared with 1; energies
          only below ENERGY_DIGITS, so that steps of an eV stay), or
        - below FLUCT_WITHIN times the median spread during a scan (key_err, where
          known), or
        - with FLUCT_MIN_SCANS scans or more: below FLUCT_RATIO times the scatter from
          scan to scan, the median second difference (by scan number; a steady trend
          drops out); random scatter gives about 2-4, ramps much more.  Settings at a
          few levels (e.g. a field switched between -2, 0, 2 T) are never hidden by
          this, even when they change every scan.
        strict ('only strong changes'): factors STRICT_* instead (100 x the noise)."""
        ratio, within_f, digits = ((self.STRICT_RATIO, self.STRICT_WITHIN, self.STRICT_DIGITS)
                                   if strict else
                                   (self.FLUCT_RATIO, self.FLUCT_WITHIN, self.FLUCT_DIGITS))
        v = self.column(key)
        e = self.column(key + "_err")  # spread during each scan, where known (else nan)
        sn = self.column("scan_number") if "scan_number" in self.numeric else None
        if sn is not None and np.isfinite(sn).all():
            order = np.argsort(sn, kind="stable")
            v, e = v[order], e[order]
        ok = np.isfinite(v)
        v, e = v[ok], e[ok]
        if len(v) < 2:
            return False
        spread = np.ptp(v)
        if "energy" in key.lower():
            digits = self.ENERGY_DIGITS
        if spread < digits * max(np.median(np.abs(v)), 1.0):  # near zero: relative to 1
            return True
        within = e[np.isfinite(e)]  # zeros count: one scan with a ramp is not the noise
        if len(within) and spread < within_f * np.median(within):
            return True
        if len(v) < self.FLUCT_MIN_SCANS or spread == 0:
            return False
        gaps = np.diff(np.sort(v))
        if np.mean(gaps < 0.1 * spread / (len(v) - 1)) >= 0.5:  # a few levels: settings
            return False
        noise = np.median(np.abs(np.diff(v, 2)))
        return bool(noise > 0 and spread < ratio * noise)

    def shown(self, keys):
        """keys for the list: 'show all': every key; 'only strong changes': without
        everything below 100 x the noise; both off: without the fluctuating ones."""
        strong = self.var_strong.get()
        return [k for k in keys if not (strong and k in self.weak)
                and (k not in self.fluct or self.var_fluct.get() and not strong)]

    def xcount_text(self, n=None):
        base = self.shown(self.x_choices)
        hidden = len(self.x_choices) - len(base)
        txt = f"{n} of {len(base)}" if n is not None else (
            f"{len(base)} strongly varying" if self.var_strong.get() else f"{len(base)} varying")
        return txt + (f", {hidden} hidden" if hidden else "")

    def fluct_changed(self):
        self.filter_x()
        self.fill_others()
        self.fill_filter_choices()

    def fill_filter_choices(self):
        """Select scans list after show all / only strong changes (GUI hook)."""

    def filter_x(self):
        f = self.var_xfilter.get().strip().lower()
        base = self.shown(self.x_choices)
        vals = [k for k in base if f in k.lower()] if f else base
        cur = self.cx.get()
        self.cx["values"] = vals
        if cur in vals:
            self.cx.set(cur)
        self.lbl_xcount.configure(text=self.xcount_text(len(vals) if f else None))
        if len(vals) == 1:
            self.cx.set(vals[0])
            self.var_xmode.set("other")
            self.plot()

    def fill_others(self):
        f = self.var_ofilter.get().strip().lower()
        base = self.shown(self.all_others)
        self.others = [k for k in base if f in k.lower()] if f else base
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
        """Quantities plotted and sent: peak parameters (Fit), the summation
        integral (Sum) and the chosen other columns."""
        keys = [k for k, v in self.sel.items() if v.get()] if self.var_show_fit.get() else []
        keys += [k for k in self.all_others if k in self.other_sel]
        if self.has_sum and self.var_show_sum.get():
            keys.append(SUM_KEY)
        return keys

    def usable(self, key):
        """Rows whose value of `key` counts: good fits for fit quantities, a finite
        integral for the summation (also where the fit of that scan failed)."""
        if key == SUM_KEY:
            return np.isfinite(self.column(key)) & self.inside()
        return np.array([bool(r["ok"]) for r in self.rows], bool) & self.inside()

    # ------------------------------------------------------- select scans by range
    def inside(self):
        """Rows within the Select scans range (all rows without a selection)."""
        if not self.row_filter:
            return np.ones(len(self.rows), bool)
        key, lo, hi = self.row_filter
        v = self.column(key)
        return np.isfinite(v) & (v >= lo) & (v <= hi)

    def filter_choices(self):
        """Quantities to select scans by: fit results and temperatures, then the
        metadata the x axis lists (show all / only strong changes)."""
        meta = set(self.shown(self.x_choices))
        return [k for k in self.table_keys()
                if k in self.numeric and k not in ("list_index", "list_position")
                and (peak_of(k) or k in ("scan_number", "redchi", "chi2") or k in self.temps
                     or re.fullmatch(r"bg\d+", k) or k.startswith("su_") or k in meta)]

    def set_row_filter(self, key=None, lo=None, hi=None):
        """Only scans with lo <= key <= hi (either may be None: open) are plotted, sent
        and written; key None: all scans.  Rows are kept (All brings them back)."""
        if key:
            if key not in self.numeric:
                raise ValueError(f"no quantity {key!r}")
            lo = -np.inf if lo is None else float(lo)
            hi = np.inf if hi is None else float(hi)
            if lo > hi:
                raise ValueError("min is larger than max")
            self.row_filter = (key, lo, hi)
        else:
            self.row_filter = None
        self.show_filter()
        self.fill_scan_list()
        self.update_info()
        self.plot()
        return int(self.inside().sum())

    # ------------------------------------------------------- compare with other runs
    def compare_with(self, path=None):
        """Draw the batch results of another run (a file of Save results) in the same
        plot, with open symbols and dashed lines, for the same quantities and x."""
        app = self.master_app
        p = path or filedialog.askopenfilename(
            title="Compare with batch results", parent=self, initialdir=app.data_dir(),
            filetypes=[("pydiffit batch results", "*.json"), ("All files", "*")])
        if not p:
            return None
        try:
            with open(p) as f:
                st = json.load(f)
            assert st.get("pydiffit_batch") and st["rows"]
        except Exception:
            messagebox.showerror("Compare", f"{p}\n\nis not a pydiffit batch results file.",
                                 parent=self)
            return None
        rows = batch_rows(st["rows"])[0]
        label = os.path.splitext(os.path.basename(p))[0]
        self.compare = [c for c in self.compare if c["label"] != label]
        self.compare.append({"label": label, "rows": rows, "path": p})
        self.update_info()
        self.plot()
        return label

    def clear_compare(self):
        self.compare = []
        self.update_info()
        self.plot()

    def show_filter(self):
        """Put the selection into the Select scans fields (GUI hook)."""

    def compare_column(self, comp, key):
        return np.array([r.get(key, np.nan) for r in comp["rows"]], float)

    def column(self, key):
        return np.array([r.get(key, np.nan) for r in self.rows], float)

    # ---------------------------------------------------------------- plot
    def plot(self):
        if getattr(self, "_hold_plot", False):
            return
        self.fig.clf()
        self._mark_data = []  # (ax, x, [(y, visible), ...]) per panel, for mark_row
        self._mark_artists = []
        keys = self.selected()
        xk = self.xkey()
        x = self.column(xk)
        xe = self.column(xk + "_err") if self.var_xerr.get() else np.full_like(x, np.nan)
        xe = np.where(np.isfinite(xe), xe, 0)
        if not keys or not self.rows:
            ax = self.fig.add_subplot(111)
            hint = ("select quantities on the left" if self.rows else
                    "no results yet: Batch run, or Add to results in the main window")
            ax.text(0.5, 0.5, hint, ha="center", va="center",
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
            marks = []
            self._mark_data.append((ax, x, marks))
            for j, k in enumerate(gkeys):
                pk = peak_of(k)
                q = k.split("_", 1)[1] if pk else None
                color = colors[(pk - 1) % len(colors)] if pk else colors[(j + 3) % len(colors)]
                marker = MARKERS.get(q, "o") if layout != LAYOUTS[0] else "o"
                y = self.column(k)
                e = self.column(k + "_err")
                ok = self.usable(k)
                if layout == LAYOUTS[2]:
                    first = next((v for v, good_fit in zip(y[order], ok[order])
                                  if good_fit and np.isfinite(v) and v != 0), 1.0)
                    y, e = y / first, e / abs(first)
                label = k
                if pk and pk <= len(self.peaks):
                    label = f"{k} ({self.peaks[pk - 1]})"
                show = (ok | self.var_failed.get()) & self.inside()
                marks.append((y, show))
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
                pts = ax.plot(np.where(self.inside(), x, np.nan), y, marker, ms=8, alpha=0,
                              picker=6)[0]
                self.pick_map[pts] = k
                for ci, comp in enumerate(self.compare):  # other runs: open symbols, dashed
                    cx, cy = self.compare_column(comp, xk), self.compare_column(comp, k)
                    cok = np.array([bool(r.get("ok", True)) for r in comp["rows"]], bool)
                    cok &= np.isfinite(cx) & np.isfinite(cy)
                    if self.row_filter:  # the same selection as for this run
                        fkey, lo, hi = self.row_filter
                        cf = self.compare_column(comp, fkey)
                        cok &= np.isfinite(cf) & (cf >= lo) & (cf <= hi)
                    if not cok.any():
                        continue
                    co = np.argsort(cx[cok], kind="stable")
                    cxs, cys = cx[cok][co], cy[cok][co]
                    if layout == LAYOUTS[2]:
                        cys = cys / next((v for v in cys if v != 0), 1.0)
                    ax.plot(cxs, cys, marker, ms=5, mfc="none", color=color,
                            ls=("--", ":", "-.")[ci % 3], lw=0.8, alpha=0.8,
                            label=f"{label} [{comp['label']}]")
            st = self.stokes
            if st and st["x"] == xk and st["key"] in gkeys and layout != LAYOUTS[2]:
                xs = np.linspace(np.nanmin(x), np.nanmax(x), 400)
                ax.plot(xs, st["res"]["curve"](xs), "--", color="black", lw=1,
                        label="Stokes fit")
                r = st["res"]
                ax.text(0.02, 0.97, "P1 = {:.3f} ± {:.2g}\nP2 = {:.3f} ± {:.2g}\n"
                        "|P3| = {:.4f} ± {:.2g}".format(r["P1"], r["P1_err"], r["P2"],
                                                         r["P2_err"], r["P3"], r["P3_err"]),
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"})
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
        self.mark_row(self.selected_row() if hasattr(self, "tw_scans") else None, draw=False)
        self.canvas.draw_idle()

    def mark_row(self, i, draw=True):
        """Mark scan i in the plot: a ring around its points in every panel and a
        dashed vertical line at its x (only the line where the point is hidden, e.g.
        outside the selection).  Only these artists change, no replot."""
        for a in getattr(self, "_mark_artists", []):
            try:
                a.remove()
            except (ValueError, NotImplementedError):
                pass
        self._mark_artists = []
        if i is not None:
            ring = matplotlib.rcParams["text.color"]
            for ax, x, marks in getattr(self, "_mark_data", []):
                if i >= len(x) or not np.isfinite(x[i]):
                    continue
                self._mark_artists.append(ax.axvline(x[i], color="gray", ls="--", lw=0.8,
                                                     alpha=0.6, zorder=1))
                for y, show in marks:
                    if i < len(y) and show[i] and np.isfinite(y[i]):
                        self._mark_artists += ax.plot(
                            [x[i]], [y[i]], "o", ms=14, mfc="none", mec=ring, mew=1.5,
                            zorder=6, scalex=False, scaley=False)
        if draw and hasattr(self, "canvas"):
            self.canvas.draw_idle()

    def on_pick(self, ev):
        if ev.artist not in self.pick_map or not len(ev.ind):
            return
        self.show_row(int(ev.ind[0]))  # plotted in row order: index = row

    def show_row(self, i, quiet=False):
        """Show batch row i in the main window with its fitted model.  A new fit of
        that scan in the main window then replaces the row (replace_row).  quiet: no
        message if the scan is not in the loaded data."""
        row = self.raw_rows[i]
        app = self.master_app
        index = app.find_scan(row)
        if index is None:
            if quiet:
                return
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
        return self.rows[i].get("intensity", np.nan)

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
        nxt = raw[min(i, len(raw) - 1)] if raw else None
        win = self.set_rows(raw, select=nxt)
        if nxt is not None:  # the now selected fit is shown, as after a click
            win.show_row(win.row_index(nxt), quiet=True)
        app.set_status(f"Removed {row['scan']} from the batch results")
        return win

    def clear_results(self):
        if not messagebox.askyesno("Clear batch results",
                                   f"Remove all {len(self.raw_rows)} scans from the batch "
                                   "results?", parent=self):
            return
        app = self.master_app
        if app.batch_link and app.batch_link[0] is self:
            app.batch_link = None
        self.set_rows([])  # the window stays where it was placed
        app.set_status("Batch results cleared")

    def grid_signature(self):
        """What the widgets of the window are built from (peak grid, x choices,
        Other list): if it stays the same, new rows need no rebuild."""
        return (frozenset(self.keys), frozenset(self.grid_keys), tuple(self.peaks), self.npk,
                frozenset(self.x_choices), tuple(self.temps), frozenset(self.all_others),
                self.has_fit, self.has_sum)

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
                "show": ((self.var_show_fit.get(), self.var_show_sum.get())
                         if self.has_fit and self.has_sum else None),
                "other": set(self.other_sel), "layout": self.cb_layout.get(),
                "opts": {k: getattr(self, k).get() for k in self.VIEW_OPTS},
                "sort": (self.sort_key, self.sort_desc), "geometry": self.window_geometry(),
                "filter": self.row_filter, "compare": list(self.compare)}

    VIEW_OPTS = ("var_err", "var_line", "var_logy", "var_failed", "var_xerr", "var_fluct",
                 "var_strong")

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
        if st.get("show") and self.has_fit and self.has_sum:
            self.var_show_fit.set(st["show"][0])
            self.var_show_sum.set(st["show"][1])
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
        self.row_filter = st.get("filter")
        self.compare = list(st.get("compare") or [])
        self.show_filter()
        self.fill_scan_list()
        self.update_info()
        if st.get("geometry") is not None:
            self.set_window_geometry(st["geometry"])

    # ---------------------------------------------------------------- output
    def result_columns(self, title, with_scan=False):
        """(x key, {column: values}, main key) of the quantities plotted now (good fits
        only) against the current x, with their errors, sorted by x; None (with a
        message) if nothing is selected.  Used by Send to main window and Write fit
        results; with_scan: also the scan number (unless it is x)."""
        keys = self.selected()
        if not keys:
            messagebox.showinfo(title, "Select the quantities first.", parent=self)
            return None
        xk = self.xkey()
        x_all = self.column(xk)
        used = {k: self.usable(k) for k in keys}
        keep = np.any([used[k] & np.isfinite(self.column(k)) for k in keys], axis=0)
        x = x_all[keep]
        order = np.argsort(x, kind="stable")
        cols = {xk: x[order]}
        if self.var_xerr.get():  # x error bars (spread during the scan), where known
            xe = self.column(xk + "_err")[keep][order]
            if np.isfinite(xe).any():
                cols[xk + "_err"] = xe
        for k in keys:
            m = used[k][keep]
            cols[k] = np.where(m, self.column(k)[keep], np.nan)[order]
            err = np.where(m, self.column(k + "_err")[keep], np.nan)[order]
            if np.isfinite(err).any():
                cols[k + "_err"] = err
        # shown first: the quantity with the most values (other ones are columns too)
        main = max(keys, key=lambda k: int(np.isfinite(cols[k]).sum()))
        if with_scan:  # Write fit results: also the total intensity and the scan number
            for k in ("intensity", "intensity_err", "scan_number"):
                if k not in cols and k != xk and k in self.keys:
                    cols[k] = self.column(k)[keep][order]
        return xk, cols, main

    def send_to_main(self):
        """The quantities plotted now (good fits only) against the current x, with
        their errors, as a new scan in the main window, to fit them there."""
        got = self.result_columns("Send to main window")
        if got is None:
            return
        xk, cols, main = got
        keys = [k for k in cols if k != xk and not k.endswith("_err")]
        name = f"batch: {', '.join(keys)} vs {xk.strip('<>')}"
        err_col = main + "_err" if main + "_err" in cols else None
        scan = Scan(name, cols, default_x=xk, default_y=main,
                    meta={"error_column": err_col} if err_col else {})
        self.master_app.add_derived_scan(scan)

    def stokes_fit(self, show=True, ask=True):
        """Polarization analysis: fit I(η′) = I0 (1 + P1 cos 2η′ + P2 sin 2η′) to the main
        plotted quantity against the current x (η′ in degrees, e.g. the analyzer
        rotation md:huber_euler_ana_eta); P1, P2, |P3| = sqrt(1 − P1² − P2²) with
        errors.  The curve is drawn in the plot.  Returns the result dict or None."""
        from .stokes import report, stokes_fit

        got = self.result_columns("Stokes fit")
        if got is None:
            return None
        xk, cols, main = got
        if ask and "eta" not in xk.lower() and not messagebox.askyesno(
                "Stokes fit", f"x is {xk!r}, not an η′ (analyzer rotation) column.\n"
                "Use it as η′ in degrees anyway?", parent=self):
            return None
        try:
            res = stokes_fit(cols[xk], cols[main], cols.get(main + "_err"))
        except ValueError as exc:
            messagebox.showerror("Stokes fit", str(exc), parent=self)
            return None
        self.stokes = {"x": xk, "key": main, "res": res}
        self.plot()
        text = report(res, xk.strip("<>"), main)
        self.master_app.set_status(f"Stokes fit: P1 = {res['P1']:.4g}, P2 = {res['P2']:.4g}, "
                                   f"|P3| = {res['P3']:.4g}")
        if show:
            TextWindow(self, "Stokes fit", text)
        return res

    def write_fit_results(self, path=None):
        """diffit FITRES: the quantities plotted now against the current x, with
        their errors, as a column file that opens like a scan (File > Open file):
        x, the main quantity, its error, the x error (with 'x error bars'), then
        the other quantities, the total intensity and the scan number."""
        got = self.result_columns("Write fit results", with_scan=True)
        if got is None:
            return None
        xk, cols, main = got
        app = self.master_app
        if path is None:
            src = app.path
            stem = os.path.splitext(os.path.basename(src.rstrip("/")))[0] if src else "batch"
            path = filedialog.asksaveasfilename(
                title="Write fit results", defaultextension=".dat", parent=self,
                initialdir=app.data_dir(), initialfile=f"{stem}_{main}.dat",
                filetypes=[("columns", "*.dat *.txt"), ("all", "*")])
            if not path:
                return None
        order = [xk, main] + ([main + "_err"] if main + "_err" in cols else [])
        if xk + "_err" in cols and len(order) == 3:  # never in the 3rd column (y error)
            order.append(xk + "_err")
        tail = [k for k in (xk + "_err", "intensity", "intensity_err", "scan_number")
                if k in cols and k not in order]
        order += [k for k in cols if k not in order and k not in tail] + tail
        names = [re.sub(r"\s+", "_", k.strip()) for k in order]
        data = np.column_stack([cols[k] for k in order])
        header = (f"pydiffit fit results: {self.window_title()}\n"
                  f"source: {app.path or ''}\n" + "  ".join(names))
        np.savetxt(path, data, fmt="%.10g", header=header, comments="# ")
        app.set_status(f"Wrote {len(data)} fit results to {path} (open it like a scan)")
        return path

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

    def table_keys(self):
        """Columns of the table and the CSV, fit results first: scan, number, status,
        peak types, chi2; per peak height, center, hwhm, shape, integral (with
        errors); background; summation; temperatures; then the other columns."""
        keys = list(self.keys)
        q = {name: i for i, (name, _) in enumerate(QUANTITIES)}

        def rank(k):
            base = k[:-4] if k.endswith("_err") else k
            err = k.endswith("_err")
            front = ("scan", "scan_number", "ok", "peaks", "redchi", "chi2", "intensity")
            if base in front:
                return (0, front.index(base), 0, err)
            pk = peak_of(base)
            if pk:
                name = base.split("_", 1)[1]
                return (1, pk, q.get(name, len(q)), err)
            if re.fullmatch(r"bg\d+", base):
                return (2, int(base[2:]), 0, err)
            if base.startswith("su_"):
                return (3, 0, 0, err)
            if base in self.temps:
                return (4, self.temps.index(base), 0, err)
            return (5, keys.index(k), 0, 0)  # the others in their order

        return sorted(keys, key=rank)

    def save(self):
        p = filedialog.asksaveasfilename(defaultextension=".csv", parent=self)
        if not p:
            return
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.table_keys(), extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    def save_plot(self):
        p = filedialog.asksaveasfilename(defaultextension=".png", parent=self,
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"),
                                                    ("SVG", "*.svg")])
        if p:
            self.fig.savefig(p, dpi=200)
