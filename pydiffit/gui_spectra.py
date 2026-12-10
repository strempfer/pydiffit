"""Fluorescence-spectra window (PySide6 + pyqtgraph).  The reading is in spectra.py.

One spectrum per detector element against energy, a frame slider, and up to
four energy bands -- the ROIs -- whose dead-time corrected sums over the ticked
elements become columns of the scan.  ROI 1 is the main window's; ROIs 2-4 are
set only here, and share its elements.  The twin of the image window
(gui_images.py), for the Vortex instead of the camera.
"""

import os

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .spectra import DEFAULT_EV_PER_BIN, SpectraCube, incident_kev
from .uiscale import px, resize_px

W = QtWidgets

# one colour per element, told apart also by the legend; up to 7 here
# ROIs 2-4: band fill (translucent) and edge / label colour
EXTRA_BAND_COLORS = (((0, 160, 160, 60), "#008b8b"), ((170, 0, 170, 50), "#a000a0"),
                     ((90, 170, 0, 60), "#4c8c00"))

ELEMENT_COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2",
                  "#7f7f7f", "#bcbd22", "#17becf")


def band_inside(band, view):
    """True when the band (lo, hi) lies within ``view`` (lo, hi), all in keV."""
    return min(view) <= min(band) and max(band) <= max(view)


class SpectraWindowQt(W.QWidget):
    """Spectra of one fluorescence-detector file, with an energy band whose sum
    becomes a column."""

    def __init__(self, master, scan, path):
        import pyqtgraph as pg

        W.QWidget.__init__(self, master, Qt.Window)
        self.master_app = master
        self.scan = scan
        self.path = path
        self.cube = SpectraCube(path)
        self.cube.data()  # read now: errors belong to opening, not to the slider
        self._updating = False
        self._following = False  # being set from the main window: do not echo back
        self.curves = []
        self.boxes = []

        st = master.settings
        resize_px(self, 1000, 700)
        g = st.get("spectra_geometry")
        if g and len(g) == 4:
            self.setGeometry(*g)
        box = W.QVBoxLayout(self)

        self.plot = pg.PlotWidget(background="w")
        for side in ("left", "bottom"):
            ax = self.plot.getAxis(side)
            ax.setPen("k")
            ax.setTextPen("k")
        self.plot.setLabel("bottom", "energy (keV, nominal calibration)")
        self.plot.setLabel("left", "counts")
        self.plot.addLegend(offset=(-10, 10), labelTextColor="k")
        # the axes stay put at the lower left: no panning, zooming or context menu
        # by mouse -- x is set from the incident energy, y follows the data; the
        # ROI band can still be dragged
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.enableAutoRange(axis="y")
        box.addWidget(self.plot, 1)

        # -- frame slider, log, follow
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("Frame:"))
        self.slider = W.QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.show_frame)
        row.addWidget(self.slider, 1)
        self.frame_label = W.QLabel()
        self.frame_label.setMinimumWidth(px(220))
        row.addWidget(self.frame_label)
        self.log_box = W.QCheckBox("log")
        self.log_box.setChecked(True)  # spectra span decades: a line beside the elastic peak
        self.log_box.toggled.connect(self.log_toggled)
        row.addWidget(self.log_box)
        self.sum_btn = W.QPushButton("sum elements")
        self.sum_btn.setCheckable(True)
        self.sum_btn.setToolTip("one curve: the ticked elements added up (each dead-time "
                                "corrected when that is ticked) -- what the ROI sums")
        self.sum_btn.toggled.connect(lambda _on: self.show_frame(self.slider.value()))
        row.addWidget(self.sum_btn)
        self.follow_box = W.QCheckBox("follow scan list")
        self.follow_box.setChecked(True)
        row.addWidget(self.follow_box)
        box.addLayout(row)

        # -- x range, in bins: held here and put back after every redraw, since
        # pyqtgraph re-scales x by itself (e.g. when log is switched)
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("bins shown from"))
        self.x_from, self.x_to = W.QSpinBox(), W.QSpinBox()
        for sp in (self.x_from, self.x_to):
            sp.setMaximumWidth(px(80))
            sp.editingFinished.connect(self.apply_x)
            row.addWidget(sp)
            if sp is self.x_from:
                row.addWidget(W.QLabel("to"))
        self.x_label = W.QLabel()
        row.addWidget(self.x_label)
        b = W.QPushButton("auto")
        b.setToolTip("up to the incident energy plus 25%: above it only pile-up and the "
                     "overflow bin")
        b.clicked.connect(self.zoom_to_counts)
        row.addWidget(b)
        b = W.QPushButton("full")
        b.setToolTip("all bins")
        b.clicked.connect(self.full_x)
        row.addWidget(b)
        row.addStretch(1)
        box.addLayout(row)

        # -- ROI band, calibration, elements, dead time
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("ROI (keV):"))
        self.lo = W.QDoubleSpinBox()
        self.hi = W.QDoubleSpinBox()
        for s in (self.lo, self.hi):
            s.setDecimals(3)
            s.setSingleStep(0.01)
            s.setRange(0.0, 1000.0)
            s.setMaximumWidth(px(90))
            s.editingFinished.connect(self.band_from_boxes)
            row.addWidget(s)
        row.addWidget(W.QLabel("eV/bin:"))
        self.gain = W.QDoubleSpinBox()
        self.gain.setDecimals(3)
        self.gain.setRange(0.01, 1000.0)
        self.gain.setValue(float(st.get("spectra_ev_per_bin", DEFAULT_EV_PER_BIN)))
        self.gain.setToolTip("No file records an energy calibration: 10 eV/bin is nominal.\n"
                             "The ROI is held in keV, so a corrected gain keeps it on its line.")
        self.gain.setMaximumWidth(px(80))
        self.gain.editingFinished.connect(self.gain_changed)
        row.addWidget(self.gain)
        self.dt_box = W.QCheckBox("dead-time corrected")
        self.dt_box.setChecked(True)
        self.dt_box.setToolTip("multiply each element by its own dead-time factor, "
                               "frame by frame")
        self.dt_box.setChecked(bool(master.vortex_deadtime))
        self.dt_box.toggled.connect(self.dt_changed)
        row.addWidget(self.dt_box)
        row.addStretch(1)
        box.addLayout(row)

        # -- ROIs 2-4: placed only here, summed beside ROI 1 with 'use Vortex ROI'
        self.extras = []
        for k, (_, color) in enumerate(EXTRA_BAND_COLORS):
            row = W.QHBoxLayout()
            on = W.QCheckBox(f"ROI {k + 2} (keV):")
            on.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            on.setToolTip(f"with 'use Vortex ROI', every scan also gets this band's sum, over "
                          f"the same elements, as vortex_roi{k + 2}, to fit or to normalise by")
            on.toggled.connect(lambda _on, k=k: self.extra_ticked(k, _on))
            row.addWidget(on)
            ex = {"on": on, "band": None}
            for key in ("lo", "hi"):
                sp = W.QDoubleSpinBox()
                sp.setDecimals(3)
                sp.setSingleStep(0.01)
                sp.setRange(0.0, 1000.0)
                sp.setMaximumWidth(px(90))
                sp.editingFinished.connect(lambda k=k: self.extra_from_boxes(k))
                row.addWidget(sp)
                ex[key] = sp
            row.addStretch(1)
            box.addLayout(row)
            self.extras.append(ex)

        self.element_holder = W.QVBoxLayout()  # gets a fresh row of ticks per file
        self.element_widget = None
        box.addLayout(self.element_holder)

        # -- status and buttons
        row = W.QHBoxLayout()
        self.status = W.QLabel()
        row.addWidget(self.status, 1)
        b = W.QPushButton("Add column to the scan")
        b.setToolTip("sum the ROI band of the ticked elements over every frame, "
                     "dead-time corrected, as a new column of the scan:\n"
                     "vortex_roi1_a, _b, ... (the same band again: the same column)")
        b.clicked.connect(self.add_column)
        row.addWidget(b)
        b = W.QPushButton("Close")
        b.clicked.connect(self.close)
        row.addWidget(b)
        box.addLayout(row)

        self.sum_curve = self.plot.plot([], [], pen=pg.mkPen("k", width=1.6))
        self.sum_curve.setVisible(False)
        self.band = pg.LinearRegionItem(brush=pg.mkBrush(255, 190, 0, 70),
                                        pen=pg.mkPen("#b8860b", width=1.5))
        self.band.setZValue(-10)
        # ChangeFinished: the sum is redone when the band is let go, not while dragged
        self.band.sigRegionChangeFinished.connect(self.boxes_from_band)
        self.plot.addItem(self.band)
        for k, ex in enumerate(self.extras):
            fill, color = EXTRA_BAND_COLORS[k]
            band = pg.LinearRegionItem(brush=pg.mkBrush(*fill), pen=pg.mkPen(color, width=1.2))
            band.setZValue(-11 - k)
            band.setVisible(False)
            band.sigRegionChangeFinished.connect(lambda _b, k=k: self.extra_from_band(k))
            self.plot.addItem(band)
            ex["band"] = band

        self.load_cube(first=True)

    # ----------------------------------------------------------- one file
    def load_cube(self, first=False):
        """Set up for self.cube: slider, element ticks, curves, the band."""
        self.setWindowTitle(f"Fluorescence spectra: {os.path.basename(self.path)}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.cube.n_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(True)
        self.build_elements()
        if first:
            app = self.master_app
            app.ensure_vortex(self.cube)  # an unset band: the tallest line
            self.place_extras_at_opening()
            self._following = True        # the main window's already: nothing to echo
            try:
                self.ticks_from_text(app.var_vortex_el.get())
                self.set_band(*app.vortex_band())
            finally:
                self._following = False
            self.follow_extra_rois()
        else:
            # following another scan: the band is unchanged, and the main window
            # is in the middle of showing that scan -- tell it nothing
            self._following = True
            try:
                self.roi_changed()
            finally:
                self._following = False
        for sp in (self.x_from, self.x_to):
            sp.setRange(0, self.cube.n_bins)
        self.plot.setLogMode(y=self.log_box.isChecked())
        self.show_frame(0)
        # auto range on opening; when following, only if the incident energy moved
        # by more than 10% -- otherwise keep the bins shown, which may be typed
        e = incident_kev(self.scan)
        last = getattr(self, "_zoom_incident", None)
        if first or (e and (not last or abs(e - last) > 0.1 * last)):
            self.zoom_to_counts()
        else:
            self.apply_x()
        if self.cube.dead_time is None:
            self.dt_box.setEnabled(False)
            self.dt_box.setToolTip("this file records no dead-time factors")

    def build_elements(self):
        """One tick and one curve per element: 1, 4 or 7, as the file has them.

        Rebuilt from scratch for every file.  A choice made by hand carries over
        to a file with the same number of elements (stepping through one run);
        a detector with another count starts with all of them ticked.
        """
        import pyqtgraph as pg

        old = [b.isChecked() for b in self.boxes]
        keep = old if len(old) == self.cube.n_elements else None
        if not old:  # opening: the main window's choice
            chosen = self.master_app.parse_elements(self.master_app.var_vortex_el.get(),
                                                    self.cube.n_elements)
            keep = [e in chosen for e in range(self.cube.n_elements)]
        if self.element_widget is not None:
            self.element_holder.removeWidget(self.element_widget)
            self.element_widget.deleteLater()
        for c in self.curves:
            self.plot.removeItem(c)
        legend = self.plot.plotItem.legend
        if legend is not None:
            legend.clear()
        self._legend_names = None
        self.element_widget = W.QWidget()
        row = W.QHBoxLayout(self.element_widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(W.QLabel("elements in the sum:"))
        self.boxes, self.curves = [], []
        for e in range(self.cube.n_elements):
            color = ELEMENT_COLORS[e % len(ELEMENT_COLORS)]
            b = W.QCheckBox(str(e + 1))
            b.setChecked(True if keep is None else keep[e])
            b.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; }}")
            b.setToolTip(f"element {e + 1}: in the ROI sum when ticked")
            b.toggled.connect(lambda _on: self.elements_changed())
            row.addWidget(b)
            self.boxes.append(b)
            self.curves.append(self.plot.plot([], [], pen=pg.mkPen(color, width=1.3)))
        row.addStretch(1)
        self.element_holder.addWidget(self.element_widget)

    def zoom_to_counts(self):
        """'auto': up to the incident energy (plus a margin), not all 4096 bins;
        above it there is only pile-up and the overflow bin."""
        self._zoom_incident = incident_kev(self.scan)
        top = self.cube.display_top_kev(self._zoom_incident, self.gain.value())
        self.set_x_bins(0, int(np.ceil(top * 1000.0 / self.gain.value())))

    def full_x(self):
        self.set_x_bins(0, self.cube.n_bins)

    def set_x_bins(self, b0, b1):
        for sp, v in ((self.x_from, b0), (self.x_to, b1)):
            sp.blockSignals(True)
            sp.setValue(int(v))
            sp.blockSignals(False)
        self.apply_x()

    def apply_x(self):
        """Show the bins in the fields, as energies on the axis."""
        b0, b1 = sorted((self.x_from.value(), self.x_to.value()))
        if b1 <= b0:
            b1 = min(self.cube.n_bins, b0 + 1)
        step = self.gain.value() / 1000.0
        self.plot.setXRange(b0 * step, b1 * step, padding=0)
        self.x_label.setText(f"= {b0 * step:.2f} to {b1 * step:.2f} keV")

    def log_toggled(self, on):
        self.plot.setLogMode(y=on)
        self.show_frame(self.slider.value())  # the curves are clipped for log
        self.apply_x()

    def energies(self):
        return (np.arange(self.cube.n_bins) + 0.5) * self.gain.value() / 1000.0

    def show_frame(self, i):
        if self.path is None:
            return
        i = int(i)
        spec = self.cube.spectrum(i)
        x = self.energies()
        log = self.log_box.isChecked()
        summed = self.sum_btn.isChecked()
        chosen = self.chosen()
        shown = []  # (curve, legend name), in drawing order
        for e, c in enumerate(self.curves):
            on = e in chosen and not summed  # an unticked element is gone, not faint
            c.setVisible(on)
            if on:
                c.setData(x, np.maximum(spec[e], 0.5) if log else spec[e])
                shown.append((c, f"element {e + 1}"))
        self.sum_curve.setVisible(summed and bool(chosen))
        if summed and chosen:
            f = self.cube.factors(self.dt_box.isChecked())[i, chosen]
            total = (spec[chosen] * f[:, None]).sum(axis=0)
            self.sum_curve.setData(x, np.maximum(total, 0.5) if log else total)
            shown.append((self.sum_curve, "sum of " + ", ".join(str(e + 1) for e in chosen)))
        self.set_legend(shown)
        self.frame_label.setText(f"{i + 1} of {self.cube.n_frames}{self.point_label(i)}")
        self.frame_status(i)

    def set_legend(self, shown):
        """The legend lists only what is drawn."""
        names = [n for _, n in shown]
        if names == getattr(self, "_legend_names", None):
            return
        self._legend_names = names
        legend = self.plot.plotItem.legend
        if legend is None:
            return
        legend.clear()
        for curve, name in shown:
            legend.addItem(curve, name)

    def point_label(self, i):
        try:
            x = self.scan.columns[self.scan.default_x]
        except Exception:
            return ""
        if len(x) != self.cube.n_frames:
            return ""
        return f"   {self.scan.default_x} = {x[i]:g}"

    # ------------------------------------------------------- the ROI band
    def band_kev(self):
        return self.lo.value(), self.hi.value()

    def set_band(self, lo, hi):
        lo, hi = sorted((float(lo), float(hi)))
        self._updating = True
        try:
            self.lo.setValue(lo)
            self.hi.setValue(hi)
            self.band.setRegion((lo, hi))
        finally:
            self._updating = False
        self.roi_changed()

    def band_from_boxes(self):
        if not self._updating:
            self.set_band(*self.band_kev())

    def boxes_from_band(self):
        if not self._updating:
            self.set_band(*self.band.getRegion())

    def gain_changed(self):
        """A new calibration moves the bins under the band, not the band: it
        stays on the energy it names, so a band drifting off its line says the
        gain is wrong."""
        self.master_app.settings["spectra_ev_per_bin"] = self.gain.value()
        self.show_frame(self.slider.value())
        self.apply_x()  # the same bins, at their new energies
        self.roi_changed()

    def dt_changed(self, on):
        self.master_app.vortex_deadtime = bool(on)
        self.show_frame(self.slider.value())
        self.roi_changed()

    def elements_changed(self):
        self.show_frame(self.slider.value())
        self.roi_changed()

    def elements_text(self):
        """The ticks as the main window writes them: 'all', or '1,3'."""
        chosen = self.chosen()
        if len(chosen) == len(self.boxes):
            return "all"
        return ",".join(str(e + 1) for e in chosen)

    def ticks_from_text(self, text):
        chosen = self.master_app.parse_elements(text, len(self.boxes))
        for e, b in enumerate(self.boxes):
            b.blockSignals(True)
            b.setChecked(e in chosen)
            b.blockSignals(False)

    def follow_band(self, band, elements):
        """The Vortex ROI was changed in the main window: show it here."""
        if tuple(band) == tuple(self.band_kev()) and elements == self.elements_text():
            return
        self._following = True
        try:
            self.ticks_from_text(elements)
            self.set_band(*band)
            self.show_frame(self.slider.value())
        finally:
            self._following = False

    def chosen(self):
        return [e for e, b in enumerate(self.boxes) if b.isChecked()]

    # ------------------------------------------------------- ROIs 2-4
    def extra_band(self, k):
        ex = self.extras[k]
        return tuple(sorted((ex["lo"].value(), ex["hi"].value())))

    def follow_extra_rois(self):
        """Show ROIs 2-4 as the main window holds them; nothing is echoed back."""
        self._following = True
        try:
            for k, ex in enumerate(self.extras):
                on, v = self.master_app.extra_roi("vortex", k)
                self._updating = True
                try:
                    ex["on"].setChecked(on)
                    if v is not None:
                        ex["lo"].setValue(min(v))
                        ex["hi"].setValue(max(v))
                finally:
                    self._updating = False
                self.extra_from_boxes(k)
        finally:
            self._following = False

    def shown_kev(self):
        """(lo, hi) energies of the bins shown."""
        b0, b1 = sorted((self.x_from.value(), self.x_to.value()))
        step = self.gain.value() / 1000.0
        return b0 * step, b1 * step

    def extras_on_lines(self, ks, view):
        """{k: band} for ROIs ``ks`` (k + 2) on peaks seen in ``view`` (keV)."""
        lines = self.cube.line_kevs(*view, self.gain.value())
        return self.master_app.extra_bands_on_lines(ks, lines)

    def place_extras_at_opening(self):
        """ROIs 2-4 never placed, or beyond the range 'auto' shows (left from
        another sample or energy: above the incident energy there is only
        pile-up), go onto peaks of this spectrum that ROI 1 leaves free."""
        app = self.master_app
        if not app.vortex_is_set():
            return
        view = (0.0, self.cube.display_top_kev(incident_kev(self.scan), self.gain.value()))
        ks, moved = [], False
        for k in range(len(self.extras)):
            on, v = app.extra_roi("vortex", k)
            if v is None or not band_inside(v, view):
                ks.append(k)
                moved = moved or on
        for k, band in self.extras_on_lines(ks, view).items():
            app.set_extra_roi("vortex", k, values=band)
        if moved:  # ticked ones were summed where they were: once this window is up
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, lambda: app.extra_rois_changed("vortex"))

    def extra_ticked(self, k, on):
        """Ticking a ROI that lies outside the energies shown puts it on a peak
        that is shown, instead of somewhere off to the right."""
        ex = self.extras[k]
        if on and not (self._updating or self._following) and ex["band"] is not None:
            view = self.shown_kev()
            if not band_inside(self.extra_band(k), view):
                lo, hi = self.extras_on_lines([k], view)[k]
                self._updating = True
                try:
                    ex["lo"].setValue(lo)
                    ex["hi"].setValue(hi)
                finally:
                    self._updating = False
        self.extra_from_boxes(k)

    def extra_from_boxes(self, k):
        """Draw band k + 2 where its fields say, and hand it to the main window."""
        ex = self.extras[k]
        if self._updating or ex["band"] is None:  # None: still being built
            return
        on = ex["on"].isChecked()
        lo, hi = self.extra_band(k)
        self._updating = True
        try:
            ex["lo"].setValue(lo)
            ex["hi"].setValue(hi)
            ex["band"].setRegion((lo, hi))
            ex["band"].setVisible(on)
        finally:
            self._updating = False
        if not self._following:
            app = self.master_app
            if app.set_extra_roi("vortex", k, on=on, values=(lo, hi)):
                app.extra_rois_changed("vortex")

    def extra_from_band(self, k):
        """Band k + 2 was dragged: its limits into the fields."""
        if self._updating:
            return
        ex = self.extras[k]
        lo, hi = sorted(ex["band"].getRegion())
        self._updating = True
        try:
            ex["lo"].setValue(lo)
            ex["hi"].setValue(hi)
        finally:
            self._updating = False
        self.extra_from_boxes(k)

    def roi_changed(self):
        """The band, elements, gain or dead time changed: they are the main
        window's Vortex ROI too, which re-sums if it is in use."""
        lo, hi = self.band_kev()
        b0, b1 = self.cube.bin_range(lo, hi, self.gain.value())
        self._bins = (b0, b1)
        self.frame_status(self.slider.value())
        if not self._following:
            app = self.master_app
            app.var_vortex_lo.set(f"{lo:.3f}")
            app.var_vortex_hi.set(f"{hi:.3f}")
            app.var_vortex_el.set(self.elements_text())
            app.vortex_changed()

    def frame_status(self, i):
        b0, b1 = getattr(self, "_bins", (0, 0))
        chosen = self.chosen()
        if not chosen:
            self.status.setText("no element ticked: nothing to sum")
            return
        if b1 <= b0:
            self.status.setText("the ROI band holds no bins")
            return
        spec = self.cube.spectrum(i)[chosen, b0:b1].sum(axis=1)
        f = self.cube.factors(self.dt_box.isChecked())[i, chosen]
        corr = "dead-time corrected" if self.dt_box.isChecked() and \
            self.cube.dead_time is not None else "raw"
        self.status.setText(f"bins {b0}-{b1}, elements {', '.join(str(e + 1) for e in chosen)}: "
                            f"{(spec * f).sum():.0f} counts in this frame ({corr})")

    # -------------------------------------------------- back to pydiffit
    def add_column(self):
        if self.path is None:
            self.status.setText("this scan has no fluorescence spectra")
            return
        b0, b1 = self._bins
        chosen = self.chosen()
        if not chosen or b1 <= b0:
            self.status.setText("nothing to sum: tick an element and give a band")
            return
        sums, errors = self.cube.roi_sums(b0, b1, chosen, self.dt_box.isChecked())
        from .images import roi_column

        lo, hi = self.band_kev()
        note = f"{lo:.3f}-{hi:.3f} keV, elements {','.join(str(e + 1) for e in chosen)}"
        base = roi_column(self.path, getattr(self.scan, "path", None))
        # ROIs 2-4 first, so they are in the column lists add_roi_column rebuilds
        extra = self.master_app.apply_extra_rois(self.scan, "vortex", base)
        key = ("vortex", self.path, b0, b1, tuple(chosen), self.dt_box.isChecked())
        name = self.master_app.add_roi_column(self.scan, sums, note, base=base,
                                              errors=errors, kind="vortex", key=key)
        if name:
            self.status.setText(f"added '{name}' to the scan: {note}"
                                + (f"; and {', '.join(extra)}" if extra else ""))

    # ------------------------------------------------- follow the scan list
    def show_scan(self, scan, path):
        """Follow the main window to another scan, keeping band, gain and the
        element choice (as far as the new file has those elements)."""
        if path is not None and path == self.path:
            self.scan = scan
            return
        self.scan = scan
        if not path:
            self.path = None
            self.setWindowTitle(f"Fluorescence spectra: {scan.name.split()[0]} has none")
            self.status.setText("this scan has no fluorescence spectra")
            self.slider.setEnabled(False)
            for c in self.curves:
                c.setData([], [])
            self.sum_curve.setData([], [])
            return
        try:
            cube = SpectraCube(path)
            cube.data()
        except RuntimeError as exc:
            self.path = None
            self.status.setText(str(exc).splitlines()[0])
            return
        self.path, self.cube = path, cube
        self.load_cube()

    def follows(self):
        return self.follow_box.isChecked()

    def closeEvent(self, ev):
        g = self.geometry()
        self.master_app.settings["spectra_geometry"] = [g.x(), g.y(), g.width(), g.height()]
        from . import core  # through core, so tests can keep ~/.pydiffit.json

        core.save_settings(self.master_app.settings)
        if self.master_app.spectra_window is self:
            self.master_app.spectra_window = None
        ev.accept()

    def is_open(self):
        return self.isVisible()

    def raise_window(self):
        self.show()
        self.raise_()
        self.activateWindow()
