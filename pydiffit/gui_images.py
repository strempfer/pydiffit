"""Detector-image window (PySide6 + pyqtgraph).  The file reading is in images.py.

Shows the area-detector frames belonging to a scan with a frame slider and up
to four rectangular ROIs, and puts the per-frame ROI sums back into the scan as
new columns.  ROI 1 is the main window's; ROIs 2-4 are set only here.  pyqtgraph is imported when the window is built, not at start-up, so a
pydiffit without it keeps working everywhere except here.
"""

import os

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .uiscale import px, resize_px

W = QtWidgets

# Colour tables offered in the window: name shown -> (pyqtgraph name, source).
# gray first, the plain look; the perceptually uniform ones next, because they
# show intensity honestly; turbo and jet last, for contrast at a glance (jet
# invents edges where there are none, so it is offered, not suggested).
COLOR_MAPS = {
    "gray": ("CET-L1", None),
    "viridis": ("viridis", None),
    "inferno": ("inferno", None),
    "magma": ("magma", None),
    "plasma": ("plasma", None),
    "cividis": ("cividis", None),
    "turbo": ("turbo", None),
    "jet": ("jet", "matplotlib"),
}

# ROIs 2-4: rectangle colour on the image, and a darker one for the label text
EXTRA_ROI_COLORS = (("c", "#008b8b"), ("m", "#a000a0"), ("#7fff00", "#4c8c00"))

PYQTGRAPH_HINT = (
    "Showing PAD images and fluorescence spectra needs the 'pyqtgraph' package:\n\n"
    "    conda install -c conda-forge pyqtgraph\n"
    "    (or: pip install pyqtgraph)"
)


class ImageWindowQt(W.QWidget):
    """Frames of one detector file, with an ROI whose sum becomes a column."""

    def __init__(self, master, scan, path):
        import pyqtgraph as pg

        W.QWidget.__init__(self, master, Qt.Window)
        self.master_app = master
        self.scan = scan
        self.stack = master.roi_stack(path)  # shared with 'use ROI', so opened once
        self.sums = None            # last computed ROI sums, for the Add button
        self.sums_err = None        # their errors, when a background was subtracted
        self._updating = False      # spin boxes <-> rectangle, without a loop
        self._relevel = False       # rescale the display at the next frame
        self._busy = False          # reading frames; processEvents lets clicks in
        self._closing = False       # close was asked for while reading
        self._following = False     # being set from the main window: do not echo back

        self.setWindowTitle(f"PAD images: {os.path.basename(path)}")
        self.path = path
        resize_px(self, 900, 760)
        g = master.settings.get("image_geometry")
        if g and len(g) == 4:  # where it was placed last time
            self.setGeometry(*g)

        box = W.QVBoxLayout(self)

        # row-major, because the frames are indexed [y, x]; the default
        # (col-major) would show every image transposed.
        pg.setConfigOption("imageAxisOrder", "row-major")
        self.view = pg.ImageView()
        self.view.ui.roiBtn.hide()       # pyqtgraph's own ROI button; this
        self.view.ui.menuBtn.hide()      # window has an ROI of its own
        box.addWidget(self.view, 1)

        # -- frame slider
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("Frame:"))
        self.slider = W.QSlider(Qt.Horizontal)
        self.slider.setRange(0, max(0, self.stack.n_frames - 1))
        self.slider.valueChanged.connect(self.show_frame)
        row.addWidget(self.slider, 1)
        self.frame_label = W.QLabel()
        self.frame_label.setMinimumWidth(px(220))
        row.addWidget(self.frame_label)
        self.log_box = W.QCheckBox("log")
        self.log_box.setToolTip("show log(1 + counts): weak features beside a strong peak")
        self.log_box.toggled.connect(self.log_toggled)
        row.addWidget(self.log_box)
        self.cmap_box = W.QComboBox()
        self.cmap_box.addItems(list(COLOR_MAPS))
        self.cmap_box.setToolTip("colour table of the image")
        row.addWidget(self.cmap_box)
        self.follow_box = W.QCheckBox("follow scan list")
        self.follow_box.setChecked(True)
        self.follow_box.setToolTip("show the frames of whichever scan is selected in the "
                                   "main window, keeping the ROI")
        row.addWidget(self.follow_box)
        box.addLayout(row)

        # -- ROI, as a centre and a width
        row = W.QHBoxLayout()
        row.addWidget(W.QLabel("ROI centre x, y:"))
        self.sp = {}
        for key, lo, hi in (("cx", 0, self.stack.nx), ("cy", 0, self.stack.ny),
                            ("w", 1, self.stack.nx), ("h", 1, self.stack.ny)):
            if key == "w":
                row.addWidget(W.QLabel("width x, y:"))
            s = W.QSpinBox()
            s.setRange(lo, hi)
            s.setMaximumWidth(px(80))
            s.valueChanged.connect(self.roi_from_boxes)
            self.sp[key] = s
            row.addWidget(s)
        row.addStretch(1)
        box.addLayout(row)

        # -- ROIs 2-4: placed only here, summed beside ROI 1 with 'use PAD ROI'
        app = self.master_app
        app.ensure_roi(self.stack)
        app.ensure_extra_rois("pad")
        self.extras = []
        for k, (_, text_color) in enumerate(EXTRA_ROI_COLORS):
            row = W.QHBoxLayout()
            on = W.QCheckBox(f"ROI {k + 2}")
            on.setStyleSheet(f"QCheckBox {{ color: {text_color}; font-weight: bold; }}")
            on.setToolTip(f"with 'use PAD ROI', every scan also gets this ROI's sum as "
                          f"<detector>_roi{k + 2}, to fit or to normalise by")
            on.toggled.connect(lambda _on, k=k: self.extra_from_boxes(k))
            row.addWidget(on)
            row.addWidget(W.QLabel("centre x, y:"))
            sp = {}
            for key, lo, hi in (("cx", 0, self.stack.nx), ("cy", 0, self.stack.ny),
                                ("w", 1, self.stack.nx), ("h", 1, self.stack.ny)):
                if key == "w":
                    row.addWidget(W.QLabel("width x, y:"))
                s = W.QSpinBox()
                s.setRange(lo, hi)
                s.setMaximumWidth(px(80))
                s.valueChanged.connect(lambda _v, k=k: self.extra_from_boxes(k))
                sp[key] = s
                row.addWidget(s)
            bg = W.QCheckBox("BG")
            bg.setToolTip(f"background: subtract ROI {k + 2}'s counts per pixel, times ROI 1's "
                          f"pixels, from ROI 1\n(the part of it inside ROI 1 left out; several "
                          f"BG ROIs are pooled).  Ticks ROI {k + 2} too.")
            bg.toggled.connect(lambda _on, k=k: self.extra_bg_ticked(k, _on))
            row.addWidget(bg)
            row.addStretch(1)
            box.addLayout(row)
            self.extras.append({"on": on, "sp": sp, "roi": None, "bg": bg})

        # -- buttons
        row = W.QHBoxLayout()
        self.status = W.QLabel()
        row.addWidget(self.status, 1)
        b = W.QPushButton("Add column to the scan")
        b.setToolTip("sum ROI 1 over every frame and put it in the scan as a new column,\n"
                     "<detector>_roi1_a, _b, ... (the same ROI again: the same column)")
        b.clicked.connect(self.add_column)
        row.addWidget(b)
        b = W.QPushButton("Close")
        b.clicked.connect(self.close)
        row.addWidget(b)
        box.addLayout(row)

        # -- the rectangle on the image
        cx, cy, w, h = self.roi_from_app()
        # RectROI comes with a bottom-right scale handle of its own
        self.roi = pg.RectROI([cx - w / 2, cy - h / 2], [w, h], pen=pg.mkPen("y", width=2))
        self.view.addItem(self.roi)
        # ChangeFinished, not the live signal: re-summing on every mouse move
        # would re-read the frames while the rectangle is still being dragged.
        self.roi.sigRegionChangeFinished.connect(self.boxes_from_roi)
        for k, ex in enumerate(self.extras):
            r = pg.RectROI([0, 0], [1, 1], pen=pg.mkPen(EXTRA_ROI_COLORS[k][0], width=2))
            self.view.addItem(r)
            r.sigRegionChangeFinished.connect(lambda _r, k=k: self.extra_from_rect(k))
            ex["roi"] = r

        self._following = True
        try:
            self.set_roi(cx, cy, w, h)
        finally:
            self._following = False
        self.follow_extra_rois()
        cmap = master.settings.get("image_cmap", "gray")
        self.cmap_box.setCurrentText(cmap if cmap in COLOR_MAPS else "gray")
        self.set_cmap(self.cmap_box.currentText())
        self.cmap_box.currentTextChanged.connect(self.set_cmap)
        self.show_frame(0)

    # --------------------------------------------- the ROI the main window holds
    def roi_from_app(self):
        """The ROI of the main window, or this detector's default if it has none.

        One ROI for the whole session: the main window shows it as numbers, this
        window as a rectangle, and 'use ROI' and the batch sum over it.  A fresh
        session starts with zeros, which is no ROI at all -- fall back to the
        beam centre then, and write it back so both agree from the first frame.
        """
        self.master_app.ensure_roi(self.stack)
        return self.master_app.roi_box()

    def roi_to_app(self, cx, cy, w, h):
        """Put this rectangle in the main window's fields and drop its cached sums."""
        app = self.master_app
        for var, value in ((app.var_roi_cx, cx), (app.var_roi_cy, cy),
                           (app.var_roi_w, w), (app.var_roi_h, h)):
            var.set(str(int(round(value))))
        app.roi_sums_cache.clear()

    def show_scan(self, scan, path):
        """Follow the main window to another scan, keeping the ROI and the view.

        ``path`` is None for a scan with no frames: say so rather than leaving
        another scan's frames on screen under its name.
        """
        if self._busy:
            return  # mid-read: the frames are not to be swapped under it
        if path is not None and path == self.path:
            self.scan = scan  # same frames, perhaps a re-read scan object
            return
        # (two scans without frames in a row both have path None, and must still
        # change the title: 'None == None' is not 'showing the same scan')
        self.scan = scan
        self.sums = None
        if not path:
            self.path = None
            self.setWindowTitle(f"PAD images: {scan.name.split()[0]} has none")
            self.status.setText("this scan has no PAD frames")
            self.slider.setEnabled(False)
            self.view.clear()
            return
        self.path = path
        self.stack = self.master_app.roi_stack(path)
        self.setWindowTitle(f"PAD images: {os.path.basename(path)}")
        self.slider.setEnabled(True)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.stack.n_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._following = True  # the ROI is the app's already: nothing to echo
        try:
            for sp in [self.sp] + [ex["sp"] for ex in self.extras]:
                for key, hi in (("cx", self.stack.nx), ("cy", self.stack.ny),
                                ("w", self.stack.nx), ("h", self.stack.ny)):
                    sp[key].setMaximum(hi)
            self.roi_from_boxes()
            for k in range(len(self.extras)):
                self.extra_from_boxes(k)
        finally:
            self._following = False
        self._relevel = True  # another scan, another exposure: rescale
        self.show_frame(0)

    def follows(self):
        return self.follow_box.isChecked()

    def follow_roi(self, box):
        """The ROI was changed in the main window: move the rectangle to match."""
        if self._busy or tuple(box) == tuple(self.roi_values()):
            return
        self._following = True
        try:
            self.set_roi(*box)
        finally:
            self._following = False

    # ------------------------------------------------------------ ROIs 2-4
    def extra_values(self, k):
        sp = self.extras[k]["sp"]
        return (sp["cx"].value(), sp["cy"].value(), sp["w"].value(), sp["h"].value())

    def follow_extra_rois(self):
        """Show ROIs 2-4 as the main window holds them (opening, reset ROI, a
        session): nothing is echoed back."""
        if self._busy:
            return
        self.sums = None  # a background ROI may have changed: ROI 1 is summed anew
        self._following = True
        try:
            for k, ex in enumerate(self.extras):
                on, v = self.master_app.extra_roi("pad", k)
                self._updating = True
                try:
                    ex["on"].setChecked(on)
                    ex["bg"].setChecked(self.master_app.extra_roi_bg("pad", k))
                    if v is not None:
                        for key, value in zip(("cx", "cy", "w", "h"), v):
                            ex["sp"][key].setValue(int(round(value)))
                finally:
                    self._updating = False
                self.extra_from_boxes(k)
        finally:
            self._following = False

    def extra_from_boxes(self, k):
        """Draw ROI k + 2 where its boxes say (as roi_from_boxes does for ROI 1)
        and hand it to the main window, which holds it."""
        ex = self.extras[k]
        if self._updating or self._busy or ex["roi"] is None:  # None: still being built
            return
        on = ex["on"].isChecked()
        x0, x1, y0, y1 = self.stack.bbox(*self.extra_values(k))
        self._updating = True
        try:
            ex["roi"].setPos([x0, y0], finish=False)
            ex["roi"].setSize([max(x1 - x0, 1), max(y1 - y0, 1)], finish=False)
            ex["roi"].setVisible(on)
        finally:
            self._updating = False
        if not self._following:
            app = self.master_app
            if app.set_extra_roi("pad", k, on=on, values=self.extra_values(k)):
                app.extra_rois_changed("pad")

    def extra_bg_ticked(self, k, on):
        """BG ticked or unticked on ROI k + 2: it is held by the main window,
        which re-sums ROI 1 and shows the ROI ticked (follow_extra_rois)."""
        if self._updating or self._following or self._busy:
            return
        app = self.master_app
        if app.set_extra_roi("pad", k, bg=on, values=self.extra_values(k)):
            app.extra_rois_changed("pad")
        self.roi_status()

    def extra_from_rect(self, k):
        """ROI k + 2 was dragged: centre and width into its boxes."""
        if self._updating or self._busy:
            return
        ex = self.extras[k]
        pos, size = ex["roi"].pos(), ex["roi"].size()
        self._updating = True
        try:
            ex["sp"]["w"].setValue(max(1, int(round(size.x()))))
            ex["sp"]["h"].setValue(max(1, int(round(size.y()))))
            ex["sp"]["cx"].setValue(int(round(pos.x() + size.x() / 2)))
            ex["sp"]["cy"].setValue(int(round(pos.y() + size.y() / 2)))
        finally:
            self._updating = False
        self.extra_from_boxes(k)

    # ------------------------------------------------------------ the frames
    def set_cmap(self, name):
        """Use colour table ``name``; the levels are left as they are."""
        import pyqtgraph as pg

        pg_name, source = COLOR_MAPS.get(name, COLOR_MAPS["gray"])
        try:
            cmap = pg.colormap.get(pg_name, source=source) if source else \
                pg.colormap.get(pg_name)
        except Exception as exc:  # e.g. a colour table this pyqtgraph lacks
            self.status.setText(f"colour table {name} not available ({exc})")
            return
        self.view.setColorMap(cmap)
        self.master_app.settings["image_cmap"] = name  # saved when the window closes

    def log_toggled(self, _on):
        """log(1 + counts) is a different scale, so the levels have to follow."""
        self._relevel = True
        self.show_frame(self.slider.value())

    def show_frame(self, i):
        if self.path is None:
            return  # this scan has no frames; the last stack belongs to another
        i = int(i)
        try:
            frame = self.stack.frame(i)
        except RuntimeError as exc:
            self.fail(str(exc))
            return
        if self.log_box.isChecked():
            frame = np.log1p(frame)
        first = self.view.image is None
        self.view.setImage(frame, autoRange=first, autoLevels=False,
                           autoHistogramRange=False)
        if first or self._relevel:
            self._relevel = False
            self.autolevel(frame)
        self.frame_label.setText(f"{i + 1} of {self.stack.n_frames}{self.point_label(i)}")

    def autolevel(self, frame):
        """Scale the display to the data, not to its extremes.

        Min-to-max -- what pyqtgraph would do -- lets the few brightest pixels
        set the scale and leaves everything else black.  So the top of the scale
        is a high percentile, and the levels then stay put while the frames are
        stepped through, so a change in brightness is the sample's, not the
        display's.

        The percentiles are taken over the *measured* pixels only, those above
        zero.  Frames come in two very different kinds, and this is what makes
        one rule work for both:
          * a fluorescence background on every pixel (TiSe2: ~100 counts each,
            only the module gaps at 0) -- measured or all makes little odds;
          * photon counting on a near-empty detector (UAs2 scan 120: 95% of the
            pixels 0, most of the rest 1, and one Bragg spot of ~20 pixels up to
            23305).  There the 99.9th percentile of *all* pixels is 1 count, so
            a single photon was drawn as bright as the spot; over the measured
            pixels it is a few hundred, which shows the spot and its shape.
        """
        measured = frame[frame > 0]
        if not measured.size:  # an empty frame: any scale will do
            self.view.setLevels(0.0, 1.0)
            self.view.getHistogramWidget().setHistogramRange(0.0, 1.0)
            return
        hi = float(np.percentile(measured, 99.9))
        lo = 0.0
        if self.log_box.isChecked():
            # On a log scale a background is far from zero (about 4.5 for the
            # ~100 counts a pixel sees in TiSe2), so starting at 0 spends most of
            # the colour table on nothing and shows the detector in one flat
            # colour: start at a low percentile of the measured pixels instead.
            lo = float(np.percentile(measured, 1.0))
            # ...unless that is the faintest level measured at all -- single
            # photons, on a near-empty detector -- which would then be drawn in
            # the same colour as the empty gaps.  Keep it visible from 0.
            if lo <= float(measured.min()):
                lo = 0.0
        if hi <= lo:
            hi = float(measured.max())
            lo = 0.0 if hi <= lo else lo
        self.view.setLevels(lo, hi)
        self.view.getHistogramWidget().setHistogramRange(lo, hi)

    def point_label(self, i):
        """The scan's x value at this frame, so the slider reads in motor units."""
        try:
            x = self.scan.columns[self.scan.default_x]
        except Exception:
            return ""
        if len(x) != self.stack.n_frames:
            return ""
        return f"   {self.scan.default_x} = {x[i]:g}"

    def fail(self, msg):
        self.status.setText(msg.splitlines()[0])
        W.QMessageBox.warning(self, "PAD images", msg)

    # --------------------------------------------------------------- the ROI
    def set_roi(self, cx, cy, w, h):
        self._updating = True
        try:
            for key, value in (("cx", cx), ("cy", cy), ("w", w), ("h", h)):
                self.sp[key].setValue(int(round(value)))
        finally:
            self._updating = False
        self.roi_from_boxes()

    def roi_from_boxes(self):
        """Draw the rectangle where the spin boxes say.

        The boxes are the model and the sums come from them, so the rectangle is
        always redrawn from them -- including after a drag.  Doing anything else
        lets the two drift apart: the boxes clamp at the edge of the detector and
        round to whole pixels, and a rectangle dragged off the detector would
        then still be drawn out there while the status line and the column came
        from the corner of the frame, with nothing saying so.
        """
        if self._updating or self._busy:
            return
        x0, x1, y0, y1 = self.stack.bbox(*self.roi_values())
        self._updating = True
        try:
            # drawn as the pixels that are summed, not as centre +/- width/2:
            # those differ by half a pixel at an odd width, and by however far
            # the ROI was dragged past the edge of the detector
            self.roi.setPos([x0, y0], finish=False)
            self.roi.setSize([x1 - x0, y1 - y0], finish=False)
        finally:
            self._updating = False
        self.roi_changed()

    def boxes_from_roi(self):
        """The rectangle was dragged: put the centre and width in the boxes."""
        if self._updating or self._busy:
            return
        pos, size = self.roi.pos(), self.roi.size()
        self._updating = True
        try:
            self.sp["w"].setValue(max(1, int(round(size.x()))))
            self.sp["h"].setValue(max(1, int(round(size.y()))))
            self.sp["cx"].setValue(int(round(pos.x() + size.x() / 2)))
            self.sp["cy"].setValue(int(round(pos.y() + size.y() / 2)))
        finally:
            self._updating = False
        self.roi_from_boxes()  # snap the rectangle onto what the boxes now hold

    def roi_values(self):
        return (self.sp["cx"].value(), self.sp["cy"].value(),
                self.sp["w"].value(), self.sp["h"].value())

    def roi_changed(self):
        """The ROI moved: the sums no longer belong to it, and the main window
        holds the one ROI of the session, so it hears about it too."""
        self.sums = None
        x0, x1, y0, y1 = self.stack.bbox(*self.roi_values())
        n = (x1 - x0) * (y1 - y0)
        self.status.setText(f"ROI x {x0}-{x1}, y {y0}-{y1}  ({n} pixels)" if n
                            else "the ROI is outside the PAD")
        if not self._following:
            self.roi_to_app(*self.roi_values())
            self.master_app.roi_changed()

    # -------------------------------------------------------- back to pydiffit
    def compute(self):
        """The ROI sum of every frame, with a progress message while reading.

        processEvents keeps the window alive while the frames are read, which
        also lets the next click in: a second Add would read the same frames
        twice over, a Close would shut the file this loop is reading from, and
        moving the ROI would leave sums that belong to where it used to be.  So
        the ROI is frozen for the duration, and the close deferred to the end.
        """
        if self.sums is not None:
            return self.sums
        if self._busy:
            return None
        if self.path is None:
            self.status.setText("this scan has no PAD frames")
            return None

        def progress(done, total):
            self.status.setText(f"reading frame {done} of {total}...")
            W.QApplication.processEvents()
            return not self._closing

        self._busy = True
        self.freeze_roi(True)
        try:
            extras = self.master_app.extra_roi_boxes("pad")
            got = self.stack.roi_sums_many([self.roi_values()] + [v for _, v in extras],
                                           progress=progress)
            self.sums = None if got is None else got[0]
            self.sums_err = None
            if got is not None and self.master_app.background_boxes():
                # less the BG ROIs, read on the way (a BG ROI is a ticked one)
                self.sums, self.sums_err = self.master_app.roi1_sums(self.stack,
                                                                     self.roi_values())
            path = getattr(self.scan, "path", None)
            if got is not None and path:  # ROIs 2-4 read on the way, for add_column
                for (_, v), sums in zip(extras, got[1:]):
                    self.master_app.cache_sums(self.master_app.extra_key(path, "pad", v),
                                               (sums, None))
        except RuntimeError as exc:
            self.fail(str(exc))
            return None
        finally:
            self._busy = False
            self.freeze_roi(False)
            if self._closing:
                self.close()
        if self.sums is None:  # the window was closed while reading
            return None
        self.roi_status()
        return self.sums

    def freeze_roi(self, on):
        """Hold the ROI still while its frames are being read.

        Greyed out rather than merely ignored, so that it is plain why dragging
        does nothing for the second or two the read takes.
        """
        boxes = list(self.sp.values()) + [ex[b] for ex in self.extras for b in ("on", "bg")] + \
            [s for ex in self.extras for s in ex["sp"].values()]
        for s in boxes:
            s.setEnabled(not on)
        for r in [self.roi] + [ex["roi"] for ex in self.extras]:
            r.translatable = not on
            r.setAcceptedMouseButtons(Qt.NoButton if on else Qt.LeftButton)
            for h in r.getHandles():
                h.setVisible(not on)

    def roi_status(self):
        if self.sums is None:
            return
        bg = "" if self.sums_err is None else " less BG"
        self.status.setText(f"ROI sum{bg}: {self.sums.min():.0f} to {self.sums.max():.0f}, "
                            f"mean {self.sums.mean():.0f}")

    def add_column(self):
        sums = self.compute()
        if sums is None:
            return
        cx, cy, w, h = self.roi_values()
        bgs = [str(k + 2) for k, ex in enumerate(self.extras) if ex["bg"].isChecked()]
        from .images import roi_column

        base = roi_column(self.path, self.scan.path)
        # ROIs 2-4 first, so they are in the column lists add_roi_column rebuilds
        extra = self.master_app.apply_extra_rois(self.scan, "pad", base)
        # the same box on this scan again shows its column: the frame shown
        # does not matter, every frame is summed
        bg = f" - BG ROI {','.join(bgs)}" if bgs and self.sums_err is not None else ""
        name = self.master_app.add_roi_column(
            self.scan, sums, f"roi {cx},{cy} {w}x{h}{bg}", base=base, errors=self.sums_err,
            key=("pad", self.path, cx, cy, w, h, self.master_app.background_boxes()))
        if name:
            self.status.setText(f"added '{name}' to the scan: ROI {cx},{cy} {w}x{h}{bg}"
                                + (f"; and {', '.join(extra)}" if extra else ""))

    # ------------------------------------------------------------------ close
    def closeEvent(self, ev):
        if self._busy:  # mid-read: let the loop finish and close itself
            self._closing = True
            ev.ignore()
            return
        g = self.geometry()
        self.master_app.settings["image_geometry"] = [g.x(), g.y(), g.width(), g.height()]
        from . import core  # through core, so tests can keep ~/.pydiffit.json

        core.save_settings(self.master_app.settings)
        # self.stack is not closed here: it belongs to the app's cache of open
        # stacks, which 'use ROI' shares and which closes it on eviction or quit
        if self.master_app.image_window is self:
            self.master_app.image_window = None  # do not hand out a closed window
        ev.accept()

    def is_open(self):
        return self.isVisible()

    def raise_window(self):
        self.show()
        self.raise_()
        self.activateWindow()
