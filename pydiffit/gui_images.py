"""Detector-image window (PySide6 + pyqtgraph).  The file reading is in images.py.

Shows the area-detector frames belonging to a scan with a frame slider and one
rectangular ROI, and puts the per-frame ROI sum back into the scan as a new
column.  pyqtgraph is imported when the window is built, not at start-up, so a
pydiffit without it keeps working everywhere except here.
"""

import os

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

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

PYQTGRAPH_HINT = (
    "Showing detector images needs the 'pyqtgraph' package:\n\n"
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
        self._updating = False      # spin boxes <-> rectangle, without a loop
        self._relevel = False       # rescale the display at the next frame
        self._busy = False          # reading frames; processEvents lets clicks in
        self._closing = False       # close was asked for while reading
        self._following = False     # being set from the main window: do not echo back

        self.setWindowTitle(f"Detector images: {os.path.basename(path)}")
        self.path = path
        self.resize(900, 760)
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
        self.frame_label.setMinimumWidth(220)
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
            s.setMaximumWidth(80)
            s.valueChanged.connect(self.roi_from_boxes)
            self.sp[key] = s
            row.addWidget(s)
        row.addStretch(1)
        box.addLayout(row)

        # -- buttons
        row = W.QHBoxLayout()
        self.status = W.QLabel()
        row.addWidget(self.status, 1)
        b = W.QPushButton("Add column to the scan")
        b.setToolTip("sum the ROI over every frame and put it in the scan as a new column")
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

        self._following = True
        try:
            self.set_roi(cx, cy, w, h)
        finally:
            self._following = False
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
            self.setWindowTitle(f"Detector images: {scan.name.split()[0]} has none")
            self.status.setText("this scan has no detector frames")
            self.slider.setEnabled(False)
            self.view.clear()
            return
        self.path = path
        self.stack = self.master_app.roi_stack(path)
        self.setWindowTitle(f"Detector images: {os.path.basename(path)}")
        self.slider.setEnabled(True)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.stack.n_frames - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._following = True  # the ROI is the app's already: nothing to echo
        try:
            for key, hi in (("cx", self.stack.nx), ("cy", self.stack.ny),
                            ("w", self.stack.nx), ("h", self.stack.ny)):
                self.sp[key].setMaximum(hi)
            self.roi_from_boxes()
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
        W.QMessageBox.warning(self, "Detector images", msg)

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
                            else "the ROI is outside the detector")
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
            self.status.setText("this scan has no detector frames")
            return None

        def progress(done, total):
            self.status.setText(f"reading frame {done} of {total}...")
            W.QApplication.processEvents()
            return not self._closing

        self._busy = True
        self.freeze_roi(True)
        try:
            self.sums = self.stack.roi_sums(*self.roi_values(), progress=progress)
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
        for s in self.sp.values():
            s.setEnabled(not on)
        self.roi.translatable = not on
        self.roi.setAcceptedMouseButtons(Qt.NoButton if on else Qt.LeftButton)
        for h in self.roi.getHandles():
            h.setVisible(not on)

    def roi_status(self):
        if self.sums is None:
            return
        self.status.setText(f"ROI sum: {self.sums.min():.0f} to {self.sums.max():.0f}, "
                            f"mean {self.sums.mean():.0f}")

    def add_column(self):
        sums = self.compute()
        if sums is None:
            return
        cx, cy, w, h = self.roi_values()
        from .images import roi_column

        name = self.master_app.add_roi_column(self.scan, sums, f"roi {cx},{cy} {w}x{h}",
                                              base=roi_column(self.path, self.scan.path))
        if name:
            self.status.setText(f"added '{name}' to the scan: ROI {cx},{cy} {w}x{h}")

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
