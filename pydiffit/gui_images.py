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

from .images import ImageStack

W = QtWidgets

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
        self.stack = ImageStack(path)
        self.sums = None            # last computed ROI sums, for the Add button
        self._updating = False      # spin boxes <-> rectangle, without a loop
        self._relevel = False       # rescale the display at the next frame
        self._busy = False          # reading frames; processEvents lets clicks in
        self._closing = False       # close was asked for while reading

        self.setWindowTitle(f"Detector images: {os.path.basename(path)}")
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
        cx, cy, w, h = self.stack.default_roi()
        # RectROI comes with a bottom-right scale handle of its own
        self.roi = pg.RectROI([cx - w / 2, cy - h / 2], [w, h], pen=pg.mkPen("y", width=2))
        self.view.addItem(self.roi)
        # ChangeFinished, not the live signal: re-summing on every mouse move
        # would re-read the frames while the rectangle is still being dragged.
        self.roi.sigRegionChangeFinished.connect(self.boxes_from_roi)

        self.set_roi(cx, cy, w, h)
        self.show_frame(0)

    # ------------------------------------------------------------ the frames
    def log_toggled(self, _on):
        """log(1 + counts) is a different scale, so the levels have to follow."""
        self._relevel = True
        self.show_frame(self.slider.value())

    def show_frame(self, i):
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

        A detector frame is mostly zero with a few very hot pixels, so min-to-max
        -- what pyqtgraph would do -- puts the whole peak in the bottom percent of
        the scale and shows a black image.  The top of the scale is a high
        percentile instead, and the levels then stay put while the frames are
        stepped through, so a change in brightness is the sample's, not the
        display's.
        """
        hi = float(np.percentile(frame, 99.9))
        if hi <= 0:
            hi = float(frame.max()) or 1.0
        self.view.setLevels(0.0, hi)
        self.view.getHistogramWidget().setHistogramRange(0.0, hi)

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
        """The ROI moved, so the sums no longer belong to it."""
        self.sums = None
        x0, x1, y0, y1 = self.stack.bbox(*self.roi_values())
        n = (x1 - x0) * (y1 - y0)
        self.status.setText(f"ROI x {x0}-{x1}, y {y0}-{y1}  ({n} pixels)" if n
                            else "the ROI is outside the detector")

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
        name = self.master_app.add_roi_column(self.scan, sums, f"roi {cx},{cy} {w}x{h}")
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
        self.stack.close()
        if self.master_app.image_window is self:
            self.master_app.image_window = None  # do not hand out a closed window
        ev.accept()

    def is_open(self):
        return self.isVisible()

    def raise_window(self):
        self.show()
        self.raise_()
        self.activateWindow()
