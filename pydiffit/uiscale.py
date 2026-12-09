"""Font size of the whole interface (View > Larger / Smaller font, Ctrl++ / Ctrl+- / Ctrl+0).

One factor scales the application font, the fonts set on single widgets (fixed
font of the report, the smaller parameter table, bold buttons), the pixel widths
and heights given to fields and lists, table columns and rows, toolbar icons, the
text of the matplotlib plots and the window sizes, so that a larger font does not
squeeze into windows and fields laid out for the smaller one.

Widgets are built at the current factor (px() for pixel sizes, fixed_font());
set_scale() then records each widget's size at factor 1 the first time it
changes it, so stepping up and down does not drift by rounding.
"""

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

W = QtWidgets

STEPS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 1.9, 2.2, 2.5, 3.0)
LIMITS = (STEPS[0], STEPS[-1])
_state = {"scale": 1.0}

# widgets whose pixel minimum / maximum sizes come from pydiffit (px) or follow the
# font (fontMetrics); windows are left alone, their minimum comes from the layout
_SIZED = (W.QLineEdit, W.QLabel, W.QAbstractButton, W.QComboBox, W.QAbstractSpinBox,
          W.QAbstractScrollArea, W.QSlider, W.QGroupBox)
_NOMAX = 16777215  # QWIDGETSIZE_MAX
_SIZE_KEY, _FONT_KEY, _ICON_KEY, _DPI_KEY = "pdx_size", "pdx_font", "pdx_icon", "pdx_dpi"
_ROWS_KEY = "pdx_rows"


def scale():
    return _state["scale"]


def px(n):
    """Pixel size n (laid out for the normal font) at the current font size."""
    return int(round(n * _state["scale"]))


def clamp(s):
    try:
        s = float(s)
    except (TypeError, ValueError):
        return 1.0
    return min(LIMITS[1], max(LIMITS[0], s)) if s == s else 1.0


def step(direction):
    """Next factor of STEPS up (+1) or down (-1) from the current one; 0: normal."""
    if direction == 0:
        return 1.0
    s = _state["scale"]
    if direction > 0:
        return next((x for x in STEPS if x > s + 1e-6), STEPS[-1])
    return next((x for x in reversed(STEPS) if x < s - 1e-6), STEPS[0])


def fixed_font(size=None):
    """The system fixed-width font (point size `size` at the normal font), scaled."""
    f = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    if size:
        f.setPointSizeF(size * _state["scale"])
    elif f.pointSizeF() > 0:
        f.setPointSizeF(f.pointSizeF() * _state["scale"])
    elif f.pixelSize() > 0:
        f.setPixelSize(max(1, px(f.pixelSize())))
    return f


def _app_font(qapp, s):
    if not hasattr(qapp, "_pdx_base_font"):  # the platform's font, before any scaling
        qapp._pdx_base_font = QtGui.QFont(qapp.font())
    f = QtGui.QFont(qapp._pdx_base_font)
    if f.pointSizeF() > 0:
        f.setPointSizeF(f.pointSizeF() * s)
    elif f.pixelSize() > 0:
        f.setPixelSize(max(1, int(round(f.pixelSize() * s))))
    qapp.setFont(f)


def init_scale(s):
    """At start-up, before any window is built: application font at factor s."""
    s = clamp(s)
    _state["scale"] = s
    qapp = W.QApplication.instance()
    if qapp is not None:
        _app_font(qapp, s)
    return s


def scale_canvas(canvas):
    """Matplotlib canvas: its figure's dpi at creation is the dpi of the normal font;
    the text (and lines) of the plot follow the factor from then on."""
    if canvas.property(_DPI_KEY) is None:
        canvas.setProperty(_DPI_KEY, float(canvas.figure._original_dpi))
    _apply_dpi(canvas)


def _apply_dpi(canvas):
    fig = canvas.figure
    try:
        fig._original_dpi = canvas.property(_DPI_KEY) * _state["scale"]
        fig._set_dpi(fig._original_dpi * canvas.device_pixel_ratio, forward=False)
    except AttributeError:  # matplotlib internals changed: plot keeps its size
        return
    size = canvas.size()
    if size.width() > 1 and size.height() > 1:  # new size in inches for the new dpi
        canvas.resizeEvent(QtGui.QResizeEvent(size, size))


def _record(w, old):
    """Sizes of w at factor 1, once (later steps start from them, no rounding drift)."""
    if isinstance(w, _SIZED) and not w.isWindow() and w.property(_SIZE_KEY) is None:
        vals = [w.minimumWidth(), w.maximumWidth(), w.minimumHeight(), w.maximumHeight()]
        w.setProperty(_SIZE_KEY, [-1.0 if v in (0, _NOMAX) else v / old for v in vals])
    if w.testAttribute(Qt.WA_SetFont) and w.property(_FONT_KEY) is None:
        f = w.font()
        if f.pointSizeF() > 0:
            w.setProperty(_FONT_KEY, [f.pointSizeF() / old, 0.0])
        elif f.pixelSize() > 0:
            w.setProperty(_FONT_KEY, [0.0, f.pixelSize() / old])
    if isinstance(w, W.QToolBar) and w.property(_ICON_KEY) is None:
        icon = w.iconSize()
        w.setProperty(_ICON_KEY, [icon.width() / old, icon.height() / old])


def _apply(w, s):
    base = w.property(_SIZE_KEY)
    if base is not None:
        mw, xw, mh, xh = (int(round(v * s)) if v >= 0 else None for v in base)
        if mw is not None:
            w.setMinimumWidth(mw)
        if xw is not None:
            w.setMaximumWidth(max(xw, mw or 0))
        if mh is not None:
            w.setMinimumHeight(mh)
        if xh is not None:
            w.setMaximumHeight(max(xh, mh or 0))
    base = w.property(_FONT_KEY)
    if base is not None:
        f = QtGui.QFont(w.font())
        if base[0] > 0:
            f.setPointSizeF(base[0] * s)
        else:
            f.setPixelSize(max(1, int(round(base[1] * s))))
        w.setFont(f)
    base = w.property(_ICON_KEY)
    if base is not None:
        w.setIconSize(QtCore.QSize(int(round(base[0] * s)), int(round(base[1] * s))))
    if w.property(_DPI_KEY) is not None:
        _apply_dpi(w)
    if w.styleSheet():  # style-sheet widgets keep their old font unless polished again
        w.style().unpolish(w)
        w.style().polish(w)
        w.updateGeometry()


def _scale_headers(view, r, s, old):
    """Columns (the user may have set them: by the ratio) and row heights of tables."""
    if isinstance(view, W.QTableView):
        heads = (view.horizontalHeader(), view.verticalHeader())
    elif isinstance(view, W.QTreeView):
        heads = (view.header(),)
    else:
        return
    for h in heads:
        last = h.count() - 1 if h.stretchLastSection() else -1
        if h.orientation() == Qt.Vertical:  # rows: from the sizes at factor 1
            base = h.property(_ROWS_KEY)
            if base is None:
                base = [h.minimumSectionSize() / old, h.defaultSectionSize() / old]
                h.setProperty(_ROWS_KEY, base)
            mn, df = (max(1, int(round(v * s))) for v in base)
            h.setMinimumSectionSize(min(mn, h.minimumSectionSize()))  # never above default
            h.setDefaultSectionSize(df)
            h.setMinimumSectionSize(mn)
            for i in range(h.count()):
                if h.sectionResizeMode(i) == W.QHeaderView.Interactive:
                    h.resizeSection(i, df)
            continue
        for i in range(h.count()):
            if i != last and h.sectionResizeMode(i) == W.QHeaderView.Interactive:
                h.resizeSection(i, max(1, round(h.sectionSize(i) * r)))


def _scale_window(w, r):
    """Window size by the ratio, kept on its screen."""
    if w.isMaximized() or w.isFullScreen() or w.windowType() not in (Qt.Window, Qt.Dialog):
        return
    g = w.geometry()
    scr = w.screen() or W.QApplication.primaryScreen()
    nw, nh = round(g.width() * r), round(g.height() * r)
    nw, nh = max(nw, w.minimumSizeHint().width()), max(nh, w.minimumSizeHint().height())
    x, y = g.x(), g.y()
    if scr is not None:
        a = scr.availableGeometry()
        frame_w = w.frameGeometry().width() - g.width()
        frame_h = w.frameGeometry().height() - g.height()
        nw, nh = min(nw, a.width() - frame_w), min(nh, a.height() - frame_h)
        x = max(a.left(), min(x, a.right() + 1 - nw - frame_w))
        y = max(a.top(), min(y, a.bottom() + 1 - nh - frame_h))
    if w.isVisible():
        w.setGeometry(x, y, nw, nh)
    else:
        w.resize(nw, nh)


def set_scale(s):
    """Change the factor: fonts, widget sizes, plots and windows of all open windows.
    Returns the factor set."""
    s, old = clamp(s), _state["scale"]
    qapp = W.QApplication.instance()
    if qapp is None or abs(s - old) < 1e-9:
        _state["scale"] = s
        return s
    widgets = qapp.allWidgets()
    for w in widgets:
        _record(w, old)
    _state["scale"] = s
    _app_font(qapp, s)
    r = s / old
    for w in widgets:
        _apply(w, s)
        if isinstance(w, (W.QTableView, W.QTreeView)):
            _scale_headers(w, r, s, old)
    for _ in range(4):  # nested layouts: minimum sizes for the new fonts, now
        qapp.processEvents(QtCore.QEventLoop.ExcludeUserInputEvents)
    for w in qapp.topLevelWidgets():
        if w.isWindow():
            _scale_window(w, r)
    return s


def resize_px(w, width, height):
    """Window size laid out for the normal font, at the current one, on the screen."""
    width, height = px(width), px(height)
    scr = w.screen() or W.QApplication.primaryScreen()
    if scr is not None:
        a = scr.availableGeometry()
        width, height = min(width, a.width() - 20), min(height, a.height() - 40)
    w.resize(width, height)
