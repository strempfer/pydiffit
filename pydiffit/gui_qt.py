"""Qt interface of pydiffit (PySide6).  The logic lives in core.py.

Small adapter classes give Qt widgets the few methods the core uses
(get/set for fields, ["values"] for combo boxes, curselection & co. for the
scan list, insert/delete/see for the report).
"""

import os
import sys

# Name the Qt binding for matplotlib and pyqtgraph instead of letting them
# guess it.  matplotlib's guessing tries "import PyQt6", and that import works
# even when only a leftover site-packages/PyQt6/ folder is there (Python treats
# it as an empty namespace package).  pyqtgraph then sees PyQt6 in sys.modules,
# picks it, and fails on PyQt6.QtCore.  pydiffit uses PySide6 only.
os.environ["QT_API"] = "pyside6"
os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"

import matplotlib  # noqa: E402

matplotlib.use("QtAgg")
import numpy as np  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.widgets import SpanSelector  # noqa: E402
from PySide6 import QtCore, QtGui, QtWidgets  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from . import __version__  # noqa: E402
from .common import (  # noqa: E402
    BG_NAMES,
    END,
    IS_MAC,
    LAYOUTS,
    METHODS,
    QUANTITIES,
    fmt,
    peak_of,
    save_settings,
    set_backend,
)
from .core import Core  # noqa: E402
from .dichro import NOT_DICHRO, POL_LABELS, POL_MODES  # noqa: E402
from .results import BatchCore  # noqa: E402
from .models import PEAK_TYPES  # noqa: E402
from . import uiscale  # noqa: E402
from .uiscale import fixed_font, px, resize_px, scale_canvas  # noqa: E402

W = QtWidgets


# ====================================================================== adapters
class LineVar:
    """QLineEdit / QSpinBox as a Tk-like variable."""

    def __init__(self, widget):
        self.w = widget

    def get(self):
        return self.w.text() if isinstance(self.w, W.QLineEdit) else str(self.w.value())

    def set(self, v):
        if isinstance(self.w, W.QLineEdit):
            self.w.setText(str(v))
        else:
            try:
                self.w.setValue(int(float(v)))
            except ValueError:
                pass


class CheckVar:
    """QCheckBox or checkable QAction as a Tk BooleanVar."""

    def __init__(self, widget):
        self.w = widget

    def get(self):
        return self.w.isChecked()

    def set(self, v):
        self.w.setChecked(bool(v))


class ChoiceVar:
    """Group of radio buttons {value: button} as a Tk StringVar."""

    def __init__(self, buttons):
        self.buttons = buttons

    def get(self):
        return next((v for v, b in self.buttons.items() if b.isChecked()), "")

    def set(self, v):
        if v in self.buttons:
            self.buttons[v].setChecked(True)


class Combo:
    """QComboBox with get/set and c["values"] like a ttk.Combobox."""

    def __init__(self, widget):
        self.w = widget

    def get(self):
        return self.w.currentText()

    def set(self, v):
        i = self.w.findText(str(v))
        if i < 0:
            self.w.addItem(str(v))
            i = self.w.count() - 1
        self.w.blockSignals(True)
        self.w.setCurrentIndex(i)
        self.w.blockSignals(False)

    def __getitem__(self, key):
        return [self.w.itemText(i) for i in range(self.w.count())]

    def __setitem__(self, key, values):
        cur = self.w.currentText()
        self.w.blockSignals(True)
        self.w.clear()
        for v in values:
            self.w.addItem(str(v))
            if set(str(v)) == {"-"}:  # separator line: not selectable
                self.w.model().item(self.w.count() - 1).setEnabled(False)
        i = self.w.findText(cur)
        if i >= 0:
            self.w.setCurrentIndex(i)
        self.w.blockSignals(False)


class ListAdapter:
    """QListWidget with the tk.Listbox calls used by the core.  Programmatic
    selection changes do not emit signals (as in Tk)."""

    def __init__(self, widget):
        self.w = widget

    def _idx(self, i):
        return self.w.count() - 1 if i == END else int(i)

    def curselection(self):
        return tuple(sorted(self.w.row(it) for it in self.w.selectedItems()))

    def selection_clear(self, first=0, last=None):
        self.w.blockSignals(True)
        self.w.clearSelection()
        self.w.blockSignals(False)

    def selection_set(self, first, last=None):
        a = self._idx(first)
        b = self._idx(last) if last is not None else a
        self.w.blockSignals(True)
        for i in range(min(a, b), max(a, b) + 1):
            it = self.w.item(i)
            if it is not None:
                it.setSelected(True)
        self.w.blockSignals(False)

    def see(self, i):
        it = self.w.item(self._idx(i))
        if it is not None:
            self.w.scrollToItem(it)

    def activate(self, i):
        self.w.blockSignals(True)
        self.w.setCurrentRow(self._idx(i), QtCore.QItemSelectionModel.NoUpdate)
        self.w.blockSignals(False)

    def delete(self, first, last=None):
        self.w.blockSignals(True)
        self.w.clear()
        self.w.blockSignals(False)

    def insert(self, index, text):
        if index == END or int(index) >= self.w.count():
            self.w.addItem(text)
        else:
            self.w.insertItem(int(index), text)

    def remove(self, i):
        self.w.blockSignals(True)
        self.w.takeItem(self._idx(i))
        self.w.blockSignals(False)

    def set_text(self, i, text):
        it = self.w.item(self._idx(i))
        if it is not None:
            it.setText(text)

    def set_color(self, i, color=None, tip=None):
        """Colour one row's text, or reset it with color=None.

        The text, not the background: a selected row is drawn on a blue
        highlight, which a blue background would disappear into.  Qt keeps this
        with the item, so a re-label when the lazy fill reads the scan does not
        undo it.
        """
        it = self.w.item(self._idx(i))
        if it is None:
            return
        it.setForeground(QtGui.QBrush(QtGui.QColor(color)) if color
                         else W.QApplication.palette().text())
        if tip is not None:
            it.setToolTip(tip)

    def visible_rows(self):
        """Rows shown in the list now (read first while a folder is filled in)."""
        vp = self.w.viewport()
        top, bottom = self.w.indexAt(vp.rect().topLeft()), self.w.indexAt(vp.rect().bottomLeft())
        if not top.isValid():
            return range(0)
        last = bottom.row() if bottom.isValid() else self.w.count() - 1
        return range(top.row(), last + 1)

    def get(self, i):
        it = self.w.item(self._idx(i))
        return it.text() if it else ""

    def size(self):
        return self.w.count()


class TextAdapter:
    """Read-only QPlainTextEdit with the tk.Text calls used by the core."""

    def __init__(self, widget):
        self.w = widget

    def insert(self, index, text):
        cur = self.w.textCursor()
        cur.movePosition(QtGui.QTextCursor.Start if index == "1.0" else QtGui.QTextCursor.End)
        cur.insertText(text)

    def delete(self, first, last=None):
        self.w.clear()

    def see(self, index):
        self.w.moveCursor(QtGui.QTextCursor.End)
        self.w.ensureCursorVisible()

    def get(self, first="1.0", last=END):
        return self.w.toPlainText()


class LabelAdapter:
    def __init__(self, widget):
        self.w = widget

    def configure(self, text=""):
        self.w.setText(text)

    def cget(self, key):
        return self.w.text()


def compact_mac(widget):
    """macOS style puts ~12 px margins and ~10 px spacing around rows of buttons,
    which look loose; tighten them on macOS only (Linux defaults look right)."""
    if not IS_MAC:
        return
    # the mac style reserves extra layout space around buttons, combos and fields
    # (for focus rings / shadows); lay them out by their visible size instead
    for w in widget.findChildren(W.QWidget):
        if isinstance(w, (W.QPushButton, W.QComboBox, W.QLineEdit, W.QSpinBox)):
            w.setAttribute(Qt.WA_LayoutUsesWidgetRect)
        elif isinstance(w, (W.QCheckBox, W.QRadioButton)) and w.text():
            full = w.sizeHint().width()  # measured with the style's margins: keeps the text
            w.setAttribute(Qt.WA_LayoutUsesWidgetRect)
            w.setMinimumWidth(full)
    for lay in widget.findChildren(W.QLayout):
        parent = lay.parentWidget()
        if isinstance(parent, W.QGroupBox) and parent.layout() is lay:
            lay.setContentsMargins(8, 4, 8, 4)
            lay.setSpacing(3)
        elif isinstance(lay, (W.QVBoxLayout, W.QGridLayout)):
            lay.setSpacing(3)


def bold(button):
    f = button.font()
    f.setBold(True)
    button.setFont(f)
    return button


def hbox(*widgets, stretch=True):
    w = W.QWidget()
    lay = W.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    for x in widgets:
        if isinstance(x, str):
            x = W.QLabel(x)
        lay.addWidget(x)
    if stretch:
        lay.addStretch(1)
    return w


def button(text, slot, is_bold=False, tip=None):
    b = W.QPushButton(text)
    b.clicked.connect(lambda checked=False: slot())
    if is_bold:
        bold(b)
    if tip:
        b.setToolTip(tip)
    return b


def line(text="", width=None, on_return=None):
    e = W.QLineEdit(str(text))
    if width:
        e.setMaximumWidth(px(width))
    if on_return:
        e.returnPressed.connect(on_return)
    return e


# ====================================================================== dialogs
class FormDialogQt(W.QDialog):
    def __init__(self, parent, title, fields, note=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = W.QVBoxLayout(self)
        form = W.QFormLayout()
        self.widgets = []
        for lab, default in fields:
            if isinstance(default, tuple):
                w = W.QComboBox()
                w.addItems([str(v) for v in default[1]])
                w.setCurrentText(str(default[0]))
                # long lists (e.g. all scans): a scrolling popup of ~80 % of the screen
                # height instead of the native one over the whole screen and menu bar
                w.setStyleSheet("QComboBox { combobox-popup: 0; }")
                scr = self.screen().availableGeometry().height() if self.screen() else 800
                w.setMaxVisibleItems(max(5, int(0.8 * scr / (w.fontMetrics().height() + 6))))
            else:
                w = W.QLineEdit(str(default))
                w.setMinimumWidth(px(320))
            form.addRow(lab, w)
            self.widgets.append(w)
        lay.addLayout(form)
        if note:
            n = W.QLabel(note)
            n.setWordWrap(True)
            n.setStyleSheet("color: gray;")
            n.setMaximumWidth(px(620))
            lay.addWidget(n)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self):
        return [w.currentText() if isinstance(w, W.QComboBox) else w.text()
                for w in self.widgets]


def short_db_error(exc, width=160):
    """The gist of a database error for one line: pymongo's messages run on
    with timeouts and the whole topology description."""
    text = str(exc).splitlines()[0]
    text = text.replace("The database could not be read: ", "cannot read the database: ")
    for cut in (" (configured timeouts", ", Timeout:", " Topology Description"):
        text = text.split(cut)[0]
    return text if len(text) <= width else text[:width - 3] + "..."


class ExperimentDialogQt(W.QDialog):
    """File > Open experiment from database: the experiment folders with runs in a
    time span, newest first, with a filter; Open takes the folder's files when this
    computer sees them, else the runs from the database."""

    COLS = ("experiment", "folder", "runs", "scans", "last run", "samples")

    def __init__(self, app):
        super().__init__(app)
        from .database import SPANS, catalog_names

        self.app = app
        self.rows = []
        self.setWindowTitle("Open experiment from database")
        lay = W.QVBoxLayout(self)
        self.span = W.QComboBox()
        self.span.addItems([s[0] for s in SPANS])
        self.span.setCurrentText(app.settings.get("database_span", SPANS[0][0]))
        self.spans = dict(SPANS)
        self.filter = W.QLineEdit()
        self.filter.setPlaceholderText("filter: experiment, folder or sample")
        self.filter.setClearButtonEnabled(True)
        self.catalog = W.QComboBox()
        self.catalog.addItems(catalog_names())
        self.catalog.setCurrentText(app.db_catalog() or "")
        self.catalog.setToolTip("the databroker catalogues of this computer "
                                "(~/.local/share/intake/*.yml)")
        lay.addWidget(hbox(W.QLabel("catalogue"), self.catalog, W.QLabel("  runs of the"),
                           self.span, W.QLabel("  "), self.filter, stretch=False))
        t = self.table = W.QTreeWidget()
        t.setHeaderLabels(list(self.COLS))
        t.setRootIsDecorated(False)
        t.setAlternatingRowColors(True)
        t.setSortingEnabled(False)
        t.setMinimumSize(px(860), px(420))
        t.itemDoubleClicked.connect(lambda *_: self.accept())
        lay.addWidget(t)
        self.where = W.QComboBox()
        self.where.addItems(["database", "folder if reachable, else database"])
        self.where.setCurrentIndex(int(app.settings.get("database_open_from") == "folder"))
        self.where.setToolTip("the database gives the whole list at once, with its colours; "
                              "a folder's files are read one by one in the background.  "
                              "The data are the same, and where the files are reachable "
                              "the PAD and Vortex windows open them either way.  "
                              "The folder's files also give the detector images (PAD, "
                              "Vortex); the database has every counter, detector "
                              "statistic and motor of each point, and the baseline")
        self.note = W.QLabel()
        self.note.setStyleSheet("color: gray;")
        self.note.setWordWrap(True)  # a row of its own: long messages wrap, not widen
        self.note.setMinimumWidth(1)
        bb = W.QDialogButtonBox(W.QDialogButtonBox.Open | W.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(self.note)
        lay.addWidget(hbox(W.QLabel("open from"), self.where, stretch=True))
        lay.addWidget(bb)
        self.span.currentTextChanged.connect(lambda _t: self.fill())
        self.catalog.currentTextChanged.connect(lambda _t: self.fill())
        self.filter.textChanged.connect(lambda _t: self.show_rows())
        QtCore.QTimer.singleShot(0, self.fill)

    def fill(self):
        self.app.set_busy(True)
        try:
            self.note.setText("")
            self.note.setToolTip("")
            self.note.setStyleSheet("color: gray;")
            self.rows = self.app.database_experiments(self.spans[self.span.currentText()],
                                                      self.catalog.currentText() or None)
        except RuntimeError as exc:
            self.rows = []
            self.note.setText(short_db_error(exc))
            self.note.setToolTip(str(exc))  # the whole message
            self.note.setStyleSheet("color: firebrick;")
        finally:
            self.app.set_busy(False)
        self.show_rows()

    def show_rows(self):
        import time as _time

        words = self.filter.text().lower().split()
        t = self.table
        t.clear()
        shown = 0
        for r in self.rows:
            hay = " ".join([r["name"] or "", r["path"] or ""] + r["samples"]).lower()
            if not all(w in hay for w in words):
                continue
            last = _time.strftime("%Y-%m-%d %H:%M", _time.localtime(r["last"])) \
                if r["last"] else ""
            scans = f"{r['scan_lo']}–{r['scan_hi']}" if r["scan_lo"] is not None else ""
            samples = ", ".join(r["samples"][:4]) + (" ..." if len(r["samples"]) > 4 else "")
            path = r["path"] or ""
            day = path.startswith("day:")
            it = W.QTreeWidgetItem(["(no experiment)" if day else r["name"] or "",
                                    path[4:] if day else os.path.basename(path.rstrip("/")),
                                    str(r["runs"]), scans, last, samples])
            it.setToolTip(1, "runs of that day that record no experiment" if day else path)
            it.setData(0, Qt.UserRole, (path, r["name"]))
            if day:
                it.setForeground(0, QtGui.QBrush(QtGui.QColor("gray")))
            elif not os.path.isdir(path):
                it.setForeground(1, QtGui.QBrush(QtGui.QColor("gray")))
            t.addTopLevelItem(it)
            shown += 1
        for k in range(len(self.COLS) - 1):
            t.resizeColumnToContents(k)
        if t.topLevelItemCount():
            t.setCurrentItem(t.topLevelItem(0))
        if self.rows:
            self.note.setText(f"{shown} of {len(self.rows)} experiment folders"
                              "  (grey: folder not reachable here)")

    def choice(self):
        it = self.table.currentItem()
        if it is None:
            return None
        path, name = it.data(0, Qt.UserRole)
        folder = self.where.currentIndex() == 1
        self.app.settings["database_span"] = self.span.currentText()
        self.app.settings["database_open_from"] = "folder" if folder else "database"
        return path, name, None, self.catalog.currentText() or None  # as just chosen


class TextWindowQt(W.QWidget):
    """Read-only listing with Copy and Save buttons."""

    def __init__(self, parent, title, text):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle(title)
        resize_px(self, 1000, 650)
        self.text = text
        lay = W.QVBoxLayout(self)
        lay.addWidget(hbox(button("Copy", self.copy), button("Save...", self.save)))
        t = W.QPlainTextEdit()
        t.setReadOnly(True)
        t.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        t.setFont(fixed_font())
        t.setPlainText(text)
        lay.addWidget(t)
        self.show()

    def copy(self):
        W.QApplication.clipboard().setText(self.text)

    def save(self):
        p, _ = W.QFileDialog.getSaveFileName(self, "Save listing", "", "Text (*.txt);;All (*)")
        if p:
            with open(p, "w") as f:
                f.write(self.text + "\n")


class HelpWindowQt(W.QWidget):
    """help.html in a QTextBrowser, with contents and search.  A browser opened on a
    file:// URL drops the #section on macOS; here the menu entries jump reliably."""

    STYLE = ("h1, h2 { color: #8a2b2b; } h2 { margin-top: 18px; } "
             "code, kbd { background-color: rgba(128, 128, 128, 0.18); } "
             "th, td { padding: 3px 6px; } p.sub { color: gray; }")

    def __init__(self, parent, page):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("pydiffit Help")
        resize_px(self, 1100, 750)
        self.page = page
        self.search = W.QLineEdit(placeholderText="Search (Return: next)")
        self.search.returnPressed.connect(self.find_next)
        top = hbox(self.search, button("Find next", self.find_next),
                   button("Open in browser", self.open_browser))
        self.toc = W.QTreeWidget()
        self.toc.setHeaderHidden(True)
        self.toc.itemClicked.connect(lambda it, _c: self.goto(it.data(0, Qt.UserRole)))
        self.browser = W.QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setSearchPaths([os.path.dirname(page)])
        self.browser.document().setDefaultStyleSheet(self.STYLE)
        split = W.QSplitter()
        split.addWidget(self.toc)
        split.addWidget(self.browser)
        split.setSizes([px(250), px(850)])
        lay = W.QVBoxLayout(self)
        lay.addWidget(top)
        lay.addWidget(split, 1)
        self.load()

    def load(self):
        import re

        with open(self.page, encoding="utf-8") as f:
            html = f.read()
        html = re.sub(r"<nav\b.*?</nav>", "", html, flags=re.S)  # the tree replaces it
        html = re.sub(r"<style\b.*?</style>", "", html, flags=re.S)  # grid layout: not for Qt
        # Qt rich text jumps to <a name>, not to id attributes
        html = html.replace("<table", '<table border="1" cellspacing="0" cellpadding="3"')
        html = re.sub(r'(<(\w+)[^>]*\bid="([^"]+)"[^>]*>)', r'<a name="\3"></a>\1', html)
        self.browser.setHtml(html)
        self.toc.clear()
        h2 = None
        for level, anchor, title in re.findall(r'<h([23])[^>]*\bid="([^"]+)"[^>]*>(.*?)</h\1>',
                                               html, flags=re.S):
            title = re.sub(r"<[^>]+>", "", title).strip()
            it = W.QTreeWidgetItem([title])
            it.setData(0, Qt.UserRole, anchor)
            if level == "3" and h2 is not None:
                h2.addChild(it)
            else:
                self.toc.addTopLevelItem(it)
                h2 = it

    def goto(self, anchor):
        if anchor:
            self.browser.scrollToAnchor(anchor)

    def show_anchor(self, anchor=""):
        self.show()
        self.raise_()
        self.activateWindow()
        if anchor:  # after the layout, or the position is not known yet
            QtCore.QTimer.singleShot(0, lambda: self.goto(anchor))
        else:
            QtCore.QTimer.singleShot(0, lambda: self.browser.verticalScrollBar().setValue(0))

    def find_next(self):
        text = self.search.text()
        if text and not self.browser.find(text):
            self.browser.moveCursor(QtGui.QTextCursor.Start)  # wrap around
            self.browser.find(text)

    def open_browser(self):
        import pathlib
        import webbrowser

        webbrowser.open(pathlib.Path(self.page).resolve().as_uri())


def _filters(filetypes):
    """Tk filetypes [("HDF5", "*.h5 *.nxs"), ...] -> Qt filter string."""
    if not filetypes:
        return "All files (*)"
    parts = []
    for name, pat in filetypes:
        pat = "*" if pat in ("*", "") else pat
        parts.append(f"{name} ({pat})")
    return ";;".join(parts)


class QtBackend:
    """Message boxes, file dialogs, forms and windows for core.set_backend."""

    def __init__(self, main):
        self.main = main

    def _parent(self, kw):
        p = kw.get("parent")
        return p if isinstance(p, W.QWidget) else self.main

    def showerror(self, title, msg, **kw):
        W.QMessageBox.critical(self._parent(kw), title, str(msg))

    def showinfo(self, title, msg, **kw):
        W.QMessageBox.information(self._parent(kw), title, str(msg))

    def askyesno(self, title, msg, **kw):
        return W.QMessageBox.question(self._parent(kw), title, str(msg)) == W.QMessageBox.Yes

    def askopenfilename(self, title="Open", initialdir="", filetypes=None, **kw):
        p, _ = W.QFileDialog.getOpenFileName(self._parent(kw), title, initialdir or "",
                                             _filters(filetypes))
        return p

    def asksaveasfilename(self, title="Save", defaultextension="", filetypes=None,
                          confirmoverwrite=True, initialdir="", **kw):
        if not filetypes and defaultextension:
            filetypes = [(defaultextension.lstrip(".").upper(), f"*{defaultextension}"),
                         ("All files", "*")]
        opts = W.QFileDialog.Option(0)
        if not confirmoverwrite:
            opts |= W.QFileDialog.DontConfirmOverwrite
        start = os.path.join(initialdir or "", kw.get("initialfile") or "")
        p, _ = W.QFileDialog.getSaveFileName(self._parent(kw), title, start,
                                             _filters(filetypes), options=opts)
        if p and defaultextension and not os.path.splitext(p)[1]:
            p += defaultextension
        return p

    def askdirectory(self, title="Open folder", initialdir="", **kw):
        return W.QFileDialog.getExistingDirectory(self._parent(kw), title, initialdir or "")

    def askstring(self, title, prompt, initialvalue="", parent=None):
        text, ok = W.QInputDialog.getText(parent if isinstance(parent, W.QWidget) else self.main,
                                          title, prompt, W.QLineEdit.Normal, initialvalue or "")
        return text if ok else None

    def form(self, master, title, fields, note=""):
        d = FormDialogQt(master if isinstance(master, W.QWidget) else self.main, title,
                         fields, note)
        return d.values() if d.exec() == W.QDialog.Accepted else None

    def text_window(self, master, title, text):
        w = TextWindowQt(self.main, title, text)
        self.main._windows.append(w)
        return w

    def batch_window(self, master, rows, peaks=None, **kw):
        w = BatchWindowQt(self.main, rows, peaks, **kw)
        self.main._windows.append(w)
        return w

    def image_window(self, master, scan, path):
        from .gui_images import PYQTGRAPH_HINT, ImageWindowQt

        try:
            w = ImageWindowQt(self.main, scan, path)
        except ImportError as exc:  # pyqtgraph is an optional dependency
            raise RuntimeError(f"{PYQTGRAPH_HINT}\n\n({exc})") from exc
        self.main._windows.append(w)
        return w

    def spectra_window(self, master, scan, path):
        from .gui_images import PYQTGRAPH_HINT
        from .gui_spectra import SpectraWindowQt

        try:
            w = SpectraWindowQt(self.main, scan, path)
        except ImportError as exc:  # pyqtgraph is an optional dependency
            raise RuntimeError(f"{PYQTGRAPH_HINT}\n\n({exc})") from exc
        self.main._windows.append(w)
        return w


class HistoryLine(W.QLineEdit):
    """Line edit whose Up/Down keys step through earlier entries."""

    def __init__(self, history):
        super().__init__()
        self.set_history(history)

    def set_history(self, history):
        self.history, self.pos = list(history), -1

    def keyPressEvent(self, ev):  # noqa: N802
        if ev.key() in (Qt.Key_Up, Qt.Key_Down) and self.history:
            step = 1 if ev.key() == Qt.Key_Up else -1
            self.pos = max(-1, min(len(self.history) - 1, self.pos + step))
            self.setText(self.history[self.pos] if self.pos >= 0 else "")
            return
        super().keyPressEvent(ev)


# ====================================================================== main window
class App(Core, W.QMainWindow):
    def __init__(self, path=None):
        W.QMainWindow.__init__(self)
        self.init_state()
        uiscale.init_scale(self.settings.get("font_scale", 1.0))  # before any widget
        self._windows = []
        set_backend(QtBackend(self))
        self.setWindowTitle(f"pydiffit {__version__}")
        scr = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(px(1800), scr.width() - 40), min(px(950), scr.height() - 60))
        self._building = True
        self._build_menu()
        self._build()
        self._build_ask()
        self._building = False
        self.refresh_tree()
        QtCore.QTimer.singleShot(0, self.set_default_panes)
        if path:
            QtCore.QTimer.singleShot(50, lambda: self.open_path(path))

    # ---------------------------------------------------------------- menus
    def _action(self, menu, text, slot, shortcut=None, checkable=False, checked=False):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        if checkable:
            a.setCheckable(True)
            a.setChecked(checked)
            a.toggled.connect(lambda _c: slot())
        else:
            a.triggered.connect(lambda _c=False: slot())
        menu.addAction(a)
        return a

    def _build_menu(self):
        mb = self.menuBar()
        m = mb.addMenu("&File")
        self._action(m, "Open file... (SPEC, ASCII, HDF5, FIO, MDA)", self.ask_open,
                     QtGui.QKeySequence.Open)
        self._action(m, "Open folder of scans (HDF5, FIO, MDA)...", self.ask_open_folder)
        self._action(m, "Open experiment from database...", self.ask_open_database, "Ctrl+D")
        self.recent_menu = m.addMenu("Open recent")
        self._action(m, "Reload (also finds new scans)", self.reload, "Ctrl+R")
        self._action(m, "HDF5 tree...", self.inspect_hdf5)
        self._action(m, "PAD images (ROI)...", self.open_images, "Ctrl+I")
        self._action(m, "Fluorescence spectra (ROI)...", self.open_spectra, "Ctrl+E")
        m.addSeparator()
        self._action(m, "Open session...", self.open_session)
        self._action(m, "Save session...", self.save_session, "Ctrl+S")
        m.addSeparator()
        self._action(m, "Load parameters...", self.load_params)
        self._action(m, "Save parameters...", self.save_params)
        m.addSeparator()
        self._action(m, "Write data + fit...", self.export_curve)
        self._action(m, "Append report to file...", self.save_report)
        m.addSeparator()
        self._action(m, "Quit", self.close, QtGui.QKeySequence.Quit)

        m = mb.addMenu("&Data")
        self._action(m, "Transform / combine data...", self.data_dialog)
        self._action(m, "Average marked scans", self.average_marked)
        self._action(m, "Exclude region (drag on plot)", lambda: self.start_span("exclude"))
        self._action(m, "Remove points (click on plot)", self.start_remove)
        self._action(m, "Clear exclusions and removed points", self.clear_exclusions)

        m = mb.addMenu("&Model")
        self._action(m, "User function...", self.uf_dialog)
        self._action(m, "Bose / form factor corrections...", self.corr_dialog)
        self._action(m, "XRR settings...", self.xrr_dialog)
        self._action(m, "Absorption from fluorescence...", self.absorption_dialog)
        self._action(m, "Reorder peaks...", self.reorder_dialog)
        self._action(m, "Clear model (all peaks and values)", self.clear_model_button)
        self._action(m, "Cancel all constraints", self.cancel_constraints)

        m = mb.addMenu("F&it")
        self._action(m, "Fit", self.do_fit, "Ctrl+F")
        self._action(m, "Undo", self.undo, QtGui.QKeySequence.Undo)
        self._action(m, "Batch run on selected scans: fit or summation", self.batch_fit)
        self._action(m, "Batch results window", self.show_results_window)
        self._action(m, "Load batch results...", self.load_batch_results)
        self._action(m, "Summation integral...", self.summation_dialog)
        self._action(m, "Stokes fit (η′ scan of the polarization analyzer)",
                     self.stokes_fit_shown)
        self._action(m, "Save procedure (model + batch settings)...", self.save_procedure)
        self._action(m, "Load procedure (settings into the window)...", self.load_procedure)
        self._action(m, "Run procedure on scans...", self.run_procedure)
        self._action(m, "Long listing with data...", self.long_listing)
        m.addSeparator()
        self._action(m, "Ask Claude (requests in plain language)", self.toggle_ask, "Ctrl+K")

        m = mb.addMenu("&Plot")
        self.var_logy = CheckVar(self._action(m, "log y", lambda: self.redraw(rescale_y=True),
                                             checkable=True))
        self.var_logx = CheckVar(self._action(m, "log x", self.redraw, checkable=True))
        self.var_deriv = CheckVar(self._action(m, "Derivative (beam profile of knife edges)",
                                               lambda: self.redraw(rescale_y=True),
                                               checkable=True))
        self.var_peaks = CheckVar(self._action(m, "Show individual peaks", self.redraw,
                                               checkable=True, checked=True))
        self.var_resid = CheckVar(self._action(m, "Show residuals", self.redraw,
                                               checkable=True, checked=True))
        self._action(m, "Labels and title...", self.labels_dialog)
        self._action(m, "Autoscale", lambda: self.redraw(autoscale=True))

        m = mb.addMenu("&View")  # in every window of pydiffit (application shortcuts)
        for text, slot, keys in (("Larger font", lambda: self.font_step(1),
                                  [QtGui.QKeySequence.ZoomIn, "Ctrl+=", "Ctrl++",
                                   "Ctrl+Shift++"]),
                                 ("Smaller font", lambda: self.font_step(-1),
                                  [QtGui.QKeySequence.ZoomOut, "Ctrl+-"]),
                                 ("Normal font size", lambda: self.font_step(0), ["Ctrl+0"])):
            a = self._action(m, text, slot)
            seqs = []
            for k in keys:
                q = QtGui.QKeySequence(k)
                if not q.isEmpty() and q not in seqs:
                    seqs.append(q)
            a.setShortcuts(seqs)
            a.setShortcutContext(Qt.ApplicationShortcut)

        m = mb.addMenu("&Help")
        self._action(m, "pydiffit Help", lambda: self.open_help())
        for label, anchor in (("Installation", "install"), ("Quick start", "quick"),
                              ("Peak types", "model"),
                              ("PAD images (ROI)", "images"),
                              ("Batch fitting", "batch"),
                              ("Ask Claude", "ask"),
                              ("diffit commands in pydiffit", "commands")):
            self._action(m, f"    {label}", lambda a=anchor: self.open_help(a))
        m.addSeparator()
        self._action(m, "About pydiffit and history...", self.show_about)
        self.update_recent_menu()

    def update_recent_menu(self):
        m = self.recent_menu
        m.clear()
        for entry in self.settings.get("recent", []):
            if not (isinstance(entry, (list, tuple)) and len(entry) >= 2
                    and entry[0] in self.RECENT_KINDS):
                continue  # another version's kind: left out
            kind, path, *extra = entry
            label = (f"{os.path.basename(path)}/   ({os.path.dirname(path)})" if kind == "folder"
                     else f"{os.path.basename(path)}   ({os.path.dirname(path)})")
            if kind == "session":
                label = "session: " + label
            elif kind == "database":
                label = "database: " + label
            if kind == "database" and path.startswith("day:"):
                label = f"database: runs of {path[4:]}"
            if kind == "database" and extra and extra[0]:
                label += f"  [{extra[0]}]"
            self._action(m, label, lambda k=kind, p=path, e=extra: self.open_recent(k, p, *e))
        if not self.recent_entries():
            a = m.addAction("(empty)")
            a.setEnabled(False)

    def open_help(self, anchor=""):
        if getattr(self, "_help_win", None) is None:
            self._help_win = HelpWindowQt(self, os.path.join(os.path.dirname(__file__), "help.html"))
        self._help_win.show_anchor(anchor)

    def show_about(self):
        rows = "".join(f"<tr><td valign='top'><b>{w}</b>&nbsp;&nbsp;</td><td>{t}</td></tr>"
                       for w, t in self.HISTORY)
        html = (f"<h2>pydiffit {__version__}</h2><p>Peak fitting and display of diffraction "
                "scans.<br>Python port of DIFFIT by Thomas Brückel and Mary Vrtis,<br>by Jörg "
                f"Strempfer, Argonne National Laboratory,<br>developed with Claude Code "
                "(Anthropic).</p><h3>History</h3><table>{rows}"
                "</table><p style='color:gray'>DIFFIT's peak definitions, background "
                "convention, resolution convolution and corrections are kept, so results "
                "compare with the Fortran program.</p><p>Copyright &copy; 2026, Jörg "
                "Strempfer. Licensed under <a href='https://creativecommons.org/licenses/"
                "by/4.0/'>CC BY 4.0</a>.</p>")
        box = W.QMessageBox(self)
        box.setWindowTitle("About pydiffit")
        box.setTextFormat(Qt.RichText)
        box.setText(html)
        box.exec()

    # ---------------------------------------------------------------- layout
    def _build(self):
        split = W.QSplitter(Qt.Horizontal)
        self.setCentralWidget(split)
        self.splitter = split

        # ---- left: data selection
        left = W.QWidget()
        L = W.QVBoxLayout(left)
        L.setContentsMargins(6, 6, 6, 6)
        L.addWidget(hbox(button("Open file...", self.ask_open),
                         button("Open folder...", self.ask_open_folder),
                         button("Database...", self.ask_open_database,
                                tip="experiments of the beamline's Bluesky database: their "
                                    "folders, or their runs from the database where the "
                                    "folders are out of reach"),
                         button("Reload", self.reload)))
        fol = W.QCheckBox("Follow new scans")
        fol.setToolTip("check the file, folder or database every 3 s and show each new "
                       "scan; the scan shown is updated every second (a run still going "
                       "point by point, a file when it changed on disk)")
        fit = W.QCheckBox("fit + add to results")
        fit.setToolTip("fit each new scan and add it to the batch results; with 'auto "
                       "estimate' (fit panel) it is estimated first, else fitted from the "
                       "current model")
        self.var_follow, self.var_follow_fit = CheckVar(fol), CheckVar(fit)
        self._follow_timer = QtCore.QTimer(self)
        self._follow_timer.setInterval(1000)  # the scan shown: every second; new scans: 3 s
        self._follow_timer.timeout.connect(self.follow_heartbeat)
        fol.toggled.connect(lambda on: (self._follow_timer.start() if on
                                        else self._follow_timer.stop(), self.follow_changed(on)))
        L.addWidget(hbox(fol, fit))
        # no file/folder label here: the path is shown at the bottom right, and
        # the room goes to the scan list
        L.addWidget(W.QLabel("Scans (multi-select for batch):"))
        lw = W.QListWidget()
        lw.setSelectionMode(W.QAbstractItemView.ExtendedSelection)
        lw.setUniformItemSizes(True)  # cheap layout for folders with thousands of scans
        lw.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        lw.itemSelectionChanged.connect(lambda: self.scan_list_changed())
        self.lst = ListAdapter(lw)
        L.addWidget(lw, 1)  # Up/Down in the list step through the scans
        rsel = W.QComboBox()  # editable, with the recent selections in the drop-down
        rsel.setEditable(True)
        rsel.setInsertPolicy(W.QComboBox.NoInsert)
        rsel.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        rsel.setMinimumContentsLength(12)  # long recent selections must not widen the panel
        rsel.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        rsel.lineEdit().setPlaceholderText("start1,end1,step1,start2,end2,step2,...")
        rsel.lineEdit().returnPressed.connect(self.select_range)
        rsel.activated.connect(lambda _: self.select_range())
        rsel.setToolTip("scan numbers: start,end,step for each range, several ranges in a row; "
                        "the drop-down lists recent selections")
        self.cb_rsel = rsel
        self.var_rsel = LineVar(rsel.lineEdit())
        self.show_select_history()
        L.addWidget(hbox("select", rsel, button("Select", self.select_range), stretch=False))
        shm = W.QCheckBox("show marked scans")
        shm.setChecked(True)
        shm.setToolTip("draw the other marked scans behind the shown data "
                       "(off: only the shown data / average)")
        shm.toggled.connect(lambda on: self.redraw(rescale_y=True))
        self.var_show_marked = CheckVar(shm)
        self.btn_avg = button("Average marked", self.average_marked,
                              tip="show and fit the average of the marked scans; with "
                                  "fewer than two marked: back to single scans")
        L.addWidget(hbox(self.btn_avg, shm, stretch=False))
        grid = W.QGridLayout()
        self.cb = {}
        for i, (key, lab) in enumerate([("x", "X"), ("y", "Y"), ("mon", "Monitor"),
                                         ("err", "Error")]):
            c = W.QComboBox()
            c.setMinimumContentsLength(18)
            c.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            c.activated.connect(lambda _i, k=key: self.column_chosen(k))
            grid.addWidget(W.QLabel(lab), i, 0)
            grid.addWidget(c, i, 1)
            self.cb[key] = Combo(c)
        pol = W.QComboBox()
        pol.addItems(list(POL_MODES))
        pol.setMinimumContentsLength(18)
        pol.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        pol.setToolTip("dichro scans (both helicities at every point, e.g. + - - +): how "
                       "the rows of a point are combined, each divided by its monitor "
                       "first.\nP, M: the mean of the + and the - rows (+ where the phase "
                       "retarder's positioner is high, as Bluesky's dichro_xmcd).\n'off "
                       "(all rows)': every row as it is, as before.\nGreyed 'none' "
                       "while a scan that is not dichro is shown; the choice is kept.")
        pol.activated.connect(lambda _i: self.pol_changed())
        grid.addWidget(W.QLabel("Polarization"), 4, 0)
        grid.addWidget(pol, 4, 1)
        self.cb_pol = Combo(pol)
        self.show_pol_state(False)
        for r, (lab, attr, val) in enumerate([("Mon. norm", "var_norm", "1"),
                                              ("Weight A", "var_wa", "1"),
                                              ("Weight B", "var_wb", "0")], start=5):
            e = line(val, width=90, on_return=lambda: self.load_xy())
            grid.addWidget(W.QLabel(lab), r, 0)
            grid.addWidget(e, r, 1, alignment=Qt.AlignLeft)
            setattr(self, attr, LineVar(e))
        gw = W.QWidget()
        gw.setLayout(grid)
        L.addWidget(gw)
        note = W.QLabel("weights A/(sigma^2+B); diffit used A=1, B=10")
        note.setStyleSheet("color: gray;")
        L.addWidget(note)

        # detector ROI: two short rows, because the left panel is only as narrow
        # as its widest child (set_default_panes) and the scan list shares it
        roi = W.QCheckBox("use PAD ROI")
        roi.setToolTip("Y from the PAD frames (Eiger, Lambda): sum the ROI below over the "
                       "frames of every scan shown, as eiger_roi or lamb_roi.\nScans with frames "
                       "are blue (or red) in the list; File > PAD images (Ctrl+I) places "
                       "the ROI.")
        roi.toggled.connect(lambda on: self.roi_ticked("pad", on))
        self.var_use_roi = CheckVar(roi)
        L.addWidget(hbox(roi, button(
            "reset ROI", self.reset_roi,
            tip="back to the ROI the shown scan's PAD file gives: a rectangle saved "
                "in it, else 20 x 20 on the recorded beam centre")))
        es = [line(v, width=48, on_return=self.roi_changed) for v in ("0", "0", "20", "20")]
        self.var_roi_cx, self.var_roi_cy, self.var_roi_w, self.var_roi_h = \
            (LineVar(e) for e in es)
        for e, tip in zip(es, ("ROI centre, PAD x in pixels", "ROI centre, PAD y",
                               "ROI width in x", "ROI width in y")):
            e.setToolTip(tip + " (Enter applies)")
        L.addWidget(hbox("centre", es[0], es[1], "width", es[2], es[3]))

        # Vortex ROI: an energy band and the elements summed; one ROI makes Y
        vx = W.QCheckBox("use Vortex ROI")
        vx.setToolTip("Y from the fluorescence spectra (Vortex): sum the energy band below over "
                      "the chosen elements of every scan shown, dead-time corrected, as "
                      "vortex_roi.\nScans with spectra are green (or red) in the list; File > "
                      "Fluorescence spectra (Ctrl+E) places the band.")
        vx.toggled.connect(lambda on: self.roi_ticked("vortex", on))
        self.var_use_vortex = CheckVar(vx)
        el = line("all", width=58, on_return=self.vortex_changed)
        el.setToolTip("elements summed: all, or e.g. 1,2,4 or 1-4 (Enter applies)")
        self.var_vortex_el = LineVar(el)
        L.addWidget(hbox(vx, "el.", el))
        lo, hi = line("0", width=58, on_return=self.vortex_changed), \
            line("0", width=58, on_return=self.vortex_changed)
        lo.setToolTip("energy band, low end in keV (Enter applies)")
        hi.setToolTip("energy band, high end in keV (Enter applies)")
        self.var_vortex_lo, self.var_vortex_hi = LineVar(lo), LineVar(hi)
        L.addWidget(hbox("band", lo, hi, "keV"))

        ops = W.QLabel("")
        ops.setWordWrap(True)
        ops.setStyleSheet("color: firebrick;")
        self.lbl_ops = LabelAdapter(ops)
        L.addWidget(ops)
        split.addWidget(left)

        # ---- center: plot
        center = W.QWidget()
        C = W.QVBoxLayout(center)
        C.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(7, 6), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[4, 1], hspace=0.05)
        self.ax = self.fig.add_subplot(gs[0])
        self.axr = self.fig.add_subplot(gs[1], sharex=self.ax)
        self.canvas = FigureCanvasQTAgg(self.fig)
        scale_canvas(self.canvas)  # plot text follows the font size (View menu)
        self.toolbar = NavigationToolbar2QT(self.canvas, center)
        C.addWidget(self.toolbar)
        # plot style: a preset (Fit, Compare) of the ticks beside it
        style = W.QComboBox()
        style.addItems(list(self.PLOT_PRESETS) + ["Custom"])
        style.setToolTip("Fit: the shown scan as points with error bars, the other selected "
                         "scans as faint lines behind.\nCompare: every scan as connected "
                         "points, each in its own colour and named in the legend.\n"
                         "The ticks change one thing at a time (then 'Custom').")
        self.cb_plot_style = Combo(style)
        prow = [W.QLabel("Style:"), style]
        for attr, text, tip in (
                ("var_connect", "connect", "join the points with lines (the shown scan, and "
                                           "the other scans when drawn as points)"),
                ("var_errbars", "error bars", "error bars on the shown scan"),
                ("var_others_points", "other scans as points",
                 "the other selected scans as open circles in colours of their own "
                 "(off: faint lines behind)"),
                ("var_scan_names", "scan names", "name each of the other selected scans in "
                                                 "the legend (off: 'N other selected')")):
            box = W.QCheckBox(text)
            box.setToolTip(tip)
            setattr(self, attr, CheckVar(box))
            prow.append(box)
        self.apply_plot_style(self.settings.get("plot_style"))
        style.activated.connect(lambda _i: self.plot_style_chosen(style.currentText()))
        for attr in self.PLOT_TICKS:
            getattr(self, attr).w.toggled.connect(lambda _on: self.plot_tick_changed())
        C.addWidget(hbox(*prow, stretch=True))
        C.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.span = SpanSelector(self.ax, self.on_span, "horizontal", useblit=True,
                                 props=dict(alpha=0.2, facecolor="tab:green"))
        self.span.set_active(False)
        split.addWidget(center)

        # ---- right: model and fit
        right = W.QWidget()
        R = W.QVBoxLayout(right)
        R.setContentsMargins(6, 6, 6, 6)

        g = W.QGroupBox("Background and resolution")
        bgc = W.QComboBox()
        bgc.addItems(BG_NAMES)
        bgc.setCurrentText("linear")
        bgc.activated.connect(lambda _i: self.change_bg())
        self.cb_bg = Combo(bgc)
        hw = line("0", width=90, on_return=self.change_hw)
        self.var_hw = LineVar(hw)
        gl = W.QHBoxLayout(g)
        gl.addWidget(W.QLabel("Background"))
        gl.addWidget(bgc)
        gl.addSpacing(px(16))
        gl.addWidget(W.QLabel("Resolution HWHM"))
        gl.addWidget(hw)
        gl.addStretch(1)
        R.addWidget(g)

        g = W.QGroupBox("Peaks (TC: double-click a peak to change its type)")
        P = W.QVBoxLayout(g)
        pt = W.QTreeWidget()
        pt.setColumnCount(3)
        pt.setHeaderLabels(["#", "type", "shape"])
        pt.setRootIsDecorated(False)
        pt.setColumnWidth(0, px(40))
        pt.setColumnWidth(1, px(80))
        rowh = pt.fontMetrics().height() + 6
        pt.setMinimumHeight(rowh * 3 + 4)  # small screens: header + 2 peaks
        pt.setMaximumHeight(rowh * 5 + 4)  # normally header + 4 peaks, scrolls beyond
        pt.itemDoubleClicked.connect(self.on_ptree_double)
        self.ptree = pt
        P.addWidget(pt)
        tc = W.QComboBox()
        tc.addItems(list(PEAK_TYPES))
        tc.setCurrentText("gauss")
        tc.currentTextChanged.connect(
            lambda t: tc.setToolTip(PEAK_TYPES.get(t, ("",))[0]))
        self.cb_type = Combo(tc)
        link = W.QCheckBox("component shares center")
        link.setChecked(True)
        self.var_link = CheckVar(link)
        P.addWidget(hbox("type", tc, button("Add (click plot)", self.start_add_peak),
                         button("Add component", self.add_component),
                         button("Set type", self.set_type_selected), link))
        P.addWidget(hbox(button("Remove", self.remove_peak),
                         button("Clear model", self.clear_model_button),
                         button("Up", lambda: self.move_peak(-1)),
                         button("Down", lambda: self.move_peak(1)),
                         button("Duplicate", self.duplicate_peak)))
        ns = W.QSpinBox()
        ns.setRange(0, 10)
        self.var_nest = LineVar(ns)
        keep = W.QCheckBox("keep current peaks")
        self.var_keep = CheckVar(keep)
        aest = W.QCheckBox("auto estimate")
        aest.setToolTip("estimate the peaks whenever a new scan is shown")
        afit = W.QCheckBox("auto fit")
        afit.setToolTip("fit whenever a new scan is shown (estimates first if there is no model)")
        self.var_auto_est, self.var_auto_fit = CheckVar(aest), CheckVar(afit)
        P.addWidget(hbox(button("Estimate", self.estimate, is_bold=True), "N", ns, keep,
                         aest, afit))
        R.addWidget(g)

        g = W.QGroupBox("Fit range")
        xmin, xmax = line(width=110, on_return=self.user_range), line(width=110,
                                                                       on_return=self.user_range)
        self.var_xmin, self.var_xmax = LineVar(xmin), LineVar(xmax)
        FR = W.QVBoxLayout(g)
        FR.addWidget(hbox("min", xmin, "max", xmax,
                          button("Drag", lambda: self.start_span("range")),
                          button("Full", self.full_range)))
        FR.addWidget(hbox(button("Exclude", lambda: self.start_span("exclude")),
                          button("Remove pts", self.start_remove),
                          button("Clear excl.", self.clear_exclusions)))
        R.addWidget(g)

        g = W.QGroupBox("Parameters (CP: double-click a value, tick vary to fit, right-click "
                        "for more)")
        PL = W.QVBoxLayout(g)
        t = W.QTableWidget(0, 7)
        t.setHorizontalHeaderLabels(["name", "value", "error", "vary", "min", "max", "expr"])
        t.verticalHeader().setVisible(False)
        f = t.font()  # a bit smaller and tighter than the default: more parameters visible
        f.setPointSizeF(max(8.0, f.pointSizeF() * 0.88))
        t.setFont(f)
        t.horizontalHeader().setFont(f)
        row_h = t.fontMetrics().height() + 2
        t.verticalHeader().setMinimumSectionSize(row_h)
        t.verticalHeader().setDefaultSectionSize(row_h)
        t.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        t.setSelectionMode(W.QAbstractItemView.SingleSelection)
        t.setEditTriggers(W.QAbstractItemView.DoubleClicked | W.QAbstractItemView.EditKeyPressed)
        hh = t.horizontalHeader()
        for c, wdt in enumerate((130, 95, 95, 40, 60, 60, 100)):
            t.setColumnWidth(c, px(wdt))
        hh.setStretchLastSection(True)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.customContextMenuRequested.connect(self.on_tree_menu)
        t.itemChanged.connect(self.on_item_changed)
        t.setMinimumHeight(row_h * 4)  # small screens (1080 px); normally it gets more
        t.cellDoubleClicked.connect(self.on_cell_double)
        self.table = t
        PL.addWidget(t)
        R.addWidget(g, 1)

        mc = W.QComboBox()
        mc.addItems(list(METHODS))
        self.cb_method = Combo(mc)
        mf = line("2000", width=70)
        self.var_maxfev = LineVar(mf)
        R.addWidget(hbox(button("FIT", self.do_fit, is_bold=True),
                         button("Undo", self.undo),
                         button("Add to results", self.add_to_results,
                                tip="put this fit into the batch results (replaces the "
                                    "scan's row if it is there)"),
                         button("Batch run", self.batch_fit, is_bold=True),
                         "method", mc, "max evals", mf))
        sl, sr = (line("5", width=45, on_return=lambda: self.run_summation(long=False)),
                  line("5", width=45, on_return=lambda: self.run_summation(long=False)))
        self.var_su_left, self.var_su_right = LineVar(sl), LineVar(sr)
        R.addWidget(hbox(button("SUM", lambda: self.run_summation(long=False), is_bold=True),
                         "background points: left", sl, "right", sr,
                         button("Add to results", self.add_sum_to_results,
                                tip="put this summation into the batch results (added to "
                                    "the scan's row if it is there)"),
                         button("Calc output", lambda: self.run_summation(long=True),
                                tip="summation with every point, its background and its role "
                                    "(diffit SU SL)")))
        rep = W.QPlainTextEdit()
        rep.setReadOnly(True)
        rep.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        rep.setFont(fixed_font())
        lh = rep.fontMetrics().height()
        rep.setMinimumHeight(lh * 3)
        rep.setMaximumHeight(lh * 13)
        rep.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Preferred)
        self.txt = TextAdapter(rep)
        R.addWidget(rep)
        split.addWidget(right)
        for k, stretch in enumerate((0, 1, 1)):  # a larger window widens plot and fit panel
            split.setStretchFactor(k, stretch)
        for panel in (left, right):
            compact_mac(panel)
        self.statusBar().showMessage("Open a data file to start.")
        self.lbl_dir = W.QLabel("")  # permanent: messages do not overwrite it
        self.statusBar().addPermanentWidget(self.lbl_dir)

    def set_default_panes(self):
        """Scan list as narrow as its contents allow; plot and fit panel share the rest
        equally, the fit panel at least as wide as it needs."""
        total = self.splitter.width()
        left = self.splitter.widget(0).minimumSizeHint().width()
        need = self.splitter.widget(2).sizeHint().width()
        right = max((total - left) // 2, min(need, total - left - px(450)))
        self.splitter.setSizes([left, total - left - right, right])

    # ---------------------------------------------------------------- Ask panel
    ASK_HISTORY = 50
    ASK_COLORS = {"you": "#1f6feb", "claude": None, "tool": "#808080", "info": "#808080",
                  "error": "#d1242f"}

    def _build_ask(self):
        """Dock at the bottom: a request line for Claude Code, its log, Stop and New."""
        dock = W.QDockWidget("Ask Claude", self)
        dock.setObjectName("ask_dock")
        w = W.QWidget()
        lay = W.QVBoxLayout(w)
        lay.setContentsMargins(6, 2, 6, 6)
        self.ask_log = W.QTextBrowser()
        self.ask_log.setOpenExternalLinks(True)
        self.ask_log.setMinimumHeight(self.ask_log.fontMetrics().height() * 3)
        lay.addWidget(self.ask_log)
        row = W.QHBoxLayout()
        self.ask_line = HistoryLine(self.settings.get("ask_history", []))
        self.ask_line.setPlaceholderText(
            "e.g. open ~/data/xrd, fit two Lorentzians to the energy scans 260-344, "
            "plot the intensity against phi and fit sin^2(phi)")
        self.ask_line.returnPressed.connect(self.ask_send)
        row.addWidget(self.ask_line, 1)
        self.ask_btn = W.QPushButton("Send")
        self.ask_btn.clicked.connect(self.ask_send)
        stop = W.QPushButton("Stop")
        stop.clicked.connect(lambda: self.ask_runner.stop())
        new = W.QPushButton("New")
        new.setToolTip("Start a new conversation (Claude forgets the earlier requests)")
        new.clicked.connect(self.ask_new)
        for b in (self.ask_btn, stop, new):
            row.addWidget(b)
        lay.addLayout(row)
        dock.setWidget(w)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.ask_dock = dock
        self.ask_runner = None
        self._ask_grow = 0  # window height added for the dock, given back when it closes
        dock.hide()  # Fit > Ask Claude or Ctrl+K shows it
        dock.visibilityChanged.connect(  # after the dock is gone (no longer in the minimum)
            lambda on: None if on or not self._ask_grow else QtCore.QTimer.singleShot(
                0, self.ask_shrink))

    # ---------------------------------------------------------------- font size
    def font_step(self, direction):
        """View > Larger / Smaller / Normal font (Ctrl++, Ctrl+-, Ctrl+0)."""
        self.set_font_scale(uiscale.step(direction))

    def set_font_scale(self, factor):
        """Fonts, field widths, plots and window sizes of all windows at `factor`
        (1 = the system font); kept for the next start."""
        from . import core  # through core, so tests can keep ~/.pydiffit.json

        old = uiscale.scale()
        factor = uiscale.set_scale(factor)
        if factor != old:
            QtCore.QTimer.singleShot(0, self.set_default_panes)
            QtCore.QTimer.singleShot(0, lambda: self.redraw())
        self.settings["font_scale"] = factor
        core.save_settings(self.settings)
        self.set_status(f"Font size {round(factor * 100)} % (View menu: Ctrl++ / Ctrl+- / "
                        "Ctrl+0)")
        return factor

    def toggle_ask(self):
        if self.ask_dock.isVisible():
            self.ask_dock.hide()
        else:
            self.show_ask()
            self.ask_line.setFocus()

    def show_ask(self):
        from .agent import find_claude

        if not self.ask_dock.isVisible():
            self.ask_grow()
        if not self.ask_log.toPlainText():
            if find_claude() is None:
                self.ask_print("error", "Claude Code (claude) was not found. Install it from "
                               "https://claude.com/claude-code and log in once in a terminal.")
            else:
                self.ask_print("info", "Ask in plain language; Claude carries it out here in the "
                               "window, step by step. Stop interrupts, Undo (Ctrl+Z) reverts "
                               "model changes.")

    def ask_grow(self):
        """Show the dock below plot and fit panel without making them smaller: the
        window grows by the dock height as far as the screen allows (the user can
        still resize).  The dock opens at 80 % of its natural height."""
        dock = self.ask_dock
        h = max(dock.minimumSizeHint().height(), int(dock.sizeHint().height() * 0.8))
        self._ask_grow = 0
        if not (self.isMaximized() or self.isFullScreen()) and self.screen():
            avail = self.screen().availableGeometry()
            frame = self.frameGeometry().height() - self.height()
            new_h = min(self.height() + h, avail.height() - frame)
            self._ask_grow = max(0, new_h - self.height())
            g = self.geometry()  # (self.x / self.y are the data)
            top = min(g.y(), avail.bottom() - new_h - frame + 1)
            self.setGeometry(g.x(), max(avail.top(), top), g.width(), new_h)
        dock.show()
        self.resizeDocks([dock], [h], Qt.Vertical)

    def ask_shrink(self):
        """Give the height added for the dock back when it is closed."""
        grow, self._ask_grow = self._ask_grow, 0
        if grow and not self.ask_dock.isVisible() and not (self.isMaximized()
                                                            or self.isFullScreen()):
            self.resize(self.width(), max(self.minimumSizeHint().height(), self.height() - grow))

    def ask_print(self, kind, text):
        import html

        color = self.ASK_COLORS.get(kind)
        prefix = {"you": "&gt; ", "tool": "&nbsp;&nbsp;⚙ "}.get(kind, "")
        body = html.escape(text).replace("\n", "<br>")
        self.ask_log.append(f"<span style='color:{color}'>{prefix}{body}</span>" if color
                            else f"{prefix}{body}")

    def ask_send(self):
        text = self.ask_line.text().strip()
        if not text:
            return
        try:
            from .agent import AgentRunner
        except ImportError as exc:
            self.ask_print("error", f"{exc}: install the 'mcp' package (conda install -c "
                           "conda-forge mcp)")
            return
        if self.ask_runner is None:
            self.ask_runner = AgentRunner(self, self)
            self.ask_runner.line.connect(self.ask_print)
            self.ask_runner.finished.connect(lambda: self.ask_btn.setEnabled(True))
        if self.ask_runner.busy():
            return
        hist = [h for h in self.settings.get("ask_history", []) if h != text]
        self.settings["ask_history"] = ([text] + hist)[:self.ASK_HISTORY]
        save_settings(self.settings)
        self.ask_line.set_history(self.settings["ask_history"])
        self.ask_line.clear()
        self.ask_btn.setEnabled(False)
        self.ask_runner.ask(text)

    def ask_new(self):
        if self.ask_runner is not None:
            self.ask_runner.stop()
            self.ask_runner.new_conversation()
        self.ask_log.clear()

    # ---------------------------------------------------------------- core hooks
    def set_status(self, msg):
        self.statusBar().showMessage(msg)

    def choose_experiment(self):
        d = ExperimentDialogQt(self)
        return d.choice() if d.exec() == W.QDialog.Accepted else None

    def show_directory(self, d):
        self.lbl_dir.setText(d)
        self.lbl_dir.setToolTip(d)

    def status_text(self):
        return self.statusBar().currentMessage()

    def process_events(self):
        W.QApplication.processEvents()

    def schedule(self, fn):
        QtCore.QTimer.singleShot(0, fn)  # next round of the event loop

    def show_pol_state(self, dichro):
        """Polarization drop-down: the choice, enabled, while a dichro scan is shown;
        greyed 'none (not a dichro scan)' for any other (the choice is kept)."""
        w = self.cb_pol.w
        w.blockSignals(True)
        i = w.findText(NOT_DICHRO)
        if dichro:
            if i >= 0:
                w.removeItem(i)
            w.setCurrentIndex(w.findText(POL_LABELS[self.pol_choice]))
        else:
            if i < 0:
                w.addItem(NOT_DICHRO)
                i = w.count() - 1
            w.setCurrentIndex(i)
        w.setEnabled(dichro)
        w.blockSignals(False)

    def update_avg_button(self, n):
        """'Average ON (n)' in bold red while the average of n scans is shown."""
        b = self.btn_avg
        b.setText(f"Average ON ({n})" if n else "Average marked")
        b.setStyleSheet("font-weight: bold; color: firebrick;" if n else "")

    def set_busy(self, busy):
        if busy:
            W.QApplication.setOverrideCursor(Qt.WaitCursor)
            W.QApplication.processEvents()
        else:
            W.QApplication.restoreOverrideCursor()

    def bind_escape(self, func):
        if not hasattr(self, "_esc"):
            self._esc = QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Escape), self)
        try:
            self._esc.activated.disconnect()
        except (RuntimeError, TypeError):
            pass
        self._esc.activated.connect(func)

    def show_select_history(self):
        """Fill the drop-down of the select field with the recent selections."""
        text = self.var_rsel.get()
        self.cb_rsel.blockSignals(True)
        self.cb_rsel.clear()
        self.cb_rsel.addItems(self.settings.get("select_history", []))
        self.cb_rsel.setEditText(text)
        self.cb_rsel.blockSignals(False)

    def select_peak_row(self, k):
        for i in range(self.ptree.topLevelItemCount()):
            it = self.ptree.topLevelItem(i)
            if it.text(0) == str(k):
                self.ptree.setCurrentItem(it)
                return

    def selected_peak(self):
        it = self.ptree.currentItem()
        if it is not None and it.isSelected():
            return int(it.text(0))
        name = self.selected_param()
        return peak_of(name) if name and peak_of(name) else None

    def selected_param(self):
        rows = self.table.selectionModel().selectedRows()
        if rows:
            it = self.table.item(rows[0].row(), 0)
            return it.data(Qt.UserRole) if it else None
        return None

    def quit_app(self):
        for w in self._windows:
            w.close()
        self.close()

    # ---------------------------------------------------------------- tables
    def refresh_tree(self):
        cur = self.ptree.currentItem().text(0) if self.ptree.currentItem() else None
        self.ptree.clear()
        for k, kind in enumerate(self.model.peaks, start=1):
            desc = PEAK_TYPES[kind][0]
            if kind == "uf":
                desc = f"user: {self.model.uf_expr}"
            it = W.QTreeWidgetItem([str(k), kind, desc])
            self.ptree.addTopLevelItem(it)
            if str(k) == cur:
                self.ptree.setCurrentItem(it)
        sel = self.selected_param()
        t = self.table
        self._filling = True
        t.blockSignals(True)
        t.setRowCount(0)
        for name, p in self.params.items():
            if name.startswith("bg") and int(name[2]) > self.model.bg_order:
                continue
            r = t.rowCount()
            t.insertRow(r)
            label = name
            k = peak_of(name)
            if k and name.endswith("_height"):
                label = f"{name} [{self.model.peaks[k - 1]}]"
            if k and self.model.peaks[k - 1] == "kiessig":  # what the slots mean
                label += {"_center": " [thickness]", "_hwhm": " [roughness]"}.get(
                    name[name.index("_"):], "")
            items = [label, fmt(p.value), fmt(p.stderr), "",
                     fmt(p.min) if np.isfinite(p.min) else "",
                     fmt(p.max) if np.isfinite(p.max) else "", p.expr or ""]
            for c, text in enumerate(items):
                it = W.QTableWidgetItem(text)
                flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
                if c in (1, 4, 5) and not (c == 1 and p.expr):
                    flags |= Qt.ItemIsEditable
                if c == 3:
                    if p.expr:
                        it.setText("=")
                        it.setTextAlignment(Qt.AlignCenter)
                    else:
                        flags |= Qt.ItemIsUserCheckable
                        it.setCheckState(Qt.Checked if p.vary else Qt.Unchecked)
                if c in (1, 2, 4, 5):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                it.setFlags(flags)
                if c == 0:
                    it.setData(Qt.UserRole, name)
                t.setItem(r, c, it)
            if name == sel:
                t.selectRow(r)
        t.blockSignals(False)
        self._filling = False

    def _row_param(self, row):
        it = self.table.item(row, 0)
        return it.data(Qt.UserRole) if it else None

    def on_item_changed(self, item):
        if getattr(self, "_filling", False):
            return
        name = self._row_param(item.row())
        if not name:
            return
        p = self.params[name]
        col = item.column()
        if col == 3:
            self.toggle_vary(name, item.checkState() == Qt.Checked)
            return
        txt = item.text().strip()
        try:
            if col in (4, 5):
                new = float(txt) if txt else (-np.inf if col == 4 else np.inf)
                lo, hi = (new, p.max) if col == 4 else (p.min, new)
                if lo == hi:
                    # lmfit cannot rebuild a parameter with min == max (undo copy fails)
                    raise ValueError("min and max must differ.")
            self.push_undo()
            if col == 1:
                p.value = float(txt)
                self.params.update_constraints()
            elif col == 4:
                p.min = new
            elif col == 5:
                p.max = new
        except Exception as exc:
            W.QMessageBox.critical(self, "Invalid entry", str(exc))
        QtCore.QTimer.singleShot(0, self.refresh_tree)
        self.redraw()

    def on_cell_double(self, row, col):
        if col == 6:
            name = self._row_param(row)
            if name:
                self.ask_expr(name)

    def on_tree_menu(self, pos):
        row = self.table.rowAt(pos.y())
        iid = self._row_param(row) if row >= 0 else None
        menu = W.QMenu(self)
        if iid:
            self.table.selectRow(row)
            menu.addAction(f"Fix {iid}", lambda: self.toggle_vary(iid, False))
            menu.addAction(f"Free {iid}", lambda: self.toggle_vary(iid, True))
            menu.addAction("Constrain with expression...", lambda: self.ask_expr(iid))
            suffix = iid.split("_", 1)[1] if "_" in iid else None
            if suffix:
                sub = menu.addMenu("Set equal to")
                for other in self.params:
                    if other != iid and other.endswith("_" + suffix):
                        sub.addAction(other, lambda o=other: self.set_expr(iid, o))
                        sub.addAction(f"{other} * factor...",
                                      lambda o=other: self.ask_expr(iid, f"{o} * 1.0"))
            menu.addAction("Remove constraint", lambda: self.set_expr(iid, ""))
            menu.addAction("Clear bounds", lambda: self.clear_bounds(iid))
            menu.addSeparator()
        for suffix, lab in (("_height", "heights"), ("_center", "centers"), ("_hwhm", "widths")):
            menu.addAction(f"Fix all {lab}", lambda s=suffix: self.set_vary_group(s, False))
            menu.addAction(f"Free all {lab}", lambda s=suffix: self.set_vary_group(s, True))
        menu.addAction("Fix background", lambda: self.set_bg_vary(False))
        menu.addAction("Free background", lambda: self.set_bg_vary(True))
        menu.addAction("Free everything", lambda: self.set_vary_group("all", True))
        self._popup(menu, self.table.viewport().mapToGlobal(pos))

    def on_ptree_double(self, item, col):
        k = int(item.text(0))
        current = self.model.peaks[k - 1]
        menu = W.QMenu(self)
        group = QtGui.QActionGroup(menu)
        for kind, (desc, *_rest) in PEAK_TYPES.items():
            a = menu.addAction(f"{kind:<9} {desc}")
            a.setCheckable(True)
            a.setChecked(kind == current)
            group.addAction(a)
            a.triggered.connect(lambda _c=False, kd=kind: kd != current
                                and self.set_peak_type(k, kd))
        self._popup(menu, QtGui.QCursor.pos())

    def _popup(self, menu, pos):
        """Show a popup menu (one place, so tests can replace it)."""
        menu.exec(pos)

    def closeEvent(self, ev):
        for w in list(self._windows):
            try:
                w.close()
            except RuntimeError:
                pass
        self.close_roi_stacks()  # the detector files 'use ROI' and the image window held
        ev.accept()


# ====================================================================== batch window
class BatchWindowQt(BatchCore, W.QWidget):
    def __init__(self, master, rows, peaks=None, raw_rows=None, assignments=None,
                 title="Batch fit results"):
        W.QWidget.__init__(self, master, Qt.Window)
        self.setWindowTitle(title)
        resize_px(self, 1600, 780)
        g = master.settings.get("results_geometry") if title == "Batch fit results" else None
        if g and len(g) == 4:  # where it was placed last time
            self.setGeometry(*g)
        self.init_batch(master, rows, peaks, raw_rows, assignments)
        split = W.QSplitter(Qt.Horizontal)
        top = W.QHBoxLayout(self)
        top.addWidget(split)

        # scan list: click shows the fit in the main window; buttons change the order
        scans = W.QWidget()
        S = W.QVBoxLayout(scans)
        S.setContentsMargins(6, 6, 0, 6)
        S.addWidget(W.QLabel("Scans (click: show fit):"))
        tw = W.QTreeWidget()
        tw.setColumnCount(4)
        tw.setHeaderLabels(["#", "scan", "intensity", "χ²_red"])
        tw.headerItem().setToolTip(3, "reduced chi-squared of the fit")
        tw.setRootIsDecorated(False)
        tw.setUniformRowHeights(True)
        tw.setSelectionMode(W.QAbstractItemView.SingleSelection)
        tw.itemSelectionChanged.connect(self._list_selection_changed)
        tw.itemPressed.connect(lambda it, _c: self.show_row(tw.indexOfTopLevelItem(it)))
        self.tw_scans = tw
        self._quiet_list = False
        S.addWidget(tw, 1)
        sc = W.QComboBox()
        sc.addItems([self.MANUAL] + self.sort_choices())
        sc.setToolTip("order of the scans; new scans are inserted accordingly "
                      "(in a hand-made order: at the end)")
        sc.activated.connect(lambda _i: self._sort_changed())
        self.cb_sort = sc
        sd = W.QCheckBox("descending")
        sd.toggled.connect(lambda _c: self._sort_changed())
        self.chk_sort_desc = sd
        S.addWidget(hbox("sort by", sc))
        S.addWidget(sd)
        S.addWidget(hbox(button("Up", lambda: self.move_row("up")),
                         button("Down", lambda: self.move_row("down"))))
        S.addWidget(hbox(button("Top", lambda: self.move_row("top")),
                         button("Bottom", lambda: self.move_row("bottom"))))
        S.addWidget(hbox(button("Remove", self.remove_row,
                                tip="remove the selected scan from the batch results"),
                         button("Clear", self.clear_results,
                                tip="remove all scans from the batch results")))
        split.addWidget(scans)

        left = W.QWidget()
        L = W.QVBoxLayout(left)

        # x axis
        xg = W.QGroupBox("x axis")
        XL = W.QGridLayout(xg)
        rb_scan, rb_temp, rb_other = (W.QRadioButton("scan number"), W.QRadioButton("temperature"),
                                      W.QRadioButton("other /\nmetadata"))
        rb_pos = W.QRadioButton("list position")
        rb_pos.setToolTip("order of the scan list on the left (Up/Down/Top/Bottom)")
        rb_scan.setChecked(True)
        self.var_xmode = ChoiceVar({"scan": rb_scan, "pos": rb_pos, "temp": rb_temp,
                                    "other": rb_other})
        for b in (rb_scan, rb_pos, rb_temp, rb_other):
            b.toggled.connect(lambda on: on and self.plot())
        ct = W.QComboBox()
        ct.addItems(self.temps)
        if not self.temps:
            ct.addItem("no temperature found")
            ct.setEnabled(False)
            rb_temp.setEnabled(False)
        ct.activated.connect(lambda _i: (self.var_xmode.set("temp"), self.plot()))
        self.ct = Combo(ct)
        fl = W.QCheckBox("show all")
        fl.setToolTip("list every metadata value that varies, also those that only "
                      "fluctuate (e.g. encoder readbacks). Both boxes off: without changes "
                      "below 0.1 % of the value (energies 0.001 %), smaller than 3 x the "
                      "spread during a scan, or (8 scans or more) random scatter from scan "
                      "to scan")
        self.var_fluct = CheckVar(fl)
        st = W.QCheckBox("only strong changes")
        st.setToolTip("list only metadata that change by more than 10 % of their value "
                      "(energies 0.001 %) and by more than 100 x their noise (the spread "
                      "during a scan or the scatter from scan to scan); settings at a few "
                      "levels and the data columns <...> that vary always stay")
        st.setChecked(True)  # default: only metadata that really change
        self.var_strong = CheckVar(st)
        # one of three levels: strong (default), both off (moderate), all
        fl.toggled.connect(lambda on: (on and st.setChecked(False), self.fluct_changed()))
        st.toggled.connect(lambda on: (on and fl.setChecked(False), self.fluct_changed()))
        cx = W.QComboBox()
        # a list that opens downwards and scrolls, not the native popup over the screen
        cx.setStyleSheet("QComboBox { combobox-popup: 0; }")
        cx.setMaxVisibleItems(20)
        cx.activated.connect(lambda _i: (self.var_xmode.set("other"), self.plot()))
        self.cx = Combo(cx)
        self.cx["values"] = self.x_menu(self.shown(self.x_choices))
        self.cx.set("scan_number" if "scan_number" in self.numeric else (self.numeric or [""])[0])
        xf = W.QLineEdit()
        xf.setPlaceholderText("filter")
        self.var_xfilter = LineVar(xf)
        cnt = W.QLabel(self.xcount_text())
        cnt.setStyleSheet("color: gray;")
        self.lbl_xcount = LabelAdapter(cnt)
        xf.textChanged.connect(lambda _t: self.filter_x())
        xe = W.QCheckBox("x error bars (spread during scan, where known)")
        xe.setChecked(True)
        xe.toggled.connect(lambda _c: self.plot())
        self.var_xerr = CheckVar(xe)
        XL.addWidget(rb_scan, 0, 0)
        XL.addWidget(rb_pos, 0, 1)
        XL.addWidget(rb_temp, 1, 0)
        XL.addWidget(ct, 1, 1)
        XL.addWidget(rb_other, 2, 0, 2, 1)
        XL.addWidget(cx, 2, 1)
        XL.addWidget(hbox(xf, cnt), 3, 1)
        XL.addWidget(hbox(fl, st), 4, 1)
        XL.addWidget(xe, 5, 0, 1, 2)
        L.addWidget(xg)

        # fit and/or summation quantities (plotted and sent to the main window)
        cf, cs = W.QCheckBox("Fit (peak parameters)"), W.QCheckBox("Sum (integral)")
        cf.setChecked(True)
        cs.setChecked(not self.has_fit)
        for c in (cf, cs):
            c.toggled.connect(lambda _c: self.plot())
        self.var_show_fit, self.var_show_sum = CheckVar(cf), CheckVar(cs)
        if self.has_fit and self.has_sum:
            sg = W.QGroupBox("Show (plot and Send to main window)")
            SL = W.QHBoxLayout(sg)
            SL.addWidget(cf)
            SL.addWidget(cs)
            L.addWidget(sg)
        elif self.has_sum:
            cs.setChecked(True)

        # peak grid
        self.sel = {}
        if self.grid_keys:
            pg = W.QGroupBox("Peak parameters")
            G = W.QGridLayout(pg)
            for k in range(1, self.npk + 1):
                kind = self.peaks[k - 1] if k <= len(self.peaks) else ""
                hb = W.QPushButton(f"{k}\n{kind}")
                hb.setFlat(True)
                hb.setMinimumHeight(hb.fontMetrics().height() * 2 + 12)
                hb.setToolTip("click: toggle all quantities of this peak")
                hb.clicked.connect(lambda _c=False, k=k: self.toggle_column(k))
                G.addWidget(hb, 0, k)
            G.addWidget(W.QLabel("all"), 0, self.npk + 1)
            for r, (q, qlab) in enumerate(QUANTITIES, start=1):
                if not any(f"p{k}_{q}" in self.grid_keys for k in range(1, self.npk + 1)):
                    continue
                G.addWidget(W.QLabel(qlab), r, 0)
                for k in range(1, self.npk + 1):
                    key = f"p{k}_{q}"
                    if key not in self.grid_keys:
                        continue
                    cb = W.QCheckBox()
                    cb.setChecked(self.grid_keys[key])
                    cb.toggled.connect(lambda _c: self.plot())
                    G.addWidget(cb, r, k, alignment=Qt.AlignCenter)
                    self.sel[key] = CheckVar(cb)
                G.addWidget(button("all", lambda q=q: self.toggle_row(q)), r, self.npk + 1)
            L.addWidget(pg)

        og = W.QGroupBox("Other")
        OL = W.QVBoxLayout(og)
        of = W.QLineEdit()
        of.setPlaceholderText("filter")
        self.var_ofilter = LineVar(of)
        of.textChanged.connect(lambda _t: self.fill_others())
        OL.addWidget(of)
        lo = W.QListWidget()
        lo.setSelectionMode(W.QAbstractItemView.MultiSelection)
        lo.itemSelectionChanged.connect(self.others_selected)
        self.lst_other = ListAdapter(lo)
        OL.addWidget(lo)
        L.addWidget(og, 1)

        # select scans by the range of a quantity (FITRES S); compare with other runs
        sg = W.QGroupBox("Select scans and compare")
        SG = W.QVBoxLayout(sg)
        fk = W.QComboBox()
        fk.addItems(self.filter_choices())
        fk.setMinimumContentsLength(12)
        fk.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_filter = Combo(fk)
        fmin, fmax = line(width=70), line(width=70)
        fmin.setPlaceholderText("min")
        fmax.setPlaceholderText("max")
        self.var_fmin, self.var_fmax = LineVar(fmin), LineVar(fmax)
        for f in (fmin, fmax):
            f.returnPressed.connect(self.apply_filter)
        self.show_filter()
        SG.addWidget(hbox(fk, fmin, fmax,
                          button("Select", self.apply_filter,
                                 tip="only scans with min <= value <= max are plotted, sent "
                                     "and written (empty: open end); the others are kept"),
                          button("All", lambda: self.set_row_filter(None)), stretch=False))
        SG.addWidget(hbox(button("Compare with...", self.compare_with,
                                 tip="draw saved batch results of another run (Save results) "
                                     "in the same plot: open symbols, dashed lines"),
                          button("Clear compare", self.clear_compare), stretch=False))
        L.addWidget(sg)

        lay = W.QComboBox()
        lay.addItems(list(LAYOUTS))
        lay.activated.connect(lambda _i: self.plot())
        self.cb_layout = Combo(lay)
        opts = {}
        for key, text, on in (("var_err", "error bars", True), ("var_line", "lines", True),
                              ("var_logy", "log y", False),
                              ("var_failed", "show failed fits (open symbols)", True)):
            c = W.QCheckBox(text)
            c.setChecked(on)
            c.toggled.connect(lambda _c: self.plot())
            setattr(self, key, CheckVar(c))
            opts[key] = c
        L.addWidget(hbox("layout", lay))
        ob = hbox(opts["var_err"], opts["var_line"], opts["var_logy"])
        ob.layout().setSpacing(px(14))
        L.addWidget(ob)
        L.addWidget(opts["var_failed"])
        L.addWidget(hbox(button("Save CSV", self.save), button("Save plot", self.save_plot),
                         button("Table", self.show_table),
                         button("Write fit results", self.write_fit_results,
                                tip="the plotted quantities against x, with errors, as a "
                                    "column file that opens like a scan (diffit FITRES)")))
        L.addWidget(hbox(button("Save results", self.save_results),
                         button("Load results", self.master_app.load_batch_results),
                         button("Send to main window", self.send_to_main,
                                tip="the plotted quantities (fit and/or sum, as ticked under Show) "
                                    "against x as a new scan in the main window, to fit "
                                    "them (e.g. a power law)")))
        self.lbl_info = W.QLabel()
        self.lbl_info.setWordWrap(True)
        L.addWidget(self.lbl_info)
        self.update_info()
        split.addWidget(left)

        right = W.QWidget()
        RL = W.QVBoxLayout(right)
        self.fig = Figure(figsize=(7, 6), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        scale_canvas(self.canvas)
        RL.addWidget(NavigationToolbar2QT(self.canvas, right))
        RL.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("pick_event", self.on_pick)
        split.addWidget(right)
        compact_mac(left)
        compact_mac(scans)
        self.show_sort_state()
        self.fill_scan_list()
        split.setSizes([px(250), px(420), px(880)])  # further columns of the scan list: scroll
        self.fill_others()
        self.plot()
        self.show()

    # scan list, sorting and info hooks for BatchCore
    MANUAL = "manual (as arranged)"

    def show_sort_state(self):
        if not hasattr(self, "cb_sort"):
            return
        for w, v in ((self.cb_sort, self.sort_key or self.MANUAL),
                     (self.chk_sort_desc, self.sort_desc)):
            w.blockSignals(True)
            if w is self.cb_sort:
                if w.findText(v) < 0:
                    w.addItem(v)
                w.setCurrentText(v)
            else:
                w.setChecked(v)
            w.blockSignals(False)

    def _sort_changed(self):
        key = self.cb_sort.currentText()
        self.sort_by(None if key == self.MANUAL else key, self.chk_sort_desc.isChecked())

    def fill_filter_choices(self):
        if not hasattr(self, "cb_filter"):
            return
        cur = self.cb_filter.get()
        vals = self.filter_choices()
        if self.row_filter and self.row_filter[0] not in vals:
            vals.append(self.row_filter[0])  # the active selection stays choosable
        self.cb_filter["values"] = vals
        if cur in vals:
            self.cb_filter.set(cur)

    def show_filter(self):
        if self.row_filter:
            k, lo, hi = self.row_filter
            self.cb_filter.set(k)
            self.var_fmin.set(fmt(lo) if np.isfinite(lo) else "")
            self.var_fmax.set(fmt(hi) if np.isfinite(hi) else "")

    def apply_filter(self):
        def num(v):
            v = v.strip()
            return float(v) if v else None
        try:
            self.set_row_filter(self.cb_filter.get(), num(self.var_fmin.get()),
                                num(self.var_fmax.get()))
        except ValueError as exc:
            messagebox.showerror("Select scans", str(exc), parent=self)

    def update_info(self):
        nbad = sum(not r.get("ok", True) for r in self.rows)
        n = len(self.rows)
        txt = f"{n} scans, {nbad} failed" if nbad else f"{n} scans"
        if self.row_filter:
            k, lo, hi = self.row_filter
            rng = f"{fmt(lo) if np.isfinite(lo) else ''}..{fmt(hi) if np.isfinite(hi) else ''}"
            txt += f"; {int(self.inside().sum())} selected ({k} {rng})"
        if self.compare:
            txt += "; compared with " + ", ".join(c["label"] for c in self.compare)
        if self.assignments is not None:
            txt += ".\nPeaks are matched between scans by position and numbered left to right"
        self.lbl_info.setText(txt + ". Click a point or a scan to show that fit.")
        self.lbl_info.setStyleSheet("color: firebrick;" if nbad else "color: gray;")

    def fill_scan_list(self):
        self._quiet_list = True
        try:
            self.tw_scans.clear()
            inside = self.inside()
            for i, r in enumerate(self.rows):
                red = r.get("redchi")
                it = W.QTreeWidgetItem([str(i + 1), r.get("scan", ""),
                                        fmt(self.row_intensity(i)),
                                        fmt(red) if isinstance(red, float) else ""])
                for c in (0, 2, 3):
                    it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
                if not r.get("ok", True):
                    for c in range(4):
                        it.setForeground(c, QtGui.QColor("firebrick"))
                    it.setToolTip(1, "fit failed")
                if not inside[i]:
                    for c in range(4):
                        it.setForeground(c, QtGui.QColor("gray"))
                    it.setToolTip(1, "outside the selection (Select scans)")
                self.tw_scans.addTopLevelItem(it)
            for c in range(4):
                self.tw_scans.resizeColumnToContents(c)
            if getattr(self, "_table", None) is not None and self._table.isVisible():
                self.refresh_table()
        finally:
            self._quiet_list = False

    def selected_row(self):
        items = self.tw_scans.selectedItems()
        return self.tw_scans.indexOfTopLevelItem(items[0]) if items else None

    def select_list_row(self, i):
        """Select row i without showing it again (programmatic selection)."""
        self._quiet_list = True
        try:
            it = self.tw_scans.topLevelItem(i)
            if it is not None:
                self.tw_scans.setCurrentItem(it)
                self.tw_scans.scrollToItem(it)
        finally:
            self._quiet_list = False

    def _list_selection_changed(self):
        """Keyboard navigation shows the fit; mouse clicks do it in itemPressed (also
        for the row that is already selected)."""
        i = self.selected_row()
        self.mark_row(i)  # also for programmatic selection: list and plot agree
        if (not self._quiet_list and i is not None
                and W.QApplication.mouseButtons() == Qt.NoButton):
            self.show_row(i)

    # window helpers for BatchCore.replace_row
    def closeEvent(self, ev):
        if self.windowTitle() == "Batch fit results":
            app = self.master_app
            g = self.geometry()
            app.settings["results_geometry"] = [g.x(), g.y(), g.width(), g.height()]
            from . import core  # through core, so tests can keep ~/.pydiffit.json

            core.save_settings(app.settings)
        ev.accept()

    def raise_window(self):
        self.show()
        self.raise_()
        self.activateWindow()

    def is_open(self):
        try:
            return self.isVisible()
        except RuntimeError:  # deleted on the C++ side
            return False

    def window_title(self):
        return self.windowTitle()

    def window_geometry(self):
        return self.geometry()

    def set_window_geometry(self, g):
        self.setGeometry(g)

    def close_window(self):
        windows = self.master_app._windows
        if self in windows:
            windows.remove(self)
        self.close()
        self.deleteLater()

    def show_table(self):
        """The one table window of these results: created once, then refreshed and
        raised (it also follows changes of the results while it is open)."""
        w = getattr(self, "_table", None)
        if w is None or not w.isVisible():
            w = W.QWidget(self, Qt.Window)
            w.setWindowTitle("Batch results table")
            resize_px(w, 1100, 600)
            self._table_widget = W.QTableWidget()
            QtWidgets.QVBoxLayout(w).addWidget(self._table_widget)
            self._table = w
        self.refresh_table()
        w.show()
        w.raise_()
        w.activateWindow()

    def refresh_table(self):
        """Fill the table window, if it is open (also after the results changed)."""
        if getattr(self, "_table", None) is None:
            return
        t = self._table_widget
        cols = [k for k in self.table_keys() if k != "scan"]
        inside = self.inside()
        t.clear()
        t.setRowCount(len(self.rows))
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setVerticalHeaderLabels([r["scan"] for r in self.rows])
        for i, r in enumerate(self.rows):
            for j, c in enumerate(cols):
                v = r.get(c, "")
                it = W.QTableWidgetItem(fmt(v) if isinstance(v, float) else str(v))
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if not r.get("ok", True):
                    it.setForeground(QtGui.QColor("firebrick"))
                elif not inside[i]:
                    it.setForeground(QtGui.QColor("gray"))
                t.setItem(i, j, it)


# ====================================================================== start
class HomeEndFilter(QtCore.QObject):
    """macOS: Home / End move to the start / end of a text field (Shift: select), as
    on Linux; the macOS convention only scrolls."""

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() != QtCore.QEvent.KeyPress or ev.key() not in (Qt.Key_Home, Qt.Key_End) \
                or ev.modifiers() & ~(Qt.ShiftModifier | Qt.KeypadModifier):
            return False
        if isinstance(obj, (W.QComboBox, W.QAbstractSpinBox)):
            obj = obj.lineEdit()  # the focus is on the box, keys go on to its field
        if not isinstance(obj, W.QLineEdit):
            return False
        mark = bool(ev.modifiers() & Qt.ShiftModifier)
        obj.home(mark) if ev.key() == Qt.Key_Home else obj.end(mark)
        return True


def make_app(path=None):
    """Create the QApplication (once) and the main window; returns the window."""
    qapp = W.QApplication.instance() or W.QApplication(sys.argv[:1])
    if IS_MAC and not hasattr(qapp, "_home_end"):
        qapp._home_end = HomeEndFilter(qapp)
        qapp.installEventFilter(qapp._home_end)
    qapp.setApplicationName("pydiffit")
    qapp.setDesktopFileName("pydiffit")  # Linux/Wayland: icon of the menu entry
    qapp.setWindowIcon(QtGui.QIcon(os.path.join(os.path.dirname(__file__), "icon.png")))
    win = App(path)
    win.show()
    win._qapp = qapp
    return win


def publish_gui_server(win):
    """Serve the window's tools for Claude in a terminal (agent.GuiServer.publish);
    without the 'mcp' package pydiffit runs as before."""
    try:
        from .agent import GuiServer

        win.gui_server = GuiServer(win)
        win.gui_server.publish()
    except Exception as exc:  # ImportError, no port ...
        win.gui_server = None
        print(f"pydiffit: no tools for Claude in the terminal ({exc})", file=sys.stderr)


def main():
    path = next((a for a in sys.argv[1:] if not a.startswith("-")), None)
    win = make_app(path)
    publish_gui_server(win)
    sys.exit(win._qapp.exec())


if __name__ == "__main__":
    main()
