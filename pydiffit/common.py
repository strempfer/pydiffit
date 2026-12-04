"""Constants, settings, small helpers and the GUI backend (message boxes, file
dialogs, forms, extra windows) shared by the core, the batch results and the GUI."""

import json
import os
import re
import sys

import numpy as np


END = "end"
BG_NAMES = ["constant", "linear", "quadratic"]
NONE = "<none>"
METHODS = {"least squares": "leastsq", "max. likelihood (Poisson)": "poisson"}
QUANTITIES = [("height", "height"), ("center", "center"), ("hwhm", "width (hwhm)"),
              ("shape", "shape"), ("integral", "integral")]
MARKERS = {"height": "o", "center": "s", "hwhm": "^", "shape": "v", "integral": "D"}
LAYOUTS = ("one panel per quantity", "single plot", "single plot, normalized to first good fit")

# platform: macOS uses Command; Linux/Windows use Control.
# PYDIFFIT_PLATFORM=linux can be set to try the non-mac behaviour on a Mac.
IS_MAC = os.environ.get("PYDIFFIT_PLATFORM", sys.platform).startswith("darwin")
SETTINGS_FILE = os.path.expanduser("~/.pydiffit.json")


def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(settings, f, indent=1)
    except OSError:
        pass


def fmt(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.6g}"


def scan_number(scan, index):
    """SPEC scan number ('#S 63 ...' -> 63), else the trailing digits of an HDF5
    entry name ('scan0063' -> 63), else the 1-based position in the file."""
    parts = scan.name.split()
    if len(parts) > 1 and parts[0] == "#S" and parts[1].isdigit():
        return int(parts[1])
    m = re.search(r"(\d+)\s*$", parts[0] if parts else "")
    return int(m.group(1)) if m else index + 1


def peak_of(name):
    """'p3_hwhm' -> 3, 'bg0' -> None."""
    if name.startswith("p") and "_" in name:
        return int(name[1:].split("_")[0])
    return None


# ------------------------------------------------------------------ GUI backend
class _Backend:
    """Set by the GUI with set_backend(): showerror/showinfo(title, msg),
    askopenfilename/asksaveasfilename/askdirectory(**kw), askstring(title, prompt,
    initialvalue=, parent=), form(master, title, fields, note) -> list or None,
    text_window(master, title, text), batch_window(master, rows, peaks, **kw),
    image_window(master, scan, path), spectra_window(master, scan, path)."""

    impl = None

    def __getattr__(self, name):
        if _Backend.impl is None:
            raise RuntimeError("no GUI backend set")
        return getattr(_Backend.impl, name)


messagebox = filedialog = simpledialog = _Backend()


def set_backend(impl):
    _Backend.impl = impl


class _FormResult:
    def __init__(self, result):
        self.result = result


def FormDialog(master, title, fields, note=""):  # noqa: N802 (keeps the old call style)
    """fields: (label, default) or (label, (default, choices)); .result is a list of
    strings or None when cancelled."""
    return _FormResult(_Backend.impl.form(master, title, fields, note))


def TextWindow(master, title, text):  # noqa: N802
    return _Backend.impl.text_window(master, title, text)


def BatchWindow(master, rows, peaks=None, raw_rows=None, assignments=None,  # noqa: N802
                title="Batch fit results"):
    return _Backend.impl.batch_window(master, rows, peaks, raw_rows=raw_rows,
                                      assignments=assignments, title=title)


def ImageWindow(master, scan, path):  # noqa: N802
    return _Backend.impl.image_window(master, scan, path)


def SpectraWindow(master, scan, path):  # noqa: N802
    return _Backend.impl.spectra_window(master, scan, path)
