"""Start pydiffit: the Qt interface if PySide6 is installed, otherwise Tk.

    python -m pydiffit [file or folder]        Qt (or Tk if PySide6 is missing)
    python -m pydiffit --tk [file or folder]   force the Tk interface
    PYDIFFIT_GUI=tk python -m pydiffit         same
"""

import os
import sys


def info():
    """pydiffit --info: version, location, Python and GUI toolkits (no window)."""
    import pathlib

    from . import __version__

    print(f"pydiffit {__version__} in {pathlib.Path(__file__).resolve().parent}")
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    try:
        import PySide6
        from PySide6 import QtWidgets

        del QtWidgets  # imported only to check that the Qt libraries load

        print(f"PySide6 {PySide6.__version__}: OK (Qt interface is used)")
    except Exception as exc:  # ImportError or missing system libraries
        print(f"PySide6 not usable: {exc}  -> the Tk interface would be used")
    try:
        import tkinter

        print(f"Tk {tkinter.TkVersion}: available (fallback, --tk)")
    except Exception as exc:
        print(f"Tk not usable: {exc}")
    print(f"DISPLAY={os.environ.get('DISPLAY', '(not set)')}")


def main():
    if "--info" in sys.argv or "--version" in sys.argv:
        info()
        return
    want_tk = "--tk" in sys.argv or os.environ.get("PYDIFFIT_GUI", "").lower() == "tk"
    sys.argv = [a for a in sys.argv if a not in ("--tk", "--qt")]
    if not want_tk:
        try:
            import importlib

            importlib.import_module("PySide6")  # only checks availability
        except ImportError:
            print("PySide6 not found: starting the Tk interface "
                  "(install pyside6 for the Qt interface).", file=sys.stderr)
            want_tk = True
    if want_tk:
        from .gui import main as run
    else:
        from .gui_qt import main as run
    run()


if __name__ == "__main__":
    main()
