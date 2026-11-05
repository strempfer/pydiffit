"""Start pydiffit (Qt interface, PySide6).

    python -m pydiffit [file or folder]
    python -m pydiffit --info                  version, Python and Qt (no window)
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

        print(f"PySide6 {PySide6.__version__}: OK")
    except Exception as exc:  # ImportError or missing system libraries
        print(f"PySide6 not usable: {exc}")
    print(f"DISPLAY={os.environ.get('DISPLAY', '(not set)')}")


def set_macos_app_name(name="pydiffit"):
    """Show `name` instead of "Python" in the macOS menu bar.

    Must run before the QApplication is created.
    """
    if sys.platform != "darwin":
        return
    try:
        import ctypes
        import ctypes.util

        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        msg = objc.objc_msgSend
        msg.restype = ctypes.c_void_p

        def send(obj, sel, *args):
            msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_void_p] * len(args)
            return msg(obj, objc.sel_registerName(sel), *args)

        def nsstr(text):
            msg.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
            return msg(objc.objc_getClass(b"NSString"),
                       objc.sel_registerName(b"stringWithUTF8String:"), text.encode())

        bundle = send(objc.objc_getClass(b"NSBundle"), b"mainBundle")
        info = send(bundle, b"localizedInfoDictionary") or send(bundle, b"infoDictionary")
        if info:
            send(info, b"setObject:forKey:", nsstr(name), nsstr("CFBundleName"))
    except Exception:  # cosmetic only; never block startup
        pass


def main():
    if "--info" in sys.argv or "--version" in sys.argv:
        info()
        return
    try:
        import importlib

        importlib.import_module("PySide6")  # only checks availability
    except ImportError:
        sys.exit("pydiffit needs PySide6 (Qt): conda install -c conda-forge pyside6, "
                 "or python -m pip install PySide6.  Details: pydiffit --info")
    set_macos_app_name()
    from .gui_qt import main as run

    run()


if __name__ == "__main__":
    main()
