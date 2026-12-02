"""Start pydiffit (Qt interface, PySide6).

    python -m pydiffit [file or folder]
    python -m pydiffit --info                  version, Python, Qt and display checks
    python -m pydiffit --run p63.json DATA [--scans 1,20,1] [--out DIR]
                                               run a saved procedure without a window
    python -m pydiffit --install-desktop       Linux: application menu entry and icon
    python -m pydiffit --uninstall-desktop     Linux: remove them again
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
    if sys.platform.startswith("linux"):
        print(f"WAYLAND_DISPLAY={os.environ.get('WAYLAND_DISPLAY', '(not set)')}  "
              f"QT_QPA_PLATFORM={os.environ.get('QT_QPA_PLATFORM', '(not set)')}")
        hints = linux_display_problems()
        print("\n".join(hints) if hints else "Display checks: OK")


def linux_display_problems(env=None, find_library=None):
    """Hints for the usual reasons why Qt does not start on Linux, before Qt aborts
    with 'Could not load the Qt platform plugin ...'."""
    import ctypes.util

    env = os.environ if env is None else env
    find_library = find_library or ctypes.util.find_library
    platform = env.get("QT_QPA_PLATFORM", "")
    if platform.startswith(("offscreen", "minimal", "vnc")):
        return []
    hints = []
    if not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        hints.append("No display (DISPLAY and WAYLAND_DISPLAY are not set): start pydiffit in "
                     "a desktop session, or log in with 'ssh -X' (or -Y).")
    elif env.get("DISPLAY") and (platform.startswith("xcb") or not env.get("WAYLAND_DISPLAY")):
        conda_lib = os.path.join(sys.prefix, "lib", "libxcb-cursor.so.0")
        if not find_library("xcb-cursor") and not os.path.exists(conda_lib):
            hints.append("libxcb-cursor is missing, which Qt 6.5 or newer needs for X11: "
                         "'sudo apt install libxcb-cursor0' (Debian/Ubuntu), 'sudo dnf install "
                         "xcb-util-cursor' (RHEL/Fedora), or in the conda environment "
                         "'conda install -c conda-forge xcb-util-cursor'.")
    return hints


DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=pydiffit
GenericName=Peak fitting
Comment=Peak fitting of diffraction scans (DIFFIT)
Exec=env PYTHONPATH="{root}" "{python}" -m pydiffit %f
Icon=pydiffit
Terminal=false
Categories=Science;Physics;Education;
StartupWMClass=pydiffit
"""


def desktop_paths(data_home=None):
    data_home = data_home or os.environ.get("XDG_DATA_HOME") or \
        os.path.expanduser("~/.local/share")
    return (os.path.join(data_home, "applications", "pydiffit.desktop"),
            os.path.join(data_home, "icons", "hicolor", "512x512", "apps", "pydiffit.png"))


def install_desktop(data_home=None, platform=None, uninstall=False):
    """Linux: application menu entry (freedesktop .desktop file) and icon for the
    current user.  The entry starts pydiffit with this Python and this source
    folder, so it also works from a conda environment or a git checkout."""
    import shutil
    import subprocess

    if not (platform or sys.platform).startswith("linux"):
        print("--install-desktop is for Linux desktops (GNOME, KDE, Xfce, ...).")
        return 1
    entry, icon = desktop_paths(data_home)
    if uninstall:
        for p in (entry, icon):
            if os.path.exists(p):
                os.remove(p)
                print(f"removed {p}")
        return 0
    pkg = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.dirname(entry), exist_ok=True)
    os.makedirs(os.path.dirname(icon), exist_ok=True)
    shutil.copyfile(os.path.join(pkg, "icon.png"), icon)
    with open(entry, "w") as f:
        f.write(DESKTOP_ENTRY.format(root=os.path.dirname(pkg), python=sys.executable))
    for cmd in (["update-desktop-database", os.path.dirname(entry)],
                ["gtk-update-icon-cache", "-q", "-t", os.path.dirname(os.path.dirname(
                    os.path.dirname(os.path.dirname(icon))))]):
        try:  # refresh the menus where the tools exist; harmless otherwise
            subprocess.run(cmd, check=False, capture_output=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            pass
    print(f"Installed {entry}\nand {icon}.\npydiffit is now in the application menu "
          "(log out and in if it does not show up yet).")
    return 0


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
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        from .procedure import run_cli

        sys.exit(run_cli(sys.argv[2:]))
    if "--install-desktop" in sys.argv or "--uninstall-desktop" in sys.argv:
        sys.exit(install_desktop(uninstall="--uninstall-desktop" in sys.argv))
    try:
        import importlib

        importlib.import_module("PySide6")  # only checks availability
    except ImportError:
        sys.exit("pydiffit needs PySide6 (Qt): conda install -c conda-forge pyside6, "
                 "or python -m pip install PySide6.  Details: pydiffit --info")
    if sys.platform.startswith("linux"):
        for hint in linux_display_problems():  # shown before Qt may abort
            print("pydiffit: " + hint, file=sys.stderr)
    set_macos_app_name()
    from .gui_qt import main as run

    run()


if __name__ == "__main__":
    main()
