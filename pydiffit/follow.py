"""Follow new scans during an experiment (mixin of core.Core)."""

import os

from .common import END
from .readers import EMPTY, PendingScan, list_scan_files

FOLLOW_TICK_BEATS = 3  # new scans looked for every 3rd beat (3 s); the scan shown every beat


def _key(scan):
    return scan.name, getattr(scan, "path", None)


def _signature(path):
    try:
        st = os.stat(path)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


RETRY_TICKS = 10  # a new file that cannot be read yet: tries after its last change


class FollowMixin:
    """The GUI calls follow_tick every few seconds while Follow new scans is on.

    Scan folder: only the file names are compared (one directory listing, no file
    opened; works on NFS, where file-system notifications miss writes from other
    hosts); new files are read, and files that had no data yet are read again when
    they changed.  Single file: its time and size are compared and it is reloaded
    when they change."""

    def file_signature(self):
        try:
            st = os.stat(self.path)
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def update_folder(self):
        """New files of the scan folder into the list, files without data read again
        if they changed.  Returns True if anything changed."""
        try:
            names = list_scan_files(self.path)
        except OSError as exc:
            self.set_status(f"Follow: cannot read {self.path}: {exc}")
            return False
        listed = getattr(self, "_listed_names", set())
        added = [n for n in names if n not in listed]
        self._listed_names = set(names)
        retry = self.__dict__.setdefault("_follow_retry", {})  # path: (signature, tries)
        changed = False
        for path in [os.path.join(self.path, fn) for fn in added] + list(retry):
            sig = _signature(path)
            old = retry.pop(path, None)
            if old is not None:
                if sig is None:
                    continue  # deleted
                tries = 0 if sig != old[0] else old[1] + 1
                if sig == old[0] and tries > RETRY_TICKS:
                    continue  # unchanged for a while and still unreadable: no scan file
                getattr(self, "_scan_cache", {}).pop(path, None)
            else:
                tries = 0
            self.scans.append(PendingScan(path))
            self.lst.insert(END, self.scans[-1].name)
            self.mark_frames(END, self.scans[-1])
            n = len(self.scans)
            if not self.resolve_scan(n - 1) and len(self.scans) < n:
                # unreadable for now (being written, locked): try again on the next ticks
                retry[path] = (sig, tries)
            else:
                changed = True
        for i in range(len(self.scans) - 1, -1, -1):
            sc = self.scans[i]
            if getattr(sc, "empty", False) and self.cached_scans(sc.path) != EMPTY:
                changed |= self.resolve_scan(i, retry=True)  # written since: read again
        return changed

    def follow_heartbeat(self):
        """Called by the GUI every second while Follow new scans is on: the scan
        shown is brought up to date every time (follow_live), new scans are
        looked for every FOLLOW_TICK_BEATS-th time (follow_tick)."""
        if getattr(self, "db_source", None) and self.db_waiting():
            return  # the database did not answer: not asked again for a while
        n = self.__dict__.get("_beats", 0) + 1
        self._beats = n
        if n % FOLLOW_TICK_BEATS == 0:
            self.follow_tick()
        else:
            self.follow_live()

    def follow_live(self):
        """The scan shown, brought up to date: from the database a run still
        going gets its new points; from a folder a file that changed on disk is
        read again.  Columns, fit range and model stay; nothing is fitted."""
        scan = self.scan
        if scan is None or not self.path:
            return
        i = next((k for k, s in enumerate(self.scans) if s is scan), None)
        if i is None:
            return
        if getattr(self, "db_source", None):
            if getattr(scan, "done", True) or not hasattr(scan, "progress"):
                return
            try:
                n, stop = scan.progress()
            except Exception as exc:  # connection lost: tried again after a while
                self.db_failed(exc)
                return
            if stop is not None:
                self.follow_tick()  # it has ended: in its final place, fitted if asked
                return
            if n and n != scan.points():
                scan.forget()
                scan.relabel(n)
                self.lst.set_text(i, scan.name)
                self.refresh_shown()
        elif self.folder_mode and getattr(scan, "path", None):
            sig = _signature(scan.path)
            ref = getattr(self, "_live_sig", None)
            self._live_sig = (scan.path, sig)
            if ref is None or ref[0] != scan.path or sig is None or sig == ref[1]:
                return  # first look at this file, or unchanged
            getattr(self, "_scan_cache", {}).pop(scan.path, None)
            if getattr(scan, "pending", False):
                if self.resolve_scan(i, retry=True):  # its first data
                    self.refresh_shown(new=self.scans[i])
                return
            got = self.read_scan_file(scan.path)
            same = [s for s in got if s.name.split()[0] == scan.name.split()[0]] \
                if isinstance(got, list) else []
            if same:
                self.scans[i] = same[0]
                self.lst.set_text(i, same[0].name)
                self.refresh_shown(new=same[0])

    def refresh_shown(self, new=None):
        """Show the scan in the list again with its data read anew, as the same
        scan: columns, fit range, removed points and model stay, no auto fit."""
        if new is not None:
            self.scan = new
        self._no_auto = True
        try:
            self.select_scan()
        finally:
            self._no_auto = False

    def follow_tick(self):
        """Show the newest new scan and, with 'fit + add', fit it and add it to the
        batch results: estimated first with 'auto estimate' (or without a model),
        else fitted from the current model."""
        if not self.path:
            return
        before = {_key(s) for s in self.scans if not getattr(s, "pending", False)}
        if getattr(self, "db_source", None):
            if not self.update_database():
                return
        elif self.folder_mode:
            if not self.update_folder():
                return
        else:
            sig = self.file_signature()
            if sig is None or sig == getattr(self, "_follow_sig", None):
                return
            first = getattr(self, "_follow_sig", None) is None
            self._follow_sig = sig
            if first:  # just switched on: the current state is the reference
                return
            self.reload(quiet=True)
        new = [i for i, s in enumerate(self.scans)
               if not getattr(s, "pending", False) and _key(s) not in before]
        if not new:
            return
        self._no_auto = bool(self.var_follow_fit.get())  # fitted below instead
        try:
            self.show_scan_index(new[-1])
        finally:
            self._no_auto = False
        msg = f"New scan {self.scan.name}"
        if not getattr(self.scan, "done", True):  # a run still going: shown live
            if self.x is None:
                msg += ": no points yet"
            if self.var_follow_fit.get():
                msg += ("; " if self.x is None else ": ") + \
                    "shown as it is measured, fitted and added when it ends"
        elif self.var_follow_fit.get() and self.x is not None:
            if self.var_auto_est.get() or not self.model.peaks:
                self.estimate(quiet=True)
            res = self.do_fit(quiet=True) if self.model.peaks else None
            if res is not None and res.success:
                self.add_to_results()
                msg += f": fitted (chi2_red = {res.redchi:.3g}) and added to the batch results"
            else:
                msg += ": fit failed, not added"
        self.set_status(msg)

    def follow_changed(self, on):
        """Follow switched on or off: the current state is the reference."""
        self._follow_retry = {}
        self._live_sig = None
        self._beats = 0
        self._follow_sig = self.file_signature() if on and self.path and not self.folder_mode \
            else None
