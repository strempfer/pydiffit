"""Scans from the beamline's Bluesky database (mixin of core.Core).

File > Open experiment from database lists the experiments of a time span
(database.experiments) and opens the one chosen: its folder, when this computer
sees it, else its runs straight from the database (database.LazyDBScan) -- the
counters, detector statistics, motors and the baseline, all a fit needs; only
the detector images stay in their files.  Reload and Follow new scans then ask
the database instead of the folder.
"""

import os
import time

from . import database

DB_RETRY_S = 30  # Follow: after a failed read, the database is asked again only after this
from .common import END, messagebox


class DatabaseMixin:
    """State: ``db_source`` -- None, or {"catalog", "path", "name"} of the
    experiment folder shown from the database (``path`` is then also self.path,
    the folder the runs were written to)."""

    def db_collection(self, catalog=None):
        """The run-start collection of the catalogue, connected once and kept
        (pymongo connects lazily and reconnects by itself).  RuntimeError with
        what to do if that is not possible."""
        catalog = catalog or self.db_catalog()
        if not catalog:
            raise RuntimeError(database.no_catalog_text())
        cache = self.__dict__.setdefault("_db_collections", {})
        if catalog not in cache:
            cache[catalog] = database.run_starts(catalog)
        return cache[catalog]

    def db_failed(self, exc):
        """Follow could not read the database: leave it alone for DB_RETRY_S, as
        every attempt waits for the connection timeout with the window frozen."""
        self._db_down_until = time.monotonic() + DB_RETRY_S
        self.set_status(f"Follow: {exc}  (next try in {DB_RETRY_S} s)")

    def db_waiting(self):
        """True while Follow leaves an unreachable database alone (db_failed);
        the status says how long."""
        left = self.__dict__.get("_db_down_until", 0) - time.monotonic()
        if left <= 0:
            return False
        self.set_status(f"Follow: the database is not reachable, next try in {left:.0f} s")
        return True

    def db_catalog(self):
        """The catalogue chosen last, else POLAR's, else the first there is."""
        return database.default_catalog(self.settings.get("database_catalog"))

    def database_experiments(self, days, catalog=None):
        """Rows of the experiments with runs in the past ``days`` (None: all)."""
        return database.experiments(self.db_collection(catalog), since=database.since_for(days))

    def ask_open_database(self):
        """List the experiments of the database and open the one chosen (the GUI
        provides choose_experiment)."""
        if not database.catalog_names():
            messagebox.showerror("Open experiment from database", database.no_catalog_text())
            return
        got = self.choose_experiment()
        if got:
            path, name, from_db, catalog = got
            self.open_experiment(path, name, from_db=from_db, catalog=catalog)

    def choose_experiment(self):
        """GUI hook: (experiment path, name, from_db, catalogue) chosen by the
        user, or None."""
        return None

    def open_experiment(self, path, name=None, from_db=None, select_path=None,
                        select_name=None, quiet=False, catalog=None):
        """Open an experiment folder: its runs from the database (from_db True),
        or from its files when this computer sees the folder (from_db False:
        only so).  None: as chosen last in the dialog -- the database unless
        'folder if reachable' was chosen, then the files where reachable."""
        if from_db is None:
            from_db = self.settings.get("database_open_from") != "folder" or None
        if not from_db and not path.startswith(database.DAY) and os.path.isdir(path):
            self.open_folder(path, select_path=select_path, select_name=select_name,
                             quiet=quiet)
            return
        if from_db is False:
            msg = f"{path}\n\nis not reachable from this computer."
            if quiet:
                self.set_status(msg.replace("\n\n", " "))
            else:
                messagebox.showerror("Open experiment", msg)
            return
        catalog = catalog or self.db_catalog()
        try:
            scans = database.experiment_scans(self.db_collection(catalog), path, name)
        except RuntimeError as exc:
            if not path.startswith(database.DAY) and os.path.isdir(path):
                # the database is down, but the folder is here: its files instead
                self.open_folder(path, select_path=select_path, select_name=select_name,
                                 quiet=quiet)
                first = str(exc).splitlines()[0]
                self.set_status(f"{first}  -- opened the folder's files instead")
                return
            if quiet:
                self.set_status(f"Database: {exc}")
            else:
                messagebox.showerror("Open experiment from database", str(exc))
            return
        self._db_down_until = 0  # answered: Follow may ask it again
        if not scans:
            if not quiet:
                messagebox.showinfo("Open experiment from database",
                                    f"No runs of\n{path}\nin the database.")
            return
        name = name or scans[-1].start.get("experiment_name") or ""
        idx = len(scans) - 1  # newest scan by default
        stem = select_name.split()[0] if select_name else None
        for i, sc in enumerate(scans):
            if (select_path and sc.path == select_path) or \
                    (not select_path and stem and sc.name.split()[0] == stem):
                idx = i
                break
        old = getattr(self, "db_source", None)
        reloading = (select_path or select_name) is not None and old is not None \
            and old.get("path") == path
        self._fill_gen = getattr(self, "_fill_gen", 0) + 1  # stops a folder fill still running
        self.folder_mode = True  # one scan per run, as one per file
        self.db_source = {"catalog": catalog, "path": path, "name": name}
        self.settings["database_catalog"] = catalog
        self.remember("database", path, catalog)
        if path.startswith(database.DAY):
            label = f"runs of {path[len(database.DAY):]}  ({catalog})"
        else:
            label = f"{name}: {os.path.basename(path.rstrip('/'))}/  ({catalog})"
        self.set_scans(path, scans, label, idx, reset=not reloading)
        running = sum(not s.done for s in scans)
        what = f"{path[len(database.DAY):]} (no experiment)" if path.startswith(database.DAY) \
            else path
        self.set_status(f"{len(scans)} runs of {what} from {catalog}"
                        + (f"; {running} still running" if running else "")
                        + "  (detector images are only in the files)")

    def reload_database(self, quiet=False):
        sel = self.lst.curselection()
        cur = self.scans[sel[0]] if sel else None
        src = self.db_source
        self.open_experiment(src["path"], src.get("name"), from_db=True, quiet=quiet,
                             catalog=src.get("catalog"),
                             select_path=getattr(cur, "path", None),
                             select_name=getattr(cur, "name", None))

    def update_database(self):
        """Follow new scans from the database: runs started since the newest one
        listed -- also while they are going, shown point by point (follow_live) --
        and those listed as running that have ended (they take their final name,
        with all their points, and count as new: shown, and fitted with 'fit +
        add').  Returns True if anything changed."""
        src = self.db_source
        try:
            coll = self.db_collection(src.get("catalog"))
        except RuntimeError as exc:
            self.db_failed(exc)
            return False
        listed = [s for s in self.scans if isinstance(s, database.LazyDBScan)]
        last = max((s.start.get("time") or 0 for s in listed), default=None)
        changed = False
        try:
            running = {s.uid: i for i, s in enumerate(self.scans)
                       if isinstance(s, database.LazyDBScan) and not s.done}
            gone = []
            for uid, stop in database.stopped(coll, list(running)).items():
                i = running[uid]
                if database.without_points(stop):  # ended without a point: left out
                    gone.append(i)
                    continue
                new = self.scans[i].ended(stop)
                self.scans[i] = new
                self.lst.set_text(i, new.name)
                self.mark_frames(i, new)
                changed = True
            for i in sorted(gone, reverse=True):  # as resolve_scan drops a non-scan file
                del self.scans[i]
                self.lst.remove(i)
                changed = True
            # runs started since the newest listed, also those still going: they
            # are shown as they are measured (follow_live), fitted when they end
            known = {s.uid for s in listed}
            for sc in database.experiment_scans(coll, src["path"], src.get("name"), since=last):
                if sc.uid not in known:
                    self.scans.append(sc)
                    self.lst.insert(END, sc.name)
                    self.mark_frames(END, sc)
                    changed = True
        except RuntimeError as exc:
            self.db_failed(exc)
        return changed
