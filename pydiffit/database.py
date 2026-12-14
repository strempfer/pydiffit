"""Experiments from a Bluesky database (MongoDB): their folders, or their runs.

Every run's start document at 4-ID POLAR records the experiment it belongs to
(``experiment_name``, ``experiment_path``) and the master file the scan wrote
(``master_file_path``).  So the database serves as an index: one aggregation,
grouped on the server by experiment folder, lists the experiments of a time
span -- 0.03 s for the 2863 runs of a month, 0.3 s for all 58 577 since 2022.
Runs that record no experiment -- other beamlines, and POLAR's before 2025-04
-- are grouped by the day they were taken instead (``day:YYYY-MM-DD``).  The
runs themselves are read as scans (LazyDBScan) where their files are out of
reach.

Any databroker catalogue of the normalized MongoDB kind can be used: they are
listed from the catalogue files the beamline computers already have
(``~/.local/share/intake/*.yml``) and chosen by name; pydiffit itself never
stores an address.  It needs ``pymongo`` (optional), not databroker.  Only reads.
Where a beamline serves its runs through tiled instead, its tiled profiles are
offered too and read through tiledsource.TiledRuns.
"""

import os
import re
import sys
import time

from . import tiledsource
from .dichro import polarization_meta
from .tiledsource import TiledRuns

DEFAULT_CATALOG = "4id_polar"
CONNECT_TIMEOUT_MS = 5000

PYMONGO_HINT = (
    "Experiments from the database need the 'pymongo' package:\n\n"
    "    conda install -c conda-forge \"pymongo<4.17\"\n"
    "    (or: pip install \"pymongo<4.17\")\n\n"
    "Newer versions no longer talk to the beamline's MongoDB (4.2)."
)


def read_error(exc):
    """RuntimeError for a failed database read, with what to do where known."""
    text = f"The database could not be read: {exc}"
    if "wire version" in str(exc):  # pymongo too new for the server
        text += "\n\n" + PYMONGO_HINT.split(":", 1)[1].strip()
    return RuntimeError(text)


def catalog_files():
    """The databroker (intake) catalogue files, where databroker looks for them:
    the user's, then the environment's and the system's."""
    dirs = [os.path.join(os.path.expanduser("~"), ".local", "share", "intake"),
            os.path.join(sys.prefix, "share", "intake"),
            "/usr/local/share/intake", "/usr/share/intake"]
    dirs = [d for d in os.environ.get("INTAKE_PATH", "").split(os.pathsep) if d] + dirs
    out = []
    for d in dirs:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        out += [os.path.join(d, n) for n in names if n.endswith((".yml", ".yaml"))]
    return out


def catalog_names_in(text):
    """Names of the catalogues of a catalogue file's text that give a MongoDB
    address (``metadatastore_db``), in the order of the file."""
    out = []
    lines = text.splitlines()
    for line in lines:
        m = re.match(r"^(\s+)([\w.-]+)\s*:\s*$", line)
        if m and m.group(2) not in ("sources", "args", "metadata") \
                and catalog_uri(text, m.group(2)):
            out.append(m.group(2))
    return list(dict.fromkeys(out))


ENV_URI = "PYDIFFIT_MONGO_URI"


def catalog_names():
    """The catalogues there are to choose from: every MongoDB catalogue of the
    catalogue files, then the tiled profiles; or only the address in
    PYDIFFIT_MONGO_URI if that is set."""
    if os.environ.get(ENV_URI):
        return [ENV_URI]
    names = []
    for path in catalog_files():
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                names += catalog_names_in(f.read())
        except OSError:
            continue
    return list(dict.fromkeys(names + tiledsource.profile_names()))


def default_catalog(preferred=None):
    """The catalogue to start with: ``preferred`` (the last one chosen) if it is
    there, else POLAR's, else the first; None if there are none."""
    names = catalog_names()
    for name in (preferred, DEFAULT_CATALOG):
        if name and name in names:
            return name
    return names[0] if names else None


def catalog_uri(text, name=DEFAULT_CATALOG):
    """The ``metadatastore_db`` address of catalogue ``name`` in the text of a
    catalogue file, or None.

    Hand-parsed, as pydiffit does not depend on PyYAML: the entry is the line
    ``<name>:`` under ``sources:``, and its address the first uncommented
    ``metadatastore_db:`` indented below it, before the next entry.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r"^(\s+)" + re.escape(name) + r"\s*:\s*$", line)
        if not m:
            continue
        indent = len(m.group(1))
        for sub in lines[i + 1:]:
            if not sub.strip() or sub.lstrip().startswith("#"):
                continue
            if len(sub) - len(sub.lstrip()) <= indent:
                break  # the next entry
            key, sep, value = sub.strip().partition(":")
            if sep and key.strip() == "metadatastore_db":
                return value.strip().strip("'\"") or None
    return None


def find_uri(name=DEFAULT_CATALOG):
    """The address of catalogue ``name`` from the first catalogue file that has
    it (the environment variable PYDIFFIT_MONGO_URI first, for other setups)."""
    if os.environ.get(ENV_URI):
        return os.environ[ENV_URI]
    for path in catalog_files():
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                uri = catalog_uri(f.read(), name)
        except OSError:
            continue
        if uri:
            return uri
    return None


def no_catalog_text(name=None):
    """What to do when there is no (such) catalogue."""
    what = f"No databroker catalogue '{name}'" if name else "No databroker catalogue (MongoDB)"
    return (f"{what} found (looked in "
            f"{', '.join(catalog_files()) or 'no catalogue files'}).\n\n"
            "Beamline computers have their catalogues in ~/.local/share/intake/"
            "databroker_catalogs.yml: copy the entry of the beamline there (its "
            f"metadatastore_db address), or give the address in {ENV_URI}.  "
            "A beamline that serves its runs through tiled: put its tiled "
            "profile in ~/.config/tiled/profiles/.")


def run_starts(name=DEFAULT_CATALOG, uri=None):
    """The run-start collection of catalogue ``name`` (pymongo).  Raises
    RuntimeError with what to do when pymongo or the catalogue is missing or
    the database cannot be reached.  A tiled profile of that name, where no
    catalogue file gives a MongoDB address: a TiledRuns in its place."""
    uri = uri or find_uri(name)
    if not uri and name in tiledsource.profile_names():
        try:
            return TiledRuns(name)
        except RuntimeError:
            raise
        except Exception as exc:  # unreachable server, refused login, ...
            raise read_error(exc) from exc
    try:
        import pymongo
    except ImportError as exc:
        raise RuntimeError(PYMONGO_HINT) from exc
    if not uri:
        raise RuntimeError(no_catalog_text(name))
    try:
        client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=CONNECT_TIMEOUT_MS,
                                     connectTimeoutMS=CONNECT_TIMEOUT_MS)
    except Exception as exc:  # a malformed address: ValueError, ConfigurationError, ...
        raise read_error(exc) from exc
    try:
        db = client.get_default_database()
    except Exception:  # no database named in the address
        db = client[name]
    return db["run_start"]


def experiments(collection, since=None, until=None):
    """The experiments with runs between ``since`` and ``until`` (epoch
    seconds; None: open), newest first, as dicts: name, path, runs, first and
    last (epoch seconds), scan_lo, scan_hi, esaf, proposal, samples (up to a
    few).  Grouped by the database itself, so one round trip; only runs that
    record an experiment (from tiled: no rows by day)."""
    if isinstance(collection, TiledRuns):
        try:
            rows = collection.experiments(since, until)
        except Exception as exc:
            raise read_error(exc) from exc
        rows = [experiment_row(r) for r in rows]
        rows.sort(key=lambda r: r["last"] or 0, reverse=True)
        return rows
    match = {"experiment_name": {"$exists": True, "$nin": [None, ""]},
             "experiment_path": {"$exists": True, "$nin": [None, ""]}}
    if since is not None or until is not None:
        match["time"] = {}
        if since is not None:
            match["time"]["$gte"] = float(since)
        if until is not None:
            match["time"]["$lt"] = float(until)
    group = {"runs": {"$sum": 1},
             "first": {"$min": "$time"}, "last": {"$max": "$time"},
             "scan_lo": {"$min": "$scan_id"}, "scan_hi": {"$max": "$scan_id"},
             "esaf": {"$last": "$esaf_id"}, "proposal": {"$last": "$proposal_id"},
             "samples": {"$addToSet": "$sample"}}
    # runs without an experiment: one row per day (in the local time zone)
    loose = {"experiment_path": {"$in": [None, ""]}}
    if "time" in match:
        loose["time"] = match["time"]
    day = {"$dateToString": {"format": "%Y-%m-%d", "timezone": local_timezone(),
                             "date": {"$toDate": {"$multiply": ["$time", 1000]}}}}
    try:
        rows = list(collection.aggregate([
            {"$match": match},
            {"$group": {"_id": {"name": "$experiment_name", "path": "$experiment_path"},
                        **group}}]))
        days = list(collection.aggregate([
            {"$match": loose},
            {"$group": {"_id": day, **group}}]))
    except Exception as exc:  # unreachable server, refused login, ...
        raise read_error(exc) from exc
    for r in days:
        r["_id"] = {"name": None, "path": DAY + r["_id"]}
    rows = [experiment_row(r) for r in rows + days]
    rows.sort(key=lambda r: r["last"] or 0, reverse=True)
    return rows


DAY = "day:"  # 'path' of the runs of a day that record no experiment


def local_timezone():
    """This computer's time zone for the database to group days by: its tz
    database name where known (right also across daylight saving time), else
    the present UTC offset."""
    tz = os.environ.get("TZ", "").lstrip(":")
    if not tz:
        link = os.path.realpath("/etc/localtime")
        if "zoneinfo/" in link:
            tz = link.split("zoneinfo/", 1)[1]
    if tz and "/" in tz:
        return tz
    off = -(time.altzone if time.daylight and time.localtime().tm_isdst else time.timezone)
    return f"{'+' if off >= 0 else '-'}{abs(off) // 3600:02d}:{abs(off) % 3600 // 60:02d}"


def day_span(path):
    """(start, end) in epoch seconds of the local day ``day:YYYY-MM-DD``."""
    t0 = time.mktime(time.strptime(path[len(DAY):], "%Y-%m-%d"))
    t1 = time.mktime(time.strptime(time.strftime("%Y-%m-%d", time.localtime(t0 + 90000)),
                                   "%Y-%m-%d"))  # the next midnight, also at DST changes
    return t0, t1


def experiment_row(r):
    """One row of the aggregation as a flat dict (see experiments)."""
    samples = sorted({str(s) for s in (r.get("samples") or []) if s not in (None, "")})
    return {"name": r["_id"].get("name"), "path": r["_id"].get("path"),
            "runs": int(r.get("runs") or 0), "first": r.get("first"), "last": r.get("last"),
            "scan_lo": r.get("scan_lo"), "scan_hi": r.get("scan_hi"),
            "esaf": r.get("esaf"), "proposal": r.get("proposal"), "samples": samples}


# the time spans offered, in days (None: everything that records an experiment)
SPANS = (("past month", 31), ("past 3 months", 92), ("past year", 366), ("all", None))


def since_for(days, now=None):
    """Epoch seconds ``days`` back from ``now``, or None for no limit."""
    return None if days is None else (now if now is not None else time.time()) - days * 86400


# ---------------------------------------------------------------- runs as scans
# the fields of a run's start document the list needs (the rest stays on the server)
START_FIELDS = ("uid", "time", "scan_id", "plan_name", "motors", "detectors", "hints",
                "num_points", "master_file_path", "sample", "experiment_name",
                "experiment_path", "detectors_file_relative_path")
# (not plan_args: list scans keep all their positions there, 9 MB for 800 runs)
# of the session state only the phase retarder (the helicity of dichro scans), not
# the scan settings with their energy lists
SESSION_FIELD = "session_state.pr_setup"


class FolderListings(dict):
    """(folder) -> the set of file names in it, or None if there is no such
    folder; each folder listed once (os.scandir, no file opened), when first
    asked.  Shared by the runs of one listing of an experiment."""

    def names(self, folder):
        if folder not in self:
            try:
                with os.scandir(folder) as it:
                    self[folder] = {e.name for e in it}
            except OSError:
                self[folder] = None
        return self[folder]


def database_of(collection):
    """The database a run-start collection belongs to (a TiledRuns: itself)."""
    return collection if isinstance(collection, TiledRuns) else collection.database


def runs(collection, path, name=None, since=None):
    """The start documents of an experiment folder (its ``experiment_path``, as
    listed by ``experiments``; the name too if given), oldest first, with
    START_FIELDS only; ``since``: only runs started after (epoch seconds)."""
    if isinstance(collection, TiledRuns):
        if path.startswith(DAY):
            return []  # tiled lists no runs by day
        try:
            return [st for st, _sp in collection.runs(path, name, since, START_FIELDS)]
        except Exception as exc:
            raise read_error(exc) from exc
    if path.startswith(DAY):  # the runs of a day that record no experiment
        t0, t1 = day_span(path)
        query = {"experiment_path": {"$in": [None, ""]}, "time": {"$gte": t0, "$lt": t1}}
        if since is not None:
            query["time"]["$gt"] = float(since)
    else:
        query = {"experiment_path": path}
        if name:
            query["experiment_name"] = name
        if since is not None:
            query["time"] = {"$gt": float(since)}
    try:
        return list(collection.find(query, {k: 1 for k in START_FIELDS}
                                    | {SESSION_FIELD: 1, "_id": 0}, sort=[("time", 1)]))
    except Exception as exc:
        raise read_error(exc) from exc


def stops(db, uids):
    """uid -> stop document (exit_status, num_events) for those runs that ended."""
    if isinstance(db, TiledRuns):
        return db.stops(uids)
    out = {}
    for doc in db["run_stop"].find({"run_start": {"$in": list(uids)}},
                                   {"_id": 0, "run_start": 1, "exit_status": 1,
                                    "num_events": 1}):
        out[doc["run_start"]] = doc
    return out


def _number(v):
    """A scalar event value as float, None if it is no number (strings,
    references to external images, arrays, booleans)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def stream(db, uid, name):
    """The events of stream ``name`` of run ``uid``: (seq_nums, {key: values}) with
    the numeric scalar keys only, in measurement order; ([], {}) without events."""
    if isinstance(db, TiledRuns):
        return db.stream(uid, name)
    descs = [d["uid"] for d in db["event_descriptor"].find(
        {"run_start": uid, "name": name}, {"_id": 0, "uid": 1})]
    if not descs:
        return [], {}
    found = db["event"].find({"descriptor": {"$in": descs}},
                             {"_id": 0, "descriptor": 1, "seq_num": 1, "time": 1, "data": 1},
                             sort=[("time", 1)])
    # an event can be in the database twice (same descriptor and seq_num, seen in
    # Sohn_26-3 scan 52): once only, or every row after it moves by one -- and
    # the helicities of a dichro scan no longer come in groups
    seen, events = set(), []
    for ev in found:
        key = (ev.get("descriptor"), ev.get("seq_num"))
        if key[1] is not None and key in seen:
            continue
        seen.add(key)
        events.append(ev)
    keys = {}
    for ev in events:
        for k, v in ev["data"].items():
            if k not in keys and _number(v) is not None:
                keys[k] = None
    cols = {k: [] for k in keys}
    for ev in events:
        data = ev["data"]
        for k in keys:
            x = _number(data.get(k))
            cols[k].append(float("nan") if x is None else x)
    return [ev.get("seq_num") for ev in events], cols


def _hint_x(start):
    """The scanned motor of a run: its plot hint, else its first motor."""
    try:
        return str(start["hints"]["dimensions"][0][0][0])
    except (KeyError, IndexError, TypeError):
        motors = start.get("motors") or []
        return str(motors[0]) if motors else ""


def run_label(start, npts=None):
    """List label of a run, as for its master file: 'scan_000361  scan energy  (31 pts)'."""
    from .readers import short_label

    master = start.get("master_file_path") or ""
    stem = os.path.splitext(os.path.basename(master))[0].replace("_master", "") if master \
        else f"scan_{int(start.get('scan_id') or 0):06d}"
    num = start.get("num_points")
    try:
        num = int(num) if num else None
    except (TypeError, ValueError):
        num = None
    desc = short_label(start.get("plan_name") or "", _hint_x(start), npts=npts, num=num)
    return f"{stem}  {desc}".strip()


class LazyDBScan:
    """One run of the database as a scan, the counterpart of readers.LazyHDF5Scan.

    The list is made from the start documents alone; the data -- every numeric
    scalar of the primary stream, as the master file's columns, and the baseline
    as ``md:<name>`` metadata -- are read the first time ``columns`` or ``meta`` is
    used (a few ms).  Detector images are not in the database (only references to
    their files), so they stay where the files are.

    ``path`` is the run's master file, as for a scan read from its file, so names,
    sessions and batch results match either way; ``uid`` is the run.
    """

    def __init__(self, db, start, stop=None, file_detectors=(), files_here=False,
                 newest=True, listings=None):
        self.db = db
        self.start = start
        # detectors that wrote files of their own (images, spectra), as the run's
        # descriptor records them, and whether this computer sees the run's folder
        self.file_detectors = tuple(file_detectors)
        self.files_here = files_here
        self.listings = listings if listings is not None else FolderListings()
        self.uid = start["uid"]
        self.path = start.get("master_file_path") or f"db:{self.uid}"
        self.stop = stop
        npts = None
        if stop:
            npts = (stop.get("num_events") or {}).get("primary", 0)
        self.name = run_label(start, npts)
        # runs follow one another: only the newest of a folder can still be going;
        # an older one without an end was cut off (the acquisition stopped)
        self.cut_off = stop is None and not newest
        if stop is None:
            self.name += "  (no end recorded)" if self.cut_off else "  (running)"
        hints = start.get("hints") or {}
        dets = hints.get("detectors") or []
        self.default_x = _hint_x(start)
        self.default_y = str(dets[0]) if dets else ""
        self.default_mon = str(hints.get("monitor") or "")
        t = start.get("time")
        self._meta = {"plan_name": str(start.get("plan_name") or ""), "motor": self.default_x,
                      "scan_id": start.get("scan_id"), "uid": self.uid, "format": "database"}
        if t:
            self._meta["start_time"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))
        if start.get("sample"):
            self._meta["sample"] = str(start["sample"])
        self._meta.update(polarization_meta(hints, start.get("session_state"),
                                            start.get("num_points")))
        self._columns = None

    @property
    def done(self):
        """Ended, or cut off long ago: no more points to come."""
        return self.stop is not None or self.cut_off

    def ended(self, stop):
        """The same run once it has ended: its final name and all its points."""
        return LazyDBScan(self.db, self.start, stop, self.file_detectors, self.files_here,
                          listings=FolderListings())  # its detector file may be new

    def detector_file(self, det):
        """Where detector ``det`` of this run wrote its file, relative to the
        master's folder: as the start document says ('lamb/scan_000342.h5'), else
        as POLAR lays them out (the Vortex: 'vortex/scan_000465.h5')."""
        rel = (self.start.get("detectors_file_relative_path") or {}).get(det)
        if rel:
            return rel
        stem = os.path.splitext(os.path.basename(self.path))[0].replace("_master", "")
        return f"{det}/{stem}.h5"

    def detector_kinds(self):
        """(frames, spectra) as images.detector_kinds gives them from the master,
        here from the database: the detectors that wrote files, each counted if
        its file is on disk -- looked up in one listing of each detector folder,
        no file opened, so a list of hundreds of runs is coloured at once.  A
        detector whose folder is not there (another layout) counts as the
        database says.  Nothing where the files are out of reach, as the windows
        could not open them."""
        from .images import IGNORED_DETECTORS, SPECTRA_DETECTORS

        if not self.files_here:
            return False, False
        frames = spectra = False
        folder = os.path.dirname(self.path)
        for det in self.file_detectors:
            low = det.lower()
            if low.startswith(IGNORED_DETECTORS):
                continue
            rel = self.detector_file(det)
            names = self.listings.names(os.path.join(folder, os.path.dirname(rel)))
            if names is not None and os.path.basename(rel) not in names:
                continue  # not (yet) on disk
            if low.startswith(SPECTRA_DETECTORS):
                spectra = True
            else:
                frames = True
        return frames, spectra

    def _load(self):
        import numpy as np

        from .readers import BASELINE_TEMP

        try:
            _seq, cols = stream(self.db, self.uid, "primary")
            _seq, base = stream(self.db, self.uid, "baseline")
        except Exception as exc:  # connection lost: no data now, Reload tries again
            self._meta["error"] = str(read_error(exc))
            self._columns = {}
            return
        self._meta.pop("error", None)
        # in the order of the master file's columns (h5py lists them by name), so
        # the drop-downs, and the first and last column as fallbacks, are the same
        cols = {k: np.asarray(cols[k], float) for k in sorted(cols)}
        for k, vals in base.items():
            if k.endswith("setpoint") or not vals:
                continue
            v0, v1 = vals[0], vals[-1]
            self._meta[f"md:{k}"] = (v0 + v1) / 2
            self._meta[f"md:{k}_err"] = abs(v1 - v0) / 2
            if BASELINE_TEMP.search(k) and not re.search(r"heater|range|power", k, re.I) \
                    and (v0 or v1):
                self._meta[f"T_{k} (baseline)"] = (v0 + v1) / 2
                self._meta[f"T_{k} (baseline)_err"] = abs(v1 - v0) / 2
        self._columns = cols
        if self.default_x not in cols and cols:
            self.default_x = next(iter(cols))
        if self.default_y not in cols and cols:
            self.default_y = list(cols)[-1]
        if self.default_mon and self.default_mon not in cols:
            self.default_mon = ""

    def points(self):
        """Points read so far (0 before the data are read)."""
        cols = self._columns or {}
        return len(next(iter(cols.values()))) if cols else 0

    def progress(self):
        """(points measured so far, stop document or None) of a running run:
        two small queries, for following it point by point."""
        db = self.db
        if isinstance(db, TiledRuns):
            return db.progress(self.uid)
        if not hasattr(self, "_descs"):
            self._descs = [d["uid"] for d in db["event_descriptor"].find(
                {"run_start": self.uid, "name": "primary"}, {"_id": 0, "uid": 1})]
        if not self._descs:  # the stream starts with the first point
            del self._descs
            n = 0
        else:
            n = db["event"].count_documents({"descriptor": {"$in": self._descs}})
        stop = db["run_stop"].find_one({"run_start": self.uid},
                                       {"_id": 0, "run_start": 1, "exit_status": 1,
                                        "num_events": 1})
        return n, stop

    def relabel(self, npts):
        """The list label of a running run with the points measured so far."""
        self.name = run_label(self.start, npts) + "  (running)"

    def forget(self):
        """Read the data again when next used (a run that was still going)."""
        self._columns = None

    @property
    def columns(self):
        if self._columns is None:
            self._load()
        return self._columns

    @property
    def meta(self):
        if self._columns is None:
            self._load()
        return self._meta

    def labels(self):
        return list(self.columns)


def experiment_scans(collection, path, name=None, since=None):
    """The runs of an experiment folder as LazyDBScans, oldest first (``since``:
    only those started after); runs that ended without points are left out."""
    starts = runs(collection, path, name, since)
    db = database_of(collection)
    uids = [s["uid"] for s in starts]
    try:
        ended = stops(db, uids) if starts else {}
        dets = file_detectors(db, uids) if starts else {}
    except Exception as exc:
        raise read_error(exc) from exc
    # whether this computer sees the folders: once per folder, not per run
    here = {}
    for s in starts:
        folder = os.path.dirname(s.get("master_file_path") or "")
        if folder not in here:
            here[folder] = bool(folder) and os.path.isdir(folder)
    last = starts[-1]["uid"] if starts else None
    listings = FolderListings()
    return [LazyDBScan(db, s, ended.get(s["uid"]), dets.get(s["uid"], ()),
                       here[os.path.dirname(s.get("master_file_path") or "")],
                       newest=s["uid"] == last, listings=listings)
            for s in starts if not without_points(ended.get(s["uid"]))]


def without_points(stop):
    """True for a run that ended without a single point (aborted at once, failed):
    left out, as a scan file without data is from a folder."""
    return stop is not None and not (stop.get("num_events") or {}).get("primary")


def file_detectors(db, uids):
    """uid -> the detectors (object names) whose data the run's primary stream
    keeps in files of their own (``external`` in the descriptor: images,
    spectra).  One aggregation for all runs, the names picked out on the server
    (0.4 s for 450 runs)."""
    if isinstance(db, TiledRuns):
        return db.file_detectors(uids)
    out = {}
    for doc in db["event_descriptor"].aggregate([
            {"$match": {"run_start": {"$in": list(uids)}, "name": "primary"}},
            {"$project": {"_id": 0, "run_start": 1, "ext": {"$map": {
                "input": {"$filter": {"input": {"$objectToArray": "$data_keys"},
                                      "cond": {"$gt": ["$$this.v.external", None]}}},
                "in": "$$this.v.object_name"}}}}]):
        names = out.setdefault(doc["run_start"], [])
        names += [n for n in doc.get("ext") or [] if n and n not in names]
    return out


def stopped(collection, uids):
    """uid -> stop document of those of ``uids`` that have ended since."""
    try:
        return stops(database_of(collection), uids) if uids else {}
    except Exception as exc:
        raise read_error(exc) from exc
