"""Experiments from a Bluesky database served by tiled, where there is no MongoDB
address to read from directly.

The fallback of database.py, as polartools.load_catalog falls back on a tiled
profile when no databroker catalogue has the name: a ``TiledRuns`` stands in for
the run-start collection, and the functions of database.py that read the
database hand over to it.  It gives the same rows and documents, as far as tiled
can: experiments are listed by ``distinct`` on the server plus the first and
last run of each (two small requests per experiment, not one aggregation), and
runs that record no experiment are not grouped by day.  Needs ``tiled[client]``
with ``bluesky-tiled-plugins`` (optional).  Only reads.
"""

TILED_PATH = "/raw"  # where the runs are, as polartools.load_catalog
K = "start."         # run metadata: the start document's keys, as start.<key>

TILED_HINT = (
    "Experiments from a tiled server need the 'tiled' client:\n\n"
    "    pip install \"tiled[client]\" bluesky-tiled-plugins"
)


def profile_names():
    """The tiled profiles of this computer (~/.config/tiled/profiles/*.yml, the
    environment's), [] without tiled."""
    try:
        from tiled.profiles import list_profiles
        return list(list_profiles())
    except Exception:  # no tiled, unreadable profile file
        return []


class TiledRuns:
    """The runs of a tiled catalogue, read as database.py reads the MongoDB
    collections.  ``cat``: a catalogue node already open (tests), else the one
    of profile ``name``."""

    def __init__(self, name, cat=None):
        self.name = name
        if cat is None:
            try:
                from tiled.client import from_profile
            except ImportError as exc:
                raise RuntimeError(TILED_HINT) from exc
            cat = from_profile(name)
            try:
                cat = cat[TILED_PATH.strip("/")]
            except KeyError:
                pass  # the profile points at the runs themselves
        self.cat = cat

    # ------------------------------------------------------------- searching
    def search(self, since=None, until=None, **eq):
        """The runs started in [since, until) (epoch seconds) whose start
        documents have the values ``eq``."""
        from tiled.queries import Key

        node = self.cat
        if since is not None or until is not None:
            from bluesky_tiled_plugins.queries import TimeRange
            node = node.search(TimeRange(since=since, until=until))
        for k, v in eq.items():
            node = node.search(Key(K + k) == v)
        return node

    def experiments(self, since=None, until=None):
        """Rows as database.experiments' aggregation gives them (before
        experiment_row): one per experiment folder."""
        node = self.search(since, until)
        got = node.distinct(K + "experiment_path", counts=True)
        rows = []
        for p in (got.get("metadata") or {}).get(K + "experiment_path") or []:
            path = p.get("value")
            if not path:
                continue
            runs = self.search(since, until, experiment_path=path).values()
            first, last = runs.first().metadata["start"], runs[-1].metadata["start"]
            rows.append({"_id": {"name": last.get("experiment_name"), "path": path},
                         "runs": p.get("count") or 0,
                         "first": first.get("time"), "last": last.get("time"),
                         "scan_lo": first.get("scan_id"), "scan_hi": last.get("scan_id"),
                         "esaf": last.get("esaf_id"), "proposal": last.get("proposal_id"),
                         "samples": [first.get("sample"), last.get("sample")]})
        return rows

    def runs(self, path, name=None, since=None, fields=None):
        """(start document, stop document or None) of the runs of an experiment
        folder, oldest first; ``since``: only those started after.  One paged
        listing: the documents come with it."""
        eq = {"experiment_path": path}
        if name:
            eq["experiment_name"] = name
        out = []
        for run in self.search(since=since, **eq).values():
            md = run.metadata
            start = dict(md.get("start") or {})
            if since is not None and (start.get("time") or 0) <= since:
                continue  # TimeRange includes 'since'
            if fields:
                pr = (start.get("session_state") or {}).get("pr_setup") \
                    if isinstance(start.get("session_state"), dict) else None
                start = {k: start[k] for k in fields if k in start}
                if pr:  # as database.SESSION_FIELD: the phase retarder only
                    start["session_state"] = {"pr_setup": pr}
            out.append((start, md.get("stop") or None))
        out.sort(key=lambda r: r[0].get("time") or 0)
        return out

    # ------------------------------------------------------------- one run
    def _run(self, uid):
        return self.cat[uid]

    def stops(self, uids):
        """uid -> stop document of those runs that have ended."""
        out = {}
        for uid in uids:
            stop = self._run(uid).metadata.get("stop")
            if stop:
                out[uid] = stop
        return out

    def file_detectors(self, uids):
        """uid -> detectors whose primary-stream data are in files of their own."""
        out = {}
        for uid in uids:
            try:
                descs = self._run(uid)["primary"].metadata.get("descriptors") or []
            except KeyError:
                continue
            names = []
            for d in descs:
                for key in (d.get("data_keys") or {}).values():
                    n = key.get("object_name")
                    if key.get("external") and n and n not in names:
                        names.append(n)
            if names:
                out[uid] = names
        return out

    def stream(self, uid, name):
        """(seq_nums, {key: values}) of stream ``name``: the numeric scalar keys,
        as database.stream; ([], {}) without the stream."""
        try:
            ds = self._run(uid)[name].read()
        except KeyError:
            return [], {}
        cols = {}
        for k, v in ds.data_vars.items():
            if getattr(v, "ndim", 0) == 1 and v.dtype.kind in "iuf":
                cols[k] = [float(x) for x in v.values]
        seq = list(ds["seq_num"].values) if "seq_num" in ds else \
            list(range(1, len(next(iter(cols.values()), [])) + 1))
        return seq, cols

    def progress(self, uid):
        """(points measured so far, stop document or None) of a running run."""
        run = self._run(uid)
        stop = run.metadata.get("stop") or None
        if stop:
            return (stop.get("num_events") or {}).get("primary", 0), stop
        seq, _cols = self.stream(uid, "primary")
        return len(seq), None
