"""Area-detector frames beside a Bluesky scan, and ROI sums made from them.

A POLAR / Bluesky ``*_master.hdf`` holds the scalar channels of a scan but not
the area-detector frames.  Those go to a file of their own in a per-detector
subdirectory -- ``<dir>/eiger/scan_000310.h5`` beside ``<dir>/scan_000310_master.hdf``
-- and the master keeps only what the EPICS stats plugins reduced them to while
the scan ran (``eiger_stats1_total`` and friends).  The ROI those numbers were
summed over is chosen at the beamline and is recorded nowhere, so a scan whose
ROI was wrong can only be put right by going back to the frames.

What this module reads
  * ``entry/data/data`` in the detector file: ``(n_frames, ny, nx)``, indexed
    ``frame[y, x]``.  Checked against the beam centre and against an ROI
    recovered from the stats plugins, both of which land where they should only
    in this order.  (The 4-ID scan viewer's image_viewer.py documents the
    opposite, ``[frame, x, y]``; for these files that is wrong.)
  * ``entry/instrument/NDAttributes/BeamCenterX`` / ``BeamCenterY``, which give
    the default ROI centre -- on the scans checked it coincides with the centre
    of the ROI the beamline itself summed over.
  * ``entry/data/rois``, the rectangles a writer saved, when there are any.

The frames are compressed with bitshuffle/LZ4 (HDF5 filter 32008), which h5py
cannot decode on its own: hdf5plugin has to be imported first, or
HDF5_PLUGIN_PATH has to name a directory holding the filter.  Without either,
h5py raises OSError naming a plugin directory, which on its own says nothing
about what is missing -- hence register_filters() and PLUGIN_HINT below.

Pixels the detector could not measure (module gaps, masked pixels) are written
as negative values; they are clipped to zero before summing, or one gap crossing
the ROI swamps the signal.
"""

import os

import numpy as np

# same reason as in readers.py: read files the acquisition still has open
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

# --------------------------------------------------------------- HDF5 paths
IMAGE_DATA_PATH = "entry/data/data"
ROI_GROUP_PATH = "entry/data/rois"
BEAM_CENTER_X_PATH = "entry/instrument/NDAttributes/BeamCenterX"
BEAM_CENTER_Y_PATH = "entry/instrument/NDAttributes/BeamCenterY"
EXTERNALS_PATH = "entry/externals"
DETECTORS_FILE_PATH = "entry/instrument/bluesky/metadata/detectors_file_relative_path"
PVA_STREAMING_PATH = "entry/instrument/bluesky/metadata/pva_streaming"
# Both writers record their file in a "name: value" block.  The pvapy consumer
# labels its line "file_name"; an areaDetector writer labels each line with the
# detector's own name, so there the first line simply wins.
RECORDED_IMAGE_SOURCES = ((PVA_STREAMING_PATH, "file_name"), (DETECTORS_FILE_PATH, None))

DEFAULT_ROI_WIDTH = 20  # pixels, the width the ROI starts at

# A frame is one chunk, so a crop is no cheaper to read than the whole frame;
# what the crop buys is holding the stack in memory, which the whole frames are
# far too big for (a 62-frame Eiger stack is 271 MB as int32, and 716 MB is not
# unusual).  256 x 256 over 62 frames is 16 MB.
CROP_SIZE = 256

PLUGIN_HINT = (
    "The detector frames are compressed (bitshuffle/LZ4) and could not be decoded.\n\n"
    "This needs the 'hdf5plugin' package importable in the Python running pydiffit:\n\n"
    "    conda install -c conda-forge hdf5plugin\n"
    "    (or: pip install hdf5plugin)\n\n"
    "Alternatively set HDF5_PLUGIN_PATH to a directory holding the HDF5 filter "
    "libraries (libh5bshuf.so and friends)."
)


def register_filters():
    """Make the compression filters available, and say whether there are any.

    Importing hdf5plugin is what registers blosc/LZ4/bitshuffle with the HDF5
    library; the module is never used by name.  A directory in HDF5_PLUGIN_PATH
    does the same job, so that counts as having them too.

    Never raises.  Not every detector file is compressed -- an uncompressed one
    reads perfectly well without any of this -- so whether the filters are here
    is only worth knowing once a read has actually failed.
    """
    try:
        import hdf5plugin  # noqa: F401
        return True
    except ImportError:
        pass
    return any(d and os.path.isdir(d)
               for d in (os.environ.get("HDF5_PLUGIN_PATH") or "").split(os.pathsep))


# ------------------------------------------------- finding the detector file
def _decode(value):
    """An h5py scalar that may be bytes or a 0-d array, as text."""
    value = np.asarray(value).reshape(-1)
    if value.size == 0:
        return ""
    item = value[0]
    return item.decode(errors="replace") if isinstance(item, bytes) else str(item)


def _block_value(text, key):
    """The value ``key`` carries in a 'name: value' block, or the first line's.

    Hand-parsed; pydiffit does not depend on PyYAML for the handful of metadata
    blocks it reads.  An empty value counts as no value: a scan that wrote no
    frames records the literal '{}', which has no colon at all, but a truncated
    'eiger:' would otherwise yield an empty relative path, and joining that to
    the master's directory gives the directory rather than a file.
    """
    for line in text.splitlines():
        name, sep, value = line.partition(":")
        if not sep:
            continue
        if key is not None and name.strip() != key:
            continue
        found = value.strip().strip("'\"")
        if found:
            return found
    return None


def _external_link_targets(f):
    """Files the entry/externals group links to, as written in the link."""
    import h5py

    group = f.get(EXTERNALS_PATH)
    if not isinstance(group, h5py.Group):
        return []
    found = []
    for name in group:
        try:
            link = group.get(name, getlink=True)
        except Exception:
            continue
        if isinstance(link, h5py.ExternalLink) and link.filename:
            found.append(link.filename)
    return found


def _recorded_image_paths(path):
    """The detector-file paths a master records, in the order worth trying.

    The external link comes first: it is the file h5py itself would open for
    entry/externals/<detector>, so it is the most direct statement of where the
    frames are.  Only the relative form of the recorded path is read, never the
    detectors_file_full_path beside it.  An absolute path does not merely fail
    once the data has been copied elsewhere -- while the original mount is still
    visible it succeeds, quietly opening the original instead of the copy that
    was clicked.
    """
    import h5py

    found = []
    try:
        with h5py.File(path, "r") as f:
            found.extend(_external_link_targets(f))
            for hdf_path, key in RECORDED_IMAGE_SOURCES:
                item = f.get(hdf_path)
                if item is None:
                    continue
                value = _block_value(_decode(item[()]), key)
                if value:
                    found.append(value)
    except OSError:
        return []
    return found


def image_path_for_scan(path):
    """The detector file belonging to the scan file ``path``, or None.

    Everything is resolved against the scan file's own directory, so a copy of
    the data opens its own frames rather than the originals it was copied from.
    An absolute recorded path is reduced to its basename first -- not tidiness:
    joining an absolute path throws the left side away entirely, which would
    defeat that policy silently.  Where a master names several detectors, the
    first one is opened.
    """
    if not path or not os.path.isfile(path):
        return None
    folder = os.path.dirname(os.path.abspath(path))
    candidates = []
    for recorded in _recorded_image_paths(path):
        if os.path.isabs(recorded):
            recorded = os.path.basename(recorded)
        candidates.append(os.path.join(folder, recorded))

    # convention, for a master that recorded nothing
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.endswith("_master"):
        stem = stem[: -len("_master")]
    for sub in ("eiger", ""):
        for ext in (".h5", ".hdf5", ".hdf"):
            candidates.append(os.path.join(folder, sub, stem + ext))

    for candidate in candidates:
        if os.path.isfile(candidate) and not os.path.samefile(candidate, path):
            return candidate
    return None


def scan_stem(path):
    """'scan_000310_master.hdf' -> 'scan_000310', the stem a detector file shares."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[: -len("_master")] if stem.endswith("_master") else stem


def folder_has_frames(folder):
    """Stems in ``folder`` that have a detector file, from two directory listings.

    For marking a scan list: image_path_for_scan is the authoritative answer but
    opens every master to read its external link, which costs 5.5 s for the 1254
    scans of one run here and would undo the lazy folder listing entirely.  This
    looks only at the file names, which is 0.001 s for the same folder and gave
    the same answer for every one of a 150-scan sample.

    A name is not a promise: the file may still be unreadable, and a master that
    records a detector file under some other name is missed.  Nothing depends on
    this being exact -- it decides a colour, and the real resolution happens when
    the frames are opened.
    """
    found = set()
    try:
        for name in os.listdir(os.path.join(folder, "eiger")):
            stem, ext = os.path.splitext(name)
            if ext in (".h5", ".hdf5", ".hdf"):
                found.add(stem)
    except OSError:
        pass  # no eiger/ subdirectory: the pvapy layout, or no frames at all
    try:
        for name in os.listdir(folder):
            stem, ext = os.path.splitext(name)
            if ext in (".h5", ".hdf5", ".hdf") and stem.startswith("pva"):
                found.add(stem[4:] if stem.startswith("pva_") else stem[3:])
    except OSError:
        pass
    return found


# ----------------------------------------------------------------- the stack
class ImageStack:
    """The frames of one detector file, read a frame at a time.

    Deliberately lazy, unlike the 4-ID scan viewer's ImageData: a whole stack
    is 271 MB for a typical scan here and 716 MB is not unusual, so the frames
    on display are read one by one and only a crop around the ROI is kept.
    """

    def __init__(self, path):
        import h5py

        self.path = path
        self._file = None
        self._dset = None
        self._crop = None        # (x0, y0, array) -- the cached window
        with h5py.File(path, "r") as f:
            dset = f.get(IMAGE_DATA_PATH)
            if dset is None or not isinstance(dset, h5py.Dataset):
                raise RuntimeError(f"{os.path.basename(path)} has no frames at "
                                   f"'{IMAGE_DATA_PATH}'.")
            if dset.ndim not in (2, 3):
                raise RuntimeError(f"'{IMAGE_DATA_PATH}' is {dset.ndim}-dimensional; only "
                                   "2-D images and 3-D stacks can be shown.")
            shape = dset.shape if dset.ndim == 3 else (1,) + dset.shape
            self.n_frames, self.ny, self.nx = (int(v) for v in shape)
            self.beam_center = self._read_beam_center(f)
            self.stored_rois = self._read_stored_rois(f)

    # -- file handle ---------------------------------------------------------
    def _data(self):
        import h5py

        if self._dset is None:
            register_filters()  # before the first read; harmless if there are none
            f = h5py.File(self.path, "r")
            try:
                d = f[IMAGE_DATA_PATH]
                # A single image is one frame of a stack.  h5py cannot index with
                # np.newaxis, so a 2-D dataset is read out whole -- it is one
                # frame, so there is nothing to be lazy about.
                self._dset = d if d.ndim == 3 else np.asarray(d[()])[np.newaxis]
            except Exception:
                f.close()  # or every retry would open and abandon another handle
                raise
            self._file = f
        return self._dset

    def close(self):
        if self._file is not None:
            self._file.close()
        self._file = self._dset = self._crop = None

    # -- metadata ------------------------------------------------------------
    @staticmethod
    def _read_beam_center(f):
        """(x, y) of the beam on the detector, or None.

        areaDetector stamps it on every frame; it is one number repeated, so
        the first frame's is the whole story.
        """
        out = []
        for hdf_path in (BEAM_CENTER_X_PATH, BEAM_CENTER_Y_PATH):
            item = f.get(hdf_path)
            try:
                value = float(np.asarray(item[()]).reshape(-1)[0])
            except Exception:
                return None
            if not np.isfinite(value):
                return None
            out.append(value)
        return tuple(out)

    @staticmethod
    def _read_stored_rois(f):
        """The rectangles saved in entry/data/rois, as (cx, cy, w, h).

        Stored as a corner and a size, which is what areaDetector works in;
        pydiffit shows a centre and a width, so they are converted here and the
        rest of the code never sees a corner.
        """
        import h5py

        group = f.get(ROI_GROUP_PATH)
        if not isinstance(group, h5py.Group):
            return []
        rois = []
        for name in sorted(group):
            item = group.get(name)
            if not isinstance(item, h5py.Dataset):
                continue  # e.g. an 'info' subgroup
            a = item.attrs
            if not all(k in a for k in ("x", "y", "w", "h")):
                continue
            w, h = max(1.0, float(a["w"])), max(1.0, float(a["h"]))
            rois.append((float(a["x"]) + w / 2, float(a["y"]) + h / 2, w, h))
        return rois

    def default_roi(self):
        """Where the ROI starts: a rectangle saved in the file, else the beam
        centre, else the middle of the frame."""
        if self.stored_rois:
            return self.stored_rois[0]
        if self.beam_center:
            cx, cy = self.beam_center
        else:
            cx, cy = self.nx / 2, self.ny / 2
        return (cx, cy, float(DEFAULT_ROI_WIDTH), float(DEFAULT_ROI_WIDTH))

    # -- frames --------------------------------------------------------------
    def frame(self, i):
        """One frame as float, unmeasured pixels (negative) clipped to zero."""
        d = self._data()
        i = int(np.clip(i, 0, self.n_frames - 1))
        try:
            raw = np.asarray(d[i], dtype=np.float32)
        except OSError as exc:
            raise RuntimeError(_read_error(exc)) from exc
        return np.maximum(raw, 0.0, out=raw)

    def bbox(self, cx, cy, w, h):
        """The ROI as integer pixel bounds (x0, x1, y0, y1), clipped to the frame.

        The box is exactly w by h pixels wherever it fits.  Rounding the edges
        outwards instead -- floor the near edge, ceil the far one -- would widen
        every odd width by a pixel: a 3-pixel ROI would collect 4 x 4 = 16
        pixels instead of 9, 78% more counts than asked for, and widths 1 and 2
        would be the same box.

        Empty where the rectangle misses the detector altogether, which the
        caller has to allow for: a sum over nothing is zero, not an error.
        """
        def span(c, size, n):
            size = max(1, int(round(size)))
            a = int(round(c - size / 2))
            a, b = max(0, min(a, n)), max(0, min(a + size, n))
            return a, max(a, b)

        x0, x1 = span(cx, w, self.nx)
        y0, y1 = span(cy, h, self.ny)
        return x0, x1, y0, y1

    def _cached_crop(self, x0, x1, y0, y1, progress=None):
        """The whole stack over a window containing the ROI, read once.

        Dragging the ROI about re-sums from this instead of re-reading, which
        is the difference between a redraw and a second of disk.
        """
        if self._crop is not None:
            cx0, cy0, data = self._crop
            if cx0 <= x0 and x1 <= cx0 + data.shape[2] \
                    and cy0 <= y0 and y1 <= cy0 + data.shape[1]:
                return self._crop

        # centre a window of at least CROP_SIZE on the ROI, kept inside the frame
        w = min(self.nx, max(CROP_SIZE, x1 - x0))
        h = min(self.ny, max(CROP_SIZE, y1 - y0))
        cx0 = int(np.clip((x0 + x1) // 2 - w // 2, 0, self.nx - w))
        cy0 = int(np.clip((y0 + y1) // 2 - h // 2, 0, self.ny - h))

        d = self._data()
        data = np.empty((self.n_frames, h, w), np.float32)
        for i in range(self.n_frames):
            try:
                raw = np.asarray(d[i, cy0:cy0 + h, cx0:cx0 + w], dtype=np.float32)
            except OSError as exc:
                raise RuntimeError(_read_error(exc)) from exc
            data[i] = np.maximum(raw, 0.0)
            if progress is not None and not progress(i + 1, self.n_frames):
                return None
        self._crop = (cx0, cy0, data)
        return self._crop

    def roi_sums(self, cx, cy, w, h, progress=None):
        """The ROI sum of every frame, as a 1-D array of length n_frames.

        ``progress(done, total)`` is called while the frames are read and may
        return False to abort, in which case this returns None.
        """
        x0, x1, y0, y1 = self.bbox(cx, cy, w, h)
        if x1 <= x0 or y1 <= y0:
            return np.zeros(self.n_frames)
        cached = self._cached_crop(x0, x1, y0, y1, progress)
        if cached is None:
            return None
        ox, oy, data = cached
        sub = data[:, y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        return sub.sum(axis=(1, 2), dtype=np.float64)


def _read_error(exc):
    """Why a frame would not decode.

    An h5py OSError here names a plugin directory and nothing else, which says
    nothing about what is actually missing unless you already know.  With the
    filters in place the fault is something else, so do not blame them.
    """
    if not register_filters():
        return PLUGIN_HINT
    return f"Could not read the detector frames: {exc}"
