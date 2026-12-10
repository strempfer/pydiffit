"""Area-detector frames beside a Bluesky scan, and ROI sums made from them.

A POLAR / Bluesky ``*_master.hdf`` holds the scalar channels of a scan but not
the area-detector frames.  Those go to a file of their own in a per-detector
subdirectory -- ``<dir>/eiger/scan_000310.h5`` or ``<dir>/lamb/scan_000107.h5``
beside ``<dir>/scan_000310_master.hdf`` -- and the master keeps only what the
EPICS stats plugins reduced them to while the scan ran (``eiger_stats1_total``
and friends).  The ROI those numbers were
summed over is chosen at the beamline and is recorded nowhere, so a scan whose
ROI was wrong can only be put right by going back to the frames.

Detectors are told apart by what their files hold, not by name.  The Eiger
(1028 x 1062, int32) and the Lambda (516 x 516, uint32) both write areaDetector
files with the frames at ``entry/data/data``; so do the detectors that are not
cameras at all -- the Vortex fluorescence detector writes (frames, elements,
4096 energy bins) and pos_stream (points, 24 columns) at the very same path.  A
master may name several of these, in any order, so the first file recorded is
not necessarily the camera: a file counts as images only when its frames are
two-dimensional pictures of at least MIN_IMAGE_SIDE pixels each way.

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
as negative values by the Eiger (int32).  The Lambda writes uint32, which cannot
hold -1: a detector of that kind marks such pixels with the largest value the
type holds instead.  Both are made zero before summing, or one gap crossing the
ROI swamps the signal.  (No Lambda frame checked here had any; the guard costs
nothing.)

Hot pixels are zeroed too.  The Lambda leaves its defective pixels in the data
as ordinary values: in the EuAl4 runs some ten isolated pixels, the same in
every scan, held 99-100% of all counts, one of them 4.2 million.  A pixel is
taken for hot when it is isolated: at least HOT_FLOOR counts and more than
HOT_RATIO times its brightest neighbour.  Twice over, because a hot pixel can
light up the pixel beside it, which stands out once the first is gone.  On the
Eiger frames checked this flagged nothing at all, and it leaves a sharp real
reflection alone (UAs2 scan 120: core 23305, its neighbours 12220 and 5087).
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

# Hot pixels (see the module docstring): isolated, at least HOT_FLOOR counts and
# more than HOT_RATIO times the brightest of their eight neighbours.
HOT_RATIO = 10.0
HOT_FLOOR = 50.0

# Smallest side of a frame that is taken for a detector image.  The things that
# share entry/data/data with the cameras are narrow in one direction: the Vortex
# has 4 or 7 elements, pos_stream 24 columns.  Cameras here are 516 (Lambda) and
# 1028 (Eiger) pixels and more.
MIN_IMAGE_SIDE = 32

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
def image_frame_shape(dset):
    """(ny, nx) when ``dset`` holds detector images, else None."""
    shape = getattr(dset, "shape", ())
    if len(shape) not in (2, 3):
        return None
    ny, nx = shape[-2:]
    return (int(ny), int(nx)) if min(ny, nx) >= MIN_IMAGE_SIDE else None


def image_file_frames(path):
    """Number of detector frames in ``path``, or None if it holds no images.

    Reads only the dataset's shape, never the (compressed) data, so it is quick
    and needs no compression filters.
    """
    import h5py

    try:
        with h5py.File(path, "r") as f:
            d = f.get(IMAGE_DATA_PATH)
            if not isinstance(d, h5py.Dataset) or image_frame_shape(d) is None:
                return None
            return int(d.shape[0]) if d.ndim == 3 else 1
    except OSError:
        return None


def is_image_file(path):
    """True when ``path`` is an HDF5 file with detector images at entry/data/data."""
    return image_file_frames(path) is not None


def scan_points(path):
    """Number of points (rows) of the scan in master file ``path``, or None.

    From the primary stream, where each signal is a group with 'value'; the
    planned num_points would be wrong for dichroic scans, which measure every
    point twice (41 planned, 82 rows).
    """
    import h5py
    from collections import Counter

    try:
        with h5py.File(path, "r") as f:
            prim = f.get("entry/instrument/bluesky/streams/primary")
            if isinstance(prim, h5py.Group):
                lengths = [g["value"].shape[0] for g in prim.values()
                           if isinstance(g, h5py.Group)
                           and isinstance(g.get("value"), h5py.Dataset) and g["value"].ndim >= 1]
                if lengths:
                    return max(lengths)
            # no primary stream: the 1-D columns of the entry's data, as the
            # scan reader takes them (the most common length)
            data = f.get("entry/data")
            if isinstance(data, h5py.Group):
                lengths = [d.shape[0] for d in data.values()
                           if isinstance(d, h5py.Dataset) and d.ndim == 1 and d.shape[0]]
                if lengths:
                    return Counter(lengths).most_common(1)[0][0]
    except OSError:
        return None
    return None


def hot_pixels(frame):
    """Mask of the hot pixels of a 2-D frame (already free of negatives).

    Neighbours outside the frame count as zero.  Two passes: a hot pixel can
    light up the pixel beside it, which stands out only once the first is gone.
    """
    f = np.array(frame, dtype=np.float32)
    mask = np.zeros(f.shape, bool)
    ny, nx = f.shape
    for _ in range(2):
        p = np.pad(f, 1)
        nb = np.zeros_like(f)
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if (dy, dx) != (1, 1):
                    np.maximum(nb, p[dy:dy + ny, dx:dx + nx], out=nb)
        hot = (f >= HOT_FLOOR) & (f > HOT_RATIO * nb)
        if not hot.any():
            break
        mask |= hot
        f[hot] = 0.0
    return mask


def clean_frame(raw):
    """Frame(s) as float32, pixels the detector could not measure set to zero:
    negative ones (Eiger, int32), or the largest value an unsigned type holds."""
    raw = np.asarray(raw)
    if raw.dtype.kind == "u":
        bad = raw == np.iinfo(raw.dtype).max
        out = raw.astype(np.float32)
        out[bad] = 0.0
        return out
    out = raw.astype(np.float32)
    return np.maximum(out, 0.0, out=out)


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
    """The detector-image file belonging to the scan file ``path``, or None."""
    return detector_path_for_scan(path, image_file_frames)


def detector_path_for_scan(path, frames_of):
    """The detector file belonging to the scan file ``path`` whose contents
    ``frames_of`` accepts (it returns the number of frames, or None), or None.

    image_file_frames picks the camera, spectra.spectra_file_frames the
    fluorescence detector: a master records both, at the same path inside.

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
    recorded = []
    for rec in _recorded_image_paths(path):
        # '/data/...' from a Linux beamline is not absolute on Windows (Python 3.13+)
        if os.path.isabs(rec) or rec.startswith(("/", "\\")):
            rec = os.path.basename(rec)
        # the master writes '/'; normpath gives the native separator, so the
        # candidate compares equal to the same file found by name below
        recorded.append(os.path.normpath(os.path.join(folder, rec)))

    # What the master records, first: the first of those that holds images (it
    # names its Vortex or pos_stream file just as it names the camera's, and they
    # sit at the same path inside).  A short scan still shows its frames.
    for candidate in dict.fromkeys(recorded):
        if os.path.isfile(candidate) and not os.path.samefile(candidate, path) \
                and frames_of(candidate) is not None:
            return candidate

    # Failing that, <stem>.h5 in any subdirectory (eiger/, lamb/, ...) or beside
    # the master -- only now, because listing a folder of thousands of scans on
    # the beamline disk is the slow part.  Found only by its name, a file must
    # also have one frame per scan point: in one run here, 32 'lamb/scan_NNNNNN.h5'
    # were each a single image taken hours away from the scan of that number.
    stem = scan_stem(path)
    try:
        subs = sorted(e.name for e in os.scandir(folder) if e.is_dir())
    except OSError:
        subs = []
    points = []  # read once, and only if a file has to prove itself by its frames
    for sub in subs + [""]:
        for ext in (".h5", ".hdf5", ".hdf"):
            candidate = os.path.join(folder, sub, stem + ext)
            if candidate in recorded or not os.path.isfile(candidate) \
                    or os.path.samefile(candidate, path):
                continue
            frames = frames_of(candidate)
            if frames is None:
                continue
            if not points:
                points.append(scan_points(path))
            if points[0] is None or frames == points[0]:
                return candidate
    return None


def roi_column(images_path, scan_path=None):
    """Name of the ROI column made from ``images_path``, after its detector:
    'eiger_roi' for eiger/scan_000310.h5, 'lamb_roi' for lamb/scan_000107.h5.

    The detector folder is named like the detector in the scan file's own
    record ('eiger: eiger/...', 'lamb: lamb/...').  A file beside the scan file
    (the pvapy layout) has no such folder, and is 'det_roi'.
    """
    import re

    folder = os.path.dirname(os.path.abspath(images_path))
    if scan_path and folder == os.path.dirname(os.path.abspath(scan_path)):
        return "det_roi"
    name = re.sub(r"\W+", "_", os.path.basename(folder)).strip("_").lower()
    return f"{name or 'det'}_roi"


def scan_stem(path):
    """'scan_000310_master.hdf' -> 'scan_000310', the stem a detector file shares."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem[: -len("_master")] if stem.endswith("_master") else stem


def detector_folders(folder):
    """({dir: stems} holding detector images, {dir: stems} holding spectra) for
    the subdirectories of ``folder`` -- eiger/ and lamb/ against vortex/;
    pos_stream/ and anything else is in neither.

    A detector writes the same kind of file for every scan, so one file tells
    what a subdirectory holds: one open per detector, not one per scan.
    """
    from .spectra import spectra_file_frames  # spectra imports this module

    exts = (".h5", ".hdf5", ".hdf")
    images, spectra = {}, {}
    try:
        subs = [e.path for e in os.scandir(folder) if e.is_dir()]
    except OSError:
        return images, spectra
    for sub in subs:
        try:
            names = sorted(n for n in os.listdir(sub) if os.path.splitext(n)[1] in exts)
        except OSError:
            continue
        if not names:
            continue
        sample = os.path.join(sub, names[-1])
        stems = {os.path.splitext(n)[0] for n in names}
        if is_image_file(sample):
            images[os.path.abspath(sub)] = stems
        elif spectra_file_frames(sample) is not None:
            spectra[os.path.abspath(sub)] = stems
    return images, spectra


def image_folders(folder):
    """{subdirectory path: stems} of the subdirectories holding detector images."""
    return detector_folders(folder)[0]


def folder_has_frames(folder, folders=None):
    """Stems in ``folder`` that have a detector-image file, from the file names.

    For marking a scan list as it is listed: image_path_for_scan is the full
    answer but opens every master, 5.5 s for the 1254 scans of one run here,
    which would undo the lazy listing; this is a few hundredths of a second.  A
    name is only a first guess -- see frames_confirmed for the check made once a
    scan has been read.  ``folders``: image_folders(folder), if already known.
    """
    found = set()
    for stems in (image_folders(folder) if folders is None else folders).values():
        found |= stems
    try:
        for name in os.listdir(folder):
            stem, ext = os.path.splitext(name)
            if ext in (".h5", ".hdf5", ".hdf") and stem.startswith("pva"):
                found.add(stem[4:] if stem.startswith("pva_") else stem[3:])
    except OSError:
        pass
    return found


def files_confirmed(path, image_dirs, spectra_dirs, check_images=True, check_spectra=True):
    """(images, spectra): whether the scan file ``path`` really has detector
    frames, and fluorescence spectra, to use.

    Cheap when the master records the file and it lies in a folder known to hold
    that kind (detector_folders): the master's word, read once here, about 2 ms,
    without opening the detector file (~14 ms on the beamline disk).  Otherwise
    -- a file found only by its name -- the full check, which wants one frame
    per scan point.
    """
    from .spectra import spectra_path_for_scan

    base = os.path.dirname(os.path.abspath(path))
    recorded = []
    for rec in _recorded_image_paths(path):
        cand = os.path.join(base, os.path.basename(rec) if os.path.isabs(rec) else rec)
        if os.path.isfile(cand):
            recorded.append(os.path.dirname(os.path.abspath(cand)))
    images = check_images and (any(d in image_dirs for d in recorded)
                               or image_path_for_scan(path) is not None)
    spectra = check_spectra and (any(d in spectra_dirs for d in recorded)
                                 or spectra_path_for_scan(path) is not None)
    return bool(images), bool(spectra)


def frames_confirmed(path, folders):
    """Whether the scan file ``path`` really has detector frames to use."""
    return files_confirmed(path, folders, {}, check_spectra=False)[0]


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
            if image_frame_shape(dset) is None:
                raise RuntimeError(
                    f"{os.path.basename(path)} holds {dset.shape} at '{IMAGE_DATA_PATH}': "
                    "not detector images (spectra or a position stream?). Frames have "
                    f"to be pictures of at least {MIN_IMAGE_SIDE} pixels each way.")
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
        centre, else the middle of the frame.

        The Lambda records no beam centre, so it starts in the middle.  Searching
        for the counts instead was tried and dropped: on the EuAl4 runs the
        brightest spot was a hot pixel, and real reflections, in a few percent
        of the scans, sat anywhere from y = 10 to 478.
        """
        if self.stored_rois:
            return self.stored_rois[0]
        w = float(DEFAULT_ROI_WIDTH)
        if self.beam_center:
            return (*self.beam_center, w, w)
        return (self.nx / 2, self.ny / 2, w, w)

    # -- frames --------------------------------------------------------------
    def frame(self, i):
        """One frame as float, pixels the detector could not measure as zero."""
        d = self._data()
        i = int(np.clip(i, 0, self.n_frames - 1))
        try:
            raw = d[i]
        except OSError as exc:
            raise RuntimeError(_read_error(exc)) from exc
        f = clean_frame(raw)
        f[hot_pixels(f)] = 0.0
        return f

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
        # one pixel more all round, so that hot pixels at the window's edge are
        # judged against their real neighbours, the same as in a whole frame
        ya, yb = max(cy0 - 1, 0), min(cy0 + h + 1, self.ny)
        xa, xb = max(cx0 - 1, 0), min(cx0 + w + 1, self.nx)
        for i in range(self.n_frames):
            try:
                raw = d[i, ya:yb, xa:xb]
            except OSError as exc:
                raise RuntimeError(_read_error(exc)) from exc
            block = clean_frame(raw)
            block[hot_pixels(block)] = 0.0
            data[i] = block[cy0 - ya:cy0 - ya + h, cx0 - xa:cx0 - xa + w]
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

    def roi_sums_many(self, boxes, progress=None):
        """roi_sums of several (cx, cy, w, h) boxes, as a list, from one read.

        The crop is taken over all of them at once: one at a time, two ROIs
        far apart would each push the other's window out and re-read the
        stack every time.  None if ``progress`` aborted the read.
        """
        if len(boxes) == 1:  # the usual case, ROI 1 alone
            got = self.roi_sums(*boxes[0], progress=progress)
            return None if got is None else [got]
        return self.bounds_sums([self.bbox(*b) for b in boxes], progress)

    def bounds_sums(self, bounds, progress=None):
        """Sums of every frame over pixel bounds (x0, x1, y0, y1), as a list,
        from one read (see roi_sums_many)."""
        hit = [(x0, x1, y0, y1) for x0, x1, y0, y1 in bounds if x1 > x0 and y1 > y0]
        cached = None
        if hit:
            cached = self._cached_crop(min(b[0] for b in hit), max(b[1] for b in hit),
                                       min(b[2] for b in hit), max(b[3] for b in hit), progress)
            if cached is None:
                return None
        out = []
        for x0, x1, y0, y1 in bounds:
            if x1 <= x0 or y1 <= y0:
                out.append(np.zeros(self.n_frames))
                continue
            ox, oy, data = cached
            out.append(data[:, y0 - oy:y1 - oy, x0 - ox:x1 - ox].sum(axis=(1, 2),
                                                                    dtype=np.float64))
        return out


def background_subtracted(stack, roi, backgrounds, progress=None):
    """(sums, errors) of ROI 1 (cx, cy, w, h) in ``stack`` less the background
    the ``backgrounds`` boxes give, or None if ``progress`` aborted the read.

    The background is counts per pixel, pooled over the boxes, times ROI 1's
    pixels.  Where a box overlaps ROI 1 -- the default ROIs 2-4 are larger
    squares on ROI 1's centre -- the overlap is left out of it: those counts
    are the signal, and the box is used as the frame around ROI 1.  A box
    entirely inside ROI 1 has no pixels left and is passed over.  Errors:
    Poisson of ROI 1's counts and of the background counts, the latter scaled
    by ROI 1's pixels over the background's.
    """
    def area(b):
        x0, x1, y0, y1 = b
        return max(0, x1 - x0) * max(0, y1 - y0)

    r = stack.bbox(*roi)
    bounds = [r]
    for box in backgrounds:
        b = stack.bbox(*box)
        cut = (max(b[0], r[0]), min(b[1], r[1]), max(b[2], r[2]), min(b[3], r[3]))
        if area(b) - area(cut) > 0:
            bounds += [b, cut]
    got = stack.bounds_sums(bounds, progress)
    if got is None:
        return None
    sums = got[0]
    counts = np.zeros_like(sums)
    pixels = 0
    for k in range(1, len(bounds), 2):
        counts += got[k] - (got[k + 1] if area(bounds[k + 1]) else 0.0)
        pixels += area(bounds[k]) - area(bounds[k + 1])
    if not pixels:
        return sums, np.sqrt(np.maximum(sums, 1.0))
    scale = area(r) / pixels
    errors = np.sqrt(np.maximum(sums, 1.0) + scale ** 2 * np.maximum(counts, 0.0))
    return sums - scale * counts, errors


def _read_error(exc):
    """Why a frame would not decode.

    An h5py OSError here names a plugin directory and nothing else, which says
    nothing about what is actually missing unless you already know.  With the
    filters in place the fault is something else, so do not blame them.
    """
    if not register_filters():
        return PLUGIN_HINT
    return f"Could not read the detector frames: {exc}"
