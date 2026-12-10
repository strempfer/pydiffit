"""Fluorescence spectra of a multi-element detector beside a Bluesky scan.

The Vortex (an Xspress3 behind it) writes one spectrum per detector element per
frame to a file of its own, ``vortex/scan_000620.h5`` beside
``scan_000620_master.hdf``: ``entry/data/data`` is (frames, elements, bins),
4096 bins, with 1, 4 or 7 elements.  The elements are separate channels, all
looking at the sample's fluorescence; the per-element dead-time factor of every
frame is stamped as ``entry/instrument/NDAttributes/CHAN<n>DTFactor``.

Checked on Kb_comm_26-3 scan 620: element 1 summed over bins [406, 472)
reproduces the beamline's own ``vortex_stats1_roi1_total_value`` exactly on
all frames, and multiplied by CHAN1DTFactor its ``vortex_total_roi1`` to 0.8%
-- once frame i is compared with row i + 2.  The frames are taken in step with
the scan (each frame's timestamp is its row's, to 0.01 s); it is the master's
Vortex columns that lag by two points, in every Vortex scan of that run
checked (and in none of NdFeB_26-1).  Sums made here from the file are in step
with the scan's motors.

No file records an energy calibration.  The default, 10 eV per bin with no
offset, is the 4-ID scan viewer's, read off known lines (Fe Ka at bin 635); the
axis is nominal and the window says so.
"""

import os

import numpy as np

from .images import IMAGE_DATA_PATH, MIN_IMAGE_SIDE, detector_path_for_scan, register_filters

DEFAULT_EV_PER_BIN = 10.0
MIN_BINS = 256  # a spectrum has many bins; a pos_stream row has 24 columns


def spectra_shape(dset):
    """(elements, bins) when ``dset`` holds multi-element spectra, else None.

    (frames, elements, bins) with few elements and many bins: the Vortex's 1, 4
    or 7 elements against 4096 bins.  A camera's frames are pictures, at least
    MIN_IMAGE_SIDE pixels each way, so the two never meet.
    """
    shape = getattr(dset, "shape", ())
    if len(shape) != 3:
        return None
    elements, bins = int(shape[1]), int(shape[2])
    if 1 <= elements < MIN_IMAGE_SIDE and bins >= MIN_BINS:
        return elements, bins
    return None


def spectra_file_frames(path):
    """Number of frames in ``path`` if it holds spectra, else None (shape only)."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            d = f.get(IMAGE_DATA_PATH)
            if isinstance(d, h5py.Dataset) and spectra_shape(d) is not None:
                return int(d.shape[0])
    except OSError:
        pass
    return None


def spectra_path_for_scan(path):
    """The fluorescence-spectra file belonging to the scan file ``path``, or None.

    The same rules as for the camera (images.detector_path_for_scan): what the
    master records first, else <stem>.h5 in a detector folder with one frame per
    scan point -- but the file must hold spectra, not pictures or a stream.
    """
    return detector_path_for_scan(path, spectra_file_frames)


def dead_time_factors(f, frames, elements):
    """(frames, elements) dead-time factors from the file, or None if it has none.

    CHAN<n>DTFactor, numbered from 1, as the Xspress3 stamps them.  An element
    without one, or with a non-positive value, counts as uncorrected (factor 1).
    """
    nd = f.get("entry/instrument/NDAttributes")
    if nd is None:
        return None
    out = np.ones((frames, elements))
    found = False
    for e in range(elements):
        item = nd.get(f"CHAN{e + 1}DTFactor")
        if item is None:
            continue
        v = np.asarray(item[()], float).ravel()
        if v.size != frames:
            continue
        v[~np.isfinite(v) | (v <= 0)] = 1.0
        out[:, e] = v
        found = True
    return out if found else None


class SpectraCube:
    """The spectra of one detector file: frames x elements x bins.

    Small enough to hold: a 101-frame, 4-element scan is 6.6 MB as uint32, a
    316-frame 7-element one 36 MB.  Read once, the first time it is needed.
    """

    MAX_BYTES = 1 << 30  # refuse rather than thrash on a long fly scan

    def __init__(self, path):
        import h5py

        self.path = path
        self._data = None
        with h5py.File(path, "r") as f:
            d = f.get(IMAGE_DATA_PATH)
            shape = spectra_shape(d) if isinstance(d, h5py.Dataset) else None
            if shape is None:
                raise RuntimeError(f"{os.path.basename(path)} holds no multi-element spectra "
                                   f"at '{IMAGE_DATA_PATH}'.")
            self.n_frames = int(d.shape[0])
            self.n_elements, self.n_bins = shape
            self.nbytes = int(d.size) * d.dtype.itemsize
            self.dead_time = dead_time_factors(f, self.n_frames, self.n_elements)

    def data(self):
        """The whole cube as float64 (exact for integer counts), read once."""
        import h5py

        if self._data is None:
            if self.nbytes > self.MAX_BYTES:
                raise RuntimeError(f"{os.path.basename(self.path)} holds "
                                   f"{self.nbytes / 2**30:.1f} GB of spectra, more than "
                                   "this window reads.")
            register_filters()
            try:
                with h5py.File(self.path, "r") as f:
                    self._data = np.asarray(f[IMAGE_DATA_PATH][()], dtype=np.float64)
            except OSError as exc:
                from .images import _read_error

                raise RuntimeError(_read_error(exc)) from exc
        return self._data

    def spectrum(self, i):
        """(elements, bins) raw counts of frame ``i``."""
        return self.data()[int(np.clip(i, 0, self.n_frames - 1))]

    def factors(self, deadtime=True):
        if deadtime and self.dead_time is not None:
            return self.dead_time
        return np.ones((self.n_frames, self.n_elements))

    def bin_range(self, lo_kev, hi_kev, ev_per_bin=DEFAULT_EV_PER_BIN):
        """[b0, b1) bins of the energy band lo..hi keV, clipped to the spectrum.

        Bin k spans energies [k, k + 1) * ev_per_bin; a bin counts when its
        centre lies inside the band.
        """
        lo, hi = sorted((float(lo_kev), float(hi_kev)))
        step = float(ev_per_bin) / 1000.0
        b0 = int(np.ceil(lo / step - 0.5))
        b1 = int(np.floor(hi / step - 0.5)) + 1
        b0, b1 = max(0, b0), min(self.n_bins, b1)
        return b0, max(b0, b1)

    def roi_sums(self, b0, b1, elements, deadtime=True):
        """(sums, errors) per frame: counts in bins [b0, b1) of the chosen
        elements, each element dead-time corrected by its own factor.

        Errors are Poisson on the raw counts, carried through the factors:
        sqrt(sum over elements of raw * factor**2).
        """
        elements = [e for e in elements if 0 <= e < self.n_elements]
        if not elements or b1 <= b0:
            z = np.zeros(self.n_frames)
            return z, z.copy()
        raw = self.data()[:, elements, b0:b1].sum(axis=2)          # (frames, chosen)
        f = self.factors(deadtime)[:, elements]
        sums = (raw * f).sum(axis=1)
        errors = np.sqrt((np.maximum(raw, 0) * f ** 2).sum(axis=1))
        return sums, np.maximum(errors, 1.0)

    def summed(self):
        """Everything summed over frames and elements, without the bins that are
        not spectrum: the lowest few (noise) and the last, where the Xspress3
        piles every count beyond its range -- more than 1% of the tallest line
        in most scans checked."""
        total = self.data().sum(axis=(0, 1))
        total[:5] = 0
        total[-1] = 0
        return total

    def peak_kev(self, ev_per_bin=DEFAULT_EV_PER_BIN):
        """Energy of the tallest bin of everything summed: a first place for the
        ROI, not a line identification (it can be the elastic peak)."""
        return (int(np.argmax(self.summed())) + 0.5) * float(ev_per_bin) / 1000.0

    def line_kevs(self, lo_kev, hi_kev, ev_per_bin=DEFAULT_EV_PER_BIN, min_kev=0.5):
        """Energies of the peaks of everything summed between ``lo_kev`` and
        ``hi_kev``, most prominent first: places for ROIs 2-4.

        Only peaks with at least 1% of the tallest one's prominence count, so
        the wiggles of the background do not; nor does anything below
        ``min_kev``, where the detector noise makes a peak of its own (0.1 keV
        in Kb_comm scan 619).
        """
        from scipy.signal import find_peaks

        step = float(ev_per_bin) / 1000.0
        b0 = max(0, int(np.floor(max(lo_kev, min_kev) / step)))
        b1 = min(self.n_bins, int(np.ceil(hi_kev / step)))
        y = np.asarray(self.summed()[b0:b1], float)
        if len(y) < 3 or y.max() <= 0:
            return []
        idx, props = find_peaks(y, prominence=0)
        if not len(idx):
            return []
        prom = props["prominences"]
        keep = prom >= 0.01 * prom.max()
        idx, prom = idx[keep], prom[keep]
        return [(b0 + int(i) + 0.5) * step for i in idx[np.argsort(prom)[::-1]]]

    def display_top_kev(self, incident_kev=None, ev_per_bin=DEFAULT_EV_PER_BIN):
        """Upper end of the energy axis worth showing.

        Fluorescence, the elastic and the Compton line all lie at or below the
        incident energy; above it there is only pile-up (e.g. 10.0, 10.9 and
        11.8 keV in Kb_comm scan 620, the sums of its 5.0 and 5.9 keV lines) and
        the overflow bin.  So the incident energy plus 25% -- a margin for the
        nominal calibration.  Without it, where 99% of the counts lie, plus 15%.
        """
        step = float(ev_per_bin) / 1000.0
        full = self.n_bins * step
        if incident_kev and incident_kev > 0:
            return min(full, 1.25 * incident_kev)
        total = self.summed()
        if total.sum() <= 0:
            return full
        last = int(np.searchsorted(np.cumsum(total), 0.99 * total.sum()))
        return min(full, max(1.0, 1.15 * (last + 1) * step))


def incident_kev(scan):
    """The incident energy of ``scan`` in keV, or None: its 'energy' column
    (an energy scan: the highest value), else the baseline reading md:energy.
    Values above 1000 are taken for eV."""
    value = None
    try:
        col = scan.columns.get("energy")
        if col is not None and len(col):
            value = float(np.nanmax(col))
        else:
            value = scan.meta.get("md:energy")
            value = None if value is None else float(value)
    except Exception:
        return None
    if value is None or not np.isfinite(value) or value <= 0:
        return None
    return value / 1000.0 if value > 1000 else value
