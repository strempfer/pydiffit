# Changelog

All released versions of pydiffit, newest first. The help page (*History and
credits*) gives the short history; release tags are on
[GitHub](https://github.com/strempfer/pydiffit/tags).

## 0.10.1 (Dec 2026)

dichro scans whose phase retarder angle follows the energy (e.g. `pr3_th` in `list_scan` energy scans) are read again: the helicities are told point by point, from each point's own rows, not from one threshold for the whole scan (0.10.0 could not show them); a dichro scan whose helicities do not repeat in groups shows its rows, with a note; a scan that cannot be shown says why under the columns and in the status bar, with an empty plot, instead of a dialog to close; an event stored twice in the database is read once (every row after it moved by one).

## 0.10.0 (Dec 2026)

fits with limits on free parameters are done with scipy's `least_squares`: with lmfit's `leastsq` a fit starting on or just below a limit (e.g. a width at its maximum, handed on from scan to scan in a batch run) stopped at once and returned the start values unchanged as a success, and fits running into a limit could end as failed without errors; experiments from a Bluesky database (*Database...*, Ctrl+D), any databroker MongoDB catalogue of the computer: the experiment folders of a time span (runs without an experiment by day) with runs, scan numbers and samples, filtered as you type; opened from their files where this computer sees them, else straight from the database (every counter, detector statistic and motor, the baseline), so away from `/gdata` too, the whole list with its colours at once; Reload, Follow new scans, sessions and batch results work either way; optional `pymongo` (older than 4.17). Where a beamline serves its runs through tiled, its tiled profiles are offered too (optional `tiled[client]` with `bluesky-tiled-plugins`; no rows by day). *Follow new scans* updates the scan shown every second: a run of the database point by point while it is measured (*fit + add* once it has ended), a scan file when it changed on disk. Scan folders read about 8× faster on the network storage: the files' first bytes are read ahead in parallel; dichro scans (helicity switched at every point, + − − + or + −): *Polarization* shows and fits the XMCD P − M of each point by default, or XAS (P + M)/2, the asymmetry, one helicity or all rows; each row by its own monitor, + where the phase retarder's positioner is high (Bluesky's sign), errors propagated; from files, SPEC files and the database alike, in batch runs, sessions and procedures, `pol=` in `pydiffit.nb`, `set_polarization` for Claude.

## 0.9.9 (Dec 2026)

plot style above the plot: *Fit* or *Compare* (all scans as connected points, the others as open circles in their own colours, named), with ticks for each part; scans coloured by the detector files their master links, without opening them; PAD ROIs 2–4 can be background (*BG*), subtracted from ROI 1; Vortex ROIs 2–4 start on other lines of the spectrum; unticked ROIs take their columns with them; hand-added ROI columns `<det>_roi1_a`, `_b`…, the same ROI not twice; font size of all windows (View menu, Ctrl++ / Ctrl+- / Ctrl+0); batch x pull-down with the most varying metadata first; marked scans drawn again after batch runs; *PAD images* no longer fail when a stray PyQt6 folder is installed.

## 0.9.8 (Dec 2026)

ROIs 2–4 for the PAD and the Vortex, ticked in their windows, put into every scan as `<det>_roi2`…`4` by *use PAD/Vortex ROI* (for Y or monitor, batch runs too), kept in settings, sessions and procedures; `roi=` in `pydiffit.nb`; unticking an ROI brings back the Y, monitor and error columns shown before; installation on Windows, with the tests run on Windows too; software used and citations (lmfit, SciPy).

## 0.9.7 (Dec 2026)

peak type `kiessig` for X-ray reflectivity: the thickness of a film from its Kiessig fringes, x as 2θ, θ or q (*Model > XRR settings*), the energy from each scan; `pydiffit.nb`: the fits of the window in Jupyter notebooks and scripts (scans of a file or folder, data operations, PAD and Vortex ROIs, estimate, fit, add peaks and components, summation, batch runs, parameter files shared with the window, plots of batch results and fits of them), with an example notebook; the pydiffit environment as a Jupyter kernel.

## 0.9.6 (Dec 2026)

EPICS scan files (.mda, 1-D scans); fluorescence spectra of multi-element detectors (Vortex, 1, 4 or 7 elements): spectra per element against energy, an energy band as ROI, dead-time corrected sums as a column (Ctrl+E); *use Vortex ROI* beside *use PAD ROI*, for fits and batch runs (the batch *ROI* chooses PAD or Vortex); scans coloured by the detector files they have; *PAD* for the Eiger and Lambda throughout, as the Vortex is a detector too; a taller scan list (Up/Down step through it).

## 0.9.5 (Dec 2026)

README brought up to date (peak type `atan`, Stokes fit, averaging, simultaneous fit, absorption from fluorescence, Ask Claude, the diffit command table); diffit command list in the help corrected.

## 0.9.4 (Dec 2026)

Lambda detector images, the ROI column named after the detector (`eiger_roi`, `lamb_roi`); blue scans checked once read; detectors told apart by what their files hold, so Vortex and position-stream files are never taken for images; hot pixels count as unmeasured; autoscaling from the measured pixels, for near-empty photon-counting frames; a batch on the ROI also refuses scans whose frames and points differ.

## 0.9.3 (Dec 2026)

scans with detector frames blue in the list; one ROI for the session with *use ROI* and *reset ROI*; batch runs on the ROI (refused if a scan has no frames); the image window follows the scan list, with a choice of colour tables; Ctrl+I.

## 0.9.2 (Dec 2026)

detector images (ROI): the area-detector frames beside a Bluesky scan, with a frame slider and an ROI whose sum becomes a column of the scan, so the intensity can be re-made with an ROI of your own; optional `pyqtgraph` and `hdf5plugin`; Stokes fit of analyzer η′ scans (P1, P2, |P3|); peak type `atan` for XAS edges; batch runs keep the columns shown; FIO detector chosen by its peak; y axis labels no longer cut off.

## 0.9.1 (Dec 2026)

on PyPI, installed with `python -m pip install pydiffit`.

## 0.9.0 (Dec 2026)

simultaneous fit of a series with shared parameters (e.g. a common width for all scans) as a Batch run type; procedures: save the analysis of a series (model, fit range, data settings, batch settings) as `p<scan>.json`, load it back into the window or run it on other scans, also without a window (`pydiffit --run`); the Batch run dialog starts from the last settings and writes the marked scans into the select field; *Append to results table* removed (use *Write fit results* or *Save CSV*).

## 0.8.5 (Dec 2026)

batch results window: *Select scans* by the range of any quantity, *Compare with* saved results of other runs, *Write fit results* (diffit FITRES: a column file that opens like a scan, with x errors), the selected scan marked in the plot, χ²red in the scan list, total intensity and fit results first in the table, one table window; data columns always offered as x; batch peak matching starts new peaks only for scans with several peaks; *Follow new scans* retries files still being written, *fit + add* estimates first with *auto estimate*; NeXus (.nxs) and NSLS-II 4-ID SPEC files: signal/axes, monitor and temperatures; Home/End in text fields on macOS.

## 0.8.4 (Dec 2026)

the batch results window lists only metadata with strong changes by default; *show all* or both boxes off (moderate) list more, fluctuating encoder readbacks are left out; after *Remove* the next fit is shown in the main window; shorter notes in the Batch run dialog.

## 0.8.3 (Dec 2026)

the window can be made small enough for 1080 px screens (default size unchanged); *auto estimate* and *auto fit* on the Estimate row; the Ask Claude panel enlarges the window instead of shrinking plot and fit panel, and opens 20 % lower.

## 0.8.2 (Dec 2026)

the repository is public; installation over https without a GitHub account.

## 0.8.1 (Dec 2026)

the repository moved to [github.com/strempfer/pydiffit](https://github.com/strempfer/pydiffit); install addresses updated.

## 0.8.0 (Dec 2026)

absorption coefficient from fluorescence (Brückel et al. 2001, Appendix A; thick sample with self-absorption or thin/dilute sample, μ from xraydb) and absorption correction of scans in *Transform / combine*; Claude Code in a terminal works in the open window; Ask Claude panel hidden at startup; batch peak matching keeps the number of peaks when it is the same in every scan; narrower scan list panel at startup; installation section in the help; license CC BY 4.0.

## 0.7.0 (Nov 2026)

*Ask Claude* panel: requests in plain language, carried out in the window with all of pydiffit's functions; average of marked scans (fittable) and batch runs of averaged groups; summation (SUM) in the batch results; combine scans by multiply and divide, also with scans of other column names; batch fits that keep the current model and constraints; drop-down history in the select field.

## 0.6.0 (Nov 2026)

one batch results window with a scan list, sorting (scan number, temperature, metadata, peak parameters) and *Add to results*; knife-edge type `edge` with an estimate for one or several edges; batch runs that estimate only the first scan; step for *Prev*/*Next*; plain labels without diffit codes.

## 0.5.0 (Nov 2026)

Qt interface only, the Tk interface is removed. Batch results can be saved and loaded, and follow re-fits of a scan made from the batch window. *Duplicate* button for peaks, application icon.

## 0.4.0 (Nov 2026)

Qt interface (PySide6) for macOS and Linux.
