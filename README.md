# pydiffit

Python port of DIFFIT (T. Brückel and M. Vrtis, `../current/diffit.for`)
by Jörg Strempfer, Argonne National Laboratory.

Full documentation: `pydiffit/help.html`, also under *Help* in the program menu bar, together
with the original DIFFIT help text and the version history.

## Installation

Copy the whole `pydiffit` directory, then create the conda environment once:

    cd pydiffit
    conda env create -f environment.yml           # macOS and Linux
    conda activate pydiffit

Start the program, optionally with a file or folder:

    ./pydiffit.sh [file or folder]          # Qt interface
    ./pydiffit.sh --tk [file or folder]     # old Tk interface (fallback)

or install it into the environment, which adds a `pydiffit` command. Use
`python -m pip`, so that the environment's pip is used and not a system pip:

    python --version           # must be 3.9 or newer
    python -m pip install -e .
    pydiffit [file or folder]

Without conda: `python -m pip install -r requirements.txt`. It
includes PySide6 for the Qt interface; without PySide6 pydiffit starts the Tk interface,
which needs Tk from the system (`sudo apt install python3-tk`).
Requires Python 3.9 or newer (tested with 3.9, 3.12 and 3.15). Run the tests with `pytest tests`.
Code layout: `core.py` holds all logic shared by `gui_qt.py` (Qt) and `gui.py` (Tk);
`models.py`, `readers.py`, `estimate.py`, `dataops.py` and `batch.py` do the fitting and I/O.

## Data
* **Folder of HDF5 scans** (APS POLAR / Bluesky, one scan per file such as
  `scan_000100_master.hdf`): *Open folder...*, or *Open file...* on any one of
  them. Every file is one entry in the scan list (newest selected); SPEC and other
  files in the folder are ignored, files without data (aborted scans) are skipped.
  Columns = the 1-D datasets of `entry/data`. X, Y and monitor default to the
  Bluesky hints (scanned motor, detector, monitor). Data are read only when a
  scan is shown or fitted, so large folders open in about a second. Temperatures
  from the baseline stream (`temp_*` start/end) are available in batch results.
  *Reload* (Cmd-R) picks up new scans during the experiment.
* **Folder of FIO files** (SPECTRA/HASYLAB, one scan per file): *Open folder...*, or *Open
  file...* on one of them. Columns from the `Col` lines (first column named after `Scan_type`),
  `%p` parameters as metadata, temperature columns for batch plots; files without data skipped.
* **SPEC files**, including the `.dat` files written by Bluesky: *Open file...*;
  one scan per `#S`, labels from `#L`, X/Y/monitor from `#MD hints` when present.
* Multi-entry HDF5 / NeXus files: each top-level group is a scan; NeXus
  `@default/@signal/@axes` pick x and y. *File > HDF5 tree* shows the file layout.
* ASCII columns, optional header; a 3rd column is offered as the error.
* "go to" accepts a scan number for all formats.
* Optional monitor normalization (y/mon*norm). Errors default to sqrt(counts).

## Model (diffit conventions)
Each peak has height, center, hwhm. Background `bg0 + bg1*(x-xl) + bg2*(x-xl)^2`,
xl = left edge of the fit range. Up to 10 peaks, each with its own type.

| type    | diffit | shape |
|---------|--------|-------|
| gauss   | ga/gi  | Gaussian |
| lorentz | lo     | Lorentzian |
| lorsq   | sl     | Lorentzian squared |
| lorc    | lc     | Lorentzian convolved with Gaussian resolution (HW) |
| harm / harmc | ho | damped harmonic oscillator (harmc: with resolution) |
| power   | po     | height*(x-center)^hwhm above center |
| ba      | ba     | Blech-Averbach (x = Q, center = shell radius) |
| uf      | uf     | user function, any numpy expression in x, h, c, w, u1..u10 |
| pvoigt  | (new)  | pseudo-Voigt, eta = 0.5 |

### Narrow + broad component on one peak
1. Estimate (N = 1) or Add a peak, then FIT.
2. Select it in the peak list, choose the type of the second component
   (e.g. lorentz or lorsq), press **Add component**. The new peak sits at the same
   position, 5x broader, 10x lower, with its center tied to the first peak
   ("component shares center"; untick to let it move).
3. FIT. Change the type of any peak by double-clicking its type in the peak list.

## diffit command to GUI
| diffit | pydiffit |
|---|---|
| GD, GD +/-/= | Open file, scan list, Prev/Next, go to, Reload |
| GD options AS, AP, MU, XA, AV, TA | Data > Transform / combine (sum, average, subtract, append another scan; x and y expressions; averaging) |
| WS weighting A/(sigma^2+B) | Weight A, B fields (diffit default was A=1, B=10; here B=0) |
| XR x1,x2,xe1,xe2,n... | Fit range min/max or Drag; Exclude (drag regions); Remove pts (click); Clear excl. (XR RES) |
| TC n,typ | per-peak type: peak list double-click, or Set type |
| ES n / ES -n | Estimate with N; "keep current peaks" = ES -N (adds peaks found in the residual) |
| OR | Up/Down buttons, Model > Reorder peaks |
| CP | double-click value/min/max; click vary column to fix/free |
| LC, LC CAN | expr column, right-click "Set equal to", "Constrain with expression"; Model > Cancel all constraints |
| (new) | right-click: fix/free all heights, centers, widths, background |
| HW hwhm, u1..u10 | Resolution HWHM field; Model > User function |
| BO A / BO D | Model > Bose / form factor; Data dialog "apply corrections to data" |
| FF A | Model > Bose / form factor (Brown <j0> coefficients, x = Q, s or 2theta) |
| LS urf,ll,n | FIT; method least squares or max. likelihood (Poisson, raw counts only); max evals |
| LR SS/FS | report panel (chi2, Rw, errors, integrals, strong correlations); File > Append report |
| LR RE | File > Append to results table (CSV, one row per fit) |
| SU | Fit > Summation |
| GP / WP | File > Load / Save parameters (JSON) |
| WD | File > Write data + fit |
| AF | Batch fit selected scans (start from previous result, same start values, or a fresh estimate). Results window: tick height/center/width/integral per peak in a grid (row and column "all" toggles), plus background, chi2 and column means; layouts: one panel per quantity, single plot, or normalized single plot; peaks matched between scans by position and width and numbered left to right; x = scan number, temperature (auto-detected sensor columns or SPEC #X header, with spread as x error bars) or any column; click a point to show that fit; table, CSV, save plot |
| PL, PL ALL, AX, SC, NX, NY, TI | plot updates live; Plot menu: log x/y, individual peaks, labels, autoscale; toolbar zoom |

Not ported: the Dorner kf^3 cot(theta) resolution-volume factor of BO (neutron
triple-axis only), the form-factor table file (FF L/P/D), and VMS/ILL-specific
commands (CY, FN, FE, DF, LI, SP, ZE, TP, FL).
