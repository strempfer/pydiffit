# pydiffit

Python port of the peak-fitting program DIFFIT.

pydiffit, including its Qt interface, was developed with
[Claude Code](https://claude.com/claude-code), Anthropic's AI coding assistant:
the code was written by Claude following the author's design, requests and
testing. Commits made this way carry a `Co-Authored-By: Claude` line.

**Full documentation:** <https://strempfer.github.io/pydiffit/pydiffit/help.html>
(also under *Help* in the program menu bar, together with a short history); all versions
in detail in [`CHANGELOG.md`](CHANGELOG.md).

## Installation

pydiffit is on GitHub: <https://github.com/strempfer/pydiffit> (public, no GitHub
account needed). Released versions are tagged, e.g. `v0.9.8`.
Leave out `@v0.9.8` below to get the newest version on `main`.

### pip install from PyPI (simplest)

    python -m pip install pydiffit                # or "pydiffit[all]": all optional packages
    pydiffit [file or folder]

Python 3.9 or newer; pip also installs PySide6 (Qt) and the other dependencies.
Works on macOS, Linux and Windows. On Windows start it with `pydiffit` or
`python -m pydiffit` (`pydiffit.sh` is for macOS and Linux).
Update with `python -m pip install --upgrade pydiffit`. In a conda environment,
create it from `environment.yml` first (see 1.) and then run pip.

### 1. Clone with git and use conda (recommended for development)

    git clone https://github.com/strempfer/pydiffit.git
    cd pydiffit
    git checkout v0.9.8                           # optional: a released version
    conda env create -f environment.yml           # once
    conda activate pydiffit
    ./pydiffit.sh [file or folder]

To get a `pydiffit` command, install it into the environment (use `python -m pip`,
so that the environment's pip is used and not a system pip):

    python -m pip install -e .
    pydiffit [file or folder]

Update later with `git pull` (no reinstall needed with `-e`). This way includes
the examples and tests.

### 2. pip install directly from GitHub

    python -m pip install "git+https://github.com/strempfer/pydiffit.git@v0.9.8"
    pydiffit [file or folder]

pip also installs PySide6 and the other dependencies. In a conda environment,
install those with conda first (`conda env create -f environment.yml`, see 1.) and then
run pip. Update with `python -m pip install --upgrade` and the same URL.
Examples and tests are not installed.

### 3. One conda command

[`environment-git.yml`](https://github.com/strempfer/pydiffit/blob/main/environment-git.yml) creates an environment named
`pydiffit` with all dependencies and pydiffit itself (from GitHub, via pip). Download
that single file and run:

    conda env create -f environment-git.yml
    conda activate pydiffit
    pydiffit [file or folder]

### 4. Download a ZIP (no git)

On the GitHub page use *Code > Download ZIP* for the newest version, or for a
release <https://github.com/strempfer/pydiffit/archive/refs/tags/v0.9.8.zip>. Unpack it and
continue as in 1. (without `git clone` and `git checkout`):

    cd pydiffit-0.9.5                              # or pydiffit-main
    conda env create -f environment.yml
    conda activate pydiffit
    ./pydiffit.sh [file or folder]

### Linux

    pydiffit --install-desktop      # or: ./pydiffit.sh --install-desktop

adds pydiffit with its icon to the application menu (GNOME, KDE, Xfce, ...): a
`pydiffit.desktop` file in `~/.local/share/applications` that starts it with the
same Python, e.g. the conda environment. `--uninstall-desktop` removes it again.

If the window does not open, `pydiffit --info` checks the display. Usual reasons:

* *Could not load the Qt platform plugin "xcb"*: Qt 6.5 or newer needs
  `libxcb-cursor0` (`sudo apt install libxcb-cursor0`, or `sudo dnf install
  xcb-util-cursor`, or `conda install -c conda-forge xcb-util-cursor` in the environment).
* No display over ssh: log in with `ssh -X` (or `-Y`). Over slow connections a
  remote desktop (NoMachine, VNC) is smoother.
* Wayland problems: `QT_QPA_PLATFORM=xcb pydiffit` uses X11 (XWayland) instead.
* High-resolution screens: `QT_SCALE_FACTOR=1.5 pydiffit`.

Large scan folders (thousands of files, also on NFS) open at once: the file names
are listed first and the files are read in the background while you work.

### Procedures without a window

*Fit > Save procedure* stores model, fit range, data settings and the batch settings
(`p<scan>.json`); repeat them on other data without the GUI:

    pydiffit --run p63.json /data/sample2 --scans 100,180,2 --out /data/results

### Without conda, and checks

`python -m pip install -r requirements.txt` in the unpacked or cloned directory
installs the dependencies (including PySide6). Optional packages: `mcp` for Ask
Claude, `xraydb` for tabulated absorption coefficients (absorption from
fluorescence), and `pyqtgraph` with `hdf5plugin` for the PAD images (ROI):
`python -m pip install mcp xraydb pyqtgraph hdf5plugin`, or as extras
`pydiffit[mcp]`, `pydiffit[xraydb]`, `pydiffit[images]`, `pydiffit[all]`. pydiffit
starts without any of them. `pydiffit --info` (or
`./pydiffit.sh --info`) shows the version, Python and whether PySide6 loads.
Requires Python 3.9 or newer (tested with 3.9, 3.12 and 3.15). Run the tests with `pytest tests`; GitHub Actions runs them on Linux (Ubuntu, Python 3.9, 3.12, 3.13) after every push.
Code layout: `core.py` holds the main-window logic (with `session.py` and `follow.py`), `results.py` the batch results window, `common.py` shared helpers, `gui_qt.py` the Qt interface;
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
* **EPICS scan files** (`.mda`): one scan per file, columns named by their PVs; maps skipped.
* **SPEC files**, including the `.dat` files written by Bluesky: *Open file...*;
  one scan per `#S`, labels from `#L`, X/Y/monitor from `#MD hints` when present.
* Multi-entry HDF5 / NeXus files (`.nxs`, `.nx5`, `.h5`, ...): each top-level group is a
  scan; NeXus `@default/@signal/@axes` pick x and y (else the NXdata group), an NXmonitor
  is the monitor, the NXsample temperature a temperature. *File > HDF5 tree* shows the file layout.
* ASCII columns, optional header; a 3rd column is offered as the error.
* **PAD images (ROI)** (pixel array detector: Eiger, Lambda): re-sum the PAD frames, which are
  in their own file beside the scan, over an ROI of your own. Scans with frames are blue (green: Vortex spectra, red: both);
  tick *use PAD ROI* (ROI centre and width under the weights) and Y becomes `eiger_roi` or
  `lamb_roi`. *File > PAD images* (Ctrl+I) shows the frames and can tick ROIs 2-4, which
  then come along as `eiger_roi2`..`eiger_roi4` (for Y or the monitor); batch runs can use the
  ROIs. *File > Fluorescence spectra* (Ctrl+E) does the same for a multi-element
  fluorescence detector (Vortex): spectra per element, an energy band as ROI, dead-time
  corrected sums as `vortex_roi`; tick *use Vortex ROI* to fit and batch-fit them. Needs `pip install pydiffit[images]` (pyqtgraph, hdf5plugin).
* Up / Down in the scan list step through the scans.
* Optional monitor normalization (y/mon*norm). Errors default to sqrt(counts); data below 1
  (currents, ratios) get one error from the scan's noise.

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
| powerbelow | (new) | height*(center-x)^hwhm below center (order parameter vs T, center = T_c) |
| ba      | ba     | Blech-Averbach (x = Q, center = shell radius) |
| uf      | uf     | user function, any numpy expression in x, h, c, w, u1..u10 |
| pvoigt  | (new)  | pseudo-Voigt, eta = 0.5 |
| pvoigtf | (new)  | pseudo-Voigt with free eta (4th parameter p<k>_shape) |
| pearson7 | (new) | Pearson VII, exponent m = shape (1 Lorentzian ... large Gaussian) |
| splitgauss | (new) | asymmetric Gaussian, HWHM w(1-a) left / w(1+a) right, a = shape |
| edge    | (new)  | knife-edge scan: erf step h/2*(1+erf(sqrt(ln2)*(x-c)/w)); beam FWHM = 2w (full width in the report) |
| atan    | (new)  | arctan step h*(1/2+arctan((x-c)/w)/pi), e.g. an XAS absorption edge (Lorentzian broadening, w = core-hole hwhm); h < 0 for a falling step |
| kiessig | (new)  | X-ray reflectivity of one film: h*(0.1/q)^4*exp(-q^2 w^2)*(1+m*cos(q'c)), q' = sqrt(q^2-qc^2); c = thickness, w = roughness, m = shape; x as 2theta, theta or q (Model > XRR settings) |

For XAS edges use `atan` (Lorentzian) or `edge` (Gaussian): height = edge jump,
center = edge energy; add a `lorentz` or `pvoigt` peak for the white line.

### Narrow + broad component on one peak
1. Estimate (N = 1) or Add a peak, then FIT.
2. Select it in the peak list, choose the type of the second component
   (e.g. lorentz or lorsq), press **Add component**. The new peak sits at the same
   position, 5x broader, 10x lower, with its center tied to the first peak
   ("component shares center"; untick to let it move).
3. FIT. Change the type of any peak by double-clicking its type in the peak list.

### Polarization analysis (Stokes parameters)
Batch-fit the analyzer rocking scans at a series of analyzer rotations eta', plot the
integral against `md:huber_euler_ana_eta` (or `md:huber_hp_ana_eta`), *Send to main
window*, then *Fit > Stokes fit*: I(eta') = I0 (1 + P1 cos 2eta' + P2 sin 2eta') gives
I0, P1, P2, P_lin, the angle psi and |P3|, with errors.

## Beyond diffit
* **Average of marked scans** (*Average marked*): the average is shown and fitted like
  a scan, errors propagated through the interpolation; batch runs can fit groups of
  averaged scans.
* **Simultaneous fit** of a scan series with shared parameters (e.g. the resolution
  width `p*_hwhm`, a line shape or the background): one value for all scans, the rest
  per scan; weak or overlapping peaks give more stable heights.
* **Absorption from fluorescence** (*Model > Absorption from fluorescence*;
  Brückel et al. 2001), with tabulated coefficients when `xraydb` is installed.
* **Knife-edge scans**: type `edge`, *Estimate* finds every step, *Plot > Derivative*
  shows the beam profile.
* **Jupyter notebooks**: `pydiffit.nb` fits without the window, with PAD/Vortex ROIs
  (`nb.pad_roi`, `nb.vortex_roi`) and data operations (`nb.data(..., other=, op=)`), see
  `examples/pydiffit_notebook.ipynb`:

      from pydiffit import nb
      s = nb.load("data.h5", 3)
      f = nb.fit(*nb.data(s), "gauss", n=1)
      print(f.report()); f.plot()
      nb.batch("data.h5", "1-10", "gauss", n=1)   # one row per scan

  Jupyter installed elsewhere: register the pydiffit environment as a kernel
  (`python -m pip install ipykernel; python -m ipykernel install --user --name pydiffit`)
  and choose it in Jupyter; see the help, *Jupyter notebooks*.

* **Font size** (*View* menu, Ctrl++ / Ctrl+- / Ctrl+0): text of all windows from 60 % to
  300 %; fields, tables, plots and window sizes follow; kept for the next start.

* **Ask Claude** (*Fit > Ask Claude*, Ctrl+K; needs `mcp`): requests in plain language,
  e.g. "fit two Lorentzians to scans 260-344 and plot the intensity against phi",
  carried out in the window with the same functions as the buttons. Claude in a
  terminal can work in the open window through `pydiffit.mcp_server --gui`.

## diffit command to GUI
| diffit | pydiffit |
|---|---|
| GD, GD +/-/= | Open file, scan list (Up/Down), Reload |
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
| LR SS/SL/FS | report panel (chi2, Rw, errors, integrals, strong correlations); Fit > Long listing; File > Append report |
| LR RE | Add to results (fit panel), then Write fit results / Save CSV in the batch results window |
| SU | Fit > Summation; summation run in Batch run |
| FITRES (separate program) | Batch results window: plot against any quantity, select scans by range, compare with other runs; Write fit results writes a column file that opens like a scan |
| TP | temperatures in batch results |
| GP / WP | File > Load / Save parameters (JSON) |
| WD | File > Write data + fit |
| AF | Batch fit selected scans (start from previous result, same start values, a fresh estimate for every scan, or an estimate of the first scan followed by previous result or same start values). Results window: tick height/center/width/integral per peak in a grid (row and column "all" toggles), plus background, chi2 and column means; layouts: one panel per quantity, single plot, or normalized single plot; peaks matched between scans by position and width and numbered left to right; x = scan number, temperature (auto-detected sensor columns or SPEC #X header, with spread as x error bars) or any column; click a point to show that fit; table, CSV, save plot |
| PL, PL ALL, AX, SC, NX, NY, TI | plot updates live; Plot menu: log x/y, individual peaks, labels, autoscale; toolbar zoom |

Not ported: the Dorner kf^3 cot(theta) resolution-volume factor of BO (neutron
triple-axis only), the form-factor table file (FF L/P/D), and VMS/ILL-specific
commands (CY, FN, FE, DF, LI, SP, FL), not needed with HDF5 folders and the scan list.

## Software used and citations

Fits are made with [lmfit](https://lmfit.github.io/lmfit-py/) (`lmfit.minimize`,
Levenberg-Marquardt `leastsq`, i.e. MINPACK through SciPy); the simultaneous fit of a
series uses SciPy's `least_squares`. Please cite lmfit (and SciPy) when publishing fits
made with pydiffit:

* M. Newville, T. Stensitzki, D. B. Allen, A. Ingargiola, *LMFIT: Non-Linear Least-Square
  Minimization and Curve-Fitting for Python*, Zenodo (2014), doi:10.5281/zenodo.11813.
* P. Virtanen et al., *SciPy 1.0: fundamental algorithms for scientific computing in
  Python*, Nature Methods 17 (2020) 261-272, doi:10.1038/s41592-019-0686-2.

Also used: NumPy (Harris et al., Nature 585 (2020) 357), Matplotlib (Hunter, Comput. Sci.
Eng. 9 (2007) 90), h5py, Qt for Python (PySide6); optionally pyqtgraph, hdf5plugin, xraydb
and mcp. Full references in the help (*History and credits*).

## License

Copyright (c) 2026, Jörg Strempfer.
pydiffit is licensed under the [Creative Commons Attribution 4.0 International
Public License](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see
[`LICENSE`](https://github.com/strempfer/pydiffit/blob/main/LICENSE).
