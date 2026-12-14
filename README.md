# pydiffit

Peak fitting of diffraction scans: a Python port of DIFFIT for SPEC, Bluesky HDF5
(APS POLAR), FIO, EPICS `.mda`, NeXus and ASCII data.

**Documentation:** <https://strempfer.github.io/pydiffit/pydiffit/help.html> (also under
*Help* in the program); changes in [`CHANGELOG.md`](CHANGELOG.md).

Developed with [Claude Code](https://claude.com/claude-code): Claude wrote the code to the
author's design, requests and testing (commits marked `Co-Authored-By: Claude`).

## Installation

Python 3.9 or newer; macOS, Linux, Windows.

    python -m pip install pydiffit          # "pydiffit[all]": with the optional packages
    pydiffit [file or folder]

From GitHub, for development (conda):

    git clone https://github.com/strempfer/pydiffit.git
    cd pydiffit
    conda env create -f environment.yml
    conda activate pydiffit
    python -m pip install -e .
    pydiffit [file or folder]

Other ways (newest from GitHub with pip, `environment-git.yml`, ZIP, Windows) and the
optional packages (`mcp`, `xraydb`, `pyqtgraph`, `hdf5plugin`, `ipykernel`) are in the
[help](https://strempfer.github.io/pydiffit/pydiffit/help.html#install).
Linux: `pydiffit --install-desktop` adds a menu entry; `pydiffit --info` checks Qt and the
display (Qt ≥ 6.5 needs `libxcb-cursor0`).

## Features

* Up to ten peaks of 17 types (Gaussian, Lorentzian, pseudo-Voigt, Pearson VII, steps for
  knife edges and XAS edges, power laws, X-ray reflectivity, user functions, ...) on a
  polynomial background, with constraints, bounds and diffit's corrections.
* Batch fits of scan series with peak matching; results plotted against scan number,
  temperature or any metadata; simultaneous fits with shared parameters; procedures
  repeated without the window (`pydiffit --run`).
* Large scan folders open at once, or experiments straight from the beamline's Bluesky
  database; *Follow new scans* during the experiment.
* PAD (Eiger, Lambda) and Vortex ROIs re-summed from the detector files; dichro scans as
  XMCD; absorption from fluorescence; Stokes parameters.
* `pydiffit.nb` for Jupyter notebooks and scripts; *Ask Claude* for plain-language
  requests in the window.

## Tests

    pytest tests

Code: `core.py` (main window logic), `gui_qt.py` (Qt), `models.py`, `readers.py`,
`estimate.py`, `dataops.py`, `batch.py`.

## Citations

Fits use [lmfit](https://lmfit.github.io/lmfit-py/) and SciPy; please cite them:

* M. Newville et al., *LMFIT: Non-Linear Least-Square Minimization and Curve-Fitting for
  Python*, Zenodo (2014), doi:10.5281/zenodo.11813.
* P. Virtanen et al., *SciPy 1.0*, Nature Methods 17 (2020) 261, doi:10.1038/s41592-019-0686-2.

## License

Copyright (c) 2026, Jörg Strempfer. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
see [`LICENSE`](https://github.com/strempfer/pydiffit/blob/main/LICENSE).
