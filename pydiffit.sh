#!/bin/bash
# Start pydiffit: ./pydiffit.sh [file or folder]
# directory of this script, following symlinks (e.g. ln -s .../pydiffit.sh ~/bin/pydiffit)
SOURCE="$0"
while [ -L "$SOURCE" ]; do
    LINKDIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    case "$SOURCE" in /*) ;; *) SOURCE="$LINKDIR/$SOURCE" ;; esac
done
DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
# use the pydiffit conda environment's python directly, so "conda activate" is not needed
if [ -z "$PYTHON" ]; then
    ENV="${PYDIFFIT_ENV:-pydiffit}"
    for C in "$CONDA_EXE" "$(command -v conda)" "$HOME"/{xraylarch,miniforge3,miniconda3,anaconda3,mambaforge}/bin/conda; do
        [ -x "$C" ] || continue
        ENVDIR="$("$C" env list 2>/dev/null | awk -v e="$ENV" '$1 == e {print $NF}')"
        [ -n "$ENVDIR" ] && [ -x "$ENVDIR/bin/python" ] && { PYTHON="$ENVDIR/bin/python"; break; }
    done
fi
PY="${PYTHON:-python}"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
    echo "pydiffit needs Python 3.9 or newer, but '$PY' is $("$PY" --version 2>&1) ($(command -v "$PY"))." >&2
    echo "Could not find the conda environment '${PYDIFFIT_ENV:-pydiffit}' (set PYDIFFIT_ENV or PYTHON)." >&2
    echo "(create it with: conda env create -f $DIR/environment.yml)" >&2
    exit 1
fi
PYTHONPATH="$DIR:$PYTHONPATH" exec "$PY" -m pydiffit "$@"
