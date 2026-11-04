#!/bin/bash
# Start pydiffit: ./pydiffit.sh [file or folder]      (Qt interface)
#                ./pydiffit.sh --tk [file or folder] (old Tk interface)
# directory of this script, following symlinks (e.g. ln -s .../pydiffit.sh ~/bin/pydiffit)
SOURCE="$0"
while [ -L "$SOURCE" ]; do
    LINKDIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
    SOURCE="$(readlink "$SOURCE")"
    case "$SOURCE" in /*) ;; *) SOURCE="$LINKDIR/$SOURCE" ;; esac
done
DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
PY="${PYTHON:-python}"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then
    echo "pydiffit needs Python 3.9 or newer, but '$PY' is $("$PY" --version 2>&1) ($(command -v "$PY"))." >&2
    echo "Activate the conda environment first:  conda activate pydiffit" >&2
    echo "(create it with: conda env create -f $DIR/environment.yml)" >&2
    exit 1
fi
PYTHONPATH="$DIR:$PYTHONPATH" exec "$PY" -m pydiffit "$@"
