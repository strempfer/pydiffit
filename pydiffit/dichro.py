"""Polarization-switching (dichro) scans: the helicities of each point combined.

POLAR's dichro scans (Bluesky hint ``polarization: dichro``) measure every point
of the scan in a group of rows, one per helicity, before moving on: + - - + (4
rows) or + - (2 rows).  The phase retarder's positioner, named in the session
state (``pr_setup: positioner``, e.g. pr2_pzt_localdc), is a column of the scan
and tells the helicity of each row: its high value is +, its low value -.

Each row is divided by its own monitor first (get_xy), then the rows of a group
are combined: P and M are the means of the + and - rows, and

    XMCD = P - M,  XAS = (P + M) / 2,  asymmetry = (P - M) / (P + M),

which is what Bluesky's live dichro_monitor stream shows (dichro_xmcd,
dichro_xas), with the errors propagated from the rows.  The rows of a group are
found by their order, not by x: the energy readback differs a little within one.
A group not complete (a scan stopped or still running) is left out.
Lock-in scans (``polarization: lockin``) record one row per point and need none
of this: LockAC / LockDC are columns already.
"""

import re

import numpy as np

# drop-down text -> key; the first is the default
POL_MODES = {"XMCD (P-M)": "xmcd", "XAS (P+M)/2": "xas",
             "asymmetry (P-M)/(P+M)": "asym", "+ only": "plus", "- only": "minus",
             "off (all rows)": "all"}
NOT_DICHRO = "none (not a dichro scan)"  # shown, greyed, for any other scan
POL_LABELS = {v: k for k, v in POL_MODES.items()}
POL_KEYS = tuple(POL_MODES.values())
POL_WHAT = {"xmcd": "XMCD (P-M)", "xas": "XAS (P+M)/2", "asym": "asymmetry (P-M)/(P+M)",
            "plus": "the + rows", "minus": "the - rows"}


def pol_key(mode):
    """'xmcd', 'xas', ... from a key or a drop-down text; '' / None: 'xmcd'."""
    if not mode:
        return "xmcd"
    mode = str(mode).strip()
    if mode in POL_MODES:
        return POL_MODES[mode]
    low = mode.lower()
    aliases = {"p-m": "xmcd", "difference": "xmcd", "sum": "xas", "average": "xas",
               "+": "plus", "-": "minus", "rows": "all", "all rows": "all", "none": "all",
               "off": "all", "old": "all"}
    low = aliases.get(low, low)
    if low not in POL_KEYS:
        raise ValueError(f"polarization {mode!r}: one of " + ", ".join(POL_KEYS))
    return low


def polarization_meta(hints, session_state=None, num_points=None):
    """The scan metadata of a dichro scan: {'polarization', 'pol_positioner',
    'num_points'} from Bluesky's hints and session state, each a dict or the
    text a file keeps it as (YAML in a NeXus master, python-dict text in a SPEC
    file).  Entries not found are left out."""
    out = {}
    if isinstance(hints, dict):
        pol = hints.get("polarization")
    else:
        m = re.search(r"polarization'?\s*:\s*'?([\w-]+)", _text(hints))
        pol = m.group(1) if m else None
    if pol:
        out["polarization"] = str(pol).lower()
    pos = None
    if isinstance(session_state, dict):
        pos = (session_state.get("pr_setup") or {}).get("positioner")
    else:
        text = _text(session_state)
        m = re.search(r"pr_setup'?\s*:(.*?)(?:\n\S|\}\s*,\s*'\w+'\s*:|\Z)", text, re.S)
        if m:
            p = re.search(r"positioner'?\s*:\s*'?([\w.-]+)", m.group(1))
            pos = p.group(1) if p else None
    if pos:
        out["pol_positioner"] = str(pos)
    try:
        if num_points:
            out["num_points"] = int(num_points)
    except (TypeError, ValueError):
        pass
    return out


def _text(v):
    if v is None:
        return ""
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return str(v)


def row_signs(scan):
    """+1 / -1, the helicity of each row of a dichro scan, 0 for a row without a
    reading; None for any other scan (or a dichro scan whose helicities cannot be
    told)."""
    meta = getattr(scan, "meta", None) or {}
    if str(meta.get("polarization", "")).lower() != "dichro":
        return None
    cols = scan.columns
    n = len(next(iter(cols.values()), ()))
    if not n:
        return None
    pos = meta.get("pol_positioner")
    npts = meta.get("num_points")
    if pos in cols:
        v = np.asarray(cols[pos], float)
        fin = np.isfinite(v)
        if not fin.any():
            return None
        # each point against its own rows: a retarder angle follows the energy
        # (pr3_th), so a threshold for the whole scan would not do
        sizes = [2, 4, 6, 8]
        if npts and n % int(npts) == 0 and n // int(npts) in sizes:
            sizes.insert(0, n // int(npts))
        for k in dict.fromkeys(sizes):
            unit = _unit(v, fin, k)
            if unit is not None:
                return np.where(fin, np.resize(unit, n), 0)
        # one row so far (a run just started); else no pattern, or no movement
        return np.ones(1, int) if n == 1 else None
    # no positioner column: POLAR's patterns, if the scan is complete
    if npts and n % int(npts) == 0 and n // int(npts) in (2, 4):
        unit = (1, -1, -1, 1) if n // int(npts) == 4 else (1, -1)
        return np.tile(unit, n // len(unit))
    return None


def _unit(v, fin, k):
    """The helicities of one point (+1 / -1 for each of its k rows) if the
    positioner values v, in groups of k rows, are above / below their group's
    mean in the same pattern for (nearly) every group, with both helicities;
    else None."""
    g = len(v) // k
    if g == 0:
        return None
    V, F = v[:g * k].reshape(g, k), fin[:g * k].reshape(g, k)
    full = F.all(1)
    if not full.any():
        return None
    V = V[full]
    d = V - V.mean(1, keepdims=True)
    tiny = 1e-9 * max(1.0, np.abs(V).max())
    if (np.abs(d) <= tiny).any(1).all():
        return None  # the positioner does not move within a point
    S = np.sign(d).astype(int)
    patterns, counts = np.unique(S, axis=0, return_counts=True)
    best = patterns[np.argmax(counts)]
    if counts.max() < 0.8 * len(S) or not _both(best) or (best == 0).any():
        return None
    return best


def group_size(signs, num_points=None):
    """Rows per point: the period of the helicity pattern (2 for + -, 4 for
    + - - +); rows / num_points where they divide evenly.  None: no pattern."""
    signs = np.asarray(signs)
    n = len(signs)
    if num_points:
        k, r = divmod(n, int(num_points))
        if r == 0 and k >= 2 and k % 2 == 0 and _both(signs[:k]):
            return k
    for p in (2, 4, 6, 8):
        if n <= p:  # not one period further yet (a run just started)
            return p if _both(signs) else None
        if np.array_equal(signs[:n - p], signs[p:]) and _both(signs[:p]):
            return p
    return None


def _both(s):
    return (np.asarray(s) > 0).any() and (np.asarray(s) < 0).any()


def pattern(scan):
    """'+--+' (the helicities of one point), or '' for a scan that is not dichro."""
    s = row_signs(scan)
    p = group_size(s, scan.meta.get("num_points")) if s is not None else None
    if not p:
        return ""
    return "".join("+" if v > 0 else "-" if v < 0 else "?" for v in s[:p])


def combine_helicities(x, y, e, signs, mode="xmcd", num_points=None):
    """x, y, e of the rows (monitor-normalized, in the scan's order) -> one point
    per group of rows: x their mean, y as ``mode`` ('xmcd', 'xas', 'asym',
    'plus', 'minus'); errors propagated.  A group without a + or a - reading is
    left out, as are the rows of a group not complete."""
    mode = pol_key(mode)
    x, y, e = (np.asarray(a, float) for a in (x, y, e))
    if mode == "all":
        return x, y, e
    p = group_size(signs, num_points)
    if not p:  # get_xy shows the rows instead (dichro_unpaired)
        if len(y) < 2:  # the first row of a run: no point complete yet
            return x[:0], y[:0], e[:0]
        raise ValueError("the helicities of this dichro scan do not repeat in groups "
                         "(+ - or + - - +): choose 'off (all rows)' under Polarization.")
    g = len(y) // p
    m = g * p
    X, Y, E = (a[:m].reshape(g, p) for a in (x, y, e))
    S = np.asarray(signs)[:m].reshape(g, p)
    ok = np.isfinite(X) & np.isfinite(Y) & np.isfinite(E)

    def side(sel):
        w = sel & ok
        k = w.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(w, Y, 0).sum(1) / k
            err = np.sqrt(np.where(w, E ** 2, 0).sum(1)) / k
        return mean, err

    P, eP = side(S > 0)
    M, eM = side(S < 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        xm = np.where(ok, X, 0).sum(1) / ok.sum(1)
        if mode == "xmcd":
            yy, ee = P - M, np.hypot(eP, eM)
        elif mode == "xas":
            yy, ee = (P + M) / 2, np.hypot(eP, eM) / 2
        elif mode == "asym":
            s = P + M
            yy = (P - M) / s
            ee = 2 / s ** 2 * np.hypot(M * eP, P * eM)
        elif mode == "plus":
            yy, ee = P, eP
        else:
            yy, ee = M, eM
    return xm, yy, ee


def dichro_unpaired(scan):
    """A dichro scan whose helicities could not be paired into points (shown,
    and fitted, as its rows)."""
    meta = getattr(scan, "meta", None) or {}
    return str(meta.get("polarization", "")).lower() == "dichro" and not pattern(scan)
