"""File readers.  Every reader returns a list of Scan objects.

Supported formats
  * plain ASCII columns (whitespace/comma separated, '#' comments, optional
    header line with column names)
  * SPEC files (#S / #L / data blocks), one Scan per #S
  * HDF5 / NeXus.  Each top-level group (NXentry) becomes a Scan whose columns
    are all 1-D numeric datasets inside it (searched recursively) sharing the
    most common length.  NeXus @default / @signal / @axes attributes are used
    to pre-select x and y.
"""

import os
import re
import struct
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .dichro import combine_helicities, group_size, pol_key, polarization_meta, row_signs

# read HDF5 files that the data acquisition still has open (Follow new scans); set
# before h5py is imported, a setting of the user wins
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


@dataclass
class Scan:
    name: str
    columns: dict  # label -> 1-D array
    default_x: str = ""
    default_y: str = ""
    default_mon: str = ""
    meta: dict = field(default_factory=dict)

    def labels(self):
        return list(self.columns)


def _defaults(scan):
    labels = scan.labels()
    if not scan.default_x and labels:
        scan.default_x = labels[0]
    if not scan.default_y and labels:
        scan.default_y = labels[-1]
    if not scan.default_mon:
        for lab in labels:
            if re.search(r"(^|[/_])(mon|monitor|i0|ic0|seconds?)$", lab, re.I) or \
                    re.search(r"beam_?monitor", lab, re.I):
                scan.default_mon = lab
                break
    return scan


# ---------------------------------------------------------------- ASCII
def read_ascii(path):
    names = None
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                cand = s.lstrip("#").split()
                if cand and not rows:
                    names = cand
                continue
            parts = re.split(r"[\s,;]+", s)
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                if not rows:
                    names = parts  # text header line
                continue
    if not rows:
        raise ValueError(f"no numeric data found in {path}")
    ncol = min(len(r) for r in rows)
    data = np.array([r[:ncol] for r in rows])
    if not names or len(names) < ncol:
        names = [f"col{i + 1}" for i in range(ncol)]
    cols = {names[i]: data[:, i] for i in range(ncol)}
    scan = Scan(os.path.basename(path), cols, names[0], names[1] if ncol > 1 else names[0])
    # 3rd column: error of y, unless the header names it the error of another column
    # (e.g. 'T_err' after 'p1_integral', from Write fit results)
    if ncol >= 3 and not (names[2].endswith("_err") and names[2] != names[1] + "_err"):
        scan.meta["error_column"] = names[2]
    return [_defaults(scan)]


# ---------------------------------------------------------------- scan description
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _group_args(tokens, grid=False):
    """[motor, start, stop, motor2, ...] -> [(motor, start, stop, n_or_None), ...]"""
    groups, cur = [], None
    for t in tokens:
        if isinstance(t, str):
            cur = [t]
            groups.append(cur)
        elif cur is not None:
            cur.append(t)
    out = []
    for g in groups:
        nums = g[1:]
        if len(nums) >= 2:
            n = int(nums[2]) if grid and len(nums) >= 3 else None
            out.append((g[0], nums[0], nums[1], n))
    return out


def describe_scan(plan, motors, num=None, npts=None):
    """'lup  huber_euler_phi -0.5..0.5  (41 pts)'.  ``motors`` from _group_args;
    motors that do not move are left out; aborted scans show measured/planned."""
    parts = [plan] if plan else []
    moving = [m for m in motors if m[1] != m[2]] or motors[:1]
    rng = []
    for name, a, b, n in moving:
        txt = f"{name} {a:g}..{b:g}"
        if n:
            txt += f" ({n})"
        rng.append(txt)
    if rng:
        parts.append(", ".join(rng))
    if npts is not None and num and npts < num:
        parts.append(f"({npts}/{num} pts)")
    elif npts is not None or num:
        parts.append(f"({npts if npts is not None else num} pts)")
    return "  ".join(parts)


def short_label(plan, motor="", npts=None, num=None):
    """List label: 'lup huber_euler_phi  (21 pts)'; aborted scans '(33/51 pts)'."""
    text = " ".join(t for t in (plan, motor) if t)
    if npts is not None and num and npts < num:
        text += f"  ({npts}/{num} pts)"
    elif npts is not None or num:
        text += f"  ({npts if npts is not None else num} pts)"
    return text.strip()


def main_motor(motors, hint=""):
    """Scanned motor: the Bluesky hint if given, else the first moving motor."""
    if hint:
        return hint
    moving = [m for m in motors if m[1] != m[2]] or motors
    return moving[0][0] if moving else ""


def parse_bluesky_command(cmd):
    """Plan name, motor groups and num from a Bluesky SPEC '#S' command, e.g.
    "lup(detectors=[...], num=11, args='['huber_euler_gamma', -0.05, 0.05]', ...)".
    Returns None for classic SPEC commands."""
    m = re.match(r"(\w+)\((.*)\)\s*$", cmd.strip())
    if not m:
        return None
    plan, body = m.groups()
    num = re.search(r"\bnum=(\d+)", body)
    num = int(num.group(1)) if num else None
    a = re.search(r"args='\[(.*?)\]'", body)
    tokens = []
    if a:
        for q, n in re.findall(rf"'([^']*)'|({_NUM})", a.group(1)):
            tokens.append(q if q else float(n))
    grid = plan.startswith("grid")
    motors = _group_args(tokens, grid)
    if grid and motors and not num:
        num = int(np.prod([g[3] for g in motors if g[3]]))
    return plan, motors, num


def parse_bluesky_plan_args(text):
    """Motor groups from the YAML 'plan_args' metadata of POLAR NeXus files."""
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    sec = re.search(r"^args:\s*\n(.*?)(?=^\w[\w ]*:|\Z)", text or "", re.S | re.M)
    if not sec:
        return []
    tokens = []
    for item in re.split(r"(?m)^- ", sec.group(1))[1:]:
        item = item.strip()
        if re.fullmatch(_NUM, item):
            tokens.append(float(item))
        else:
            nm = re.search(r"name='([\w.-]+)'", item)
            if nm:
                tokens.append(nm.group(1))
            elif re.fullmatch(r"'?[\w.-]+'?", item) and item.strip("'") not in ("true", "false"):
                tokens.append(item.strip("'"))
    return tokens


def parse_classic_spec_command(cmd):
    """Classic SPEC macros: 'ascan th 1 2 20 1', 'hklscan h1 h2 k1 k2 l1 l2 N t',
    'a2scan m1 s1 e1 m2 s2 e2 N t', 'mesh m1 s1 e1 n1 m2 s2 e2 n2 t' (and the d*/lup
    relative versions).  Returns (plan, motors, num) or None."""
    w = cmd.split()
    if not w:
        return None
    plan, a = w[0], w[1:]

    def f(v):
        return float(v)

    try:
        if plan in ("hklscan", "hscan", "kscan", "lscan") and len(a) >= 7 and plan == "hklscan":
            motors = [("H", f(a[0]), f(a[1]), None), ("K", f(a[2]), f(a[3]), None),
                      ("L", f(a[4]), f(a[5]), None)]
            return plan, motors, int(f(a[6])) + 1
        if plan in ("Escan", "escan") and len(a) >= 3:
            return plan, [("E", f(a[0]), f(a[1]), None)], int(f(a[2])) + 1
        if plan in ("ascan", "dscan", "lup") and len(a) >= 4:
            return plan, [(a[0], f(a[1]), f(a[2]), None)], int(f(a[3])) + 1
        m = re.fullmatch(r"([ad])(\d)scan", plan)
        if m:
            k = int(m.group(2))
            if len(a) >= 3 * k + 1:
                motors = [(a[3 * i], f(a[3 * i + 1]), f(a[3 * i + 2]), None) for i in range(k)]
                return plan, motors, int(f(a[3 * k])) + 1
        if plan in ("mesh", "dmesh") and len(a) >= 8:
            n1, n2 = int(f(a[3])) + 1, int(f(a[7])) + 1
            return plan, [(a[0], f(a[1]), f(a[2]), n1), (a[4], f(a[5]), f(a[6]), n2)], n1 * n2
        if plan in ("timescan", "loopscan", "ct", "count"):
            return plan, [], None
    except (ValueError, IndexError):
        return None
    return None


# ---------------------------------------------------------------- SPEC
def is_spec(path):
    try:
        with open(path, errors="replace") as f:
            head = f.read(20000)
    except OSError:
        return False
    return bool(re.search(r"^#S \d+", head, re.M))


def read_spec(path):
    scans = []
    cur = None
    onames = {}  # '#O<n>' motor names (file header), used with each scan's '#P<n>'

    def finish():
        if cur and cur["rows"]:
            ncol = min(len(r) for r in cur["rows"])
            data = np.array([r[:ncol] for r in cur["rows"]])
            if len(cur["labels"]) != ncol and len(cur["raw_L"].split()) == ncol:
                cur["labels"] = cur["raw_L"].split()  # Bluesky SPEC writer: single spaces
            labels = cur["labels"][:ncol] or [f"col{i + 1}" for i in range(ncol)]
            labels += [f"col{i + 1}" for i in range(len(labels), ncol)]
            cols = {lab: data[:, i] for i, lab in enumerate(labels)}
            meta = {"command": cur["cmd"]}
            meta.update(cur["temps"])
            for n, vals in cur["P"].items():  # motor positions at scan start
                for name, v in zip(onames.get(n, []), vals):
                    meta[f"md:{name}"] = v
            meta.update(cur["md"])
            meta.update(polarization_meta(cur["hints"], cur.get("session_state"),
                                          (cur.get("num_points") or "").strip() or None))
            parsed = parse_bluesky_command(cur["cmd"]) or parse_classic_spec_command(cur["cmd"])
            if parsed:
                plan, motors, num = parsed
                motor = main_motor(motors, _bluesky_hints(cur["hints"])[0])
                cur["name"] = f"#S {cur['num']:<4} " + short_label(plan, motor,
                                                                   len(cur["rows"]), num)
            else:
                cur["name"] = f"#S {cur['num']:<4} {' '.join(cur['cmd'].split())}" \
                              f"  ({len(cur['rows'])} pts)"
            hx, hy, hm = _bluesky_hints(cur["hints"])
            if not hx and parsed:
                # classic SPEC: the moving motor of the command, if it is a column
                # (hklscan always lists H first, even for an L scan)
                lower = {c.lower(): c for c in cols}
                mm = main_motor(parsed[1])
                if mm.lower() in lower:
                    hx = lower[mm.lower()]
            scan = Scan(cur["name"], cols, hx if hx in cols else labels[0],
                        hy if hy in cols else labels[-1], hm if hm in cols else "", meta=meta)
            scans.append(_defaults(scan))

    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("#S "):
                finish()
                parts = line[3:].split(None, 1)
                cur = {"name": f"#S {parts[0]}", "num": parts[0],
                       "cmd": parts[1].strip() if len(parts) > 1 else "",
                       "labels": [], "rows": [], "temps": {}, "raw_L": "", "hints": "",
                       "P": {}, "md": {}}
            elif re.match(r"#O\d+ ", line):
                n = int(line[2:line.index(" ")])
                if n == 0:
                    onames.clear()
                onames[n] = re.split(r"\s{2,}", line[line.index(" "):].strip())
            elif cur is None:
                continue
            elif re.match(r"#P\d+ ", line):
                n = int(line[2:line.index(" ")])
                try:
                    cur["P"][n] = [float(v) for v in line.split()[1:]]
                except ValueError:
                    pass
            elif line.startswith("#Q "):
                q = line.split()[1:]
                for lab, v in zip(("Q_H", "Q_K", "Q_L"), q):
                    try:
                        cur["md"][f"md:{lab}"] = float(v)
                    except ValueError:
                        pass
            elif line.startswith("#X ") or line.startswith("#U "):
                # temperature controller line, e.g. '#X Control: 41K  Sample: 41.116K'
                for name, val in re.findall(r"(\w+):\s*([-+\d.]+)\s*K\b", line[3:]):
                    if float(val) != 0:
                        cur["temps"][f"T_{name} (header)"] = float(val)
                bare = re.fullmatch(r"#X\s+([-+]?\d[\d.eE+-]*)\s*", line.rstrip())
                if bare and float(bare.group(1)) != 0:  # '#X 7.4861' (NSLS-II 4-ID)
                    cur["temps"]["T_X (header)"] = float(bare.group(1))
                # user values, e.g. '#U Energy: 2.8387', '#U AMI_Field: 0.000 kG'
                m = re.match(r"#U\s+([^:]+):\s*([-+]?\d[\d.eE+-]*)(\s|$)", line)
                if m:
                    try:
                        cur["md"][f"md:{m.group(1).strip()}"] = float(m.group(2))
                    except ValueError:
                        pass
            elif line.startswith("#MD hints"):
                cur["hints"] = line
            elif line.startswith("#MD session_state") or line.startswith("#MD num_points"):
                cur[line.split()[1]] = line.split("=", 1)[-1]
            elif line.startswith("#L "):
                cur["raw_L"] = line[3:].strip()
                cur["labels"] = re.split(r"\s{2,}", cur["raw_L"])
            elif line.startswith("#") or not line.strip():
                continue
            else:
                try:
                    cur["rows"].append([float(v) for v in line.split()])
                except ValueError:
                    pass
    finish()
    return scans


# ---------------------------------------------------------------- HDF5
HDF5_EXT = (".h5", ".hdf5", ".hdf", ".nxs", ".nx5", ".he5")
TEMP_PATTERN = re.compile(r"temp|samp.?k$|cont.?k$|^t$|_t$|^t_?sample|kelvin|lakeshore|cryo"
                          r"|deg.?k$", re.I)  # T-DegK: NSLS-II 4-ID SPEC
BASELINE_TEMP = re.compile(r"temp|lakeshore|kelvin|cryo", re.I)


def is_hdf5(path):
    try:
        with open(path, "rb") as f:
            return f.read(8) == b"\x89HDF\r\n\x1a\n"
    except OSError:
        return False


def _attr_str(obj, key):
    v = obj.attrs.get(key)
    if v is None:
        return None
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray):
        v = v.tolist()
        if isinstance(v, list):
            return [s.decode() if isinstance(s, bytes) else str(s) for s in v]
    return str(v)


def _collect_1d(group, base=""):
    import h5py

    found = {}
    for key, item in group.items():
        rel = f"{base}/{key}" if base else key
        if isinstance(item, h5py.Group):
            found.update(_collect_1d(item, rel))
        elif isinstance(item, h5py.Dataset):
            if item.dtype.kind in "iuf" and item.ndim == 1 and item.shape[0] > 1:
                found[rel] = item
            elif item.dtype.kind in "iuf" and item.ndim == 2 and 1 in item.shape:
                found[rel] = item
    return found


def _nexus_defaults(group):
    """Return (signal_path, axis_path) relative to group, or (None, None)."""
    import h5py

    g, rel = group, ""
    for _ in range(4):
        d = _attr_str(g, "default")
        if not (isinstance(d, str) and d in g and isinstance(g[d], h5py.Group)):
            if isinstance(_attr_str(g, "signal"), str):
                break
            # no 'default': the (first) NXdata group, as NeXus readers do
            d = next((k for k, v in g.items() if isinstance(v, h5py.Group)
                      and (_attr_str(v, "NX_class") == "NXdata"
                           or isinstance(_attr_str(v, "signal"), str))), None)
        if d is not None:
            g = g[d]
            rel = f"{rel}/{d}" if rel else d
            continue
        break
    sig = _attr_str(g, "signal")
    if not isinstance(sig, str) or sig not in g:
        return None, None
    axes = _attr_str(g, "axes")
    if isinstance(axes, str):
        axes = [axes]
    ax = axes[0] if axes and axes[0] in g else None
    join = (lambda n: f"{rel}/{n}" if rel else n)
    return join(sig), (join(ax) if ax else None)


def _nexus_monitor_and_sample(group, scan):
    """NeXus extras: the data of an NXmonitor group as default monitor, numbers of
    the NXsample group as metadata (temperature as 'T_sample (NXsample)')."""
    import h5py

    found = []
    group.visititems(lambda n, o: found.append((n, o)) if isinstance(o, h5py.Group) and
                     _attr_str(o, "NX_class") in ("NXmonitor", "NXsample") else None)
    for path, g in found:
        if _attr_str(g, "NX_class") == "NXmonitor":
            mon = f"{path}/data"
            if mon in scan.columns and not scan.default_mon:
                scan.default_mon = mon
            continue
        for key, d in g.items():
            if not isinstance(d, h5py.Dataset) or d.dtype.kind not in "iuf" or d.size == 0:
                continue
            v = float(np.nanmean(np.asarray(d[()], float)))
            if key.lower() == "temperature":
                scan.meta["T_sample (NXsample)"] = v
            else:
                scan.meta[f"md:sample/{key}"] = v


def _scan_from_group(name, group):
    dsets = _collect_1d(group)
    if not dsets:
        return None
    length = Counter(int(np.prod(d.shape)) for d in dsets.values()).most_common(1)[0][0]
    cols = {k: np.asarray(d[()], dtype=float).ravel()
            for k, d in dsets.items() if int(np.prod(d.shape)) == length}
    sig, ax = _nexus_defaults(group)
    scan = Scan(name, cols)
    if sig in cols:
        scan.default_y = sig
    if ax in cols:
        scan.default_x = ax
    _nexus_monitor_and_sample(group, scan)
    title = group.get("title")
    if title is not None:
        try:
            t = title[()]
            scan.meta["title"] = t.decode() if isinstance(t, bytes) else str(t)
        except Exception:
            pass
    return _defaults(scan)


def read_hdf5(path):
    import h5py

    scans = []
    with h5py.File(path, "r") as f:
        groups = [(k, v) for k, v in f.items() if isinstance(v, h5py.Group)]
        for key, grp in groups:
            s = _scan_from_group(key, grp)
            if s:
                scans.append(s)
        # datasets directly at the root (or file without groups)
        root_only = {k: v for k, v in f.items() if isinstance(v, h5py.Dataset)}
        if root_only or not scans:
            s = _scan_from_group("/", f) if not scans else None
            if s is None and root_only:
                tmp = {k: np.asarray(v[()], float).ravel() for k, v in root_only.items()
                       if v.dtype.kind in "iuf" and v.size > 1}
                if tmp:
                    n = Counter(len(v) for v in tmp.values()).most_common(1)[0][0]
                    s = _defaults(Scan("/", {k: v for k, v in tmp.items() if len(v) == n}))
            if s:
                scans.insert(0, s)
    if not scans:
        raise ValueError(f"no 1-D numeric datasets found in {path}")
    return scans


def hdf5_tree(path):
    """Text listing of an HDF5 file (for the 'Inspect' window)."""
    import h5py

    lines = []

    def visit(name, obj):
        depth = name.count("/")
        if isinstance(obj, h5py.Dataset):
            lines.append(f"{'  ' * depth}{name.split('/')[-1]}  {obj.shape} {obj.dtype}")
        else:
            lines.append(f"{'  ' * depth}{name.split('/')[-1]}/")

    with h5py.File(path, "r") as f:
        f.visititems(visit)
    return "\n".join(lines)


# ---------------------------------------------------------------- FIO
FIO_EXT = (".fio",)


def is_fio(path):
    if not path.lower().endswith(FIO_EXT):
        return False
    try:
        with open(path, errors="replace") as f:
            head = f.read(4000)
    except OSError:
        return False
    return "%d" in head or "%p" in head or "%c" in head


def _fio_default_y(cols, x):
    """Detector column: not constant and not a copy of the scanned motor; among
    names like DETECTOR, COUNTS, APD, LAMBDA, C01 (counter) the one with the
    clearest peak (max above the median in units of the median absolute deviation),
    else the first candidate.  Monitors
    such as P09's exp_vfc01 hardly vary and lose against the counter exp_c01."""
    names = list(cols)
    xv = cols[x]
    cand = []
    for n in names[1:]:
        v = cols[n]
        if np.ptp(v) == 0:
            continue
        if np.ptp(xv) > 0 and abs(np.corrcoef(v, xv)[0, 1]) > 0.999:
            continue  # motor readback, H/K/L of the same scan, ...
        cand.append(n)
    if not cand:
        return names[1] if len(names) > 1 else x
    def contrast(n):
        v = np.asarray(cols[n], float)
        v = v[np.isfinite(v)]
        if not len(v):
            return -np.inf
        if len(v) >= 3:  # 3-point running median: a single spike is no peak
            v = np.median(np.stack([v[:-2], v[1:-1], v[2:]]), axis=0)
        med = np.median(v)  # peak height in units of the typical scatter (robust)
        mad = 1.4826 * np.median(np.abs(v - med))
        return (v.max() - med) / (mad + 1e-12 * (abs(med) + 1))

    named = [n for n in cand
             if re.search(r"detector|counts?$|apd|lambda|(^|[_/])c0?1$|point", n, re.I)]
    return max(named, key=contrast) if named else cand[0]


def read_fio(path):
    """SPECTRA / HASYLAB '.fio' file: one scan.

    Sections: '%c' comments ('Key: value', e.g. Scan_type, Start_time), '%p'
    parameters ('key = value': motor positions, wavelength, ring current ...),
    '%d' data ('Col n name type' lines, then numbers).  Numeric parameters and
    comments become metadata 'md:<key>'.  The generic first column 'xValues' is
    named after the scan type (e.g. 'WS').
    """
    meta, comments, raw_c = {}, [], []
    names, rows = [], []
    section = None
    with open(path, errors="replace") as f:
        for line in f:
            st = line.strip()
            if not st or st.startswith("!"):
                continue
            if st.startswith("%"):
                section = st[1:2].lower()
                continue
            if section == "c":
                raw_c.append(st)
                m = re.match(r"([\w .-]+?)\s*:\s*(.*)$", st)
                if m and not re.match(r"\d", m.group(1)):
                    key, val = m.group(1).strip(), m.group(2).strip()
                    meta[key] = val
                    try:
                        meta[f"md:{key}"] = float(val.split()[0])
                    except (ValueError, IndexError):
                        pass
                else:
                    comments.append(st)
            elif section == "p":
                if "=" in st:
                    key, val = (t.strip() for t in st.split("=", 1))
                    try:
                        meta[f"md:{key}"] = float(val.split()[0])
                    except (ValueError, IndexError):
                        meta[key] = val
            elif section == "d":
                m = re.match(r"Col\s+(\d+)\s+(\S+)", st)
                if m:
                    names.append(m.group(2))
                    continue
                try:
                    rows.append([float(v) for v in st.split()])
                except ValueError:
                    pass
    if not rows:
        raise ValueError(f"no data in {path}")
    ncol = min(len(r) for r in rows)
    data = np.array([r[:ncol] for r in rows])
    names = names[:ncol] + [f"col{i + 1}" for i in range(len(names), ncol)]
    stem = os.path.splitext(os.path.basename(path))[0]
    # P09/online style: every column starts with the scan name ('HFB_01525_POS');
    # strip it so that columns are named alike in all files of a series
    pre = stem.upper() + "_"
    if names and all(n.upper().startswith(pre) and len(n) > len(pre) for n in names):
        names = [n[len(pre):] for n in names]
    scan_type = meta.get("Scan_type", "")
    if names and names[0].lower() in ("xvalues", "x-achse") and scan_type \
            and scan_type not in names:
        names[0] = scan_type
    seen = Counter()
    unique = []
    for n in names:  # 'y-Achse' can appear several times
        seen[n] += 1
        unique.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    cols = {n: data[:, i] for i, n in enumerate(unique)}
    if comments:
        meta["comments"] = " | ".join(comments)
    if not scan_type:  # online FIO: 'EXP_MOT17-Scan started ...'
        m = re.search(r"(\S+?)-Scan started", " ".join(raw_c))
        scan_type = m.group(1) if m else ""
    x = unique[0]
    y = _fio_default_y(cols, x)
    scan = Scan(f"{stem}  " + short_label(scan_type, "", len(rows)).strip(), cols, x, y,
                meta=meta)
    scan.path = os.path.abspath(path)
    scan.meta["format"] = "fio"
    for key in [k for k in meta if k.startswith("md:")]:
        if TEMP_PATTERN.search(key[3:]) and isinstance(meta[key], float) and meta[key]:
            meta[f"T_{key[3:]} (header)"] = meta[key]
    return _defaults(scan)


# ---------------------------------------------------------------- Bluesky
def _bluesky_hints(text):
    """(x, detector, monitor) from Bluesky 'hints' metadata, either the YAML
    text stored in POLAR NeXus files or the python-dict text of '#MD hints = ...'
    lines in SPEC files.  Missing entries are returned as ''."""
    if not text:
        return "", "", ""
    if isinstance(text, bytes):
        text = text.decode(errors="replace")
    x = det = mon = ""
    m = (re.search(r"dimensions:.*?-\s+-\s+([\w.-]+)", text, re.S)  # YAML
         or re.search(r"dimensions'?\s*:\s*\[\s*\(\s*\[\s*'([\w.-]+)'", text))  # dict
    if m:
        x = m.group(1)
    m = re.search(r"detectors\W+?(?:-\s*|\[')([\w.-]+)", text)
    if m:
        det = m.group(1)
    m = re.search(r"monitor\W+?([\w.-]+)", text)
    if m:
        mon = m.group(1)
    return x, det, mon


def _decode(v):
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray) and v.shape == ():
        return _decode(v[()])
    return v


class LazyHDF5Scan:
    """One scan per HDF5 file (APS POLAR / Bluesky NeXus layout).

    Only a little metadata is read when the folder is listed; the data columns
    (all 1-D datasets of the entry's NXdata group) and the baseline temperatures
    are read the first time ``columns`` or ``meta`` is used.
    """

    def __init__(self, path, name, default_x="", default_y="", default_mon="", meta=None,
                 data_path="entry/data"):
        self.path = path
        self.name = name
        self.default_x = default_x
        self.default_y = default_y
        self.default_mon = default_mon
        self._meta = meta or {}
        self.data_path = data_path
        self._columns = None

    def _load(self):
        import h5py

        cols = {}
        with h5py.File(self.path, "r") as f:
            g = f[self.data_path]
            for k, d in g.items():
                if isinstance(d, h5py.Dataset) and d.dtype.kind in "iuf" and d.ndim == 1 \
                        and d.shape[0] > 0:
                    cols[k] = np.asarray(d[()], float)
            entry = self.data_path.rsplit("/", 1)[0]
            # Bluesky primary stream: every signal of the scan as <name>/value.
            # entry/data is sometimes incomplete (e.g. Eiger scans), so merge.
            prim = f.get(f"{entry}/instrument/bluesky/streams/primary")
            if prim is not None:
                for k, grp in prim.items():
                    if k in cols or not isinstance(grp, h5py.Group) or "value" not in grp:
                        continue
                    d = grp["value"]
                    if d.dtype.kind in "iuf" and d.ndim == 1 and d.shape[0] > 0:
                        cols[k] = np.asarray(d[()], float)
            base = None
            for cand in (f"{entry}/instrument/bluesky/streams/baseline",):
                if cand in f:
                    base = f[cand]
            if base is not None:
                for k, grp in base.items():
                    if k.endswith("setpoint") or not isinstance(grp, h5py.Group) \
                            or "value_start" not in grp:
                        continue
                    try:
                        v0 = float(grp["value_start"][()])
                        v1 = float(grp["value_end"][()])
                    except Exception:
                        continue  # strings etc.
                    # every baseline signal (motor positions, field, energy, ...)
                    self._meta[f"md:{k}"] = (v0 + v1) / 2
                    self._meta[f"md:{k}_err"] = abs(v1 - v0) / 2
                    if BASELINE_TEMP.search(k) and not re.search(r"heater|range|power", k, re.I) \
                            and (v0 or v1):
                        self._meta[f"T_{k} (baseline)"] = (v0 + v1) / 2
                        self._meta[f"T_{k} (baseline)_err"] = abs(v1 - v0) / 2
        if cols:
            n = Counter(len(v) for v in cols.values()).most_common(1)[0][0]
            cols = {k: v for k, v in cols.items() if len(v) == n}
        self._columns = cols
        if self.default_x not in cols and cols:
            self.default_x = next(iter(cols))
        if self.default_y not in cols and cols:
            self.default_y = list(cols)[-1]
        if self.default_mon and self.default_mon not in cols:
            self.default_mon = ""

    @property
    def columns(self):
        if self._columns is None:
            self._load()
        return self._columns

    @property
    def meta(self):
        if self._columns is None:
            self._load()
        return self._meta

    def labels(self):
        return list(self.columns)


EMPTY = "empty"


def probe_scan_file(path):
    """Return a LazyHDF5Scan if ``path`` is a single-scan NeXus/Bluesky file
    (one NXentry with an NXdata group of 1-D columns), EMPTY if it is such a
    file without any data, else None."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            entries = [k for k, v in f.items() if isinstance(v, h5py.Group)]
            ename = _attr_str(f, "default")
            if not isinstance(ename, str) or ename not in f:
                if len(entries) != 1:
                    return None
                ename = entries[0]
            entry = f[ename]
            dname = _attr_str(entry, "default")
            if not isinstance(dname, str) or dname not in entry:
                dname = "data"
            if dname not in entry or not isinstance(entry[dname], h5py.Group):
                return None
            data = entry[dname]
            keys = list(data.keys())  # names only: cheap (columns are checked when loaded)
            prim = entry.get("instrument/bluesky/streams/primary")
            if prim is not None:
                keys += [k for k in prim.keys() if k not in keys]
            elif any(isinstance(v, h5py.Group) and _attr_str(v, "NX_class")
                     in ("NXmonitor", "NXsample") for v in entry.values()):
                return None  # plain NeXus with monitor / sample: read fully (read_hdf5)
            if not keys:
                return EMPTY  # scan file without data (e.g. aborted before the first point)
            meta = {}
            md = entry.get("instrument/bluesky/metadata")

            def mdv(key):
                if md is not None and key in md:
                    return _decode(md[key][()])
                return None

            hx, hy, hm = _bluesky_hints(mdv("hints"))
            motors = mdv("motors") or ""
            if not hx and motors:
                m = re.search(r"-\s*([\w.-]+)", str(motors))
                hx = m.group(1) if m else ""
            sig = _attr_str(data, "signal")
            if hy not in keys and isinstance(sig, str):
                hy = sig
            axes = _attr_str(data, "axes")
            axes = [axes] if isinstance(axes, str) else (axes or [])
            if hx not in keys and axes and axes[0] in keys:
                hx = axes[0]
            plan = mdv("plan_name") or ""
            npts = mdv("num_points")
            meta.update(polarization_meta(mdv("hints"), mdv("session_state"), npts))
            title = _decode(entry["title"][()]) if "title" in entry else ""
            for key, val in (("plan_name", plan), ("title", title), ("motor", hx),
                             ("start_time", _decode(entry["start_time"][()])
                              if "start_time" in entry else "")):
                if val:
                    meta[key] = str(val)
            stem = os.path.splitext(os.path.basename(path))[0].replace("_master", "")
            desc = (short_label(plan, hx, num=int(npts) if npts else None) if plan
                    else str(title or ""))
            label = f"{stem}  {desc}".strip()
            return LazyHDF5Scan(path, label, hx if hx in keys else "", hy if hy in keys else "",
                                hm if hm in keys else "", meta, f"{ename}/{dname}")
    except (OSError, KeyError):
        return None


def natural_key(name):
    """Sort key: cof2_11 before cof2_100."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


# ---------------------------------------------------------------- MDA
MDA_EXT = (".mda",)


class _XDR:
    """Minimal XDR reader (big endian; every int, also a C short, takes 4 bytes)."""

    def __init__(self, data, pos=0):
        self.b, self.p = data, pos

    def i(self):
        v = struct.unpack_from(">i", self.b, self.p)[0]
        self.p += 4
        return v

    def f(self):
        v = struct.unpack_from(">f", self.b, self.p)[0]
        self.p += 4
        return v

    def arr(self, n, kind):
        fmt, size = {"d": ("d", 8), "f": ("f", 4), "i": ("i", 4)}[kind]
        v = np.frombuffer(self.b, dtype=">" + fmt, count=n, offset=self.p).astype(float)
        self.p += n * size
        return v

    def raw(self):  # XDR string: length, bytes, padding to 4
        n = self.i()
        v = self.b[self.p:self.p + n]
        self.p += (n + 3) // 4 * 4
        return v

    def cs(self):  # MDA counted string: length, then (if > 0) an XDR string
        return self.raw().decode("latin-1").strip() if self.i() else ""


_MDA_DETECTOR = re.compile(r":ca\d+:read$|scaler|_cts|\.S\d+$|mca|roi|det|apd|diode|counts?$",
                           re.I)
_MDA_NOT_DETECTOR = re.compile(r"SRcurrent|energy|position|:tc\d+:|temp|\.RBV$|\.VAL$", re.I)


def _mda_default_y(cols, x):
    """Detector of an MDA scan: among detector-like PVs (current amplifiers, scalers,
    MCA ROIs, ...) that vary, the one with the clearest signal (_fio_default_y);
    ring current, energies, positions and temperatures are not taken."""
    names = [n for n in cols if n != x and not _MDA_NOT_DETECTOR.search(n)
             and np.ptp(np.asarray(cols[n], float)) > 0]
    named = [n for n in names if _MDA_DETECTOR.search(n)] or names
    if not named:
        return next((n for n in cols if n != x), x)
    sub = {x: cols[x], **{n: cols[n] for n in named}}
    return _fio_default_y(sub, x)


def is_mda(path):
    """EPICS sscan record file (saveData, XDR): '.mda' and a plausible version."""
    if not path.lower().endswith(MDA_EXT):
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
        return len(head) == 4 and 0.5 < struct.unpack(">f", head)[0] < 10
    except OSError:
        return False


def _mda_extra(x):
    """Extra PVs of an MDA file: {name: value} (numbers as float, strings as str)."""
    out = {}
    for _ in range(x.i()):
        name, _desc, kind = x.cs(), x.cs(), x.i()
        if kind == 0:  # DBR_STRING
            out[name] = x.cs()
            continue
        count, _unit = x.i(), x.cs()
        if kind == 32:  # DBR_CTRL_CHAR: a string
            raw = x.b[x.p:x.p + count]
            x.p += (count + 3) // 4 * 4
            out[name] = raw.split(b"\0")[0].decode("latin-1").strip()
            continue
        vals = x.arr(count, {29: "i", 33: "i", 30: "f", 34: "d"}.get(kind, "i"))
        out[name] = float(vals[0]) if count == 1 else vals
    return out


def read_mda(path):
    """EPICS sscan record file (synApps saveData '.mda', XDR) with a 1-D scan: one
    Scan with the positioners (readbacks) and detectors as columns, named by their
    PVs; extra PVs become metadata (md:<PV>, temperatures T_<PV>).  Scans of rank 2
    or more (maps) are not read.  Only the points measured are kept."""
    with open(path, "rb") as fh:
        data = fh.read()
    x = _XDR(data)
    version, number, rank = x.f(), x.i(), x.i()
    if rank != 1:
        raise ValueError(f"{os.path.basename(path)}: {rank}-D scan (map), not read")
    x.arr(rank, "i")  # dimensions
    x.i()  # isRegular
    p_extra = x.i()
    srank, npts, cur = x.i(), x.i(), x.i()
    name, time = x.cs(), x.cs()
    npos, ndet, ntrig = x.i(), x.i(), x.i()
    pos = []
    for _ in range(npos):
        x.i()
        pv, desc, _mode, unit, rb, rb_desc, rb_unit = (x.cs() for _ in range(7))
        pos.append((rb or pv, rb_desc or desc, rb_unit or unit))
    det = []
    for _ in range(ndet):
        x.i()
        det.append(tuple(x.cs() for _ in range(3)))
    for _ in range(ntrig):
        x.i(), x.cs(), x.f()
    n = max(0, min(cur, npts))
    cols, labels = {}, []

    def add(label, values):
        base, k = label or f"col{len(cols) + 1}", 2
        while label in cols or not label:
            label = f"{base}_{k}"
            k += 1
        cols[label] = values[:n]
        labels.append(label)

    for pv, _d, _u in pos:
        add(pv, x.arr(npts, "d"))
    for pv, _d, _u in det:
        add(pv, x.arr(npts, "f"))
    if not npos:
        cols = {"point": np.arange(n, dtype=float), **cols}
    if not cols or n == 0:
        raise ValueError(f"no data in {path}")
    meta = {"title": f"{name} {time}".strip(), "scan_number": number, "mda_version": version,
            "format": "mda"}
    if npos:
        meta["motor"] = pos[0][0]
    if p_extra:
        try:
            for key, val in _mda_extra(_XDR(data, p_extra)).items():
                if isinstance(val, float) and np.isfinite(val):
                    meta[f"md:{key}"] = val
                    if TEMP_PATTERN.search(key):
                        meta[f"T_{key} (header)"] = val
        except (struct.error, ValueError):
            pass  # extra PVs are optional; the scan is still good
    x_col = next(iter(cols))
    scan = Scan(os.path.splitext(os.path.basename(path))[0] + f"  ({n} pts)", cols, x_col,
                _mda_default_y(cols, x_col) if len(cols) > 1 else x_col, meta=meta)
    scan.path = path
    scan = _defaults(scan)
    scan.default_mon = ""  # PV names ending in _MON are readbacks, not monitors
    return [scan]


def list_scan_files(path):
    """Names of the HDF5 and FIO files of a folder, naturally sorted.  Only the
    directory is read (os.scandir), no file is opened: fast also for thousands of
    files on network file systems."""
    with os.scandir(path) as it:
        names = [e.name for e in it if not e.name.startswith(".")
                 and e.name.lower().endswith(HDF5_EXT + FIO_EXT + MDA_EXT) and e.is_file()]
    return sorted(names, key=natural_key)


PREFETCH_THREADS = 16
PREFETCH_BYTES = 4096


def _touch(path):
    try:
        with open(path, "rb") as f:
            f.read(PREFETCH_BYTES)
    except OSError:
        pass


def prefetch(paths, threads=PREFETCH_THREADS):
    """Read the first bytes of each file in background threads, in the order
    given, so that reading them afterwards is fast.

    On the beamline's network storage the first read of a file waits ~60 ms
    (it fetches a large block; open and stat alone do not), and then h5py's
    reads of the master's metadata come from memory: ~2 ms instead of ~30 ms
    a file.  The waits overlap in threads: 100 masters in 0.4 s instead of 3 s.
    Returns the executor (``stop_prefetch`` cancels what is left), or None."""
    from concurrent.futures.thread import ThreadPoolExecutor  # (the package import is lazy on 3.15)

    paths = list(paths)
    if len(paths) < 2:
        return None
    ex = ThreadPoolExecutor(min(threads, len(paths)), thread_name_prefix="pydiffit-prefetch")
    for p in paths:
        ex.submit(_touch, p)
    ex.shutdown(wait=False)  # the threads end once all are read
    return ex


def stop_prefetch(ex):
    """Cancel the files a prefetch has not started yet (another folder opened)."""
    if ex is not None:
        ex.shutdown(wait=False, cancel_futures=True)


class PendingScan:
    """List entry for a scan file of a folder that has not been read yet (or had no
    data yet: ``empty``).  Replaced by the real scan(s) once read."""

    pending = True

    def __init__(self, path, empty=False):
        self.path = path
        self.empty = empty
        stem = os.path.splitext(os.path.basename(path))[0].replace("_master", "")
        self.name = stem + ("  (no data yet)" if empty else "")
        self.default_x = self.default_y = self.default_mon = ""
        self.columns, self.meta, self._meta = {}, {}, {}

    def labels(self):
        return []


def read_folder_file(path):
    """The scan(s) of one file of a scan folder: a list of scans, EMPTY for a scan
    file without data yet (e.g. still being written), or [] if it cannot be read."""
    fn = os.path.basename(path)
    if fn.lower().endswith(FIO_EXT):
        try:
            return [read_fio(path)]
        except Exception:
            return []
    if fn.lower().endswith(MDA_EXT):  # maps (rank 2 or more) are left out
        try:
            return read_mda(path)
        except Exception:
            return []
    s = probe_scan_file(path)
    if s == EMPTY:
        return EMPTY
    if s is not None:
        return [s]
    try:
        subs = read_hdf5(path)
    except Exception:
        return []
    for sub in subs:
        sub.name = f"{fn}: {sub.name}"
        sub.path = path
    return subs


def read_folder(path):
    """All scan files of a folder (HDF5, one Scan per file, or FIO), sorted by name.

    SPEC/ASCII files in the folder are ignored.  HDF5 files that are not
    single-scan files are read with ``read_hdf5`` (one Scan per entry).  The GUI
    reads folders lazily instead (Core.open_folder) with the same functions.
    """
    scans = []
    skipped = []
    names = list_scan_files(path)
    ahead = prefetch(os.path.join(path, fn) for fn in names)
    for fn in names:
        got = read_folder_file(os.path.join(path, fn))
        if got == EMPTY or not got:
            skipped.append(fn)
        else:
            scans += got
    stop_prefetch(ahead)
    read_folder.skipped = skipped
    return scans


def is_scan_folder_file(path):
    """True for an HDF5 single-scan file, a .fio or a .mda file whose folder holds
    more such files."""
    folder = os.path.dirname(os.path.abspath(path))
    if is_fio(path):
        return sum(f.lower().endswith(FIO_EXT) for f in os.listdir(folder)) > 1
    if is_mda(path):
        return sum(f.lower().endswith(MDA_EXT) for f in os.listdir(folder)) > 1
    if not (is_hdf5(path) or path.lower().endswith(HDF5_EXT)):
        return False
    others = [f for f in os.listdir(folder) if f.lower().endswith(HDF5_EXT)]
    return len(others) > 1 and probe_scan_file(path) not in (None, EMPTY)


# ---------------------------------------------------------------- dispatch
def read_file(path):
    if is_fio(path):
        return [read_fio(path)]
    if is_mda(path):
        return read_mda(path)
    if is_hdf5(path) or path.lower().endswith(HDF5_EXT):
        return read_hdf5(path)
    if is_spec(path):
        return read_spec(path)
    return read_ascii(path)


def noise_error(y):
    """One error for a scan of non-count data: the point-to-point noise from the
    median absolute second difference (a smooth signal drops out), at least 1e-3 of
    the data span and never zero."""
    y = np.asarray(y, float)
    sigma = 0.0
    if len(y) >= 3:
        d2 = y[2:] - 2 * y[1:-1] + y[:-2]
        sigma = 1.4826 * np.median(np.abs(d2)) / np.sqrt(6)
    floor = 1e-3 * np.ptp(y) if len(y) > 1 else 0.0
    sigma = max(sigma, floor)
    return sigma if sigma > 0 else max(1e-3 * float(np.max(np.abs(y))), 1e-300)


def get_xy(scan, xcol, ycol, moncol=None, errcol=None, mon_norm=1.0, wa=1.0, wb=0.0,
           return_counts=False, pol="xmcd"):
    """Return x, y, err arrays, sorted in x and monitor-normalized.

    A dichro scan (rows of both helicities at every point, dichro.row_signs)
    gives one point per group of rows, as ``pol`` says: 'xmcd' (P - M, the
    default), 'xas', 'asym', 'plus', 'minus', or 'all' for the rows as they are;
    each row is normalized by its own monitor before.  Other scans are not
    touched by ``pol``; with it, the counts returned are None.

    Without an error column, Poisson errors sqrt(counts) are used, unless all values
    are below 1 in magnitude (currents, ratios: no counts); those get one error for
    the scan from its point-to-point noise (noise_error).  diffit's
    weighting scheme w = A/(sigma^2 + B) (data option WS) is applied as
    sigma_eff = sqrt((sigma^2 + B)/A) on the raw counts.  With
    ``return_counts`` the raw counts are returned as a 4th array.
    """
    x = np.asarray(scan.columns[xcol], float)
    y = np.asarray(scan.columns[ycol], float)
    counts = y.copy()
    if errcol:
        e = np.abs(np.asarray(scan.columns[errcol], float))
    else:
        fin = np.isfinite(y)
        if fin.any() and np.nanmax(np.abs(y[fin])) < 1:
            e = np.full_like(y, noise_error(y[fin]))
        else:
            e = np.sqrt(np.clip(np.abs(y), 1.0, None))
    if wa != 1.0 or wb != 0.0:
        e = np.sqrt((e**2 + wb) / wa)
    if moncol:
        m = np.asarray(scan.columns[moncol], float)
        m = np.where(m == 0, np.nan, m)
        y = y / m * mon_norm
        e = e / m * mon_norm
    pol = pol_key(pol)
    signs = row_signs(scan) if pol != "all" else None
    if signs is not None and group_size(signs, scan.meta.get("num_points")) is None:
        signs = None  # helicities not paired (dichro_unpaired): the rows as they are
    if signs is not None:
        # grouped by the rows' order: before anything is dropped or sorted
        x, y, e = combine_helicities(x, y, e, signs, pol, scan.meta.get("num_points"))
        counts = np.full(len(y), np.nan)
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    x, y, e, counts = x[good], y[good], e[good], counts[good]
    order = np.argsort(x, kind="stable")
    out = (x[order], y[order], e[order])
    if return_counts:
        out += (None if signs is not None else counts[order],)
    return out


def temperature_columns(scan):
    """Column names that look like temperatures (base name of HDF5 paths); columns
    that are all zero (no sensor connected) are left out."""
    out = []
    for c in scan.columns:
        if TEMP_PATTERN.search(c.split("/")[-1]):
            v = np.asarray(scan.columns[c], float)
            if np.any(np.isfinite(v) & (v != 0)):
                out.append(c)
    return out
