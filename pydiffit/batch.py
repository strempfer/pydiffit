"""Matching peaks between scans of a batch fit.

Peak numbers in a single fit follow the order of the model, so when the number
of peaks changes from scan to scan, "peak 1" can be a different peak in
different scans.  ``match_peaks`` assigns every fitted peak to a track by
position (and width), following peaks that drift, and renumbers the result
columns so that p1, p2, ... are the same physical peak in all scans.

The number of tracks is limited to the largest number of peaks in a single scan
(or to ``_max_peaks``, carried by the rows of a batch run with a fixed number of
peaks): a new track is only started for a scan with several peaks.  Once all
tracks exist, every peak is matched to the closest free track, however far it
moved (e.g. one peak that moves by more than a few widths between scans stays p1).
"""

import re
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

PEAK_KEY = re.compile(r"^p(\d+)_(.+)$")
MAX_COST = 4.0  # accept a match up to ~4 widths of shift (plus width mismatch)


def _peaks_in_row(row):
    ks = sorted({int(m.group(1)) for k in row if (m := PEAK_KEY.match(k))})
    out = []
    for k in ks:
        c = row.get(f"p{k}_center", np.nan)
        w = row.get(f"p{k}_hwhm", np.nan)
        if np.isfinite(c):
            out.append((k, float(c), abs(float(w)) if np.isfinite(w) and w else np.nan))
    return out


def _cost(c, w, ref_c, ref_w):
    """Shift in units of the larger width, plus the log of the width ratio."""
    ws = [v for v in (w, ref_w) if np.isfinite(v) and v > 0]
    scale = max(ws) if ws else 1.0
    cost = abs(c - ref_c) / scale
    if len(ws) == 2:
        cost += abs(np.log(w / ref_w))
    return cost


def max_tracks(rows):
    """Limit of the number of tracks: the largest ``_max_peaks`` of the rows
    (rows without it, e.g. single fits added by hand, do not count); else the
    largest number of peaks in one scan; or None without peaks."""
    lims = [int(r["_max_peaks"]) for r in rows if r.get("_max_peaks")]
    if lims:
        return max(lims)
    counts = [len(p) for p in map(_peaks_in_row, rows)]
    return max(counts) if any(counts) else None


def match_peaks(rows):
    """Return (new_rows, track_types, assignments).

    new_rows: copies of rows with peak columns renamed to track numbers (tracks
    numbered left to right by median center; peaks at the same center ordered
    narrow first).  ``peaks`` holds the type per track ('-' if absent).
    track_types: most common peak type per track.
    assignments: per row, dict {original peak number: track number}.
    """
    tracks = []  # dicts: c, w (latest reference), centers, widths, kinds
    raw_assign = []
    limit = max_tracks(rows)
    for row in rows:
        peaks = _peaks_in_row(row)
        kinds = row.get("peaks", "").split()
        assign = {}
        if peaks and tracks:
            cost = np.array([[_cost(c, w, t["c"], t["w"]) for t in tracks]
                             for _, c, w in peaks])
            ri, ci = linear_sum_assignment(cost)
            full = limit is not None and len(tracks) >= limit
            for i, j in zip(ri, ci):
                if full or cost[i, j] < MAX_COST:
                    assign[peaks[i][0]] = j
        if limit is not None:  # new tracks only up to the limit, then the closest
            for k, c, w in peaks:
                if k in assign or len(tracks) < limit:
                    continue
                used = set(assign.values())
                free = [j for j in range(len(tracks)) if j not in used]
                if free:
                    assign[k] = min(free, key=lambda j: _cost(c, w, tracks[j]["c"], tracks[j]["w"]))
        for k, c, w in peaks:
            if k not in assign:
                tracks.append({"c": c, "w": w, "centers": [], "widths": [], "kinds": Counter()})
                assign[k] = len(tracks) - 1
        for k, c, w in peaks:
            t = tracks[assign[k]]
            if row.get("ok", True):  # failed fits do not move the reference
                t["c"], t["w"] = c, w if np.isfinite(w) else t["w"]
            t["centers"].append(c)
            t["widths"].append(w)
            if k - 1 < len(kinds):
                t["kinds"][kinds[k - 1]] += 1
        raw_assign.append(assign)

    # number tracks left to right
    def sort_key(j):
        t = tracks[j]
        return (round(float(np.median(t["centers"])), 12),
                float(np.nanmedian(t["widths"])) if np.any(np.isfinite(t["widths"])) else 0)

    order = sorted(range(len(tracks)), key=sort_key)
    number = {j: n for n, j in enumerate(order, start=1)}
    track_types = [tracks[j]["kinds"].most_common(1)[0][0] if tracks[j]["kinds"] else ""
                   for j in order]

    new_rows, assignments = [], []
    for row, assign in zip(rows, raw_assign):
        amap = {k: number[j] for k, j in assign.items()}
        new = {}
        for key, val in row.items():
            m = PEAK_KEY.match(key)
            if m:
                k = int(m.group(1))
                if k in amap:
                    new[f"p{amap[k]}_{m.group(2)}"] = val
            else:
                new[key] = val
        kinds = row.get("peaks", "").split()
        per_track = ["-"] * len(tracks)
        for k, n in amap.items():
            if k - 1 < len(kinds):
                per_track[n - 1] = kinds[k - 1]
        new["peaks"] = " ".join(per_track)
        new_rows.append(new)
        assignments.append(amap)
    return new_rows, track_types, assignments
