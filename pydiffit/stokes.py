"""Stokes parameters from η′ scans of a polarization analyzer.

The intensity behind the analyzer against its rotation η′ (degrees) is
I(η′) = I₀ (1 + P₁ cos 2η′ + P₂ sin 2η′).  It is linear in a = I₀, b = I₀P₁ and
c = I₀P₂, so a weighted linear least-squares fit gives them exactly.  For a fully
polarized beam |P₃| = sqrt(1 − P₁² − P₂²) (the sign of P₃ is not measured).
"""

import numpy as np

KEYS = ("I0", "P1", "P2", "P_lin", "psi", "P3")


def stokes_fit(eta_deg, intensity, err=None):
    """Fit I(η′) = I₀ (1 + P₁ cos 2η′ + P₂ sin 2η′).  Returns a dict with I0, P1, P2,
    P_lin = sqrt(P1² + P2²), psi = ½ atan2(P2, P1) (degrees, direction of the linear
    polarization), P3 = sqrt(1 − P1² − P2²), each with '<key>_err'; redchi, n, note
    and 'curve' (a function of η′ in degrees).  Errors from the covariance, scaled by
    redchi when it is above 1 (as lmfit), with the P1–P2 correlation."""
    eta = np.asarray(eta_deg, float)
    y = np.asarray(intensity, float)
    e = np.ones_like(y) if err is None else np.asarray(err, float)
    ok = np.isfinite(eta) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    eta, y, e = eta[ok], y[ok], e[ok]
    if len(eta) < 4:
        raise ValueError(f"a Stokes fit needs at least 4 points (η′ values), got {len(eta)}")
    if np.ptp(np.mod(eta, 180.0)) < 1e-6:
        raise ValueError("all η′ values are the same (modulo 180°): nothing to fit")
    t = np.radians(2 * eta)
    design = np.column_stack([np.ones_like(t), np.cos(t), np.sin(t)])
    if np.linalg.matrix_rank(design) < 3:
        distinct = sorted({round(float(v), 3) for v in np.mod(eta, 180.0)})
        raise ValueError("P1 and P2 need at least 3 different η′ values (modulo 180°), e.g. "
                         f"0, 45, 90, 135°; the data have only {distinct}")
    aw = design / e[:, None]
    coef, *_ = np.linalg.lstsq(aw, y / e, rcond=None)
    resid = (y - design @ coef) / e
    dof = len(y) - 3
    redchi = float(np.sum(resid ** 2) / dof) if dof > 0 else np.nan
    cov = np.linalg.inv(aw.T @ aw)
    if dof > 0 and redchi > 1:
        cov = cov * redchi
    a, b, c = coef
    if a == 0:
        raise ValueError("I₀ is zero: no intensity")
    p1, p2 = b / a, c / a
    plin = np.hypot(p1, p2)
    note = ""
    if plin > 1:
        note = "P1² + P2² > 1 (noise or a not fully polarized beam assumption): P3 set to 0"
        p3 = 0.0
    else:
        p3 = float(np.sqrt(1 - plin ** 2))
    # Jacobians with respect to (a, b, c)
    j = {"I0": np.array([1.0, 0, 0]),
         "P1": np.array([-b / a ** 2, 1 / a, 0]),
         "P2": np.array([-c / a ** 2, 0, 1 / a])}
    j["P_lin"] = (p1 * j["P1"] + p2 * j["P2"]) / plin if plin > 0 else np.zeros(3)
    d = p1 ** 2 + p2 ** 2
    j["psi"] = np.degrees(0.5 * (p1 * j["P2"] - p2 * j["P1"]) / d) if d > 0 else np.zeros(3)
    j["P3"] = -(p1 * j["P1"] + p2 * j["P2"]) / p3 if p3 > 0 else np.zeros(3)
    vals = {"I0": float(a), "P1": float(p1), "P2": float(p2), "P_lin": float(plin),
            "psi": float(np.degrees(0.5 * np.arctan2(p2, p1))), "P3": p3}
    out = dict(vals)
    for k in KEYS:
        var = float(j[k] @ cov @ j[k])
        out[k + "_err"] = float(np.sqrt(var)) if var > 0 else np.nan
    if note:
        out["P3_err"] = np.nan
    out.update(redchi=redchi, n=int(len(y)), note=note,
               corr_P1_P2=_corr(cov, j["P1"], j["P2"]),
               curve=lambda x: a + b * np.cos(np.radians(2 * np.asarray(x, float)))
               + c * np.sin(np.radians(2 * np.asarray(x, float))))
    return out


def _corr(cov, ja, jb):
    va, vb = ja @ cov @ ja, jb @ cov @ jb
    return float((ja @ cov @ jb) / np.sqrt(va * vb)) if va > 0 and vb > 0 else np.nan


def report(res, x_name="η′", y_name="I"):
    """Text report of a Stokes fit."""
    def pm(k, unit=""):
        v, e = res[k], res.get(k + "_err", np.nan)
        return f"{v:.5g} ± {e:.2g}{unit}" if np.isfinite(e) else f"{v:.5g}{unit}"

    lines = [f"Stokes fit: {y_name} = I0 (1 + P1 cos 2η′ + P2 sin 2η′), η′ = {x_name} (deg)",
             f"  points used     {res['n']}",
             f"  I0              {pm('I0')}",
             f"  P1              {pm('P1')}",
             f"  P2              {pm('P2')}",
             f"  P_lin           {pm('P_lin')}   (sqrt(P1² + P2²))",
             f"  psi             {pm('psi', '°')}   (½ atan2(P2, P1))",
             f"  |P3|            {pm('P3')}   (sqrt(1 − P1² − P2²), fully polarized beam; "
             "sign not measured)",
             f"  corr(P1, P2)    {res['corr_P1_P2']:.3f}",
             f"  chi2_red        {res['redchi']:.4g}"]
    if res.get("note"):
        lines.append("  NOTE: " + res["note"])
    return "\n".join(lines)
