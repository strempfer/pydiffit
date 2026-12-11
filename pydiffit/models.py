"""Peak shapes and the multi-peak fit model.

Conventions follow diffit.for (subroutine THEORY):
  * every peak has three parameters: height, center, hwhm
    (for the power law and the 'ba' function they keep diffit's meaning,
    see PEAK_TYPES)
  * background = b0 + b1*(x - xl) + b2*(x - xl)**2, with xl the left edge
    of the fit range
  * 'lorc' and 'harmc' are convolved with a normalized Gaussian resolution
    of half width at half maximum ``hw`` (diffit command HW).
"""

from dataclasses import dataclass, field

import lmfit
import numpy as np
from scipy.special import erf, erfc, gammaln

LN2 = np.log(2.0)


def gauss(x, h, c, w):
    return h * np.exp(-LN2 * (x - c) ** 2 / w**2)


def lorentz(x, h, c, w):
    return h * w**2 / ((x - c) ** 2 + w**2)


def lorentz_sq(x, h, c, w):
    return h * w**4 / ((x - c) ** 2 + w**2) ** 2


def pseudo_voigt(x, h, c, w, eta=0.5):
    return eta * lorentz(x, h, c, w) + (1 - eta) * gauss(x, h, c, w)


def pearson7(x, h, c, w, m):
    """Pearson VII of HWHM w: m = 1 Lorentzian, m -> infinity Gaussian."""
    return h / (1 + ((x - c) / w) ** 2 * (2 ** (1 / m) - 1)) ** m


def split_gauss(x, h, c, w, a):
    """Asymmetric Gaussian: HWHM w(1 - a) left and w(1 + a) right of c, so w is the
    mean HWHM (FWHM = 2 w) and the integral that of a Gaussian of HWHM w."""
    ws = np.where(np.asarray(x) < c, w * (1 - a), w * (1 + a))
    return h * np.exp(-LN2 * (x - c) ** 2 / ws**2)


def pearson7_integral(h, w, m):
    return h * w * np.sqrt(np.pi) * np.exp(gammaln(m - 0.5) - gammaln(m)) \
        / np.sqrt(2 ** (1 / m) - 1)


def edge(x, h, c, w):
    """Knife-edge scan: error-function step of height h at c.  Its derivative is a
    Gaussian beam profile of HWHM w (beam FWHM = 2 w); h < 0 for a falling edge."""
    return 0.5 * h * (1 + erf(np.sqrt(LN2) * (x - c) / w))


def atan_step(x, h, c, w):
    """Arctan step of height h at c, e.g. an XAS absorption edge: the integral of a
    Lorentzian of HWHM w (core-hole lifetime broadening); h < 0 for a falling step."""
    return h * (0.5 + np.arctan((x - c) / w) / np.pi)


def atan_derivative(x, h, c, w):
    """Derivative of atan_step: a Lorentzian of area h and HWHM w."""
    return h * w / (np.pi * ((x - c) ** 2 + w ** 2))


def edge_derivative(x, h, c, w):
    """Derivative of edge(): the Gaussian beam profile (area h, HWHM w)."""
    return h * np.sqrt(LN2 / np.pi) / w * np.exp(-LN2 * (x - c) ** 2 / w**2)


def harmonic(x, h, c, w):
    """Damped harmonic oscillator, Brueckel et al. Z. Phys. B72 (1988) 483.

    c = oscillator frequency, w = damping.
    """
    return h * (w * c) ** 2 / ((x**2 - c**2) ** 2 + (w * x) ** 2)


def power_law(x, h, c, w):
    """h * (x - c)**w for x > c, zero below (c = critical value, w = exponent)."""
    a = np.asarray(x - c, dtype=float)
    out = np.zeros_like(a)
    pos = a > 0
    out[pos] = h * a[pos] ** w
    return out


def power_below(x, h, c, w):
    """h * (c - x)**w for x < c, zero above: e.g. an order parameter intensity
    vanishing at c = T_c (w = 2 beta)."""
    a = np.asarray(c - x, dtype=float)
    out = np.zeros_like(a)
    pos = a > 0
    out[pos] = h * a[pos] ** w
    return out


def ba(x, h, c, w):
    """diffit 'ba': h*j0(|x c|) + w*j1(|x c|)/(|x c|) (spherical Bessel terms)."""
    xi = np.abs(np.asarray(x, dtype=float) * c)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(xi == 0, 1.0, np.sin(xi) / xi)
        f1s = np.where(xi == 0, 0.0, (np.cos(xi) - f1) / xi)
        f2 = np.where(xi == 0, 0.5, -f1s / xi)
    return h * f1 + w * f2


HC_KEV_A = 12.398420  # h c in keV Angstrom: lambda = HC_KEV_A / E


def x_to_q(x, unit="2theta", energy_kev=0.0):
    """Momentum transfer q (1/A) of x in degrees 2theta or theta (needs the energy)
    or already q.  NaN when the energy is unknown."""
    x = np.asarray(x, float)
    if unit == "q":
        return x
    if not energy_kev or energy_kev <= 0:
        return np.full_like(x, np.nan)
    theta = np.radians(x / 2 if unit == "2theta" else x)
    return 4 * np.pi * np.sin(theta) * energy_kev / HC_KEV_A


def kiessig(q, h, c, w, m, qc=0.0):
    """Reflectivity of one film above the critical edge (q in 1/A):
    h (0.1/q)^4 exp(-q^2 w^2) [1 + m cos(q' c)], q' = sqrt(q^2 - qc^2) the momentum
    transfer inside the film.  h = level at q = 0.1/A, c = thickness (A),
    w = roughness (A), m = fringe contrast (< 0: film denser than the substrate)."""
    q = np.asarray(q, float)
    qp = np.sqrt(np.clip(q**2 - qc**2, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        y = h * (0.1 / q) ** 4 * np.exp(-(q * w) ** 2) * (1 + m * np.cos(qp * c))
    return np.where(q > 0, y, np.nan)  # no reflectivity model at q <= 0


@dataclass
class XRRSettings:
    """x axis of the reflectivity ('kiessig') peaks: unit '2theta', 'theta' or 'q';
    energy in keV (0 = from each scan, energy_scan); qc = critical q of the film."""

    x_unit: str = "2theta"
    energy_kev: float = 0.0
    qc: float = 0.0318  # silicon
    energy_scan: float = 0.0  # set when a scan is loaded

    def energy(self):
        return self.energy_kev if self.energy_kev > 0 else self.energy_scan

    def q(self, x):
        return x_to_q(x, self.x_unit, self.energy())

    def ready(self):
        return self.x_unit == "q" or self.energy() > 0

    def to_dict(self):
        return {"x_unit": self.x_unit, "energy_kev": self.energy_kev, "qc": self.qc}

    def update(self, d):
        for k in ("x_unit", "energy_kev", "qc"):
            if d and k in d:
                setattr(self, k, d[k] if k == "x_unit" else float(d[k]))


def convolve_resolution(func, x, h, c, w, hw):
    """Convolve ``func`` with a unit-area Gaussian of HWHM ``hw``.

    Same scheme as FALT/FALTH in diffit.for: +-3 hw, step hw/10.
    """
    if hw <= 0:
        return func(x, h, c, w)
    dx = hw / 10.0
    offs = np.arange(-30, 31) * dx
    g = np.exp(-LN2 * offs**2 / hw**2) / (np.sqrt(np.pi / LN2) * hw)
    xx = np.asarray(x, dtype=float)[:, None] + offs[None, :]
    return (func(xx, h, c, w) * g[None, :]).sum(axis=1) * dx


# name -> (description, function, uses_resolution, integral(h, w) or None)
PEAK_TYPES = {
    "gauss": ("Gaussian", gauss, False, lambda h, w: h * w * np.sqrt(np.pi / LN2)),
    "lorentz": ("Lorentzian", lorentz, False, lambda h, w: np.pi * h * w),
    "lorsq": ("Lorentzian squared", lorentz_sq, False, lambda h, w: np.pi * h * w / 2),
    "lorc": ("Lorentzian * resolution", lorentz, True, lambda h, w: np.pi * h * w),
    "harm": ("Damped harmonic osc.", harmonic, False, None),
    "harmc": ("Damped harm. osc. * resolution", harmonic, True, None),
    "power": ("Power law h*(x-c)^w", power_law, False, None),
    "powerbelow": ("Power law h*(c-x)^w below c", power_below, False, None),
    "ba": ("Blech-Averbach (x = Q, center = r)", ba, False, None),
    "pvoigt": ("Pseudo-Voigt (eta = 0.5)", pseudo_voigt, False,
               lambda h, w: 0.5 * np.pi * h * w + 0.5 * h * w * np.sqrt(np.pi / LN2)),
    "pvoigtf": ("Pseudo-Voigt, free eta (shape)", pseudo_voigt, False,
                lambda h, w, s: s * np.pi * h * w + (1 - s) * h * w * np.sqrt(np.pi / LN2)),
    "pearson7": ("Pearson VII, exponent m (shape)", pearson7, False, pearson7_integral),
    "splitgauss": ("Split Gaussian, asymmetry (shape)", split_gauss, False,
                   lambda h, w, s: h * w * np.sqrt(np.pi / LN2)),
    "edge": ("Knife edge: erf step, beam FWHM = 2 hwhm", edge, False, lambda h, w: abs(h)),
    "atan": ("Arctan step (XAS edge), Lorentzian hwhm", atan_step, False, lambda h, w: abs(h)),
    "kiessig": ("XRR film: Kiessig fringes, center = thickness", kiessig, False, None),
    "uf": ("User function (expression)", None, False, None),
}

# diffit two-letter codes, for reading old parameter files
DIFFIT_CODES = {
    "ga": "gauss", "gi": "gauss", "lo": "lorentz", "sl": "lorsq",
    "lc": "lorc", "ho": "harmc", "po": "power", "ba": "ba", "uf": "uf",
}

PARAM_SUFFIXES = ("height", "center", "hwhm")

# steps: 'integral' is the step height; estimated as steps (estimate.edge_guesses)
STEP_TYPES = ("edge", "atan")
STEP_RISE = {"edge": 1.1456, "atan": 2.0}  # 25 %-75 % rise in units of hwhm

# types with a 4th parameter p<k>_shape: name, start value, min, max
SHAPE_PARAMS = {
    "pvoigtf": ("eta", 0.5, 0.0, 1.0),
    "pearson7": ("m", 1.5, 0.51, 50.0),
    "splitgauss": ("asymmetry", 0.0, -0.9, 0.9),
    "kiessig": ("contrast", 0.5, -1.0, 1.0),
}


def peak_suffixes(params, k):
    """Parameter suffixes of peak k present in params (with 'shape' if it has one)."""
    return [s for s in PARAM_SUFFIXES + ("shape",) if f"p{k}_{s}" in params]



# ------------------------------------------------------------------ user function
SAFE_NS = {k: getattr(np, k) for k in (
    "exp", "log", "log10", "sqrt", "sin", "cos", "tan", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "abs", "pi", "where", "clip", "sign", "heaviside", "radians",
    "degrees", "maximum", "minimum")}
SAFE_NS["ln2"] = LN2
SAFE_NS.update(erf=erf, erfc=erfc)


def compile_user_function(expr):
    """Return f(x, h, c, w, u) for an expression in x, h, c, w, u1..u10.

    u1..u10 are the ten extra user parameters of diffit's HW command.
    """
    code = compile(expr, "<user function>", "eval")

    def f(x, h, c, w, u=(0.0,) * 10):
        ns = dict(SAFE_NS, x=x, h=h, c=c, w=w)
        ns.update({f"u{i + 1}": v for i, v in enumerate(u)})
        return eval(code, {"__builtins__": {}}, ns) + 0 * x

    return f


def eval_expression(expr, **arrays):
    """Pocket calculator (diffit TA): numpy expression of the given arrays."""
    ns = dict(SAFE_NS, **arrays)
    return eval(compile(expr, "<expr>", "eval"), {"__builtins__": {}}, ns)


# ------------------------------------------------------------------ corrections
BOSE_K = {"THz": 48.0, "meV": 11.6045}  # h/k_B, diffit uses 48.02 K/THz


def bose_factor(x, temperature, unit="THz"):
    """diffit BO: arg/(1-exp(-arg)), arg = E/kT, normalized to 1 at E = 0."""
    x = np.asarray(x, float)
    arg = BOSE_K[unit] * x / temperature
    with np.errstate(divide="ignore", invalid="ignore"):
        out = arg / (1.0 - np.exp(-arg))
    return np.where(np.abs(arg) < 1e-9, 1.0, out)


def form_factor_sq(x, coeffs, xtype="Q", wavelength=1.0):
    """diffit FF: <j0(s)>^2 with <j0> = A e^{-a s^2} + B e^{-b s^2} + C e^{-c s^2} + D.

    xtype: "Q" (1/A), "s" (= sin(th)/lambda = Q/4pi) or "2theta" (deg, needs wavelength).
    coeffs: (A, a, B, b, C, c, D) from the International Tables (P.J. Brown).
    """
    x = np.asarray(x, float)
    if xtype == "Q":
        s = x / (4 * np.pi)
    elif xtype == "2theta":
        s = np.sin(np.radians(x) / 2) / wavelength
    else:
        s = x
    A, a, B, b, C, c, D = coeffs
    s2 = s**2
    f = A * np.exp(-a * s2) + B * np.exp(-b * s2) + C * np.exp(-c * s2) + D
    return f**2


@dataclass
class Corrections:
    """Multiplicative corrections applied to the peaks, not the background."""

    bose_T: float = 0.0  # 0 = off
    bose_unit: str = "THz"
    ff_coeffs: tuple = ()  # empty = off
    ff_xtype: str = "Q"
    ff_wavelength: float = 1.0

    def factor(self, x):
        f = np.ones_like(np.asarray(x, float))
        if self.bose_T > 0:
            f = f * bose_factor(x, self.bose_T, self.bose_unit)
        if len(self.ff_coeffs) == 7:
            f = f * form_factor_sq(x, self.ff_coeffs, self.ff_xtype, self.ff_wavelength)
        return f

    def active(self):
        return self.bose_T > 0 or len(self.ff_coeffs) == 7


@dataclass
class FitModel:
    peaks: list = field(default_factory=list)  # list of peak type names
    bg_order: int = 1  # 0 constant, 1 linear, 2 quadratic
    hw: float = 0.0  # resolution HWHM for convolved shapes
    xl: float = 0.0  # reference point of background polynomial
    uf_expr: str = "h*exp(-(x-c)/w)"  # diffit default user function: exponential
    udfa: tuple = (0.0,) * 10  # u1..u10
    corr: Corrections = field(default_factory=Corrections)
    xrr: XRRSettings = field(default_factory=XRRSettings)

    # ---- parameters -------------------------------------------------
    def make_params(self, old=None):
        """Create lmfit Parameters, keeping values from ``old`` if given."""
        p = lmfit.Parameters()
        for i in range(3):
            p.add(f"bg{i}", value=0.0, vary=i <= self.bg_order)
        for k, kind in enumerate(self.peaks):
            pre = f"p{k + 1}_"
            p.add(pre + "height", value=1.0, min=0 if kind == "kiessig" else -np.inf)
            p.add(pre + "center", value=0.0, min=0 if kind == "kiessig" else -np.inf)
            p.add(pre + "hwhm", value=0.1, min=0 if kind not in ("power", "powerbelow", "ba", "uf") else -np.inf)
            if kind in SHAPE_PARAMS:
                _, v0, lo, hi = SHAPE_PARAMS[kind]
                p.add(pre + "shape", value=v0, min=lo, max=hi)
        if old is not None:
            exprs = {}
            for name, par in old.items():
                if name in p:
                    p[name].set(value=par.value, min=par.min, max=par.max, vary=par.vary)
                    p[name].stderr = par.stderr
                    if par.expr:
                        exprs[name] = par.expr
            for name, ex in exprs.items():
                try:
                    p[name].set(expr=ex)
                except Exception:
                    p[name].set(expr="", vary=True)  # refers to a removed peak
        for i in range(3):
            if i > self.bg_order:
                p[f"bg{i}"].set(value=0.0, vary=False, expr=None)
        return p

    def reorder(self, params, order):
        """Reorder peaks (diffit OR). ``order`` lists old 1-based peak numbers.

        Returns new Parameters; constraint expressions are renamed too.
        """
        import re

        old_to_new = {old: new for new, old in enumerate(order, start=1)}
        self.peaks = [self.peaks[o - 1] for o in order]

        def rename(expr):
            if not expr:
                return expr
            return re.sub(r"\bp(\d+)_", lambda m: f"__P{old_to_new.get(int(m.group(1)), 0)}_",
                          expr).replace("__P", "p")

        new = lmfit.Parameters()
        for i in range(3):
            o = params[f"bg{i}"]
            new.add(f"bg{i}", value=o.value, min=o.min, max=o.max, vary=o.vary)
        for new_k, old_k in enumerate(order, start=1):
            for s in peak_suffixes(params, old_k):
                o = params[f"p{old_k}_{s}"]
                new.add(f"p{new_k}_{s}", value=o.value, min=o.min, max=o.max, vary=o.vary)
                new[f"p{new_k}_{s}"].stderr = o.stderr
        for i in range(3):
            if params[f"bg{i}"].expr:
                new[f"bg{i}"].set(expr=rename(params[f"bg{i}"].expr))
        for new_k, old_k in enumerate(order, start=1):
            for s in peak_suffixes(params, old_k):
                ex = rename(params[f"p{old_k}_{s}"].expr)
                if ex and "p0_" not in ex:
                    new[f"p{new_k}_{s}"].set(expr=ex)
        return new

    # ---- evaluation -------------------------------------------------
    def peak_curve(self, k, params, x, corrected=True):
        kind = self.peaks[k]
        pre = f"p{k + 1}_"
        h, c, w = (params[pre + s].value for s in PARAM_SUFFIXES)
        if kind == "uf":
            func = compile_user_function(self.uf_expr)
            y = func(x, h, c, w, self.udfa)
        else:
            _, func, conv, _ = PEAK_TYPES[kind]
            if kind == "kiessig":
                y = func(self.xrr.q(x), h, c, w, params[pre + "shape"].value, self.xrr.qc)
            elif kind in SHAPE_PARAMS:
                y = func(x, h, c, w, params[pre + "shape"].value)
            elif conv:
                y = convolve_resolution(func, x, h, c, w, self.hw)
            else:
                y = func(x, h, c, w)
        if corrected and self.corr.active():
            y = y * self.corr.factor(x)
        return y

    def background(self, params, x):
        d = np.asarray(x, float) - self.xl
        return params["bg0"].value + params["bg1"].value * d + params["bg2"].value * d**2

    def evaluate(self, params, x):
        x = np.asarray(x, dtype=float)
        y = self.background(params, x)
        for k in range(len(self.peaks)):
            y = y + self.peak_curve(k, params, x)
        return y

    # ---- fitting ----------------------------------------------------
    def fit(self, params, x, y, err=None, method="leastsq", max_nfev=None, counts=None):
        """Least squares (default) or Poisson maximum likelihood fit.

        For method="poisson" ``counts`` are the raw counts and ``y = counts*scale``;
        residuals are signed deviance terms, as in diffit LS ...,1 .
        """
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        if err is None:
            err = np.ones_like(y)
        err = np.where(np.asarray(err, float) > 0, err, 1.0)

        if method == "poisson":
            if counts is None:
                counts = y
            counts = np.asarray(counts, float)
            scale = np.where(counts > 0, y / np.where(counts > 0, counts, 1), 1.0)
            if np.any(counts > 0):
                scale[counts <= 0] = np.median(scale[counts > 0])

            def resid(p):
                mu = np.clip(self.evaluate(p, x) / scale, 1e-12, None)
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = np.where(counts > 0, counts * np.log(counts / mu), 0.0)
                dev = 2 * (mu - counts + t)
                return np.sign(counts - mu) * np.sqrt(np.clip(dev, 0, None))
        else:
            def resid(p):
                return (y - self.evaluate(p, x)) / err

        kws = {}
        if max_nfev:
            kws["max_nfev"] = int(max_nfev)
        # With limits on free parameters: scipy's least_squares, which keeps the
        # bounds as they are.  leastsq goes through lmfit's bounds transform, whose
        # slope vanishes at a bound: starting on or just inside a limit it stops at
        # once with every parameter unchanged and reports success, and a fit running
        # into a limit crawls until it runs out of evaluations.
        bounded = any(p.vary and not p.expr and (np.isfinite(p.min) or np.isfinite(p.max))
                      for p in params.values())
        return lmfit.minimize(resid, params, method="least_squares" if bounded else "leastsq",
                              nan_policy="omit", **kws)

    def integrals(self, params):
        """Integrated intensity of each peak (value, error) where defined."""
        out = []
        for k, kind in enumerate(self.peaks):
            integ = PEAK_TYPES[kind][3]
            pre = f"p{k + 1}_"
            h, w = params[pre + "height"], params[pre + "hwhm"]
            if integ is None:
                out.append((np.nan, np.nan))
                continue
            val = integ(h.value, w.value, params[pre + "shape"].value) \
                if kind in SHAPE_PARAMS else integ(h.value, w.value)
            if kind in STEP_TYPES:  # integral = step height
                out.append((val, h.stderr if h.stderr else np.nan))
                continue
            rel = 0.0
            for par in (h, w):
                if par.stderr and par.value:
                    rel += (par.stderr / par.value) ** 2
            # include the height-width correlation when available
            if h.correl and w.name in h.correl and h.stderr and w.stderr and h.value and w.value:
                rel += 2 * h.correl[w.name] * (h.stderr / h.value) * (w.stderr / w.value)
            out.append((val, abs(val) * np.sqrt(rel) if rel > 0 else np.nan))
        return out


def summation(x, y, err, nleft, nright):
    """diffit SU: background = mean of the nleft / nright outer points, joined linearly;
    peak = trapezoidal integral of (y - background) between them.  Returns
    (integral, error, background_left, background_right).
    """
    x, y, err = (np.asarray(a, float) for a in (x, y, err))
    nleft, nright = max(1, nleft), max(1, nright)
    xl, yl = x[:nleft].mean(), y[:nleft].mean()
    xr, yr = x[-nright:].mean(), y[-nright:].mean()
    el = np.sqrt((err[:nleft] ** 2).sum()) / nleft
    er = np.sqrt((err[-nright:] ** 2).sum()) / nright
    sl = slice(nleft, len(x) - nright)
    xp, yp, ep = x[sl], y[sl], err[sl]
    if len(xp) < 2:
        return np.nan, np.nan, yl, yr
    bg = yl + (yr - yl) * (xp - xl) / (xr - xl) if xr != xl else np.full_like(xp, yl)
    dx = np.gradient(xp)
    integral = np.sum((yp - bg) * dx)
    span = xp[-1] - xp[0]
    var = np.sum((ep * dx) ** 2) + (span / 2) ** 2 * (el**2 + er**2)
    return integral, np.sqrt(var), yl, yr
