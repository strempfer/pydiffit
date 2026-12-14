import os
import sys
import time

import h5py
import numpy as np
import pytest
from scipy.special import voigt_profile

from pydiffit.estimate import find_peak_guesses
from pydiffit.models import LN2, FitModel, convolve_resolution, lorentz
from pydiffit.readers import get_xy, read_file

RNG = np.random.default_rng(1)


@pytest.fixture(autouse=True)
def _own_settings_file(monkeypatch, tmp_path_factory):
    """Every test starts from empty settings, in a folder of its own: a ticked
    ROI 2 in ~/.pydiffit.json made image-window tests fail on one machine only."""
    from pydiffit import common

    home = tmp_path_factory.mktemp("settings")
    monkeypatch.setattr(common, "SETTINGS_FILE", str(home / ".pydiffit.json"))


def synth(x):
    return 20 + 0.5 * x + 1000 * np.exp(-LN2 * (x - 1.0) ** 2 / 0.1**2) \
        + 400 * np.exp(-LN2 * (x + 0.8) ** 2 / 0.2**2)


@pytest.fixture
def xy():
    x = np.linspace(-2, 3, 251)
    return x, RNG.poisson(synth(x)).astype(float)


def test_two_gauss_fit(xy):
    x, y = xy
    (b0, s), guesses = find_peak_guesses(x, y, 2)
    assert len(guesses) == 2
    m = FitModel(peaks=["gauss", "gauss"], bg_order=1, xl=x[0])
    p = m.make_params()
    p["bg0"].value, p["bg1"].value = b0, s
    for k, (h, c, w) in enumerate(guesses, 1):
        p[f"p{k}_height"].value, p[f"p{k}_center"].value, p[f"p{k}_hwhm"].value = h, c, w
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.success and r.redchi < 2
    assert r.params["p2_center"].value == pytest.approx(1.0, abs=0.005)
    assert r.params["p2_hwhm"].value == pytest.approx(0.1, rel=0.03)
    assert r.params["p1_center"].value == pytest.approx(-0.8, abs=0.01)
    integ = m.integrals(r.params)[1][0]
    assert integ == pytest.approx(1000 * 0.1 * np.sqrt(np.pi / LN2), rel=0.03)


@pytest.mark.parametrize("below", [0, 1e-12])
def test_fit_from_start_on_limit(xy, below):
    """A width starting on (or a hair below) its upper limit, as a batch hands on a
    fit that ended there: the other parameters are still fitted, with errors."""
    x, y = xy
    m = FitModel(peaks=["gauss", "gauss"], bg_order=1, xl=x[0])
    p = m.make_params()
    p["bg0"].value, p["bg1"].value = 25, 0.5
    for k, (h, c) in enumerate([(300, -0.8), (800, 1.0)], 1):
        p[f"p{k}_height"].value, p[f"p{k}_center"].value = h, c
        p[f"p{k}_hwhm"].set(value=0.08 * (1 - below), max=0.08)
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.success and r.errorbars
    assert r.params["p2_hwhm"].value == pytest.approx(0.08)
    assert r.params["p2_height"].value != pytest.approx(800, rel=1e-3)
    assert r.params["p1_center"].value == pytest.approx(-0.8, abs=0.02)


def test_fixed_and_expr(xy):
    x, y = xy
    m = FitModel(peaks=["gauss", "gauss"], bg_order=1, xl=x[0])
    p = m.make_params()
    p["bg0"].value = 20
    for k, (c, w, h) in enumerate([(-0.8, 0.2, 400), (1.0, 0.1, 1000)], 1):
        p[f"p{k}_height"].value, p[f"p{k}_center"].value, p[f"p{k}_hwhm"].value = h, c, w
    p["p2_hwhm"].set(value=0.1, vary=False)
    p["p1_center"].set(expr="p2_center - 1.8")
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.params["p2_hwhm"].value == 0.1
    assert r.params["p1_center"].value == pytest.approx(r.params["p2_center"].value - 1.8)


def test_lorc_is_voigt():
    x = np.linspace(-3, 3, 101)
    hw, w = 0.3, 0.2
    num = convolve_resolution(lorentz, x, 1.0, 0.0, w, hw)
    sigma = hw / np.sqrt(2 * LN2)
    exact = np.pi * w * voigt_profile(x, sigma, w)
    # diffit truncates the resolution at +-3 hwhm, giving a sub-percent deficit
    assert np.max(np.abs(num - exact)) < 0.01 * exact.max()


def test_ascii(tmp_path, xy):
    x, y = xy
    f = tmp_path / "d.dat"
    np.savetxt(f, np.column_stack([x, y]), header="tth counts")
    (s,) = read_file(str(f))
    assert s.labels() == ["tth", "counts"]
    xx, yy, ee = get_xy(s, "tth", "counts")
    assert np.allclose(yy, y) and np.allclose(ee, np.sqrt(np.maximum(y, 1)))


def test_spec(tmp_path, xy):
    x, y = xy
    lines = ["#F test", ""]
    for n in (1, 2):
        lines += [f"#S {n}  ascan th -2 3 250 1", "#N 3", "#L Theta  Monitor  Detector"]
        lines += [f"{a:g} 1000 {b:g}" for a, b in zip(x, y * n)]
        lines.append("")
    f = tmp_path / "s.spec"
    f.write_text("\n".join(lines))
    scans = read_file(str(f))
    assert len(scans) == 2
    assert scans[1].default_x == "Theta" and scans[1].default_y == "Detector"
    assert scans[1].default_mon == "Monitor"
    _, yy, _ = get_xy(scans[1], "Theta", "Detector", "Monitor", mon_norm=1000)
    assert np.allclose(yy, 2 * y)


def test_spec_nsls2_4id(tmp_path):
    """NSLS-II 4-ID SPEC (fourc): temperature column T-DegK, an empty Temp_sa column
    (all zero, ignored), a bare '#X 7.4861' header; aborted scans without points."""
    from pydiffit.readers import temperature_columns

    lines = ["#F test", "#E 1707528474", "", "#S 1  ascan  tth 37.9 38.3  4 0.2", "#X 7.4861",
             "#N 5", "#L VTTH  T-DegK  Seconds  Temp_sa  EigerROI1"]
    lines += [f"{37.9 + 0.1 * i:.2f} {7.36 - 0.01 * i:.3f} 0.2 0 {10 + i}" for i in range(5)]
    lines += ["", "#S 2  hklscan  1 1  0.2 0.26  7 7  60 1", "#X 7.0608", "#N 3",
              "#L H  T-DegK  Seconds", "#C Fri Feb 09 20:39:59 2024.  Scan aborted after 0 points."]
    (tmp_path / "PM4-1").write_text("\n".join(lines) + "\n")
    scans = read_file(str(tmp_path / "PM4-1"))
    assert len(scans) == 1
    s = scans[0]
    assert (s.default_x, s.default_y, s.default_mon) == ("VTTH", "EigerROI1", "Seconds")
    assert temperature_columns(s) == ["T-DegK"] and s.meta["T_X (header)"] == 7.4861


def test_hdf5_nexus(tmp_path, xy):
    x, y = xy
    f = tmp_path / "n.h5"
    with h5py.File(f, "w") as h:
        h.attrs["default"] = "entry1"
        for i in (1, 2):
            e = h.create_group(f"entry{i}")
            e.attrs["NX_class"] = "NXentry"
            e.attrs["default"] = "data"
            e["title"] = f"scan {i}"
            d = e.create_group("data")
            d.attrs["signal"] = "intensity"
            d.attrs["axes"] = ["two_theta"]
            d["two_theta"] = x
            d["intensity"] = y
            d["I0"] = np.full_like(x, 5.0)
            e.create_group("instrument")["image"] = np.zeros((5, 4, 4))  # ignored
    scans = read_file(str(f))
    assert [s.name for s in scans] == ["entry1", "entry2"]
    s = scans[0]
    assert s.default_x == "data/two_theta" and s.default_y == "data/intensity"
    assert s.default_mon == "data/I0"
    assert s.meta["title"] == "scan 1"


def test_nexus_nxs_signal_axes_monitor_sample(tmp_path):
    """.nxs NeXus files from other sources: NXdata found without a 'default'
    attribute, signal/axes as plain strings, NXmonitor as monitor, NXsample
    temperature as metadata; the same in a scan folder."""
    import h5py

    from pydiffit.readers import read_folder

    with h5py.File(tmp_path / "a.nxs", "w") as f:
        for n in (1, 2):
            e = f.create_group(f"entry{n}")
            e.attrs["NX_class"] = "NXentry"
            g = e.create_group("data")
            g.attrs.update(NX_class="NXdata", signal="I", axes="q")
            g["q"] = np.linspace(1, 2, 50)
            g["I"] = np.arange(50.0) * n
            m = e.create_group("mon")
            m.attrs["NX_class"] = "NXmonitor"
            m["data"] = np.full(50, 1e5)
            smp = e.create_group("sample")
            smp.attrs["NX_class"] = "NXsample"
            smp["temperature"] = 10.0 * n
    scans = read_file(str(tmp_path / "a.nxs"))
    assert len(scans) == 2
    s = scans[1]
    assert (s.default_x, s.default_y, s.default_mon) == ("data/q", "data/I", "mon/data")
    assert s.meta["T_sample (NXsample)"] == 20.0
    folder = read_folder(str(tmp_path))
    assert [x.default_x for x in folder] == ["data/q", "data/q"]


def test_hdf5_plain(tmp_path, xy):
    x, y = xy
    f = tmp_path / "p.hdf5"
    with h5py.File(f, "w") as h:
        h["x"] = x
        h["y"] = y
    (s,) = read_file(str(f))
    assert set(s.labels()) == {"x", "y"}


# ---------------------------------------------------------------- v0.2 features
from pydiffit.dataops import average, average_scans, combine, transform  # noqa: E402
from pydiffit.models import Corrections, bose_factor, form_factor_sq, summation  # noqa: E402


def narrow_broad(x):
    return 10 + 5000 * np.exp(-LN2 * x**2 / 0.0005**2) + 2000 * 0.003**2 / (x**2 + 0.003**2)


def test_mixed_types_shared_center():
    x = np.linspace(-0.04, 0.04, 401)
    y = RNG.poisson(narrow_broad(x)).astype(float)
    m = FitModel(peaks=["gauss", "lorentz"], bg_order=0, xl=x[0])
    p = m.make_params()
    p["bg0"].value = 10
    p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = 4000, 0.0001, 0.001
    p["p2_height"].value, p["p2_hwhm"].value = 1000, 0.005
    p["p2_center"].set(expr="p1_center")
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.redchi < 1.5
    assert r.params["p1_hwhm"].value == pytest.approx(0.0005, rel=0.03)
    assert r.params["p2_hwhm"].value == pytest.approx(0.003, rel=0.03)
    assert r.params["p2_center"].value == r.params["p1_center"].value
    # Poisson maximum likelihood gives the same answer
    r2 = m.fit(p, x, y, method="poisson", counts=y)
    assert r2.params["p2_hwhm"].value == pytest.approx(0.003, rel=0.03)


def test_reorder_renames_constraints():
    m = FitModel(peaks=["gauss", "lorentz", "lorsq"])
    p = m.make_params()
    p["p3_center"].set(expr="p1_center + 1")
    for k in (1, 2, 3):
        p[f"p{k}_height"].value = k
    new = m.reorder(p, [3, 1, 2])
    assert m.peaks == ["lorsq", "gauss", "lorentz"]
    assert new["p1_center"].expr == "p2_center + 1"
    assert [new[f"p{k}_height"].value for k in (1, 2, 3)] == [3, 1, 2]


def test_user_function_and_corrections():
    m = FitModel(peaks=["uf"], bg_order=0, uf_expr="h*exp(-(x-c)/w) + u1")
    m.udfa = (5.0,) + (0.0,) * 9
    p = m.make_params()
    p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = 2, 0, 1
    assert m.evaluate(p, np.array([0.0]))[0] == pytest.approx(7.0)
    assert bose_factor(np.array([0.0]), 10)[0] == 1.0
    assert bose_factor(np.array([1.0]), 48.0)[0] == pytest.approx(1 / (1 - np.exp(-1)))
    assert form_factor_sq(np.array([0.0]), (0.5, 1, 0.3, 1, 0.1, 1, 0.1))[0] == pytest.approx(1.0)
    m.corr = Corrections(bose_T=48.0)
    p["p1_hwhm"].value = 1e9  # flat peak
    assert m.evaluate(p, np.array([1.0]))[0] == pytest.approx(7 / (1 - np.exp(-1)), rel=1e-6)


def test_summation_and_dataops():
    x = np.linspace(-1, 1, 201)
    y = 10 + 100 * np.exp(-LN2 * x**2 / 0.1**2)
    val, err, bl, br = summation(x, y, np.sqrt(y), 20, 20)
    assert val == pytest.approx(100 * 0.1 * np.sqrt(np.pi / LN2), rel=0.01)
    e = np.ones_like(y)
    nx, ny, ne = transform(x, y, e, "2*x+1", "y*3")
    assert nx[0] == -1 and ny[0] == pytest.approx(3 * y[0]) and ne[0] == pytest.approx(3)
    ax, ay, ae = average(x, y, e, 21)
    assert len(ax) == 21 and ax[0] == -1 and ax[-1] == 1
    sx, sy, se = combine((x, y, e), (x, y, e), "subtract")
    assert np.allclose(sy, 0) and np.allclose(se, np.sqrt(2))
    mx, my, me = combine((x, y, e), (x, 2 * y, e), "multiply")
    assert np.allclose(my, 2 * y ** 2) and np.allclose(me, np.hypot(2 * y * e, y * e))
    dx, dy, de = combine((x, y, e), (x, 2 * y, e), "divide")
    assert np.allclose(dy, 0.5) and np.allclose(de, np.hypot(e / (2 * y), e / (4 * y)))
    px, py, pe = combine((x[:50], y[:50], e[:50]), (x[50:], y[50:], e[50:]), "append")
    assert np.allclose(px, x)


def test_mu_from_fluorescence():
    """A.7 with a known mu(E) gives I_F; mu_from_fluorescence recovers mu(E)."""
    from pydiffit.dataops import mu_from_fluorescence

    E = np.linspace(7.20, 7.30, 201)
    e1, e2, muf, g = 7.21, 7.29, 1.4, 0.8
    mu1 = 1.0
    f = (e1 / E) ** 3
    mux = 2.0 / (1 + np.exp(-(E - 7.25) / 0.003)) + 3.0 * np.exp(-((E - 7.252) / 0.002) ** 2)
    mux[E <= e1] = 0
    mu_true = mu1 * f + mux
    mu2 = float(np.interp(e2, E, mu_true))
    c1, c2 = 5.0, 40.0
    i_f = (c1 * f + c2 * mux) / (mu1 * f + mux + muf * g)
    mu, err = mu_from_fluorescence(E, i_f, np.full_like(E, 0.01), e1, e2, mu1, mu2, muf, g)
    assert np.allclose(mu, mu_true, rtol=1e-6)
    assert np.all(err > 0)
    with pytest.raises(ValueError):
        mu_from_fluorescence(E, i_f, i_f, 7.0, e2, mu1, mu2, muf, g)
    E9 = E + 1.234e-6  # end points rounded to 6 digits (dialog) are accepted
    mu_from_fluorescence(E9, i_f, i_f, float(f"{E9[0]:.6g}"), float(f"{E9[-1]:.6g}"),
                         mu1, mu2, muf, g)
    i_thin = 0.3 * f + 7.0 * mux  # no self-absorption
    mu, err = mu_from_fluorescence(E, i_thin, np.full_like(E, 0.01), e1, e2, mu1, mu2, 0, 0,
                                   self_absorption=False)
    assert np.allclose(mu, mu_true, rtol=1e-9) and np.all(err > 0)
    with pytest.raises(ValueError, match="saturation"):  # IF above C2
        mu_from_fluorescence(E, i_f * (1 + 2 * mux), i_f, e1, e2, mu1, mu2, muf, g)


from pydiffit.batch import match_peaks  # noqa: E402


def _row(peaks, ok=True):
    r = {"scan": "s", "ok": ok, "peaks": " ".join(t for t, _, _ in peaks)}
    for k, (t, c, w) in enumerate(peaks, start=1):
        r[f"p{k}_center"], r[f"p{k}_hwhm"], r[f"p{k}_height"] = c, w, 10.0 * k
    return r


def test_match_peaks_changing_number_and_drift():
    rows = [_row([("gauss", 0.0, 0.001)]),
            _row([("gauss", -0.012, 0.003), ("lorentz", 0.0, 0.001), ("gauss", 0.012, 0.003)]),
            _row([("gauss", -0.018, 0.0023), ("lorentz", 0.0001, 0.001), ("gauss", 0.0186, 0.0024)]),
            _row([("gauss", 0.0, 0.0008)])]
    new, types, assign = match_peaks(rows)
    assert types == ["gauss", "lorentz", "gauss"] or types[1] in ("gauss", "lorentz")
    assert [r.get("p2_center") for r in new] == [0.0, 0.0, 0.0001, 0.0]
    assert new[0].get("p1_center") is None and new[2]["p1_center"] == -0.018
    assert new[2]["p3_center"] == 0.0186
    assert assign[1] == {1: 1, 2: 2, 3: 3} and assign[3] == {1: 2}
    assert new[0]["peaks"] == "- gauss -"


def test_match_peaks_narrow_and_broad_same_center():
    rows = [_row([("gauss", 0.0, 0.0005), ("lorsq", 0.0, 0.003)]),
            _row([("lorsq", 0.0001, 0.002), ("gauss", 0.0001, 0.0005)])]  # swapped order
    new, types, _ = match_peaks(rows)
    assert types == ["gauss", "lorsq"]
    assert new[1]["p1_hwhm"] == 0.0005 and new[1]["p2_hwhm"] == 0.002


def test_match_peaks_limited_to_fixed_number():
    rows = [_row([("gauss", 0.0, 0.001), ("gauss", 0.01, 0.001)]),
            _row([("gauss", 0.03, 0.001), ("gauss", 0.05, 0.001)]),  # both jumped far
            _row([("gauss", -0.02, 0.001)])]
    assert len(match_peaks(rows)[1]) == 2  # at most 2 peaks in a scan: 2 tracks
    for r in rows:
        r["_max_peaks"] = 2
    new, types, assign = match_peaks(rows)
    assert len(types) == 2
    assert new[1]["p1_center"] == 0.03 and new[1]["p2_center"] == 0.05
    assert assign[2] == {1: 1}


def test_match_peaks_same_number_in_every_scan():
    """One narrow peak that moves by more than 4 widths between scans and jumps
    back (Sohn energy scans 279->284, 319->326): one track, as with a fixed N."""
    centers = [28.40, 28.35, 28.25, 28.17, 28.17, 28.06, 27.98, 27.57, 27.90, 27.69]
    rows = [_row([("gauss", c, 0.025)]) for c in centers]
    new, types, _ = match_peaks(rows)
    assert types == ["gauss"] and [r["p1_center"] for r in new] == centers
    # a second peak in one scan: one more track, the moving peak stays p1
    rows[3] = _row([("gauss", 28.17, 0.025), ("gauss", 29.5, 0.025)])
    new, types, _ = match_peaks(rows)
    assert len(types) == 2 and new[7]["p1_center"] == 27.57 and new[3]["p2_center"] == 29.5


from pydiffit.readers import read_folder  # noqa: E402


def _bluesky_file(path, motor, n, temp, with_data=True):
    with h5py.File(path, "w") as f:
        f.attrs["default"] = "entry"
        e = f.create_group("entry")
        e.attrs["default"] = "data"
        e["title"] = "S0001-scan"
        d = e.create_group("data")
        d.attrs["signal"] = "APD"
        if with_data:
            x = np.linspace(-1, 1, n)
            d[motor] = x
            d["APD"] = 100 * np.exp(-x**2 / 0.02) + 5
            d["gI0"] = np.full(n, 1000.0)
            d["EPOCH"] = np.arange(n, dtype=float)
        md = e.create_group("instrument/bluesky/metadata")
        md["hints"] = (f"detectors:\n- APD\ndimensions:\n- !!python/tuple\n  - - {motor}\n"
                       "  - primary\nmonitor: gI0\n")
        md["plan_name"] = "scan"
        md["num_points"] = n
        b = e.create_group("instrument/bluesky/streams/baseline/temp_sample")
        b["value_start"], b["value_end"] = temp - 0.1, temp + 0.1
        h = e.create_group("instrument/bluesky/streams/baseline/temp_sample_setpoint")
        h["value_start"], h["value_end"] = 99.0, 99.0


def test_read_folder_one_scan_per_file(tmp_path):
    _bluesky_file(tmp_path / "scan_000001_master.hdf", "huber_euler_mu", 21, 10.0)
    _bluesky_file(tmp_path / "scan_000002_master.hdf", "energy", 11, 20.0)
    _bluesky_file(tmp_path / "scan_000003_master.hdf", "energy", 11, 20.0, with_data=False)
    (tmp_path / "spec_file.dat").write_text("#S 1 ascan\n#L a  b\n1 2\n")
    scans = read_folder(str(tmp_path))
    assert [s.name.split()[0] for s in scans] == ["scan_000001", "scan_000002"]
    assert read_folder.skipped == ["scan_000003_master.hdf"]
    s = scans[0]
    assert s._columns is None  # nothing loaded while listing
    assert (s.default_x, s.default_y, s.default_mon) == ("huber_euler_mu", "APD", "gI0")
    assert len(s.columns["APD"]) == 21
    assert s.meta["T_temp_sample (baseline)"] == pytest.approx(10.0)
    assert not any("setpoint" in k for k in s.meta)
    assert scans[1].default_x == "energy"


def test_spec_bluesky_single_space_labels(tmp_path):
    f = tmp_path / "bs.dat"
    f.write_text("#S 1 scan(detectors=['scaler1'], num=3)\n"
                 "#MD hints = {'dimensions': [(['mu'], 'primary')], 'monitor': 'gI0', "
                 "'detectors': ['APD']}\n#N 4\n#L mu Epoch gI0 APD\n"
                 "1 0 1000 5\n2 1 1000 50\n3 2 1000 6\n")
    (s,) = read_file(str(f))
    assert s.labels() == ["mu", "Epoch", "gI0", "APD"]
    assert (s.default_x, s.default_y, s.default_mon) == ("mu", "APD", "gI0")


from pydiffit.readers import (  # noqa: E402
    describe_scan,
    parse_bluesky_command,
    parse_bluesky_plan_args,
    parse_classic_spec_command,
)


def test_scan_descriptions():
    p = parse_bluesky_command("lup(detectors=['scaler1'], num=11, args='['huber_euler_gamma', "
                              "-0.05, 0.05]', per_step='None')")
    assert describe_scan(*p, npts=11) == "lup  huber_euler_gamma -0.05..0.05  (11 pts)"
    p = parse_bluesky_command("hklscan(detectors=['s'], num=41, args='['h', 0.98, 1.1, 'k', 1.02, "
                              "0.9, 'l', 7e-08, 7e-08]', per_step='None')")
    assert describe_scan(*p, npts=20) == "hklscan  h 0.98..1.1, k 1.02..0.9  (20/41 pts)"
    p = parse_bluesky_command("grid_scan(detectors=['s'], args='['h', 0.7, 1.3, 121, 'k', 0.7, "
                              "1.3, 121, False]', per_step='None')")
    assert p[2] == 121 * 121 and p[1][0] == ("h", 0.7, 1.3, 121)
    assert parse_bluesky_command("hklscan  -0.04 0.04  0 0  3 3  200 0.5") is None
    p = parse_classic_spec_command("hklscan  -0.04 0.04  0 0  3 3  200 0.5")
    assert describe_scan(*p, npts=201) == "hklscan  H -0.04..0.04  (201 pts)"
    p = parse_classic_spec_command("a2scan tth 38 40 th 20 21 50 1")
    assert describe_scan(*p, npts=51) == "a2scan  tth 38..40, th 20..21  (51 pts)"
    yaml = ("args:\n- EpicsMotor(prefix='4idgSoft:m4', name='huber_euler_mu', parent='x',\n"
            "  timeout=None)\n- 26.5\n- 30.5\ndetectors:\n- foo\nnum: 31\n")
    assert parse_bluesky_plan_args(yaml) == ["huber_euler_mu", 26.5, 30.5]


def test_short_labels(tmp_path):
    from pydiffit.readers import short_label

    assert short_label("lup", "huber_euler_phi", 21, 21) == "lup huber_euler_phi  (21 pts)"
    assert short_label("scan", "mu", 56, 61) == "scan mu  (56/61 pts)"
    f = tmp_path / "bs.dat"
    f.write_text("#S 7 lup(detectors=['s'], num=3, args='['mu', -1, 1]', per_step='None')\n"
                 "#L mu APD\n1 5\n2 50\n3 6\n")
    (s,) = read_file(str(f))
    assert s.name == "#S 7    lup mu  (3 pts)"


def test_read_folder_merges_primary_stream(tmp_path):
    """entry/data can miss columns (POLAR Eiger scans); take them from the
    Bluesky primary stream (<name>/value)."""
    p = tmp_path / "scan_000035_master.hdf"
    _bluesky_file(p, "huber_euler_h", 11, 10.0)
    with h5py.File(p, "a") as f:
        del f["entry/data/huber_euler_h"]
        md = f["entry/instrument/bluesky/metadata"]
        del md["hints"]
        md["hints"] = ("detectors:\n- eiger_stats2_total\ndimensions:\n- !!python/tuple\n"
                       "  - - huber_euler_h\n  - primary\nmonitor: gI0\n")
        prim = f.create_group("entry/instrument/bluesky/streams/primary")
        prim["huber_euler_h/value"] = np.linspace(0.8, 1.2, 11)
        prim["eiger_stats2_total/value"] = np.arange(11.0)
        prim["eiger_image/time"] = np.arange(11.0)  # no 'value': ignored
    (s,) = read_folder(str(tmp_path))
    assert (s.default_x, s.default_y, s.default_mon) == ("huber_euler_h", "eiger_stats2_total",
                                                         "gI0")
    assert s.columns["huber_euler_h"][-1] == pytest.approx(1.2)
    assert "APD" in s.columns and "eiger_image" not in s.columns


def test_classic_hklscan_default_x(tmp_path):
    f = tmp_path / "c.spc"
    f.write_text("#S 1  hklscan  0 0  0 0  1.8 2.2  2 1\n#L H  K  L  APD\n"
                 "0 0 1.8 5\n0 0 2.0 50\n0 0 2.2 6\n"
                 "#S 2  hklscan  -0.04 0.04  0 0  3 3  2 1\n#L H  K  L  APD\n"
                 "-0.04 0 3 5\n0 0 3 50\n0.04 0 3 6\n")
    s1, s2 = read_file(str(f))
    assert s1.default_x == "L" and s2.default_x == "H"
    assert s1.name == "#S 1    hklscan L  (3 pts)"


def test_spec_metadata(tmp_path):
    f = tmp_path / "m.spc"
    f.write_text("#F m\n#O0 4C Two Theta  4C Theta       Chi\n#O1 Cryo Z  Phi\n\n"
                 "#S 1  ascan  th 1 2  2 1\n#P0 39.3 22.7 -90.4\n#P1 760.5 -6.9\n"
                 "#Q 0.04 0 3.0008\n#U Energy: 2.8387\n#U AMI_Field: 0.000        kG\n"
                 "#X Control: 41K  Sample: 41.116K Sensor3: 0K\n#L 4C Theta  APD\n"
                 "1 5\n1.5 50\n2 6\n")
    (s,) = read_file(str(f))
    m = s.meta
    assert m["md:4C Two Theta"] == 39.3 and m["md:Chi"] == -90.4 and m["md:Phi"] == -6.9
    assert m["md:Q_L"] == 3.0008 and m["md:Energy"] == 2.8387 and m["md:AMI_Field"] == 0.0
    assert m["T_Sample (header)"] == 41.116 and "T_Sensor3 (header)" not in m


def test_fio_reader_and_folder(tmp_path):
    from pydiffit.readers import read_fio

    hdr = ("!\n! Comments\n%c\n Filename: s_{n}.fio\n Start_time: 5:06:17 PM on Wed, Dec 13, 2000\n"
           " Scan_type: WS\n!\n! Parameter\n%p\n monow= -5.44682\n Ring current =  82.71 \n"
           " Wavelength = 0.107610\n sample_temp = {t}\n!\n! Data\n%d\n Col 1 xValues float\n"
           " Col 2 lambda float\n Col 3 temperature_s float\n")
    for n, t in ((2, 10.0), (10, 20.0)):
        body = "".join(f"{x:g} {100 * np.exp(-x * x / 0.1) + 5:g} {t}\n" for x in np.linspace(-1, 1, 9))
        (tmp_path / f"s_{n}.fio").write_text(hdr.replace("{n}", str(n)).replace("{t}", str(t)) + body)
    (tmp_path / "s_5.fio").write_text(hdr.replace("{n}", "5").replace("{t}", "1").split("%d")[0])
    s = read_fio(str(tmp_path / "s_2.fio"))
    assert s.labels() == ["WS", "lambda", "temperature_s"]
    assert (s.default_x, s.default_y) == ("WS", "lambda")
    assert s.meta["md:Ring current"] == 82.71 and s.meta["md:monow"] == -5.44682
    assert s.meta["Scan_type"] == "WS" and s.name == "s_2  WS  (9 pts)"
    scans = read_folder(str(tmp_path))
    assert [x.name.split()[0] for x in scans] == ["s_2", "s_10"]  # numeric order
    assert read_folder.skipped == ["s_5.fio"]  # no data section


def test_fio_online_prefixed_columns(tmp_path):
    from pydiffit.readers import read_fio

    x = np.linspace(41.9, 42.9, 11)
    rows = "".join(f"{a:g} {a:g} {100 * np.exp(-(a - 42.4) ** 2 / 0.01) + 5:g} 9300\n" for a in x)
    (tmp_path / "hfb_01525.fio").write_text(
        "!\n%c\n EXP_MOT17-Scan started at 19-Sep-2010 07:18:40, ended 07:20:32\n"
        "%p\n ENERGY  =  8068.68\n%d\n Col 1 HFB_01525_POS  FLOAT\n"
        " Col 2 HFB_01525_EXP_MOT17  FLOAT\n Col 3 HFB_01525_EXP_C01_POINT_DETECTOR  FLOAT\n"
        " Col 4 HFB_01525_EXP_VFC01_BEAM_MONITOR_VERT.  FLOAT\n" + rows)
    s = read_fio(str(tmp_path / "hfb_01525.fio"))
    assert s.labels()[:2] == ["POS", "EXP_MOT17"]
    assert (s.default_x, s.default_y) == ("POS", "EXP_C01_POINT_DETECTOR")
    assert s.default_mon == "EXP_VFC01_BEAM_MONITOR_VERT."
    assert s.name == "hfb_01525  EXP_MOT17  (11 pts)" and s.meta["md:ENERGY"] == 8068.68


EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "examples", "temperature_series.h5")


def _qt_app(monkeypatch, path=EXAMPLE, scans=(0,)):
    """Qt main window (offscreen, dialogs fail the test) showing scans[0] of `path`."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror", "showwarning"):  # never block on a dialog
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"),
                            raising=False)
    monkeypatch.setattr(core, "save_settings", lambda s: None)  # keep ~/.pydiffit.json
    w = make_app(path)
    for _ in range(200):  # the file is loaded from the event loop
        w._qapp.processEvents()
        if len(w.scans) > max(scans):
            break
        time.sleep(0.01)
    assert len(w.scans) > max(scans)
    w.show_scan_index(scans[0])
    return w


def _qt_batch(monkeypatch, path=EXAMPLE, scans=(0, 1, 2), groups=""):
    """Qt main window (offscreen, dialogs fail the test) with a 1-peak batch fit of
    `scans`; returns (core module, main window, batch window)."""
    from pydiffit import core

    w = _qt_app(monkeypatch, path, scans)
    w.estimate(quiet=True, n=1)
    monkeypatch.setattr(core, "FormDialog", lambda *a, **k: core._FormResult(
        [w.BATCH_RUN[0], w.BATCH_START[1], "as found in each scan", "5, 5", "", groups, w.BATCH_MODEL[0]]))
    w.lst.selection_clear(0, core.END)
    for i in scans:
        w.lst.selection_set(i)
    w.batch_fit()
    return core, w, w._windows[-1]


def test_refit_from_batch_window_updates_row(monkeypatch):
    """A scan shown from the batch results and fitted again (here with a second
    peak) replaces its row in the batch results; other scans are untouched."""
    core, w, bw = _qt_batch(monkeypatch)
    try:
        bw.var_logy.set(True)
        before = dict(bw.raw_rows[2])
        bw.show_row(1)
        w.select_peak_row(1)
        w.duplicate_peak()
        w.params["p2_center"].value += 3 * abs(w.params["p2_hwhm"].value)
        w.params["p2_height"].value *= 0.3
        assert w.do_fit(quiet=True) is not None
        nb = w._windows[-1]
        assert nb is not bw and bw not in w._windows
        assert nb.raw_rows[1]["peaks"] == "gauss gauss" and nb.npk == 2
        assert nb.raw_rows[2]["p1_center"] == before["p1_center"]
        assert nb.var_logy.get()
        w.show_scan_index(2)  # fitting another scan leaves the window alone
        w.do_fit(quiet=True)
        assert w._windows[-1] is nb
    finally:
        w.close()


def test_qt_font_scale(monkeypatch):
    """View > Larger / Smaller / Normal font: application font, fonts set on widgets,
    pixel widths, table columns, plot dpi and window size follow; back at normal
    everything is as built (no drift by rounding); the factor is kept in settings."""
    w = _qt_app(monkeypatch)
    try:
        from PySide6 import QtWidgets

        from pydiffit import uiscale

        qapp = QtWidgets.QApplication.instance()
        field = w.var_norm.w  # line(width=90)
        rep = w.txt.w  # fixed font
        t = w.table
        before = (qapp.font().pointSizeF(), field.maximumWidth(), rep.font().pointSizeF(),
                  t.font().pointSizeF(), t.columnWidth(0), w.fig.dpi, w.size())
        assert w.set_font_scale(1.5) == 1.5 and uiscale.scale() == 1.5
        assert w.settings["font_scale"] == 1.5
        assert qapp.font().pointSizeF() == pytest.approx(before[0] * 1.5)
        assert field.maximumWidth() == round(before[1] * 1.5)
        assert rep.font().pointSizeF() == pytest.approx(before[2] * 1.5)
        assert t.font().pointSizeF() == pytest.approx(before[3] * 1.5)
        assert t.columnWidth(0) == round(before[4] * 1.5)
        assert w.fig.dpi == pytest.approx(before[5] * 1.5)
        assert w.width() >= before[6].width()
        for d in (1, 1, -1, 1, -1, -1, -1, -1, -1, -1):  # 1.5 up and down to 1
            w.font_step(d)
        assert uiscale.scale() == 1.0
        w.font_step(1)
        w.font_step(0)  # Ctrl+0
        assert uiscale.scale() == 1.0 and w.settings["font_scale"] == 1.0
        after = (qapp.font().pointSizeF(), field.maximumWidth(), rep.font().pointSizeF(),
                 t.font().pointSizeF(), t.columnWidth(0), w.fig.dpi)
        assert after == pytest.approx(before[:6], abs=1)
        assert after[:4] == pytest.approx(before[:4])
        assert uiscale.step(1) == 1.1 and uiscale.clamp(99) == uiscale.LIMITS[1]
    finally:
        w.set_font_scale(1.0)
        w.close()


def test_fluctuating_metadata_hidden(monkeypatch):
    """Metadata that only scatter between scans are hidden from the x and Other
    lists until 'show all' is ticked; ramps and settings changed in steps stay."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import make_app

    rng = np.random.default_rng(1)
    rows = [{"scan": f"scan{i:03d}", "scan_number": i, "ok": True, "peaks": "gauss",
             "p1_height": 1.0 + i, "md:noise": 1.0 + 1e-4 * rng.standard_normal(),
             "md:ramp": 0.1 * i + 1e-4 * rng.standard_normal(),
             "md:steps": float(i // 10), "md:const": 2.0,
             "md:field": [-2.0, 0.0, 2.0][i % 3] + 1e-5 * rng.standard_normal(),  # every scan
             "md:encoder": 89.0 + 3e-5 * rng.standard_normal(),  # last digits only
             "md:mu": 55.0 + 1e-3 * rng.standard_normal(), "md:mu_err": 2.4,  # < spread in scan
             "<APD>": 1.0 + 1e-4 * rng.standard_normal()}  # data column: always offered
            for i in range(1, 31)]
    w = make_app()
    try:
        bw = w.merge_rows(rows)
        assert bw.var_strong.get()  # default: only strong changes
        assert "<APD>" in bw.others and "<APD>" in bw.cx["values"]
        assert {"md:ramp", "md:steps", "md:field"} <= set(bw.others)
        assert not {"md:noise", "md:encoder", "md:mu"} & set(bw.others)
        bw.var_strong.set(False)
        assert bw.fluct == {"md:noise", "md:encoder", "md:mu"}
        assert "md:noise" not in bw.others and "md:ramp" in bw.others
        assert "md:steps" in bw.cx["values"] and "md:noise" not in bw.cx["values"]
        assert "3 hidden" in bw.lbl_xcount.cget("text")
        assert "md:noise" not in bw.cb_filter["values"]  # Select scans: as the x axis
        assert "p1_height" in bw.cb_filter["values"]
        bw.var_strong.set(True)
        bw.var_fluct.set(True)  # 'show all' unticks 'only strong changes'
        assert "md:noise" in bw.cb_filter["values"]
        assert not bw.var_strong.get()
        assert "md:noise" in bw.others and "md:noise" in bw.cx["values"]
        bw.var_strong.set(True)  # and the other way round
        assert not bw.var_fluct.get() and "md:noise" not in bw.others
        bw.var_fluct.set(True)
        assert "md:noise" in bw.x_choices  # Ask Claude still sees every column
    finally:
        w.close()
    w = make_app()
    try:  # three scans: no between-scan statistics, the other rules still work
        bw = w.merge_rows(rows[:3])
        assert {"md:encoder", "md:mu"} <= bw.fluct  # below 0.01 % (md:noise too, by chance)
        assert not {"md:field", "md:ramp", "md:steps"} & bw.fluct
    finally:
        w.close()


def test_results_select_range_and_compare(monkeypatch, tmp_path):
    """FITRES-like: scans selected by the range of a quantity are the only ones
    plotted and written; saved results of another run are drawn for comparison."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    import json

    from pydiffit.agent import GuiTools
    from pydiffit.gui_qt import make_app

    rows = [{"scan": f"scan{i:03d}", "scan_number": i, "ok": True, "peaks": "gauss",
             "p1_height": 10.0 - i, "p1_center": 1.0, "redchi": float(i % 4),
             "<T>": 10.0 * i, "<T>_err": 0.5} for i in range(1, 11)]
    w = make_app()
    try:
        bw = w.merge_rows(rows)
        bw.select_list_row(2)  # the selected scan is marked: a ring and a vertical line
        lines = [a for a in bw._mark_artists if a.get_marker() == "o"]
        assert len(lines) == 1 and lines[0].get_xdata()[0] == bw.column(bw.xkey())[2]
        assert len(bw._mark_artists) == 2
        bw.var_xmode.set("temp")  # x error bars (spread during the scan) are written
        bw.ct.set("<T>")
        sc = read_file(bw.write_fit_results(str(tmp_path / "xe.dat")))[0]
        assert list(sc.columns)[:2] == ["<T>", "p1_height"] and "<T>_err" in sc.columns
        assert sc.meta.get("error_column") != "<T>_err"  # no y error: not in the 3rd column
        bw.var_xerr.set(False)
        assert "<T>_err" not in read_file(bw.write_fit_results(str(tmp_path / "xe2.dat")))[0].columns
        bw.var_xerr.set(True)
        bw.var_xmode.set("scan")
        assert bw.set_row_filter("redchi", None, 1.5) == 5  # redchi 0 or 1
        bw.select_list_row(2)  # redchi 3: outside, only the vertical line
        assert len(bw._mark_artists) == 1
        assert bw.cb_filter.get() == "redchi" and bw.var_fmax.get() == "1.5"
        out = bw.write_fit_results(str(tmp_path / "sel.dat"))
        assert len(np.atleast_2d(np.loadtxt(out))) == 5
        other = tmp_path / "run2.json"
        other.write_text(json.dumps({"pydiffit_batch": 1, "rows": [
            dict(r, p1_height=2 * r["p1_height"]) for r in rows]}))
        assert bw.compare_with(str(other)) == "run2"
        labels = [t.get_text() for t in bw.fig.axes[0].get_legend().get_texts()]
        assert any("[run2]" in t for t in labels)
        t = GuiTools(w)
        assert t.results_edit("select", key="")["selected"] == 10
        assert t.results_edit("compare")["compared"] == []
    finally:
        w.close()


def test_globalfit_shared_width():
    """Simultaneous fit: one common width for a series of weak peaks, closer to the
    truth and with a smaller error than the scatter of independent fits; a
    constraint of the model (p2_center = p1_center) holds in every scan."""
    from pydiffit import globalfit

    rng = np.random.default_rng(3)
    model = FitModel(peaks=["gauss", "gauss"], bg_order=0)
    x = np.linspace(-1, 1, 121)
    w_true = 0.08
    sets, starts = [], []
    for j in range(12):
        c = 0.01 * j
        y = 5 + (20 + j) * np.exp(-np.log(2) * ((x - c) / w_true) ** 2) \
            + 8 * np.exp(-np.log(2) * ((x - c) / 0.3) ** 2)
        y = rng.poisson(y).astype(float)
        e = np.sqrt(np.clip(y, 1, None))
        p = model.make_params()
        p["bg0"].value, p["p1_height"].value, p["p1_center"].value = 5, 20 + j, c
        p["p1_hwhm"].value, p["p2_height"].value, p["p2_hwhm"].value = 0.1, 8, 0.3
        p["p2_center"].set(expr="p1_center")
        starts.append(model.fit(p, x, y, e).params)
        sets.append((x, y, e, None))
    indep = np.array([s["p1_hwhm"].value for s in starts])
    params = globalfit.build_params(starts, globalfit.expand_shared(["p1_hwhm"], list(starts[0])))
    res, stats = globalfit.fit(model, sets, params, starts[0])
    g = res.params["g_p1_hwhm"]
    assert res.success and abs(g.value - w_true) < 3 * g.stderr
    assert g.stderr < np.std(indep)
    for j in range(12):
        sj = globalfit.split_params(res.params, j, starts[0])
        assert sj["p1_hwhm"].value == g.value and sj["p2_center"].value == sj["p1_center"].value
        assert np.isfinite(model.integrals(sj)[0][1])
    assert len(stats) == 12 and all(n == len(x) for _, n in stats)
    with pytest.raises(ValueError):
        globalfit.expand_shared(["p9_hwhm"], list(starts[0]))
    # wildcards for parameters the peaks do not have are skipped (Gaussians: no shape)
    assert globalfit.expand_shared(["p*_hwhm", "p*_shape"], list(starts[0])) == \
        ["p1_hwhm", "p2_hwhm"]
    with pytest.raises(ValueError, match="no parameter 'p1_shape'"):
        globalfit.expand_shared(["p1_shape"], list(starts[0]))


def test_marked_scans_written_to_select_field(monkeypatch):
    """Marked scans go into the select field only when Batch run is pressed (not on
    every click, which would disturb the field and its history)."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6 import QtCore, QtTest, QtWidgets

    from pydiffit import core as core_mod
    from pydiffit.gui_qt import make_app

    w = make_app()
    try:
        w.open_path(EXAMPLE_H5)
        lw = w.findChild(QtWidgets.QListWidget)

        def click(row, mod=QtCore.Qt.NoModifier):
            r = lw.visualItemRect(lw.item(row))
            QtTest.QTest.mouseClick(lw.viewport(), QtCore.Qt.LeftButton, mod, r.center())

        click(1)
        click(5, QtCore.Qt.ShiftModifier)
        assert w.var_rsel.get() == ""  # clicks leave the field alone
        monkeypatch.setattr(core_mod, "FormDialog", lambda *a, **k: core_mod._FormResult(None))
        w._batch_fit()  # Batch run (dialog cancelled): the marked scans are written
        assert w.var_rsel.get() == "2,6,1"
    finally:
        w.close()


def test_simultaneous_batch_run(monkeypatch):
    """Batch run 'simultaneous fit' on the example series: one row per scan in the
    batch results, the shared width identical in all; also from Ask Claude."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.agent import GuiTools
    from pydiffit.gui_qt import make_app

    w = make_app()
    try:
        w.open_path(EXAMPLE_H5)
        w.show_scan_index(0)
        w.estimate(quiet=True, n=2)
        w.do_fit(quiet=True)
        units = [(i, []) for i in range(10)]
        rows = w.run_global(list(range(10)), units, "p*_hwhm")
        assert len(rows) == 10 and all(r["ok"] and r["_global"] for r in rows)
        assert len({r["p1_hwhm"] for r in rows}) == 1 and len({r["p1_height"] for r in rows}) == 10
        assert len(w.results_window.raw_rows) == 10
        with pytest.raises(ValueError):
            w.run_global(list(range(10)), units, "nothing_*")
        out = GuiTools(w).batch_fit("1,4", shared="p1_hwhm")
        assert len({r["p1_hwhm"] for r in out["rows"]}) == 1
    finally:
        w.close()


def test_procedure_save_run_and_cli(monkeypatch, tmp_path):
    """Recorded procedure: model, fit range and batch settings saved as p<scan>.json,
    repeated in a fresh window, by Ask Claude and without a window (--run)."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    import shutil

    from pydiffit import common
    from pydiffit.agent import AgentBackend, GuiTools
    from pydiffit.gui_qt import make_app
    from pydiffit.procedure import run_cli

    data = tmp_path / "series.h5"
    shutil.copy(EXAMPLE_H5, data)
    w = make_app()
    backend = AgentBackend(common._Backend.impl)
    monkeypatch.setattr(common._Backend, "impl", backend)
    try:
        w.open_path(str(data))
        w.show_scan_index(0)
        w.var_xmin.set("28")
        w.var_xmax.set("30.56")
        w.range_user = True
        w.change_range()
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        w.last_batch = {"run": w.BATCH_RUN[0], "start": w.BATCH_START[0], "npeaks": 0,
                        "keep_model": True, "shared": "", "su": [5, 5], "scans": "1,10",
                        "groups": ""}
        names = {}
        backend.asksaveasfilename = lambda **kw: (names.update(kw), str(tmp_path / "p1.json"))[1]
        proc = w.save_procedure()
        assert names["initialfile"] == "p1.json" and os.path.exists(proc)
    finally:
        w.close()
    w = make_app()
    try:
        w.open_path(str(data))
        rows = w.run_procedure_on(w.read_procedure(proc), "2,6")
        assert len(rows) == 5 and {r["peaks"] for r in rows} == {"gauss"}
        assert w.get_range() == (28.0, 30.56)
        assert GuiTools(w).run_procedure(proc, scans="1,3")["scans"] == 3
    finally:
        w.close()
    w = make_app()  # Load procedure: settings into the window, the dialog uses them
    try:
        w.open_path(str(data))
        w.show_scan_index(4)
        st = w.load_procedure(proc)
        assert st is not None and w.model.peaks == ["gauss"]
        assert w.get_range() == (28.0, 30.56) and w.batch_scans == "1,10"
        assert w.last_batch["start"] == w.BATCH_START[0]
        seen = {}

        def form(master, title, fields, note=""):
            seen.update({f[0]: f[1] for f in fields})
            return None  # cancelled
        monkeypatch.setattr(common._Backend.impl, "form", form, raising=False)
        w._batch_fit()
        assert seen["fit: start each fit from"][0] == w.BATCH_START[0]
        assert seen["fit: keep the current model"][0] == w.BATCH_MODEL[1]
        assert GuiTools(w).load_file("procedure", proc)["peaks"] == ["gauss"]
    finally:
        w.close()
    assert run_cli([proc, str(data), "--scans", "3,8", "--out", str(tmp_path / "out")]) == 0
    assert sorted(os.listdir(tmp_path / "out")) == [
        "series_p1.csv", "series_p1_batch.json", "series_p1_fitres.dat"]


def test_fio_detector_choice_p09(tmp_path):
    """P09 FIO: the counter exp_c01 with the analyzer peak is the default detector, not
    the monitor exp_vfc01 (name ending in c01 too) nor a summed monitor with a spike."""
    from pydiffit.readers import read_fio

    x = 44.36 + 0.01 * np.arange(51)
    peak = 3000 + 4e5 * np.exp(-np.log(2) * ((x - 44.613) / 0.025) ** 2)
    mon = 26000 + 50 * np.sin(np.arange(51))
    summ = 27000 + 40 * np.cos(np.arange(51))
    summ[30] = 40000  # single spike
    lines = ["!", "%c", " dscan pth -0.25 0.25 50 1.0", "!", "%p", "peta = -90", "!", "%d",
             " Col 1 pth DOUBLE", " Col 2 exp_vfc01 DOUBLE", " Col 3 sumvfcs_counts DOUBLE",
             " Col 4 exp_c01 DOUBLE"]
    lines += [f" {a:.4f} {b:.1f} {c:.1f} {d:.1f}" for a, b, c, d in zip(x, mon, summ, peak)]
    (tmp_path / "xmcd_00224.fio").write_text("\n".join(lines) + "\n")
    s = read_fio(str(tmp_path / "xmcd_00224.fio"))
    assert (s.default_x, s.default_y) == ("pth", "exp_c01") and s.meta["md:peta"] == -90


def test_batch_keeps_columns_for_all_scans(monkeypatch):
    """A batch run fits every scan with the columns shown at its start, also scans
    whose own default detector differs; hand-picked columns are restored after."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import make_app

    w = make_app()
    try:
        w.open_path(EXAMPLE_H5)
        w.scans[2].default_y = "data/monitor"  # this scan alone would use another column
        w.show_scan_index(0)
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        ycol = w.current_columns()[1]
        seen = []
        orig = w.do_fit
        monkeypatch.setattr(w, "do_fit", lambda *a, **k: (seen.append(w.current_columns()[1]),
                                                          orig(*a, **k))[1])
        w.run_batch(list(range(4)), [(i, []) for i in range(4)], w.BATCH_START[0],
                    keep_model=True)
        assert seen == [ycol] * 4 and w.user_cols == set()
    finally:
        w.close()


def _mda_bytes(rank=1, npts=5, cur=5):
    """A small MDA file (EPICS saveData, XDR) for the reader tests: positioner with
    readback, two detectors (ring current, current amplifier), extra PVs."""
    import struct

    out = bytearray()

    def i(v):
        out.extend(struct.pack(">i", v))

    def s(text):  # counted string: length, then an XDR string
        b = text.encode()
        i(len(b))
        if b:
            i(len(b))
            out.extend(b + b"\0" * ((4 - len(b) % 4) % 4))

    out.extend(struct.pack(">f", 1.4))
    i(17)  # scan number
    i(rank)
    for _ in range(rank):
        i(npts)
    i(1)  # isRegular
    p_extra_at = len(out)
    i(0)  # pExtra, filled in below
    i(1), i(npts), i(cur)  # scan: rank, npts, curr_pt
    s("29idKappa:scan1"), s("Oct 12, 2018 17:14:25")
    i(1), i(2), i(0)  # positioners, detectors, triggers
    i(0)
    for f in ("29idmono:ENERGY_SP", "energy set", "LINEAR", "eV", "29idmono:ENERGY_MON",
              "energy", "eV"):
        s(f)
    for num, (pv, desc) in enumerate((("S:SRcurrentAI.VAL", "SR Current"),
                                      ("29idd:ca2:read", "TEY"))):
        i(num), s(pv), s(desc), s("")
    e = 850 + np.arange(npts, dtype=float)
    out.extend(struct.pack(f">{npts}d", *e))
    out.extend(struct.pack(f">{npts}f", *np.full(npts, 102.0)))
    out.extend(struct.pack(f">{npts}f", *(1e-9 * (1 + np.exp(-(e - 852) ** 2)))))
    out[p_extra_at:p_extra_at + 4] = struct.pack(">i", len(out))
    i(3)  # extra PVs: a double, a temperature (float), a string
    s("29idKappa:m9.RBV"), s("chi"), i(34), i(1), s("deg")
    out.extend(struct.pack(">d", 12.5))
    s("29idd:tc1:getVal_A.VAL"), s("sample temperature"), i(30), i(1), s("K")
    out.extend(struct.pack(">f", 10.5))
    s("29idKappa:saveData_comment1"), s(""), i(0), s("hello")
    return bytes(out)


def test_mda_reader(tmp_path):
    """EPICS sscan record (.mda): a 1-D scan with the positioner readback as x, the
    current amplifier as y (not the ring current), no default monitor, extra PVs as
    metadata; aborted scans keep the measured points; maps (rank 2) are not read and
    are left out of a folder."""
    from pydiffit.readers import read_folder

    (tmp_path / "mda_0017.mda").write_bytes(_mda_bytes())
    (tmp_path / "mda_0018.mda").write_bytes(_mda_bytes(cur=3))
    (tmp_path / "map_0001.mda").write_bytes(_mda_bytes(rank=2))
    s = read_file(str(tmp_path / "mda_0017.mda"))[0]
    assert (s.default_x, s.default_y, s.default_mon) == ("29idmono:ENERGY_MON", "29idd:ca2:read", "")
    assert list(s.columns[s.default_x]) == [850, 851, 852, 853, 854]
    assert s.meta["md:29idKappa:m9.RBV"] == 12.5 and s.meta["scan_number"] == 17
    # a 29-ID temperature controller reading is metadata, not offered as a temperature
    assert s.meta["md:29idd:tc1:getVal_A.VAL"] == 10.5
    assert "T_29idd:tc1:getVal_A.VAL (header)" not in s.meta
    assert len(read_file(str(tmp_path / "mda_0018.mda"))[0].columns["29idd:ca2:read"]) == 3
    with pytest.raises(ValueError, match="2-D"):
        read_file(str(tmp_path / "map_0001.mda"))
    names = sorted(x.name for x in read_folder(str(tmp_path)))
    assert names == ["mda_0017  (5 pts)", "mda_0018  (3 pts)"]
    # currents (|y| < 1, no counts): one error from the scan's noise, not sqrt(counts) = 1
    _, y, e = get_xy(s, s.default_x, s.default_y)
    assert 0 < e[0] < 1e-9 and np.all(e == e[0])
    sr = get_xy(s, s.default_x, "S:SRcurrentAI.VAL")[2]  # values ~ 100: Poisson as before
    assert sr[0] == pytest.approx(np.sqrt(102.0))


def test_atan_step_xas(monkeypatch):
    """Peak type 'atan': arctan step (XAS edge, Lorentzian broadening).  Estimate
    finds the step, the fit returns height, edge energy and hwhm, the 'integral' is
    the step height, and the derivative is a Lorentzian of that area."""
    from scipy.integrate import trapezoid

    from pydiffit.estimate import edge_guess
    from pydiffit.models import PEAK_TYPES, atan_derivative, atan_step

    e = np.linspace(7.08, 7.15, 281)  # keV
    y = 0.1 + 0.5 * (e - 7.08) + atan_step(e, 1.0, 7.112, 0.0015)
    y += np.random.default_rng(2).normal(0, 0.005, e.size)
    lo, h, c, w = edge_guess(e, y, rise=2.0)
    assert abs(c - 7.112) < 0.001 and 0.0008 < w < 0.003 and 0.8 < h < 1.2
    assert "atan" in PEAK_TYPES
    assert trapezoid(atan_derivative(e, 1.0, 7.112, 0.0015), e) == pytest.approx(
        atan_step(e[-1], 1.0, 7.112, 0.0015) - atan_step(e[0], 1.0, 7.112, 0.0015))
    model = FitModel(peaks=["atan"], bg_order=1, xl=7.08)
    p = model.make_params()
    p["bg0"].value, p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = lo, h, c, w
    r = model.fit(p, e, y, np.full(e.size, 0.005))
    P = r.params
    assert P["p1_height"].value == pytest.approx(1.0, abs=0.03)
    assert P["p1_center"].value == pytest.approx(7.112, abs=1e-4)
    assert P["p1_hwhm"].value == pytest.approx(0.0015, rel=0.1)
    integ, err = model.integrals(P)[0]
    assert integ == pytest.approx(abs(P["p1_height"].value)) and err == P["p1_height"].stderr


def test_atan_estimate_in_window(monkeypatch):
    """In the main window, type 'atan' + Estimate gives one step on an XAS edge."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import make_app
    from pydiffit.models import atan_step
    from pydiffit.readers import Scan

    e = np.linspace(7.08, 7.15, 141)
    y = 200 + 1000 * atan_step(e, 1.0, 7.112, 0.0015)
    w = make_app()
    try:
        w.add_derived_scan(Scan("xas", {"energy": e, "mu": y}, default_x="energy",
                                default_y="mu"))
        w.cb_type.set("atan")
        w.estimate(quiet=True)
        assert w.model.peaks == ["atan"]
        assert abs(w.params["p1_center"].value - 7.112) < 0.001
        res = w.do_fit(quiet=True)
        assert res.success and w.params["p1_height"].value == pytest.approx(1000, rel=0.02)
    finally:
        w.close()


def test_stokes_fit_formula():
    """I(η′) = I0 (1 + P1 cos 2η′ + P2 sin 2η′): exact data give the exact Stokes
    parameters; with noise within 3σ; |P3| = sqrt(1 − P1² − P2²); edge cases."""
    from pydiffit.stokes import report, stokes_fit

    eta = np.arange(0, 180, 15.0)
    t = np.radians(2 * eta)
    ideal = 1000 * (1 + 0.6 * np.cos(t) - 0.3 * np.sin(t))
    r = stokes_fit(eta, ideal, np.sqrt(ideal))
    assert r["P1"] == pytest.approx(0.6) and r["P2"] == pytest.approx(-0.3)
    assert r["P3"] == pytest.approx(np.sqrt(1 - 0.45)) and r["I0"] == pytest.approx(1000)
    assert r["psi"] == pytest.approx(np.degrees(0.5 * np.arctan2(-0.3, 0.6)))
    y = np.random.default_rng(1).poisson(ideal).astype(float)
    r = stokes_fit(eta, y, np.sqrt(y))
    for k, true in (("P1", 0.6), ("P2", -0.3), ("P3", np.sqrt(0.55))):
        assert abs(r[k] - true) < 3 * r[k + "_err"]
    assert "|P3|" in report(r)
    over = 1000 * (1 + 0.9 * np.cos(t) + 0.6 * np.sin(t))  # P1² + P2² > 1
    r = stokes_fit(eta, over)
    assert r["P3"] == 0 and r["note"]
    with pytest.raises(ValueError):
        stokes_fit(eta[:3], ideal[:3])
    with pytest.raises(ValueError):
        stokes_fit(np.full(6, 30.0), ideal[:6])
    with pytest.raises(ValueError, match="3 different"):  # only 0° and 90°: no P2
        stokes_fit([0, 90, 0, 90, 180], [3, 1, 3, 1, 3])


def test_stokes_fit_main_window(monkeypatch):
    """Stokes fit in the main window on the integral against the analyzer rotation
    md:huber_euler_ana_eta sent from the batch results (Select scans respected); the
    curve is drawn; Ask Claude gives the same."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import common
    from pydiffit.agent import AgentBackend, GuiTools
    from pydiffit.gui_qt import make_app

    eta = np.arange(0, 180, 15.0)
    t = np.radians(2 * eta)
    integ = 50 * (1 + 0.4 * np.cos(t) + 0.2 * np.sin(t))
    rows = [{"scan": f"scan{i:03d}", "scan_number": i + 1, "ok": True, "peaks": "gauss",
             "p1_height": 1.0, "p1_center": 0.0, "p1_integral": float(v),
             "p1_integral_err": 0.5, "md:huber_euler_ana_eta": float(e)}
            for i, (e, v) in enumerate(zip(eta, integ))]
    rows.append(dict(rows[0], scan="bad", scan_number=99, p1_integral=500.0,
                     **{"md:huber_euler_ana_eta": 7.0}))
    w = make_app()
    monkeypatch.setattr(common._Backend, "impl", AgentBackend(common._Backend.impl))
    try:
        bw = w.merge_rows(rows)
        t_ = GuiTools(w)
        t_.results_plot("md:huber_euler_ana_eta", ["p1_integral"])
        bw = w.results_window
        bw.set_row_filter("scan_number", None, 50)  # leaves out the outlier
        bw.send_to_main()
        r = w.stokes_fit_shown(show=False)
        assert r["P1"] == pytest.approx(0.4) and r["P2"] == pytest.approx(0.2)
        assert any(line.get_label() == "Stokes fit" for line in w.ax.lines)
        assert t_.stokes_fit()["P3"] == pytest.approx(np.sqrt(1 - 0.2))
        assert not hasattr(bw, "stokes_fit")  # no Stokes fit in the batch results window
    finally:
        w.close()


def test_batch_results_save_load_reconnect(monkeypatch, tmp_path):
    """Saved batch results reopen in a new main window with no data: the data file
    is opened, values are the same, and a click shows the scan with its model."""
    from pydiffit.gui_qt import W, make_app

    core, w, bw = _qt_batch(monkeypatch, os.path.abspath(EXAMPLE), scans=(2, 3, 4))
    out = str(tmp_path / "res.json")
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *a, **k: (out, ""))
    bw.save_results()
    centers = [r["p1_center"] for r in bw.raw_rows]
    w.close()
    w2 = make_app()
    try:
        assert not w2.scans
        lw = w2.load_batch_results(out)
        assert len(w2.scans) == 10
        assert [r["p1_center"] for r in lw.raw_rows] == centers
        lw.show_row(1)
        assert w2.scans.index(w2.scan) == 3 and w2.model.peaks == ["gauss"]
        assert w2.batch_link[0] is lw
    finally:
        w2.close()


def test_batch_list_reorder_and_add_to_results(monkeypatch):
    """Rows can be rearranged (window updated in place), a re-fit of a clicked scan
    updates its row wherever it is, and Add to results appends or replaces."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0, 1, 2, 3))
    try:
        names = lambda win: [r["scan"] for r in win.raw_rows]  # noqa: E731
        assert bw.tw_scans.topLevelItemCount() == 4
        bw.select_list_row(3)
        bw.move_row("top")
        assert w._windows[-1] is bw and bw.selected_row() == 0
        assert names(bw)[0] == "scan004" and [r["list_position"] for r in bw.rows] == [1, 2, 3, 4]
        bw.var_xmode.set("pos")
        assert bw.xkey() == "list_position"
        bw.tw_scans.itemPressed.emit(bw.tw_scans.topLevelItem(0), 0)
        assert w.scan.name == "scan004" and w.batch_link[1] is bw.raw_rows[0]
        w.params["p1_height"].value *= 1.1
        w.do_fit(quiet=True)
        win = w.results_window
        assert names(win) == ["scan004", "scan001", "scan002", "scan003"]
        assert win.raw_rows[0]["p1_height"] == w.params["p1_height"].value
        w.show_scan_index(6)
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        w.add_to_results()
        assert names(w.results_window)[-1] == "scan007" and len(w.results_window.raw_rows) == 5
        w.add_to_results()  # same scan again: replaced, not appended
        assert len(w.results_window.raw_rows) == 5
    finally:
        w.close()


def test_sum_into_results_window(monkeypatch):
    """SUM goes into the one results window: a new row, or added to the fit row of
    the scan (kept by a re-fit), replaced when done again; batch SUM merges too."""
    core, w, bw = _qt_batch(monkeypatch, scans=(4, 5, 6))
    try:
        rows = lambda: w.results_window.raw_rows  # noqa: E731
        n0 = len(rows())
        w.show_scan_index(2)  # no row yet: summation-only row
        w.add_sum_to_results()
        r2 = next(r for r in rows() if r["scan"] == "scan003")
        assert len(rows()) == n0 + 1 and "_state" not in r2
        assert np.isfinite(r2["su_integral"])
        w.add_sum_to_results()  # again: replaced, not appended
        assert len(rows()) == n0 + 1
        w.show_scan_index(4)  # fitted scan: su_* added, fit kept
        w.estimate(quiet=True, n=1)
        w.add_sum_to_results()
        r0 = next(r for r in rows() if r["scan"] == w.scan.name)
        assert len(rows()) == n0 + 1 and "_state" in r0 and "su_integral" in r0
        w.do_fit(quiet=True)  # re-fit keeps the stored sum
        w.add_to_results()
        r0 = next(r for r in rows() if r["scan"] == w.scan.name)
        assert "su_integral" in r0 and "_state" in r0
        w.batch_summation([(0, []), (1, [])], (5, 5))
        assert sum(isinstance(x, core.BatchCore) and x.is_open() for x in w._windows) == 1
        assert all("su_integral" in r for r in rows() if r["scan"] in ("scan001", "scan002"))
        assert len(rows()) == n0 + 3
    finally:
        w.close()


def test_show_fit_or_sum_and_send(monkeypatch):
    """Fit/Sum tick boxes choose what the results window plots and sends."""
    core, w, bw = _qt_batch(monkeypatch, scans=(4, 5, 6))
    try:
        w.show_scan_index(4)
        w.add_sum_to_results()
        win = w.results_window
        assert win.has_fit and win.has_sum and "su_integral" not in win.all_others
        assert not win.var_show_sum.get()
        keys = win.selected()
        assert keys and all(k.startswith("p") for k in keys)
        win.var_show_sum.set(True)
        assert "su_integral" in win.selected()
        win.var_show_fit.set(False)
        assert win.selected() == ["su_integral"]
        win.send_to_main()
        sc = w.scan
        assert "su_integral" in sc.columns and len(sc.columns["su_integral"]) == 1
        w.show_scan_index(0)
        win.var_show_fit.set(True)
        win.send_to_main()
        assert "su_integral" in w.scan.columns and any(k.startswith("p1_") for k in w.scan.columns)
    finally:
        w.close()


def test_single_results_window_merge_and_sort(monkeypatch, tmp_path):
    """Batch runs and Add to results go into one window in scan-number order;
    sorting by temperature; after a hand-made move new scans go to the end."""
    core, w, bw = _qt_batch(monkeypatch, scans=(4, 5, 6))
    try:
        names = lambda: [r["scan"] for r in w.results_window.raw_rows]  # noqa: E731
        w.lst.selection_clear(0, core.END)
        for i in (0, 1):
            w.lst.selection_set(i)
        w.batch_fit()
        assert names() == ["scan001", "scan002", "scan005", "scan006", "scan007"]
        assert sum(isinstance(x, core.BatchCore) and x.is_open() for x in w._windows) == 1
        w.show_scan_index(2)
        w.do_fit(quiet=True)
        w.add_to_results()
        assert names()[2] == "scan003" and len(names()) == 6
        rw = w.results_window
        rw.sort_by(rw.temps[0], True)
        temps = [r[rw.temps[0]] for r in w.results_window.rows]
        assert temps == sorted(temps, reverse=True)
        w.results_window.sort_by("scan_number", False)
        w.results_window.select_list_row(0)
        w.results_window.move_row("bottom")
        assert w.results_window.sort_key is None and names()[-1] == "scan001"
        w.show_scan_index(3)
        w.do_fit(quiet=True)
        w.add_to_results()
        assert names()[-1] == "scan004"
        w.results_window.select_list_row(1)
        w.results_window.remove_row()
        assert "scan003" not in names() and len(names()) == 6
        assert w.results_window.selected_row() == 1
        rw = w.results_window  # Table: one window, refreshed when pressed again
        rw.show_table()
        first = rw._table
        rw.show_table()
        assert rw._table is first and rw._table_widget.rowCount() == len(rw.rows)
        tk = w.results_window.table_keys()  # table / CSV: fit results first
        assert tk[:4] == ["scan", "scan_number", "ok", "peaks"]
        assert tk[4:8] == ["redchi", "intensity", "intensity_err", "p1_height"]
        last_peak = max(i for i, k in enumerate(tk) if k.startswith("p") and "_" in k[1:3])
        assert last_peak < tk.index("bg0")
        rw = w.results_window  # Write fit results: a column file that opens like a scan
        out = rw.write_fit_results(str(tmp_path / "fitres.dat"))
        sc = read_file(out)[0]
        keys = rw.selected()
        assert sc.default_x == rw.xkey() and sc.default_y in keys
        assert sc.meta["error_column"] == sc.default_y + "_err" and "scan_number" in sc.columns
        assert "intensity" in sc.columns and "intensity_err" in sc.columns
        r0 = rw.rows[0]
        assert r0["intensity"] == pytest.approx(sum(v for k, v in r0.items()
                                                    if k.endswith("_integral") and k[1].isdigit()))
        assert len(sc.columns[sc.default_x]) == len(rw.rows)
        rw = w.results_window  # scan list: reduced chi-squared next to the intensity
        assert rw.tw_scans.topLevelItem(0).text(3) == f"{rw.rows[0]['redchi']:.6g}"
        assert w.scan.name == names()[1]  # the now selected fit is shown
    finally:
        w.close()


@pytest.mark.parametrize("sign", [1, -1])
def test_knife_edge_fit_gives_beam_fwhm(sign):
    """Knife-edge scan (rising, or falling with h < 0) of a Gaussian beam with FWHM
    0.05: the edge type returns center, HWHM w = FWHM/2 and the step as integral."""
    from pydiffit.models import compile_user_function

    rng = np.random.default_rng(1)
    x = np.linspace(-0.3, 0.3, 121)
    fwhm, c0, step, bg = 0.05, 0.02, 5000.0, 200.0
    sigma = fwhm / (2 * np.sqrt(2 * LN2))
    from scipy.special import erf

    frac = 0.5 * (1 + erf((x - c0) / (sigma * np.sqrt(2))))
    y = rng.poisson(bg + step * (frac if sign > 0 else 1 - frac)).astype(float)
    from pydiffit.estimate import edge_guess

    lo, h0, c, w0 = edge_guess(x, y)  # start values as Estimate uses them
    assert np.sign(h0) == sign and c == pytest.approx(c0, abs=0.01)
    assert 2 * w0 == pytest.approx(fwhm, rel=0.3)
    m = FitModel(peaks=["edge"], bg_order=1, xl=x[0])
    p = m.make_params()
    p["bg0"].value = lo
    p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = h0, c, w0
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.success and r.redchi < 2
    assert r.params["p1_center"].value == pytest.approx(c0, abs=0.002)
    assert 2 * r.params["p1_hwhm"].value == pytest.approx(fwhm, rel=0.05)
    assert np.sign(r.params["p1_height"].value) == sign
    val, err = m.integrals(r.params)[0]
    assert val == pytest.approx(step, rel=0.02) and 0 < err < 0.02 * step
    # erf is also available in user functions
    f = compile_user_function("h/2*(1+erf(sqrt(ln2)*(x-c)/w))")
    h, c, w = (p[f"p1_{s}"].value for s in ("height", "center", "hwhm"))
    assert np.allclose(f(x, h, c, w), m.peak_curve(0, p, x))


def test_edge_guesses_find_two_edges_of_a_slit():
    """A slit (or gap) scanned through the beam: falling then rising edge.  The
    estimate finds both with their signs; N = 1 keeps the larger one."""
    from scipy.special import erf

    from pydiffit.estimate import edge_guesses

    rng = np.random.default_rng(3)
    x = np.linspace(-1, 1, 81)
    s1, s2 = 0.03 / 2.3548, 0.05 / 2.3548
    y = 1.4 - 1.3 * 0.5 * (1 + erf((x + 0.3) / (s1 * np.sqrt(2)))) \
        + 1.2 * 0.5 * (1 + erf((x - 0.2) / (s2 * np.sqrt(2))))
    y = y + rng.normal(0, 0.003, x.size)
    lo, g = edge_guesses(x, y, 0, err=np.full_like(x, 0.003))
    assert lo == pytest.approx(1.4, abs=0.02) and len(g) == 2
    (h1, c1, w1), (h2, c2, w2) = g
    assert h1 == pytest.approx(-1.3, rel=0.05) and h2 == pytest.approx(1.2, rel=0.05)
    assert c1 == pytest.approx(-0.3, abs=0.02) and c2 == pytest.approx(0.2, abs=0.02)
    m = FitModel(peaks=["edge", "edge"], bg_order=0, xl=x[0])
    p = m.make_params()
    p["bg0"].value = lo
    for k, (h, c, w) in enumerate(g, start=1):
        p[f"p{k}_height"].value, p[f"p{k}_center"].value, p[f"p{k}_hwhm"].value = h, c, w
    r = m.fit(p, x, y, np.full_like(x, 0.003))
    assert 2 * r.params["p1_hwhm"].value == pytest.approx(0.03, rel=0.1)
    assert 2 * r.params["p2_hwhm"].value == pytest.approx(0.05, rel=0.1)
    _, g1 = edge_guesses(x, y, 1)
    assert len(g1) == 1 and g1[0][0] < 0


@pytest.mark.parametrize("kind,shape", [("pvoigtf", 0.3), ("pearson7", 2.5), ("splitgauss", 0.4)])
def test_shape_peak_types(kind, shape):
    """Peak types with a 4th parameter (shape): the fit recovers it, the integral
    formula matches the numerical integral, duplicating and reordering keep it."""
    from pydiffit.models import PEAK_TYPES

    x = np.linspace(-3, 3, 601)
    func = PEAK_TYPES[kind][1]
    y_true = 10 + func(x, 500.0, 0.2, 0.3, shape)
    y = np.random.default_rng(4).poisson(y_true).astype(float)
    m = FitModel(peaks=[kind], bg_order=0, xl=x[0])
    p = m.make_params()
    assert p["p1_shape"].min < p["p1_shape"].value < p["p1_shape"].max
    p["bg0"].value = 10
    p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = 450, 0.15, 0.25
    r = m.fit(p, x, y, np.sqrt(np.maximum(y, 1)))
    assert r.success and r.redchi < 1.5
    assert r.params["p1_shape"].value == pytest.approx(shape, abs=0.1 * max(1, shape))
    assert r.params["p1_hwhm"].value == pytest.approx(0.3, rel=0.05)
    val, _ = m.integrals(r.params)[0]
    xx = np.linspace(-200, 200, 400001)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    num = trapz(func(xx, r.params["p1_height"].value, 0.2, r.params["p1_hwhm"].value,
                            r.params["p1_shape"].value), xx)
    assert val == pytest.approx(num, rel=0.01)
    m2 = FitModel(peaks=[kind, "gauss"], bg_order=0, xl=x[0])
    p2 = m2.make_params()
    p2["p1_shape"].value = shape
    p3 = m2.reorder(p2, [2, 1])
    assert m2.peaks == ["gauss", kind] and p3["p2_shape"].value == shape and "p1_shape" not in p3


def test_fit_warnings(monkeypatch):
    """A good fit has no warnings; a width fixed far below the point spacing and a
    width stopped at its upper limit are reported."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0, 1))
    try:
        w.show_scan_index(0)
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        assert w.fit_warnings() == []
        w.params["p1_hwhm"].set(value=1e-4, vary=False)
        w.do_fit(quiet=True)
        warns = w.fit_warnings()
        assert any("width below half the point spacing" in t for t in warns)
        assert any(line.startswith("! ") for line in w.report_text().splitlines())
        w.params["p1_hwhm"].set(value=0.02, vary=True, max=0.03)  # true width ~0.08
        w.do_fit(quiet=True)
        assert any(t.startswith("at a limit: p1_hwhm") for t in w.fit_warnings())
    finally:
        w.close()


def test_follow_new_scans(monkeypatch, tmp_path):
    """Follow new scans: nothing happens without a change; a new scan file is shown,
    fitted with the current model and added to the batch results."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import QtBackend, make_app

    from pydiffit import core

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)  # keep ~/.pydiffit.json
    _bluesky_file(tmp_path / "scan_000001_master.hdf", "huber_euler_mu", 41, 10.0)
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        w.var_follow_fit.set(True)
        w.var_follow.set(True)
        assert w._follow_timer.isActive()
        w.follow_tick()
        assert len(w.scans) == 1 and w.results_window is None
        _bluesky_file(tmp_path / "scan_000002_master.hdf", "huber_euler_mu", 41, 20.0)
        w.follow_tick()
        assert len(w.scans) == 2 and w.scans.index(w.scan) == 1
        assert [r["scan"] for r in w.results_window.raw_rows] == [w.scan.name]
        # a file that cannot be read yet (being written) is tried again, not dropped
        _bluesky_file(tmp_path / "full.hdf", "huber_euler_mu", 41, 30.0)
        data = (tmp_path / "full.hdf").read_bytes()
        (tmp_path / "full.hdf").unlink()
        (tmp_path / "scan_000003_master.hdf").write_bytes(data[:len(data) // 3])
        w.follow_tick()
        assert len(w.scans) == 2 and w._follow_retry
        (tmp_path / "scan_000003_master.hdf").write_bytes(data)
        w.follow_tick()
        assert len(w.scans) == 3 and w.scans.index(w.scan) == 2 and not w._follow_retry
        # with 'auto estimate' a new scan is estimated before the fit
        calls = []
        orig = w.estimate
        monkeypatch.setattr(w, "estimate", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
        w.var_auto_est.set(True)
        _bluesky_file(tmp_path / "scan_000004_master.hdf", "huber_euler_mu", 41, 40.0)
        w.follow_tick()
        assert len(w.scans) == 4 and calls == [1] and len(w.results_window.raw_rows) == 3
        w.var_follow.set(False)
        assert not w._follow_timer.isActive()
    finally:
        w.close()


def test_send_batch_results_to_main_window(monkeypatch):
    """Batch results (integral vs temperature) sent to the main window become a scan
    with errors; a power law below T_c can be fitted; Reload drops the derived scan."""
    core, w, bw = _qt_batch(monkeypatch, scans=tuple(range(10)))
    try:
        rw = w.results_window
        rw.var_xmode.set("temp")
        rw.send_to_main()
        assert len(w.scans) == 11 and w.scan.name.startswith("batch: ")
        y_col, err_col = w.current_columns()[1], w.current_columns()[3]
        assert err_col == y_col + "_err" and len(w.x) >= 8  # the main peak's track
        assert np.all(np.diff(w.x) > 0)
        w.excluded = []
        w.add_peak("powerbelow", 85.0, 0.0)
        w.params["p1_height"].value, w.params["p1_hwhm"].value = 1e-4, 1.0
        assert w.do_fit(quiet=True) is not None  # T_c beyond the last good point here
        row = next(line for line in w.report_text().splitlines() if line.startswith("1  powerbelow"))
        assert row.split()[5] == "-"  # no FWHM for a power law
        w.reload()
        assert len(w.scans) == 10
    finally:
        w.close()


@pytest.mark.parametrize("below", [True, False])
def test_power_guess_and_fit(below):
    """Order-parameter-like data h*(Tc - T)^(2 beta) (or the mirror image above c):
    the estimate gives start values from which the fit finds c and the exponent
    (data through c, as in a real temperature series)."""
    from pydiffit.estimate import power_guess
    from pydiffit.models import power_below, power_law

    rng = np.random.default_rng(5)
    x = np.concatenate([[12.0], np.linspace(60, 79.5, 45)])
    if not below:
        x = 150 - x  # mirror: c = 71.8 below the data
    tc = 78.2 if below else 150 - 78.2
    func = power_below if below else power_law
    y_true = func(x, 2.2, tc, 0.66)
    e = 0.03 * y_true + 0.05
    y = y_true + rng.normal(0, e)
    g = power_guess(x, y, below=below, err=e)
    assert g is not None and g[1] == pytest.approx(tc, abs=3)
    m = FitModel(peaks=["powerbelow" if below else "power"], bg_order=0, xl=x.min())
    p = m.make_params()
    p["p1_height"].value, p["p1_center"].value, p["p1_hwhm"].value = g
    r = m.fit(p, x, y, e)
    assert r.success and r.redchi < 2
    assert r.params["p1_center"].value == pytest.approx(tc, abs=0.5)
    assert r.params["p1_hwhm"].value == pytest.approx(0.66, abs=0.05)


def test_lunch_reminder(monkeypatch):
    """Once a day, for the first FIT between 12:00 and 12:30."""
    import datetime

    from pydiffit import core

    shown = []
    monkeypatch.setattr(core, "messagebox", type("M", (), {
        "showinfo": staticmethod(lambda title, msg, **k: shown.append(msg))})())
    c = core.Core.__new__(core.Core)
    day = datetime.date(2026, 11, 6)
    at = lambda h, m: datetime.datetime.combine(day, datetime.time(h, m))  # noqa: E731
    c.lunch_reminder(at(11, 59))
    c.lunch_reminder(at(12, 31))
    assert shown == []
    c.lunch_reminder(at(12, 5))
    c.lunch_reminder(at(12, 20))
    assert shown == ["Lunch time!"]
    c.lunch_reminder(at(12, 10) + datetime.timedelta(days=1))
    assert len(shown) == 2


def test_session_save_and_open(monkeypatch, tmp_path):
    """A saved session restores data, scan, settings, model (fixed and constrained
    parameters, range, exclusions, removed points) and the batch results with their
    order; fitting again gives the same chi-squared."""
    from pydiffit.gui_qt import make_app

    core, w, bw = _qt_batch(monkeypatch, os.path.abspath(EXAMPLE), scans=(0, 1, 2, 3))
    out = str(tmp_path / "s.json")
    try:
        w.results_window.sort_by("scan_number", True)
        w.show_scan_index(2)
        w.var_wb.set("4")
        w.load_xy()
        w.estimate(quiet=True, n=2)
        w.params["p2_hwhm"].set(vary=False)
        w.params["p2_center"].set(expr="p1_center + 0.6")
        w.excluded = [(31.5, 31.8)]
        w.removed = {float(w.x[5])}
        w.labels["title"] = "session test"
        w.var_logy.set(True)
        chi2 = w.do_fit(quiet=True).redchi
        order = [r["scan"] for r in w.results_window.raw_rows]
        w.save_session(out)
    finally:
        w.close()
    w2 = make_app()
    try:
        w2.open_session(out)
        assert w2.scan.name == "scan003" and w2.var_wb.get() == "4" and w2.var_logy.get()
        assert not w2.params["p2_hwhm"].vary and w2.params["p2_center"].expr == "p1_center + 0.6"
        assert w2.excluded == [(31.5, 31.8)] and len(w2.removed) == 1
        assert w2.labels["title"] == "session test"
        assert "restored session" in w2.txt.w.toPlainText()
        assert [r["scan"] for r in w2.results_window.raw_rows] == order
        assert w2.results_window.sort_key == "scan_number" and w2.results_window.sort_desc
        assert w2.do_fit(quiet=True).redchi == pytest.approx(chi2, rel=1e-6)
    finally:
        w2.close()


def test_lazy_folder_and_follow(monkeypatch, tmp_path):
    """Opening a folder lists the files at once and reads them from the event loop;
    files that are no scans disappear, a scan file without data stays as 'no data
    yet'.  Follow new scans picks it up once written, and a new file too."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    for k in range(1, 6):
        _bluesky_file(tmp_path / f"scan_{k:06d}_master.hdf", "huber_euler_mu", 31, 10.0 * k)
    _bluesky_file(tmp_path / "scan_000006_master.hdf", "huber_euler_mu", 31, 60.0, with_data=False)
    (tmp_path / "notes.h5").write_text("not an HDF5 file")
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        assert len(w.scans) == 7  # listed at once, read later
        assert w.scans.index(w.scan) == 6 and w.x is None  # newest: no data yet
        for _ in range(200):
            w._qapp.processEvents()
            if not w.pending_count():
                break
        w._qapp.processEvents()
        names = [s.name for s in w.scans]
        assert len(names) == 6 and not any("notes" in n for n in names)
        assert names[-1] == "scan_000006  (no data yet)" and names[0].startswith("scan_000001")
        w.show_scan_index(0)
        w.estimate(quiet=True, n=1)
        w.do_fit(quiet=True)
        w.var_follow_fit.set(True)
        w.var_follow.set(True)
        w.follow_tick()  # nothing changed
        assert w.scans.index(w.scan) == 0
        time.sleep(0.01)
        _bluesky_file(tmp_path / "scan_000006_master.hdf", "huber_euler_mu", 31, 60.0)
        w.follow_tick()  # the file got its data
        assert w.scans.index(w.scan) == 5 and w.x is not None
        assert w.results_window is not None and len(w.results_window.raw_rows) == 1
        _bluesky_file(tmp_path / "scan_000007_master.hdf", "huber_euler_mu", 31, 70.0)
        w.follow_tick()  # a new file
        assert len(w.scans) == 7 and w.scans.index(w.scan) == 6
        assert len(w.results_window.raw_rows) == 2
        w.var_follow.set(False)
    finally:
        w.close()


def test_linux_desktop_entry_and_display_checks(tmp_path):
    """--install-desktop writes a .desktop file and the icon (Linux only); the
    display checks name the usual reasons why Qt does not start."""
    import pydiffit.__main__ as m

    assert m.install_desktop(str(tmp_path), platform="darwin") == 1
    assert m.install_desktop(str(tmp_path), platform="linux") == 0
    entry, icon = m.desktop_paths(str(tmp_path))
    text = open(entry).read()
    assert "Exec=env PYTHONPATH=" in text and "-m pydiffit %f" in text and "Icon=pydiffit" in text
    assert os.path.getsize(icon) > 1000
    assert m.install_desktop(str(tmp_path), platform="linux", uninstall=True) == 0
    assert not os.path.exists(entry) and not os.path.exists(icon)
    none = lambda name: None  # noqa: E731
    assert "No display" in m.linux_display_problems({}, none)[0]
    assert "libxcb-cursor" in m.linux_display_problems({"DISPLAY": ":0"}, none)[0]
    assert m.linux_display_problems({"DISPLAY": ":0"}, lambda n: "libxcb-cursor.so.0") == []
    assert m.linux_display_problems({"QT_QPA_PLATFORM": "offscreen"}, none) == []


def _edge_scan_file(path, x0, x1, n):
    """Bluesky-like scan file of a slit through the beam: falling edge at -0.3,
    rising edge at 0.2 (only those inside x0..x1 are seen)."""
    from scipy.special import erf

    x = np.linspace(x0, x1, n)
    s = 0.02 / 2.3548
    y = 1000 - 950 * 0.5 * (1 + erf((x + 0.3) / (s * np.sqrt(2)))) \
        + 950 * 0.5 * (1 + erf((x - 0.2) / (s * np.sqrt(2))))
    with h5py.File(path, "w") as f:
        f.attrs["default"] = "entry"
        e = f.create_group("entry")
        e.attrs["default"] = "data"
        d = e.create_group("data")
        d.attrs["signal"] = "det"
        d["sy"] = x
        d["det"] = np.random.default_rng(int(1000 * x0) % 7).poisson(y).astype(float)
        md = e.create_group("instrument/bluesky/metadata")
        md["hints"] = "detectors:\n- det\ndimensions:\n- !!python/tuple\n  - - sy\n  - primary\n"
        md["plan_name"] = "scan"
        md["num_points"] = n


def test_batch_estimate_each_scan_counts_edges(monkeypatch, tmp_path):
    """Batch 'estimate before each fit' with type edge counts steps per scan like
    Estimate by hand: two edges in the wide scan, one in the narrow ones (with
    no model and with a one-edge model to start from)."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    monkeypatch.setattr(QtBackend, "showinfo", lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    _edge_scan_file(tmp_path / "scan_000001_master.hdf", -0.6, 0.5, 111)
    _edge_scan_file(tmp_path / "scan_000002_master.hdf", 0.05, 0.35, 61)
    _edge_scan_file(tmp_path / "scan_000003_master.hdf", 0.05, 0.35, 61)
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        w.cb_type.set("edge")
        w.var_nest.set(0)
        monkeypatch.setattr(core, "FormDialog", lambda *a, **k: core._FormResult(
            [w.BATCH_RUN[0], w.BATCH_START[2], "as found in each scan", "5, 5", "", "", w.BATCH_MODEL[0]]))
        for prepare in ("none", "one edge"):
            w.show_scan_index(0)
            w.clear_model(data_too=False)
            if prepare == "one edge":
                w.var_nest.set(1)
                w.estimate(quiet=True)
                w.var_nest.set(0)
            w.lst.selection_clear(0, core.END)
            for i in range(3):
                w.lst.selection_set(i)
            w.batch_fit()
            rows = w.results_window.raw_rows
            assert [len(r["peaks"].split()) for r in rows] == [2, 1, 1], prepare
            assert all(r["ok"] for r in rows)
            w.results_window.close_window()
            w.results_window = None
    finally:
        w.close()


def test_edge_guesses_split_one_step_into_narrow_and_broad():
    """One step made of a narrow and a broad component (a beam with tails): with
    nedges=2 the single edge is split via the derivative into both components;
    a single clean edge gives the fallback (same center, w/2 and 2w)."""
    from scipy.special import erf
    from pydiffit.estimate import edge_guesses

    def edge(x, h, c, w):
        return 0.5 * h * (1 + erf(np.sqrt(np.log(2)) * (x - c) / w))

    x = np.linspace(-0.1, 0.1, 81)
    y = 0.1 + edge(x, 0.6, 0.004, 0.005) + edge(x, 0.8, -0.003, 0.015)
    lo, g = edge_guesses(x, y, 2)
    assert len(g) == 2
    (h1, c1, w1), (h2, c2, w2) = g
    assert h1 == pytest.approx(0.6, rel=0.1) and h2 == pytest.approx(0.8, rel=0.1)
    assert c1 == pytest.approx(0.004, abs=0.002) and c2 == pytest.approx(-0.003, abs=0.002)
    assert w1 == pytest.approx(0.005, rel=0.2) and w2 == pytest.approx(0.015, rel=0.2)
    lo, g = edge_guesses(x, edge(x, 1.0, 0.0, 0.01), 2)
    assert [round(q[0], 6) for q in g] == [0.5, 0.5] and g[0][1] == g[1][1] == 0.0


def test_average_scans():
    x = np.linspace(0, 10, 11)
    a = (x, 2 * x, np.ones(11))
    b = (x + 0.5, 2 * (x + 0.5), np.ones(11))  # shifted grid: interpolated
    nx, ny, ne = average_scans([a, b, a])
    assert nx[0] == 1 and nx[-1] == 10  # overlapping range only
    assert np.allclose(ny, 2 * nx)
    assert np.allclose(ne, np.sqrt(2.5) / 3)  # midpoints of b: e = sqrt(0.5)


def test_batch_average_groups(monkeypatch):
    """Batch fit of groups of averaged scans: one row per group, labelled apart
    from single scans; showing the row brings the average back."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0, 1, 2, 3), groups="2")
    try:
        rows = bw.raw_rows
        assert len(rows) == 2
        assert rows[0]["scan"].startswith("avg ") and len(rows[0]["_avg_scans"]) == 2
        assert rows[1]["_avg_scans"] == [w.scans[2].name, w.scans[3].name]
        assert all(r["ok"] for r in rows)
        bw.show_row(1)
        assert w.avg_indices() == [2, 3]
    finally:
        w.close()


def test_plot_style_compare_and_fit(monkeypatch, tmp_path):
    """Style above the plot: Compare draws every scan as connected points, the
    others in colours of their own and named; a tick changed reads 'Custom';
    Fit is the look of before; kept in the settings and in sessions."""
    from matplotlib.collections import LineCollection
    from pydiffit import core

    w = _qt_app(monkeypatch, scans=(0, 1, 2, 3))
    try:
        assert w.cb_plot_style.get() == "Fit" and w.plot_ticks() == (False, True, False, False)
        w.lst.selection_clear(0, core.END)
        for i in (0, 1, 2, 3):
            w.lst.selection_set(i)
        w.select_scan()
        assert len(w._overlay) == 3

        def others():
            return [ln for ln in w.ax.get_lines() if ln.get_zorder() == 1]

        # Fit: faint lines, one legend entry, error bars, no line through the data
        assert all(ln.get_marker() in ("None", None, "") for ln in others())
        labels = w.ax.get_legend_handles_labels()[1]
        assert "3 other selected" in labels
        assert any(isinstance(c, LineCollection) for c in w.ax.collections)  # error bars

        w.plot_style_chosen("Compare")
        assert w.plot_ticks() == (True, False, True, True)
        lines = others()
        assert len(lines) == 3 and all(ln.get_marker() == "o" for ln in lines)
        assert all(ln.get_markerfacecolor() == "none" for ln in lines)   # open circles
        assert all(ln.get_linestyle() == "-" for ln in lines)
        assert len({ln.get_color() for ln in lines}) == 3
        assert "tab:blue" not in {ln.get_color() for ln in lines}
        labels = w.ax.get_legend_handles_labels()[1]
        assert labels[:3] == [w.scans[i].name.split()[0] for i in (1, 2, 3)]
        assert w.scan.name.split()[0] in labels                # the shown one too
        data = [ln for ln in w.ax.get_lines() if ln.get_color() == "tab:blue"]
        assert data and data[0].get_linestyle() == "-"         # connected
        assert not any(isinstance(c, LineCollection) for c in w.ax.collections)
        assert w.settings["plot_style"] == {"style": "Compare", "ticks": [True, False, True, True]}

        w.var_errbars.set(True)                                # one tick: Custom
        assert w.cb_plot_style.get() == "Custom"
        assert any(isinstance(c, LineCollection) for c in w.ax.collections)
        w.save_session(str(tmp_path / "s.json"))

        w.plot_style_chosen("Fit")
        assert w.plot_ticks() == (False, True, False, False)
        assert "3 other selected" in w.ax.get_legend_handles_labels()[1]
        w.open_session(str(tmp_path / "s.json"))
        assert w.cb_plot_style.get() == "Custom" and w.plot_ticks() == (True, True, True, True)
    finally:
        w.close()


def test_average_marked_keeps_marking_and_switches_off(monkeypatch):
    """Average marked keeps the marked scans; picking another scan by hand shows
    that scan and switches the average off."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0, 1))
    try:
        w.lst.selection_clear(0, core.END)
        for i in (0, 1, 2):
            w.lst.selection_set(i)
        w.average_marked()
        assert w.lst.curselection() == (0, 1, 2)
        assert w.avg_indices() == [0, 1, 2]
        assert w.ax.get_title().startswith("average of 3 scans")
        assert w.btn_avg.text() == "Average ON (3)"
        from PySide6.QtCore import QItemSelectionModel
        # a plain click: replaces the selection and sends the signal
        w.lst.w.setCurrentRow(3, QItemSelectionModel.ClearAndSelect)
        assert w.avg_indices() == []
        assert w.scan is w.scans[3]
        assert w.ax.get_title() == w.scans[3].name and w.btn_avg.text() == "Average marked"
        w.lst.selection_clear(0, core.END)
        for i in (0, 1):
            w.lst.selection_set(i)
        w.average_marked()
        w.step_scan(1)
        assert w.avg_indices() == [] and w.scan is w.scans[1]
    finally:
        w.close()


def test_batch_single_scan_and_range_groups(monkeypatch):
    """Batch run with one scan marked: that scan is fitted; with average groups
    given as ranges the marking does not matter."""
    core, w, bw = _qt_batch(monkeypatch, scans=(1,))
    try:
        assert len(bw.raw_rows) == 1 and bw.raw_rows[0]["scan"] == w.scans[1].name
        n = [core.scan_number(w.scans[i], i) for i in range(4)]
        monkeypatch.setattr(core, "FormDialog", lambda *a, **k: core._FormResult(
            [w.BATCH_RUN[0], w.BATCH_START[1], "as found in each scan", "5, 5", "",
             f"{n[0]},{n[3]},1", w.BATCH_MODEL[0]]))
        w.batch_fit()
        rows = w._windows[-1].raw_rows
        avg = [r for r in rows if r.get("_avg_scans")]
        assert len(avg) == 1 and len(avg[0]["_avg_scans"]) == 4
    finally:
        w.close()


def test_batch_scans_field(monkeypatch):
    """Scans given in the batch dialog replace the marking in the list."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0,))
    try:
        n = [core.scan_number(w.scans[i], i) for i in range(4)]
        monkeypatch.setattr(core, "FormDialog", lambda *a, **k: core._FormResult(
            [w.BATCH_RUN[0], w.BATCH_START[1], "as found in each scan", "5, 5",
             f"{n[1]},{n[3]},2", "", w.BATCH_MODEL[0]]))
        w.batch_fit()
        names = {r["scan"] for r in w._windows[-1].raw_rows}
        assert {w.scans[1].name, w.scans[3].name} <= names and w.scans[2].name not in names
    finally:
        w.close()


def test_format_ranges_roundtrip():
    from pydiffit.core import format_ranges, parse_ranges
    nums = [3, 5, 7, 8, 20, 30, 40, 41]
    txt = format_ranges(nums)
    assert [m for r, _ in parse_ranges(txt) for m in r] == nums


def test_show_marked_scans_toggle(monkeypatch):
    """'show marked scans' off hides the marked scans behind the average only."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0,))
    try:
        w.lst.selection_clear(0, core.END)
        for i in (0, 1, 2):
            w.lst.selection_set(i)
        w.average_marked()
        y = w.y.copy()
        n_on = len(w.ax.lines)
        w.var_show_marked.set(False)
        assert len(w.ax.lines) == n_on - 2
        assert np.array_equal(w.y, y) and w.avg_indices() == [0, 1, 2]
        w.var_show_marked.set(True)
        assert len(w.ax.lines) == n_on
    finally:
        w.close()


def test_select_field_history(monkeypatch):
    """Selections that found scans go to the top of the select field's drop-down."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0,))
    try:
        w.settings["select_history"] = []
        n = [core.scan_number(w.scans[i], i) for i in range(4)]
        for text in (f"{n[0]},{n[1]},1", f"{n[2]},{n[3]},1", f"{n[0]},{n[1]},1"):
            w.var_rsel.set(text)
            w.select_range()
        assert w.settings["select_history"] == [f"{n[0]},{n[1]},1", f"{n[2]},{n[3]},1"]
        assert w.cb_rsel.count() == 2 and w.var_rsel.get() == f"{n[0]},{n[1]},1"
        w.cb_rsel.setCurrentIndex(1)
        w.cb_rsel.activated.emit(1)
        assert w.lst.curselection() == (2, 3)
    finally:
        w.close()


def test_fit_range_beyond_data_widens_view(monkeypatch):
    """A fit range past the data widens the x view; Full restores the default."""
    core, w, bw = _qt_batch(monkeypatch, scans=(0,))
    try:
        w.full_range()
        lo0, hi0 = w.ax.get_xlim()
        span = w.x.max() - w.x.min()
        w.var_xmin.set(f"{w.x.min():.12g}")
        w.var_xmax.set(f"{w.x.max() + span:.12g}")
        w.user_range()
        assert w.ax.get_xlim()[1] >= w.x.max() + span
        w.full_range()
        assert np.allclose(w.ax.get_xlim(), (lo0, hi0))
    finally:
        w.close()


def test_combine_with_scan_of_other_columns():
    """Combining with a scan sent from the batch results for another peak uses that
    scan's own quantity (p2_integral) when it has no p1_integral."""
    from pydiffit import core
    from pydiffit.readers import Scan
    x = np.arange(5.0)
    other = Scan("b", {"T": x, "p2_integral": 2 * x, "p2_integral_err": x},
                 default_x="T", default_y="p2_integral")
    assert core.Core.other_columns(other, "T", "p1_integral", None, "p1_integral_err") \
        == ("T", "p2_integral", None, "p2_integral_err")
    assert core.Core.other_columns(other, "T", "p2_integral", "mon", None) \
        == ("T", "p2_integral", None, None)


# ---------------------------------------------------------------- MCP server tools
EXAMPLE_H5 = os.path.join(os.path.dirname(__file__), "..", "examples", "temperature_series.h5")


def test_mcp_tools():
    from pydiffit import mcp_server as ms

    scans = ms.list_scans(EXAMPLE_H5)
    assert len(scans) == 10 and scans[0]["number"] == 1
    assert "data/temperature" in scans[0]["temperatures"]
    d = ms.get_scan_data(EXAMPLE_H5, 1)
    assert len(d["x"]) == len(d["y"]) == len(d["err"]) > 10
    r = ms.fit_peaks(EXAMPLE_H5, 1, npeaks=1)
    assert r["ok"] and len(r["peaks"]) == 1 and r["peaks"][0]["center_err"] is not None
    b = ms.batch_fit(EXAMPLE_H5, scans=[1, 2, 3], npeaks=1)
    assert len(b["rows"]) == 3 and all("p1_center" in row for row in b["rows"])
    c = ms.combine_scans(EXAMPLE_H5, 1, 2, "subtract")
    assert len(c["x"]) == len(d["x"])


def test_ask_gui_tools(monkeypatch, tmp_path):
    """The Ask panel's tools drive the GUI without dialogs: open, fit, batch fit,
    results sent to the main window and fitted with a user function; errors and
    dialog messages come back as exceptions."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import QtBackend, make_app

    from pydiffit import core
    from pydiffit.agent import GuiTools

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    w = make_app()
    try:
        t = GuiTools(w)
        assert t.open_path(EXAMPLE_H5)["scans"] == 10
        rec = t.recent_files("temperature_series")
        assert rec[0]["path"] == os.path.abspath(EXAMPLE_H5) and rec[0]["exists"]
        assert t.recent_files("no-such-name-xyz") == []
        assert t.list_scans(1, 2)[1]["temperatures"]["data/temperature"] == 20.0
        t.show_scan(1)
        t.set_fit_range(28, 30.7)
        t.estimate(npeaks=1, peak_type="gauss")
        assert t.fit()["success"]
        rows = t.batch_fit("1,10", npeaks=1)["rows"]
        assert len(rows) == 10 and all(r["ok"] for r in rows)
        assert "<data/temperature>" in t.results_table()["x_choices"]
        t.results_to_main("temperature", ["p1_center"])
        t.set_user_function("h + w*(x-c)")
        t.set_fit_range()
        t.estimate(npeaks=1, peak_type="uf", bg_order=0)
        t.set_parameter("p1_height", value=0, vary=False)
        t.set_parameter("p1_center", value=0, vary=False)
        assert t.fit()["success"]
        assert w.params["p1_hwhm"].value == pytest.approx(0.002, rel=0.05)  # 0.002 deg/K
        # files, averaging, exclusions, summation
        from pydiffit import common
        from pydiffit.agent import AgentBackend

        monkeypatch.setattr(common._Backend, "impl", AgentBackend(common._Backend.impl))
        t.save_file("session", str(tmp_path / "s.json"))
        with pytest.raises(FileExistsError):
            t.save_file("session", str(tmp_path / "s.json"))
        t.save_file("parameters", str(tmp_path / "p.json"))
        t.save_file("data_fit", str(tmp_path / "d.dat"))
        t.save_file("report", str(tmp_path / "r.txt"))
        t.save_file("report", str(tmp_path / "r.txt"))
        for kind, name in (("batch_results", "b.json"), ("batch_table", "b.csv"),
                           ("batch_plot", "b.png")):
            t.save_file(kind, str(tmp_path / name))
        assert t.load_file("batch_results", str(tmp_path / "b.json"))["rows"] >= 10
        assert t.load_file("parameters", str(tmp_path / "p.json"))["peaks"] == ["uf"]
        t.open_path(EXAMPLE_H5)
        assert t.average_scans("1,3")["averaged"] == ["scan001", "scan002", "scan003"]
        assert t.average_scans()["averaged"] == []
        t.show_scan(1)
        assert t.exclude_region(30.5, 30.7)["excluded"] == [[30.5, 30.7]]
        t.clear_exclusions()
        t.set_fit_range(29.5, 30.5)
        assert t.summation(5, 5)["su_integral"] > 0
        rows = t.summation(5, 5, scans="1,10")["rows"]
        assert len(rows) == 10 and rows[0]["su_integral"] > rows[-1]["su_integral"]
        # model editing, data transforms, corrections, results window, plot
        t.clear_model()
        t.set_fit_range(29.5, 31.5)
        t.estimate(npeaks=2, peak_type="gauss")
        t.add_peak("lorentz", 30.0, center_of=1)
        assert t.status()["peaks"] == ["gauss", "gauss", "lorentz"]
        assert t.status()["params"]["p3_center"]["expr"] == "p1_center"
        t.cancel_constraints()
        assert t.status()["params"]["p3_center"]["expr"] is None
        t.reorder_peaks([3, 1, 2])
        assert t.status()["peaks"] == ["lorentz", "gauss", "gauss"]
        assert t.remove_peak(1)["peaks"] == ["gauss", "gauss"]
        n = int(w.mask().sum())
        t.remove_points([30.0, 30.1])
        assert int(w.mask().sum()) == n - 2
        t.clear_exclusions()
        assert t.transform_data(y_expr="y*10")["y_expr"] == "y*10"
        t.transform_data(y_expr="y", combine_scan=10, operation="subtract")
        t.transform_data(combine_scan=0)
        # absorption from fluorescence (Brückel 2001, App. A) and correction of scans
        n_scans = len(w.scans)
        t.transform_data(y_expr="x")  # smooth, rising "fluorescence", below C2
        r = t.absorption_from_fluorescence(float(w.x[2]), float(w.x[-3]), mu1=1.0, mu2=3.0,
                                           mu_f=1.5)
        t.transform_data(y_expr="y")
        assert r["mu1"] == 1.0 and len(w.scans) == n_scans + 1
        name = w.scans[-1].name
        assert name.startswith("mu(E) from")
        t.show_scan(2)
        y0 = w.y.copy()
        assert t.transform_data(absorption_scan=name, bragg_sin_ratio=1.0)["absorption"] == name
        mu = np.interp(w.x, w.ops["abs"]["E"], w.ops["abs"]["mu"])
        assert np.allclose(w.y, y0 * mu * 2, equal_nan=True)
        assert t.transform_data(absorption_scan="")["absorption"] is None
        assert np.allclose(w.y, y0)
        t.open_path(EXAMPLE_H5)  # the mu(E) scan stays when data are opened again
        assert w.scans[-1].name == name and sum(s.name == name for s in w.scans) == 1
        t.show_scan(len(w.scans))  # mu(E) written with Write data + fit, read back
        t.save_file("data_fit", str(tmp_path / "mu.dat"))
        t.show_scan(2)
        t.transform_data(absorption_scan=str(tmp_path / "mu.dat"), bragg_sin_ratio=1.0)
        assert np.allclose(w.y, y0 * mu * 2, equal_nan=True)
        t.transform_data(absorption_scan="")
        assert t.set_corrections(bose_temperature=10)["active"]
        assert not t.set_corrections(bose_temperature=0)["active"]
        t.results_edit("clear")
        t.summation(5, 5, scans="1,4")
        t.results_edit("sort", key="scan_number", descending=True)
        assert t.results_edit("remove", scan="4")["scans"][0] == "scan003"
        t.results_edit("show", scan="2")
        assert t.results_edit("clear")["rows"] == 0
        assert t.plot_options(log_y=True, title="T series")["log_y"]
        t.plot_options(log_y=False, autoscale=True)
        t.save_file("plot", str(tmp_path / "main.png"))
        with pytest.raises(ValueError):
            t.select_scans("abc")
        with pytest.raises(ValueError):
            t.set_columns(x="nonexistent")
    finally:
        w.close()


def test_terminal_bridge(monkeypatch, tmp_path):
    """Claude in a terminal: a tool call through the bridge (mcp_server --gui) runs
    in the open window, found through the address file; errors come back."""
    pytest.importorskip("PySide6")
    pytest.importorskip("mcp")
    import asyncio
    import json
    import threading

    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit.gui_qt import make_app

    from pydiffit import agent, core

    monkeypatch.setattr(core, "save_settings", lambda s: None)
    file = str(tmp_path / "gui.json")
    with pytest.raises(RuntimeError, match="not running"):
        agent._gui_url(file)
    w = make_app()
    try:
        server = agent.GuiServer(w)
        url = server.publish(file)
        assert json.load(open(file))["url"] == url
        assert os.stat(file).st_mode & 0o077 == 0

        def call(name, args):
            out = {}

            def run():
                try:
                    out["ok"] = asyncio.run(agent._forward(file, name, args))
                except Exception as exc:
                    out["err"] = exc

            th = threading.Thread(target=run)
            th.start()
            while th.is_alive():  # the call is carried out on this (GUI) thread
                w._qapp.processEvents()
                th.join(0.01)
            return out

        out = call("open_path", {"path": EXAMPLE_H5})
        assert json.loads(out["ok"])["result"]["scans"] == 10 and len(w.scans) == 10
        assert "no-such-file" in str(call("open_path", {"path": "/no-such-file"})["err"])
        agent.unpublish(file, url)
        assert not os.path.exists(file)
    finally:
        w.close()


# ====== detector images (ROI sums from the area-detector file)
def _eiger_file(path, n, ny=40, nx=50, beam=None, rois=None):
    """A detector file like the one areaDetector writes beside a master.

    Uncompressed on purpose: the real files are bitshuffle/LZ4 and need
    hdf5plugin, which the tests must not depend on.  The stack counts up so
    every ROI sum is known in closed form, and frame 0 carries a masked pixel
    (negative, as the detector writes them) that must not reach the sum.
    """
    stack = np.arange(n * ny * nx, dtype=np.int32).reshape(n, ny, nx)
    stack[0, 0, 0] = -1
    with h5py.File(path, "w") as f:
        e = f.create_group("entry")
        e.attrs["NX_class"] = "NXentry"
        d = e.create_group("data")
        d["data"] = stack
        if beam:
            nd = e.create_group("instrument/NDAttributes")
            nd["BeamCenterX"] = np.full(n, float(beam[0]))
            nd["BeamCenterY"] = np.full(n, float(beam[1]))
        for name, (x, y, w, h) in (rois or {}).items():
            ds = d.require_group("rois").create_dataset(name, data=np.zeros(1))
            ds.attrs.update(x=float(x), y=float(y), w=float(w), h=float(h))
    return stack


def _master_with_images(tmp_path, n=5, recorded="eiger/scan_000001.h5", link=False, **kw):
    """A Bluesky master plus the detector file it names; returns both paths."""
    master = tmp_path / "scan_000001_master.hdf"
    _bluesky_file(master, "huber_euler_mu", n, 10.0)
    images = tmp_path / "eiger" / "scan_000001.h5"
    images.parent.mkdir(exist_ok=True)
    stack = _eiger_file(images, n, **kw)
    with h5py.File(master, "r+") as f:
        if recorded is not None:
            f["entry/instrument/bluesky/metadata/detectors_file_relative_path"] = \
                f"eiger: {recorded}\n"
        if link:
            f["entry/externals/eiger"] = h5py.ExternalLink("eiger/scan_000001.h5",
                                                           "/entry/instrument")
    return str(master), str(images), stack


def test_image_path_from_recorded_relative_path(tmp_path):
    from pydiffit.images import image_path_for_scan

    master, images, _ = _master_with_images(tmp_path)
    assert os.path.samefile(image_path_for_scan(master), images)


def test_image_path_from_external_link(tmp_path):
    from pydiffit.images import image_path_for_scan

    master, images, _ = _master_with_images(tmp_path, recorded=None, link=True)
    assert os.path.samefile(image_path_for_scan(master), images)


def test_image_path_absolute_recorded_path_stays_beside_the_master(tmp_path):
    """A copied dataset must open its own frames, not the beamline's.

    An absolute path is reduced to its basename, so the file is looked for
    beside the master; joining it unchanged would quietly reopen the original
    while that mount is still visible.
    """
    from pydiffit.images import image_path_for_scan

    master, images, _ = _master_with_images(tmp_path,
                                            recorded="/beamline/gone/frames_xyz.h5")
    beside = os.path.join(tmp_path, "frames_xyz.h5")
    os.replace(images, beside)  # a name the <stem>.h5 convention cannot guess
    assert os.path.samefile(image_path_for_scan(master), beside)


def test_image_path_none_when_the_scan_wrote_no_frames(tmp_path):
    """'{}' is what a scan without an area detector records."""
    from pydiffit.images import image_path_for_scan

    master = tmp_path / "scan_000007_master.hdf"
    _bluesky_file(master, "huber_euler_mu", 5, 10.0)
    with h5py.File(master, "r+") as f:
        f["entry/instrument/bluesky/metadata/detectors_file_relative_path"] = "{}\n"
    assert image_path_for_scan(str(master)) is None


def test_default_roi_is_the_beam_centre(tmp_path):
    from pydiffit.images import DEFAULT_ROI_WIDTH, ImageStack

    _, images, _ = _master_with_images(tmp_path, beam=(30, 12))
    stack = ImageStack(images)
    assert stack.beam_center == (30.0, 12.0)
    assert stack.default_roi() == (30.0, 12.0, DEFAULT_ROI_WIDTH, DEFAULT_ROI_WIDTH)
    stack.close()


def test_default_roi_falls_back_to_the_frame_centre(tmp_path):
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path)  # no beam centre written
    stack = ImageStack(images)
    assert stack.beam_center is None
    assert stack.default_roi()[:2] == (25.0, 20.0)  # nx / 2, ny / 2
    stack.close()


def test_stored_roi_wins_and_becomes_centre_and_width(tmp_path):
    """areaDetector stores a corner and a size; pydiffit shows a centre."""
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path, beam=(30, 12),
                                       rois={"roi1": (10, 4, 6, 8)})
    stack = ImageStack(images)
    assert stack.default_roi() == (13.0, 8.0, 6.0, 8.0)
    stack.close()


def test_roi_sums_match_the_frames(tmp_path):
    from pydiffit.images import ImageStack

    _, images, stack_data = _master_with_images(tmp_path, n=4)
    stack = ImageStack(images)
    cx, cy, w, h = 10.0, 8.0, 6.0, 4.0
    got = stack.roi_sums(cx, cy, w, h)
    want = np.maximum(stack_data, 0)[:, 6:10, 7:13].sum(axis=(1, 2))
    assert np.array_equal(got, want)
    stack.close()


def test_roi_sums_clip_at_the_frame_edge_and_off_the_detector(tmp_path):
    from pydiffit.images import ImageStack

    _, images, stack_data = _master_with_images(tmp_path, n=3)
    stack = ImageStack(images)
    # half the rectangle hangs off the top left corner
    assert np.array_equal(stack.roi_sums(2, 2, 8, 8),
                          np.maximum(stack_data, 0)[:, 0:6, 0:6].sum(axis=(1, 2)))
    # a sum over nothing is zero, not an error
    assert np.array_equal(stack.roi_sums(-50, -50, 4, 4), np.zeros(3))
    assert stack.bbox(-50, -50, 4, 4) == (0, 0, 0, 0)
    stack.close()


def test_roi_sums_are_the_same_after_the_roi_moves_out_of_the_cached_crop(tmp_path):
    """The crop is an optimisation; moving outside it must re-read, not mislead."""
    from pydiffit import images as im

    _, path, stack_data = _master_with_images(tmp_path, n=3, ny=400, nx=400)
    stack = im.ImageStack(path)
    stack.roi_sums(20, 20, 6, 6)                      # caches a crop near the corner
    got = stack.roi_sums(380, 380, 6, 6)              # far outside it
    want = np.maximum(stack_data, 0)[:, 377:383, 377:383].sum(axis=(1, 2))
    assert np.array_equal(got, want)
    stack.close()


def test_frame_clips_negative_pixels(tmp_path):
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path, n=2)
    stack = ImageStack(images)
    assert stack.frame(0).min() == 0.0  # the masked pixel was -1
    stack.close()


def test_register_filters_accepts_a_plugin_path(tmp_path, monkeypatch):
    """hdf5plugin is one way to have the filters; HDF5_PLUGIN_PATH is the other."""
    from pydiffit import images as im

    monkeypatch.setitem(sys.modules, "hdf5plugin", None)  # import raises ImportError
    monkeypatch.setenv("HDF5_PLUGIN_PATH", str(tmp_path))
    assert im.register_filters() is True  # the directory exists, so this is enough
    monkeypatch.setenv("HDF5_PLUGIN_PATH", str(tmp_path / "nope"))
    assert im.register_filters() is False


def test_uncompressed_frames_read_without_the_filters(tmp_path, monkeypatch):
    """Only a compressed file needs hdf5plugin; refusing without it would lock
    users out of files that read perfectly well."""
    from pydiffit import images as im

    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    monkeypatch.setenv("HDF5_PLUGIN_PATH", "")
    assert im.register_filters() is False
    _, images, stack_data = _master_with_images(tmp_path, n=3)
    stack = im.ImageStack(images)
    assert np.array_equal(stack.roi_sums(10, 8, 6, 4),
                          np.maximum(stack_data, 0)[:, 6:10, 7:13].sum(axis=(1, 2)))
    stack.close()


def test_a_read_failure_without_the_filters_names_hdf5plugin(tmp_path, monkeypatch):
    """h5py's own OSError names a plugin directory and nothing else."""
    from pydiffit import images as im

    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    monkeypatch.setenv("HDF5_PLUGIN_PATH", "")
    assert "hdf5plugin" in im._read_error(OSError("can't open directory: /gone"))
    monkeypatch.setenv("HDF5_PLUGIN_PATH", str(tmp_path))  # filters are there
    assert "hdf5plugin" not in im._read_error(OSError("something else"))


def test_add_roi_column_shows_it_with_its_errors(monkeypatch, tmp_path):
    from pydiffit import core

    master, _, _ = _master_with_images(tmp_path, n=21)
    w = _qt_app(monkeypatch, os.path.dirname(master), scans=(0,))
    try:
        scan = w.scan
        sums = np.arange(21, dtype=float) * 100 + 400
        name = w.add_roi_column(scan, sums, base="eiger_roi", key=1)  # as the window passes it
        assert name == "eiger_roi1_a"           # a copy of ROI 1, never eiger_roi2
        assert w.cb["y"].get() == name and w.cb["err"].get() == name + "_err"
        assert np.allclose(scan.columns[name + "_err"], np.sqrt(sums))
        # a second ROI gets its own column rather than overwriting the first
        assert w.add_roi_column(scan, sums * 2, base="eiger_roi", key=2) == "eiger_roi1_b"
        # the same ROI again: the column it already has, shown, and nothing new
        w.cb["y"].set("eiger_roi1_b")
        assert w.add_roi_column(scan, sums, base="eiger_roi", key=1) == "eiger_roi1_a"
        assert w.cb["y"].get() == "eiger_roi1_a" and "eiger_roi1_c" not in scan.columns
    finally:
        w.close()
    assert core  # imported for the monkeypatched save_settings


def test_add_roi_column_refuses_a_length_that_is_not_the_scan_s(monkeypatch, tmp_path):
    """Frames and points are 1:1 in every scan seen; where they are not, say so."""
    from pydiffit.gui_qt import QtBackend

    master, _, _ = _master_with_images(tmp_path, n=21)
    w = _qt_app(monkeypatch, os.path.dirname(master), scans=(0,))
    said = []  # after _qt_app, which makes every dialog fail the test
    monkeypatch.setattr(QtBackend, "showerror", lambda self, t, m, **k: said.append(m))
    try:
        assert w.add_roi_column(w.scan, np.zeros(5)) is None
        assert "5 frames" in said[0] and "21 points" in said[0]
        assert "eiger_roi" not in w.scan.columns
    finally:
        w.close()


def test_open_images_says_so_when_there_are_no_frames(monkeypatch, tmp_path):
    from pydiffit.gui_qt import QtBackend

    master = tmp_path / "scan_000001_master.hdf"
    _bluesky_file(master, "huber_euler_mu", 11, 10.0)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    said = []  # after _qt_app, which makes every dialog fail the test
    monkeypatch.setattr(QtBackend, "showinfo", lambda self, t, m, **k: said.append(m))
    try:
        w.open_images()
        assert "No PAD file" in said[0]
        assert w.image_window is None
    finally:
        w.close()


def test_closing_the_image_window_while_it_reads_does_not_crash(monkeypatch, tmp_path):
    """Close during the read: the file must not be shut under the reading loop.

    The progress callback runs processEvents so the window stays alive, which
    also lets the Close click in.
    """
    pytest.importorskip("pyqtgraph")
    master, _, _ = _master_with_images(tmp_path, n=6)
    w = _qt_app(monkeypatch, os.path.dirname(master), scans=(0,))
    try:
        w.open_images()
        win = w.image_window
        assert win is not None
        read = win.stack.roi_sums_many  # what compute reads through, ROIs 2-4 or not
        monkeypatch.setattr(win.stack, "roi_sums_many",
                            lambda *a, **k: (win.close(), read(*a, **k))[1])
        win.add_column()
        w._qapp.processEvents()
        assert w.image_window is None          # it closed, once the read was done
        assert not [c for c in w.scan.columns if "roi" in c]  # and added nothing on the way out
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_image_window_roi_boxes_and_rectangle_stay_in_step(monkeypatch, tmp_path):
    """Typing a centre moves the rectangle and dragging it fills the boxes."""
    pytest.importorskip("pyqtgraph")
    master, _, _ = _master_with_images(tmp_path, n=4, beam=(30, 12))
    w = _qt_app(monkeypatch, os.path.dirname(master), scans=(0,))
    try:
        w.open_images()
        win = w.image_window
        assert win.roi_values() == (30, 12, 20, 20)  # beam centre, default width

        win.sp["cx"].setValue(18)                    # typed in
        assert win.roi.pos().x() == pytest.approx(8.0)   # 18 - 20/2

        win.roi.setPos([4.0, 6.0])                   # dragged
        win.boxes_from_roi()
        assert win.roi_values() == (14, 16, 20, 20)

        sums = win.compute()                         # the sums follow the ROI
        assert np.array_equal(sums, win.stack.roi_sums(14, 16, 20, 20))
    finally:
        w.image_window.close()
        w.close()


def test_bbox_is_exactly_the_requested_width(tmp_path):
    """Rounding the edges outwards would widen every odd width by a pixel."""
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path, n=2, ny=40, nx=50)
    stack = ImageStack(images)
    for w in (1, 2, 3, 4, 7, 20, 21):
        x0, x1, y0, y1 = stack.bbox(25, 20, w, w)
        assert (x1 - x0, y1 - y0) == (w, w), w
    # widths 1 and 2 must not land on the same box
    assert stack.bbox(25, 20, 1, 1) != stack.bbox(25, 20, 2, 2)
    stack.close()


def test_a_single_image_file_is_read_as_one_frame(tmp_path):
    """A 2-D entry/data/data is one frame of a stack; h5py cannot np.newaxis it."""
    from pydiffit.images import ImageStack

    img = np.arange(40 * 50, dtype=np.int32).reshape(40, 50)
    img[0, 0] = -5  # a masked pixel, to be clipped like any other
    path = tmp_path / "single.h5"
    with h5py.File(path, "w") as f:
        f.create_group("entry/data")["data"] = img
    stack = ImageStack(str(path))
    assert stack.n_frames == 1 and (stack.ny, stack.nx) == (40, 50)
    assert stack.frame(0).min() == 0.0
    assert stack.roi_sums(10, 8, 6, 4) == pytest.approx(
        [np.maximum(img, 0)[6:10, 7:13].sum()])
    stack.close()


def test_a_bad_detector_file_leaves_no_open_handle(tmp_path):
    """Every retry would otherwise open and abandon another HDF5 handle."""
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path, n=3)
    stack = ImageStack(images)
    with h5py.File(images, "r+") as f:   # the dataset disappears under it
        del f["entry/data/data"]
    for _ in range(3):
        with pytest.raises(Exception):
            stack.frame(0)
    assert stack._file is None           # nothing was left open
    stack.close()


def test_the_drawn_roi_is_the_roi_that_is_summed(monkeypatch, tmp_path):
    """Centre +/- width/2 is not where the pixels are: it is half a pixel out at
    an odd width, and anywhere at all once the ROI is dragged off the detector."""
    pytest.importorskip("pyqtgraph")
    master, _, _ = _master_with_images(tmp_path, n=3, ny=40, nx=50, beam=(25, 20))
    w = _qt_app(monkeypatch, os.path.dirname(master), scans=(0,))
    try:
        win = w.open_images() or w.image_window

        def drawn_matches_summed():
            x0, x1, y0, y1 = win.stack.bbox(*win.roi_values())
            p, s = win.roi.pos(), win.roi.size()
            return (p.x(), p.y(), s.x(), s.y()) == (x0, y0, x1 - x0, y1 - y0)

        for cx, cy, side in ((25, 20, 20), (12.5, 8.5, 5), (25, 20, 3)):
            win.set_roi(cx, cy, side, side)
            assert drawn_matches_summed(), (cx, cy, side)

        win.roi.setPos([-400, -400])      # dragged clean off the detector
        win.boxes_from_roi()
        assert drawn_matches_summed()
        assert win.roi.pos().x() >= 0 and win.roi.pos().y() >= 0
    finally:
        w.image_window.close()
        w.close()


# ====== detector ROI, iteration 2: blue rows, 'use ROI', batch over the ROI
def _roi_folder(tmp_path, frames=(1, 2, 4), plain=(3,), n=21):
    """A scan folder where some scans have detector frames and some do not.

    Mirrors the real layout: scan_NNNNNN_master.hdf, with eiger/scan_NNNNNN.h5
    beside it for the scans that recorded frames.
    """
    (tmp_path / "eiger").mkdir(exist_ok=True)
    for k in sorted(set(frames) | set(plain)):
        master = tmp_path / f"scan_{k:06d}_master.hdf"
        _bluesky_file(master, "huber_euler_mu", n, 10.0)
        if k in frames:
            rel = f"eiger/scan_{k:06d}.h5"
            _eiger_file(tmp_path / rel, n, beam=(25, 20))
            with h5py.File(master, "r+") as f:
                f["entry/instrument/bluesky/metadata/detectors_file_relative_path"] = \
                    f"eiger: {rel}\n"
    return str(tmp_path)


def test_detector_kinds_agrees_with_the_resolver(tmp_path):
    """The master's word colours the list; on these files it must say what the
    resolver the image window uses (which opens the files) says."""
    from pydiffit.images import detector_kinds, image_path_for_scan

    folder = _roi_folder(tmp_path, frames=(1, 2, 4), plain=(3, 5))
    for k in range(1, 6):
        master = os.path.join(folder, f"scan_{k:06d}_master.hdf")
        assert detector_kinds(master)[0] == (image_path_for_scan(master) is not None), k
    assert detector_kinds(str(tmp_path / "no-such-file.hdf")) == (False, False)


def test_detector_kinds_from_the_master_s_links_alone(tmp_path):
    """Kb_comm scans 619 and 1619: links only, named after the detector --
    vortex is spectra, pos_stream nothing, anything else frames; a file of
    another name than the master's counts (the name is the master's word), a
    file not on disk does not."""
    from pydiffit.images import detector_kinds

    def master(k, links):
        path = tmp_path / f"scan_{k:06d}_master.hdf"
        _bluesky_file(path, "huber_euler_mu", 5, 10.0)
        with h5py.File(path, "r+") as f:
            for name, rel in links.items():
                f[f"entry/externals/{name}"] = h5py.ExternalLink(rel, "/entry/instrument")
        return str(path)

    for rel in ("vortex/scan_000001.h5", "eiger/scan_000002.h5", "pos_stream/scan_000002.h5",
                "lamb/scan_000003_data.h5", "pos_stream/scan_000005.h5"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        (tmp_path / rel).write_bytes(b"")              # not opened: on disk is enough
    assert detector_kinds(master(1, {"vortex": "vortex/scan_000001.h5"})) == (False, True)
    assert detector_kinds(master(2, {"eiger": "eiger/scan_000002.h5",
                                     "pos_stream": "pos_stream/scan_000002.h5"})) == (True, False)
    assert detector_kinds(master(3, {"lamb": "lamb/scan_000003_data.h5"})) == (True, False)
    assert detector_kinds(master(4, {"lamb": "lamb/scan_000004.h5"})) == (False, False)  # gone
    assert detector_kinds(master(5, {"pos_stream": "pos_stream/scan_000005.h5"})) == \
        (False, False)
    # an absolute path, as from another mount: its basename, beside the master
    assert detector_kinds(master(6, {"eiger": "/net/elsewhere/eiger/scan_000002.h5"})) == \
        (False, False)


def test_scans_with_frames_are_blue_in_the_list(monkeypatch, tmp_path):
    from PySide6.QtGui import QColor

    folder = _roi_folder(tmp_path, frames=(1, 2, 4), plain=(3,))
    w = _qt_app(monkeypatch, folder, scans=(3,))
    try:
        for _ in range(500):                # coloured as the masters are read
            w._qapp.processEvents()
            if not w.pending_count():
                break
        blue = QColor(w.FRAME_COLOR)
        marked = [w.lst.w.item(i).foreground().color() == blue for i in range(4)]
        assert marked == [True, True, False, True]
        assert "frames" in w.lst.w.item(0).toolTip()
    finally:
        w.close()


def test_use_roi_shows_the_roi_sums_as_y(monkeypatch, tmp_path):
    folder = _roi_folder(tmp_path, frames=(1, 2, 4), plain=(3,))
    w = _qt_app(monkeypatch, folder, scans=(3,))
    try:
        own_y = w.cb["y"].get()
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        assert w.cb["y"].get() == "eiger_roi" and w.cb["err"].get() == "eiger_roi_err"
        # an unset ROI took the detector's default: beam centre, 20 x 20
        assert w.roi_box() == (25.0, 20.0, 20.0, 20.0)
        w.show_scan_index(2)  # scan 3: no frames, so its own columns
        assert w.cb["y"].get() == own_y
        assert "eiger_roi" not in w.scans[2].columns
        w.show_scan_index(3)  # scan 4: frames again
        assert w.cb["y"].get() == "eiger_roi"
    finally:
        w.close()


def test_use_roi_overwrites_one_column_rather_than_numbering_new_ones(monkeypatch, tmp_path):
    """A batch keeps one y for every scan; 'eiger_roi_2' on some scans would
    send those back to their own detector column without a word."""
    folder = _roi_folder(tmp_path, frames=(1, 2), plain=())
    w = _qt_app(monkeypatch, folder, scans=(1,))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        first = np.array(w.scan.columns["eiger_roi"])
        w.var_roi_w.set("6")
        w.roi_changed()
        assert "eiger_roi_2" not in w.scan.columns
        assert not np.array_equal(first, w.scan.columns["eiger_roi"])  # re-summed
    finally:
        w.close()


def test_roi_caches_are_bounded_and_close_what_they_evict(monkeypatch, tmp_path):
    from pydiffit import core

    monkeypatch.setattr(core.Core, "ROI_SUMS", 2)
    monkeypatch.setattr(core.Core, "ROI_STACKS", 2)
    folder = _roi_folder(tmp_path, frames=(1, 2, 3, 4), plain=())
    w = _qt_app(monkeypatch, folder, scans=(3,))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        first = next(iter(w.roi_stacks.values()))
        for i in (1, 2, 3):
            w.show_scan_index(i)
        assert len(w.roi_sums_cache) <= 2 and len(w.roi_stacks) <= 2
        assert first._file is None  # evicted, and closed rather than leaked
        # a cached answer is the same as a fresh read
        cached = np.array(w.scan.columns["eiger_roi"])
        w.roi_sums_cache.clear()
        w.select_scan()
        assert np.array_equal(cached, w.scan.columns["eiger_roi"])
        w.roi_changed()
        assert all(k[1] == w.roi_box() for k in w.roi_sums_cache)  # stale ones gone
    finally:
        w.close()


def test_batch_over_the_roi_fits_every_scan_on_it(monkeypatch, tmp_path):
    folder = _roi_folder(tmp_path, frames=(1, 2, 4), plain=())
    w = _qt_app(monkeypatch, folder, scans=(2,))
    try:
        w.estimate(quiet=True, n=1)
        sel = [0, 1, 2]
        units = w.batch_units(sel, "")
        rows = w.run_with_roi(units, True, (25, 20, 10, 10),
                              lambda: w.run_batch(sel, units, w.BATCH_START[1], 1))
        assert len(rows) == 3
        assert all(r["_state"]["columns"][1] == "eiger_roi" for r in rows)
        assert all(r["roi"] == "25,20 10x10" for r in rows)
        assert w.roi_box() == (25.0, 20.0, 10.0, 10.0)  # the run's ROI is the session's
        assert not w.var_use_roi.get()  # the run's own choice did not flip the tick
    finally:
        w.close()


def test_batch_over_the_roi_refuses_a_scan_without_frames(monkeypatch, tmp_path):
    """Fitting it on its own detector column would mix two quantities in one
    table with nothing to tell the rows apart."""
    folder = _roi_folder(tmp_path, frames=(1, 2), plain=(3,))
    w = _qt_app(monkeypatch, folder, scans=(2,))
    try:
        ran = []
        with pytest.raises(ValueError, match="scan_000003"):
            w.run_with_roi(w.batch_units([0, 1, 2], ""), True, None,
                           lambda: ran.append(1))
        assert not ran  # refused before anything was fitted
        assert w._roi_override is None
    finally:
        w.close()


def test_batch_without_the_roi_refuses_an_roi_y(monkeypatch, tmp_path):
    """Only the scans already shown carry eiger_roi; the rest would quietly be
    fitted on their own detector column."""
    folder = _roi_folder(tmp_path, frames=(1, 2), plain=())
    w = _qt_app(monkeypatch, folder, scans=(1,))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        assert w.cb["y"].get() == "eiger_roi"
        with pytest.raises(ValueError, match=r"(?s)not to use an ROI.*to PAD"):
            w.run_with_roi(w.batch_units([0, 1], ""), False, None, lambda: None)
    finally:
        w.close()


def test_averaging_on_the_roi_needs_frames_in_every_member(monkeypatch, tmp_path):
    from pydiffit.gui_qt import QtBackend

    folder = _roi_folder(tmp_path, frames=(1, 2), plain=(3,))
    w = _qt_app(monkeypatch, folder, scans=(0, 2))  # shows scan 1, which has frames
    said = []
    monkeypatch.setattr(QtBackend, "showerror", lambda self, t, m, **k: said.append(m))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        w.ops["avg_scans"] = [w.scans[0].name, w.scans[1].name]
        w.load_xy()
        assert not said  # both have frames: the other member got the column too
        assert "eiger_roi" in w.scans[1].columns
        w.ops["avg_scans"] = [w.scans[0].name, w.scans[2].name]
        w.load_xy()
        assert not said  # said under the columns, no dialog to close
        assert "scan_000003 has no PAD frames" in w.lbl_ops.cget("text")  # not a bare KeyError
    finally:
        w.ops["avg_scans"] = []
        w.close()


def test_session_keeps_the_roi_tick_and_box(monkeypatch, tmp_path):
    folder = _roi_folder(tmp_path, frames=(1,), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    try:
        w.var_use_roi.set(True)
        for var, v in ((w.var_roi_cx, "30"), (w.var_roi_cy, "12"),
                       (w.var_roi_w, "7"), (w.var_roi_h, "9")):
            var.set(v)
        fields = w.session_dict()["fields"]
        assert fields["var_use_roi"] is True
        assert [fields[k] for k in ("var_roi_cx", "var_roi_cy", "var_roi_w", "var_roi_h")] \
            == ["30", "12", "7", "9"]
        assert {"var_use_roi", "var_roi_cx"} <= set(w.procedure_dict()["fields"])
    finally:
        w.close()


def test_image_window_follows_the_scan_list(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    folder = _roi_folder(tmp_path, frames=(1, 2, 4), plain=(3, 5))
    w = _qt_app(monkeypatch, folder, scans=(0, 4))  # shows scan 1
    try:
        w.open_images()
        win = w.image_window
        assert win.windowTitle().endswith("scan_000001.h5")
        w.show_scan_index(1)
        assert win.windowTitle().endswith("scan_000002.h5")
        w.show_scan_index(2)  # no frames: said so, nothing of scan 2 left on screen
        assert "scan_000003 has none" in win.windowTitle()
        assert win.compute() is None
        w.show_scan_index(4)  # a second scan without frames straight after the first:
        assert "scan_000005 has none" in win.windowTitle()  # None == None is not 'same'
        w.show_scan_index(3)
        assert win.windowTitle().endswith("scan_000004.h5")
        # the ROI is the session's, so moving it here moves it in the main window
        win.sp["cx"].setValue(30)
        assert w.roi_box()[0] == 30.0
        win.follow_box.setChecked(False)
        w.show_scan_index(0)
        assert win.windowTitle().endswith("scan_000004.h5")  # stayed put
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_image_window_colour_tables(monkeypatch, tmp_path):
    """Every colour table offered can be applied, leaves the levels alone, and
    is remembered for the next window."""
    pytest.importorskip("pyqtgraph")
    from pydiffit.gui_images import COLOR_MAPS

    folder = _roi_folder(tmp_path, frames=(1,), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    try:
        w.open_images()
        win = w.image_window
        levels = win.view.getLevels()
        for name in COLOR_MAPS:
            win.cmap_box.setCurrentText(name)
            assert "not available" not in win.status.text(), name
            assert win.view.getLevels() == levels
        win.cmap_box.setCurrentText("magma")
        win.close()
        assert w.settings["image_cmap"] == "magma"
        w.open_images()  # a new window starts on it
        assert w.image_window.cmap_box.currentText() == "magma"
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_log_scale_starts_at_a_low_percentile_of_the_measured_pixels(monkeypatch, tmp_path):
    """From 0, a log scale spends most colours below the background; module
    gaps (0) must not count, or they would pull the start back to 0."""
    pytest.importorskip("pyqtgraph")
    folder = _roi_folder(tmp_path, frames=(1,), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    try:
        w.open_images()
        win = w.image_window
        assert win.view.getLevels()[0] == 0  # linear: from 0
        win.log_box.setChecked(True)
        f = np.log1p(win.stack.frame(0))
        lo, hi = win.view.getLevels()
        assert lo == pytest.approx(np.percentile(f[f > 0], 1.0))
        assert 0 < lo < hi
        win.log_box.setChecked(False)
        assert win.view.getLevels()[0] == 0  # and back
    finally:
        w.image_window.close()
        w.close()


def test_reset_roi_goes_back_to_the_scans_default(monkeypatch, tmp_path):
    folder = _roi_folder(tmp_path, frames=(1,), plain=(2,))
    w = _qt_app(monkeypatch, folder, scans=(0, 1))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        default_sums = np.array(w.scan.columns["eiger_roi"])
        for var, v in ((w.var_roi_cx, "10"), (w.var_roi_w, "6")):
            var.set(v)
        w.roi_changed()
        assert w.roi_box() == (10.0, 20.0, 6.0, 20.0)
        w.reset_roi()
        assert w.roi_box() == (25.0, 20.0, 20.0, 20.0)  # beam centre, 20 x 20
        assert np.array_equal(w.scan.columns["eiger_roi"], default_sums)  # re-summed
        w.show_scan_index(1)  # no frames: nothing to take a default from
        w.var_roi_cx.set("11")
        w.reset_roi()
        assert w.roi_box()[0] == 11.0  # left alone
    finally:
        w.close()


def test_autoscale_on_a_near_empty_photon_counting_frame(monkeypatch, tmp_path):
    """95% of pixels 0, most of the rest 1, one bright spot of a few pixels
    (UAs2 scan 120): the 99.9th percentile of all pixels is 1 count, which drew
    a single photon as bright as the spot.  Measured pixels only fixes it."""
    pytest.importorskip("pyqtgraph")
    rng = np.random.default_rng(0)
    # the spot and its wings must stay under 0.1% of the pixels, as on the real
    # detector (~20 of 1.09 million), or the old rule would have coped with it
    n, ny, nx = 3, 400, 440
    stack = np.zeros((n, ny, nx), np.int32)
    stack[rng.random((n, ny, nx)) < 0.05] = 1               # single photons
    stack[:, 195:210, 238:244] += 40                        # the spot's wings
    stack[:, 200:203, 240:242] = [[5000], [20000], [5000]]  # its core
    stack[:, :, 216:218] = -1                               # a module gap
    master = tmp_path / "scan_000001_master.hdf"
    _bluesky_file(master, "huber_euler_k", n, 10.0)
    (tmp_path / "eiger").mkdir()
    with h5py.File(tmp_path / "eiger" / "scan_000001.h5", "w") as f:
        f.create_group("entry/data")["data"] = stack
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.open_images()
        win = w.image_window
        assert np.percentile(np.maximum(stack[0], 0), 99.9) <= 1  # the old rule's answer
        lo, hi = win.view.getLevels()
        assert lo == 0 and hi > 10        # linear: well above single photons
        win.log_box.setChecked(True)
        lo, hi = win.view.getLevels()
        assert lo == 0                    # single photons stay visible, not gap-black
        assert hi > np.log1p(10)
    finally:
        w.image_window.close()
        w.close()


# ====== other detectors: Lambda, and files that are not images at all
def _scan_with_files(tmp_path, k, n, files, record=True):
    """Master scan_<k> with n points, and detector files given as
    (name, relative path, array) -- recorded in the master in that order."""
    master = tmp_path / f"scan_{k:06d}_master.hdf"
    _bluesky_file(master, "huber_euler_k", n, 10.0)
    lines = []
    for name, rel, data in files:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(tmp_path / rel, "w") as f:
            f.create_group("entry/data")["data"] = data
        lines.append(f"{name}: {rel}")
    if record:
        with h5py.File(master, "r+") as f:
            f["entry/instrument/bluesky/metadata/detectors_file_relative_path"] = \
                "\n".join(lines) + "\n"
            for name, rel, _ in files:
                f[f"entry/externals/{name}"] = h5py.ExternalLink(rel, "/entry/instrument")
    return str(master)


def _lambda_frames(n, spot=(200, 60)):
    """uint32 frames like the Lambda's: near empty, one spot off-centre."""
    a = np.zeros((n, 128, 256), np.uint32)
    x, y = spot
    a[:, y - 2:y + 3, x - 2:x + 3] = 500
    return a


def test_the_camera_is_chosen_over_a_vortex_file_recorded_first(tmp_path):
    """A master names its Vortex (frames, elements, bins) cube like the camera's
    file, at the same path inside; first-recorded must not mean 'the images'."""
    from pydiffit.images import ImageStack, detector_kinds, image_path_for_scan

    vortex = np.zeros((21, 7, 4096), np.uint32)
    master = _scan_with_files(tmp_path, 1, 21, [("vortex", "vortex/scan_000001.h5", vortex),
                                                 ("lamb", "lamb/scan_000001.h5",
                                                  _lambda_frames(21))])
    assert image_path_for_scan(master).endswith(os.path.join("lamb", "scan_000001.h5"))
    only_vortex = _scan_with_files(tmp_path, 2, 21, [("vortex", "vortex/scan_000002.h5", vortex)])
    assert image_path_for_scan(only_vortex) is None
    assert detector_kinds(master) == (True, True)                # lamb and vortex
    assert detector_kinds(only_vortex) == (False, True)
    with pytest.raises(RuntimeError, match="not detector images"):
        ImageStack(str(tmp_path / "vortex" / "scan_000002.h5"))


def test_a_file_found_only_by_name_must_have_a_frame_per_point(tmp_path):
    """32 'lamb/scan_NNNNNN.h5' in one run were single images taken hours away
    from the scan of that number; the master had recorded nothing."""
    from pydiffit.images import image_path_for_scan

    stray = _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5",
                                                _lambda_frames(1)[0])], record=False)
    assert image_path_for_scan(stray) is None
    genuine = _scan_with_files(tmp_path, 2, 21, [("lamb", "lamb/scan_000002.h5",
                                                  _lambda_frames(21))], record=False)
    assert image_path_for_scan(genuine).endswith(os.path.join("lamb", "scan_000002.h5"))


def test_unsigned_frames_treat_the_largest_value_as_unmeasured(tmp_path):
    from pydiffit.images import ImageStack

    a = _lambda_frames(3)
    a[:, 10, 10] = np.iinfo(np.uint32).max  # a pixel marked as not measured
    _scan_with_files(tmp_path, 1, 3, [("lamb", "lamb/scan_000001.h5", a)])
    st = ImageStack(str(tmp_path / "lamb" / "scan_000001.h5"))
    assert st.frame(0)[10, 10] == 0
    assert st.roi_sums(10, 10, 6, 6).tolist() == [0.0, 0.0, 0.0]
    st.close()


def test_lambda_without_a_beam_centre_starts_in_the_middle(tmp_path):
    """Not where the counts are: on the real runs that was a hot pixel."""
    from pydiffit.images import ImageStack

    a = _lambda_frames(5)
    a[:, 100, 30] = 900000  # a hot pixel, far brighter than the spot
    _scan_with_files(tmp_path, 1, 5, [("lamb", "lamb/scan_000001.h5", a)])
    st = ImageStack(str(tmp_path / "lamb" / "scan_000001.h5"))
    assert st.beam_center is None
    assert st.default_roi()[:2] == (128.0, 64.0)  # nx / 2, ny / 2
    st.close()


def test_hot_pixels_count_as_unmeasured_everywhere(tmp_path):
    """The Lambda leaves its defective pixels in the data (one at 4.2 million
    counts); they are zeroed for display and in the sums, like Eiger gaps --
    and the pixel a hot one lights up beside it goes too."""
    from pydiffit.images import ImageStack

    a = _lambda_frames(3, spot=(200, 60))   # a real 5 x 5 spot of 500 each
    a[:, 100, 30] = 900000                  # hot pixel
    a[:, 100, 31] = 3000                    # ...and the neighbour it lights up
    _scan_with_files(tmp_path, 1, 3, [("lamb", "lamb/scan_000001.h5", a)])
    st = ImageStack(str(tmp_path / "lamb" / "scan_000001.h5"))
    f = st.frame(0)
    assert f[100, 30] == 0 and f[100, 31] == 0
    assert f[60, 200] == 500                # the real spot is kept, whole
    assert st.roi_sums(30, 100, 10, 10).tolist() == [0.0, 0.0, 0.0]
    assert st.roi_sums(200, 60, 10, 10).tolist() == [25 * 500.0] * 3
    st.close()


def test_hot_pixels_at_the_edge_of_the_read_window_are_judged_fairly(tmp_path):
    """The sums read a window around the ROI; a pixel on its edge must be
    compared with its real neighbour outside the window, not with nothing."""
    from pydiffit.images import CROP_SIZE, ImageStack

    a = np.zeros((2, 400, 400), np.uint32)
    edge = CROP_SIZE - 1                    # last column of the window read for x=60
    a[:, 50, edge] = 1000                   # a real two-pixel feature across the edge
    a[:, 50, edge + 1] = 1000
    _scan_with_files(tmp_path, 1, 2, [("lamb", "lamb/scan_000001.h5", a)])
    st = ImageStack(str(tmp_path / "lamb" / "scan_000001.h5"))
    st.roi_sums(60, 60, 10, 10)             # puts the window at x = 0 ... CROP_SIZE
    assert st._crop[0] == 0 and st._crop[2].shape[2] == CROP_SIZE
    # columns edge-3 ... edge, still inside that window: the edge pixel survives
    assert st.roi_sums(edge - 1, 50, 4, 3).tolist() == [1000.0, 1000.0]
    assert st._crop[0] == 0                 # ...summed from the same window
    st.close()


def test_batch_on_the_roi_refuses_a_frame_count_that_differs(monkeypatch, tmp_path):
    """A recorded detector file can still be short (an interrupted scan): its
    scan could not get the ROI column, and would fall back to its own detector."""
    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21))])
    _scan_with_files(tmp_path, 2, 21, [("lamb", "lamb/scan_000002.h5", _lambda_frames(5))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 1))
    try:
        with pytest.raises(ValueError, match=r"scan_000002 \(5 frames, 21 points\)"):
            w.run_with_roi(w.batch_units([0, 1], ""), True, None, lambda: None)
    finally:
        w.close()


def test_the_roi_column_is_named_after_the_detector(monkeypatch, tmp_path):
    from pydiffit.images import roi_column

    assert roi_column("/d/eiger/scan_000001.h5", "/d/scan_000001_master.hdf") == "eiger_roi"
    assert roi_column("/d/lamb/scan_000001.h5", "/d/scan_000001_master.hdf") == "lamb_roi"
    assert roi_column("/d/pva_scan_000001.h5", "/d/scan_000001_master.hdf") == "det_roi"
    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        assert w.cb["y"].get() == "lamb_roi" and w.cb["err"].get() == "lamb_roi_err"
        assert "eiger_roi" not in w.scan.columns
    finally:
        w.close()


def test_batch_on_the_roi_refuses_scans_of_different_detectors(monkeypatch, tmp_path):
    """eiger_roi and lamb_roi are not one quantity, so not one series."""
    _scan_with_files(tmp_path, 1, 21, [("eiger", "eiger/scan_000001.h5", _lambda_frames(21))])
    _scan_with_files(tmp_path, 2, 21, [("lamb", "lamb/scan_000002.h5", _lambda_frames(21))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 1))
    try:
        with pytest.raises(ValueError, match="different detectors.*eiger_roi.*lamb_roi"):
            w.run_with_roi(w.batch_units([0, 1], ""), True, None, lambda: None)
        units = w.batch_units([1], "")
        w.run_with_roi(units, True, None, lambda: None)  # one detector alone is fine
    finally:
        w.close()


def test_without_the_roi_a_batch_refuses_any_detectors_roi_y(monkeypatch, tmp_path):
    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        with pytest.raises(ValueError, match="lamb_roi"):
            w.run_with_roi(w.batch_units([0], ""), False, None, lambda: None)
    finally:
        w.close()


def test_blue_by_name_is_withdrawn_once_the_scan_is_read(monkeypatch, tmp_path):
    """A Lambda run (2026-2), scan 305: lamb/scan_000305.h5 exists, so the name says blue,
    but it is a single image from another time and the master records nothing.
    Once the background reading reaches the scan, the colour must agree with
    the image window ('no detector file')."""
    from PySide6.QtGui import QColor

    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21))])
    _scan_with_files(tmp_path, 2, 21, [("lamb", "lamb/scan_000002.h5", _lambda_frames(1)[0])],
                     record=False)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 1))
    try:
        for _ in range(500):
            w._qapp.processEvents()
            if not w.pending_count():
                break
        blue = QColor(w.FRAME_COLOR)
        assert w.lst.w.item(0).foreground().color() == blue      # recorded: confirmed
        assert w.lst.w.item(1).foreground().color() != blue      # name only, 1 frame
        from pydiffit.images import image_path_for_scan
        assert image_path_for_scan(w.scans[1].path) is None      # and they agree
    finally:
        w.close()


# ====== fluorescence spectra (Vortex): 1, 4 or 7 elements
def _spectra_cube(n, elements, bins=512, line=200, dt=None):
    """(frames, elements, bins) uint32 with one line at bin `line`, element e
    getting (e + 1) * 10 counts per frame in it, plus a flat 1 count per bin."""
    a = np.ones((n, elements, bins), np.uint32)
    for e in range(elements):
        a[:, e, line - 2:line + 3] += (e + 1) * 2   # 5 bins x 2(e+1) = 10(e+1) counts
    return a


def _spectra_scan(tmp_path, k, n, elements, dt=None, bins=512, record=True):
    rel = f"vortex/scan_{k:06d}.h5"
    master = _scan_with_files(tmp_path, k, n, [("vortex", rel, _spectra_cube(n, elements, bins))],
                              record=record)
    if dt is not None:
        with h5py.File(tmp_path / rel, "r+") as f:
            nd = f.require_group("entry/instrument/NDAttributes")
            for e in range(elements):
                nd[f"CHAN{e + 1}DTFactor"] = np.full(n, dt[e])
    return master, str(tmp_path / rel)


@pytest.mark.parametrize("elements", [1, 4, 7])
def test_spectra_are_read_for_1_4_and_7_elements(tmp_path, elements):
    from pydiffit.spectra import SpectraCube, spectra_path_for_scan

    master, path = _spectra_scan(tmp_path, 1, 6, elements)
    assert spectra_path_for_scan(master) == path
    cube = SpectraCube(path)
    assert (cube.n_frames, cube.n_elements, cube.n_bins) == (6, elements, 512)
    # a bin counts when its centre (k + 0.5) * 10 eV lies in the band: 1.98-2.03 keV
    # holds the centres of bins 198..202, the line
    b0, b1 = cube.bin_range(1.98, 2.03)
    assert (b0, b1) == (198, 203)
    sums, err = cube.roi_sums(b0, b1, range(elements), deadtime=False)
    # every element: 5 bins x 1 flat count, plus its line, 10 (e + 1) counts
    assert sums[0] == sum(5 + 10 * (e + 1) for e in range(elements))


def test_spectra_dead_time_is_per_element(tmp_path):
    """Each element by its own factor; errors from the raw counts."""
    from pydiffit.spectra import SpectraCube

    _, path = _spectra_scan(tmp_path, 1, 4, 4, dt=[1.0, 2.0, 1.0, 4.0])
    cube = SpectraCube(path)
    b0, b1 = 198, 203
    raw = cube.data()[0, :, b0:b1].sum(axis=1)                 # per element
    sums, err = cube.roi_sums(b0, b1, [1, 3], deadtime=True)
    assert sums[0] == pytest.approx(raw[1] * 2.0 + raw[3] * 4.0)
    assert err[0] == pytest.approx(np.sqrt(raw[1] * 4.0 + raw[3] * 16.0))
    assert cube.roi_sums(b0, b1, [1, 3], deadtime=False)[0][0] == pytest.approx(raw[1] + raw[3])


def test_spectra_file_never_confused_with_camera_or_stream(tmp_path):
    """A master records camera, Vortex and pos_stream files at the same path
    inside; each window must take only its own."""
    from pydiffit.images import image_path_for_scan
    from pydiffit.spectra import spectra_file_frames, spectra_path_for_scan

    stream = np.zeros((21, 24), np.int32)
    master = _scan_with_files(tmp_path, 1, 21, [
        ("pos_stream", "pos_stream/scan_000001.h5", stream),
        ("lamb", "lamb/scan_000001.h5", _lambda_frames(21)),
        ("vortex", "vortex/scan_000001.h5", _spectra_cube(21, 7))])
    assert spectra_path_for_scan(master).endswith(os.path.join("vortex", "scan_000001.h5"))
    assert image_path_for_scan(master).endswith(os.path.join("lamb", "scan_000001.h5"))
    assert spectra_file_frames(str(tmp_path / "lamb" / "scan_000001.h5")) is None
    assert spectra_file_frames(str(tmp_path / "pos_stream" / "scan_000001.h5")) is None


def _cube_with_lines(n, lines, bins=512):
    """(frames, 1, bins): a flat count per bin, a noise peak at 0.08 keV, and a
    line of 5 bins at each bin given, with the height given."""
    a = np.ones((n, 1, bins), np.uint32)
    a[:, 0, 7:10] += 50                     # detector noise: no place for a ROI
    for b, h in lines.items():
        a[:, 0, b - 2:b + 3] += h
        a[:, 0, b] += h                     # peaked, as a line is
    return a


def test_spectra_rois_2_4_go_onto_other_lines(monkeypatch, tmp_path):
    """ROIs 2-4 unset or beyond the energies shown go onto the most prominent
    lines that ROI 1 and the other ROIs leave free (Kb_comm scan 619: ticked
    ROIs from another sample sat off to the right); one ticked outside the
    energies shown comes into them."""
    pytest.importorskip("pyqtgraph")
    from pydiffit.spectra import SpectraCube

    cube = _cube_with_lines(21, {200: 300, 300: 100, 120: 30, 400: 10})
    _scan_with_files(tmp_path, 1, 21, [("vortex", "vortex/scan_000001.h5", cube)])
    lines = SpectraCube(str(tmp_path / "vortex/scan_000001.h5")).line_kevs(0, 5.12)
    assert lines == pytest.approx([2.005, 3.005, 1.205, 4.005])  # not the noise
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.extra_rois["vortex"] = [{"on": True, "v": [9.0, 9.5]},   # left from elsewhere
                                  {"on": False, "v": None},        # never placed
                                  {"on": False, "v": [1.1, 1.3]}]  # placed: kept
        w.open_spectra()
        sw = w.spectra_window
        assert w.vortex_band() == pytest.approx((1.855, 2.155))    # ROI 1: the tallest
        bands = [w.extra_roi("vortex", k)[1] for k in range(3)]
        assert bands == [pytest.approx([2.855, 3.155]),            # as wide as ROI 1
                         pytest.approx([3.855, 4.155]),            # 1.205 is ROI 4's
                         pytest.approx([1.1, 1.3])]
        assert sw.extra_band(0) == pytest.approx((2.855, 3.155))   # and shown so
        sw.set_x_bins(0, 350)                                      # 0 to 3.5 keV
        sw.extras[2]["on"].setChecked(False)
        w.set_extra_roi("vortex", 2, values=(1.6, 1.8))            # ROI 4 off the line
        w.extra_rois_changed("vortex")
        sw.extras[1]["on"].setChecked(True)                        # ROI 3 at 4 keV: not shown
        assert w.extra_roi("vortex", 1) == (True, pytest.approx([1.055, 1.355]))
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_spectra_window_adds_a_dead_time_corrected_column(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    _spectra_scan(tmp_path, 1, 21, 4, dt=[1.5, 1.0, 1.0, 1.0])
    _spectra_scan(tmp_path, 2, 21, 7)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 1))
    try:
        w.open_spectra()
        sw = w.spectra_window
        assert len(sw.boxes) == 4
        sw.set_band(1.98, 2.03)
        for b in sw.boxes[1:]:
            b.setChecked(False)                 # element 1 only
        sw.add_column()
        col = np.array(w.scan.columns["vortex_roi1_a"])
        raw = sw.cube.data()[:, 0, 198:203].sum(axis=1)
        assert np.allclose(col, raw * 1.5)      # its own dead-time factor
        assert w.cb["y"].get() == "vortex_roi1_a" and w.cb["err"].get() == "vortex_roi1_a_err"
        assert w.roi_columns["vortex_roi1_a"] == "vortex"  # known as the Vortex's ROI
        sw.add_column()                         # same band and elements: no copy
        assert "vortex_roi1_b" not in w.scan.columns
        sw.boxes[1].setChecked(True)            # another element: a new column
        sw.add_column()
        assert "vortex_roi1_b" in w.scan.columns
        w.show_scan_index(1)                    # follows to a 7-element detector
        assert len(sw.boxes) == 7 and all(b.isChecked() for b in sw.boxes)
        assert sw.band_kev() == pytest.approx((1.98, 2.03))  # the band is kept
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_spectra_window_refuses_a_column_when_frames_and_points_differ(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    from pydiffit.gui_qt import QtBackend

    _scan_with_files(tmp_path, 1, 21, [("vortex", "vortex/scan_000001.h5", _spectra_cube(80, 4))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    said = []
    monkeypatch.setattr(QtBackend, "showerror", lambda self, t, m, **k: said.append(m))
    try:
        w.open_spectra()                        # shown: 80 frames of a 21-point scan
        w.spectra_window.add_column()
        assert "80 frames" in said[0] and "21 points" in said[0]
        assert not [c for c in w.scan.columns if "roi" in c]
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_scans_are_coloured_by_their_detector_files(monkeypatch, tmp_path):
    """Blue: camera frames; green: fluorescence spectra; red: both; plain: none."""
    from PySide6.QtGui import QColor

    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21))])
    _scan_with_files(tmp_path, 2, 21, [("vortex", "vortex/scan_000002.h5", _spectra_cube(21, 4))])
    _scan_with_files(tmp_path, 3, 21, [("lamb", "lamb/scan_000003.h5", _lambda_frames(21)),
                                       ("vortex", "vortex/scan_000003.h5", _spectra_cube(21, 7))])
    _scan_with_files(tmp_path, 4, 21, [])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 3))
    try:
        for _ in range(500):
            w._qapp.processEvents()
            if not w.pending_count():
                break
        tones = [w.lst.w.item(i).foreground().color().name() for i in range(4)]
        want = [w.FRAME_COLOR, w.SPECTRA_COLOR, w.BOTH_COLOR]
        assert tones[:3] == [QColor(c).name() for c in want]
        assert tones[3] not in [QColor(c).name() for c in want]
        assert "Ctrl+E" in w.lst.w.item(1).toolTip() and "Ctrl+I" in w.lst.w.item(2).toolTip()
    finally:
        w.close()


def test_spectra_axis_ends_above_the_incident_energy_not_at_the_last_count(tmp_path):
    """Above the incident energy there is only pile-up and the overflow bin, which
    the Xspress3 fills with everything beyond its range."""
    from pydiffit.readers import Scan
    from pydiffit.spectra import SpectraCube, incident_kev

    a = _spectra_cube(5, 4)
    a[:, :, 198:203] += 1000                # a strong line at 2 keV
    a[:, :, 300:] = 0                       # and, as real spectra, little above it
    a[:, :, -1] = 50000                     # the overflow bin, taller still
    a[:, :, 400] = 30                       # weak pile-up at twice its energy
    _scan_with_files(tmp_path, 1, 5, [("vortex", "vortex/scan_000001.h5", a)])
    cube = SpectraCube(str(tmp_path / "vortex" / "scan_000001.h5"))
    assert 1.98 <= cube.peak_kev() <= 2.03               # on the line, not the overflow bin
    assert cube.display_top_kev(3.0) == pytest.approx(3.75)  # incident + 25%
    assert cube.display_top_kev(None) < 5.12              # without it: not the full axis
    energy = Scan("s", {"energy": np.array([6.19, 6.24]), "x": np.zeros(2)})
    assert incident_kev(energy) == pytest.approx(6.24)
    assert incident_kev(Scan("s", {"x": np.zeros(2)}, meta={"md:energy": 11220.0})) == \
        pytest.approx(11.22)                              # eV taken for eV
    assert incident_kev(Scan("s", {"x": np.zeros(2)})) is None


# ====== the Vortex ROI in the main window and in batch runs
def test_parse_elements():
    from pydiffit.core import Core

    assert Core.parse_elements("all", 4) == [0, 1, 2, 3]
    assert Core.parse_elements("", 7) == list(range(7))
    assert Core.parse_elements("1,3", 4) == [0, 2]
    assert Core.parse_elements("2-4", 7) == [1, 2, 3]
    assert Core.parse_elements("1, 9", 4) == [0]         # beyond the detector: dropped


def test_only_one_roi_makes_y(monkeypatch, tmp_path):
    _scan_with_files(tmp_path, 1, 21, [("lamb", "lamb/scan_000001.h5", _lambda_frames(21)),
                                       ("vortex", "vortex/scan_000001.h5", _spectra_cube(21, 4))])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_use_roi.set(True)
        assert w.cb["y"].get() == "lamb_roi"
        w.var_use_vortex.set(True)                       # unticks the PAD ROI
        assert not w.var_use_roi.get() and w.roi_kind() == "vortex"
        assert w.cb["y"].get() == "vortex_roi"
        assert "lamb_roi" not in w.scan.columns          # no longer kept up to date
        w.var_use_roi.set(True)                          # and back
        assert not w.var_use_vortex.get() and w.cb["y"].get() == "lamb_roi"
        assert "vortex_roi" not in w.scan.columns
    finally:
        w.close()


def test_use_vortex_roi_sums_the_band_of_the_chosen_elements(monkeypatch, tmp_path):
    _spectra_scan(tmp_path, 1, 21, 4, dt=[2.0, 1.0, 1.0, 1.0])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_vortex_lo.set("1.98"); w.var_vortex_hi.set("2.03"); w.var_vortex_el.set("1,2")
        w.var_use_vortex.set(True)
        col = np.array(w.scan.columns["vortex_roi"])
        # element 1: 5 + 10 counts, times its factor 2; element 2: 5 + 20 counts
        assert np.allclose(col, (5 + 10) * 2.0 + (5 + 20))
        assert w.cb["err"].get() == "vortex_roi_err"
    finally:
        w.close()


def test_batch_on_the_vortex_roi(monkeypatch, tmp_path):
    _spectra_scan(tmp_path, 1, 21, 4)
    _spectra_scan(tmp_path, 2, 21, 4)
    _scan_with_files(tmp_path, 3, 21, [])                 # no spectra
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0, 2))
    try:
        w.estimate(quiet=True, n=1)
        units = w.batch_units([0, 1], "")
        rows = w.run_with_roi(units, "vortex", None,
                              lambda: w.run_batch([0, 1], units, w.BATCH_START[1], 1),
                              band=(1.98, 2.03))
        assert {r["_state"]["columns"][1] for r in rows} == {"vortex_roi"}
        assert {r["roi"] for r in rows} == {"1.980-2.030 keV el all"}
        assert not w.var_use_vortex.get()                 # the run's choice, not the tick
        with pytest.raises(ValueError, match="no fluorescence spectra: scan_000003"):
            w.run_with_roi(w.batch_units([0, 2], ""), "vortex", None, lambda: None)
        # a procedure of an earlier version said True for the PAD ROI
        assert w.roi_kind_of(True) == "pad" and w.roi_kind_of(False) is None
    finally:
        w.close()


def test_vortex_roi_is_kept_with_session_and_procedure(monkeypatch, tmp_path):
    _spectra_scan(tmp_path, 1, 21, 4)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_vortex_lo.set("1.98"); w.var_vortex_hi.set("2.03"); w.var_vortex_el.set("1-2")
        w.var_use_vortex.set(True)
        fields = w.session_dict()["fields"]
        assert (fields["var_use_vortex"], fields["var_vortex_lo"], fields["var_vortex_hi"],
                fields["var_vortex_el"]) == (True, "1.98", "2.03", "1-2")
        assert w.batch_settings()["roi"] == "vortex"
    finally:
        w.close()


def test_spectra_window_and_main_window_share_the_vortex_roi(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    _spectra_scan(tmp_path, 1, 21, 4)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.var_vortex_lo.set("1.98"); w.var_vortex_hi.set("2.03"); w.var_vortex_el.set("2")
        w.open_spectra()
        sw = w.spectra_window
        assert sw.band_kev() == pytest.approx((1.98, 2.03))          # main -> window
        assert [b.isChecked() for b in sw.boxes] == [False, True, False, False]
        sw.set_band(2.5, 2.7)                                       # window -> main
        sw.boxes[0].setChecked(True)
        assert w.vortex_band() == pytest.approx((2.5, 2.7))
        assert w.var_vortex_el.get() == "1,2"
        w.var_vortex_lo.set("1.0"); w.vortex_changed()               # main -> window again
        assert sw.band_kev()[0] == pytest.approx(1.0)
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_spectra_x_range_survives_switching_log(monkeypatch, tmp_path):
    """Unticking log let pyqtgraph re-scale x to all bins, and nothing brought
    it back; the bins shown are now held by the window."""
    pytest.importorskip("pyqtgraph")
    _spectra_scan(tmp_path, 1, 21, 4)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.open_spectra()
        sw = w.spectra_window
        sw.set_x_bins(100, 300)
        want = (1.0, 3.0)                                   # bins x 10 eV
        for step in (lambda: sw.log_box.setChecked(False), lambda: sw.slider.setValue(5),
                     lambda: sw.log_box.setChecked(True), lambda: sw.slider.setValue(9)):
            step()
            w._qapp.processEvents()
            assert tuple(sw.plot.viewRange()[0]) == pytest.approx(want)
        sw.full_x()
        assert tuple(sw.plot.viewRange()[0]) == pytest.approx((0.0, 5.12))
        assert (sw.x_from.value(), sw.x_to.value()) == (0, 512)
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_spectra_unticked_elements_vanish_and_sum_adds_the_ticked(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    _spectra_scan(tmp_path, 1, 21, 4, dt=[2.0, 1.0, 1.0, 1.0])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    try:
        w.open_spectra()
        sw = w.spectra_window
        sw.log_box.setChecked(False)                # raw values from getData
        sw.boxes[2].setChecked(False)
        assert [c.isVisible() for c in sw.curves] == [True, True, False, True]
        assert [it[1].text for it in sw.plot.plotItem.legend.items] == \
            ["element 1", "element 2", "element 4"]
        sw.sum_btn.setChecked(True)
        assert not any(c.isVisible() for c in sw.curves) and sw.sum_curve.isVisible()
        spec = sw.cube.spectrum(0)
        want = spec[0] * 2.0 + spec[1] + spec[3]     # element 1 dead-time corrected, 3 left out
        assert np.allclose(sw.sum_curve.getData()[1], want)
        sw.dt_box.setChecked(False)
        assert np.allclose(sw.sum_curve.getData()[1], spec[0] + spec[1] + spec[3])
        sw.sum_btn.setChecked(False)
        assert sw.curves[0].isVisible() and not sw.sum_curve.isVisible()
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


# ------------------------------------------------------------------ X-ray reflectivity
def _parratt(q, slds, d, sigma):
    """Reference reflectivity (Parratt recursion, Nevot-Croce roughness), independent
    of pydiffit: slds (1e-6/A^2, complex: absorption as +imag) from the ambient down to
    the substrate, d the thicknesses (A, ambient and substrate unused), sigma[j] the
    roughness of interface j / j+1."""
    s = np.asarray(slds, complex)
    k = np.sqrt((q[:, None] / 2) ** 2 - 4e-6 * np.pi * (s.real - 1j * s.imag)[None, :] + 0j)
    r = np.zeros(len(q), complex)
    for j in range(len(s) - 2, -1, -1):
        rj = (k[:, j] - k[:, j + 1]) / (k[:, j] + k[:, j + 1]) \
            * np.exp(-2 * k[:, j] * k[:, j + 1] * sigma[j] ** 2)
        ph = np.exp(2j * k[:, j + 1] * d[j + 1]) if j + 1 < len(s) - 1 else 1.0
        r = (rj + r * ph) / (1 + rj * r * ph)
    return np.abs(r) ** 2


def _xrr_film(film_sld, d, rough=(3.0, 3.0), energy=8.0, counts=1e7, seed=1):
    """2theta (deg), counts of a film on silicon at `energy` keV; the film's qc."""
    tt = np.linspace(0.1, 8, 2000)
    q = 4 * np.pi * np.sin(np.radians(tt / 2)) * energy / 12.39842
    R = _parratt(q, [0, film_sld, 20.07 + 0.46j], [0, d, 0], rough)
    y = np.random.default_rng(seed).poisson(R * counts).astype(float)
    return tt, q, y, 4 * np.sqrt(np.pi * film_sld.real * 1e-6)


def test_xrr_q_and_formula():
    """x -> q for 2theta, theta and q; the Kiessig formula: level at q = 0.1, period
    2 pi / thickness in q' = sqrt(q^2 - qc^2) (not in q), Gaussian roughness damping."""
    from pydiffit.models import XRRSettings, kiessig, x_to_q

    q = x_to_q(np.array([1.0, 2.0]), "2theta", 8.0)
    assert q == pytest.approx(4 * np.pi * np.sin(np.radians([0.5, 1.0])) * 8 / 12.39842)
    assert x_to_q(np.array([0.5, 1.0]), "theta", 8.0) == pytest.approx(q)
    assert x_to_q(q, "q") is not None and np.all(x_to_q(q, "q") == q)
    assert np.all(np.isnan(x_to_q(np.array([1.0]), "2theta", 0.0)))
    s = XRRSettings()
    assert not s.ready() and s.energy() == 0
    s.energy_scan = 8.0
    assert s.ready() and s.q(np.array([1.0]))[0] == pytest.approx(q[0])
    s.energy_kev = 10.0  # set by hand: wins over the scan
    assert s.energy() == 10.0
    assert kiessig(np.array([0.1]), 5.0, 300, 0, 0.0)[0] == pytest.approx(5.0)
    qc, d = 0.03, 250.0
    q1 = 0.15
    q2 = np.sqrt((np.sqrt(q1**2 - qc**2) + 2 * np.pi / d) ** 2 + qc**2)  # next maximum
    f = kiessig(np.array([q1, q2]), 1.0, d, 0, 0.5, qc) * (np.array([q1, q2]) / 0.1) ** 4
    assert f[0] == pytest.approx(f[1])
    assert kiessig(np.array([0.2]), 1.0, d, 5.0, 0.0)[0] == pytest.approx(
        (0.1 / 0.2) ** 4 * np.exp(-1.0))
    assert np.isnan(kiessig(np.array([0.0]), 1.0, d, 1.0, 0.5)[0])


@pytest.mark.parametrize("film,d", [(9.5 + 0.01j, 300.0), (64 + 1j, 100.0), (64 + 1j, 800.0),
                                    (124 + 13j, 300.0)])
def test_xrr_kiessig_guess_parratt(film, d):
    """On exact (Parratt) reflectivity of polymer, Ni-like and Au-like films on Si,
    above 3 qc: the estimate alone gives the thickness within 1 %, with the
    contrast negative for films denser than the substrate, positive for lighter."""
    from pydiffit.estimate import kiessig_guess

    tt, q, y, qcf = _xrr_film(film, d)
    sel = (q > 3 * max(qcf, 0.0318)) & (y >= 10)
    h, dd, w, m = kiessig_guess(q[sel], y[sel], qcf, np.sqrt(y[sel]))
    assert dd == pytest.approx(d, rel=0.01)
    assert (m < 0) == (film.real > 20.07) and 0 < w < 8 and h > 0


def test_xrr_fit_in_window(monkeypatch):
    """Type 'kiessig' in the window: no energy -> a clear message and no fit; with
    md:energy, Estimate + FIT on 2theta data give the thickness; the report shows the
    film line and no width warning; settings survive state_dict and the batch row."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app
    from pydiffit.readers import Scan

    shown = []
    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: shown.append(a))
    monkeypatch.setattr(core, "save_settings", lambda s: None)  # keep ~/.pydiffit.json
    tt, q, y, qcf = _xrr_film(64 + 1j, 300.0, rough=(4.0, 3.0))
    w = make_app()
    try:
        w.add_derived_scan(Scan("xrr", {"tth": tt, "I": y}, default_x="tth", default_y="I"))
        w.cb_type.set("kiessig")
        w.var_xmin.set("2.2")  # above 3 qc of the film
        w.var_xmax.set("7")
        w.change_range(draw=False)
        w.range_user = True
        w.estimate()
        assert shown and "energy is not known" in shown[-1][-1] and not w.model.peaks
        w.model.xrr.qc = qcf
        w.model.xrr.energy_kev = 8.0
        w.estimate(quiet=True)
        assert w.model.peaks == ["kiessig"]
        assert w.params["p1_center"].value == pytest.approx(300, rel=0.1)
        res = w.do_fit(quiet=True)
        assert res.success and w.params["p1_center"].value == pytest.approx(300, rel=0.01)
        assert w.params["p1_shape"].value < 0  # Ni-like film denser than Si
        rep = w.report_text()
        assert "XRR film: thickness = 30" in rep and "E = 8 keV (set)" in rep
        assert "width below" not in rep
        st = w.state_dict()
        assert st["xrr"] == {"x_unit": "2theta", "energy_kev": 8.0, "qc": qcf}
        row = w.result_row(w.scan, 0)
        assert row["xrr_energy"] == 8.0 and row["_state"]["xrr"]["qc"] == qcf
        w.model.xrr.update({"x_unit": "q", "energy_kev": 0.0, "qc": 0.02})
        w.apply_model_state(st)
        assert w.model.xrr.x_unit == "2theta" and w.model.xrr.energy_kev == 8.0
        # energy from the scan's metadata (0 = from each scan)
        w.model.xrr.energy_kev = 0.0
        w.add_derived_scan(Scan("xrr2", {"tth": tt, "I": y}, default_x="tth",
                                default_y="I", meta={"md:energy": 8000.0}))
        assert w.model.xrr.energy_scan == pytest.approx(8.0)
        assert "E = 8 keV (scan)" in w.xrr_note()
    finally:
        w.close()


# ------------------------------------------------------------------ notebooks (pydiffit.nb)
EXAMPLE_H5 = os.path.join(os.path.dirname(__file__), "..", "examples", "temperature_series.h5")


def test_nb_fit_without_window():
    """nb.fit: automatic start values and the fit for peaks (n, list of types), steps,
    power laws and reflectivity; report, rows, refit with a fixed parameter, plot.
    Importing pydiffit.nb starts no Qt."""
    import subprocess
    import sys

    import matplotlib
    matplotlib.use("Agg")
    from pydiffit import nb
    from pydiffit.models import gauss, kiessig, power_below, x_to_q

    code = "import sys, pydiffit.nb; print(any('PySide' in m for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert out.stdout.strip() == "False", out.stderr
    rng = np.random.default_rng(4)
    x = np.linspace(-1, 1, 301)
    y = 5 + 2 * x + gauss(x, 100, 0.1, 0.05) + gauss(x, 40, 0.5, 0.08)
    y = y + rng.normal(0, 1, x.size)
    f = nb.fit(x, y, np.ones_like(x), n=2)
    assert f.ok and f.model.peaks == ["gauss", "gauss"]
    assert f.values["p1_center"] == pytest.approx(0.1, abs=0.002)
    assert f.values["p2_hwhm"] == pytest.approx(0.08, rel=0.05)
    assert "gauss" in f.report() and "bg1" in f.report()
    assert f.row()["p1_integral"] == pytest.approx(f.integrals[0][0])
    f1 = nb.fit(x, y, np.ones_like(x), n=1)
    assert f1.model.peaks == ["gauss"]
    f2 = nb.fit(x, y, np.ones_like(x), peaks=["gauss", "lorentz"])
    assert f2.model.peaks == ["gauss", "lorentz"]
    f.refit(fix=["p1_hwhm"], p1_hwhm=0.06)
    assert f.values["p1_hwhm"] == 0.06 and "0.06*" in f.report()
    assert f.curve(np.array([0.1]))[0] == pytest.approx(f.model.evaluate(f.params, [0.1])[0])
    ax = f.plot()
    assert len(ax.lines) >= 3
    fe = nb.fit(x, 10 + 100 * (x > 0.2) + rng.normal(0, 1, x.size), peaks="edge")
    assert fe.values["p1_center"] == pytest.approx(0.2, abs=0.01)
    T = np.linspace(10, 99, 60)
    fp = nb.fit(T, power_below(T, 2.0, 100.0, 0.7) + rng.normal(0, 0.05, T.size),
                np.full(T.size, 0.05), peaks="powerbelow", bg=0)
    assert fp.values["p1_center"] == pytest.approx(100, abs=2)
    tt = np.linspace(2, 6, 800)
    yk = rng.poisson(kiessig(x_to_q(tt, "2theta", 8.0), 1e5, 250.0, 4.0, -0.9, 0.057))
    with pytest.raises(ValueError, match="energy"):
        nb.fit(tt, yk.astype(float), peaks="kiessig")
    fk = nb.fit(tt, yk.astype(float), peaks="kiessig", energy=8.0, qc=0.057, bg=0)
    assert fk.values["p1_center"] == pytest.approx(250, abs=0.5)
    with pytest.raises(ValueError, match="unknown peak type"):
        nb.fit(x, y, peaks="nonsense")


def test_nb_files_and_batch():
    """nb.scans / load / data / batch on the example series: ten scans, temperatures
    10..100 K, the (002) peak moving up; scan selections as a range or start,end,step;
    fit(scan) uses the scan's default columns."""
    from pydiffit import nb

    rows = nb.scans(EXAMPLE_H5)
    rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert len(rows) == 10 and rows[0]["number"] == 1
    s = nb.load(EXAMPLE_H5, 3)
    x, y, e = nb.data(s, xmin=29.5, xmax=30.7)
    assert x.min() >= 29.5 and x.max() <= 30.7 and np.all(e > 0)
    assert nb.fit(s, n=1).ok
    b = nb.batch(EXAMPLE_H5, "1-10", "gauss", n=1, xmin=29.5, xmax=30.7)
    b = b.to_dict("records") if hasattr(b, "to_dict") else b
    assert [r["temperature"] for r in b] == pytest.approx(np.arange(10, 101, 10))
    c = [r["p1_center"] for r in b]
    assert all(r["ok"] for r in b) and np.all(np.diff(c) > 0)
    b2 = nb.batch(EXAMPLE_H5, "1,10,3", "gauss", n=1)
    b2 = b2.to_dict("records") if hasattr(b2, "to_dict") else b2
    assert [r["scan"] for r in b2] == [1, 4, 7, 10]


def test_example_notebook_runs():
    """Every code cell of examples/pydiffit_notebook.ipynb runs (as a script)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = os.path.join(os.path.dirname(__file__), "..", "examples")
    import json

    with open(os.path.join(folder, "pydiffit_notebook.ipynb")) as fh:
        cells = [c for c in json.load(fh)["cells"] if c["cell_type"] == "code"]
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        ns = {}
        for c in cells:
            src = "".join(c["source"]).replace("%matplotlib inline", "")
            exec(compile(src, "<notebook cell>", "exec"), ns)
    finally:
        os.chdir(cwd)
        plt.close("all")
    assert ns["fx"].values["p1_center"] == pytest.approx(250, abs=1)


def test_nb_model_changes_and_batch_start(tmp_path):
    """nb: peaks started at given x, add / add_component (center tied) / set / remove;
    batch from a model (start=, chain=) keeps its peaks and constraints; in a folder
    a scan number reads only that scan's file, and the short name works too."""
    import h5py

    from pydiffit import nb

    s = nb.load(EXAMPLE_H5, 3)
    x, y, e = nb.data(s)
    f = nb.fit(x, y, e, "gauss", at=[30.06])
    assert f.model.peaks == ["gauss"] and f.values["p1_center"] == pytest.approx(30.06, abs=0.01)
    f.add("lorentz", 31.1)
    assert f.model.peaks == ["gauss", "lorentz"] and f.ok
    assert f.values["p2_center"] == pytest.approx(31.1, abs=0.02)
    f.add_component(1)
    assert f.params["p3_center"].expr == "p1_center" and f.values["p3_hwhm"] > f.values["p1_hwhm"]
    f.set("p2_hwhm", expr="p1_hwhm").refit()
    assert f.values["p2_hwhm"] == pytest.approx(f.values["p1_hwhm"])
    assert "p2_hwhm" not in [n for n, p in f.params.items() if p.vary and not p.expr]
    for chain in (False, True):
        rows = nb.batch(EXAMPLE_H5, "1-4", start=f, chain=chain)
        rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
        assert [r["scan"] for r in rows] == [1, 2, 3, 4] and all(r["ok"] for r in rows)
        assert all(len(r["peaks"].split()) == 3 for r in rows)
    f.remove(3)
    assert f.model.peaks == ["gauss", "lorentz"] and "p3_center" not in f.params
    with pytest.raises(ValueError, match="one peak type per position"):
        nb.fit(x, y, e, ["gauss", "gauss"], at=[30.0])
    # a folder: numbered scan files
    for k in (5, 6):
        with h5py.File(tmp_path / f"scan_{k:06d}.h5", "w") as h:
            g = h.create_group(f"scan_{k:06d}")
            g.attrs["NX_class"] = "NXentry"
            d = g.create_group("data")
            d.attrs["NX_class"] = "NXdata"
            d.attrs["signal"] = "det"
            d.attrs["axes"] = "th"
            th = np.linspace(-1, 1, 41)
            d["th"] = th
            d["det"] = 10 + 100 * np.exp(-th**2 / 0.02) * k
    assert nb.load(str(tmp_path), 6).name.split()[0] == "scan_000006"
    assert nb.load(str(tmp_path), "scan_000005").name.split()[0] == "scan_000005"


def test_nb_pad_vortex_rois_and_data_ops(tmp_path):
    """nb: PAD ROI sums = the numpy sum of the box (default: the beam centre), as
    eiger_roi with Poisson errors; frames != points refused; Vortex band sums of the
    chosen elements as vortex_roi; batch on the ROI; data operations equal the
    dataops functions (combine, average_scans, transform, average)."""
    import matplotlib
    matplotlib.use("Agg")
    from pydiffit import dataops, nb
    from pydiffit.readers import read_folder_file

    master, _, stack = _master_with_images(tmp_path, n=5, beam=(20, 15))
    s = read_folder_file(master)[0]
    name = nb.pad_roi(s)
    assert name == "eiger_roi" and s.meta["roi"].startswith("PAD x 20 y 15")
    box = stack[:, 5:25, 10:30].astype(float)
    box[box < 0] = 0
    assert np.allclose(s.columns["eiger_roi"], box.sum(axis=(1, 2)))
    x, y, e = nb.data(s, y=name, mon="")
    assert np.allclose(e, np.sqrt(np.maximum(s.columns["eiger_roi"], 1)))
    nb.pad_roi(s, center=(5, 5), width=(4, 2))
    assert np.allclose(s.columns["eiger_roi"], stack[:, 4:6, 3:7].sum(axis=(1, 2)))
    assert nb.pad_show(s, 1) is not None
    rows = nb.batch(str(tmp_path), [1], n=1, pad_roi=dict(center=(20, 15), width=20), mon="")
    rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert rows[0]["roi"].startswith("PAD x 20") and "error" not in rows[0]
    short = tmp_path / "short"
    short.mkdir()
    m2 = _scan_with_files(short, 1, 4, [("eiger", "eiger/scan_000001.h5",
                                         np.ones((5, 40, 50), np.int32))])
    s2 = read_folder_file(m2)[0]
    with pytest.raises(ValueError, match="5 frames but"):
        nb.pad_roi(s2)
    vdir = tmp_path / "v"
    vdir.mkdir()
    vm, _ = _spectra_scan(vdir, 7, 6, 4)
    sv = read_folder_file(vm)[0]
    name = nb.vortex_roi(sv, band=(1.98, 2.03), elements="1,3", deadtime=False)
    assert name == "vortex_roi"
    assert np.allclose(sv.columns[name], (5 + 10) + (5 + 30))
    nb.vortex_roi(sv)  # default band: the tallest line
    assert sv.columns[name][0] == sum(5 + 10 * (k + 1) for k in range(4)) + 25 * 4
    assert nb.vortex_show(sv, band=(1.98, 2.03)) is not None
    # data operations
    a, b, c = (nb.load(EXAMPLE_H5, k) for k in (3, 4, 5))
    xa, ya, ea = nb.data(a)
    xd, yd, ed = nb.data(a, other=b, op="-")
    ref = dataops.combine((xa, ya, ea), nb.data(b), "subtract")
    assert np.allclose(yd, ref[1]) and np.allclose(ed, ref[2])
    xm, ym, em = nb.data(a, average=[b, c])
    ref = dataops.average_scans([nb.data(a), nb.data(b), nb.data(c)])
    assert np.allclose(ym, ref[1])
    xt, yt, et = nb.data(a, yexpr="y*1000", xexpr="x-30", avg=40, xmin=-1, xmax=1)
    ref = dataops.average(*dataops.transform(xa, ya, ea, "x-30", "y*1000"), 40)
    sel = (ref[0] >= -1) & (ref[0] <= 1)
    assert np.allclose(yt, ref[1][sel]) and xt.max() <= 1
    with pytest.raises(ValueError, match="op"):
        nb.data(a, other=b, op="%")


def test_nb_parameter_files_shared_with_window(tmp_path, monkeypatch):
    """Fit.save writes the window's parameter file (fixed, limits, constraints kept):
    nb.load_params / fit(params=) / batch(start=path) read it back, the window's
    Load parameters reads it, and a file saved by the window starts an nb fit."""
    import json

    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core, nb
    from pydiffit.gui_qt import make_app

    monkeypatch.setattr(core, "save_settings", lambda s: None)
    s = nb.load(EXAMPLE_H5, 3)
    x, y, e = nb.data(s)
    f = nb.fit(x, y, e, "gauss", n=2)
    f.set("p2_hwhm", expr="p1_hwhm").set("p1_center", min=29.9, max=30.2)
    f.refit(fix=["bg1"], bg1=0.0)
    path = f.save(tmp_path / "p.json", columns=("data/two_theta", "data/detector",
                                                 "data/monitor", None))
    model, p = nb.load_params(path)
    assert model.peaks == ["gauss", "gauss"] and model.xl == pytest.approx(f.model.xl)
    assert p["p2_hwhm"].expr == "p1_hwhm" and not p["bg1"].vary and p["p1_center"].max == 30.2
    assert p["p1_center"].value == pytest.approx(f.values["p1_center"])
    g = nb.fit(*nb.data(nb.load(EXAMPLE_H5, 4)), params=path)
    assert g.ok and g.params["p2_hwhm"].expr == "p1_hwhm" and g.values["bg1"] == 0.0
    assert nb.fit(x, y, e, params=f).values["p1_center"] == pytest.approx(f.values["p1_center"])
    rows = nb.batch(EXAMPLE_H5, "1-3", start=str(path), chain=True)
    rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert all(r["ok"] for r in rows)
    w = make_app()
    try:
        w.load_params(str(path))
        assert w.model.peaks == ["gauss", "gauss"] and w.params["p2_hwhm"].expr == "p1_hwhm"
        assert w.params["p1_center"].value == pytest.approx(f.values["p1_center"])
        w.params["p1_hwhm"].value = 0.123
        st = w.state_dict()
        with open(tmp_path / "w.json", "w") as fh:
            json.dump(st, fh)
    finally:
        w.close()
    m2, p2 = nb.load_params(tmp_path / "w.json")
    assert p2["p1_hwhm"].value == 0.123 and p2["p2_hwhm"].expr == "p1_hwhm"
    with open(tmp_path / "proc.json", "w") as fh:
        json.dump({"pydiffit_procedure": 1, "model": st}, fh)
    assert nb.load_params(tmp_path / "proc.json")[1]["p1_hwhm"].value == 0.123


def test_nb_scans_selection_and_short_table(tmp_path, monkeypatch):
    """nb.count / numbers from the file names of a folder (nothing read); nb.scans
    with a range, first=, last= reads only those files (a scan without data is left
    out, the folder is never read whole); a long table prints its ends only."""
    from pydiffit import nb, readers

    for k in range(1, 31):
        _bluesky_file(tmp_path / f"scan_{k:06d}_master.hdf", "huber_euler_mu", 11, 10.0 + k,
                      with_data=k != 5)
    folder = str(tmp_path)
    assert nb.count(folder) == 30 and nb.numbers(folder)[:3] == [1, 2, 3]
    monkeypatch.setattr(nb, "_scans", lambda p: pytest.fail("whole folder read"))
    rows = list(nb.scans(folder, last=3))
    assert [r["number"] for r in rows] == [28, 29, 30]
    rows = list(nb.scans(folder, "3-7"))
    assert [r["number"] for r in rows] == [3, 4, 6, 7]  # 5 has no data yet
    rows = list(nb.scans(folder, first=2, last=1))
    assert [r["number"] for r in rows] == [1, 2, 30]
    with pytest.raises(ValueError, match="not found"):
        nb.load(folder, 99)
    long = nb.Rows([{"number": k, "name": f"s{k}"} for k in range(50)])
    text = repr(long)
    assert "[50 rows]" in text and "..." in text and len(text.splitlines()) == 23
    assert "s25" not in text and "s49" in text
    assert len(repr(nb.Rows(long[:5])).splitlines()) == 6


def test_nb_clear_background_only_and_function_list(capsys):
    """f.clear() removes all peaks and keeps the background; peaks=None fits the
    background alone; add() builds the model again; nb.functions() lists every
    public function and Fit method it names."""
    from pydiffit import nb

    x, y, e = nb.data(nb.load(EXAMPLE_H5, 3))
    f = nb.fit(x, y, e, n=2)
    bg0 = f.values["bg0"]
    f.clear()
    assert f.model.peaks == [] and list(f.values) == ["bg0", "bg1"] and f.values["bg0"] == bg0
    f.add("gauss", 30.06).add("lorentz", 31.1)
    assert f.ok and f.model.peaks == ["gauss", "lorentz"]
    g = nb.fit(x, y, e, peaks=None)
    assert g.ok and g.model.peaks == [] and "pk type" in g.report()
    g.add("gauss", 30.06)
    assert g.values["p1_center"] == pytest.approx(30.06, abs=0.01)
    nb.functions()
    text = capsys.readouterr().out
    public = [n for n in dir(nb) if callable(getattr(nb, n)) and not n.startswith("_")
              and getattr(getattr(nb, n), "__module__", "") == "pydiffit.nb"
              and n not in ("Fit", "Rows", "start_values", "average_points")]
    assert all(f"nb.{n}(" in text for n in public), public
    for m in ("report", "plot", "add", "add_component", "remove", "clear", "set", "refit",
              "save", "row", "curve", "components"):
        assert f"f.{m}(" in text


def test_nb_estimate_start_values_only():
    """nb.estimate: start values as the Estimate button (n = 0 as found, n = 1 the
    strongest), not fitted until refit(); the report says so."""
    from pydiffit import nb

    x, y, e = nb.data(nb.load(EXAMPLE_H5, 3))
    f0 = nb.estimate(x, y, e, "gauss")
    assert f0.model.peaks == ["gauss", "gauss"] and f0.result is None and not f0.ok
    assert "not fitted" in f0.report()
    f1 = nb.estimate(x, y, e, "lorentz", n=1)
    assert f1.model.peaks == ["lorentz"]
    assert f1.values["p1_center"] == pytest.approx(30.06, abs=0.05)
    start = f1.values["p1_center"]
    f1.refit()
    assert f1.ok and f1.values["p1_center"] != start and "chi2_red" in f1.report()


def test_nb_summation_and_negative_peak():
    """nb.summation = models.summation in the range (the SUM button), close to the
    fitted integral; batch_summation one row per scan; in the difference of two
    scans a peak added at the dip starts and stays negative (add, at=)."""
    import matplotlib
    matplotlib.use("Agg")
    from pydiffit import nb
    from pydiffit.models import summation

    s3, s4 = nb.load(EXAMPLE_H5, 3), nb.load(EXAMPLE_H5, 4)
    x, y, e = nb.data(s3)
    r = nb.summation(x, y, e, 5, 5, xmin=29.5, xmax=30.7, plot=True)
    m = (x >= 29.5) & (x <= 30.7)
    assert r["su_integral"] == pytest.approx(summation(x[m], y[m], e[m], 5, 5)[0])
    f = nb.fit(x, y, e, n=2)
    assert r["su_integral"] == pytest.approx(f.integrals[0][0], rel=0.03)
    rows = nb.batch_summation(EXAMPLE_H5, "1-4", 5, 5, xmin=29.5, xmax=30.7)
    rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert [r["scan"] for r in rows] == [1, 2, 3, 4] and all(r["ok"] for r in rows)
    assert rows[2]["su_integral"] == pytest.approx(r["su_integral"])
    with pytest.raises(ValueError, match="summation"):
        nb.summation(x[:8], y[:8], e[:8], 5, 5)
    xd, yd, ed = nb.data(s3, other=s4, op="-", xmin=29.6, xmax=30.6)
    f = nb.fit(xd, yd, ed, n=1)
    f.add("gauss", 30.17, fit=False)
    assert f.params["p2_height"].value < 0
    f.refit()
    assert f.values["p1_height"] > 0 > f.values["p2_height"]
    assert f.values["p2_center"] == pytest.approx(30.14, abs=0.03)
    g = nb.fit(xd, yd, ed, at=[30.0, 30.17])
    assert g.values["p2_height"] == pytest.approx(f.values["p2_height"], rel=0.01)


def test_nb_plot_results_result_data_load_results(tmp_path, monkeypatch):
    """plot_results: panels per quantity, single and normalized layouts, wildcards,
    a comparison of two runs, where=; result_data gives the good rows sorted in x,
    to fit (the order parameter of the example series vanishes near 90 K); batch rows
    carry the column means and the intensity; load_results reads a window batch file."""
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from pydiffit import nb

    rows = nb.batch(EXAMPLE_H5, "1-10", "gauss", n=2)
    rl = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert "<data/temperature>" in rl[0] and rl[0]["intensity"] == pytest.approx(
        rl[0]["p1_integral"] + rl[0]["p2_integral"])
    axes = nb.plot_results(rows, y=["p*_center", "p*_hwhm"])
    assert len(axes) == 2 and len(axes[0].get_legend().get_texts()) == 2
    assert axes[1].get_xlabel() == "temperature"
    ax = nb.plot_results(rows, layout="single")
    assert len(ax.get_legend().get_texts()) == 2  # default: the two integrals
    ax = nb.plot_results(rows, y="p1_integral", layout="normalized", where=("temperature", 30, 70))
    assert ax.get_legend() is not None
    s = nb.batch_summation(EXAMPLE_H5, "1-10", 5, 5, xmin=29.5, xmax=30.7)
    ax = nb.plot_results({"fit": rows, "sum": s}, y="intensity", x="scan")
    assert sorted(t.get_text() for t in ax.get_legend().get_texts()) == [
        "intensity [fit]", "intensity [sum]"]
    with pytest.raises(ValueError, match="no such column"):
        nb.plot_results(rows, y="p9_center")
    plt.close("all")
    x, y, e = nb.result_data(rows, "p1_integral")
    assert list(x) == sorted(x) and len(x) == 10 and np.all(e > 0)
    x2, _, _ = nb.result_data(rows, "p1_integral", where=("temperature", None, 50))
    assert list(x2) == [10, 20, 30, 40, 50]
    f = nb.fit(x, y, e, peaks="powerbelow", bg=0)
    assert f.ok and 85 < f.values["p1_center"] < 100
    # a batch results file as the window writes it (Save results)
    raw = [dict(r, scan_number=r["scan"], scan=r["name"], _state={"peaks": r["peaks"].split()})
           for r in rl]
    path = tmp_path / "x_batch.json"
    with open(path, "w") as fh:
        json.dump({"pydiffit_batch": 1, "rows": raw}, fh, default=float)
    back = nb.load_results(path)
    back = back.to_dict("records") if hasattr(back, "to_dict") else back
    assert [r["scan"] for r in back] == list(range(1, 11))
    assert back[3]["p1_center"] == pytest.approx(rl[3]["p1_center"])
    with pytest.raises(ValueError, match="not a pydiffit batch"):
        (tmp_path / "bad.json").write_text("{}")
        nb.load_results(tmp_path / "bad.json")


# ---------------------------------------------------------------- ROIs 2-4
def test_roi_sums_many_reads_once_and_matches_roi_sums(tmp_path):
    from pydiffit.images import ImageStack

    _, images, _ = _master_with_images(tmp_path, n=3, ny=40, nx=50)
    stack = ImageStack(images)
    boxes = [(5, 5, 4, 4), (45, 35, 6, 6), (25, 20, 50, 40), (-100, -100, 3, 3)]
    many = stack.roi_sums_many(boxes)
    for b, got in zip(boxes, many):
        assert np.array_equal(got, stack.roi_sums(*b)), b
    assert not many[3].any()          # off the detector: zeros, not an error
    stack.close()


def test_image_window_rois_2_to_4_are_columns_with_use_pad_roi(monkeypatch, tmp_path):
    """Placed in the window, held by the main window, summed beside ROI 1 for
    every scan shown -- to fit or to normalise by."""
    pytest.importorskip("pyqtgraph")
    folder = _roi_folder(tmp_path, frames=(1, 2), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    w.extra_rois = w.read_extra_rois(None)   # not whatever ~/.pydiffit.json holds
    try:
        w.open_images()
        win = w.image_window
        # ROI 1's centre (the beam), 30 / 40 / 50 wide, off (50 high is more
        # than this 40-pixel detector: the box stops at its edge)
        assert [win.extra_values(k) for k in range(3)] == \
            [(25, 20, 30, 30), (25, 20, 40, 40), (25, 20, 50, 40)]
        assert w.extra_roi("pad", 2)[1] == [25.0, 20.0, 50.0, 50.0]
        assert not any(ex["on"].isChecked() for ex in win.extras)
        assert not any(ex["roi"].isVisible() for ex in win.extras)   # not drawn either

        sp = win.extras[0]["sp"]
        sp["cx"].setValue(10)
        sp["w"].setValue(6)
        win.extras[0]["on"].setChecked(True)
        assert win.extras[0]["roi"].isVisible() and not win.extras[1]["roi"].isVisible()
        assert w.extra_roi("pad", 0) == (True, [10.0, 20.0, 6.0, 30.0])
        assert w.roi_box() == (25.0, 20.0, 20.0, 20.0)       # ROI 1 untouched
        assert w.settings["extra_rois"]["pad"][0]["on"] is True

        win.extras[0]["roi"].setPos([30.0, 2.0])             # dragged
        win.extra_from_rect(0)
        assert w.extra_roi("pad", 0)[1] == [33.0, 17.0, 6.0, 30.0]

        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        assert w.cb["y"].get() == "eiger_roi"
        assert np.array_equal(w.scan.columns["eiger_roi2"], win.stack.roi_sums(33, 17, 6, 30))
        assert "eiger_roi2_err" in w.scan.columns
        assert "eiger_roi3" not in w.scan.columns            # not ticked

        w.cb["mon"].set("eiger_roi2")                        # normalise by ROI 2
        w.column_chosen("mon")
        w.show_scan_index(1)
        assert "eiger_roi2" in w.scan.columns
        assert w.cb["mon"].get() == "eiger_roi2"
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_background_subtracted_leaves_out_what_overlaps_roi_1(tmp_path):
    """BG: counts per pixel of the BG boxes, without their part inside ROI 1,
    pooled, times ROI 1's pixels; Poisson errors of both."""
    from pydiffit.images import ImageStack, background_subtracted

    _, images, _ = _master_with_images(tmp_path, n=4)
    st = ImageStack(images)
    roi, frame, beside = (25, 20, 10, 10), (25, 20, 20, 20), (5, 5, 4, 6)
    s1 = st.roi_sums(*roi)
    ring = st.roi_sums(*frame) - s1                    # 400 - 100 pixels around ROI 1
    sums, err = background_subtracted(st, roi, [frame])
    assert np.allclose(sums, s1 - 100 / 300 * ring)
    assert np.allclose(err, np.sqrt(s1 + (100 / 300) ** 2 * ring))
    # two boxes are pooled: their counts over their pixels
    other = st.roi_sums(*beside)
    sums, _ = background_subtracted(st, roi, [frame, beside])
    assert np.allclose(sums, s1 - 100 * (ring + other) / (300 + 24))
    # a box inside ROI 1 has nothing left to give: ROI 1 as it is
    sums, err = background_subtracted(st, roi, [(25, 20, 4, 4)])
    assert np.allclose(sums, s1) and np.allclose(err, np.sqrt(s1))
    st.close()


def test_bg_tick_subtracts_a_roi_from_roi_1(monkeypatch, tmp_path):
    """Image window: BG on ROI 2 ticks it, and ROI 1 -- 'use PAD ROI', Add
    column, the batch note -- is less its background; unticking ROI 2 ends it."""
    pytest.importorskip("pyqtgraph")
    from pydiffit.images import background_subtracted

    folder = _roi_folder(tmp_path, frames=(1, 2), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        w.open_images()
        win = w.image_window
        w.var_use_roi.set(True)
        w.roi_changed(retake_y=True)
        plain = np.array(w.scan.columns["eiger_roi"])
        win.extras[0]["bg"].setChecked(True)               # ROI 2: 30 x 30 on ROI 1
        assert win.extras[0]["on"].isChecked() and w.extra_roi("pad", 0)[0]
        assert w.settings["extra_rois"]["pad"][0]["bg"] is True
        want, err = background_subtracted(win.stack, w.roi_box(), [w.extra_roi("pad", 0)[1]])
        assert np.allclose(w.scan.columns["eiger_roi"], want)   # re-summed at once
        assert np.allclose(w.scan.columns["eiger_roi_err"], err)
        assert not np.allclose(want, plain)
        assert "eiger_roi2" in w.scan.columns                   # its own column too
        assert w.roi_note().endswith(" - BG ROI 2")
        name = win.add_column()
        assert np.allclose(w.scan.columns["eiger_roi1_a"], want)
        assert "less BG" in win.status.text() or "BG ROI 2" in win.status.text()
        assert name is None or name == "eiger_roi1_a"
        w.cb["mon"].set("eiger_roi2")                      # normalised by ROI 2
        w.column_chosen("mon")
        win.extras[0]["on"].setChecked(False)              # unticking the ROI ends BG
        assert not win.extras[0]["bg"].isChecked() and not w.extra_roi_bg("pad", 0)
        assert np.allclose(w.scan.columns["eiger_roi"], plain)
        # and its column goes, which no longer follows the ROI; so does the monitor
        assert "eiger_roi2" not in w.scan.columns and "eiger_roi2_err" not in w.scan.columns
        assert w.cb["mon"].get() != "eiger_roi2"
        win.extras[0]["on"].setChecked(True)               # back with the tick
        assert "eiger_roi2" in w.scan.columns
        w.show_scan_index(1)                               # on another scan too
        assert "eiger_roi2" in w.scan.columns
        w.var_use_roi.set(False)                           # 'use PAD ROI' off: all go
        for scan in w.scans[:2]:
            assert not {"eiger_roi", "eiger_roi2"} & set(scan.columns)
        assert "eiger_roi1_a" in w.scans[0].columns        # but not the one added by hand
        assert w.cb["y"].get() == w.scan.default_y
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_reset_roi_resets_the_ticked_rois_2_to_4(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    folder = _roi_folder(tmp_path, frames=(1,), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        w.open_images()
        win = w.image_window
        w.set_extra_roi("pad", 0, on=True, values=(5, 6, 7, 8))
        w.set_extra_roi("pad", 1, on=False, values=(9, 9, 9, 9))
        w.extra_rois_changed("pad")
        assert win.extra_values(0) == (5, 6, 7, 8)           # the window follows
        w.reset_roi()
        assert w.roi_box() == (25.0, 20.0, 20.0, 20.0)
        assert w.extra_roi("pad", 0) == (True, [25.0, 20.0, 30.0, 30.0])
        assert w.extra_roi("pad", 1) == (False, [9.0, 9.0, 9.0, 9.0])  # not ticked: kept
        assert win.extra_values(0) == (25, 20, 30, 30)
    finally:
        if w.image_window is not None:
            w.image_window.close()
        w.close()


def test_spectra_window_bands_2_to_4_are_columns_with_use_vortex_roi(monkeypatch, tmp_path):
    pytest.importorskip("pyqtgraph")
    _spectra_scan(tmp_path, 1, 21, 4, dt=[1.5, 1.0, 1.0, 1.0])
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        w.var_vortex_lo.set("1.98"); w.var_vortex_hi.set("2.03"); w.var_vortex_el.set("1,2")
        w.open_spectra()
        sw = w.spectra_window
        # ROI 1's centre, 1.5x / 2x / 2.5x as wide
        assert sw.extra_band(0) == pytest.approx((2.005 - 0.0375, 2.005 + 0.0375), abs=1e-3)
        assert not any(e["on"].isChecked() or e["band"].isVisible() for e in sw.extras)
        ex = sw.extras[0]
        ex["lo"].setValue(0.5)
        ex["hi"].setValue(1.5)
        ex["on"].setChecked(True)
        assert w.extra_roi("vortex", 0) == (True, [0.5, 1.5])
        assert w.vortex_band() == pytest.approx((1.98, 2.03))  # ROI 1 untouched

        w.var_use_vortex.set(True)
        w.vortex_changed(retake_y=True)
        assert w.cb["y"].get() == "vortex_roi"
        b0, b1 = sw.cube.bin_range(0.5, 1.5, sw.gain.value())
        raw = sw.cube.data()[:, :2, b0:b1].sum(axis=2)        # elements 1, 2: shared ticks
        assert np.allclose(w.scan.columns["vortex_roi2"], raw[:, 0] * 1.5 + raw[:, 1])
    finally:
        if w.spectra_window is not None:
            w.spectra_window.close()
        w.close()


def test_rois_2_to_4_are_kept_with_session_and_procedure(monkeypatch, tmp_path):
    import json

    folder = _roi_folder(tmp_path, frames=(1,), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        w.set_extra_roi("pad", 2, values=(1, 2, 3, 4), bg=True)   # BG ticks it
        w.set_extra_roi("vortex", 1, on=True, values=(1.0, 2.0))
        saved = json.loads(json.dumps(w.session_dict()["extra_rois"]))
        assert w.procedure_dict()["extra_rois"]["pad"][2] == \
            {"on": True, "v": [1, 2, 3, 4], "bg": True}
        w.extra_rois = w.read_extra_rois(None)
        w.restore_extra_rois(saved)
        assert w.extra_roi("pad", 2) == (True, [1.0, 2.0, 3.0, 4.0])
        assert w.extra_roi_bg("pad", 2) and w.background_boxes() == ((1.0, 2.0, 3.0, 4.0),)
        assert w.extra_roi("vortex", 1) == (True, [1.0, 2.0])
        w.restore_extra_rois(None)                           # an older session: kept
        assert w.extra_roi("pad", 2)[0] is True
        # malformed settings are taken as unset, not as an error
        bad = w.read_extra_rois({"pad": [{"on": True, "v": [1, 2]}, "x"], "vortex": 3})
        assert bad["pad"][0] == {"on": True, "v": None, "bg": False}
        assert bad["vortex"][0]["v"] is None
    finally:
        w.close()


def test_nb_rois_2_to_4(tmp_path):
    """roi=2..4 makes eiger_roi2 .. / vortex_roi2 .. beside ROI 1, which is
    unchanged; a batch can make several and normalise by one."""
    import matplotlib
    matplotlib.use("Agg")
    from pydiffit import nb
    from pydiffit.readers import read_folder_file

    master, _, stack = _master_with_images(tmp_path, n=5, beam=(20, 15))
    s = read_folder_file(master)[0]
    assert nb.pad_roi(s) == "eiger_roi"                      # default as before
    first = np.array(s.columns["eiger_roi"])
    assert nb.pad_roi(s, center=(5, 5), width=(4, 2), roi=2) == "eiger_roi2"
    assert np.allclose(s.columns["eiger_roi2"], stack[:, 4:6, 3:7].sum(axis=(1, 2)))
    assert np.array_equal(s.columns["eiger_roi"], first)     # ROI 1 left alone
    assert "eiger_roi2_err" in s.columns and s.meta["roi2"].startswith("PAD x 5 y 5")
    assert s.meta["roi"].startswith("PAD x 20 y 15")
    with pytest.raises(ValueError, match="1 to 4"):
        nb.pad_roi(s, roi=5)
    assert nb.pad_show(s, 1, rois=[30, ((5, 5), 4)]) is not None
    rows = nb.batch(str(tmp_path), [1], n=1, mon="eiger_roi2",
                    pad_roi=[dict(width=20), dict(width=40, roi=2)])
    rows = rows.to_dict("records") if hasattr(rows, "to_dict") else rows
    assert rows[0]["roi"].startswith("PAD x 20") and "error" not in rows[0]

    vdir = tmp_path / "v"
    vdir.mkdir()
    vm, _ = _spectra_scan(vdir, 7, 6, 4)
    sv = read_folder_file(vm)[0]
    assert nb.vortex_roi(sv, band=(1.98, 2.03), elements="1,3", deadtime=False) == "vortex_roi"
    assert nb.vortex_roi(sv, band=(0.5, 1.5), elements="1", deadtime=False,
                         roi=3) == "vortex_roi3"
    assert np.allclose(sv.columns["vortex_roi"], (5 + 10) + (5 + 30))   # unchanged
    assert np.allclose(sv.columns["vortex_roi3"], 100)       # 100 bins of 1 count
    assert nb.vortex_show(sv, band=(1.98, 2.03), bands=[(0.5, 1.5)]) is not None


def test_unticking_use_pad_roi_brings_back_y_and_monitor(monkeypatch, tmp_path):
    """Switched off, the ROI leaves Y, monitor and error as they were before it
    was switched on -- not on eiger_roi / eiger_roi2."""
    folder = _roi_folder(tmp_path, frames=(1, 2), plain=())
    w = _qt_app(monkeypatch, folder, scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        own = {k: w.cb[k].get() for k in ("y", "mon", "err")}
        w.var_use_roi.set(True)
        w.set_extra_roi("pad", 0, on=True)
        w.extra_rois_changed("pad")
        assert w.cb["y"].get() == "eiger_roi"
        w.cb["mon"].set("eiger_roi2")                 # normalised by ROI 2, by hand
        w.column_chosen("mon")
        w.show_scan_index(1)
        w.var_use_roi.set(False)
        assert {k: w.cb[k].get() for k in ("y", "mon", "err")} == own
        assert "mon" not in w.user_cols

        # a column picked by hand before comes back as that column
        labels = w.cb["y"]["values"]
        mine = next(c for c in labels if c not in (own["y"], "eiger_roi", "eiger_roi2")
                    and not c.endswith("_err"))
        w.cb["y"].set(mine)
        w.column_chosen("y")
        w.var_use_roi.set(True)
        assert w.cb["y"].get() == "eiger_roi"
        w.var_use_roi.set(False)
        assert w.cb["y"].get() == mine and "y" in w.user_cols
    finally:
        w.close()


def test_unticking_use_vortex_roi_brings_back_y_and_monitor(monkeypatch, tmp_path):
    _spectra_scan(tmp_path, 1, 21, 4)
    w = _qt_app(monkeypatch, str(tmp_path), scans=(0,))
    w.extra_rois = w.read_extra_rois(None)
    try:
        own = {k: w.cb[k].get() for k in ("y", "mon", "err")}
        w.var_vortex_lo.set("1.98"); w.var_vortex_hi.set("2.03")
        w.var_use_vortex.set(True)
        w.set_extra_roi("vortex", 0, on=True, values=(0.5, 1.5))
        w.extra_rois_changed("vortex")
        assert w.cb["y"].get() == "vortex_roi"
        w.cb["mon"].set("vortex_roi2")
        w.column_chosen("mon")
        w.var_use_roi.set(True)                       # PAD instead: still an ROI in use
        w.var_use_roi.set(False)                      # now none
        assert {k: w.cb[k].get() for k in ("y", "mon", "err")} == own
    finally:
        w.close()


def test_marked_scans_are_drawn_again_after_a_batch_run(monkeypatch):
    """A batch run shows one scan at a time and puts the marking back at the
    end without showing a scan anew: the overlay has to be rebuilt then."""
    w = _qt_app(monkeypatch, EXAMPLE, scans=(0, 4))
    try:
        w.var_show_marked.set(True)
        w.select_range("1,5")
        assert len(w.shown_overlay()) == 4
        w.estimate(n=1)
        w.run_batch(list(range(5)), [(i, []) for i in range(5)], w.BATCH_START[0])
        assert len(w.lst.curselection()) == 5 and len(w.shown_overlay()) == 4
        w.select_range("1,5")
        w.batch_summation([(i, []) for i in range(5)], (5, 5))
        assert len(w.shown_overlay()) == 4
        w.select_range("1,5")
        w.run_global(list(range(5)), [(i, []) for i in range(5)], "p*_hwhm")
        assert len(w.shown_overlay()) == 4
    finally:
        w.close()


def test_marked_scans_left_out_of_the_overlay_are_named(monkeypatch):
    """A marked scan without the shown columns (a temperature loop among theta
    scans) cannot be drawn; the status bar says which and why."""
    w = _qt_app(monkeypatch, EXAMPLE, scans=(0, 4))
    try:
        w.var_show_marked.set(True)
        w.select_range("1,5")
        xc = w.current_columns()[0]
        del w.scans[2].columns[xc]
        w.select_range("1,5")
        assert len(w.shown_overlay()) == 3
        msg = w.statusBar().currentMessage()
        assert "1 marked scan not drawn" in msg and f"no column {xc}" in msg
        assert w.scans[2].name.split()[0] in msg
    finally:
        w.close()


# ---------------------------------------------------------------- Bluesky database
class _FakeCollection:
    """The bit of a pymongo collection pydiffit.database uses: find with equality,
    $in and $gt, a projection and a sort."""

    def __init__(self, docs, database=None):
        self.docs, self.database = docs, database

    @staticmethod
    def _match(doc, query):
        for k, want in query.items():
            v = doc.get(k)
            if isinstance(want, dict):
                if "$in" in want and v not in want["$in"]:
                    return False
                for op, ok in (("$gt", lambda a, b: a > b), ("$gte", lambda a, b: a >= b),
                               ("$lt", lambda a, b: a < b)):
                    if op in want and not (v is not None and ok(v, want[op])):
                        return False
            elif v != want:
                return False
        return True

    def aggregate(self, pipeline):
        """Only database.file_detectors' pipeline: the external keys' detectors."""
        docs = self.find(pipeline[0]["$match"])
        return [{"run_start": d["run_start"],
                 "ext": [v["object_name"] for v in d.get("data_keys", {}).values()
                         if v.get("external")]} for d in docs]

    def count_documents(self, query):
        return len(self.find(query))

    def find_one(self, query, projection=None):
        got = self.find(query)
        return got[0] if got else None

    def find(self, query, projection=None, sort=None):
        out = [d for d in self.docs if self._match(d, query)]
        if sort:
            out.sort(key=lambda d: d.get(sort[0][0]))
        return [dict(d) for d in out]


class _FakeDB(dict):
    def __getitem__(self, k):
        return self.setdefault(k, _FakeCollection([], self))


def _fake_run(db, k, path="/gdata/x/exp_26-3/data/lineup", ended=True, npts=11):
    uid = f"run{k}"
    start = {"uid": uid, "time": 1000.0 + k, "scan_id": k, "plan_name": "scan",
             "motors": ["energy"], "detectors": ["scaler1"], "num_points": npts,
             "hints": {"dimensions": [[["energy"], "primary"]], "detectors": ["I0"],
                       "monitor": "Time"},
             "master_file_path": f"{path}/scan_{k:06d}_master.hdf",
             "experiment_name": "exp_26-3", "experiment_path": path, "sample": "Fe"}
    db["run_start"].docs.append(start)
    db["event_descriptor"].docs += [{"uid": f"{uid}p", "run_start": uid, "name": "primary",
                                     "data_keys": {
                                         "energy": {"object_name": "energy"},
                                         "lamb_image": {"object_name": "lamb",
                                                        "external": "FILESTORE:"}}},
                                    {"uid": f"{uid}b", "run_start": uid, "name": "baseline"}]
    x = np.linspace(7.0, 7.1, npts)
    for i, e in enumerate(x):
        db["event"].docs.append({"descriptor": f"{uid}p", "seq_num": i + 1, "time": 2000.0 + i,
                                 "data": {"energy": e, "I0": 100 + 1e4 * np.exp(
                                     -((e - 7.05) / 0.01) ** 2), "lamb_image": "ref/0",
                                          "label": "text", "busy": False}})
    for i, t in enumerate((10.0, 10.4)):
        db["event"].docs.append({"descriptor": f"{uid}b", "seq_num": i + 1, "time": 3000.0 + i,
                                 "data": {"lakeshore_temp": t, "energy_setpoint": 7.0}})
    if ended:
        db["run_stop"].docs.append({"run_start": uid, "exit_status": "success",
                                    "num_events": {"primary": npts, "baseline": 2}})
    return start


class _FakeTiledValues(list):
    def first(self):
        return self[0]


class _FakeTiledStream:
    def __init__(self, descs, events):
        self.metadata = {"descriptors": descs}
        self.events = events

    def read(self):
        import xarray as xr

        keys = list(dict.fromkeys(k for ev in self.events for k in ev["data"]))
        return xr.Dataset({k: ("time", [ev["data"].get(k) for ev in self.events])
                           for k in keys})


class _FakeTiledRun:
    def __init__(self, start, stop, streams):
        self.metadata = {"start": start, "stop": stop}
        self.streams = streams

    def __getitem__(self, name):
        return self.streams[name]


class _FakeTiledNode:
    """A tiled catalogue of runs as far as tiledsource uses one: Eq and TimeRange
    searches, distinct, values(), lookup by uid."""

    def __init__(self, runs):
        self.runs = sorted(runs, key=lambda r: r.metadata["start"]["time"])

    @classmethod
    def from_db(cls, db):
        runs = []
        for st in db["run_start"].docs:
            uid = st["uid"]
            stop = next((d for d in db["run_stop"].docs if d["run_start"] == uid), None)
            streams = {}
            for d in db["event_descriptor"].docs:
                if d["run_start"] == uid:
                    evs = sorted((e for e in db["event"].docs if e["descriptor"] == d["uid"]),
                                 key=lambda e: e["time"])
                    streams[d["name"]] = _FakeTiledStream([d], evs)
            runs.append(_FakeTiledRun(dict(st), stop, streams))
        return cls(runs)

    def search(self, q):
        def ok(run):
            st = run.metadata["start"]
            if type(q).__name__ == "TimeRange":
                return (q.since is None or st["time"] >= q.since) and \
                    (q.until is None or st["time"] < q.until)
            return st.get(q.key[len("start."):]) == q.value
        return _FakeTiledNode([r for r in self.runs if ok(r)])

    def distinct(self, key, counts=False):
        n = {}
        for r in self.runs:
            v = r.metadata["start"].get(key[len("start."):])
            n[v] = n.get(v, 0) + 1
        return {"metadata": {key: [{"value": v, "count": c} for v, c in n.items()]}}

    def values(self):
        return _FakeTiledValues(self.runs)

    def __getitem__(self, uid):
        for r in self.runs:
            if r.metadata["start"]["uid"] == uid:
                return r
        raise KeyError(uid)


def test_database_from_tiled(monkeypatch):
    """A tiled profile stands in where no catalogue file gives a MongoDB address:
    listed with the catalogues, its experiments and runs read as from MongoDB."""
    pytest.importorskip("tiled.client")
    pytest.importorskip("bluesky_tiled_plugins")
    pytest.importorskip("xarray")
    import tiled.client

    from pydiffit import database, tiledsource

    db = _FakeDB()
    for k in (1, 2):
        _fake_run(db, k)
    _fake_run(db, 3, ended=False, npts=5)
    _fake_run(db, 4, path="/gdata/x/exp_26-3/data/other")
    db["run_start"].docs[-1]["sample"] = "Co"
    cat = _FakeTiledNode.from_db(db)
    monkeypatch.setattr(database, "catalog_files", lambda: [])
    monkeypatch.delenv(database.ENV_URI, raising=False)
    monkeypatch.setattr(tiledsource, "profile_names", lambda: ["polar_tiled"])
    monkeypatch.setattr(tiled.client, "from_profile", lambda name: {"raw": cat})
    assert database.catalog_names() == ["polar_tiled"]
    coll = database.run_starts("polar_tiled")
    assert isinstance(coll, tiledsource.TiledRuns) and coll.cat is cat

    rows = database.experiments(coll)
    assert [(r["path"].rsplit("/", 1)[1], r["runs"]) for r in rows] == [("other", 1),
                                                                        ("lineup", 3)]
    lineup = rows[1]
    assert (lineup["first"], lineup["last"], lineup["scan_lo"], lineup["scan_hi"]) == \
        (1001.0, 1003.0, 1, 3)
    assert lineup["name"] == "exp_26-3" and lineup["samples"] == ["Fe"]
    assert [r["path"] for r in database.experiments(coll, since=1003.5)] == \
        ["/gdata/x/exp_26-3/data/other"]

    scans = database.experiment_scans(coll, lineup["path"])
    assert [s.name for s in scans] == ["scan_000001  scan energy  (11 pts)",
                                       "scan_000002  scan energy  (11 pts)",
                                       "scan_000003  scan energy  (5 pts)  (running)"]
    s = scans[0]
    assert sorted(s.columns) == ["I0", "energy"] and len(s.columns["energy"]) == 11
    assert s.meta["md:lakeshore_temp"] == pytest.approx(10.2)
    assert s.file_detectors == ("lamb",)
    assert scans[2].progress() == (5, None)
    assert [s.uid for s in database.experiment_scans(coll, lineup["path"], since=1001.5)] \
        == ["run2", "run3"]
    cat["run3"].metadata["stop"] = {"run_start": "run3", "exit_status": "success",
                                    "num_events": {"primary": 5}}
    assert list(database.stopped(coll, ["run2", "run3"])) == ["run2", "run3"]
    assert database.experiment_scans(coll, "day:2024-03-05") == []


def test_database_catalog_address(tmp_path, monkeypatch):
    """The address is read from the databroker catalogue by hand (no PyYAML),
    skipping commented lines and stopping at the next entry."""
    from pydiffit import database, tiledsource
    monkeypatch.setattr(tiledsource, "profile_names", lambda: [])

    text = """sources:
  4id_polar:
    args:
      # metadatastore_db: mongodb://old/db
      metadatastore_db: mongodb://u:p@host/4id_polar-bluesky
    driver: bluesky-mongo-normalized-catalog
  other:
    args:
      metadatastore_db: mongodb://elsewhere/db
"""
    assert database.catalog_uri(text) == "mongodb://u:p@host/4id_polar-bluesky"
    assert database.catalog_uri(text, "other") == "mongodb://elsewhere/db"
    assert database.catalog_uri(text, "missing") is None
    assert database.catalog_names_in(text) == ["4id_polar", "other"]
    (tmp_path / "cat.yml").write_text(text)
    monkeypatch.setenv("INTAKE_PATH", str(tmp_path))
    monkeypatch.delenv("PYDIFFIT_MONGO_URI", raising=False)
    assert database.find_uri() == "mongodb://u:p@host/4id_polar-bluesky"
    # this computer's own catalogue files left out
    monkeypatch.setattr(database, "catalog_files", lambda: [str(tmp_path / "cat.yml")])
    assert database.catalog_names() == ["4id_polar", "other"]
    assert database.default_catalog("other") == "other"
    assert database.default_catalog("gone") == "4id_polar"
    monkeypatch.setenv("PYDIFFIT_MONGO_URI", "mongodb://env/db")
    assert database.find_uri() == "mongodb://env/db"
    assert database.catalog_names() == ["PYDIFFIT_MONGO_URI"]


def test_database_runs_without_experiment_by_day():
    """Runs that record no experiment (other beamlines, older runs) are opened
    by the day they were taken."""
    import time as _time

    from pydiffit import database

    db = _FakeDB()
    t0 = _time.mktime(_time.strptime("2024-03-05", "%Y-%m-%d"))
    for k, dt in ((1, 3600.0), (2, 7200.0), (3, 90000.0)):
        s = _fake_run(db, k)
        s["time"] = t0 + dt
        for key in ("experiment_name", "experiment_path", "master_file_path"):
            del s[key]
    _fake_run(db, 4)["time"] = t0 + 4000.0  # with an experiment: not among them
    assert database.day_span("day:2024-03-05") == (t0, pytest.approx(t0 + 86400, abs=3600))
    scans = database.experiment_scans(db["run_start"], "day:2024-03-05")
    assert [s.name for s in scans] == ["scan_000001  scan energy  (11 pts)",
                                       "scan_000002  scan energy  (11 pts)"]
    assert scans[0].path == "db:run1" and len(scans[0].columns["I0"]) == 11


def test_database_runs_as_lazy_scans():
    """Runs are listed from their start documents and named as from their master
    files; the numeric scalars of the primary stream become the columns (image
    references, strings and flags left out), the baseline md: metadata."""
    from pydiffit import database

    db = _FakeDB()
    for k in (1, 2):
        _fake_run(db, k)
    _fake_run(db, 3, ended=False, npts=5)
    _fake_run(db, 4, path="/gdata/x/exp_26-3/data/other")
    _fake_run(db, 6, ended=False)  # cut off: no end, and runs came after it
    db["run_start"].docs[-1]["time"] = 1001.2
    _fake_run(db, 5, ended=False)  # failed before its first point: left out
    db["run_start"].docs[-1]["time"] = 1001.4  # before run3, which may still be going
    db["run_stop"].docs.append({"run_start": "run5", "exit_status": "fail",
                                "num_events": {"baseline": 2}})
    scans = database.experiment_scans(db["run_start"], "/gdata/x/exp_26-3/data/lineup")
    assert [s.name for s in scans] == ["scan_000001  scan energy  (11 pts)",
                                       "scan_000006  scan energy  (11 pts)  (no end recorded)",
                                       "scan_000002  scan energy  (11 pts)",
                                       "scan_000003  scan energy  (5 pts)  (running)"]
    assert scans[1].done and not scans[3].done
    del scans[1]
    s = scans[0]
    assert s._columns is None and s.path.endswith("scan_000001_master.hdf")
    assert sorted(s.columns) == ["I0", "energy"] and len(s.columns["energy"]) == 11
    assert (s.default_x, s.default_y, s.default_mon) == ("energy", "I0", "")
    assert s.meta["md:lakeshore_temp"] == pytest.approx(10.2)
    assert s.meta["md:lakeshore_temp_err"] == pytest.approx(0.2)
    assert "T_lakeshore_temp (baseline)" in s.meta and "md:energy_setpoint" not in s.meta
    assert s.meta["sample"] == "Fe" and s.meta["format"] == "database"
    assert not scans[2].done
    assert s.file_detectors == ("lamb",) and not s.files_here  # /gdata/x: not here
    assert s.detector_kinds() == (False, False)  # images out of reach: no colour
    s.files_here = True
    assert s.detector_kinds() == (True, False)  # no lamb/ folder: as the database says
    newer = database.experiment_scans(db["run_start"], "/gdata/x/exp_26-3/data/lineup",
                                      since=1001.5)
    assert [s.uid for s in newer] == ["run2", "run3"]  # run6 started before
    # the columns in the order of the master file's (by name)
    assert list(s.columns) == sorted(s.columns)


def test_database_colours_from_detector_folders(tmp_path):
    """A run of the database is coloured when its detector file is in the
    detector folder (one listing per folder, no file opened)."""
    from pydiffit import database

    db = _FakeDB()
    path = str(tmp_path)
    for k in (1, 2):
        _fake_run(db, k, path)
    (tmp_path / "lamb").mkdir()
    (tmp_path / "lamb" / "scan_000001.h5").write_bytes(b"")
    s1, s2 = database.experiment_scans(db["run_start"], path)
    assert s1.files_here and s1.detector_file("lamb") == "lamb/scan_000001.h5"
    assert s1.detector_kinds() == (True, False)
    assert s2.detector_kinds() == (False, False)  # its file not there (yet)
    s1.start["detectors_file_relative_path"] = {"lamb": "lamb/other.h5"}
    assert s1.detector_kinds() == (False, False)  # the start document's word wins


def test_database_experiment_in_window(monkeypatch, tmp_path):
    """An experiment whose folder is out of reach opens from the database; fit,
    Reload, Follow new scans (a run added once it has ended, a running one taking
    its final name) and a session saved and opened again all work."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    db = _FakeDB()
    path = str(tmp_path / "gone" / "lineup")  # not on this computer
    for k in (1, 2):
        _fake_run(db, k, path)
    _fake_run(db, 3, path, ended=False)
    w = make_app()
    monkeypatch.setattr(w, "db_collection", lambda catalog=None: db["run_start"])
    try:
        w.open_experiment(path, "exp_26-3")
        assert w.db_source["path"] == path and w.folder_mode
        assert len(w.scans) == 3 and w.scans.index(w.scan) == 2
        w.show_scan_index(1)
        assert w.x is not None and len(w.x) == 11
        w.estimate(quiet=True, n=1)
        res = w.do_fit(quiet=True)
        assert res.success and abs(res.params["p1_center"].value - 7.05) < 1e-3
        w.reload()
        assert len(w.scans) == 3 and w.scans.index(w.scan) == 1
        w.var_follow.set(True)
        w.var_follow_fit.set(True)  # fit + add: only once a run has ended
        w.follow_tick()  # nothing new
        assert w.scans.index(w.scan) == 1
        _fake_run(db, 4, path, ended=False)
        ev4 = [e for e in db["event"].docs if e["descriptor"] == "run4p"]
        db["event"].docs = [e for e in db["event"].docs if e["descriptor"] != "run4p"]
        w.follow_tick()  # a run started: shown at once, before its first point
        assert len(w.scans) == 4 and w.scan is w.scans[3] and w.x is None
        assert "no points yet" in w.status_text() and "fitted and added when it ends" \
            in w.status_text()
        db["event"].docs += ev4[:5]
        w.follow_live()  # the scan shown, point by point
        assert len(w.x) == 5 and w.scans[3].name.endswith("(5/11 pts)  (running)")
        assert w.results_window is None  # not fitted while it goes on
        w.cb["mon"].set("<none>")  # chosen by hand: kept while the run goes on
        w.column_chosen("mon")
        db["event"].docs += ev4[5:]
        w.follow_heartbeat()  # beat 1 of 3: the scan shown only
        assert len(w.x) == 11 and w.cb["mon"].get() == "<none>"
        for uid in ("run3", "run4"):
            db["run_stop"].docs.append({"run_start": uid, "exit_status": "success",
                                        "num_events": {"primary": 11}})
        w.follow_live()  # it has ended: in its final place
        assert [s.name.split()[0] for s in w.scans] == [f"scan_{k:06d}" for k in (1, 2, 3, 4)]
        assert not any("(running)" in s.name for s in w.scans)
        assert w.scans.index(w.scan) == 3 and len(w.x) == 11
        # fitted and added now that it has ended (the newest new scan, as always)
        rows = w.results_window.raw_rows
        assert [r["scan"].split()[0] for r in rows][-1] == "scan_000004"
        assert "added to the batch results" in w.status_text()
        w.var_follow_fit.set(False)
        w.var_follow.set(False)
        w.show_scan_index(1)
        p = tmp_path / "s.json"
        w.save_session(str(p))
        w.db_source = None
        w.scans = []
        w.open_session(str(p))
        assert w.db_source["path"] == path and w.scan.name.startswith("scan_000002")
        assert "not found" not in w.status_text()
    finally:
        w.close()


class _DeadCollection:
    """A run-start collection whose server does not answer."""

    calls = 0

    def __getattr__(self, name):
        def fail(*a, **k):
            type(self).calls += 1
            raise ConnectionError("server not reachable")
        return fail


def test_database_bad_address_is_a_message(monkeypatch):
    """A malformed address gives the RuntimeError the windows show, not a crash."""
    pytest.importorskip("pymongo")
    from pydiffit import database

    monkeypatch.setenv(database.ENV_URI, "mongodb://bad uri:xx/")
    with pytest.raises(RuntimeError, match="could not be read"):
        database.run_starts(database.ENV_URI)


def test_database_down_folder_instead(monkeypatch, tmp_path):
    """The database does not answer but the folder is here: its files are
    opened instead, with a note, no error dialog."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    for k in (1, 2):
        _bluesky_file(tmp_path / f"scan_{k:06d}_master.hdf", "energy", 11, 10.0)
    w = make_app()

    def down(catalog=None):
        raise RuntimeError("The database could not be read: server not reachable")

    monkeypatch.setattr(w, "db_collection", down)
    try:
        w.open_experiment(str(tmp_path), "exp", from_db=True)
        while w.pending_count():
            w._qapp.processEvents()
        assert w.db_source is None and len(w.scans) == 2
        # a day of runs has no folder: the message as before (quiet: the status)
        w.open_experiment("day:2026-12-01", from_db=True, quiet=True)
        assert "server not reachable" in w.status_text()
    finally:
        w.close()


def test_database_follow_backs_off_and_says_why(monkeypatch, tmp_path):
    """Follow leaves a database that stopped answering alone for a while (every
    attempt would freeze the window for the timeout) and tries again after;
    a run whose data could not be read says why, not 'no points yet'."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core, dbsource
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    db = _FakeDB()
    path = str(tmp_path / "gone" / "lineup")
    for k in (1, 2):
        _fake_run(db, k, path)
    w = make_app()
    monkeypatch.setattr(w, "db_collection", lambda catalog=None: db["run_start"])
    now = [1000.0]
    monkeypatch.setattr(dbsource.time, "monotonic", lambda: now[0])
    try:
        w.open_experiment(path, "exp_26-3")
        assert len(w.scans) == 2
        # the shown run read again while the server is gone
        dead = _DeadCollection()
        w.scans[0].db = dead
        w.scans[0].forget()
        w.show_scan_index(0)
        assert "could not be read" in w.status_text() and "no points yet" not in w.status_text()
        assert "Reload tries again" in w.status_text()
        # Follow: the first look fails, then the database is left alone
        tries = []

        def gone(catalog=None):
            tries.append(1)
            raise RuntimeError("The database could not be read: server not reachable")

        monkeypatch.setattr(w, "db_collection", gone)
        w.var_follow.set(True)
        for _ in range(3):
            w.follow_heartbeat()  # the 3rd beat looks for new runs
        assert len(tries) == 1 and "next try in 30 s" in w.status_text()
        for _ in range(9):
            w.follow_heartbeat()
        assert len(tries) == 1 and "not reachable" in w.status_text()
        now[0] += 31
        for _ in range(3):
            w.follow_heartbeat()
        assert len(tries) == 2
        # back again: answered, Follow asks every few seconds as before
        monkeypatch.setattr(w, "db_collection", lambda catalog=None: db["run_start"])
        now[0] += 31
        for _ in range(3):
            w.follow_heartbeat()
        assert not w.db_waiting()
        w.var_follow.set(False)
    finally:
        w.close()


def test_database_runs_bring_the_phase_retarder(monkeypatch):
    """Runs are read with session_state.pr_setup only (not the scan settings), so a
    dichro run of the database knows its helicities as its master file does."""
    from pydiffit import database
    from pydiffit.dichro import pattern

    db = _FakeDB()
    st = _fake_run(db, 1, npts=12)
    st["hints"]["polarization"] = "dichro"
    st["hints"]["detectors"] = ["I0"]
    st["num_points"] = 3
    st["session_state"] = {"pr_setup": {"positioner": "pr2_pzt_localdc"}, "qxscan": {}}
    for i, ev in enumerate(e for e in db["event"].docs if e["descriptor"] == "run1p"):
        ev["data"]["pr2_pzt_localdc"] = 19.7 if i % 4 in (0, 3) else 10.3
    seen = []
    find = db["run_start"].find
    monkeypatch.setattr(db["run_start"], "find",
                        lambda q, proj=None, sort=None: seen.append(proj) or find(q, proj, sort))
    (sc,) = database.experiment_scans(db["run_start"], st["experiment_path"])
    assert seen[0].get(database.SESSION_FIELD) == 1 and "session_state" not in seen[0]
    assert sc.meta["pol_positioner"] == "pr2_pzt_localdc" and pattern(sc) == "+--+"
    x, y, e = get_xy(sc, "energy", "I0", "")
    assert len(x) == 3


def test_prefetch_reads_ahead_and_stops(tmp_path):
    """The masters' first bytes are read in threads ahead of the folder fill;
    a prefetch can be stopped, and a missing file does no harm."""
    from pydiffit import readers

    paths = []
    for k in range(5):
        p = tmp_path / f"scan_{k:06d}_master.hdf"
        p.write_bytes(b"x" * 10000)
        paths.append(str(p))
    assert readers.prefetch(paths[:1]) is None  # one file: read as it comes
    ex = readers.prefetch(paths + [str(tmp_path / "gone.hdf")])
    readers.stop_prefetch(ex)
    readers.stop_prefetch(None)
    ex = readers.prefetch(paths)
    ex.shutdown(wait=True)  # all read without errors
    assert len(readers.read_folder(str(tmp_path))) == 0  # no HDF5: all skipped, no hang


def test_follow_rereads_the_shown_file_when_it_changes(monkeypatch, tmp_path):
    """With Follow new scans the scan shown is read again once its file changed
    on disk (checked every second), as the same scan: the columns picked stay."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    for k in (1, 2):
        _bluesky_file(tmp_path / f"scan_{k:06d}_master.hdf", "huber_euler_mu", 21, 10.0 * k)
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        while w.pending_count():
            w._qapp.processEvents()
        w.show_scan_index(1)
        assert len(w.x) == 21
        w.var_follow.set(True)
        w.follow_live()  # first look: the reference
        w.follow_live()  # unchanged
        assert len(w.x) == 21
        time.sleep(0.01)
        _bluesky_file(tmp_path / "scan_000002_master.hdf", "huber_euler_mu", 41, 20.0)
        w.follow_live()
        assert len(w.x) == 41 and w.scans.index(w.scan) == 1 and len(w.scans) == 2
        w.var_follow.set(False)
    finally:
        w.close()


# ---------------------------------------------------------------- dichro scans
def _dichro_file(path, npts=5, unit=(1, -1, -1, 1), rows=None, positioner=True, track=0.0):
    """A POLAR dichro master: every energy measured as + - - + (or + -), the phase
    retarder's positioner high for + and low for -, its own I0 in every row.
    Returns (energy of each point, P, M) as the rows give them (det / I0)."""
    k = len(unit)
    n = npts * k if rows is None else rows
    E = np.repeat(np.linspace(7.0, 7.1, npts), k)[:n] + RNG.normal(0, 1e-5, n)  # readback
    sign = np.tile(unit, npts)[:n]
    i0 = RNG.uniform(900, 1100, n)
    P_true = np.linspace(0.50, 0.60, npts)
    M_true = P_true - np.linspace(0.01, 0.03, npts)
    ratio = np.where(sign > 0, np.repeat(P_true, k)[:n], np.repeat(M_true, k)[:n])
    with h5py.File(path, "w") as f:
        f.attrs["default"] = "entry"
        e = f.create_group("entry")
        e.attrs["default"] = "data"
        d = e.create_group("data")
        d["energy"] = E
        d["det"] = ratio * i0 * 100
        d["I0"] = i0
        if positioner:
            # track: a retarder angle that follows the energy (pr3_th), its steps
            # between points larger than the helicity offset
            base = 15.0 + track * np.repeat(np.arange(npts), k)[:n]
            d["pr2_pzt_localdc"] = base + np.where(sign > 0, 4.7, -4.7) * (0.01 if track else 1)
        md = e.create_group("instrument/bluesky/metadata")
        md["hints"] = ("detectors:\n- det\ndimensions:\n- !!python/tuple\n  - - energy\n"
                       "  - primary\nmonitor: I0\npolarization: dichro\n"
                       "scan_type: qxscan dichro\n")
        md["session_state"] = ("counters:\n  monitor:\n  - scaler2\npr_setup:\n  offset: x\n"
                               "  oscillate_pzt: true\n  positioner: pr2_pzt_localdc\n"
                               "qxscan:\n  params: {}\n")
        md["plan_name"] = "list_scan"
        md["num_points"] = npts
    return np.linspace(7.0, 7.1, npts), P_true * 100, M_true * 100


def test_dichro_metadata_from_yaml_dict_and_spec_text():
    from pydiffit.dichro import polarization_meta

    yaml = polarization_meta("monitor: hI0\npolarization: dichro\n",
                             "pr_setup:\n  offset: a\n  positioner: pr2_pzt_localdc\n"
                             "qxscan:\n  positioner: wrong\n", 89)
    assert yaml == {"polarization": "dichro", "pol_positioner": "pr2_pzt_localdc",
                    "num_points": 89}
    spec = polarization_meta("#MD hints = {'monitor': 'hI0', 'polarization': 'dichro'}",
                             " {'counters': {}, 'pr_setup': {'positioner': 'pr2_pzt_localdc',"
                             " 'oscillate_pzt': True}, 'qxscan': {'positioner': 'no'}}", " 30")
    assert spec == {"polarization": "dichro", "pol_positioner": "pr2_pzt_localdc",
                    "num_points": 30}
    db = polarization_meta({"polarization": "lockin"}, {"pr_setup": {"positioner": "pr1"}})
    assert db == {"polarization": "lockin", "pol_positioner": "pr1"}
    assert polarization_meta("", None) == {}


def test_dichro_group_size():
    from pydiffit.dichro import group_size

    assert group_size([1, -1, -1, 1] * 3) == 4
    assert group_size([1, -1] * 5) == 2
    assert group_size([1, -1, -1, 1, 1, -1, -1]) == 4  # stopped within a point
    assert group_size([1, -1, -1]) == 4
    assert group_size([1]) is None
    assert group_size([1, -1, -1, 1] * 3, num_points=3) == 4


def test_dichro_xmcd_per_point(tmp_path):
    """P - M (and (P+M)/2, the asymmetry, one helicity) of the rows of each point,
    each row by its own monitor: as Bluesky's live dichro_xmcd / dichro_xas; the
    point at the mean energy of its rows; 'all rows' leaves the scan as it is."""
    from pydiffit.dichro import pattern
    from pydiffit.readers import read_folder

    E, P, M = _dichro_file(tmp_path / "scan_000001_master.hdf")
    (s,) = read_folder(str(tmp_path))
    assert s.meta["polarization"] == "dichro" and pattern(s) == "+--+"
    x, y, e = get_xy(s, "energy", "det", "I0")
    assert len(x) == 5
    assert x == pytest.approx(E, abs=1e-4)
    assert y == pytest.approx(P - M)
    assert np.all(e > 0)
    assert get_xy(s, "energy", "det", "I0", pol="xas")[1] == pytest.approx((P + M) / 2)
    assert get_xy(s, "energy", "det", "I0", pol="asym")[1] == pytest.approx((P - M) / (P + M))
    assert get_xy(s, "energy", "det", "I0", pol="plus")[1] == pytest.approx(P)
    assert get_xy(s, "energy", "det", "I0", pol="minus")[1] == pytest.approx(M)
    xa, ya, ea, counts = get_xy(s, "energy", "det", "I0", pol="all", return_counts=True)
    assert len(xa) == 20 and counts is not None
    assert get_xy(s, "energy", "det", "I0", return_counts=True)[3] is None


def test_dichro_errors_propagated(tmp_path):
    from pydiffit.dichro import combine_helicities

    x = np.array([1.0, 1.0, 1.0, 1.0])
    y = np.array([4.0, 2.0, 1.0, 3.0])
    e = np.array([0.3, 0.4, 0.0, 0.0])
    xm, d, ed = combine_helicities(x, y, e, [1, -1, -1, 1], "xmcd")
    assert d == pytest.approx([3.5 - 1.5])
    assert ed == pytest.approx([np.hypot(0.3 / 2, 0.4 / 2)])
    _, a, ea = combine_helicities(x, y, e, [1, -1, -1, 1], "asym")
    assert a == pytest.approx([2 / 5])
    assert ea == pytest.approx([2 / 25 * np.hypot(1.5 * 0.15, 3.5 * 0.2)])


def test_dichro_incomplete_and_other_patterns(tmp_path):
    """A scan stopped within a point keeps its complete points; + - scans pair
    two rows; without the positioner column a complete scan follows POLAR's
    pattern; lock-in and fixed scans are not touched."""
    from pydiffit.readers import probe_scan_file

    _dichro_file(tmp_path / "a.hdf", npts=5, rows=18)
    s = probe_scan_file(str(tmp_path / "a.hdf"))
    assert len(get_xy(s, "energy", "det", "I0")[0]) == 4
    E, P, M = _dichro_file(tmp_path / "b.hdf", npts=6, unit=(1, -1))
    s = probe_scan_file(str(tmp_path / "b.hdf"))
    assert get_xy(s, "energy", "det", "I0")[1] == pytest.approx(P - M)
    E, P, M = _dichro_file(tmp_path / "c.hdf", npts=5, positioner=False)
    s = probe_scan_file(str(tmp_path / "c.hdf"))
    assert get_xy(s, "energy", "det", "I0")[1] == pytest.approx(P - M)
    _bluesky_file(tmp_path / "d.hdf", "energy", 11, 10.0)
    with h5py.File(tmp_path / "d.hdf", "a") as f:
        md = f["entry/instrument/bluesky/metadata"]
        hints = md["hints"][()].decode() + "polarization: lockin\n"
        del md["hints"]
        md["hints"] = hints
    s = probe_scan_file(str(tmp_path / "d.hdf"))
    assert s.meta["polarization"] == "lockin"
    assert len(get_xy(s, "energy", "APD", "gI0")[0]) == 11


def test_dichro_spec_file(tmp_path):
    f = tmp_path / "d.dat"
    rows = "".join(f"{7 + i // 4 * 0.01:.3f} {19.7 if i % 4 in (0, 3) else 10.3} "
                   f"{110 if i % 4 in (0, 3) else 100} 1000\n" for i in range(12))
    f.write_text("#S 5  count(detectors=['det'], num=3)\n"
                 "#MD hints = {'monitor': 'I0', 'detectors': ['det'], 'polarization': 'dichro',"
                 " 'dimensions': [(('energy',), 'primary')]}\n"
                 "#MD num_points = 3\n"
                 "#MD session_state = {'pr_setup': {'positioner': 'pr2_pzt_localdc'}}\n"
                 "#L energy  pr2_pzt_localdc  det  I0\n" + rows)
    (s,) = read_file(str(f))
    x, y, e = get_xy(s, "energy", "det", "I0")
    assert y == pytest.approx([0.01] * 3)


def test_dichro_gui_polarization(tmp_path, monkeypatch):
    """The main window shows the XMCD of a dichro scan; 'all rows' every row;
    the agent's set_polarization does the same; the choice is in the session."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.agent import GuiTools
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    E, P, M = _dichro_file(tmp_path / "scan_000001_master.hdf")
    _bluesky_file(tmp_path / "scan_000002_master.hdf", "energy", 11, 10.0)
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        while w.pending_count():
            w._qapp.processEvents()
        w.show_scan_index(0)
        assert w.current_columns()[:3] == ("energy", "det", "I0")
        assert w.y == pytest.approx(P - M)
        assert "XMCD (P-M) of the +--+ rows" in w.lbl_ops.cget("text")
        assert w.cb_pol.w.isEnabled() and w.cb_pol.get() == "XMCD (P-M)"
        tools = GuiTools(w)
        assert tools.list_scans()[0]["dichro"] == "+--+"
        assert tools.set_polarization("all") == {"polarization": "all", "pattern": "+--+"}
        assert len(w.x) == 20 and w.cb_pol.get() == "off (all rows)"
        assert w.session_dict()["fields"]["var_pol"] == "off (all rows)"
        tools.set_polarization("xas")
        assert w.y == pytest.approx((P + M) / 2)
        assert tools.status()["polarization"]["mode"] == "xas"
        # a scan that is not dichro: 'none', greyed; the choice comes back after it
        w.show_scan_index(1)
        assert len(w.x) == 11
        assert not w.cb_pol.w.isEnabled() and w.cb_pol.get() == "none (not a dichro scan)"
        assert w.session_dict()["fields"]["var_pol"] == "XAS (P+M)/2"
        w.show_scan_index(0)
        assert w.cb_pol.w.isEnabled() and w.cb_pol.get() == "XAS (P+M)/2"
        assert "none (not a dichro scan)" not in w.cb_pol["values"]
        # the drop-down by hand
        w.cb_pol.set("off (all rows)")
        w.pol_changed()
        assert len(w.x) == 20
    finally:
        w.close()


def test_dichro_mcp_server_tools(tmp_path):
    """The MCP server's tools take polarization= (XMCD by default, 'all' the
    plain rows) and list_scans names the pattern."""
    from pydiffit import mcp_server

    E, P, M = _dichro_file(tmp_path / "scan_000001_master.hdf")
    folder = str(tmp_path)
    assert mcp_server.list_scans(folder)[0]["dichro"] == "+--+"
    d = mcp_server.get_scan_data(folder, 1)
    assert d["polarization"] == "xmcd" and d["y"] == pytest.approx(P - M)
    d = mcp_server.get_scan_data(folder, 1, polarization="all")
    assert len(d["x"]) == 20
    assert mcp_server.combine_scans(folder, 1, 1, "subtract", polarization="xas")["y"] == \
        pytest.approx(np.zeros(5), abs=1e-9)



def test_dichro_absorption_needs_xas(tmp_path, monkeypatch):
    """mu(E) from fluorescence needs the edge step: refused while the XMCD of a
    dichro scan is shown; the correction then scales the XMCD point by point."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    said = []
    monkeypatch.setattr(QtBackend, "showinfo", lambda *a, **k: said.append(a))
    monkeypatch.setattr(QtBackend, "showerror", lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    E, P, M = _dichro_file(tmp_path / "scan_000001_master.hdf")
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        while w.pending_count():
            w._qapp.processEvents()
        w.show_scan_index(0)
        w.absorption_dialog()
        assert said and "XAS (P+M)/2" in said[-1][-1]
        w.ops["abs"] = {"E": E, "mu": np.linspace(1, 2, 5), "g": 1.0, "name": "mu"}
        w.load_xy()
        assert w.y == pytest.approx((P - M) * np.linspace(1, 2, 5) * 2, rel=1e-3)
    finally:
        w.close()


def test_recent_list_with_entries_of_a_newer_version(monkeypatch):
    """~/.pydiffit.json shared with another pydiffit: entries of kinds it does not
    know are left out of Open recent instead of stopping the start; 'database'
    entries (kind, folder, catalogue) are known here."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import common
    from pydiffit.agent import GuiTools
    from pydiffit.gui_qt import make_app

    common.save_settings({"recent": [["database", "/gdata/x/lineup", "4id_polar"],
                                     ["folder", "/tmp"], ["future", "/tmp/b"]]})
    w = make_app()
    try:
        assert w.recent_entries() == [("database", "/gdata/x/lineup"), ("folder", "/tmp")]
        assert [r["kind"] for r in GuiTools(w).recent_files()] == ["database", "folder"]
    finally:
        w.close()


def test_dichro_positioner_following_the_energy(tmp_path):
    """A phase retarder angle that follows the energy (Meyers' pr3_th: 41.348 /
    41.328 at one energy, 41.364 / 41.344 a few later): the helicities from
    each point's own rows, not from one threshold for the scan."""
    from pydiffit.dichro import pattern
    from pydiffit.readers import probe_scan_file

    E, P, M = _dichro_file(tmp_path / "a.hdf", npts=8, track=0.2)
    s = probe_scan_file(str(tmp_path / "a.hdf"))
    assert pattern(s) == "+--+"
    assert get_xy(s, "energy", "det", "I0")[1] == pytest.approx(P - M)
    E, P, M = _dichro_file(tmp_path / "b.hdf", npts=8, unit=(1, -1), track=0.2)
    s = probe_scan_file(str(tmp_path / "b.hdf"))
    assert pattern(s) == "+-"
    assert get_xy(s, "energy", "det", "I0")[1] == pytest.approx(P - M)


def test_dichro_unpaired_shows_rows_and_no_dialog(tmp_path, monkeypatch):
    """A dichro scan whose helicities do not repeat in groups shows its rows,
    with a note; a scan that cannot be shown at all says why under the columns
    and in the status bar, without a dialog, and the plot is emptied."""
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from pydiffit import core
    from pydiffit.gui_qt import QtBackend, make_app

    for name in ("showinfo", "showerror"):
        monkeypatch.setattr(QtBackend, name, lambda *a, **k: pytest.fail(f"dialog: {a}"))
    monkeypatch.setattr(core, "save_settings", lambda s: None)
    _dichro_file(tmp_path / "scan_000001_master.hdf")
    with h5py.File(tmp_path / "scan_000001_master.hdf", "a") as f:
        v = f["entry/data/pr2_pzt_localdc"]
        v[...] = np.sort(v[()])  # all - rows first, then all +: no pattern
    w = make_app()
    try:
        w.open_folder(str(tmp_path))
        while w.pending_count():
            w._qapp.processEvents()
        w.show_scan_index(0)
        assert len(w.x) == 20
        assert "do not repeat in groups: all rows shown" in w.lbl_ops.cget("text")

        def broken(*a, **k):
            raise ValueError("something wrong")

        monkeypatch.setattr(w, "scan_data", broken)
        w.load_xy()
        assert w.x is None
        assert "scan_000001: cannot be shown: something wrong" in w.lbl_ops.cget("text")
        assert "something wrong" in w.statusBar().currentMessage()
    finally:
        w.close()



def test_database_event_stored_twice_is_read_once():
    """An event in the database twice (same descriptor and seq_num, as in
    Sohn_26-3 scan 52) gives one row: else every row after it moves by one, and
    a dichro scan's + - - + groups no longer line up."""
    from pydiffit import database

    db = _FakeDB()
    _fake_run(db, 1, npts=5)
    dup = dict(next(e for e in db["event"].docs if e["seq_num"] == 3
                    and e["descriptor"] == "run1p"))
    dup["time"] += 0.5
    db["event"].docs.append(dup)
    seq, cols = database.stream(db, "run1", "primary")
    assert seq == [1, 2, 3, 4, 5] and len(cols["energy"]) == 5
