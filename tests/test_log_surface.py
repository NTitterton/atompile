"""The two screens must agree at every original stationary sample."""

import importlib
import shutil
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("log_surface")


def test_shift_and_raw_slopes(api):
    assert api.protocol()["coordinates"]["floor_ev"] == 0.5
    inputs = np.ones((16, 8))
    inputs[:, 0] = np.geomspace(1e-3, 1e12, len(inputs)) - 7.0
    pristine = inputs.copy()
    z, ref = api.transform(inputs)
    assert np.array_equal(pristine, inputs)
    assert z[:, 0].min() == pytest.approx(np.log(0.5))
    original = np.exp(z[:, 0]) + ref
    assert np.allclose(original, inputs[:, 0], rtol=1e-14, atol=1e-13)
    assert np.allclose(z[:, 1:6] * np.exp(z[:, :1]), inputs[:, 1:6])
    assert np.array_equal(z[:, 6:], inputs[:, 6:])
    with pytest.raises(ValueError):
        api.transform(z[:, :7])
    with pytest.raises(ValueError):
        api.kernel(float("nan"))
    inputs[0, 0] = np.inf
    with pytest.raises(ValueError):
        api.transform(inputs)


@pytest.mark.skipif(not shutil.which("cc"), reason="Needs a C11 compiler")
def test_fields_at_nodes_and_between(api):
    base = api.ft.Pair(0.7, 0.5, 1, 5.0)
    q = np.arange(12)[:, None] / 12
    e = api.ft.DEVIATION[None, :]
    raw = np.zeros((len(q), 49, 8))
    raw[..., 0] = -0.2 * np.sin(2 * np.pi * q) + 3 * e**2 - 1.0
    raw[..., 1] = 0.4 + e
    raw[..., 3] = -0.6 * q
    raw[..., 4] = (0.4 * np.pi * np.cos(2 * np.pi * q) - 6 * e) / base.a
    raw[..., 5] = -6 * e / base.b
    raw[..., 6] = 3.2
    raw[..., 7] = 0.95
    grid, reference = api.transform(raw)
    f = api.screen(base, 55.0, grid, reference)
    # Creating a second surface cannot change the first reference level.
    raised = api.screen(base, 55.0, grid, reference + 10.0)
    qe = np.column_stack((np.repeat(q, 49), np.tile(e.ravel(), len(q))))
    actual = f.inspect(qe)
    expected = raw[..., [0, 4, 5, 1, 3, 7]].reshape(-1, 6).copy()
    expected[:, 1] *= -1
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(raised.inspect(qe)[:, 0], actual[:, 0] + 10.0, rtol=1e-13)
    # Check torque as the derivative of the returned, uncompressed energy.
    event = np.array([[0.1675, -0.0117], [-0.2712, 0.1131]])
    p = f.inspect(event)
    h = 1e-6
    for direction, torque in [([1 / base.a, 1 / base.a], p[:, 1]), ([0, 1 / base.b], -p[:, 2])]:
        delta = np.array(direction) * h
        diff = (f.inspect(event + delta) - f.inspect(event - delta))[:, 0] / (2 * h)
        np.testing.assert_allclose(diff, torque, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("step", [0.15, 0.25])
def test_hermite_uses_signed_forces(api, step):
    base = api.ft.Pair(0.8, 0.6, 1, 5.0)
    x, y = np.ogrid[0:25, 0:13]

    def sample(d, z):
        return (d**3 - 3 * d * z + 0.2 * z**2, 3 * z - 3 * d**2, 3 * d - 0.4 * z)

    field = np.zeros((25, 13, 12, 49, 8))
    for i, col in zip([0, 1, 3], sample(step * x, y), strict=True):
        field[..., i] = col[:, :, None, None]
    field[..., 7] = 0.85
    for u, v in ((4.25, 6.71), (22.76, 8.29), (0.0, 1.0), (23.0, 12.0), (24.2, 7.0), (-0.2, 3.5)):
        f = api.translate(field, u, v, step, base)
        for i, col in zip([0, 1, 3], sample(step * np.clip(u, 0.0, 24.0), v), strict=True):
            np.testing.assert_allclose(f[..., i], col, rtol=1e-12, atol=1e-12)
        assert not f[..., 4:6].any()
        np.testing.assert_allclose(f[..., 7], 0.85, rtol=1e-14)


def test_existing_scan_if_present(api):
    if not api.TABLE.is_file() or not api.REPORT.is_file():
        pytest.skip("Requires the compact estimates")
    a = api.read()
    b = api.raw.read()
    assert a.data.shape == b.data.shape == (*api.fe.SHAPE, 9)
    assert not a.data.flags.writeable
    assert np.count_nonzero(a.data[..., 0] != b.data[..., 0]) > 0


@pytest.mark.skipif(not shutil.which("cc"), reason="Needs a C11 compiler")
def test_reproducible_elementary_functions(api):
    x = np.linspace(-20.0, 40.0, 20001)
    values = np.exp(x)
    observed = api.log_energy(values)
    np.testing.assert_allclose(observed, np.log(values), atol=8e-15, rtol=0.0)
    convert = api.kernel(-1.0).unscale
    decoded = np.array([convert(y) for y in x])
    np.testing.assert_allclose(decoded, values, rtol=6e-15, atol=0.0)


def test_logged_arms_and_all_analytical_choices(api, mount_cad):
    import csv
    import gzip
    import json

    from atompile.fetch import digest
    from nanollm.gears import fast_command as command
    from nanollm.gears import turn_exam as questions
    from nanollm.gears import turn_live

    report = Path("reports/scan-fit.json")
    if not report.is_file():
        pytest.skip("Requires estimated reward policies")
    record = json.loads(report.read_bytes())
    path = report.with_name("scan-choices.csv.gz")
    assert digest(path) == record["csv"]
    assert record["plan"] == api.PIN
    assert record["source"]["scan_fit.py"] == digest(Path("scripts/scan_fit.py"))
    with gzip.open(path, "rt") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 1344 and len({r["id"] for r in rows}) == 1344
    assert all(len(r) == 20 for r in rows)
    for role, name in [("original", "interpolated"), ("log", "log-energy")]:
        arm = record["runs"][role]
        assert (arm["updates"], arm["duels"]) == (2400, 1843200)
        table, pin = command.SCREENS[name]
        assert arm["estimates"] == pin == digest(table)
        answers = command.decisions(questions.questions(), name)
        assert answers == {r["id"]: r[role + ".search"] for r in rows if r["role"] == "test"}
    brief = turn_live.request(Path("examples/briefs/cycle-placement.json").read_bytes())
    mount_cad(brief)
    v = turn_live.commit(brief, None, "log-energy", None)
    assert v["estimated_passes"] == 4 and v["code"] == "131"
    with pytest.raises(ValueError):
        command.grid("unknown")
