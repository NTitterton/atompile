"""Check force, moment and gradient signs, phase bounds and real loaded contacts."""

import numpy as np
import pytest

from nanollm.geometry import Atoms
from nanollm.lammps import Simulator
from nanollm.rival import game as g
from nanollm.rival import seating as s


def frame():
    c = np.array([20.0, 0.0, -0.3])
    a = Atoms(np.array([6, 1]), np.array([[0.0, 1.0, 0.0], [0.0, 2.0, -0.2]]))
    b = Atoms(np.array([6, 1]), c + np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.2]]))
    return s.Frame(
        (a, b),
        np.array([[0, 1], [2, 3]]),
        np.array([True, False, True, False]),
        c,
        0.4,
        0.03,
        9.0,
        [0.0] * 8,
    )


def test_rotating_gradient():
    f = frame()
    chart = s.Chart(f)
    rng = np.random.default_rng(11)
    q = rng.standard_normal(chart.dim) * 0.4
    center = f.x + rng.standard_normal(f.x.shape) * 0.25

    def value(q):
        a, x = chart.point(q)
        force = center - x
        assert np.array_equal(x[0], f.x[0])
        assert np.linalg.norm(x[2] - f.center) == pytest.approx(1.0)
        return float((force**2).sum() / 2) - f.load / s.EV_TO_PN_NM * a, chart.pull(a, x, force)

    for i, d in enumerate(np.eye(chart.dim)):
        step = 2.0e-5
        slope = (value(q + step * d)[0] - value(q - step * d)[0]) / (2 * step)
        assert slope == pytest.approx(value(q)[1][i], abs=1.0e-9)


def test_static_load_and_clipping():
    f = frame()
    zero = f.x

    def compute(x):
        return float(np.sum((x - zero) ** 2)), 2 * (zero - x)

    info, fields = s.optimize(f, compute, budget=0.15, torque=0.0001, target=0.000001)
    alpha = fields["history"][info["index"], 1]
    assert alpha == pytest.approx(np.arcsin(f.load / (2 * s.EV_TO_PN_NM)), abs=1.0e-6)
    check = s.balance(f, fields["loaded"], fields["final_force"])
    assert check["core_error_pn_nm"] < 0.0001
    assert check["mesh_error_pn_nm"] < 0.0001
    info, fields = s.optimize(f, compute, budget=0.01)
    assert fields["history"][info["index"], 1] == pytest.approx(0.004)
    with pytest.raises(ValueError, match="rotation"):
        s.bounds(f, 0.5)
    with pytest.raises(ValueError, match="controls"):
        s.optimize(f, compute, limit=-1)


def test_recover_phase_and_bounds():
    if not s.parts.LIBRARY.is_file():
        pytest.skip("Requires compiled contacts")
    start = g.openings()[1]
    stress = g.Installation(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    for direction in (1, -1):
        f = s.prepare(start, stress, direction, 10.0)
        assert abs(f.rigid[5] * s.EV_TO_PN_NM + f.load) < 0.1
        assert f.fixed.sum() == 2969 and f.x.shape == (15792, 3)
        assert np.array_equal(f.x, s.prepare(start, stress, direction, 10.0, phase=f.phase).x)
        assert s.contacts(f, f.x)["cross"] == 0
        assert all(
            np.array_equal(v.xyz, w.xyz) for v, w in zip(f.atoms, f.placed(f.x), strict=True)
        )
    with pytest.raises(ValueError, match="bare"):
        s.prepare(start, g.Installation(0, 0.0, 0.0, 0.0, 0.0, 1.0), 1, 10.0)
    with pytest.raises(ValueError, match="pocket"):
        s.prepare(start, stress, 1, 10.0, phase=1.0)


@pytest.mark.skipif(
    not s.stationary.SHARED.exists() or not s.parts.LIBRARY.is_file(),
    reason="Requires native LAMMPS and compiled contacts",
)
def test_tilted_slope_against_lammps():
    try:
        sim = Simulator.local()
    except FileNotFoundError:
        pytest.skip("Requires local LAMMPS")
    f = s.prepare(g.openings()[1], g.Installation(0, 0.0, 0.0, 0.0, 0.0, 0.0), 1, 10.0)
    chart = s.Chart(f)
    q = np.zeros(chart.dim)
    q[0] = 0.05
    with s.stationary.forces(sim, f.atoms) as engine:

        def value(t):
            angle, x = chart.point(t)
            energy, force = engine.compute(x)
            return energy - angle * f.load / s.EV_TO_PN_NM, chart.pull(angle, x, force)

        base = value(q)
        d = np.zeros_like(q)
        d[0] = 0.001
        # Small fixed-angle finite difference on the full rigid pair.
        slope = (value(q + d)[0] - value(q - d)[0]) / (2 * d[0])
        assert abs(slope) > 1.0e-4
        assert slope == pytest.approx(base[1][0], abs=5.0e-6)


def test_pairing():
    from nanollm.rival import loading as ex

    original = g.openings()
    chosen = {"original": original[1].program}
    for i, seed in enumerate(g.settings()["training"]["seeds"]):
        for arm in ("league", "direct"):
            chosen[f"{arm}-{seed}"] = original[2 + i].program
    table = ex.schedule(chosen)
    cases = table["challenges"]
    assert len(cases) == len({c["start"] for c in cases}) == 8
    assert all(c["pitch"] == c["diameter"] == 0 for c in cases)
    refs = table["indices"]
    assert len(refs) == 7
    for name, idx in refs.items():
        programs = table["designs"]
        assert programs[idx["chosen"]] == chosen[name]
        assert programs[idx["intact"]] == [0, 0, *chosen[name][2:]]
    assert len(table["jobs"]) == len(programs) * 20
    for j, b in enumerate(programs):
        subset = [ex.arguments(table, row) for row in table["jobs"] if row["candidate"] == j]
        assert all(a[0].program == b for a in subset)
        assert len(set(subset)) == 20


def test_pilot_integrity(monkeypatch):
    import json
    from pathlib import Path

    from nanollm.rival import loading as ex

    path = ex.DATA / "pilot" / "atoms.npz"
    if not path.exists() or not s.parts.LIBRARY.exists():
        pytest.skip("Requires the static load pilot and native contacts")
    with np.load(path, allow_pickle=False) as fp:
        data = dict(fp)
    original = json.loads(Path("reports/static-load-pilot.json").read_bytes())
    results = original["receipt"]
    args = ex.opening()
    f = ex.audit(args, results, data)
    assert results["result"]["accepted"]
    assert results["result"]["settled"]["core_error_pn_nm"] < 0.1
    assert results["result"]["evaluations"] == 790
    data["loaded"][np.flatnonzero(f.fixed)[-1], 0] += 0.02
    with pytest.raises(ValueError, match="gradient|Core moved"):
        ex.audit(args, results, data)
    data["history"][0, 2] += 1.0
    with pytest.raises(ValueError, match="Inconsistent loaded"):
        ex.audit(args, results, data)


def test_published_choices(tmp_path):
    from atompile.fetch import atomic_json, digest
    from nanollm.rival import loading as ex

    pool = tmp_path / "pool.json"
    chosen = tmp_path / "selected.json"
    candidates = [b.program for b in g.openings()]
    roster = dict(plan=g.PIN, groups=dict(original=candidates))
    seal = dict(
        plan=g.PIN,
        pool=ex.fingerprint(roster),
        winners=dict(original=candidates[2]),
        grade=dict(original=[0, 0, 0.5, 0.5, 0, 0.2]),
    )
    atomic_json(pool, roster)
    atomic_json(chosen, seal)
    with pytest.raises(ValueError, match="published"):
        ex.finalists("bad", pool, chosen)
    assert ex.finalists(digest(chosen), pool, chosen) == seal["winners"]
    seal["winners"]["original"] = candidates[3]
    atomic_json(chosen, seal)
    with pytest.raises(ValueError, match="validation"):
        ex.finalists(digest(chosen), pool, chosen)


def test_pairing_and_signs_as_control():
    import json
    from pathlib import Path

    from nanollm.rival import loading as ex
    from nanollm.rival import seat_results as stats

    success = json.loads(Path("reports/static-load-pilot.json").read_bytes())["receipt"]["result"]
    failed = dict(status="unseated", failed=["unseated"], accepted=False)
    others = {"original": g.openings()[0].program}
    for seed in g.settings()["training"]["seeds"]:
        for arm in ("direct", "league"):
            others[f"{arm}-{seed}"] = g.openings()[1 if arm == "league" else 0].program
    table = ex.schedule(others)
    records = [
        success if table["designs"][v["candidate"]][1] == 59 and v["sign"] > 0 else failed
        for v in table["jobs"]
    ]
    report = stats.analysis(table, records)
    assert report["unique"]["accepted"] == 10
    standard = report["supports"]["10"]
    assert standard["designs"]["league"]["chosen"]["both"] == 0
    assert standard["league_vs_direct"]["first_only"] == 24
    assert standard["league_vs_direct"]["second_only"] == 0
    assert report["wide_vs_original_radius"]["league"]["both"] == 6
    assert standard["designs"]["league"]["chosen_vs_intact"]["first_only"] == 24
    with pytest.raises(ValueError):
        stats.analysis(table, records[:-1])
    with pytest.raises(ValueError, match="Incomplete sign"):
        stats.subset([failed])
    with pytest.raises(ValueError, match="pass flag"):
        stats.subset([failed, dict(failed, accepted=True)])
