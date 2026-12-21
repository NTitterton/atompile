"""Check site identities, perturbation signs, timing and audit isolation."""

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest


@pytest.fixture
def moving(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("moving_inputs"), importlib.import_module("moving_measure")


def test_scope_and_energy_choices(moving):
    inputs, solver = moving
    cfg = inputs.checked_config()
    assert cfg["split"] == "diagnostic"
    assert (
        cfg["snapshot"]
        == json.loads(Path("reports/snapshots.json").read_bytes())["snapshots"]["atompile"][
            "sha256"
        ]
    )
    schedules = []
    for study in ("search", "opened"):
        for plan in ("warm-a", "warm-b"):
            meta = dict(
                study=study, plan=plan, design="trim_league_uncut", stage="driven", time_ps=3.0
            )
            selected = inputs.scheduled(meta, cfg)
            assert all(selected.values())
            schedules.append(selected)
            for key, value in (
                ("design", "trim_league"),
                ("plan", "half"),
                ("time_ps", 0.0),
                ("stage", "bath"),
                ("study", "fast"),
            ):
                other = inputs.scheduled(dict(meta, **{key: value}), cfg)
                assert not other["pbe"]
                assert other["primary"] == (key not in ("plan", "stage", "time_ps"))
    assert len(schedules) * len(cfg["contacts"]) == 8
    assert set(solver.offsets(dict(midpoint=False), cfg, "xtb")) == set(cfg["choices"])
    assert len(solver.offsets(selected, cfg, "pbe")) == 3
    for name in ("airebo", "xtb"):
        assert solver.offsets(selected, cfg, name) == dict(
            stay=0, away=0.01, toward=-0.01, check_away=1e-5, check_toward=-1e-5
        )


def test_coordinate_shapes_and_force_direction(moving):
    inputs, solver = moving
    p = Path("examples/contacts")
    targets = json.loads(Path("reports/contact-coverage.json").read_bytes())["references"]
    for name, r in targets.items():
        x = np.loadtxt(p / (name + ".xyz"), skiprows=2, usecols=(1, 2, 3))
        h = r["center"]
        # Rim and bushing sites have fixed IDs even when another carbon becomes closer.
        parent, bushing = (20, 7) if h == 28 else (21, 5)
        t = dict(center=[h, parent, bushing])
        data = pa.array([x.tolist(), (-x).tolist()])
        assert np.array_equal(inputs.position(data[1], 57), -x)
        for d in (-0.01, 0, 0.01):
            y, u = solver.probe(x, t, d)
            assert np.linalg.norm(u) == pytest.approx(1)
            assert np.linalg.norm(y[h] - x[bushing]) - np.linalg.norm(
                x[h] - x[bushing]
            ) == pytest.approx(d)
            assert np.array_equal(np.delete(y, h, axis=0), np.delete(x, h, axis=0))
        check = inputs.visible(x, list(range(32)), h, x, h)
        assert check["same_eight"] and not check["cap_shown"]
        assert set(check["shown"]) <= set(range(32))
        with pytest.raises(ValueError):
            inputs.position(data[0], 32)
    with pytest.raises(ValueError):
        inputs.position(pa.array([[[1.0, 2.0], [3.0, 4.0, 5.0, 6.0]]])[0], 2)


def test_cut_direction_and_output_index(moving):
    inputs, _ = moving
    ref = {
        "one": dict(
            source=[4, 5, 6],
            center=[0, 1, 2],
            edges=[[0, 1], [1, 3]],
            caps=[[5, 7]],
            numbers=[1, 6, 6, 1],
        )
    }
    cfg = dict(native=3, atoms=4, canonical=dict(driver_atoms=4, output_atoms=4))
    r = dict(
        driver_count=2,
        source_index=[0, 1, 1, 2, 0, 3],
        reference_index=[101, 102, 44, 45, 43, 46],
        atomic_numbers=[6, 6, 6, 6, 1, 6],
        bond_index=[[2, 4], [2, 5]],
        bushing=[False, False, False, True, False, False],
        constrained=[False] * 6,
    )
    assert inputs.map_sites(r, ref, cfg)["one"] == dict(
        source=[4, 2, 3], caps=[[2, 5]], reference=[43, 44, 45]
    )
    for bad in (
        dict(bond_index=[[2, 4], [3, 5]]),
        dict(source_index=[0, 1, 1, 2, 0, 2]),
        dict(constrained=[True] * 6),
    ):
        with pytest.raises(ValueError):
            inputs.map_sites(dict(r, **bad), ref, cfg)


def test_receipt_identity_and_resume(moving, tmp_path):
    _, q = moving
    path = tmp_path / "x.json"
    key = q.point_key("fixture", dict(id=4), "toward", -0.01, True)
    ans = dict(status="computed", energy_ev=-3.14)
    saved = dict(key=key, result=ans, sha256=q.token(ans))
    q.protect(path, saved)
    q.protect(path, saved)
    assert q.read(path, key) == ans
    with pytest.raises(ValueError):
        q.read(path, dict(key, shift_angstrom=0.01))
    with pytest.raises(ValueError):
        q.protect(path, dict(saved, result=None))
    path.write_text(json.dumps(dict(saved, result=dict(ans, energy_ev=-0.01))))
    with pytest.raises(ValueError):
        q.read(path, key)


def test_evidence_and_trajectory_metrics(moving):
    _, solver = moving
    s = importlib.import_module("moving_scores")
    xy = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    t = dict(center=[0, 1, 2])
    value = dict(
        status="computed",
        energy_ev=-2.0,
        force_ev_a=[[0.8, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.8, 0.0, 0.0]],
        projected_ev_a=0.8,
    )
    row = dict(
        **value,
        split="diagnostic",
        geometry=10,
        method="xtb",
        choice="stay",
        shift_angstrom=0.0,
        extra_json="{}",
        result_sha256=solver.token(value),
    )
    spec = solver.point_key("x", dict(id=10), "stay", 0.0, True)
    assert np.array_equal(s.archive.checked(row, xy, t, spec), value["force_ev_a"])
    for override in (
        dict(energy_ev=-2.1),
        dict(split="train"),
        dict(choice="away"),
        dict(geometry=9),
    ):
        with pytest.raises(ValueError):
            s.archive.checked(dict(row, **override), xy, t, spec)
    changed = dict(value, projected_ev_a=-0.8)
    with pytest.raises(ValueError, match="projection"):
        s.archive.checked(dict(row, **changed, result_sha256=solver.token(changed)), xy, t, spec)

    def result(d):
        return {
            10: dict(
                deltas=d, force=0.8, h=np.array([0.8, 0.0, 0.0]), fd=0.8, choice=s.preference(d)
            )
        }

    assert s.preference([0.0, 0.0, 0.0]) == "stay"
    assert s.preference([0.0, -1.0, -1.0]) == "away"
    m = dict(
        study="search",
        design="trim_league_uncut",
        stage="driven",
        time_ps=3.0,
        step=30000,
        plan="warm-b",
        midpoint=True,
        primary=True,
        pbe=True,
    )
    site = dict(frame=15, contact="h15558", id=10)
    methods = dict(xtb=result([0.0, -0.031, 0.014]), airebo=result([0.0, 0.03, 0.025]))
    gear_force = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    r = s.inspect(1, site, m, t, xy, gear_force, methods)
    assert r["moves"]["full_force"] == "away"
    assert r["moves"]["gap_rule"] == "away"
    score, curves = s.summary([r, r], {})
    assert score["primary"]["n"] == 2 and score["primary_distinct"]["n"] == 1
    assert score["primary"]["controls"]["airebo"]["mean_regret_ev"] == 0.031
    assert score["primary"]["controls"]["full_force"]["mean_regret_ev"] == 0
    assert score["primary"]["controls"]["toward"]["higher"] == 2
    assert len(curves) == 1 and curves[0]["agree"] == 0 and curves[0]["observations"] == 2


def test_airebo_cross_host_results(moving):
    inputs, solver = moving
    data = json.loads(Path("reports/moving-replication.json").read_bytes())
    assert data["points"] == 14868 and data["choices"] == 4908 and data["different_choices"] == 0
    assert data["force_vectors"] == 3 * 57 * data["choices"]
    assert data["max_delta_ev"] < 1e-8 and data["max_abs_component_ev_a"] < 1e-8
    assert data["left"]["plan"]["inputs"] == data["right"]["plan"]["inputs"]
    for entry in ("left", "right"):
        stats = data[entry]["summary"]
        plan = data[entry]["plan"]
        assert plan["method"] == "airebo" and plan["script"] == inputs.digest(Path(solver.__file__))
        assert plan["engine"] == inputs.digest(Path(solver.qm.__file__))
        assert stats["status"] == {"computed": data["points"]}
        assert stats["max_difference_ev_a"] < 2e-5 and stats["differences"] == 72
        assert stats["max_net_ev_a"] < 1e-10


def test_unambiguous_movement_and_display(moving):
    _, solver = moving
    package = importlib.import_module("moving_package")
    verify = importlib.import_module("check_moving")
    viewer = importlib.import_module("moving_view")
    root = Path("examples/contacts")
    data = json.loads(Path("reports/contact-coverage.json").read_bytes())
    for key, r in data["references"].items():
        p = root / (key + ".xyz")
        x = np.loadtxt(p, skiprows=2, usecols=(1, 2, 3))
        z = np.where(np.loadtxt(p, skiprows=2, usecols=0, dtype=str) == "C", 6, 1)
        h = r["center"]
        c, b = (20, 7) if h == 28 else (21, 5)
        t = dict(center=[h, c, b])
        question, axes = package.prompt(x, z, t, "GFN2-xTB")
        assert len(question.splitlines()) == 65
        e = [-10.0, -10.02, -9.98]
        f = dict(
            center=h,
            parent=c,
            bushing=b,
            atomic_numbers=z.tolist(),
            positions_angstrom=x.tolist(),
            basis=axes.basis.tolist(),
        )

        row = dict(
            split="diagnostic",
            geometry=0,
            method="xtb",
            prompt=question,
            answer="B",
            choice="away",
            prompt_id=hashlib.sha256(question.encode()).hexdigest(),
            copies=1,
            conflicting=False,
            projected_ev_a=2.0,
            finite_difference_ev_a=None,
            stay_ev=e[0],
            away_ev=e[1],
            toward_ev=e[2],
            away_delta_ev=e[1] - e[0],
            toward_delta_ev=e[2] - e[0],
        )
        targets = {("xtb", 0): (e, 2.0, None)}

        def inspect(item, f=f, targets=targets):
            class Table:
                def batches(self, part, split, **params):
                    assert (part, split) == ("questions", "diagnostic")
                    return [pa.RecordBatch.from_pylist([item], schema=package.QUESTIONS)]

            return verify.verify_questions(Table(), {0: f}, targets, {"xtb": "GFN2-xTB"})

        assert inspect(row) == (1, 1)
        for diff in (
            dict(answer="A"),
            dict(copies=2),
            dict(conflicting=True),
            dict(prompt_id=solver.token("other")),
        ):
            with pytest.raises(ValueError):
                inspect(dict(row, **diff))
        assert viewer.compact(row) == [-2_000_000, 2_000_000, 2_000_000, 1]
        with pytest.raises(ValueError):
            viewer.compact(dict(row, answer="C"))
    html = viewer.render(dict(pin="</script>", series=[]))
    assert "__MOVING_CONTACTS__" not in html and r"\u003c/script>" in html
    assert "https://" not in html


def test_aggregate_from_energies_with_repeated_physical_observations(moving):
    impl = importlib.import_module("check_moving")
    obs = [dict(geometry=k, primary=k < 2) for k in (1, 0, 1, 2)]
    targets = {("xtb", k): ([1.5, 1.0, 2.25],) for k in range(3)}
    targets.update({("airebo", 0): ([3.0, 2.8, 3.0],), ("airebo", 1): ([1.0, 1.5, 2.0],)})
    actual = impl.criterion(obs, targets)
    assert actual == dict(n=3, mean_regret_ev=1 / 3, agree=1)


def test_occupations_compare_free_energies_and_keep_failures(moving):
    verify = importlib.import_module("occupation_results")
    run = verify.run
    c = run.read(run.CFG)
    assert len(set(c["order"])) == 8
    assert c["integer"] == run.strict.PROTOCOL
    assert run.shifts(c, "integer") == dict(toward=-0.01, stay=0, away=0.01)
    assert run.shifts(c, "fermi") == dict(
        stay=0, check_toward=-0.002, check_away=0.002, toward=-0.01, away=0.01
    )
    a = {
        k: dict(status="computed", projected_ev_a=0.5, energy_ev=x, free_energy_ev=-1 - x / 2)
        for k, x in run.shifts(c, "fermi").items()
    }
    b = {k: a[k] for k in run.shifts(c, "integer")}
    integer = verify.assess(c, "integer", b)
    fermi = verify.assess(c, "fermi", a)
    assert integer["choice"] == "toward" and fermi["choice"] == "away"
    assert fermi["free_energy_ev_slope_force"] == pytest.approx(0.5)
    assert fermi["energy_ev_slope_force"] == pytest.approx(-1)
    failed = verify.assess(c, "integer", dict(b, toward=dict(status="failed")))
    assert not failed["accepted"] and "choice" not in failed
    drift = verify.assess(c, "fermi", dict(a, stay=dict(a["stay"], projected_ev_a=0.51)))
    assert not drift["accepted"] and drift["slope_error_ev_a"] == pytest.approx(0.01)
    rows = [
        dict(integer=integer, fermi=fermi),
        dict(integer=failed, fermi=fermi),
        dict(integer=integer),
    ]
    r = verify.compare(rows, "integer", "fermi")
    assert (
        r["common"] == 1
        and r["agree"] == 0
        and r["max_delta_difference_ev"] == pytest.approx(0.015)
    )
    with pytest.raises(ValueError, match="Incomplete"):
        verify.assess(c, "fermi", b)


def test_integer_force_and_displacement_validation(moving, tmp_path):
    verify = importlib.import_module("occupation_results")
    run = verify.run
    cfg = run.read(run.CFG)
    job = dict(gradient=True)
    z = np.ones(57)
    f = np.zeros((57, 3))
    f[0, 0] = -1
    f[5, 0] = 1
    task = job, z, None, np.array([1, 0, 0]), 5
    path = tmp_path / "example.json"
    meta = dict(position=1)
    reading = dict(
        status="computed",
        forces_ev_a=f.tolist(),
        projected_ev_a=1.0,
        gap_ev=0.1,
        energy_ev=1.0,
        dispersion_ev=-0.1,
        cycles=30,
        ao=528,
        orbital_residual=5e-7,
    )
    run.measure.protect(path, dict(point=reading, key=meta, sha256=run.measure.token(reading)))
    assert run.recover(path, meta) == reading
    assert verify.point(path, cfg, "integer", task, reading)["projected_ev_a"] == 1
    with pytest.raises(ValueError, match="Mismatched"):
        run.recover(path, dict(position=2))
    for edit in (dict(orbital_residual=0.3), dict(projected_ev_a=-1), dict(gap_ev=-0.3)):
        with pytest.raises(ValueError):
            verify.point(path, cfg, "integer", task, dict(reading, **edit))
