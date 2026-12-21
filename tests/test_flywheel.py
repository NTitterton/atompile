"""Audit the matched gear comparison and the ideal rigid flywheel representation."""

import importlib
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears.parts import Mesh, Rotor
from nanollm.geometry import Atoms


@pytest.fixture
def fw(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("flywheel")


def tiny(teeth, dx):
    atoms = Atoms(np.array([6, 1]), np.array([[dx, 0.0, 0.0], [dx, 0.0, 1.0]]))
    return Rotor(f"test-{teeth}", teeth, atoms, np.array([[0, 1]]), "synthetic")


def test_prove_clearance_before_pruning(fw):
    a, b, w = tiny(8, 1.0), tiny(32, 2.0), tiny(32, 3.0)
    active, whole, gap = fw.add_wheel(Mesh(a, b), w, -4.0)
    assert gap == 95
    assert active.driver.teeth == 8 and active.ratio == 0.25
    assert active.driver.atoms is a.atoms and whole.follower is b
    assert whole.driver.inertia == pytest.approx(a.inertia + w.inertia)
    assert active.driver.inertia == pytest.approx(whole.driver.inertia)
    assert np.array_equal(whole.driver.bonds, [[0, 1], [2, 3]])
    assert np.array_equal(whole.driver.atoms.xyz[2:], w.atoms.xyz - [0, 0, 100])
    for dz in (0.0, -10.0, 100.0, math.nan):
        with pytest.raises(ValueError, match="clearance"):
            fw.add_wheel(Mesh(a, b), w, -4.0, height=dz)


def test_match_load_and_all_disturbances(fw):
    trials = list(fw.comparison())
    assert len(trials) == len(set(trials)) == 84
    assert len(list(fw.pilot(True))) == 36 and len(list(fw.pilot(False))) == 12
    by_slot = defaultdict(set)
    by_name = defaultdict(list)
    for t in trials:
        assert t.design == fw.CASES[t.name]
        by_slot[t.setup].add((t.start, t.dx, t.dz, t.scale))
        by_name[t.name, t.setup, t.dt].append(t)
        q = t.request()
        assert q.support_nn == 8 and q.dt_ps == t.dt
        assert (q.loads[0] < 0) == (t.condition == "reverse")
        assert (q.pitch_ps == 120) == (t.condition == "overload")
        if t.setup:
            assert t.start % 2 == 1
            assert t.dt in ((0.02, 0.01) if t.setup in (1, 5, 7) else (0.02,))
    assert set(by_slot) == set(range(9)) and all(len(v) == 1 for v in by_slot.values())
    for pair in by_name.values():
        wheel, control = pair
        assert wheel.wheel == "S32" and replace(wheel, wheel="none") == control
        assert wheel.request() == control.request()
    n = Counter(t.condition for t in trials if t.dt == 0.02 and t.setup)
    assert n == {"mount": 24, "overload": 12, "reverse": 12}


def test_match_gear_geometry_and_peak_samples(fw):
    geometry = importlib.import_module("flywheel_geometry")
    a, b, w = tiny(8, 1.0), tiny(32, 2.0), tiny(32, 3.0)
    base = fw.tandem.assemble(
        Mesh(a, b), fw.tandem.Mount(16.0, 3.0, 0, second=-3.0, stagger=0.5, separation=100.0)
    )
    _, whole, _ = fw.add_wheel(base, w, 3.0)
    topo = geometry.topology(whole, len(w.atoms))
    assert np.array_equal(topo["rotor"], np.repeat(np.arange(5), 2))
    assert np.array_equal(topo["shaft"], [0] * 6 + [1] * 4)
    assert np.array_equal(topo["edges"], np.arange(10).reshape(5, 2))
    trace = np.zeros((102, 17))
    trace[1, 7] = 0.2
    trace[2, 14] = 0.3
    trace[3, 13] = -0.2
    trace[4, 12] = -0.1
    index = geometry.selected_steps(trace, dict(dt_ps=0.01, spring_ev_a2=1.0, damping_ev_ps_a2=0.5))
    assert list(index) == [0, 1, 2, 3, 4, 50, 100, 101]


def test_only_extend_a_matched_pair_once(fw):
    from dataclasses import asdict

    rows = [
        dict(trial=asdict(t), condition=t.condition, run=dict(admissible=False))
        for t in fw.comparison()
    ]
    assert not list(fw.extensions(rows))
    for r in rows:
        if r["trial"]["name"] == "A":
            r["run"]["admissible"] = True
    extra = list(fw.extensions(rows))
    assert [(t.name, t.wheel, t.pitches, t.dt) for t in extra] == [
        ("A", "S32", 96, 0.01),
        ("A", "none", 96, 0.01),
    ]
    with pytest.raises(ValueError, match="Missing"):
        list(fw.extensions(rows[1:]))


def verify_row(r, t, *, stack=None):
    """Recompute startup energy, travel, work balance and pass flags from the exported CSV."""
    from nanollm.mechanics import EV_TO_PN_NM

    def f(key):
        x = float(r[key])
        assert math.isfinite(x)
        return x

    def same(key, x):
        assert f(key) == pytest.approx(x, rel=1e-10, abs=1e-10), key

    d = t.design
    load = round(d.load * 1.2) if t.setup in (5, 6) else -d.load if t.setup in (7, 8) else d.load
    pitch = 120 if t.setup in (5, 6) else d.pitch
    target = math.copysign(math.tau / (8 * pitch), load)
    cold = t.setup in (7, 8)
    assert (r["case"], r["condition"], r["wheel"]) == (t.name, t.condition, t.wheel)
    assert r["cold"] == str(cold)
    assert r["version"] == "torque-and-support-v1"
    if stack is None:
        assert (r["stagger_teeth"] == "") == (d.stagger is None)
        tracks = 1 if d.stagger is None else 2
        if tracks == 2:
            same("stagger_teeth", d.stagger)
    else:
        tracks = len(stack.stagger)
        assert d.stagger is None
        assert tuple(map(float, r["phases"].split())) == stack.stagger
        assert tuple(map(float, r["offsets"].split())) == stack.axial
        same("spacing_angstrom", stack.separation)
        same("stagger_teeth", 1 / tracks)
    passive = {"none": 0, "S16": 11306, "S32": 63886}[t.wheel]
    assert (r["gap_angstrom"] == "") == (passive == 0)
    if passive:
        assert f("gap_angstrom") > 3 * 3.4 * 1.05
    assert int(r["atoms"]) == tracks * {9: 67684, 15: 67172}[d.program] + passive
    steps = 2 * math.ceil(0.5 * pitch * t.pitches / t.dt)
    for key, x in dict(
        program=d.program,
        tracks=tracks,
        driver_start=t.start,
        setup=t.setup,
        span_delta=t.dx,
        axial_delta=t.dz,
        scale=t.scale,
        pitches=t.pitches,
        pitch_ps=pitch,
        gain=d.gain,
        load_pn_nm=load,
        nominal_span_angstrom=d.span,
        nominal_axial_angstrom=d.axial,
        span_angstrom=d.span + t.dx,
        axial_angstrom=d.axial + t.dz,
        clock=(-t.start) % 32,
        torque_pn_nm=load * d.gain / 4,
        support_nn=8,
        ratio=0.25,
        dt_ps=t.dt,
        requested_steps=steps,
        target_driver_rad_ps=target,
        passive_sites=passive,
    ).items():
        same(key, x)
    same("ideal_work_ev", math.tau * abs(load) * t.pitches / (32 * EV_TO_PN_NM))
    same("drag_ev_ps", abs(load * 4 / (EV_TO_PN_NM * target)))
    for k, rate in (("driver", target), ("follower", -target * 0.25)):
        inertia = f(k + "_inertia_ev_ps2")
        initial = 0.0 if cold else 0.5 * inertia * rate**2
        same("initial_" + k + "_ke_ev", initial)
        if r["status"] != "unseated":
            same("delta_" + k + "_ev", 0.5 * inertia * f("final_" + k + "_rad_ps") ** 2 - initial)
    if r["status"] == "unseated":
        assert r["admissible"] == "False" and r["failures"] == "unseated"
        assert f("credit") == f("steps") == 0
        return
    done = r["status"] == "completed"
    assert int(r["steps"]) <= steps
    if done:
        assert int(r["steps"]) == steps
    same("elapsed_ps", f("steps") * t.dt)
    same("net_work_ev", math.tau * f("driver_turns") * f("torque_pn_nm") / EV_TO_PN_NM)
    same("peak_reaction_nn", max(f("peak_driver_nn"), f("peak_follower_nn")))
    assert f("positive_work_ev") + 1e-8 >= max(f("net_work_ev"), 0)
    assert f("mount_heat_ev") >= 0 and f("load_work_ev") >= 0
    same("delta_spring_ev", 0.5 * f("spring_ev_a2") * f("final_travel_angstrom") ** 2)
    same("delta_translation_ev", 0.5 * f("mass_ev_ps2_a2") * f("final_velocity_angstrom_ps") ** 2)
    change = sum(
        f("delta_" + part + "_ev")
        for part in ("driver", "follower", "contact", "translation", "spring")
    )
    same("delta_energy_ev", change)
    loss = f("load_work_ev") + f("mount_heat_ev")
    err = f("net_work_ev") - loss - change
    same("energy_error_ev", err)
    same("energy_error_fraction", abs(err) / max(f("positive_work_ev"), loss, abs(change), 1e-8))
    same("work_vs_ideal", f("load_work_ev") / f("ideal_work_ev"))
    if done:
        same("delivery_fraction", f("load_work_ev") / (f("positive_work_ev") + max(-change, 0)))
    else:
        assert r["delivery_fraction"] == ""
    if r["ratio_fraction"]:
        same("ratio_fraction", -4 * f("follower_turns") / f("driver_turns"))
    rate = -target / (4 * math.tau)
    same("throughput", f("follower_turns") / (rate * f("elapsed_ps")))
    late_ps = f("elapsed_ps") - int(r["steps"]) // 2 * t.dt
    same("late_throughput", (f("follower_turns") - f("halfway_follower_turns")) / (rate * late_ps))
    checks = dict(
        completed=done,
        ratio=bool(r["ratio_fraction"]) and abs(f("ratio_fraction") - 1) <= 0.05,
        throughput=0.8 <= f("throughput") <= 1.2,
        settled=0.9 <= f("late_throughput") <= 1.1,
        support=f("peak_reaction_nn") <= 8,
        clearance=f("min_r_over_sigma") >= 0.68,
        phase=f("peak_phase_teeth") <= 0.3,
        energy=done
        and f("energy_error_fraction") <= 0.005
        and 0 <= f("delivery_fraction") <= 1 + 2 * f("energy_error_fraction") + 1e-8,
    )
    assert r["failures"].split() == [k for k, v in checks.items() if not v]
    assert r["admissible"] == str(all(checks.values()))
    same("credit", min(f("work_vs_ideal"), 1.0) if all(checks.values()) else 0.0)


def verify_table(folder, fw):
    import csv
    import json

    from atompile.fetch import digest

    report = importlib.import_module("flywheel_report")
    data = json.loads((folder / "flywheel.json").read_bytes())
    table = folder / "flywheel-trials.csv"
    assert data["trials_sha256"] == digest(table)
    assert data["script"] == digest(Path(fw.__file__))
    assert all(digest(Path("scripts", name)) == h for name, h in data["scripts"].items())
    assert (
        data["snapshot"]
        == json.loads(Path("reports/snapshots.json").read_bytes())["snapshots"]["atompile"][
            "sha256"
        ]
    )
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == data["rows"]
    seen = set()
    total = 0
    for stage, stat in data["stages"].items():
        measurements = [r for r in rows if r["stage"] == stage]
        if stage == "paired":
            plan = list(fw.comparison()) + list(report.extra.long_trials())[:4]
        else:
            plan = report.planned(stage, [])
        assert len(plan) == len(measurements) == stat["trials"]
        assert sum(int(r["steps"]) for r in measurements) == stat["steps"]
        assert sum(r["admissible"] == "True" for r in measurements) == stat["passes"]
        for t, r in zip(plan, measurements, strict=True):
            assert r["host"] == stat["host"]
            verify_row(r, t)
            k = r["host"], t
            if k not in seen:
                total += int(r["steps"])
                seen.add(k)
        for p in stat.get("checks", []):
            assert p["observations"] == 65 and p["axial_gap"] > 10.71
            assert p["full_inertia"] == pytest.approx(p["reduced_inertia"], rel=2e-14)
            assert max(p["max_abs_delta"].values()) < 1e-8
    assert data["by_build"] == dict(trajectories=len(seen), steps=total)
    assert data["physical_settings"] == len({t for host, t in seen})
    return rows, data


def test_complete_inertia_comparison(fw):
    rows, data = verify_table(Path("reports"), fw)
    stage = data["stages"]
    assert len(rows) == 270 and sum(x["trials"] for x in stage.values()) == 270
    assert sum(v["samples"] for v in data["geometry"].values()) == 9608
    for r in data["geometry"].values():
        assert max(r["contact_errors"].values()) < 1e-8
        assert r["atoms"] == sum(r["counts"])
        assert r["counts"][2] == 63886
        assert len(r["counts"]) == 5
        assert r["max_xyz_error_angstrom"] < 6e-11
    assert set(data["duration"]) == {"mac", "linux"}
    for host, record in data["duration"].items():
        items = [r for r in rows if r["stage"] == "fine_" + host]
        assert len(items) == 6 and record["confirmed"] == (4 if host == "mac" else 2)
        for cycle, entry in zip(items, record["series"], strict=True):
            assert cycle["wheel"] == entry["wheel"] and float(cycle["dt_ps"]) == entry["dt_ps"]
            peaks = entry["peaks"]
            count = int(cycle["steps"])
            assert len(peaks) == 3 and sum(p["samples"] for p in peaks) == count + 1
            assert max(p["peak_reaction_nn"] for p in peaks) == pytest.approx(
                float(cycle["peak_reaction_nn"])
            )
            for i, item in enumerate(peaks):
                assert item["interval"] == i + 1
                assert item["samples"] == count // 3 + int(i == 2)
                assert i * (count // 3) <= item["step_at_peak"] < i * (count // 3) + item["samples"]
                assert item["time_ps"] == pytest.approx(entry["dt_ps"] * item["step_at_peak"])
                assert bool(item["over_limit"]) == (item["peak_reaction_nn"] > 8)
                assert 0 <= item["over_limit"] <= item["samples"]
                assert item["support"] in ("input", "output")
                assert item["max_abs_contact_delta"] < 1e-7
        assert [r["admissible"] for r in items if r["wheel"] == "S32"] == ["False", "True", "False"]
        series = [e for e in record["series"] if e["wheel"] == "S32"]
        assert [[p["over_limit"] for p in e["peaks"]] for e in series] == [
            [0, 123, 0],
            [0, 0, 0],
            [0, 1110, 0],
        ]
        worst = series[-1]["peaks"][1]
        assert worst["support"] == "input" and 8.754 < worst["peak_reaction_nn"] < 8.756
        assert abs(worst["time_ps"] - 8578.88) < 0.003
        assert all(r["admissible"] == "False" for r in items if r["wheel"] == "none")
    selected = defaultdict(set)
    for step, n in ((20, 4), (10, 3), (5, 4)):
        cohort = [
            r
            for r in rows
            if r["stage"] in ("paired", "refine")
            and int(r["setup"])
            and float(r["dt_ps"]) * 1000 == step
        ]
        assert len(cohort) == 48
        summary = data["disturbed"]["first_host"][str(step)]
        for name in ("S32", "none"):
            x = [r for r in cohort if r["wheel"] == name]
            assert len(x) == summary[name]["n"] == 24
            assert (
                sum(r["admissible"] == "True" for r in x)
                == summary[name]["passed"]
                == (n if name == "S32" else 0)
            )
            assert np.mean([float(r["credit"]) for r in x]) == pytest.approx(
                summary[name]["mean_credit"]
            )
            for r in x:
                if r["admissible"] == "True":
                    selected[r["case"], int(r["setup"])].add(step)
    stable = sorted([name, i] for (name, i), steps in selected.items() if len(steps) == 3)
    assert stable == [["B", i] for i in (2, 3, 4)]
    assert stable == data["disturbed"]["repeated_on_second_host"]
    assert stable == data["disturbed"]["all_three_steps"]["S32"]
    assert [r["case"] for r in rows if r["stage"] == "pilot" and r["admissible"] == "True"] == list(
        fw.CASES
    )
    assert all(
        r["wheel"] == "none" for r in rows if r["stage"] == "short" and r["admissible"] == "True"
    )


def verify_support_table(folder, study):
    """Recover calibration choices and the primary estimate from flattened trial readings."""
    import csv
    import json

    from atompile.fetch import digest

    cfg = study.configuration()
    table = folder / "drive-support.csv"
    result = json.loads((folder / "drive-support.json").read_bytes())
    assert digest(table) == result["sha256"]
    assert result["config"] == digest(study.PLAN) and result["snapshot"] == cfg["snapshot"]
    assert all(digest(Path("scripts", f)) == h for f, h in result["scripts"].items())
    with table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == result["rows"]
    assert result["steps"] == sum(int(r["steps"]) for r in rows)
    assert len({r["result_sha256"] for r in rows}) == len(rows)
    decision = result["decision"]
    choices = decision["choices"]
    assert decision["calibration"] == result["stages"]["calibration"]["sha256"]
    assert set(r["stage"] for r in rows) == set(result["stages"])
    groups = defaultdict(list)
    evaluation = {}
    for phase, info in result["stages"].items():
        plan = study.schedules(cfg, phase, choices)
        items = [r for r in rows if r["stage"] == phase]
        assert len(items) == info["rows"]
        assert sum(int(r["steps"]) for r in items) == info["steps"]
        assert sum(r["admissible"] == "True" for r in items) == info["passes"]
        assert info["lock"] == (None if phase == "calibration" else result["selection"])
        for r, (setting, i, t) in zip(items, plan, strict=True):
            verify_row(r, t)
            assert r["host"] == "Linux" and int(r["index"]) == i
            k, z, g = (float(r[key]) for key in ("stiffness_n_m", "damping_ratio", "gain"))
            assert (k, z, g) == setting
            spring = k / 16.02176634
            assert float(r["spring_ev_a2"]) == pytest.approx(spring, rel=1e-10)
            assert float(r["damping_ev_ps_a2"]) == pytest.approx(
                2 * z * math.sqrt(spring * float(r["mass_ev_ps2_a2"])), rel=1e-10
            )
            score = float(r["delivery_fraction"]) if r["admissible"] == "True" else 0.0
            assert float(r["delivery_with_failures"]) == score
            roles = {
                k
                for k, v in choices.items()
                if tuple(v) == setting and (phase != "duration" or k in {"original", "robust"})
            }
            assert set(r["roles"].split()) == roles
            if phase == "calibration":
                groups[setting].append(score)
            if phase == "evaluation":
                for role in roles:
                    assert (role, t.dt, i) not in evaluation
                    evaluation[role, t.dt, i] = r
    assert len(groups) == 45 and all(len(v) == 9 for v in groups.values())
    for r in decision["ranking"]:
        a = groups[tuple(r["setting"])]
        worst = sorted(range(9), key=a.__getitem__)[:3]
        assert r["worst"] == worst
        assert r["mean"] == pytest.approx(np.mean(a))
        assert r["robust"] == pytest.approx((np.mean(a) + np.mean(sorted(a)[:3])) * 0.5)

    def best(metric):
        def value(row):
            k, z, g = row["setting"]
            return -row[metric], -row["mean"], g, k, z

        return min(decision["ranking"], key=value)["setting"]

    assert choices["mean"] == best("mean")
    k, z, g = best("robust")
    assert choices["robust"] == [k, z, g]
    assert choices["original"] == cfg["original"]
    assert choices["support_only"] == [k, z, cfg["original"][2]]
    assert choices["gain_only"] == cfg["original"][:2] + [g]
    if not evaluation:
        return
    for dt in cfg["evaluation"]["steps_ps"]:
        table = result["comparison"]["steps"][str(dt)]
        outcomes = {}
        for name, label in table["arms"].items():
            data = [evaluation[name, dt, i] for i in range(1, 33)]
            passed = [r for r in data if r["admissible"] == "True"]
            outcomes[name] = np.array([float(r["delivery_with_failures"]) for r in data])
            assert label["passed_ids"] == [int(r["index"]) for r in passed]
            assert label["score"] == pytest.approx(outcomes[name].mean())
            assert label["failures"] == Counter(k for r in data for k in r["failures"].split())
            assert label["passed_metrics"]["n"] == len(passed)
            if passed:
                for key in (
                    "mount_heat_ev",
                    "peak_reaction_nn",
                    "delivery_fraction",
                    "load_work_ev",
                ):
                    assert label["passed_metrics"][key] == pytest.approx(
                        np.mean([float(r[key]) for r in passed])
                    )
        pair = table["robust_minus_original"]
        diff = outcomes["robust"] - outcomes["original"]
        assert pair["difference"] == pytest.approx(diff.mean())
        if "interval" in pair:
            assert dt == 0.005
            rng = np.random.default_rng(991036)
            draws = []
            for name in ("mount", "overload", "reverse"):
                scores = [
                    v
                    for i, v in enumerate(diff, 1)
                    if evaluation["original", dt, i]["condition"] == name
                ]
                draws.append(rng.choice(scores, (8192, len(scores))))
            means = np.concatenate(draws, axis=1).mean(axis=1)
            assert pair["interval"] == pytest.approx(np.percentile(means, [5, 95]), abs=1e-14)
        else:
            assert dt == 0.0025
    if "duration" in result["stages"]:
        for entry in result["extension"]:
            r = next(
                q
                for q in rows
                if q["stage"] == "duration"
                and int(q["index"]) == entry["index"]
                and float(q["dt_ps"]) == entry["dt_ps"]
                and [float(q[k]) for k in ("stiffness_n_m", "damping_ratio", "gain")]
                == entry["setting"]
            )
            if r["status"] == "completed":
                blocks = entry["peaks"]
                assert len(blocks) == 3
                assert max(b["peak_reaction_nn"] for b in blocks) == pytest.approx(
                    float(r["peak_reaction_nn"])
                )


def test_support_results(fw):
    verify_support_table(Path("reports"), importlib.import_module("drive_support"))


def test_multiple_tracks_on_the_same_shafts(fw):
    import csv

    report = importlib.import_module("stack_report")
    path = Path("reports") / report.NAME
    if not path.with_suffix(".json").exists():
        pytest.skip("Collect the multi-track screen")
    doc = report.base.read(path.with_suffix(".json"))
    assert doc["development"] == report.DEVELOPMENT
    assert doc["sha256"] == report.digest(path.with_suffix(".csv"))
    assert doc["source"]["script"] == report.digest(Path(report.screen.__file__))
    assert doc["source"]["builder"] == report.digest(Path(report.screen.stack.__file__))
    with path.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == doc["rows"] == 51
    assert sum(int(r["steps"]) for r in rows) == doc["steps"]
    errors = []
    by_size = defaultdict(list)
    for i, (r, (t, stack)) in enumerate(zip(rows, report.screen.familiar(), strict=True)):
        assert int(r["row"]) == i
        assert r["host"] == "Linux" and r["stage"] == "development"
        verify_row(r, t, stack=stack)
        assert float(r["track_gap_angstrom"]) > report.screen.stack.MIN_GAP
        assert (not r["max_contact_error"]) == (r["status"] == "unseated")
        if r["max_contact_error"]:
            errors.append(float(r["max_contact_error"]))
        value = float(r["delivery_fraction"]) if r["admissible"] == "True" else 0.0
        assert float(r["delivery_with_failures"]) == value
        by_size[r["tracks"]].append(r)
    assert min(errors) >= 0 and max(errors) == doc["largest_contact_error"] < 1e-8
    assert set(by_size) == set(doc["tracks"]) == {"2", "3", "4"}
    assert len(by_size["2"]) == doc["reference_runs"] == 3
    for n, group in by_size.items():
        for label, info in doc["tracks"][n].items():
            sub = [r for r in group if label in (r["condition"], "all")]
            assert len(sub) == info["rows"]
            assert sum(r["admissible"] == "True" for r in sub) == info["passing"]
            assert Counter(k for r in sub for k in r["failures"].split()) == info["failures"]
            values = [float(r["peak_reaction_nn"]) for r in sub if r["peak_reaction_nn"]]
            assert info["peak_nn"] == [min(values), max(values)]
            assert info["under_limit"] == sum(x <= 8 for x in values)
            assert info["mean_credit"] == pytest.approx(
                np.mean([float(r["delivery_with_failures"]) for r in sub])
            )
    if Path("reports/reducer-game.csv").is_file():
        with Path("reports/reducer-game.csv").open() as stream:
            controls = {
                r["setup"]: r
                for r in csv.DictReader(stream)
                if r["stage"] == "development"
                and [
                    float(r[k])
                    for k in (
                        "nominal_span_angstrom",
                        "nominal_axial_angstrom",
                        "stagger_teeth",
                        "stiffness_n_m",
                        "damping_ratio",
                        "gain",
                    )
                ]
                == [121.55, 3.5, 0.5, 100, 0.3, 1.4]
            }
        for r in by_size["2"]:
            prior = controls[r["setup"]]
            for key in r.keys() & prior.keys() - {"result_sha256"}:
                assert r[key] == prior[key] or float(r[key]) == float(prior[key])


def test_held_out_torque_game(fw):
    """Independently recheck every exported trial and the paired estimates."""
    import csv
    import json

    from atompile.fetch import digest

    g = importlib.import_module("reducer_match")
    replay = importlib.import_module("reducer_replay")
    folder = Path("reports")
    doc = json.loads((folder / "reducer-game.json").read_bytes())
    src = folder / "reducer-game.csv"
    assert doc["protocol"] == digest(g.PLAN) and doc["sha256"] == digest(src)
    cfg = g.setup()
    with src.open(newline="") as f:
        records = list(csv.DictReader(f))
    assert len(records) == doc["measurements"] == 1174
    new = [r for r in records if r["reused"] == "False"]
    assert len(new) == doc["new_integrations"] == 1118
    assert sum(int(r["steps"]) for r in new) == doc["new_steps"] == 824928000
    assert doc["builds"] == {
        **{k: y[0] for k, y in doc["selection"]["choices"].items()},
        "original": cfg["benchmark"],
    }
    groups = {
        "development": list(g.policies(cfg, "fixed")),
        "validation": [p for v in doc["shortlist"]["choices"].values() for p in v],
        "test": list(doc["builds"].values()),
        "duration": list(doc["builds"].values()),
    }
    paired = defaultdict(dict)
    for phase, menu in groups.items():
        rows = [r for r in records if r["stage"] == phase]
        for r, task in zip(rows, g.schedule(cfg, phase, menu), strict=True):
            params, index, trial = task
            assert g.signed(task) == r["task_sha256"] and int(r["index"]) == index
            assert params == tuple(float(r[k]) for k in ("stiffness_n_m", "damping_ratio", "gain"))
            verify_row(r, trial)
            score = float(r["delivery_fraction"]) if r["admissible"] == "True" else 0.0
            assert float(r["delivery_with_failures"]) == score
            if phase in ("test", "duration"):
                roles = {
                    k
                    for k, p in doc["builds"].items()
                    if g.job(g.action(cfg, p, trial), index, trial, trial.dt, trial.pitches) == task
                }
                assert roles == set(r["roles"].split())
                for role in roles:
                    group = paired[phase, r["dt_ps"], role]
                    assert index not in group
                    group[index] = (score, r["admissible"] == "True")
    for phase, key in [("test", "comparison"), ("duration", "duration")]:
        for dt, item in doc[key]["steps"].items():
            scores = {}
            for k, z in (item["arms"] if phase == "test" else item).items():
                group = paired[phase, dt, k]
                assert set(group) == set(g.frames(cfg, phase))
                use = {i: a for i, a in group.items() if i or phase == "duration"}
                assert [i for i, (_, passed) in use.items() if passed] == z["passed_ids"]
                scores[k] = np.array([a[0] for a in use.values()])
                assert scores[k].mean() == pytest.approx(z["score"])
            if phase == "test":
                v = scores["scheduled"] - scores["fixed"]
                pair = item["contrasts"]["scheduled_minus_fixed"]
                assert v.mean() == pytest.approx(pair["difference"])
                if dt == "0.005":
                    b = cfg["test"]["bootstrap"]
                    rng = np.random.default_rng(b["seed"])
                    draws = np.zeros(b["draws"])
                    for c in b["strata"]:
                        group = [
                            j - 1 for j, t in g.frames(cfg, phase).items() if j and t.condition == c
                        ]
                        draws += v[rng.choice(group, (len(draws), len(group)))].sum(1)
                    assert np.quantile(draws / 32, b["quantiles"]) == pytest.approx(
                        pair["interval"]
                    )
    menu, triples, payoffs = replay.game()
    assert payoffs.shape == (len(menu), len(triples)) == (1536, 84)
    assert np.max(np.min(payoffs, axis=1)) == pytest.approx(0.46322908010298025)
    with pytest.raises(ValueError):
        replay.inputs(folder, "test")
