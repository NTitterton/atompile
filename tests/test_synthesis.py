import copy
import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears.parts import REFERENCE
from nanollm.synthesis import space, teachers

CFG = json.loads(Path("configs/synthesis.json").read_bytes())


def test_separated_assembly_windows():
    known = set()
    for pair in CFG["training_pairs"]:
        seen = {}
        for role in ("supervision", "play", "validation", "test"):
            windows = space.windows(CFG, role, pair)
            assert len(windows) == len(set(windows))
            assert not known.intersection(windows)
            known.update(windows)
            if role != "supervision":
                exams = space.requests(CFG, role, pair)
                assert [r.window for r in exams] == windows
                assert all(space.Request.read(r.record()) == r for r in exams)
                assert len({(r.support, r.goal) for r in exams}) == 6
                seen[role] = set(abs(r.load) for r in exams), set(r.pitch for r in exams)
                for i, r in enumerate(exams):
                    cases = space.stresses(CFG, r, role, i)
                    assert len(cases) == 1 + CFG[role]["stresses"] and cases[0] == {}
                    assert cases[1]["start"] % 2 == int(role == "test")
                    assert cases[2]["load_pn_nm"] == round(1.4 * r.load)
        for role, props in seen.items():
            for other, peer in seen.items():
                if role != other:
                    assert all(a.isdisjoint(b) for a, b in zip(props, peer, strict=True))
    with pytest.raises(ValueError):
        space.requests(CFG, "play", "S16-S8")
    assert len(space.requests(CFG, "test", "S16-S8")) == 24
    with pytest.raises(ValueError):
        space.Window("S8-S8", 55, 0, 810, 36)
    with pytest.raises(ValueError):
        space.Window("S8-Z9", 60, 0, 360, 36)
    assert space.program_codes(space.CENTER) == ["000", "100", "204", "303", "400"]


@pytest.fixture(scope="module")
def domain():
    if not REFERENCE.is_file():
        pytest.skip("Needs the CAD gear collection")
    return space.Domain()


def test_edited_assemblies(domain):
    for pair in CFG["training_pairs"] + CFG["transfer_pairs"]:
        spec = space.requests(CFG, "test", pair)[0]
        n = int(pair.split("-")[1][1:])
        assert np.prod(list(map(len, domain.choices(pair)))) == 121968 * n
        unchanged, mount = domain.build(spec.window, space.CENTER)
        assert mount.span == spec.window.span and mount.axial == spec.window.axial
        edited, moved = domain.build(spec.window, (1, 2, 0, 6, n - 1), start=3)
        assert moved.clock == n - 4 and moved.axial == mount.axial + 3
        assert moved.span == pytest.approx(mount.span - 1)
        assert len(edited.driver.atoms) < len(unchanged.driver.atoms)
        assert len(edited.follower.atoms) < len(unchanged.follower.atoms)
        with pytest.raises(ValueError):
            domain.build(spec.window, (1, 1, 1, 1, n))
        invalid = min(set(range(61)) - set(domain.cuts))
        with pytest.raises(ValueError):
            domain.build(spec.window, (invalid, 1, 1, 1, 1))
    assert space.robustness([dict(utility=x) for x in (1, -1, 0)]) == -0.25


def test_supervision_with_real_motion(domain, tmp_path):
    if not Path("src/nanollm/gears/_trajectory.so").is_file():
        pytest.skip("Build contact kernels")
    cfg = copy.deepcopy(CFG)
    cfg["training_pairs"] = ["S8-S8"]
    cfg["supervision"].update(programs=2, windows_per_pair=1, pitches=1)
    teachers.teach(cfg, tmp_path, jobs=2)
    teachers.teach(cfg, tmp_path, jobs=1)
    ((w, moves, trials),) = list(teachers.read_competitions(cfg, domain, tmp_path))
    assert moves[0] == space.CENTER
    labels = list(teachers.winners(cfg, w, moves, trials))
    assert len(labels) == 6
    for req, best, result, observed in labels:
        assert result["utility"] >= observed["utility"]
        assert best in moves
        assert space.rerate(result, req.support, req.goal) == result
    path = tmp_path / "S8-S8/sample-0000.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="damaged"):
        list(teachers.read_competitions(cfg, domain, tmp_path))


def test_observation_is_target_free_and_checks_sensor(domain, tmp_path):
    from dataclasses import replace

    from nanollm.synthesis import questions

    cfg = copy.deepcopy(CFG)
    cfg["training_pairs"] = ["S8-S8"]
    cfg["play"]["requests_per_pair"] = 2
    if not Path("src/nanollm/gears/_trajectory.so").is_file():
        pytest.skip("Build contact kernels")
    target = tmp_path / "questions"
    questions.freeze(cfg, domain, target, tmp_path, "play", jobs=1)
    rows = questions.read(cfg, domain, target, "play")
    assert len(rows) == 2 and rows[0].program is None
    control = rows[0].cache_input(domain)
    teaching = replace(rows[0], role="supervision", program=(0, 1, 2, 3, 4), teacher_utility=0.1)
    trained = teaching.cache_input(domain)
    assert trained.prompt == control.prompt and trained.id == control.id
    assert questions.Observation.read(trained, domain).program == (0, 1, 2, 3, 4)
    with pytest.raises(ValueError, match="Only supervision"):
        replace(teaching, role="play")
    with pytest.raises(ValueError, match="reference observation"):
        replace(teaching, reference=dict(teaching.reference, status="completed", clock=2))
    with pytest.raises(ValueError, match="Lock"):
        questions.freeze(cfg, domain, target, tmp_path, "test")
    with pytest.raises(ValueError, match="Unverified"):
        questions.Observation.read(replace(trained, prompt=trained.prompt + " changed"), domain)


def test_portable_teachers_and_condition_receipts(tmp_path, domain):
    import pyarrow.parquet as pq

    from atompile.assemblies import add_release, build, runs
    from atompile.release import Package
    from nanollm.synthesis import questions

    if not Path("src/nanollm/gears/_trajectory.so").is_file():
        pytest.skip("Build contact kernels")
    cfg = copy.deepcopy(CFG)
    cfg["training_pairs"] = ["S8-S8"]
    cfg["supervision"].update(windows_per_pair=1, programs=3)
    for key in ("play", "validation"):
        cfg[key]["requests_per_pair"] = 1
    src = tmp_path / "teachers"
    dest = tmp_path / "tables"
    teachers.teach(cfg, src, jobs=1)
    for key in ("supervision", "play", "validation"):
        questions.freeze(cfg, domain, tmp_path / "questions", src, key, jobs=1)
    study = build(tmp_path, dest, cfg, complete=False)
    assert study["counts"]["assembly_scores"]["train"] == 18
    assert (
        sum(r["chosen"] for r in pq.read_table(dest / "assembly_scores-train.parquet").to_pylist())
        == 6
    )
    assert pq.read_table(dest / "assembly_prompts-play.parquet")["target"].null_count == 1
    assert pq.read_table(dest / "assembly_motion-train.parquet").num_rows == 3
    package = Package(tmp_path / "release")
    add_release(package, dest, REFERENCE)
    assert package.totals == study["counts"]
    req = space.requests(cfg, "play", "S8-S8")[0]
    cases = space.stresses(cfg, req, "play", 0)
    outcome = [domain.measure((req, space.CENTER, c, 2, 0.02)) for c in cases]
    attempt = dict(program=space.CENTER, outcomes=outcome, utility=space.robustness(outcome))
    rows = list(
        runs(cfg, domain, "play", req, 0, attempt, "policy", cases, epoch=1, opponent=4, reward=0.5)
    )
    assert len(rows) == 3 and all(r["opponent"] == 4 for r in rows)
    assert rows[-1]["driver_start"] % 2 == 0 and rows[-1]["load_pn_nm"] == round(req.load * 1.4)
    attempt.update(utility=2.0)
    with pytest.raises(ValueError, match="utility"):
        list(runs(cfg, domain, "play", req, 0, attempt, "policy", cases))
    meta = dest / "manifest.json"
    data = teachers.load(meta)
    del data["files"]["assembly_motion-train.parquet"]
    meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Missing"):
        add_release(Package(tmp_path / "release2"), dest, REFERENCE)


def test_export_preserves_labels_despite_roundoff():
    import math
    from types import SimpleNamespace

    from atompile.assemblies import check_supervision

    ref = {
        "utility": 0.46201409016739886,
        "steps": 24,
        "admissible": True,
        "min_r_over_sigma": 0.72,
    }
    target = SimpleNamespace(reference=ref, teacher_utility=0.72, program=(3, 1, 2, 5, 1))
    calc = dict(ref, utility=0.4620140901673988)
    best = {"utility": math.nextafter(0.72, 0.0)}
    check_supervision(target, list(target.program), best, calc)
    assert target.reference == ref and target.teacher_utility == 0.72
    for choice, score, reference in (
        ((3, 1, 2, 5, 2), best, calc),
        (target.program, dict(utility=0.720000000001), calc),
        (target.program, dict(utility=float("inf")), calc),
        (target.program, best, dict(calc, min_r_over_sigma=math.nextafter(0.72, 0))),
        (target.program, best, dict(calc, utility=ref["utility"] + 3 * math.ulp(ref["utility"]))),
        (target.program, best, dict(calc, admissible=False)),
    ):
        with pytest.raises(ValueError, match="Changed supervision target"):
            check_supervision(target, choice, score, reference)
