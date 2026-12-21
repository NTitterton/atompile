import json
from collections import Counter
from pathlib import Path

import pytest

from nanollm.gears import speed


def cfg():
    return json.loads(Path("configs/speed.json").read_bytes())


def test_shape_catalog_uses_distinct_rows_and_one_swap():
    assert speed.kinds(0) == ()
    assert speed.kinds(12) == ("tip-", "tip+")
    assert speed.kinds(963) == ("flank-", "flank+", "upper-", "upper+", "lower-", "lower+")
    for mask in (-1, True, 2**10, 3.4):
        with pytest.raises(ValueError):
            speed.kinds(mask)
    p = [12, 963, 79.75, 6, 0]
    candidates = speed.substitutions([0, 12, 64, 963], p)
    assert len(set(map(tuple, candidates))) == 7 and candidates[0] == p
    for q in candidates[1:]:
        assert (q[0] == p[0]) ^ (q[1] == p[1]) and q[2:] == p[2:]
    with pytest.raises(ValueError):
        speed.substitutions([0, 12], p)


def test_survey_is_balanced_over_load_and_training_starts():
    plan = cfg()
    cases = speed.cases(plan["survey"], plan["variation"])
    assert len(cases) == 12 and len({(c["load_pn_nm"], c["pitch_ps"]) for c in cases}) == 12
    assert Counter(c["start"] for c in cases) == {0: 3, 2: 3, 4: 3, 6: 3}
    assert sum(c["cold"] for c in cases) == 3
    assert all(
        abs(c["span_delta"]) <= 0.23
        and abs(c["axial_delta"]) <= 0.92
        and 0.99 <= c["scale"] <= 1.01
        for c in cases
    )
    assert cases == speed.cases(plan["survey"], plan["variation"])
    assert cases != speed.cases(dict(plan["survey"], seed=193), plan["variation"])


def test_speed_replay_and_credit_do_not_drop_failures(tmp_path):
    good = dict(
        utility=0.6, status="completed", admissible=True, accurate=True, delivery_fraction=0.8
    )
    failed = dict(utility=-1, status="collision", admissible=False, accurate=False)
    summary = speed.summarize([good, failed, failed, good])
    assert (
        summary["credit"] == 0.4
        and summary["passes"] == 2
        and summary["utility"] == pytest.approx(-0.2)
    )
    assert summary["credit_by_speed"] == [0.8, 0, 0, 0.8]
    path = tmp_path / "record.json"
    speed.check(path, summary, verify=False)
    speed.check(path, dict(summary, credit=0.4 + 1e-15), verify=True)
    with pytest.raises(ValueError):
        speed.check(path, dict(summary, credit=0.4 + 1e-6), verify=True)
    with pytest.raises(FileNotFoundError):
        speed.check(tmp_path / "absent.json", summary, verify=True)
    with pytest.raises(ValueError):
        speed.summarize([dict(good, accurate=False)] * 4)


def search():
    return json.loads(Path("configs/speed-search.json").read_bytes())


def test_mutations_stay_on_grid_and_retain_both_gears():
    import numpy as np

    from nanollm.gears import speed_search as opt

    sets = [0, 1, 2, 4, 12, 16, 963]
    limits = cfg()["limits"]
    mutations = opt.Mutations(sets, limits)
    base = opt.initial([12, 963, 79.75, 6, 0], [16, 963, 80.5, -6, 10])
    assert len(set(map(tuple, base))) == 16
    full = 187**2 * len(opt.grid(limits["span"])) * len(opt.grid(limits["axial"])) * limits["clock"]
    assert full == 1116210480
    corners = [[0, 0, 77.5, -7, 15], [963, 12, 81.75, 7, 0]]
    rng = np.random.default_rng(2)
    for p in base + corners:
        for _ in range(4):
            for name in opt.OPERATIONS:
                assert opt.legal(mutations.propose(rng, name, p, base[3]), sets, limits)
    prob = np.full(len(opt.OPERATIONS), 1 / len(opt.OPERATIONS))
    i, a = opt.proposals(search(), 2, base, mutations, prob)
    j, b = opt.proposals(search(), 2, base, mutations, prob)
    assert np.array_equal(i, j) and a == b


def test_matches_and_selection_use_separate_cases():
    from nanollm.gears import speed_search as opt

    study, plan = cfg(), search()
    periods = set()
    for stage, count in [("training", 8), ("qualification", 25), ("selection", 37)]:
        c = opt.conditions(plan, stage, study["variation"], 1)
        assert len(c) == count
        assert len([d for d in c if d.get("cold")]) == count // 4
        times = {d["pitch_ps"] for d in c if "pitch_ps" in d}
        assert not times & periods
        periods.update(times)
        if stage == "training":
            assert opt.conditions(plan, stage, study["variation"], 2) != c
        else:
            assert c[0] == dict(start=2)
    good = dict(
        utility=0.7, status="completed", admissible=True, accurate=True, delivery_fraction=0.9
    )
    bad = dict(
        utility=-0.3, status="completed", admissible=False, accurate=True, delivery_fraction=0.95
    )
    assert opt.value([bad] + 4 * [good], screen=True) < opt.value([good] + 4 * [bad], screen=True)
    assert opt.value([good, good, bad, bad]) > opt.value([bad, bad, bad, bad])
    with pytest.raises(ValueError, match="reward"):
        opt.value([dict(good, utility=99)] * 4)


def test_holdout_counterbalances_starts_and_matches_repeats():
    from nanollm.gears import speed_test

    plan = json.loads(Path("configs/speed-test.json").read_bytes())
    suites = speed_test.suite(plan, cfg()["variation"])
    assert suites == speed_test.suite(plan, cfg()["variation"])
    cases = suites["confirm"]
    assert len(cases) == 385 and len(suites["groups"]) == 24
    assert len(suites["refine"]) == 97 and len(suites["long"]) == 49
    assert all(cases[c["index"]] == c for part in ("long", "refine") for c in suites[part])
    assert sum(c["trial"]["pitch_ps"] <= plan["fast_limit_ps"] for c in cases[1:]) == 240
    for i, group in enumerate(suites["groups"]):
        subset = [c["trial"] for c in cases if c["stratum"] == i]
        assert Counter(t["start"] for t in subset) == dict.fromkeys(range(8), 2)
        assert {(s["pitch_ps"], s["load_pn_nm"]) for s in subset} == {
            (group["pitch_ps"], group["load_pn_nm"])
        }
        assert all(sum(t["cold"] for t in subset[j : j + 4]) == 1 for j in range(0, 16, 4))
    for v in (
        cfg()["survey"],
        *(search()[stage] for stage in ("training", "qualification", "selection")),
    ):
        assert not set(v["load"]).intersection(plan["load"])


def test_holdout_declares_controls_before_test():
    from types import SimpleNamespace

    from nanollm.gears import speed_test

    s = cfg()
    env = SimpleNamespace(cfg=s, convert=lambda p: p, codes=[0, 5, 28, 59, 588, 963])
    selected = dict(
        expanded=dict(program=[588, 963, 79.5, 6.25, 4]),
        fixed=dict(program=s["anchor"]),
        standard=dict(program=s["prior"]),
    )
    ranking = [dict(program=p, credit=0.5) for p in (s["anchor"], s["prior"])]
    all_choices = speed_test.choices(env, ranking, selected)
    assert all_choices["new_mount"] == [28, 59, 79.5, 6.25, 4]
    assert all_choices["new_rows"] == [588, 963, 79.75, 6, 0]
    assert all_choices["intact"] == [0, 0, 79.5, 6.25, 4]
    assert all_choices["survey"] == s["prior"]
    with pytest.raises(ValueError, match="Illegal"):
        speed_test.choices(
            env, ranking, dict(selected, expanded=dict(program=[588, 3, 79.5, 6, 0]))
        )


def test_manual_masks_require_a_known_grid_and_safe_motion_limits(tmp_path):
    import argparse

    from nanollm import commands

    p = commands.configure(argparse.ArgumentParser(), "carve")
    paths = [
        str(tmp_path / "pair"),
        "--rows",
        "12",
        "963",
        "--span",
        "79.75",
        "--axial",
        "6",
        "--clock",
        "0",
    ]
    args = p.parse_args(paths)
    assert args.load == 810 and args.pitch == 54 and args.rows == [12, 963]
    for opts in [
        ["--rows", "-1", "0"],
        ["--clock", "16"],
        ["--span", "79.8751"],
        ["--axial", "7.5"],
        ["--load", "0"],
        ["--pitch", "100"],
        ["--dt", "0.00001"],
    ]:
        with pytest.raises(ValueError):
            commands.run(p.parse_args(paths + opts))
    assert not args.dest.exists()
    args.dest.mkdir()
    with pytest.raises(FileExistsError):
        commands.run(args)
    cuts = commands.configure(argparse.ArgumentParser(), "cuts")
    assert cuts.parse_args(["S16", "--all-rows"]).all_rows
    assert not cuts.parse_args(["S16"]).all_rows


def test_speed_end_to_end_replays_empty_engagements_and_policy(tmp_path, monkeypatch):
    from atompile import speed as export
    from atompile.release import Package
    from nanollm.gears import speed_search, speed_test, tournament

    class Unseated:
        codes = [0, 5, 28, 59, 963]
        original = {i: i for i in [0, 5, 28, 59]}

        def __init__(self, config):
            self.cfg = config

        def convert(self, p):
            return p

        def trial(self, job):
            return dict(
                status="unseated",
                reason="Test fixture",
                admissible=False,
                accurate=False,
                steps=0,
                utility=-1.0,
            )

        def archive(self):
            return dict(driver=self.codes, follower=self.codes)

    def no_binaries(config):
        return dict(
            plan=config, source={"_trajectory.so": "stub", "_contact.so": "stub"}, numpy="2"
        )

    def shapes(env):
        return (
            dict(split="reference", rotor=r, edit=i)
            for r in ("driver", "follower")
            for i in env.codes
        )

    monkeypatch.setattr(speed, "FullArena", Unseated)
    monkeypatch.setattr(tournament, "version", no_binaries)
    monkeypatch.setattr(export.tooth, "rotor_rows", shapes)
    root = tmp_path / "speed"
    study = cfg()
    plan = search()
    plan["training"]["rounds"] = 1
    for phase in ("qualification", "selection"):
        plan[phase].update(first=1, repeats=1)
    test = json.loads(Path("configs/speed-test.json").read_bytes())
    test["pitch"] = [21, 39]
    test["uncertainty"]["draws"] = 32
    speed.survey(root / "survey", study, 1)
    speed_search.run(root / "search", study, plan, 1)
    speed_test.run(root, study, plan, test, 1)
    dest = tmp_path / "tables"
    archive = export.build(root, dest, study, plan, test)
    assert archive["report"]["fast"]["stresses"] == 48
    assert archive["report"]["fast"]["contrasts"]["expanded_vs_anchor"]["passed"]["difference"] == 0
    earlier = tmp_path / "parent"
    earlier.mkdir()
    record = dict(experiment=dict(choices=dict(mix1=study["anchor"]), cfg=study))
    (earlier / "manifest.json").write_text(json.dumps(record))
    pkg = Package(tmp_path / "release")
    export.add_release(pkg, dest, earlier)
    assert pkg.totals["row_search"]["training"] == 3 * 16 * 2 * 8
    assert pkg.totals["row_holdout"]["confirm"] == 9 * 97
    assert pkg.totals["surface_rows"]["reference"] == 10
    got = export.pq.ParquetFile(dest / "row_search/training.parquet").read().to_pylist()
    assert sum(r["selected"] for r in got) == len(got) // 2
    assert all(r["credit"] == 0 for r in got)
    first = root / "search/expanded/train-000.json"
    recipe = json.loads(first.read_bytes())
    recipe["metrics"][0]["status"] = "completed"
    first.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="Corrupt"):
        speed_search.run(root / "search", study, plan, 1, verify=True)
    archive["report"]["fast"]["stresses"] = 0
    with pytest.raises(ValueError, match="Changed"):
        export.validate(dest, archive)


def test_replay_keeps_original_trial_numbers_across_integrations():
    from nanollm.gears.operating import condition

    plan = json.loads(Path("configs/speed-test.json").read_bytes())
    first = condition(cfg(), plan, "confirm", 161)
    assert first == condition(cfg(), plan, "refine", 161)
    assert first == condition(cfg(), plan, "long", 161)
    assert first["pitch_ps"] == 30 and first["load_pn_nm"] == 1250
    for key, idx in [("confirm", 0), ("long", 163), ("refine", 165), ("confirm", 385)]:
        with pytest.raises(ValueError):
            condition(cfg(), plan, key, idx)


def test_eligibility_explains_each_limit():
    from nanollm.gears.operating import failure

    ok = dict(
        status="completed",
        admissible=True,
        accurate=True,
        peak_reaction_nn=8,
        min_r_over_sigma=0.68,
        peak_phase_teeth=0.3,
        ratio_fraction=1.0,
    )
    assert failure(ok, 8) == ""
    miss = ok | dict(admissible=False)
    assert failure(miss | dict(status="collision"), 8) == "collision"
    assert failure(miss | dict(status="unseated"), 8) == "unseated"
    changed = dict(
        peak_reaction_nn=8.001,
        min_r_over_sigma=0.67999,
        peak_phase_teeth=0.301,
        ratio_fraction=1.051,
        accurate=False,
    )
    assert failure(miss | changed, 8) == "work balance, force, gap, ratio, phase"
    with pytest.raises(ValueError, match="Eligibility"):
        failure(ok | changed, 8)
    with pytest.raises(ValueError, match="Eligibility"):
        failure(miss, 8)


def test_full_speed_display_matches_measured_cases():
    import hashlib

    from nanollm.gears import speed_test

    report = Path("reports/speed.json")
    summary = json.loads(report.read_bytes())
    html = Path("examples/assembly/speed.html").read_text()
    payload = json.loads(
        html.split('<script id="measurements" type="application/json">')[1].split("</script>")[0]
    )
    assert payload["report"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert payload["programs"] == summary["choices"]
    plan = json.loads(Path("configs/speed-test.json").read_bytes())
    cases = speed_test.suite(plan, cfg()["variation"])
    assert set(payload["panels"]) == {"confirm", "refine", "long"}
    displayed = 0
    for stage, panels in payload["panels"].items():
        source = summary["all_speeds"] if stage == "confirm" else summary["repeats"][stage]
        assert len(panels) == len(cases["groups"]) == 24
        observed = set()
        for group, panel in enumerate(panels):
            assert (panel["pitch_ps"], panel["load_pn_nm"]) == (
                cases["groups"][group]["pitch_ps"],
                cases["groups"][group]["load_pn_nm"],
            )
            trials = [entry for entry in cases[stage] if entry["stratum"] == group]
            expected = [
                [
                    entry["index"],
                    *[
                        entry["trial"][k]
                        for k in ("start", "cold", "span_delta", "axial_delta", "scale")
                    ],
                ]
                for entry in trials
            ]
            assert panel["starts"] == expected
            observed.update(t[0] for t in expected)
            assert set(panel["results"]) == set(source["designs"])
            for name, records in panel["results"].items():
                assert len(records) == len(trials)
                assert (
                    sum(not values[0] for values in records)
                    == source["designs"][name]["groups"][group]["passes"]
                )
                displayed += len(records)
        assert len(observed) == source["stresses"]
    assert displayed == 4032
    assert payload["primary"] == summary["fast"]["contrasts"]["expanded_vs_anchor"]["passed"]
    for name, n in {"expanded": 65, "fixed": 70, "anchor": 37}.items():
        eligible = [
            r
            for group in payload["panels"]["confirm"]
            if group["pitch_ps"] <= payload["limit"]
            for r in group["results"][name]
        ]
        assert len(eligible) == 240
        assert sum(not r[0] for r in eligible) == n
