from __future__ import annotations

import copy
import itertools

import pytest

from atompile import light_drive as r
from atompile.fetch import digest


def load(angle=30, valid=True, returns=True):
    return dict(
        mass_mDa=r.MASS,
        nominal_pN_nm=1070,
        valid=8 if valid else 7,
        returned=8 if returns else 7,
        successes=8 if valid and returns and 20 <= angle <= 40 else 7,
        passed=valid and returns and 20 <= angle <= 40,
        directions={
            k: dict(
                load=1070 if k[-1] == "+" else -1070,
                valid=i > 0 or valid,
                returns=i > 0 or returns,
                status="resolved" if i > 0 or valid else "stopped",
                passed=i > 0 or valid and returns and 20 <= angle <= 40,
                along_mdeg=30 if i else angle if valid else None,
            )
            for i, k in enumerate(r.SIGNS)
        },
    )


def item(i=0, **kw):
    return r.static(f"gear-{i}", f"{i:064x}", load(**kw))


def choice():
    row = item()
    return dict(panel="bridges", order=[row], selected=row["name"])


def moves(value=300):
    def one(k):
        return dict(
            rejected=[],
            ok=True,
            first=True,
            steps=124,
            controller_steps=8,
            work_eV=9.5,
            uniform_eV=8.0,
            supply_eV=13.0,
            torque_pN_nm=value + (k[-1] == "5fs"),
        )

    return {
        (*k, d): one(k)
        for k, d in itertools.product(r.layout(choice()["selected"]), r.drive.DIRECTIONS)
    }


def test_rules_and_legacy_drawing():
    cfg = r.settings()
    bodies, table = r.four(cfg)
    assert len(bodies) == 83
    assert len(table["jobs"]) == 207
    old = r.source(cfg, "four-cuts")
    assert len(set(bodies) & set(old["results"])) == 4
    for name in bodies.keys() & old["results"].keys():
        assert bodies[name]["removed"] == old["drawings"][name]["removed"]
        seen = r.static(name, bodies[name]["carbon_sha256"], old["results"][name])
        assert seen["signs"].count("pass") == old["results"][name]["successes"]


def test_declaration_and_order():
    rows = [
        item(1),
        item(2, angle=32),
        item(3, angle=45),
        item(4, angle=40),
        item(5, returns=False),
        item(6, valid=False, returns=False),
        item(7, angle=30),
    ]
    expected = [1, 7, 2, 4, 3, 5, 6]
    assert [int(x["carbon_sha256"], 16) for x in r.rank("bridges", rows[::-1])] == expected
    assert rows[3]["passed"] and rows[3]["minimum_margin_mdeg"] == 0
    assert rows[5]["minimum_margin_mdeg"] is None
    with pytest.raises(ValueError):
        r.rank("bridges", [rows[0], rows[0]])
    with pytest.raises(ValueError):
        r.rank("cuts", rows)
    with pytest.raises(ValueError):
        r.order(dict(rows[1], minimum_margin_mdeg=float("inf")))


def test_recheck_load_and_actual_return():
    for change in (
        dict(mass_mDa=r.MASS + 1),
        dict(nominal_pN_nm=1071),
        dict(returned=7),
        dict(successes=4),
    ):
        with pytest.raises(ValueError):
            r.static("gear", "1" * 64, dict(load(), **change))
    for change in (dict(load=0), dict(valid=False), dict(returns=False), dict(along_mdeg=40.001)):
        raw = load()
        raw["directions"]["04+"].update(change)
        with pytest.raises(ValueError):
            r.static("gear", "2" * 64, raw)


def test_joint_count_and_slowest_start():
    data = moves()
    key = next(k for k in data if k[-2] == "1.25fs")
    data[key]["torque_pN_nm"] = 279
    first = r.result(choice(), data)
    assert first["motion"]["attempts"] == first["motion"]["passing"] == 32
    assert first["joint_pass"] and first["floor_pN_nm"] == 279
    assert first["steps"] == 124 * 64
    data[key].update(ok=False, first_failure=3, rejected=["phase"])
    second = r.result(choice(), data)
    assert not second["joint_pass"]
    assert second["floor_pN_nm"] is None
    assert second["motion"]["passing"] == 31
    assert second["motion"]["first_miss_window"] == {"3": 1}
    assert second["motion"]["mean_eV"] == 9.5 * 31 / 32
    del data[key]
    with pytest.raises(ValueError):
        r.result(choice(), data)


def test_no_promotion_of_near_miss():
    rec = choice()
    rec["order"] = [item(0, angle=42)]
    result = r.result(rec, moves(500))
    assert not result["joint_pass"] and result["motion"]["passing"] == 32
    rows = {k: dict(result, carbon_sha256=f"{i:064x}") for i, k in enumerate(r.PANELS)}
    info = r.compare(rows)
    assert not info["primary"] and info["winners"] == []
    for i, k in enumerate(("cuts", "paired", "evolved")):
        win = r.result(choice(), moves(299 if i == 1 else 310))
        rows[k] = dict(win, carbon_sha256=rows[k]["carbon_sha256"])
    assert r.compare(rows)["winners"] == ["cuts", "evolved"]
    wrong = copy.deepcopy(rows)
    wrong["bridges"]["joint_pass"] = True
    with pytest.raises(ValueError):
        r.compare(wrong)
    with pytest.raises(ValueError):
        r.compare(dict(rows, paired=rows["cuts"]))


def test_read_rejects_changed_digest_and_links(tmp_path):
    path = tmp_path / "table.json"
    path.write_text("{}")
    link = tmp_path / "link"
    link.symlink_to(path)
    pin = digest(path)
    assert r.read(path, pin) == {}
    with pytest.raises(ValueError):
        r.read(link, pin)
    with pytest.raises(ValueError):
        r.read(path, pin, 1)
    path.write_text("[]")
    with pytest.raises(ValueError):
        r.read(path, pin)


@pytest.mark.parametrize("panel", r.PANELS)
def test_compare_full_cohort_to_synthetic_panel(panel):
    cfg = r.settings()
    bodies, table = r.four(cfg)
    prior = r.source(cfg, "four-cuts")
    pins = cfg["sources"]
    sources = dict(
        zip(
            r.PANELS,
            ("all-cuts", "restored-paths", "paired-supports", "two-bridges", "evolving-paths"),
            strict=True,
        )
    )
    main, runner, roster, count, _ = r.PANELS[panel]
    report = dict(
        version=main + "-1",
        protocol=pins["configs/" + sources[panel] + ".json"],
        states=123,
        repeated=123,
        runner=pins[f"scripts/workshop/{runner}.py"],
    )
    proof = pins["reports/" + roster + ".json"]
    if panel == "cuts":
        results = {
            k: dict(mass_mDa=r.cut.GROUPS[row["group"]][-1]) for k, row in table["jobs"].items()
        }
        results.update(prior["results"])
        report.update(
            ranks=proof,
            original=pins["reports/four-cuts.json"],
            catalog=table["plan"],
            nominations=table["picks"],
            reused=list(prior["results"]),
            results=results,
        )
    else:
        items = {k: dict(bodies[k], name=k) for k in sorted(bodies)[:count]}
        report.update(
            choices=proof,
            nominal_pN_nm=1070,
            drawings=items,
            jobs={k: dict(carbon_sha256=d["carbon_sha256"], level=24) for k, d in items.items()},
            results={k: dict(mass_mDa=r.MASS) for k in items},
        )
    expected = r.drawings(panel, report, cfg)
    assert len(expected) == count
    with pytest.raises(ValueError):
        r.drawings(panel, dict(report, runner="0" * 64), cfg)
    with pytest.raises(ValueError):
        r.drawings(panel, dict(report, repeated=122), cfg)
    del report["results"][next(iter(expected))]
    with pytest.raises(ValueError):
        r.drawings(panel, report, cfg)
