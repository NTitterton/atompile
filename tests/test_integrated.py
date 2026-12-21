from itertools import product
from pathlib import Path

import pytest

from atompile import integrated as export
from atompile.fetch import atomic_json, digest
from nanollm import replay
from nanollm.gears import parts, retrofit, transfer
from nanollm.gears import retrofit_study as lab
from nanollm.revision import integrated as game


def test_extra_calls_leave_the_previous_five_untouched():
    moves = list(game.GEAR_ACTIONS[:5])
    row = dict(
        id="x", sequences=dict(recommended=moves), selected=dict(recommended=dict(move=moves[2]))
    )
    extra = game.alternatives(81, row, ((0, 1), (0, 2)))
    assert extra["mount"] == moves[2]
    assert set(moves).isdisjoint(extra["extra"])
    assert len(set(extra["extra"])) == 3
    assert sorted(extra["random"]) == [[0, 2], [1, 0], [1, 2]]
    moves[2] = moves[3]
    with pytest.raises(ValueError, match="distinct"):
        game.alternatives(81, row, ((0, 1), (0, 2)))


def test_choose_first_maximum_of_four_and_charge_five_for_the_incumbent():
    records = [
        dict(mount="000", extra=["200", "201", "202"], random=[[9, 7], [8, 7], [7, 7]], shuffled=k)
        for k in (1, 0)
    ]
    offers = [[[0, 1], [0, 2], [0, 3]], [[1, 0], [2, 0], [3, 0]]]
    arms = game.proposals({"policies": records}, offers)
    assert arms[0]["shuffled"][1] == (0, "000", (1, 0))
    assert arms[1]["integrated"][1] == (1, "000", (1, 0))
    first = arms[0]["integrated"][0]
    users = game.assign(arms, short=True)
    assert users[first] == [name + "/5" for name in game.POLICIES]
    data = {k: {"center": dict(utility=-1, admissible=False)} for k in users}
    data[0, "000", (0, 2)]["center"]["utility"] = -0.4
    data[0, "000", (0, 3)]["center"]["utility"] = -0.4
    selected = game.pick(arms, data)
    assert selected[0]["integrated"] == (0, "000", (0, 2))
    assert selected[0]["shuffled"] == first
    assert game.assign(selected, short=False)[first] == list(game.POLICIES)[:-1]
    offers[0][0] = [0, 0]
    with pytest.raises(ValueError, match="Duplicate"):
        game.proposals({"policies": records}, offers)


def test_common_deliveries_ignore_finer_and_failed_cases():
    cfg = dict(cases={"nominal": {}, "far": {}})
    a = dict(admissible=True, delivery_fraction=0.5, load_work_ev=2)
    b = dict(a, admissible=False, delivery_fraction=None)
    table = {0: dict(nominal=a, far=a, half_step=a), 1: dict(nominal=a, far=b, half_step=a)}
    d = game.common(cfg, [dict(left=0, right=1)], table, "left", "right")
    assert d == dict(count=1, delivery=[0.5, 0.5], load_work_ev=[2, 2])
    assert export.same(dict(a=[0.540000000000001]), dict(a=[0.54]))
    assert not export.same(dict(a=[0.541]), dict(a=[0.54]))
    assert not export.same(dict(a=True), dict(a=1))


def trial_failure():
    return dict(
        status="unseated",
        reason="No initial collision-free mesh",
        steps=0,
        admissible=False,
        accurate=False,
        utility=-1.0,
    )


def demonstration(tmp_path):
    """Fixture with valid geometry and synthetic engagement failures at every point."""
    cfg = transfer.read(game.CONFIG)
    base = transfer.read(Path("examples/retrofit/h16-s16/request.json"))["brief"]
    rows = []
    for i, (mesh, load, period, slot) in enumerate(
        product(retrofit.MESHES, (360, 810, -360, -810), (18, 54), range(3))
    ):
        brief = dict(base, mesh=mesh, load=load, pitch=period, start=slot + 1)
        chosen = dict(move="000", short_utility=-1, short_nominal_pass=False, short_all_pass=False)
        rows.append(
            dict(
                id=str(i),
                brief=brief,
                slot=slot,
                sequences=dict(recommended=list(game.GEAR_ACTIONS[:5])),
                selected=dict(recommended=chosen),
            )
        )
    plan = dict(config=transfer.read(Path("configs/transfer.json")), requests=rows)
    parent = tmp_path / "parent.json"
    atomic_json(parent, plan)
    model = dict(
        model="fake", revision="fake", adapter_sha256="a", weights_sha256="b", checkpoint="s"
    )
    recipe = game.prepare(cfg, plan, digest(parent), model)
    assert all(
        p["shuffled"] != i and rows[p["shuffled"]]["brief"]["mesh"] == rows[i]["brief"]["mesh"]
        for i, p in enumerate(recipe["policies"])
    )

    def measure(group, short):
        data = {}
        for k in group:
            i, action, _ = k
            cases = retrofit.conditions(plan, rows[i], action, short)
            data[k] = {c: trial_failure() for c, _, _ in cases}
        return data, dict(
            steps=0,
            simulations=sum(map(len, data.values())),
            configurations=len(data),
            build="test",
        )

    refs, _ = measure(game.references(recipe), True)
    receipts = {}
    for i, req, text, choices in game.prompts(plan, recipe, refs):
        fields = [
            dict(codes=c, logp=[-game.math.log(len(c))] * len(c), mass=0.0, top_is_legal=False)
            for c in replay.groups(choices)
        ]
        v = dict(
            model,
            format="single-observation-v1",
            task="assembly",
            request=req,
            prompt=text,
            fields=fields,
        )
        receipts[str(i)] = dict(sha256=replay.fingerprint(v), observations=v)
    ranks = game.rankings(plan, recipe, refs, receipts)
    arms = game.proposals(recipe, ranks)
    short, small = measure(game.assign(arms, short=True), True)
    choices = game.pick(arms, short)
    lock = game.lock(recipe, choices, arms, ranks, small, receipts)
    long, large = measure(game.assign(choices, short=False), False)
    result = game.summarize(plan, recipe, choices, short, long)
    assert result["policies"]["integrated"]["calls"] == 8
    assert result["policies"]["revision"]["calls"] == 5
    assert result["simulations"] == 312
    study = tmp_path / "study.json"
    signature = lab.write_once(study, recipe)
    seal = lab.write_once(tmp_path / "locked.json", lock)
    report = dict(
        parent=digest(parent), study=signature, lock=seal, short=small, cycles=large, results=result
    )
    return parent, (plan, recipe, receipts, lock, short, long, report)


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need the CAD archive")
def test_integrated_release_and_mutated_prediction(tmp_path):
    parent, args = demonstration(tmp_path)
    folder = tmp_path / "package"
    export.build(folder, *args, parent=parent)
    record = transfer.read(folder / "fields.json")
    record["0"]["observations"]["prompt"] += " changed"
    atomic_json(folder / "fields.json", record)
    with pytest.raises(ValueError, match="receipts"):
        export.check(folder, parent)
    manifest = transfer.read(folder / "manifest.json")
    manifest["fields.json"] = digest(folder / "fields.json")
    atomic_json(folder / "manifest.json", manifest)
    with pytest.raises(ValueError, match="predictions"):
        export.check(folder, parent)
