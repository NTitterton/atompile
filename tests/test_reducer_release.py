"""Exercise synthetic 4:1 outcomes without running or selecting on an actual drive."""

import math

import numpy as np
import pyarrow.parquet as pq
import pytest

from atompile import reducer as release
from atompile import reducer_report as report
from atompile import reducer_view
from atompile.fetch import atomic_json, digest
from atompile.release import Package
from atompile.rotors import ReducerRig
from nanollm import replay
from nanollm.synthesis.space import program_codes
from nanollm.transmission import reducer as r
from nanollm.transmission import reducer_policy as policy


def synthetic(plan):
    rows = []
    for (refine, i, j), w, move, cases in policy.schedule(plan):
        for k, point in enumerate(cases.values()):
            hit = i % 16 == j
            rows.append(
                dict(
                    ordinal=i,
                    candidate=j,
                    challenge=k,
                    admissible=hit,
                    refined=refine,
                    credit=0.75 if hit else 0.0,
                    dt_ps=point.dt_ps,
                    load_pn_nm=point.loads[0],
                    pitch_ps=point.pitch_ps,
                    codes=move,
                    driver_start=point.start,
                    span_angstrom=w.span + point.span_delta,
                    axial_angstrom=w.axial + point.axial_delta,
                    sigma_multiplier=point.scale,
                    condition="rest" if k == 3 else "warm",
                    status="completed",
                    failures=[] if hit else ["support"],
                    steps=2,
                    delivery_fraction=0.8,
                )
            )
    return rows


def test_matched_stats_and_conditioning():
    plan = r.config()
    rows = synthetic(plan)
    lock = dict(
        observations="test",
        roles=dict(motor=dict(choices=[i % 16 for i in range(64)]), library=dict(choices=[0] * 64)),
    )
    out = report.compare(plan, lock, rows)
    assert out["windows_with_any_all_four"] == 64
    assert out["step_agreement"] == 1024
    assert out["total"]["base"]["steps"] == 8192
    assert out["policies"]["motor"]["all_four"] == 64
    assert out["policies"]["motor"]["credit"] == 0.75
    assert out["policies"]["intact"]["credit"] == 0.75 / 16
    assert out["policies"]["uniform"]["expected_passes"] == 16
    assert out["policies"]["hindsight_fixed"]["credit"] == 0.75 / 16
    assert out["motor_minus"]["shuffled"] == out["primary"]
    assert out["primary"]["interval"] == [0.75 * 15 / 16] * 2
    assert out["motor_minus"]["oracle"]["ties"] == 64
    assert out["common_delivery"]["library"]["count"] == 16
    sample = report.draws(plan)
    assert sample.shape == (8192, 64)
    assert np.all(sample // 8 == np.arange(64) // 8)
    rows[-1]["load_pn_nm"] = 0
    with pytest.raises(ValueError, match="Unmatched"):
        report.compare(plan, lock, rows)


def test_reducer_travel_counts_stops_and_reverse_motion():
    reading = dict(status="slipped", follower_turns=0.31, load_work_ev=6.8, load_pn_nm=-1080)
    assert reducer_view.movement(reading) == (0.31, 6.8)
    assert reducer_view.movement(dict(reading, load_pn_nm=1080)) == (-0.31, 6.8)
    unseated = dict(reading, status="unseated", load_work_ev=None, follower_turns=None)
    assert reducer_view.movement(unseated) == (0, 0)
    with pytest.raises(ValueError, match="Unseated"):
        reducer_view.movement(dict(unseated, follower_turns=1))
    with pytest.raises(ValueError, match="Invalid output"):
        reducer_view.movement(dict(reading, load_work_ev=None))


def test_reducer_view_uses_archive_row_ids():
    plan = r.config()
    lock = dict(
        observations="test",
        roles={key: dict(choices=[0 if key == "assembly" else 9] * 64) for key in plan["roles"]},
    )
    rows = synthetic(plan)
    for item in rows:
        item.update(
            codes=program_codes(item["codes"]),
            min_r_over_sigma=0.83,
            peak_reaction_nn=6 if item["admissible"] else 9,
            late_throughput=0.92,
            follower_turns=0.94,
            load_work_ev=5.2,
        )
    parts = {("S8", a): 4100 - a for a in plan["driver_edits"]}
    parts.update({("S32", b): 63000 - b for b in plan["follower_edits"]})
    result = dict(report.compare(plan, lock, rows), seal=r.fingerprint(lock))
    panel = reducer_view.panel(plan, lock, result, rows, parts)
    assert panel["selected"]["motor"] == 9
    assert panel["programs"][9] == ["059", "150", "204", "303", "400"]
    assert panel["atoms"][9] == 67100 - 59 - 50
    assert panel["windows"][1] == [-1620, 100, 119.75, 3.5]
    assert panel["cases"][0] == [0.75, [], 6, 0.92, 5.2, 0.83, 0.94, None]
    assert panel["cases"][3][-2] == -0.94
    assert panel["cases"][64][1] == ["support"]
    assert panel["cases"][68][-1] == [4100, True]
    assert panel["cases"][62 * 64 + 63][-1] == [5119, False]
    page = reducer_view.render(dict(panel, example="</script>"))
    assert page.count("</script>") == 2 and "AtomPile" in page
    assert "__RESULTS__" not in page and "__NOTICE__" not in page
    with pytest.raises(ValueError, match="paired comparison"):
        reducer_view.panel(plan, lock, dict(result, step_agreement=1000), rows, parts)
    rows[100], rows[101] = rows[101], rows[100]
    with pytest.raises(ValueError, match="trial order"):
        reducer_view.panel(plan, lock, result, rows, parts)


def test_probability_lock_and_changed_inputs(tmp_path):
    plan = r.config()
    data = dict(menu=r.programs(plan), observations=[dict(prompt="demo", request={"spec": 1})])
    for role in plan["roles"]:
        meta = dict(model="gpt-oss", revision="a")
        choice = dict(
            meta,
            origin="parent",
            recommended="supervised",
            alternatives={"supervised": {"sha256": "parent"}},
        )
        if role != "assembly":
            choice.update(archive="example", tables={"plan": "powered"} if role == "motor" else {})
        folder = tmp_path / "predictions" / role
        path = folder / "assembly.json"
        atomic_json(
            path,
            dict(
                meta,
                format="assembly-v1",
                choice=choice,
                files={"adapter_model.safetensors": "weights"},
            ),
        )
        fields = [
            dict(
                codes=group,
                top_is_legal=False,
                logp=[-math.log(len(group))] * len(group),
                mass=0.02,
            )
            for group in replay.groups(r.menus(plan))
        ]
        obs = dict(
            meta,
            task="assembly",
            request={"spec": 1},
            format="single-observation-v1",
            prompt="demo",
            checkpoint="supervised",
            fields=fields,
            weights_sha256="weights",
            adapter_sha256=digest(path),
        )
        atomic_json(folder / "00.json", dict(sha256=replay.fingerprint(obs), observations=obs))
    assert all(
        entry["choices"] == [0] for entry in policy.receipt(tmp_path, data)["roles"].values()
    )
    data["observations"][0]["prompt"] = "unexpected"
    with pytest.raises(ValueError, match="changed"):
        policy.receipt(tmp_path, data)


def test_test_only_game(tmp_path):
    plan = r.config()
    readings = [dict(reading={"status": "unseated"}, prompt=f"Observation {i}") for i in range(64)]
    prompts = list(release.questions(plan, dict(observations=readings, menu=r.programs(plan))))
    assert not any(x["target"] for x in prompts)
    lock = dict(roles=dict(motor=dict(choices=[i % 16 for i in range(64)])))
    outcomes = list(release.scores(plan, synthetic(plan), lock))
    assert outcomes[17]["chosen_by"] == ["motor"]
    assert outcomes[17]["utility"] == 0.75
    tables = {}
    for key, rows in (("reducer_prompts", prompts), ("reducer_scores", outcomes)):
        path = tmp_path / release.path_for(key)
        tables[key] = release.write(path, rows, release.SCHEMAS[key][1])
    atomic_json(tmp_path / "manifest.json", dict(tables=tables))
    env = release.benchmark(tmp_path)
    assert len(env.observations) == 64
    assert env.step(env.observations[1], 1, 0).utility == (0.75, 0.0)
    with pytest.raises(ValueError, match="train"):
        env.teacher(env.observations[0])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed"):
        release.benchmark(tmp_path)


@pytest.mark.skipif(not r.parts.REFERENCE.exists(), reason="Needs public CAD")
def test_reducer_program_without_original_cad(tmp_path):
    plan = r.config()
    source = tmp_path / release.path_for("reducer_parts")
    receipt = release.write(source, release.rotor_rows(), release.SCHEMAS["reducer_parts"][1])
    assert pq.ParquetFile(source).metadata.num_rows == 8
    release.validate_shapes(source, r.shape_metadata())
    root = tmp_path / "snapshot"
    bundle = Package(root)
    bundle.table("reducer_parts", "reference", source, sha256=receipt["sha256"])
    atomic_json(root / "manifest.json", dict(files=bundle.files))
    rig = ReducerRig(root)
    request = next(
        release.questions(
            plan,
            dict(
                observations=[dict(reading={"status": "unseated"}, prompt="Test")] * 64,
                menu=r.programs(plan),
            ),
        )
    )
    pair = rig.program(request, request["programs"][-1])
    assert pair.mesh.ratio == 0.25
    assert sum(len(x.part.atoms) for x in pair.variants) == 67172
    observation = dict(
        pair="S8-S32",
        codes=request["programs"][-1],
        driver_start=3,
        follower_start=29,
        span_angstrom=120.0,
        axial_angstrom=-4.0,
        status="completed",
        initial_phase_teeth=0.05,
        sigma_multiplier=1.0,
        steps=3,
    )
    pair = rig.measured(observation)
    assert pair.mount.clock == 29
    with pytest.raises(ValueError, match="placement"):
        rig.measured(dict(observation, follower_start=13))
    with pytest.raises(ValueError, match="mount"):
        rig.measured(dict(observation, codes=["060", "157", "204", "303", "401"]))
