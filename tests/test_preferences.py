"""Build both conversation leagues from tiny, independently scored match tables."""

from itertools import product

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import preferences as p
from atompile import release
from atompile.fetch import digest
from nanollm.posttrain.arena import duel


def group(whole):
    basic = dict(
        request_id="r", window_id="w", pair="S8-S16", split="play", goal="delivery", support_nn=8
    )
    moves = [[f"{j:03d}", "101", "202", "303", "404"] for j in range(16)]
    req = dict(
        **basic,
        prompt="Load the output.",
        legal_codes=[sorted(set(x)) for x in zip(*moves, strict=True)],
        target=None,
        target_utility=None,
    )
    if whole:
        req.update(programs=moves, target_index=None)
    rows = []
    for epoch, i, c in product(
        [None] if whole else range(1, 5), range(16 if whole else 8), range(3)
    ):
        values = {k: 0.0 for k in p.ERRORS if k not in basic}
        values["requested_pitches"] = 3 if whole else 2
        opponent = None if whole else (i + 4) % 8
        reward = None if whole else float(duel(i / 16, opponent / 16)[0])
        method = "library" if whole else ("policy" if i < 4 else "opponent")
        rows.append(
            dict(
                **basic,
                **values,
                epoch=epoch,
                candidate=i,
                opponent=opponent,
                challenge=c,
                method=method,
                codes=moves[i],
                match_return=reward,
                episode_utility=i / 16,
                utility=i / 16,
                admissible=bool(i > 5 and c < 2),
            )
        )
    games = []
    if whole:
        for e, j in product(range(8), range(16)):
            v = (j + 1) % 16 if j else j
            games.append(
                dict(
                    **basic,
                    proposal=j,
                    rival=v,
                    utility=j / 16,
                    rival_utility=v / 16,
                    epoch=e,
                    duel=j,
                    rival_epoch=-1,
                    payoff=float(np.float32(duel(j / 16, v / 16)[0])),
                )
            )
    parts = [dict(part="S8", edit=j, operations=["lower+"] if j else []) for j in range(16)]
    parts.append(dict(part="S16", edit=1, operations=["upper-"]))
    return req, parts, rows, games


def powered_group():
    req, parts, _, games = group(True)
    req.update(load_pn_nm=810, pitch_ps=36)
    key = {k: req[k] for k in ("request_id", "window_id", "split", "pair")}
    motion = []
    scores = []
    for j, codes in enumerate(req["programs"]):
        credit = j / 16
        for case in [0, 3]:
            motion.append(
                dict(
                    **key,
                    candidate=j,
                    codes=codes,
                    challenge=case,
                    spacing_error_angstrom=0.0,
                    axial_error_angstrom=0.0,
                    driver_start=0,
                    sigma_multiplier=1.0,
                    condition="warm" if case == 0 else "rest",
                    pitch_ps=36,
                    load_pn_nm=810 if case == 0 else -810,
                    support_nn=8,
                    dt_ps=0.02,
                    pitches=4,
                    requested_steps=7200,
                    steps=7200,
                    stiffness_n_m=100.0,
                    damping_ratio=0.3,
                    refined=False,
                    status="completed",
                    failures=[],
                    admissible=True,
                    credit=credit,
                    work_vs_ideal=credit,
                    peak_reaction_nn=4.0,
                    peak_phase_teeth=0.1,
                    delivery_fraction=0.75,
                )
            )
        scores.append(
            dict(
                **key,
                candidate=j,
                codes=codes,
                utility=0.5 + 0.25 * (credit + 0.75),
                in_library=True,
                chosen_by=None,
            )
        )
    for g in games:
        g["utility"] = scores[g["proposal"]]["utility"]
        g["rival_utility"] = scores[g["rival"]]["utility"]
        g["payoff"] = float(np.float32(duel(g["utility"], g["rival_utility"])[0]))
    return req, parts, motion, games, scores


def fixture(root):
    pkg = release.Package(root / "parent")
    for family in p.SETS:
        if family == "powered":
            req, parts, rows, games, scores = powered_group()
        else:
            req, parts, rows, games = group(family == "library")
            scores = []
        for kind, data in (
            ("prompts", [req]),
            ("motion", rows),
            ("games", games),
            ("scores", scores),
        ):
            if not data:
                continue
            cfg = f"{family}_{kind}"
            path = root / f"{cfg}-play.parquet"
            pq.write_table(pa.Table.from_pylist(data), path)
            pkg.table(cfg, "play", path)
    path = root / "assembly_parts-reference.parquet"
    pq.write_table(pa.Table.from_pylist(parts), path)
    pkg.table("assembly_parts", "reference", path)
    card = root / "card.md"
    card.write_text("{{COUNTS}}")
    pkg.add(card, "provenance/Diamond_Machine_Parts.LICENSE")
    pkg.finish(card, "fixture", "assembly_prompts", {})
    return pkg.path


def test_all_leagues_recover_observed_winner(tmp_path):
    src = fixture(tmp_path)
    out = tmp_path / "preferences"
    report = p.build(src, out, sha256=digest(src / "manifest.json"))
    assert report["counts"] == {
        "assembly": {"train": 16},
        "library": {"train": 120},
        "powered": {"train": 120},
    }
    assert report["leagues"]["library"]["unique_pairs"] == 15
    assert report["leagues"]["library"]["ties"] == 8
    for name in p.SETS:
        file = next((out / "data" / name / "train").glob("*.parquet"))
        tab = pq.ParquetFile(file).read()
        assert tab.schema == p.SCHEMA
        rows = tab.to_pylist()
        assert len({r["id"] for r in rows}) == len(rows)
        for r in rows:
            assert r["chosen_utility"] > r["rejected_utility"]
            assert r["chosen"][0]["content"].endswith("101 202 303 404")
            assert r["chosen"][0]["content"] > r["rejected"][0]["content"]
            assert r["chosen"][0]["role"] == "assistant"
            assert ("one complete program" in r["prompt"][0]["content"]) == (name != "assembly")
            assert ("constant torque" in r["prompt"][0]["content"]) == (name == "powered")
            assert r["challenges"] == (2 if name == "powered" else 3)
    with pytest.raises(FileExistsError):
        p.build(src, out)
    with pytest.raises(ValueError, match="parent manifest"):
        p.build(src, tmp_path / "wrong", sha256="x")


@pytest.mark.parametrize(
    ("field", "v"),
    [
        ("utility", 0.4),
        ("episode_utility", 0.4),
        ("spacing_error_angstrom", 0.5),
        ("codes", ["000", "101", "202", "303", "499"]),
        ("opponent", 1),
        ("match_return", 0.7),
        ("challenge", 1),
        ("requested_pitches", 11),
        ("goal", "torque"),
        ("window_id", "other"),
    ],
)
def test_changed_observations_fail(field, v):
    req, parts, rows, _ = group(False)
    prompts = p.prompt_table([req], p.sft.cuts_for(parts), False)
    rows[0][field] = v
    with pytest.raises(ValueError):
        list(p.duels(prompts, p.measurements(prompts, rows, False)))


def test_league_requires_exactly_one_duel_per_slot():
    req, parts, rows, games = group(True)
    q = p.prompt_table([req], p.sft.cuts_for(parts), True)
    scores = p.measurements(q, rows, True)
    for damaged in (games[1:], games + [games[0]], [dict(games[0], utility=0.25), *games[1:]]):
        with pytest.raises(ValueError):
            list(p.duels(q, scores, damaged))


def test_build_rejects_cross_split_contamination(tmp_path):
    import json

    from atompile.fetch import atomic_json

    src = fixture(tmp_path)
    path = src / "manifest.json"
    data = json.loads(path.read_bytes())
    data["files"]["data/assembly_prompts/play/assembly_prompts-play.parquet"]["split"] = "test"
    atomic_json(path, data)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="source split"):
        p.build(src, out)
    assert not out.exists()


def test_powered_prefers_higher_measured_work_and_rejects_changed_motion():
    req, parts, rows, _, scores = powered_group()
    prompts = p.prompt_table([req], p.sft.cuts_for(parts), True, powered=True)
    values = p.powered_attempts(prompts, rows, scores)
    assert values["r", None, 15].passes == 2
    with pytest.raises(ValueError, match="steady-motor"):
        p.powered_attempts(prompts, [*rows[:-1], dict(rows[-1], condition="warm")], scores)
    with pytest.raises(ValueError, match="reward"):
        p.powered_attempts(prompts, rows, [dict(scores[0], utility=0), *scores[1:]])
    with pytest.raises(ValueError, match="work"):
        p.powered_attempts(prompts, [dict(rows[0], credit=1), *rows[1:]], scores)


@pytest.mark.parametrize("family", ["library", "powered"])
def test_program_teacher_and_preference_have_identical_prompt(tmp_path, family):
    from atompile import library, sft

    q, parts, _, _, values = powered_group()
    target = q["programs"][-1]
    prompt = dict(
        q, split="train", target_index=15, target=target, target_utility=values[-1]["utility"]
    )
    source = tmp_path / "prompts.parquet"
    scores = tmp_path / "scores.parquet"
    rotor = tmp_path / "parts.parquet"
    pq.write_table(pa.Table.from_pylist(parts), rotor)
    pq.write_table(pa.Table.from_pylist([prompt], schema=library.PROMPT), source)
    pq.write_table(
        pa.Table.from_pylist([dict(a, split="train") for a in values], schema=library.SCORE), scores
    )

    class Parent:
        def inputs(self, name):
            return [source if name.endswith("_prompts") else scores]

        def path(self, key):
            assert key == sft.PARTS
            return rotor

    (record,) = sft.rows(Parent(), family)
    assert record["completion"][0]["content"] == " ".join(target)
    assert (
        record["prompt"][0]["content"]
        == p.prompt_table([q], sft.cuts_for(parts), True, powered=family == "powered")["r"]["text"]
    )
    bad = dict(prompt, target_index=0, target=q["programs"][0])
    pq.write_table(pa.Table.from_pylist([bad], schema=library.PROMPT), source)
    with pytest.raises(ValueError, match="maximize"):
        list(sft.rows(Parent(), family))


def test_request_and_pair_frequency_weights(tmp_path):
    from atompile import exposure, sft

    weights = exposure.repeated_weights([("x", "a"), ("x", "a"), ("x", "b"), ("y", "a")])
    assert weights == {("x", "a"): 0.25, ("x", "b"): 0.5, ("y", "a"): 1.0}
    src = fixture(tmp_path)
    output = tmp_path / "pairs"
    p.build(src, output)
    checks = {}
    for family in p.SETS:
        parent = sft.Parent(output, None)
        values = exposure.preference_weights(output, family)
        stats, requests, pairs = exposure.comparisons(parent, family, {}, set())
        assert stats["requests_with_strict_pairs"] == 1
        assert stats["contradictory_pairs"] == 0
        if family != "assembly":
            assert len(values) == stats["unique_pairs"] == 15
            assert stats["largest_repeat"] == 8
            assert max(values.values()) == pytest.approx(1 / 120)
            assert requests["r"][2]
            with pytest.raises(ValueError, match="description"):
                exposure.program_key(
                    requests["r"][0], "powered" if family == "library" else "library"
                )
        checks[family] = pairs
    assert exposure.agreement(checks["library"], checks["powered"]) == dict(
        shared=15, unambiguous=15, reversed=0, requests=1
    )
    with pytest.raises(ValueError, match="manifest"):
        exposure.preference_weights(output, "assembly", sha256="incorrect")


def test_comparison_across_motors_keeps_ambiguous_pairs_separate():
    from atompile.exposure import agreement

    left = {("r", "a"): {"00"}, ("r", "b"): {"01", "11"}, ("s", "a"): {"00"}}
    right = {("r", "a"): {"02"}, ("r", "b"): {"11"}, ("s", "b"): {"00"}}
    assert agreement(left, right) == dict(shared=2, unambiguous=1, reversed=1, requests=1)


def test_same_question_with_different_boundary_conditions(tmp_path):
    from atompile import exposure, sft

    q, parts, *_ = powered_group()
    legend = sft.cuts_for(parts)
    output = {}
    for family in ("machines", "library", "powered"):
        prompt = p.prompt_table([q], legend, family != "machines", powered=family == "powered")[
            "r"
        ]["text"]
        target = q["programs"][0 if family == "powered" else 1]
        out = sft.conversation(
            "id", "assembly", "assembly/S8-S16", "moore", prompt, " ".join(target)
        )
        output[family] = tmp_path / (family + ".parquet")
        pq.write_table(pa.Table.from_pylist([out], schema=sft.SCHEMA), output[family])

    class Preview:
        counts = {name: {"train": 1} for name in output}

        def inputs(self, name):
            return [output[name]]

    seen, requests, stats = exposure.supervision(Preview())
    assert len(seen) == 3 and len(requests) == 1
    assert stats["different_teachers"] == 1
    assert stats["repeated_messages"] == 0


def test_motor_switch_rows_exclude_ties_ambiguity_and_joint_passes():
    from atompile.exposure import motor_switches

    # Two distinct reversed pairs on the same request. A third kept the same winner.
    fixed = {
        ("x", "ab"): {("a", 3, 2): 80},
        ("x", "ac"): {("a", 3, 0): 11},
        ("z", "ab"): {("a", 3, 0): 1},
        ("equal", "ac"): {("a", 3, 3): 7},
        ("partial", "ab"): {("a", 2, 0): 8},
        ("ambiguous", "ac"): {("a", 3, 1): 4, ("c", 3, 1): 16},
        ("unpaired", "ab"): {("a", 3, 0): 33},
    }
    torque = {
        ("x", "ab"): {("b", 2, 0): 12},
        ("x", "ac"): {("c", 2, 1): 6},
        ("z", "ab"): {("a", 2, 0): 2},
        ("equal", "ac"): {("c", 2, 0): 15},
        ("partial", "ab"): {("b", 2, 1): 10},
        ("ambiguous", "ac"): {("a", 2, 1): 3},
        ("elsewhere", "ab"): {("b", 2, 1): 5},
    }
    assert motor_switches(fixed, torque) == dict(
        eligible_pairs=3,
        different_winners=2,
        requests_with_switches=1,
        pairs=[
            dict(request_id="x", library_row=11, powered_row=6),
            dict(request_id="x", library_row=80, powered_row=12),
        ],
    )
