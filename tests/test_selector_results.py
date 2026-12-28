"""A selector must keep the same hardware across a group, even on repeat panels."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from atompile import cli, drive_choices, guide, tables
from atompile import selector_results as sr
from atompile.fetch import atomic_json, digest
from atompile.snapshot import Snapshot
from nanollm import cli as games
from nanollm.rival import game
from nanollm.workshop import drive_replay


def create():
    options = drive_choices.ordered(
        drive_choices.compact(dict(s8_mask=m, h16_mask=963, span=81.5, axial=-5.75, clock=5))
        for m in (0, 64)
    )
    deployment = dict(
        machines={k: options[i % 2] for i, k in enumerate(sr.ROLES)},
        validation=dict.fromkeys(sr.ROLES, [0.3, 0.1]),
        fixed="new",
    )
    scores = {k: [[0, int(k == "league" and j % 2)] for j in range(48)] for k in sr.MODELS}
    actions = {k: [row.index(max(row)) for row in v] for k, v in scores.items()}
    return dict(
        deployment=deployment,
        options=options,
        scores=scores,
        full_scores=scores,
        choices={k: dict(full=v, suffix=v) for k, v in actions.items()},
    )


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    doc = create()
    file = tmp_path / "actions.json"
    atomic_json(file, doc)
    monkeypatch.setattr(sr, "CHOICES", file)
    monkeypatch.setattr(sr, "PIN", digest(file))
    rows = []
    for j, site in enumerate(game.draw(113, count=24)):
        for i, code in enumerate(doc["options"]):
            passed = 8 if i == (j // 4) % 2 else 4
            rows.append(
                dict(
                    stage="refine",
                    id=f"refine.{j:04}",
                    installation=asdict(site),
                    labels=list(sr.ROLES[i::2]),
                    build=json.loads(code),
                    candidate=i,
                    speed_passed=4,
                    torque_passed=passed - 4,
                    passed=passed,
                    score=1.0 if passed == 8 else 0.25,
                )
            )
    folder = tmp_path / "two-drives"
    key = "data/panels/test/test.parquet"
    p = folder / key
    p.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows[::-1]), p)
    f = dict(
        config="panels", split="test", rows=len(rows), sha256=digest(p), bytes=p.stat().st_size
    )
    manifest = folder / "manifest.json"
    atomic_json(manifest, dict(counts={"panels": {"test": len(rows)}}, files={key: f}))
    pin = digest(manifest)
    monkeypatch.setattr(guide, "read", lambda: dict(editions={"two-drives": dict(manifest=pin)}))
    return doc, Snapshot(folder, sha256=pin), rows


def test_grouping_uses_four_installations_and_all_eight_starts(setup, capsys):
    doc, db, _ = setup
    assert sr.load() == doc
    panels = sr.observations(db, "refine", doc)
    for alternative in ("supervised", "base", "fixed", "uniform", "direct", "oracle"):
        report = sr.compare(doc, panels, "refine", "league", alternative)
        assert report["requests"] == 6 and report["installations"] == 24
        assert not report["primary"]
        first = report["policies"]["league"]
        assert first["mean"] == first["mean_worst"] == 1
        assert first["complete"] == 24 and first["speed_passes"] == first["torque_passes"] == 96
        assert first["reassigned"] == 0.625
        other = report["policies"][alternative]
        assert other["mean"] == (1 if alternative == "oracle" else 0.625)
        assert other["actions"] is None if alternative == "uniform" else len(other["actions"]) == 6
        if alternative == "fixed":
            assert other["assignment_advantage"] == 0 and report["difference"]["better"] == 3
        if alternative == "uniform":
            assert report["difference"]["interval"] == [0.375, 0.375]
        sr.show(report)
        assert "groups of four" in capsys.readouterr().out


def test_compare_downloads_only_the_panels(setup, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(tables, "obtain", lambda *a, **k: calls.append((a, k)))
    opts = [
        "compare",
        "two-drives",
        "--selector",
        "--root",
        str(tmp_path),
        "--panel",
        "refine",
        "--json",
        "--download",
    ]
    cli.run(cli.parser().parse_args(opts))
    report = json.loads(capsys.readouterr().out)
    assert report["left"] == "league" and report["right"] == "supervised"
    assert report["difference"]["delta"] == 0.375
    assert calls == [
        (("two-drives",), dict(tables=[("panels", "test")], out=tmp_path, limit_mb=10))
    ]
    for extras in (["--panel", "live"], ["--left", "supervised"], ["--right", "new"]):
        with pytest.raises(ValueError):
            cli.run(cli.parser().parse_args(opts + extras))
    assert len(calls) == 1


def test_role_match_and_physical_build(setup, tmp_path):
    doc, _, rows = setup
    args = [
        "drives",
        "save",
        "--selector",
        "league",
        "--panel",
        "refine",
        "--tables",
        str(tmp_path),
    ]
    for j in (0, 3, 4, 7, 23):
        spec = games.parser().parse_args([*args, "--installation", str(j)])
        packet = drive_replay.choose(spec)
        index = j // 4 % 2
        assert packet["source"]["role"] == sr.ROLES[index]
        assert packet["source"]["selector"] == sr.assignment(doc, "league", j // 4)
        assert packet["machine"] == list(json.loads(doc["options"][index]).values())
        assert packet["installation"] == game.Installation(**rows[j * 2]["installation"]).vector


@pytest.mark.parametrize("mode", ["logit", "full", "fixed", "pin", "count", "order", "nonfinite"])
def test_refuse_different_choices(setup, mode, monkeypatch):
    doc = sr.load()
    if mode in ("logit", "full"):
        doc["scores" if mode == "logit" else "full_scores"]["league"][0] = [-2, 1]
    if mode == "fixed":
        doc["deployment"]["fixed"] = "known"
    if mode == "count":
        doc["scores"]["base"].pop()
    if mode == "order":
        doc["options"].reverse()
    if mode == "nonfinite":
        doc["scores"]["base"][0][0] = float("inf")
    sr.CHOICES.write_text(json.dumps(doc))
    if mode != "pin":
        monkeypatch.setattr(sr, "PIN", digest(sr.CHOICES))
    with pytest.raises(ValueError):
        sr.load()


@pytest.mark.parametrize("mode", ["missing", "alias", "pass", "repeat", "site"])
def test_panel_alignment(setup, mode):
    doc, _, rows = setup
    if mode == "missing":
        rows.pop()
    if mode == "alias":
        rows[0]["labels"].pop()
    if mode == "pass":
        rows[0]["torque_passed"] -= 1
    if mode == "repeat":
        rows.append(rows[0])
    if mode == "site":
        rows[0]["installation"] = rows[6]["installation"]

    class Fake:
        def batches(self, *a):
            yield from pa.Table.from_pylist(rows).to_batches(7)

    with pytest.raises(ValueError):
        sr.observations(Fake(), "refine", doc)


def test_public_measurements():
    root = Path("artifacts/tables/two-drives")
    if not (root / "manifest.json").is_file() or not sr.CHOICES.exists():
        pytest.skip("Public Two Drives tables pending")
    doc = sr.load()
    study = json.loads(Path("reports/drive-selector.json").read_bytes())
    assert study["choices"] == sr.PIN
    db = Snapshot(root, sha256=guide.read()["editions"]["two-drives"]["manifest"])
    for stage, ref in study["panels"].items():
        passed = sr.observations(db, stage, doc)
        for k, d in ref["league_minus"].items():
            report = sr.compare(doc, passed, stage, "league", k)
            assert report["primary"] == (stage == "test" and k == "supervised")
            assert report["difference"] == d
            for name, s in report["policies"].items():
                for field, value in ref["policies"][name].items():
                    assert s[field] == pytest.approx(value)
                assert s["scores"] == ref["selected_scores"][name]


def test_repeats_follow_the_original_decisions(setup, monkeypatch):
    from atompile import comparison, repeats

    doc, db, _ = setup
    builds = {k: json.loads(v) for k, v in doc["deployment"]["machines"].items()}

    def read(db, name, panel, *, with_keys):
        assert with_keys
        sites = list(range(sr.SIZES[panel]))

        # On the repeat, just the first group changes its ideal machine.
        def row(i, k):
            chosen = sr.assignment(doc, "league", i // 4)["roles"]
            win = (k in chosen) != (i < 4 and panel != "test")
            return {drive: [(win, float(win), 1.0, 1.0)] * 4 for drive in comparison.DRIVES}

        return {k: [row(i, k) for i in sites] for k in builds}, builds, sites

    monkeypatch.setattr(comparison, "read", read)
    report = repeats.measure(db, "two-drives", selector=True)
    assert report["choices"] == sr.PIN and report["left"] == "league"
    assert report["results"]["league"]["all_three"]["complete"] == 20
    assert report["results"]["supervised"]["all_three"]["complete"] == 8
    assert report["results"]["league"]["endurance"]["starts"]["lost"] == 32
    with pytest.raises(ValueError, match="policies"):
        repeats.measure(db, "two-drives", right="oracle", selector=True)
    builds["new"]["clock"] += 1
    with pytest.raises(ValueError, match="hardware"):
        repeats.measure(db, "two-drives", selector=True)


def test_public_repeat_assignments():
    from atompile import repeats

    root = Path("artifacts/tables/two-drives")
    if not (root / "manifest.json").is_file() or not sr.CHOICES.exists():
        pytest.skip("Public measurements pending")
    db = Snapshot(root, sha256=guide.read()["editions"]["two-drives"]["manifest"])
    ref = json.loads(Path("reports/drive-selector.json").read_bytes())
    for left, right in (("league", "supervised"), ("direct", "base"), ("fixed", "league")):
        report = repeats.measure(db, "two-drives", left, right, selector=True)
        for model, r in report["results"].items():
            for panel in ("refine", "endurance"):
                exact = ref["panels"][panel]["policies"][model]
                assert r[panel]["complete"]["repeat"] == exact["complete"]
                for d in ("speed", "torque"):
                    assert r[panel]["drives"][d]["starts"]["repeat"] == exact[d + "_passes"]
