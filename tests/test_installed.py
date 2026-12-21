import argparse
from pathlib import Path

import pytest

from atompile.fetch import atomic_json, digest
from nanollm import commands, replay
from nanollm.gears import installed, pair_view, parts, retrofit, transfer

EXAMPLES = Path("examples/retrofit")
EXAMPLE = EXAMPLES / "s8-h16"


def parse(*args):
    parser = commands.configure(argparse.ArgumentParser(), "retrofit")
    return parser.parse_args(list(map(str, args)))


@pytest.mark.parametrize("name,wanted", [("s8-h16", [0, 59]), ("h16-s16", [0, 60])])
def test_recorded_installations(name, wanted):
    directory = EXAMPLES / name
    row, spec = installed.request(transfer.read(directory / "request.json"))
    data = transfer.read(directory / "fields.json")
    req = data["observations"]["request"]
    assert req["id"] == row["id"]
    assert req["window"]["pair"] == spec.mesh
    recorded = replay.Recorded.open(directory / "fields.json", "assembly", req)
    fields = recorded.data["fields"]
    menus = [[int(code[1:]) for code in f["codes"]] for f in fields]
    assert replay.groups(menus) == [f["codes"] for f in fields]
    proposals = installed.retrofit_policy.top_edits(fields, menus, 8)
    assert proposals[0] == [0, 0]
    assert wanted in proposals
    doc = {k: v for k, v in row.items() if k != "id"}
    assert installed.request(doc)[0]["id"] == replay.fingerprint(doc["brief"])


@pytest.mark.parametrize(
    "replacement",
    [
        dict(action="172"),
        dict(action=42),
        dict(shift=1.0),
        dict(id=""),
        dict(version="wrong"),
        dict(brief=dict(mesh="S8-S8")),
        dict(brief=dict(mesh="S16-S32")),
    ],
)
def test_request_rejects_bad_installations(replacement):
    with pytest.raises(ValueError):
        installed.request(dict(transfer.read(EXAMPLE / "request.json"), **replacement))


@pytest.mark.parametrize(
    "key,value",
    [
        ("start", True),
        ("support", 2),
        ("pitch", 18.0),
        ("load", 0),
        ("trial", []),
    ],
)
def test_strict_duty(key, value):
    row = transfer.read(EXAMPLE / "request.json")
    row["brief"][key] = value
    with pytest.raises(ValueError):
        installed.request(row)


def test_ranked_proposals_and_ties():
    def one(cuts, score):
        return dict(cuts=cuts, cases={"first": dict(utility=score, admissible=False)})

    ranks = [[0, 0], [7, 60], [0, 59]]
    choices = [one(c, u) for c, u in zip(ranks, (-1, -0.5, -0.5), strict=True)]
    selected = installed.select(ranks, choices)
    assert selected["rank"] == 2 and selected["cuts"] == [7, 60]
    with pytest.raises(ValueError, match="ordered"):
        installed.select(ranks, choices[::-1])


def test_fixed_and_recorded_are_exclusive(tmp_path):
    options = [EXAMPLE / "request.json", tmp_path / "dest"]
    with pytest.raises(SystemExit):
        parse(*options, "--recorded", "file", "--cuts", 0, 0)
    for bad in (("--budget", 2), ("--workers", 0), ("--workers", 9)):
        with pytest.raises(ValueError, match="workers"):
            installed.run(parse(*options, "--cuts", 0, 0, *bad))
    with pytest.raises(FileExistsError):
        installed.run(parse(options[0], tmp_path, "--cuts", 0, 0))


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need Moore CAD archive")
def test_no_engagement_is_exported_without_fabricating_motion(tmp_path, monkeypatch):
    directory = tmp_path / "result"

    def fail(*args, **kw):
        return dict(
            status="unseated",
            reason="No initial collision-free mesh",
            steps=0,
            utility=-1.0,
            admissible=False,
            accurate=False,
        )

    monkeypatch.setattr(retrofit, "engagement", lambda *a: "No initial collision-free mesh")
    monkeypatch.setattr(retrofit.tandem, "evaluate", fail)
    args = parse(EXAMPLE / "request.json", directory, "--cuts", 0, 59)
    result = installed.run(args)
    assert result["passed"] == 0 and result["conditions"] == 4
    assert set(result["cases"]) == {"nominal", "near", "far", "reverse", "half_step"}
    assert not (directory / "motion.npy").exists()
    item = pair_view.make_entry(directory, "Unseated")
    assert item["installed_mesh"] == transfer.read(EXAMPLE / "request.json")["brief"]["mesh"]
    assert item["selection"] == "manual"
    assert item["panel"]["count"] == 4 and item["panel"]["passed"] == 0
    assert item["panel"]["settings"]["reverse"]["cold"] is True
    assert item["panel"]["settings"]["half_step"]["dt_ps"] == 0.0025
    assert "trace" not in item
    tests = directory / "trials.json"
    data = transfer.read(tests)
    data["cycles"]["reverse"]["admissible"] = True
    atomic_json(tests, data)
    with pytest.raises(ValueError, match="trials"):
        installed.check(directory)
    path = directory / "pair.json"
    report = transfer.read(path)
    report["source"]["trials_sha256"] = digest(tests)
    atomic_json(path, report)
    with pytest.raises(ValueError, match="Unseated"):
        installed.check(directory)


@pytest.mark.skipif(not parts.REFERENCE.is_file(), reason="Need Moore CAD archive")
@pytest.mark.parametrize("key", ["s8-h16", "h16-s16"])
def test_observation_depends_on_exact_short_measurement(key):
    row, spec = installed.request(transfer.read(EXAMPLES / key / "request.json"))
    s = dict(request=row, mode="assembly", budget=8)

    def predict(req, text, menus):
        return replay.Recorded.open(EXAMPLES / key / "fields.json", "assembly", req)

    with pytest.raises(ValueError, match="measurement"):
        installed.offers(s, {"first": dict(status="unseated")}, predict)
    with pytest.raises(ValueError, match="different request"):
        installed.offers(
            dict(s, request=dict(row, id="new")), {"first": dict(status="unseated")}, predict
        )
    with pytest.raises(ValueError, match="Unknown tooth edit"):
        installed.offers(dict(s, mode="fixed", budget=1, fixed=[0, 99]), {})
