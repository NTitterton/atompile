"""Exercise the two-query limit and portable offline decision code before simulation."""

import json
from contextlib import contextmanager

import pytest

from atompile import shim_lookup
from nanollm import cli, commands
from nanollm.workshop import rebuild_live as live


def raw(n):
    return {
        d: [dict(admissible=i * 4 + j < n) for j in range(4)]
        for i, d in enumerate(live.rows.DRIVES)
    }


@pytest.mark.parametrize(
    "first,second,installed",
    [(8, None, "start"), (0, 1, "F"), (4, 4, "start"), (6, 5, "start"), (4, 8, "F")],
)
def test_budget_and_gate(first, second, installed, tmp_path):
    site = shim_lookup.installation(shim_lookup.DEMO)
    calls = []

    def measure(request):
        calls.append(request)
        return raw(first if len(calls) == 1 else second)

    def decide(x, b):
        assert x == site and x is not site
        assert b == [1] * first + [0] * (8 - first)
        # A client must not be able to rewrite the draft.
        x.clear()
        b[0] = 1 - b[0]
        return dict(proposal="F")

    record = live.session_record(site, measure, decide)
    expected = 1 if first == 8 else 2
    d = record["deployment"]
    assert len(calls) == expected == len(record["measurements"])
    assert d["launches"] == 8 * expected and d["installed"] == installed
    assert d["draft"]["passed"] == record["opening"]["feedback"] == [1] * first + [0] * (8 - first)
    assert d["request"] == calls[int(installed == "F")]
    dest = tmp_path / "out"
    live.save(dest, record)
    assert json.loads((dest / "session.json").read_bytes()) == record
    assert (dest / "alternative.json").exists() == (expected == 2)
    design, stress = live.drive_replay.request(json.loads((dest / "request.json").read_bytes()))
    assert design.s8 == (832 if installed == "F" else 0)
    assert stress.vector == d["request"]["normalized"]
    with pytest.raises(FileExistsError):
        live.save(dest, record)


def test_interrupted_and_invalid():
    site = shim_lookup.installation(shim_lookup.DEMO)
    with pytest.raises(ValueError, match="retry"):
        live.session_record(site, lambda q: raw(3), lambda x, b: dict(proposal="start"))
    r = raw(4)
    r["speed"][2]["admissible"] = True
    r["torque"][0]["admissible"] = 1
    with pytest.raises(ValueError, match="flags"):
        live.bits(r)
    with pytest.raises(ValueError, match="four"):
        live.bits({"torque": r["torque"]})


def test_live_options(tmp_path, monkeypatch, capsys):
    parser = cli.parser()

    def args(*more):
        return parser.parse_args(["rebuild", str(tmp_path / "work"), "--demo", *more])

    for flags in (
        ["--policy", "league"],
        ["--policy", "base", "--seed", str(live.results.SEEDS[0])],
        ["--download"],
        ["--letter", "C", "--checkpoints", "folder"],
    ):
        with pytest.raises(ValueError):
            live.strategy(args(*flags))
    assert live.strategy(args())({}, [])["proposal"] == "A"

    @contextmanager
    def fake(workers):
        assert workers == 1
        yield lambda q: raw(7 if q["machine"]["s8_mask"] == 128 else 4)

    monkeypatch.setattr(live, "simulator", fake)
    commands.run(args("--letter", "D"))
    text = capsys.readouterr().out
    assert "16 starts" in text and "Installed D" in text
    out = json.loads((tmp_path / "work/session.json").read_bytes())
    assert out["deployment"]["request"]["machine"]["s8_mask"] == 128
    assert out["mode"] == dict(dt=0.020, pitches=16)


def test_only_training_needed_for_rules(monkeypatch, tmp_path):
    parser = cli.parser()
    marker = tmp_path / "rebuild/manifest.json"
    marker.parent.mkdir()
    marker.write_text("test")
    x = shim_lookup.installation(shim_lookup.DEMO)
    obs = live.game.menu(x)
    bits = [[1] * i + [0] * (8 - i) for i in range(7)]

    def games(path):
        assert path == marker.parent
        for i in range(32):
            yield dict(
                id=f"train.{i:04d}",
                stage="train",
                installation=x,
                feedback=bits[0],
                machines=obs,
                passed=bits,
                work=[0.0] * 7,
                score=live.game.scores(bits).tolist(),
                source_id=f"train.{live.game.SOURCES[i]:04d}",
                candidate=live.game.candidates(obs),
                prompt=live.game.prompt(x, bits[0]),
            )

    monkeypatch.setattr(live.game, "training", games)
    for policy in live.TRAINED_RULES:
        args = parser.parse_args(
            ["rebuild", "out", "--demo", "--policy", policy, "--tables", str(tmp_path)]
        )
        proposal = live.strategy(args)(x, bits[0])
        assert proposal["policy"] == policy and proposal["proposal"] == "F"
        assert len(proposal["neighbors"]) == (0 if policy == "fixed" else 32)
