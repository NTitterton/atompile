"""A repair may request a fallback machine while keeping the installation and diagnosis."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from nanollm.cli import parser
from nanollm.rival import command, game, program
from nanollm.workshop import fixed_gears, permanent, second_attempt

REQUEST = Path("examples/briefs/trained-target.json")
HOLD = "005000000000000000"


@pytest.fixture
def view(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import replay

    return replay


def sample():
    place = Path("reports/target-example")
    return [json.loads((place / f).read_bytes()) for f in ("session.json", "result.json")]


def test_only_the_target_machine_is_used(view):
    official = permanent.locked(permanent.SEAL, second_attempt.config()["inputs"]["permanent"])
    assert command.read(REQUEST) == dict(fixed_gears.requests(official))["requests/trained.json"]
    data, info = sample()
    history, source = view.check(data, info, None)
    assert history.first == game.openings()[0] and history.installation.start == 3
    assert command.read(REQUEST)["installation"]["start"] == 0
    assert source["on_repeat"] == dict(
        target=[0, 59, 81.5, -5.75, 5],
        proposed=HOLD,
        used="005000059007009005",
        repeated=True,
        changed=True,
    )
    assert history.choice == 2
    assert history.best[0] == game.Build(0, 59, 81.35, -6.0, 5)
    assert info["refinement"]["summary"]["passed"] == 4
    assert info["refinement"]["summary"]["grade"] == pytest.approx(0.66730, abs=0.00001)


@pytest.mark.parametrize(
    "key,value", [("changed", False), ("used", HOLD), ("target", [0, 59, 80.0, 1.0, 2])]
)
def test_catch_altered_source(view, key, value):
    data, info = sample()
    info["model"]["on_repeat"][key] = value
    with pytest.raises(ValueError, match="Unverified"):
        view.check(data, info, None)


def test_require_the_second_edit(tmp_path):
    args = parser().parse_args(
        ["repair", str(tmp_path / "out"), "--edits", HOLD, "--on-repeat", str(REQUEST)]
    )
    with pytest.raises(ValueError, match="second edit"):
        command.run(args)


def test_greedy_code_is_distinct_from_simulated_command(view, monkeypatch, tmp_path):
    from contextlib import nullcontext

    import numpy as np
    from test_repair_comparison import generations
    from workshop import design

    from nanollm.workshop import transformers_policy as hf

    data, info = sample()

    def measure(b, s, m):
        assert s.start == 3
        return next(v["measurements"] for v in data["candidates"] if v["build"] == b.program)

    def propose(prompts, names):
        out = generations(prompts, names)
        out["codes"] = [HOLD]
        out["probabilities"] = [np.eye(61)[list(program.Edit.parse(HOLD).values)].tolist()]
        return out

    start = game.openings()[0]
    stress = view.check(data, info, None)[0].installation
    history, steps = design.design(
        measure, propose, "league", start, stress, target=command.target(REQUEST)
    )
    assert history.choice == 2
    assert steps[1]["reply"]["codes"] == [HOLD]
    assert steps[1]["on_repeat"] == info["model"]["on_repeat"]
    assert "on_repeat" not in steps[0]
    pin = "1" * 64
    model = dict(kind="live", model=pin, policy="league", predictions=steps)
    check = view.attribution({"model": model}, history, pin)
    assert check["on_repeat"] == info["model"]["on_repeat"]
    edited = deepcopy(model)
    edited["predictions"][1].pop("on_repeat")
    with pytest.raises(ValueError, match="Prediction"):
        view.attribution({"model": edited}, history, pin)
    monkeypatch.setattr(hf.bench, "simulator", lambda n: nullcontext(measure))
    p = object.__new__(hf.RepairPolicy)
    p.policy = "league"
    p.sha256 = pin
    monkeypatch.setattr(hf.RepairPolicy, "reply", lambda self, q: propose([q], [self.policy]))
    dest = tmp_path / "test"
    result = p.design(Path("examples/briefs/repair.json"), dest, on_repeat=REQUEST, refine=False)
    stored, proof = view.check(command.read(dest / "session.json"), result, pin)
    assert proof == check and stored.record() == history.record()
