import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from nanollm.cli import parser
from nanollm.synthesis.environment import AssemblyDuel

REQUEST = json.loads(Path("examples/briefs/assembly.json").read_bytes())
LEFT = ("001", "102", "204", "303", "404")
RIGHT = ("000", "100", "204", "303", "404")


class Field:
    def __init__(self):
        self.calls = []

    def choices(self, _):
        return ((0, 1), (0, 2), (4, 5), (3, 4), (0, 4))

    def measure(self, job):
        self.calls.append(job)
        _, p, case, _, _ = job
        x = 0.25 * p[0] - 0.5 * ("start" in case)
        return dict(status="unseated", admissible=False, utility=x, steps=0)


def test_simultaneous_match_and_shared_perturbations():
    domain = Field()
    game = AssemblyDuel(rounds=2, domain=domain, workers=1)
    with pytest.raises(RuntimeError):
        game.step(LEFT, RIGHT)
    a, b = game.reset(REQUEST, seed=84)
    assert a.history == b.history == ()
    assert len(a.fields) == 5 and a.fields[0] == ("000", "001")
    assert a.sample(np.random.default_rng(3))[-1] in a.fields[-1]
    with pytest.raises(FrozenInstanceError):
        a.prompt = "cheat"
    with pytest.raises(ValueError):
        game.step(LEFT, ("002", *RIGHT[1:]))
    assert len(domain.calls) == 1
    (a, b), (x, y), done = game.step(LEFT, RIGHT)
    assert not done and x > 0 and x == -y
    assert a.history[0].codes == LEFT and b.history[0].codes == RIGHT
    assert len(domain.calls) == 7 and domain.calls[3][2] == domain.calls[6][2]
    with pytest.raises(RuntimeError):
        game.audit()
    (aa, bb), payoff, done = game.step(RIGHT, RIGHT)
    assert done and len(domain.calls) == 10 and payoff == (0.0, 0.0)
    assert len(a.history) == 1 and aa.history[0] == a.history[0]
    assert bb.history[1] == aa.history[1]
    with pytest.raises(RuntimeError):
        bb.sample(np.random.default_rng(3))
    trace = game.audit()
    first, second = trace["episodes"]
    assert first["conditions"] != second["conditions"] and first["returns"] == [x, y]
    game.reset(REQUEST, seed=84)
    game.step(LEFT, RIGHT)
    game.step(RIGHT, RIGHT)
    assert game.audit() == trace


def test_registered_commands():
    tools = parser()
    assert tools.parse_args(["cuts", "S8"]).part == "S8"
    manual = tools.parse_args(["design", "drive", "in.json", "result", "--opening", "001"])
    assert manual.opening == "001" and manual.budget is None
    duo = tools.parse_args(["match", "in.json", "--left", *LEFT, "--right", *RIGHT])
    assert duo.left == list(LEFT) and duo.right == list(RIGHT)
    assert tools.parse_args(["synthesize", "in", "out", "--program", *LEFT]).program == list(LEFT)
    with pytest.raises(SystemExit):
        tools.parse_args(["synthesize", "in", "out", "--program", *LEFT, "--adapter", "a"])
    assert tools.parse_args(["challenge", "pair"]).folders == [Path("pair")]
