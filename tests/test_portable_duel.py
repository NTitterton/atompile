"""The equal-budget game is usable with only the wheel and a compiler."""

import json
import os
import shutil
from pathlib import Path

import pytest

from atompile.resources import DRIVE_PREVIEW
from nanollm import demo
from nanollm.cli import parser
from nanollm.synthesis.portable import PortableDuel

REQUEST = json.loads((DRIVE_PREVIEW.parents[2] / demo.BRIEF).read_bytes())
A = ("001", "102", "204", "303", "404")
B = ("000", "100", "204", "303", "404")


def test_configuration_checked_before_compiling(tmp_path):
    for params in ({"rounds": False}, {"workers": 20}, {"powered": 1}, {"full_cycle": "yes"}):
        with pytest.raises(ValueError):
            PortableDuel(**params)
    game = PortableDuel()
    with pytest.raises(ValueError, match="seed"):
        game.reset(REQUEST, seed=-1)
    with pytest.raises(RuntimeError):
        game.step(A, B)
    with pytest.raises(RuntimeError):
        game.export("left", tmp_path / "example")
    game.close()
    args = parser().parse_args(
        ["match", "request", "--left", *A, "--right", *B, "--motor", "--portable"]
    )
    assert args.portable and args.motor


@pytest.mark.skipif(
    not shutil.which(os.environ.get("CC", "cc")), reason="A C11 compiler is required"
)
def test_isolated_worker_reused_without_changing_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with PortableDuel() as game:
        x, y = game.reset(REQUEST, seed=1900)
        work = game._work
        assert x == y and x.remaining == 1
        assert len(y.fields[0]) == 44
        with pytest.raises(RuntimeError):
            game.audit()
        for bad in (None, ["099", *B[1:]], A[1:]):
            with pytest.raises(ValueError):
                game.step(A, bad)
        (left, right), (r, s), done = game.step(A, B)
        assert done and r > 0 and r == -s
        assert left.history[0].codes == A and right.history[0].codes == B
        assert all(len(v.history[0].passed) == 3 for v in (left, right))
        with pytest.raises(RuntimeError):
            game.step(B, B)
        with pytest.raises(FileExistsError):
            game.export("left", tmp_path)
        with pytest.raises(ValueError):
            game.export("unknown", tmp_path / "machine")
        assert not (tmp_path / "machine").exists()
        audit = game.audit()
        assert audit["episodes"][0]["returns"] == [r, s]
        game.reset(REQUEST, seed=1900)
        assert game._work == work
        _, scores, done = game.step(B, B)
        assert scores == (0.0, 0.0) and done
        assert game.audit()["episodes"][0]["conditions"] == audit["episodes"][0]["conditions"]
    assert not work.exists()
    assert Path.cwd().resolve() == tmp_path.resolve()
    assert not list(tmp_path.iterdir())
