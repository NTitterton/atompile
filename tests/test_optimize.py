import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nanollm import cli, optimize, replay


def test_full_cycle_qualification_prefers_nominal_then_passes_then_utility():
    def row(code, ok, passed, score):
        return dict(
            codes=[code, "100", "204", "303", "404"],
            nominal=ok,
            passed=passed,
            utility=score,
        )

    choices = [
        row("005", False, 4, 0.2),
        row("004", True, 2, 0.4),
        row("003", True, 3, -0.2),
        row("002", True, 3, -0.15),
        row("001", True, 3, -0.15),
    ]
    assert optimize.qualify(choices) == dict(
        program=[1, 0, 4, 3, 4], nominal=True, passed=3, score=-0.15
    )
    assert optimize.qualify(choices[:1])["nominal"] is False


def test_optimize_arguments(tmp_path):
    spec = Path("examples/briefs/assembly.json")
    dest = tmp_path / "new"
    p = cli.parser()
    cmd = ["optimize", str(spec), str(dest), "--uniform", "--full-cycle"]
    args = p.parse_args(cmd)
    assert args.uniform and args.full_cycle and args.rounds == 4
    with pytest.raises(SystemExit):
        p.parse_args([*cmd, "--recorded", "file"])
    with pytest.raises(ValueError, match="Choose one"):
        optimize.solve({}, dest)
    for option in [{"rounds": 0}, {"workers": 17}, {"seed": -1}]:
        with pytest.raises(ValueError, match="workers"):
            optimize.solve({}, dest, uniform=True, **option)
    assert not dest.exists()
    dest.mkdir()
    with pytest.raises(FileExistsError):
        optimize.solve({}, dest, uniform=True)


def test_use_only_the_recorded_prior_for_this_request(tmp_path):
    spec = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    manifest = tmp_path / "assembly.json"
    manifest.write_text(
        json.dumps(
            dict(
                model="fixture",
                revision="123",
                choice=dict(recommended="sft"),
                files={"adapter_model.safetensors": "abc"},
            )
        )
    )
    menus = [list(range(n)) for n in (44, 44, 9, 7, 16)]
    path = tmp_path / "fixture.json"
    logits = torch.arange(500, dtype=torch.float32) * 0.01
    model = SimpleNamespace(codec=SimpleNamespace(single=int), logits=lambda p: logits)
    saved = replay.record(model, "assembly", spec, "request", replay.groups(menus), manifest, path)
    actual = optimize.starting_policy(spec, "request", menus, tmp_path, adapter=None, recorded=path)
    assert actual.data == saved.data
    with pytest.raises(ValueError, match="measurement"):
        optimize.starting_policy(spec, "modified", menus, tmp_path, adapter=None, recorded=path)
