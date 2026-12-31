"""Exercise the documented JSON request at the CLI boundary without a model."""

import json
import runpy
import sys

import pytest

from atompile import start_actions as api


def test_edit_from_user_request(tmp_path, monkeypatch, capsys):
    from nanollm.workshop import start_player as live

    def predict(request, policy, seed, folder, ck, *, index, sha256, guard):
        assert (policy, seed, index, sha256, guard) == ("ensemble", None, None, None, False)
        return request

    monkeypatch.setattr(live, "predict", predict)
    path = tmp_path / "request.json"
    script = "scripts/workshop/try_start.py"
    monkeypatch.setattr(
        sys, "argv", [script, "--live", "--policy", "ensemble", "--request", str(path)]
    )
    digit = "0" * 16
    for flags in ("f" * 31 + "e", [False] + [True] * 127):
        path.write_text(json.dumps(dict(draft=digit, passed=flags)))
        runpy.run_path(script, run_name="__main__")
        assert json.loads(capsys.readouterr().out) == api.question(digit, flags)
    for row in (dict(draft=digit), dict(draft=digit, passed="f" * 32, gain=1)):
        path.write_text(json.dumps(row))
        with pytest.raises(SystemExit) as stopped:
            runpy.run_path(script, run_name="__main__")
        assert stopped.value.code == 2
        assert "Supply exactly draft and passed" in capsys.readouterr().err
