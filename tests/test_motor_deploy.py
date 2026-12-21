"""Select, simulate and independently replay the steady-motor result."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from atompile.fetch import digest
from nanollm import commands
from nanollm.cli import parser
from nanollm.gears import parts
from nanollm.library import design, motor_deploy, motor_view
from nanollm.session import _manifest
from nanollm.synthesis import space
from nanollm.transmission import coupled


def test_compose_motor_flags():
    args = ["compose", "request.json", "out", "--recorded", "field"]
    assert parser().parse_args(args).motor is None
    assert parser().parse_args([*args, "--motor"]).motor is True
    assert parser().parse_args([*args, "--fixed-speed"]).motor is False
    with pytest.raises(SystemExit):
        parser().parse_args([*args, "--motor", "--fixed-speed"])


def test_four_pitch_trial_checks_failures(monkeypatch):
    req = space.Request(space.Window("S8-S16", 80, 0, 810, 40), 8, "delivery")
    domain = SimpleNamespace(build=lambda w, p: ("mesh", "mount"))

    def run(m, mount, request, **options):
        assert m == "mesh" and mount == "mount" and request.loads == (810,)
        assert options == dict(pitches=4, zeta=0.3, stiffness=100.0)
        return dict(status="unseated", admissible=False, credit=0.0, failures=["unseated"]), None

    monkeypatch.setattr(coupled, "run", run)
    assert motor_deploy.screen(domain, req, space.CENTER)["utility"] == -1


@pytest.mark.parametrize("role", ["motor", "library"])
def test_session_rejects_wrong_motor_role(tmp_path, role):
    from atompile.fetch import atomic_json

    files = {}
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        (tmp_path / name).write_bytes(b"fixture")
        files[name] = digest(tmp_path / name)
    choice = dict(
        model="gpt-oss",
        revision="1",
        alternatives={"supervised": {}},
        recommended="supervised",
        archive="a",
        tables={"plan": "b"} if role == "library" else {},
    )
    atomic_json(
        tmp_path / "assembly.json",
        dict(format="assembly-v1", model="gpt-oss", revision="1", choice=choice, files=files),
    )
    with pytest.raises(ValueError, match="motor constraint"):
        _manifest(tmp_path, role)


@pytest.mark.skipif(
    not (parts.REFERENCE.is_file() and coupled.LIBRARY.is_file()),
    reason="Needs the two edited parts and compiled drives",
)
def test_motor_and_control_have_identical_initial_coordinates(tmp_path, monkeypatch):
    # Isolate the deployment measurements from the ranking model.
    candidate = [53, 59, 0, 6, 0]

    def inputs(*args):
        return dict(trained_motor=True, ranked=[dict(program=candidate, library_index=1)])

    monkeypatch.setattr(design, "load", inputs)
    dest = tmp_path / "candidate"
    spec = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    result = design.compose(spec, dest, recorded=tmp_path / "record", pitches=1, dt=0.02)
    assert result["source"]["drive"] == "steady_torque"
    assert result["source"]["attempts"][0]["screen"]["pitches"] == 4
    saved = json.loads((dest / "design.json").read_bytes())
    assert saved["motor_sha256"] == digest(dest / "motor.json")
    response = result["motor"]
    assert response["pair_sha256"] == saved["pair_sha256"]
    assert response["initial_phase_teeth"] == result["simulation"]["initial_phase_teeth"]
    assert response["trace_sha256"] == digest(dest / "motor.npz")
    with np.load(dest / "motor.npz", allow_pickle=False) as data:
        assert tuple(data["columns"]) == coupled.COLUMNS
        np.testing.assert_allclose(
            data["trace"][0, 1:3], result["initial_pose_rad_rad_angstrom_angstrom"][:2], atol=1e-12
        )
    separate = tmp_path / "torque.json"
    commands.duty(
        parser().parse_args(
            [
                "torque",
                str(dest),
                "--stiffness",
                "100",
                "--dt",
                "0.02",
                "--pitches",
                "1",
                "--report",
                str(separate),
            ]
        )
    )
    assert json.loads(separate.read_bytes()) == {
        k: v for k, v in response.items() if k != "trace_sha256"
    }
    fixed = design.compose(
        spec, tmp_path / "control", recorded=tmp_path / "record", motor=False, pitches=1, dt=0.02
    )
    assert fixed["source"]["drive"] == "prescribed_speed" and "motor" not in fixed
    assert "pitches" not in fixed["source"]["attempts"][0]["screen"]
    assert fixed["simulation"] == result["simulation"]
    assert digest(tmp_path / "control" / "pair.xyz") == digest(dest / "pair.xyz")

    view = tmp_path / "pair.html"
    commands.view(parser().parse_args(["view", str(view), str(dest), "--motor"]))
    body = view.read_text()
    assert "Copyright (c) 2025 Tom Moore" in body
    records = json.loads(body.split('id="measurements" type="application/json">')[1].split("<")[0])
    trial = records["cases"][0]["designs"]["p0"]
    assert records["local"]["duration"] == spec["window"]["pitch"]
    assert trial["motor"]["turns"] == -response["follower_turns"]
    assert trial["motor"]["credit"] == response["credit"]
    assert trial["fixed"]["passed"] == fixed["simulation"]["admissible"]
    with pytest.raises(ValueError, match="steady-torque"):
        motor_view.read(tmp_path / "control")
    (dest / "motor.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="trajectory"):
        motor_view.read(dest)


@pytest.mark.parametrize("sign", [1, -1])
def test_motor_view_reports_turns_along_requested_direction(sign):
    values = np.array([[0, 0, 3, 0, 0], [1, sign, 3 - sign * np.pi, 0.01, 2]])
    summary = dict(
        elapsed_ps=1,
        load_work_ev=2,
        admissible=True,
        status="completed",
        delivery_fraction=0.5,
        peak_reaction_nn=4,
        late_throughput=0.99,
        credit=0.96,
    )
    trial = motor_view._motion(values, summary, sign * 900, "digest", True)
    assert trial["turns"] == pytest.approx(0.5)
    assert trial["late"] == 0.99
    assert trial["delivery"] == 0.5
    with pytest.raises(ValueError, match="motion or work"):
        motor_view._motion(values, dict(summary, load_work_ev=3), sign * 900, "digest", True)


def test_motor_view_limits_and_escaping(tmp_path, monkeypatch):
    out = tmp_path / "motion.html"
    a, b = tmp_path / "a", tmp_path / "b"

    def fake(folder):
        setting = dict(torque=450 if folder == a else 350, operation={"load_pn_nm": 900})
        return setting, [{}, {}], dict(motor={"sha256": "m"}, fixed={"sha256": "f"})

    monkeypatch.setattr(motor_view, "read", fake)
    with pytest.raises(ValueError, match="same parent gears"):
        motor_view.export([a, b], out)
    with pytest.raises(ValueError, match="different label"):
        motor_view.export([a, b], out, ["x", "x"])
    assert not out.exists()
    motor_view.export([a], out, ["</script><aside>"])
    assert "</script><aside>" not in out.read_text()
    with pytest.raises(FileExistsError):
        motor_view.export([a], out)
