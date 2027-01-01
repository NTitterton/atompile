"""Verify every historical command readout including the first discrepancy."""

import json
from copy import deepcopy
from math import nextafter
from pathlib import Path
from types import SimpleNamespace

import pytest

from atompile.fetch import digest
from scripts.workshop import drive_prefixes as short
from scripts.workshop import drive_verified as verified

w = short.w


def originals():
    doc = json.loads(w.OUTPUTS["calibrate"].read_bytes())
    fields = ("version", "protocol", "prior", "drawings", "runner", "solver", "scoring")
    identity = {k: doc[k] for k in fields}
    previous = {
        key: w.historical(w.store.read(source, w.store.LIMIT), key)
        for key, source in (("step", w.earlier.fast.RAW), ("every2", w.earlier.RAW))
    }
    return SimpleNamespace(identity=identity, previous=previous)


def test_constant_and_command_arithmetic():
    env = originals()
    first = short.KEYS[0]
    legacy = env.previous["step"][first]
    assert first == ("ring-94", 0, "5fs", "cold_forward")
    before = deepcopy(legacy)
    command = deepcopy(legacy)
    command["result"].update(
        net_work_ev=38.52145314318507,
        energy_error_ev=-4.095718646901503e-06,
        energy_error_fraction=1.0631159132662164e-07,
    )
    assert legacy["result"]["net_work_ev"] == 38.52145314318506
    proof = short.entry(first, legacy, command)
    assert set(proof["changes"]) == verified.ROUNDING
    assert verified.rebuild(first, legacy, proof) == command
    assert legacy == before
    for key, value in (
        ("credit", 0.1),
        ("net_work_ev", 38.53),
        ("net_work_ev", True),
        ("energy_error_ev", float("inf")),
    ):
        broken = deepcopy(command)
        broken["result"][key] = value
        with pytest.raises(ValueError):
            short.entry(first, legacy, broken)
    for key in ("positive_work_ev", "load_work_ev"):
        broken = deepcopy(command)
        broken["result"][key] = nextafter(command["result"][key], 0.0)
        with pytest.raises(ValueError):
            verified.rebuild(first, legacy, short.entry(first, legacy, broken))
    for key, value in (("trace", "c" * 64), ("end", legacy["peak"]), ("travel", [])):
        with pytest.raises(ValueError):
            short.entry(first, legacy, dict(command, **{key: value}))
    for k in ("command", "trace", "constant", "key"):
        with pytest.raises(ValueError):
            verified.rebuild(first, legacy, dict(proof, **{k: "0" * 64}))
    for index in range(2):
        other = deepcopy(proof)
        pair = other["changes"]["net_work_ev"]
        pair[index] = nextafter(pair[index], 0.0)
        with pytest.raises(ValueError):
            verified.rebuild(first, legacy, other)


def test_short_crosswalk(tmp_path, monkeypatch):
    env = originals()
    before = deepcopy(env.previous)
    proof = json.loads(short.OUT.read_bytes())
    assert digest(short.OUT) == verified.PREFIX_SHA256
    assert proof["reader"] == digest(Path(short.__file__))
    assert len(short.KEYS) == len(set(short.KEYS)) == len(proof["starts"]) == 64
    assert proof["run"] == verified.CACHE
    audited = verified.checked(env, short.CALIBRATION)
    assert env.previous == before
    assert audited.previous["every2"] == before["every2"]
    for key, row in before["step"].items():
        cmd = audited.previous["step"][key]
        assert cmd["trace"] == row["trace"]
        if key not in short.KEYS:
            assert cmd == row
            continue
        assert short.entry(key, row, cmd) == proof["starts"][short.KEYS.index(key)]
    assert w.prerequisite(audited) == w.prerequisite(env)
    with pytest.raises(ValueError):
        verified.checked(env, "1" * 64)
    with pytest.raises(ValueError):
        verified.header(env, "confirm", "1" * 64)
    file = tmp_path / "fake"
    file.write_bytes(short.OUT.read_bytes() + b" ")
    monkeypatch.setattr(short, "OUT", file)
    with pytest.raises(ValueError):
        verified.checked(env, short.CALIBRATION)
    proof["starts"].reverse()
    for n in (64, 63):
        proof["starts"] = proof["starts"][:n]
        file.write_bytes(w.encode(proof))
        monkeypatch.setattr(verified, "PREFIX_SHA256", digest(file))
        with pytest.raises(ValueError):
            verified.checked(env, short.CALIBRATION)
        proof["starts"].reverse()
