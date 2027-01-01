"""Audit real controller ledgers and reject shifted or duplicated inputs."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from atompile import finer_mount as m
from scripts.workshop import finer_mount as cli


def test_unsafe_or_incomplete(tmp_path):
    x = cli.directory(tmp_path, "measure")
    (x / "bad").touch()
    with pytest.raises(ValueError):
        cli.directory(tmp_path, "measure")
    path = tmp_path / "repeat"
    path.symlink_to(x)
    with pytest.raises(ValueError):
        cli.directory(tmp_path, "repeat")
    with pytest.raises(ValueError):
        cli.load_archive(tmp_path, "0" * 64)


def test_reported_controls():
    for record in cli.io.store.read(m.design.RAW, 25_000_000)[:8]:
        name, arm, j, step = record["key"]
        s = m.previous.drive
        assert name in m.WHEELS and arm in m.SPANS and j in s.POSITIONS and step in s.STEPS
        for sign, raw in record["rows"].items():
            if "startup" in raw:
                h = raw["startup"]
                n = h["result"]["steps"]
                answer = m.decisions(m.DT[step], n, h["travel"])
                assert answer["impulse"] == pytest.approx(h["impulse_pN_nm_ps"])
                assert answer["positive"] == pytest.approx(h["result"]["positive_work_ev"])
                assert answer["net"] == pytest.approx(h["result"]["net_work_ev"])
                for window in [h, *raw["later"]]:
                    assert m.limits(window["result"]) == window["result"]["failures"]
            assert sign in m.DIRECTIONS


@pytest.fixture(scope="module")
def inputs():
    path = Path(os.environ.get("ATOMPILE_SPLIT_TOLERANCE", cli.DEFAULT))
    if not (path / "manifest.json").is_file():
        pytest.skip("Retrieve Split Tolerance to audit every reference measurement")
    return cli.load_archive(path, m.MANIFEST)


def test_all_original_settings(inputs):
    _, seen, prior, seats, tests = inputs
    assert (len(seen), len(prior), len(seats), len(tests)) == (384, 384, 192, 4)
    known = m.panel(prior, m.STEPS[:-1])
    assert known["lead"] == 2
    assert [known["scores"][w]["count"] for w in m.WHEELS] == [30, 28]
    assert [m.panel(prior, (t,))["lead"] for t in m.STEPS[:-1]] == [0, 3]


def test_older_samples_and_failures(inputs):
    _, seen, _, seats, tests = inputs
    for key, row in tests.items():
        case, step = key[:-1], key[-1]
        start = seen[key]
        altered = deepcopy(row)
        altered["startup"]["travel"][1][2] = 0.05
        with pytest.raises(ValueError):
            m.grade(start, step, seats[case], altered)
        altered = deepcopy(row)
        altered["later"][-1]["result"]["late_throughput"] += 1e-5
        with pytest.raises(ValueError):
            m.grade(start, step, seats[case], altered)
        if step == "1.25fs":
            before = json.loads(start["settings_json"])
            assert m.source(start, m.FINE) == before | dict(dt_ps=0.000625, requested_steps=1075200)
        else:
            with pytest.raises(ValueError):
                m.source(start, m.FINE)


def test_published_rows(inputs):
    if not m.OUT.is_file():
        pytest.skip("Finer Mount is unfinished")
    result = json.loads(m.OUT.read_bytes())
    assert m.digest(m.RAW) == result["archive"]
    found = cli.io.store.read(m.RAW, cli.TOTAL)
    info = cli.header(result["build"])
    assert cli.grade(inputs, info, found) | {"archive": result["archive"]} == result
    for bad in (found[:-1], found[:1] + found[:-1], found[::-1]):
        with pytest.raises(ValueError):
            cli.grade(inputs, info, bad)
