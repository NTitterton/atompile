"""Keep the paired scores, signed starts and exported CPU requests tied to the trials."""

import json
import math
import re
from pathlib import Path

import pytest

from nanollm.rival import bench
from nanollm.workshop import permanent, permanent_results


@pytest.fixture
def viewer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from workshop import installations

    return installations


@pytest.fixture
def book(viewer):
    raw = viewer.PAGE.read_bytes()
    data = json.loads(re.search('id="evidence">(.*?)</script>', raw.decode())[1])
    assert data["sha256"] == viewer.DIGEST and viewer.render(data) == raw
    return data


def test_displayed_measurements_and_physical_inputs(book):
    study = json.loads(permanent_results.REPORT.read_bytes())
    plan = permanent.locked(permanent.SEAL, study["selection"])
    count = 0
    for stage, panel in book["panels"].items():
        _, _, requests = permanent.panel(stage, plan)
        for target, (s, results) in zip(requests, panel["items"], strict=True):
            for name, j in panel["index"].items():
                machine, stress = bench.request(
                    {"machine": book["builds"][name], "installation": s}
                )
                assert machine.program == study["deployments"][name]
                assert stress.trials() == target.trials()
                score, *cases = results[j]
                assert len(cases) == 4
                passed = [r for r in cases if isinstance(r, list)]
                for credit, work, supply in passed:
                    assert credit == pytest.approx(work / supply, abs=1.0e-5)
                credits = [r[0] if isinstance(r, list) else 0.0 for r in cases]
                assert score == pytest.approx(0.5 * (min(credits) + sum(credits) / 4), abs=5.1e-7)
                count += 4
    assert count == study["test_launches"] == 9472


def test_duels_match_original_report(book):
    study = json.loads(permanent_results.REPORT.read_bytes())
    assert len(book["pairs"]) == 9
    empty = 0
    for stage, panel in book["panels"].items():
        for a, b in book["pairs"]:
            key = a + "-" + b
            shown = panel["pairs"][key]
            matched = study["panels"][stage]["paired"][key]
            cases = [(v[panel["index"][a]], v[panel["index"][b]]) for s, v in panel["items"]]
            differences = [x[0] - y[0] for x, y in cases]
            assert sum(d > 0 for d in differences) == shown["higher"]
            assert sum(d < 0 for d in differences) == shown["lower"]
            assert math.fsum(differences) / len(cases) == pytest.approx(shown["delta"])
            assert shown["interval"] == matched["score"]["interval"]
            pairs = [
                ab
                for a1, b1 in cases
                for ab in zip(a1[1:], b1[1:], strict=True)
                if all(isinstance(v, list) for v in ab)
            ]
            assert len(pairs) == shown["count"]
            if not pairs:
                empty += 1
                assert shown["fraction"] == [None, None]
            else:
                for j in range(2):
                    observed = sum(z[j][1] for z in pairs) / sum(z[j][2] for z in pairs)
                    assert observed == pytest.approx(shown["fraction"][j], abs=1.0e-5)
    assert empty > 0


def test_no_data_as_code(viewer):
    data = {"unexpected": "</script><script>alert(0)</script>"}
    page = viewer.render(data).decode()
    assert data["unexpected"] not in page and "fetch(" not in page and 'src="http' not in page
    assert json.loads(re.search('id="evidence">(.*?)</script>', page)[1]) == data


def test_recover_from_two_public_tables(viewer):
    folder = Path("artifacts/experiments/fixed-gears")
    if not (folder / "manifest.json").is_file():
        pytest.skip("Requires public Fixed Gears measurements")
    assert viewer.render(viewer.data(folder)) == viewer.PAGE.read_bytes()
