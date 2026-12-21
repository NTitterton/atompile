"""Check transfer to the moving support without a local copy of the static calculations."""

import importlib
from pathlib import Path

import numpy as np
import pytest

from nanollm.sites import read_xyz


@pytest.fixture(scope="module")
def motion():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path("scripts").resolve()))
        yield importlib.import_module("hydrogen_motion")


def test_response_with_real_capped_hydrogen(motion):
    h = motion
    models, _ = h.fit.locked()
    for center, bushing, source in [(28, 7, "15558"), (31, 5, "15703")]:
        for state in ("opened", "damped"):
            z, x = read_xyz(Path(f"examples/contacts/h{source}-2-{state}.xyz"))
            u = x[center] - x[bushing]
            u /= np.linalg.norm(u)
            f = dict(
                center=center, bushing=bushing, atomic_numbers=z, positions_angstrom=x, move_unit=u
            )
            predictions = h.predict({0: f}, models)[0]
            for name, m in models.items():
                v, a, b, choice = predictions[name]
                assert v == pytest.approx(m.force(z, x, center) @ u, abs=6e-10)
                assert a == pytest.approx(m.change(z, x, center, 0.01 * u), abs=6e-10)
                assert b == pytest.approx(m.change(z, x, center, -0.01 * u), abs=6e-10)
                assert min(zip([0, a, b], range(3), strict=True))[1] == h.CHOICES.index(choice)
            with pytest.raises(ValueError, match="discrepancy"):
                h.predict({0: dict(f, move_unit=-u)}, models)


def test_preference_regret_and_missing_labels(motion):
    h = motion
    assert h.select(-0.0, 0.0) == "stay"
    assert h.select(-1.0, -1.0) == "away"
    with pytest.raises(ValueError):
        h.select(float("nan"), 0.3)
    r = dict(
        angular_choice="away",
        angular_projected_ev_a=2.0,
        angular_away_delta_ev=-0.003,
        angular_toward_delta_ev=0.005,
        pbe_choice="toward",
        pbe_projected_ev_a=-1.0,
        pbe_away_delta_ev=0.005,
        pbe_toward_delta_ev=-0.001,
    )
    out = h.evaluate([r, dict(r, pbe_choice=None)], "angular", "pbe")
    assert out["n"] == 1 and not out["agree"] and out["higher"] == 1
    assert out["mean_regret_ev"] == pytest.approx(0.006)
    assert out["step_mae_ev"] == pytest.approx(0.007)
    assert out["projection_mae_ev_a"] == pytest.approx(3.0)
    assert out["same_sign"] == 0
    assert h.evaluate([r], "stay", "pbe")["within_mev"] == 1
    assert not h.evaluate([dict(r, pbe_choice=None)], "angular", "pbe")["n"]
    with pytest.raises(ValueError, match="regret"):
        h.evaluate([dict(r, pbe_choice="away")], "toward", "pbe")


def test_recover_the_motion_summary_and_verify_every_visible_measurement(motion):
    import csv
    import json

    from atompile.fetch import digest

    h = motion
    path = Path("reports/hydrogen-motion.csv.gz")
    report = json.loads(Path("reports/hydrogen-motion.json").read_bytes())
    entry = json.loads(Path("reports/experiments.json").read_bytes())["snapshots"][
        "moving-contacts"
    ]
    physical = json.loads(Path("reports/moving-contacts.json").read_bytes())
    audit = json.loads(Path("reports/moving-audit.json").read_bytes())
    package = json.loads(h.RECEIPT.read_bytes())
    assert package["sha256"] == entry["sha256"] == audit["sha256"] == report["sha256"]
    assert digest(path) == report["csv"] and report["model"] == digest(h.fit.MODEL)
    assert package["conflicting_rows"] == 0
    assert package["counts"]["measurements"]["diagnostic"] == 29760
    assert audit["questions"] == 9822 and audit["distinct_prompts"] == 9458
    assert audit["questions"] - package["repeated_prompts"] == audit["distinct_prompts"]
    rows = list(h.load(path))
    for name, value in h.scores(rows).items():
        assert report[name] == value
    assert report["incomplete"] == [4706, 4846]
    assert audit["failed"] == [["pbe", 4706, "toward"], *[["pbe", 4846, k] for k in h.CHOICES]]
    for method in ("xtb", "airebo"):
        assert len({r["geometry"] for r in rows if r[method + "_choice"]}) == 4908
    for case in physical["pbe"]["cases"]:
        j = case["geometry"]
        (r,) = [s for s in rows if s["geometry"] == j]
        assert r["pbe"]
        for m in ("xtb", "airebo", "pbe"):
            if m == "pbe" and j in report["incomplete"]:
                assert m not in case and all(r["pbe_" + k] is None for k in h.FIELDS)
            else:
                assert case[m]["choice"] == r[m + "_choice"]
                assert case[m]["force"] == r[m + "_projected_ev_a"]
                assert case[m]["deltas"] == [h.delta(r, m, c) for c in h.CHOICES]
    assert report["pbe"]["airebo"]["agree"] == 0
    assert report["pbe"]["xtb"]["agree"] == 4
    for key in (
        "primary",
        "primary_near",
        "primary_far",
        "all_observations",
        "unheated",
        "bath",
        "driven_start",
    ):
        for m in ("airebo", *h.CHOICES):
            for k, x in physical[key]["controls"][m].items():
                assert report["xtb"][key][m][k] == x
    assert report["xtb"]["primary"]["angular"]["choices"] == {"toward": 3360}
    assert report["xtb"]["unheated"]["angular"]["agree"] == 758
    table = Path("reports/moving-trajectories.csv")
    assert digest(table) == physical["table"]
    with table.open() as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == physical["trajectory_count"] == 28
    assert sum(int(r["n"]) for r in trials) == 3360
    assert sum(int(r["agree"]) for r in trials) == audit["primary"]["agree"] == 1222
    assert np.mean([float(r["mean_regret_ev"]) for r in trials]) == pytest.approx(
        audit["primary"]["mean_regret_ev"]
    )

    # Recover the displayed numbers independently from the master table.
    view = importlib.import_module("moving_view")
    page = Path("examples/contacts/moving.html").read_text()
    payload = json.loads(page.split('id="records">')[1].split("</script>")[0])
    assert payload["fit"] == report["model"] and payload["pin"] == report["sha256"]
    assert page == view.render(payload)
    found = set()
    for g in payload["series"]:
        for p in g["points"]:
            r = rows[p[0]]
            assert (p[1], p[9]) == (r["geometry"], int(r["pbe"]))
            found.add(p[0])
            for m, i in (("airebo", 6), ("xtb", 7), ("pbe", 8), ("angular", 10), ("pair", 11)):
                if m == "pbe" and r[m + "_choice"] is None:
                    assert p[i] is None
                    continue
                assert p[i] == [
                    round(h.delta(r, m, "away") * 1e8),
                    round(h.delta(r, m, "toward") * 1e8),
                    round(r[m + "_projected_ev_a"] * 1e6),
                    h.CHOICES.index(r[m + "_choice"]),
                ]
            del p[10:]
    assert found == set(range(5008)) and len(payload["series"]) == 128
    view.add_controls(payload, Path("reports/hydrogen-motion.json"))
    assert view.render(payload) == page
