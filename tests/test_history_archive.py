"""Compare the public scalar ledger across 17 histories and both follow-ups."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nanollm.workshop import history_archive as a

g, h = a.g, a.h


def parents(headers):
    plan = a.p.report("rim-release-plan")["records"]
    audit = a.p.report("rim-release-audit")["states"]
    prior = {
        k: a.p.report(n)["states"]
        for k, n in (("direct", "sector-flex-audit"), ("restarted", "sector-restarts-audit"))
    }
    items = {}
    for uid, header in headers.items():
        key, sector, torque = uid.rsplit(".", 2)
        tag = sector + "." + torque
        study, gear = key.split(".", 1)
        ref = plan[key]
        zero, loaded = h.pulses.r.access(prior[study][gear]["record"], study)
        origin = dict(
            A=dict(record=zero, failure=None, audit=None),
            push=dict(record=loaded[tag], failure=None, audit=None),
            B=audit[key][tag],
        )
        items[uid] = dict(
            history=uid,
            study=study,
            gear=gear,
            step=tag,
            sector=int(sector),
            torque_pN_nm=int(torque),
            initial=ref["zero"],
            trigger=ref["states"][tag],
            changed=origin["B"]["record"]["state_sha256"],
            header_json=g.encoded(header),
            carbon_sha256=ref["carbon"],
            origin_json=g.encoded(origin),
            drawing="test-" + ref["carbon"],
        )
    return items


def test_source_rows():
    fixed, limits, headers, selected = g.inputs()
    assert fixed["source"] == h.ORIGINAL
    items = parents(headers)
    g.ancestry(items)
    assert len({k["carbon_sha256"] for k in items.values()}) == 6
    assert len({k["initial"] for k in items.values()}) == 8
    for uid, item in items.items():
        assert h.origin(item, limits)[1] == selected[uid]
    key = next(iter(headers))
    row = items[key]
    for name in ("trigger", "initial", "changed", "step"):
        with pytest.raises(ValueError):
            h.origin(dict(row, **{name: "0" * 64}), limits)
    source = json.loads(row["origin_json"])
    source["push"]["record"]["energy_eV"] += 1
    row["origin_json"] = g.encoded(source)
    with pytest.raises(ValueError, match="preparation"):
        g.ancestry(items)


def journal(tmp_path, arms, curves):
    fixed, limits, headers, _ = g.inputs()
    items = parents(headers)
    # Only test the scalar tables. h.evidence separately requires all state shards.
    pkg = a.Package(tmp_path / "partial")
    for name, split, table in g.scalars(fixed, limits, headers, {}, items, arms, curves):
        if name != "rotors":
            a.package.store(pkg, name, split, split, table)
    card = tmp_path / "card"
    card.write_text("{{COUNTS}}")
    pkg.finish(card, "Test", "trials", {})
    db = h.Snapshot(pkg.path)
    with pytest.raises(ValueError, match="inventory"):
        h.evidence(pkg.path, sha256=db.sha256)
    db.counts["states"] = {
        "origin": 51,
        "pulse": sum(
            x["record"] is not None for r in arms.values() for seq in r.values() for x in seq
        ),
        "bent": sum(h.LENGTH for k in curves.values() if not k.get("failure")),
    }
    assert a.preparations(db, headers) == items
    return db


def test_interrupted_branches(tmp_path):
    headers = g.inputs()[2]
    arms = {}
    curves = {}
    for uid, item in parents(headers).items():
        arms[uid] = {
            name: [
                dict(
                    failure="test stop",
                    load=loads[0],
                    sector=j,
                    record=None,
                    audit=None,
                    relative=None,
                )
            ]
            for name, (j, loads) in h.pulses.schedule(item["step"]).items()
        }
        curves[uid] = {"failure": "test stop"}
    db = journal(tmp_path, arms, curves)
    assert db.counts["pulses"]["branches"] == 73
    for item in h.trials(db):
        assert not item["pulse_count"] and not item["first_path"]
        assert h.curves(db, item) == {"failure": "test stop"}
    reports = h.score(db)
    assert reports["paths"]["counts"]["unresolved"] == 17
    assert reports["pulses"]["counts"]["direct"]["first"] == {"unavailable": 12}


def test_reports(tmp_path):
    if not all((g.R / (key + ".json")).exists() for key in ("shape-change", "rim-reversal")):
        pytest.skip("Waiting for both complete matched calculations")
    fixed, limits, headers, selected, arms, curves = g.metadata()
    db = journal(tmp_path, arms, curves)
    assert a.outcomes(db)["pulses"]["restarted"]["trials"] == 5


def test_files(tmp_path):
    import hashlib

    raw = b"\x00" * 48
    item = dict(state_sha256=hashlib.sha256(raw).hexdigest())
    path = (tmp_path / "original").resolve()
    folder = path.parent
    path.write_bytes(raw)
    assert g.values(folder, Path("original"), 1, item).shape == (1, 6)
    (folder / "linked").symlink_to(path)
    for ref in ["original", Path("../original"), path, Path("linked"), Path("missing")]:
        with pytest.raises(ValueError):
            g.values(folder, ref, 1, item)
    path.write_bytes(raw[:-1] + b"\x01")
    with pytest.raises(ValueError, match="atom state"):
        g.values(folder, Path("original"), 1, item)
