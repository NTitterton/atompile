"""Keep the Open Exchange release tied to the two orders, trade counts and graders."""

from pathlib import Path

import pytest

from atompile import exchange_release as r
from nanollm.workshop import exchange_package as pkg


def test_paths():
    assert r.COUNTS == pkg.db.COUNTS
    files = r.public_files(Path("reports"))
    assert files == pkg.archive.sources()
    assert {k: v.resolve() for k, v in r.model_files(Path("reports")).items()} == {
        k: v.resolve() for k, v in pkg.sources().items()
    }
    assert r.checks.pins(r.GEOMETRY) == pkg.j.g.sources()
    refs = pkg.r.source()
    r.sources(refs, ["nanollm.workshop.exchange_fit", "atompile.exchange_strategy"])
    with pytest.raises(ValueError):
        r.sources(dict(refs, **{"carve.py": "wrong"}), [])
    with pytest.raises(ValueError):
        r.sources(dict(refs, **{"atompile.exchange_prompt": "wrong"}), [])
    with pytest.raises(ValueError):
        r.sources(dict(refs, **{"../../other": "bad"}), [])
    assert len(r.checks.scripts(r.SOURCES)) == 16


def fixture():
    skeleton = {}
    loads = {}
    modes = {}
    for part, n in r.SIZES.items():
        active = n - 1
        skeleton[part] = dict(
            parents=n,
            skipped=["no"],
            results={"legal": 4 * active},
            moves=dict(total=4 * active),
            legs=dict(total=9 * active),
        )
        loads[part] = dict(
            stage=part,
            summary=dict(
                parents=active, moves=4 * active, response_entries=64 * active, unresolved=10
            ),
            rows=[dict(id=str(i), moves=4) for i in range(active)],
            max_relative_error=3e-10,
        )
        for mode in ("train",) if part == "train" else ("original", "reverse"):
            modes[mode] = dict(
                mode=mode,
                final_batch=4 if part == "train" else 1,
                microbatch=1,
                tokens=dict(
                    rows=active, trades=4 * active, endpoints=9 * active, queries=192, width=1280
                ),
            )
    n = r.SIZES["test"] - 1
    options = dict(
        ids=[str(i) for i in range(n)], diagnostics=dict(scores=244 * n, submitted=26 * n)
    )
    summary = dict(
        available=n,
        total=440,
        trades=4 * n,
        unresolved=10,
        skipped=["no"],
        primary="value",
        results={"original": {"original": {"paired": {"league-supervised": "value"}}}},
    )
    return dict(summary=skeleton), loads["train"], loads["test"], modes, options, summary


@pytest.mark.parametrize(
    "change",
    [
        "role",
        "duplicate",
        "origin",
        "error",
        "position",
        "shift",
        "measure",
        "choices",
        "parents",
        "mismatch",
    ],
)
def test_inventory(change):
    args = fixture()
    assert r.summary(*args) == 244 * 439
    parents, train, test, orders, submissions, scores = args
    if change == "role":
        submissions["diagnostics"]["scores"] += 8
    elif change == "duplicate":
        submissions["ids"][2] = submissions["ids"][1]
    elif change == "origin":
        parents["summary"]["test"]["skipped"] = []
    elif change == "error":
        test["max_relative_error"] = 3e-8
    elif change == "position":
        orders["original"]["tokens"]["endpoints"] += 1
    elif change == "shift":
        scores["primary"] = "other"
    elif change == "measure":
        train["summary"]["response_entries"] -= 1
    elif change == "parents":
        train["summary"]["parents"] = 1
    elif change == "mismatch":
        train["rows"][1]["id"] = "no"
    elif change == "choices":
        test["rows"].pop()
    with pytest.raises(ValueError):
        r.summary(*args)
