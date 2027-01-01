"""Preserve visit identities, masses and atom indices without force labels."""

import json

import pytest

from atompile import split_gears as m
from nanollm.workshop import split_archive as a

s = m.s


@pytest.fixture(scope="module")
def geometry():
    files = a.sources()

    def read(name):
        return json.loads(files[m.PLANS[name] + ".json"].read_bytes())

    report = read("search")
    raw = s.read(s.RAW, report["archive"], s.LIMIT, True)
    initial, *_ = a.reference.stock(dict(recipe=read("recipe")))
    return (
        initial,
        list(m.prior.repairs.paths(read("library")["features"])),
        list(m.parents(read("parents"))),
        list(m.edits(raw)),
    )


def test_all_counts():
    for n in range(2, 6):
        counts = m.sizes(n)
        assert counts["edits"]["geometry"] == 4760
        assert sum(counts["loads"].values()) == 256
        assert counts["starts"]["confirmation"] == n * 64
        assert counts["intervals"]["confirmation"] == n * 192
        assert counts["matched"]["confirmation"] == n * 32
    for n in (True, 3.0, 1, 6):
        with pytest.raises(ValueError):
            m.sizes(n)


def test_shared_visits(geometry):
    lab = m.factory(*geometry)
    assert len(set().union(*lab.histories.values())) == 3864
    root = "grown-032"
    first = lab.starts[root]["carbon_sha256"]
    assert lab.trace(root, 2, first) == ()
    assert lab.build(root, 2, first)[1].signature() == lab.named(root)[1].signature()
    known = m.window.settings()["sha256"]
    for n in s.OFFSETS:
        group = s.key(root, n)
        name = json.loads(s.SEARCH.read_bytes())["tickets"][group]["parent"]
        path = lab.trace(root, n, known[name])
        assert len(path[0]["remove"]) == 2
        assert all(len(v["remove"]) == 1 for v in path[1:])
        driver, follower = lab.named(name)
        assert (*m.prior.composition(follower), follower.mass_mDa + driver.mass_mDa) == s.formula(n)
        assert follower.signature() == lab.build(root, n, known[name])[1].signature()
    a, b = ("grown-019", 0), ("grown-033", 0)
    common = lab.histories[a].keys() & lab.histories[b].keys()
    hit = next(h for h in common if h.startswith("150f3f478412"))
    assert lab.trace(*a, hit) != lab.trace(*b, hit)
    assert lab.removed(*a, hit) == lab.removed(*b, hit)
    with pytest.raises(ValueError):
        lab.trace("grown-032", 1, hit)
    with pytest.raises(ValueError):
        lab.named("split-150f")
    with pytest.raises(ValueError):
        m.installed(lab, {})
    assert lab.named("one-02")[1].signature() == lab.stock.references["one-02"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("loss", True),
        ("parent", "0" * 64),
        ("carbon_sha256", "x"),
        ("generation", 1),
        ("turn", 1),
        ("remove", []),
        ("caps", 0),
        ("fill", []),
        ("center_change_A", 0.051),
        ("passed", False),
    ],
)
def test_corruption(geometry, field, value):
    a, b, c, rows = geometry
    with pytest.raises(ValueError):
        m.factory(a, b, c, [dict(rows[0], **{field: value}), *rows[1:]])


def test_repeated(geometry):
    stock, paths, roots, rows = geometry
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots, [rows[0], dict(rows[0], turn=1), *rows[2:]])
    with pytest.raises(ValueError):
        m.factory(stock, paths, roots[::-1], rows)


def test_manifest():
    with pytest.raises(ValueError):
        m.evidence(sha256="0")
