"""Verify new placements and remove any extra simulator knowledge from the cue."""

from dataclasses import replace

import numpy as np
import pytest

from atompile import fixed_tables as earlier
from atompile import load_feedback as m


def test_new_grid():
    assert len(m.JOBS) == len(set(m.JOBS)) == 128
    assert len(m.REQUESTS) == len(set(m.REQUESTS)) == 960
    prior = m.g.requests("train") + m.g.requests("test")
    assert not set(m.LOADS).intersection(earlier.LOADS["test"])
    assert not set(m.LOADS).intersection({t for p in prior for t in p.loads})
    for i, r in enumerate(m.REQUESTS):
        assert r.index == i
        assert r.loads == m.g.levels(r.first)
        assert r.register == r.site % 8
        assert (r.span, r.axial, r.register) == m.location(r.site)
        assert r.distance(r) == 0
        assert r.distance(prior[r.register * 16]) > 0
        assert r.first == 716 + r.band * 25
    assert all(m.REQUESTS[k].loads[-1] == -1141 for k in range(14, len(m.REQUESTS), 15))
    assert [m.angle(k, j) for j in range(256) for k in m.PHASES] == [
        (2 * j + 1) / 64 for j in range(512)
    ]
    for bad in (-1, 64, 1.0, True):
        with pytest.raises(ValueError):
            m.Request(bad, 0)


def test_known_location():
    a = m.REQUESTS[0]
    assert m.location(0) == (81530, -5630, 0)
    assert m.location(32) == (81560, -5510, 0)
    original = m.g.Request(81500, -5750, 0, 0, 716)
    assert original.distance(a) == a.distance(original) == 450**2 + 600**2
    with pytest.raises(ValueError):
        a.distance(m.REQUESTS[15])


def make(phase):
    # The four slots wrap around the seam. The second pattern depends on one tooth.
    scopes = ((0, 1, 14, 15), (5,), ()) * 85 + ((13, 14, 15),)
    size = sum(4 ** len(x) for x in scopes)
    raw = np.arange(size * 36, dtype=np.int64).reshape(-1, 36)
    raw = (raw % 3001 - 1500) * phase
    raw[0, 0] = m.c.MIN
    raw[1, 1] = m.c.CLIP + 1
    return m.Responses(1, phase, scopes, raw.astype("<i4"))


def test_site_and_signs():
    q = make(3)
    assert q.info()["omitted"] == q.info()["clipped"] == 1
    raw = q.pack()
    other = m.Responses.unpack(1, 3, raw)
    assert other.pack() == raw
    assert not other.ticks.flags.writeable
    for changed in (raw[:-1], raw + b"x", raw[:10] + bytes(72) + raw[82:]):
        with pytest.raises(ValueError):
            m.Responses.unpack(1, 3, changed)
    for site, phase in ((1, 0), (0, 3), (1, 1), (1, 3.0), (True, 3)):
        with pytest.raises(ValueError):
            m.Responses.unpack(site, phase, raw)


def test_independent_costs():
    panels = [make(phase) for phase in m.PHASES]
    draft = "0" * 16
    probes = m.observe(panels, draft)
    windows = sum(m.c.windows(panel.sums()) for panel in panels)
    opposite = m.observe(panels[::-1], draft)
    for j in range(15):
        other = m.q.Feedback.measure(draft, m.c.band(windows, j), 2)
        assert other.pack() == probes[j].pack()
        assert opposite[j].pack() == probes[j].pack()
    for bad in (panels[:1], panels[:1] * 2, [panels[0], replace(panels[1], site=0)]):
        with pytest.raises(ValueError, match="both angular"):
            m.observe(bad, draft)


def test_rounding_order_and_units():
    base = np.full(8, 7 * m.c.DENOM, dtype=np.int64)
    assert m.cue(base, m.c.DENOM).endswith("load 0, next 1, gap 0 in squared error.")
    base[3] += m.c.DENOM
    base[6] += m.c.DENOM * 5 // 2
    assert m.cue(base, m.c.DENOM).endswith("load 6, next 3, gap 2 in squared error.")
    assert m.cue(base * 2, 2 * m.c.DENOM) == m.cue(base, m.c.DENOM)
    base[6] -= 1
    assert "gap 1 " in m.cue(base, m.c.DENOM)
    with pytest.raises(ValueError):
        m.cue(base.astype(float), m.c.DENOM)


def test_only_line_added():
    r = m.REQUESTS[17]
    p = m.observe([make(1), make(3)], "0" * 16)[r.band]
    pred = m.trial.guess(p, set())[0]
    assert pred[m.incumbent(p, pred)].max() == pred[:697].max(axis=1).min()
    control = m.render(r, p, set(), informed=False)
    treatment = m.render(r, p, set(), informed=True).splitlines()
    extra = treatment.pop(2)
    assert extra == m.cue(pred[m.incumbent(p, pred)], p.denom)
    assert "\n".join(treatment) == control == m.trial.prompt(r, p, pred)
    # Changing unseen pairs cannot change the incumbent or the cue.
    old = m.incumbent(p, pred)
    pred[697:] = 0
    assert m.incumbent(p, pred) == old
