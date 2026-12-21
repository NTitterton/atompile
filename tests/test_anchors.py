import numpy as np
import pytest

from nanollm.gears import anchoring, beam
from nanollm.gears.compliance import bushing_mask
from nanollm.gears.parts import REFERENCE


@pytest.mark.skipif(not REFERENCE.exists(), reason="Requires Moore CAD")
def test_anchored_ends_exclude_the_close_contacts():
    reference = beam.recover()
    full = bushing_mask(reference)
    end, count = anchoring.ends(reference)
    assert not (end & ~full).any()
    assert int(end.sum()) == sum(count.values()) == 438
    assert len(count) == 4 and min(count.values()) == 102
    xyz = np.vstack([a.xyz for a in reference.mesh.place(reference.pose())])
    rows = anchoring.contacts(reference, xyz)
    assert len(rows) == 4
    assert [round(r["distance"], 3) for r in rows] == [1.341, 1.382, 1.680, 1.790]
    assert all(full[r["c_id"] - 1] and not end[r["c_id"] - 1] for r in rows)
    moved = xyz.copy()
    moved[full & ~end, 1] += 0.12
    displacement = anchoring.block_motion(reference, xyz, moved)
    assert displacement["interface"]["max"] == pytest.approx(0.12)
    assert displacement["rim"]["max"] == displacement["ends"]["max"] == 0
