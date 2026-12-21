import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears.beam import recover
from nanollm.gears.compliance import bushing_mask, observe, template
from nanollm.gears.parts import LIBRARY, REFERENCE
from nanollm.mechanics import EV_PER_ANGSTROM_TO_NN, EV_TO_PN_NM
from nanollm.posttrain.arena import details
from nanollm.posttrain.moving_arena import MovingBrief, draw


@pytest.mark.skipif(not REFERENCE.exists(), reason="Requires Moore's reference assembly")
def test_exact_beam_geometry():
    b = recover()
    assert b.report["assembly_atoms"] == 83540
    assert len(b.driver_ids) == 4518 and len(b.follower_ids) == 11306
    assert bushing_mask(b).sum() == 1824
    assert b.report["max_reconstruction_error_angstrom"] < 1e-10
    assert b.report["follower"]["largest_difference_angstrom"] < 0.04
    assert b.report["driver"]["largest_difference_angstrom"] < 0.021
    assert b.span == pytest.approx(77.5491268)
    assert b.clock == pytest.approx(7.0783826)
    if LIBRARY.exists():
        q = b.contact()
        assert q["reaction_nn"] == pytest.approx(1.1094013, abs=1e-6)
        assert q["min_r_over_sigma"] == pytest.approx(0.873682, abs=1e-6)


def test_fixed_frame_is_independent_of_train_and_play_briefs():
    cfg = json.loads(Path("configs/beam.json").read_bytes())
    b = MovingBrief(**cfg["brief"])
    sampling = json.loads(Path("configs/moving.json").read_bytes())
    for split in ("train", "play"):
        briefs = draw(b.mesh, split, sampling["per_mesh"][split], sampling["version"])
        assert details(b) not in {details(example) for example in briefs}
    assert cfg["pitches"] == 16
    assert cfg["cases"]["half_step"]["dt_ps"] == cfg["dt_ps"] * 0.5


def test_compliance_forces_and_origin():
    x = np.array([[1, 1, 0, 1, 0, 0, -2, 0], [2, 2, 4, 1, 0, 0, 2, 0]], dtype=float)
    y = observe(x, np.array([6, 1]), 1, 3)
    assert y["pair_force_residual_nn"] == 0
    assert y["min_r_over_sigma"] == pytest.approx(4 / 3.025)
    assert y["reaction_nn"] == pytest.approx(2 * EV_PER_ANGSTROM_TO_NN)
    assert y["follower_torque_pn_nm"] == pytest.approx(2 * EV_TO_PN_NM)
    with pytest.raises(ValueError):
        observe(x[::-1], np.array([6, 1]), 1, 3)
    text = template(1, np.ones(2, dtype=bool), 50, 0.02)
    assert "group clamps id 1 2" in text
    assert text.index("unfix mounting") < text.index("after.dump")
