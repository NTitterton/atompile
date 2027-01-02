"""The prompt changes only at the three fields specifying a physical cut."""

import pytest
import torch

from nanollm.workshop import partner_choices as run


def test_move_three_fields():
    p = run.p
    ids = torch.arange(3 * p.WIDTH).view(3, p.WIDTH)
    backup = ids.clone()
    for a in range(16):
        out = run.rearranged(ids, a)
        assert torch.equal(run.rearranged(out, a), ids)
        assert torch.equal(out[:, p.USED :], ids[:, p.USED :])
        assert torch.equal(out[:, : p.BASE], ids[:, : p.BASE])
        assert torch.equal(ids, backup)
        for j in range(p.COLS):
            start = p.BASE + j * p.STRIDE
            target = p.BASE + (j ^ a) * p.STRIDE
            for k in range(p.STRIDE):
                ref = target if k in (1, 3, 5) else start
                assert torch.equal(out[:, start + k], ids[:, ref + k])
    for x, a in ((ids, True), (ids, 16), (ids, 1.0), (ids[:, :-1], 1)):
        with pytest.raises(ValueError):
            run.rearranged(x, a)


def test_folders(tmp_path):
    assert len({run.folder(tmp_path, i) for i in range(4)}) == 4
    with pytest.raises(ValueError):
        run.folder(tmp_path, -1)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    with pytest.raises(ValueError):
        run.folder(alias, 0)
