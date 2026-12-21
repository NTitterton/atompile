import json
from pathlib import Path

import numpy as np
import pytest

from nanollm.gears import pair_view
from nanollm.gears.parts import LIBRARY, REFERENCE, Mesh, Rotor
from nanollm.geometry import Atoms


def test_normalized_contact_can_differ_from_closest_distance():
    def rotor(name):
        return Rotor(
            name,
            8,
            Atoms(np.array([1, 6]), np.array([[0.0, 0, 0], [0, 10.0, 0]])),
            np.array([[0, 1]]),
            name,
        )

    a, b = rotor("d"), rotor("f")
    b.atoms.xyz[1, 0] += 0.15
    closest = pair_view.closest(Mesh(a, b), [0, 0, 2.2, 0], 1.0)
    assert closest["distance"] == pytest.approx(2.35)
    assert closest["ids"] == [2, 4]
    assert closest["reduced"] == pytest.approx(2.35 / 3.4)
    assert closest["center"] == pytest.approx([1.175, 10, 0])


def test_page_matches_operation_and_does_not_embed_script_in_user_labels():
    entry = dict(
        operation={"load": 800},
        name="</script><svg>test",
        rotors=[dict(original="a"), dict(original="b")],
        panel=None,
    )
    page = pair_view.page([entry])
    assert entry["name"] not in page and "@@ATOMS@@" not in page
    assert json.loads(
        page.split('id="payload" type="application/json">')[1].split("</script>")[0]
    ) == [entry]
    with pytest.raises(ValueError, match="same parent"):
        pair_view.page([entry, dict(entry, operation={"load": 900})])


@pytest.mark.skipif(
    not REFERENCE.exists() or not LIBRARY.exists(), reason="Compile contacts and load CAD"
)
def test_portable_pair_to_verified_motion(tmp_path):
    from nanollm.synthesis.design import design

    folder = tmp_path / "mesh"
    brief = json.loads(Path("examples/briefs/assembly.json").read_bytes())
    recipe = ["001", "102", "204", "303", "404"]
    report = design(brief, folder, manual=recipe, pitches=1)
    output = tmp_path / "motion.html"
    (row,) = pair_view.export([folder], output)
    assert row["events"]["peak"]["frame"][4] == report["simulation"]["peak_reaction_nn"]
    assert row["events"]["gap"]["reduced"] == pytest.approx(
        report["simulation"]["min_r_over_sigma"]
    )
    assert row["atoms"] == 15584
    assert row["codes"] == recipe and row["panel"] is None
    assert sum(r["added"] for r in row["rotors"]) == 192
    assert "@@" not in output.read_text()
    with (folder / "motion.npy").open("ab") as changed:
        changed.write(b"!")
    with pytest.raises(ValueError, match="Changed"):
        pair_view.make_entry(folder, "edited")
