# From a carbon edit to a force measurement

[AtomPile tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/elastic-gears) · [Exact downloads](../RELEASE.md#download-the-follow-up-experiments)

How did an optimizer arrive at the hollow interior? Which edits were rejected, what happened under load, and can we recover the force on each site? **Elastic Gears** connects the answers by carbon identity. The [public WIP release](../reports/elastic-gears-dataset.json) includes 94 trials of 80 distinct drawings. We preserved 834 sets of positions and forces for 8,152,732 atom records. Five of the saved states belong to an incomplete trial without all scalar readings. We verified their force and position digests and kept them out of the completed-point statistics.

The [archive audit](../reports/elastic-gears-audit.json) reproduced each judgment from the saved readings and all 30 repair histories from the search tables. The manifest SHA-256 is `773249a4316838db7829c3118aea154d2a6e540a6505f30b3bb6672c6e7826a0`. Two separate checks on the same Spark used only the generated tables, provenance and public source records after packing. [Download the entire archive](../RELEASE.md#download-the-follow-up-experiments) to repeat both audits or use the smaller selection below.

## Choose a question

| Goal | Start here | Evidence |
| --- | --- | --- |
| Remove mass | [Lighter gears](lighter-gears.md) | 3,072 proposed cuts including 385 scored cuts, 12 nominations in 18 slots and two load cycles on each nominee |
| Move material without changing mass | [Material swaps](material-swaps.md) | 144 rounds with 8,543 attempted swaps, 1,152 scored shapes and five-angle torsion curves for six finalists |
| Repair a gear that bends too far | [Regrow](regrow.md) | Two starting drawings, 15 players per drawing, up to 36 candidate solves per player |
| Test a predicted improvement locally | [Free rim](sector-flex.md) | Two opposite arcs per gear on six parents and all six offered edits per parent |
| Check sensitivity to the initial relaxation | [Restarts](sector-restarts.md) | The reference, six parents and one preselected edit per parent |

These are linked public practice exercises. A new drawing may share most of its sites and a long search history with another drawing. Group related designs by their originating search, including every intermediate attempt, when making a split. The force calculations describe isolated followers at zero temperature. The masses always include the S8 driver.

## Follow a carbon site

The three stock records are S8, intact H16 and H16 after the tooth edit. The last one is the 11,274-site reference. An index in `body_carbons` names a carbon **deleted** from that reference. Filling a hole removes the ID from this list. A second deletion elsewhere adds another ID. Rebuild the terminal hydrogens after every exchange. The checksum uses sorted zero-based deletion indices in little-endian signed 64-bit format.

A site in `states` instead indexes a finished follower including regenerated hydrogens. It matches the [reconstructed drawing](../src/atompile/elastic_gears.py) exactly. Use the mapping from the [body editor](../src/nanollm/workshop/body_cuts.py) to trace it back. Avoid matching hydrogen sites by their row number across drawings.

## Compare two kinds of torque

In the two-cycle fixture, the hub is fixed and **the entire rim rotates together**. Both masks include hydrogen. The interior relaxes after every change in torque. Read the angle in millidegrees from the original drawing. Subtract the first unloaded angle to recover deflection. Sum the axial moments of the internal forces on the rim atoms and reverse the sign to get the holding torque. The same sign convention applies to the support.

In the second fixture, **only the central carbon atoms are fixed**. We apply tangential forces to the carbons in one eighth of the outer rim. These forces keep their original directions as the rim moves. The nominal moment applies at the original coordinates. The actual moment uses the deformed positions. Displacement along this fixed load pattern gives the work coordinate `shift`. Use both signed loads to estimate stiffness. Each probe starts at the same zero-load minimum.

The alternative relaxation preserves an intermediate zero called `graph`. Its force residual can exceed tolerance. Use the following completed zero to grade the signed loads. The [reader](../src/atompile/free_states.py) also checks the movement between the two zeros. Failed or incomplete measurements remain visible.

## Read one complete trial

With the [Hub extra installed](data.md#install-just-the-reader), these two selections download the rules and nine successive atomic states for one complete trial. The Spark stored **5,326,136 bytes** for both selections together, including the shared metadata.

```python
from pathlib import Path
from atompile import elastic_gears as gears, tables

root = Path("artifacts/tables")
key = "elastic-gears"
meta = [("rotors", "geometry"), ("trials", "lighter"), ("readings", "lighter"),
        ("rules", "arc"), ("rules", "cycle")]
info = tables.obtain(key, out=root, tables=meta, limit_mb=3)
db = gears.evidence(root / key, sha256=info["manifest"])
trial = next(gears.trials(db, "lighter"))
part = tables.obtain(key, out=root, tables=[("states", "lighter")],
                     offset=trial["offset"], take=trial["saved"], limit_mb=6)
records = list(gears.subset(db, "readings", trial))
scalar = gears.inspect_readings(trial, records)
result = gears.grade(trial, scalar, gears.conditions(db))
points = list(gears.points(db, trial))
print(trial["id"], trial["pair_mDa"] / 1000, len(points), result["status"])
```

This prints `240317-once-310 119777.537 9 passed`. Use `points[1].ase()` to inspect the first positive load with [ASE](https://ase-lib.org/) installed. The reported mass includes the driver. The positions and forces describe only the follower.

Each point holds a read-only array with x, y and z in Å followed by three **bare AIREBO force components** in eV/Å. The digest protects all six float64 numbers per site. With ASE installed, call `point.ase()` to get a nonperiodic structure. Completed points have a single-point calculator. A sector probe also has an `external_eV_A` array. Add it to the calculated forces only when checking the loaded equilibrium. A rigid-rim torque is a generalized load and has no such array.

**A solver stop can leave a partial trial.** Use `saved` and `planned` to tell how many steps exist. A stop at the initial zero can give a trial with zero readings. A later stop may leave positions and forces for a prefix without a corresponding energy record. In that case `measured` is false, `point.diagnostics` is absent and ASE holds the force array in `atoms.arrays["forces_eV_A"]`. Do not infer an energy or count a prefix as a completed response. The archive auditor reconstructs the ordered list of state names, sizes and checksums from the tables and compares it with the [independent repeats](sector-flex.md#repeat-the-measurements).

The wider-angle checks and small finite differences are separate diagnostics. They store energies and torque estimates. Do not count those observations as additional submitted gears, or treat an energy difference at a perturbed angle as a newly minimized state.

## Read a search

The [trajectory reader](../src/atompile/elastic_search.py) uses the tables without loading a language model or a spring solver. The thinning and swap histories include rejected designs. A rejected set of sites may fail geometry checks. The Regrow history includes the options, attempted letters and measured changes. Each unique model input has one row of restricted scores. A proposed shape can affect the next question only after acceptance.

To replay a model policy, pass only its recorded prompt. The step rows also contain the observed scores, decisions and accepted actions. Revealing those fields gives the player the answers.
