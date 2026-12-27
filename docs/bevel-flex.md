# How stiff are the bevel teeth?

The [bearing game](bevel.md) assumes both gears and tubes are perfectly rigid. The moving teeth can produce a sharp force peak. Does the selected mounting still give a smaller reaction at those angles if the atoms are allowed to move?

This [follow-up](../configs/bevel-flex.json) uses the completed prescribed-speed experiment. We chose the question after seeing that test. The design, work scores and pass criteria stay fixed. A lower static force at a pose could mean the gear retreated from its mate. It cannot establish higher efficiency or a lower impact force in motion.

## Which angles are compared?

For each of the 32 installations, reproduce both directions of the pilot and selected runs at 5 fs. Use the earliest time of the highest net force between the two gears in each. The [replay](../scripts/bevel_peaks.py) checks the entire launch summary, stores both angles and speeds and recomputes the peak by a separate distance search on the original drawing. This gives 128 pairs of angles.

Place **all three designs** at each pair of angles. Keep the installation errors fixed. The selected build (1858) changes the shaft positions and drive tube angle relative to the pilot (1280). Resetting that tube to its original angle gives the control (1856). The control has the same rigid trajectory as the selection. On top of these 128 poses, include the single cold failure of 1858 to diagnose that contact separately. There are 774 scheduled relaxations across the two support conditions.

### Which peaks were recorded?

The two readers recovered all [129 peak positions](../reports/bevel-peaks.json) from the schedule. The warm comparison covers 7,763,328 time samples. The median peaks differed by only 0.027 nN. The largest peaks separated the builds more clearly. An early peak here can follow an immediate start at operating speed.

| Peak source | Warm launches | Peak in the first 10 ps | Median in nN | Largest in nN |
| --- | ---: | ---: | ---: | ---: |
| Pilot 1280 | 64 | 53 | 5.818 | 10.798 |
| Selected 1858 | 64 | 60 | 5.791 | 7.892 |

For a separate cold launch, the recorded peak was at 31.595 ps. Both angular velocities are stored for replay. The static minimization discards those velocities.

## What moves?

Use all 10,092 sites of the original assembly. Rotate the tubes and gears to the measured angles before placing the constraints. The drawing designates 435 motor sites, exactly the drive sites more than 10 Å outward of the tube center along its axis. Apply the same geometric rule at the other end. It finds 435 sites there too.

| Support | Sites held | Sites free | Boundary at each stationary tube |
| --- | ---: | ---: | --- |
| Anchors | 982 | 9,110 | Hold the 56 marked sites |
| Tubes | 1,374 | 8,718 | Hold the entire 252-site tube |

Start a separate minimization for every row. Keep the ends fixed and remove the applied torque, velocity and heat bath. Use [LAMMPS AIREBO](https://docs.lammps.org/pair_airebo.html) with the pinned `CH.airebo`, cutoff 3, both optional terms enabled and free boundaries. The [minimizer](../src/nanollm/gears/stationary.py) uses L-BFGS in coordinates scaled by the drawing's bond graph. The force field supplies all energies and forces. Require the norm of the complete mobile force vector to fall to 0.005 eV/Å or below within 1,200 iterations. Store the actual residual and force traces.

## How is a measurement checked?

Sum the force vectors on the output gear and its tube together before taking the norm. This cancels interactions inside that assembly. Check the separation of the opposite bearing and the two tubes. If the only remaining interface is the gear mesh, compare its reaction to an independent sum of the switched Lennard-Jones forces between the two gears. Repeat the same check at both bearings. Rebuild the LAMMPS neighbor list in a fresh instance for the final energy and all 30,276 force components.

The [site checks](../src/nanollm/bevel/elastic.py) retain the counts of original edges outside their cutoffs, extra close pairs within each piece and close contacts between pieces. The outer reactive cutoffs in the pinned potential are 2 Å for C–C, 1.8 Å for C–H and 1.7 Å for H–H. Proximity alone does not establish a chemical bond. The original drawing already has 36 extra H–H distances inside that last cutoff. We report these separately from contacts across components.

Reject a pose for the paired comparison if any intended interface drops below 0.62 contact diameters, different components enter the reactive cutoff, an original edge is lost or an unintended interface enters range. Keep the rejected row, including the reason. Retain and flag any convergence failure, net force imbalance above 10⁻⁶ nN, independent force discrepancy above 10⁻⁵ nN, or fresh-call error above 2 × 10⁻⁶ eV or 2 × 10⁻⁶ eV/Å. The checks apply at the initial and returned coordinates. They cannot rule out a short contact at an intermediate optimizer step.

For the main comparison use the marked anchors. Subtract the pilot force from the selected force at each common pose. First average the four differences within each complete installation, then average across installations. For the interval resample whole installations 8,192 times with replacement and take the 5th and 95th percentiles. Report the other support, the two builds at their own peak poses and the tube control separately. Track how far the rims turn during relaxation. Exclude the cold example from all comparisons.

The [independent force comparison](bevel-forces.md) applies a second model to the same initial and final coordinates, using the original anchors.

## Pilot check

A diagnostic at the pilot mounting used 36 ps per tooth and 810 pN nm. The largest forward mesh reaction appeared at 7.745 ps. With the original anchors, the reaction fell from 6.092 to 0.431 nN as the atoms settled. The drive rim shifted by −0.48° and the output rim by +0.41°. The largest site displacement was 1.47 Å. The norm of the free forces reached 0.00460 eV/Å after 274 iterations. The number of extra C–H pairs inside 1.8 Å rose from zero to 67, all within individual gears and at distances above 1.78 Å. This example set the convergence and compute budget.

## Did the selected mounting reduce the force after relaxation?

**The primary comparison could not distinguish the two mountings.** At the same pairs of angles, with marked anchors fixed, the selected build averaged 0.442 nN after relaxation and the pilot 0.446 nN. The difference was −0.0041 nN with a 90% interval of −0.0119 to +0.0047. Fixing both entire tubes changed the sign. Those measurements also fit a zero difference.

The [record of all 774 jobs](../reports/bevel-flex.csv) contains **766 completed minimizations**. At the pilot's forward peak on installations 9 and 20, placing either 1858 or 1856 at those angles put sites on different components inside a reactive cutoff. Both support choices were excluded for each, accounting for the eight missing results. All other jobs reached the force tolerance and passed the checks. Excluding these difficult poses limits the primary comparison to the 30 installations with all four matched readings.

| Angles compared | Support | Installations | Before, selected minus pilot (nN) | After (nN) | 90% interval after (nN) |
| --- | --- | ---: | ---: | ---: | ---: |
| Same angles | Anchors | 30 | +2.508 | −0.0041 | −0.0119 to +0.0047 |
| Same angles | Tubes | 30 | +2.508 | +0.0038 | −0.0014 to +0.0094 |
| Each at its own peak | Anchors | 32 | −0.398 | +0.0107 | −0.0045 to +0.0273 |
| Each at its own peak | Tubes | 32 | −0.398 | +0.0234 | +0.0075 to +0.0413 |

**Why does the initial comparison change sign?** Replaying a mounting at its own peak uses an angle it actually reached. Matching the angles also forces each mounting through the other design's peak poses. That can create much closer contacts. The peak from rigid motion and the result of holding both angles fixed while the other atoms settle answer different questions.

Releasing the free sites changed the contact substantially. With marked anchors, the median largest displacement anywhere in a warm assembly was 1.40 Å. The median absolute shifts of drive and output rim angle were 0.142° and 0.168°. Changing just the drive tube rotation from build 1856 to 1858 left the rigid mesh forces equal. After relaxation the selected build averaged 0.0034 nN less with marked anchors (−0.0118 to +0.0036) and 0.0090 nN less with tubes held fixed (−0.0171 to −0.0023). See the [full comparisons](../reports/bevel-flex.json) for the sensitivity to supports.

At the separate cold failure of 1858 the mesh force fell from 8.046 to 0.558 nN with marked anchors. The drive rim retreated 0.671° and the output rim moved 0.639°. This static endpoint cannot tell us how much of the original impulse reaches a moving gear. The [driven experiment](bevel-launch.md) records both ends and both rims during a short launch.

### Did the exported forces reproduce?

The [Mac audit](../reports/bevel-flex-audit.json) recovered 387 starting structures and 766 relaxed ones. Four starting structures have coordinates only. The [Linux recheck](../reports/bevel-flex-replay.json) evaluated the other 1,149 structures in a separate LAMMPS build. Across 34,787,124 force components the largest absolute difference was 2.21 × 10⁻¹⁰ eV/Å or less. The largest energy difference was below 2.77 × 10⁻¹⁰ eV. Both builds used the same force field, so this measures numerical agreement.

## Reproduce the comparison

Start from the saved [bearing game](bevel.md#reproduce-the-design-game) reports in a checkout with the original LAMMPS source tree `lammps-stable_22Jul2025_update3` at its root. Keep previous reports separately when measuring on a different build. Each process needs one CPU. Concurrent copies of the measurement command use the same file locks and skip complete poses.

```sh
sh scripts/build-lammps.sh
sh scripts/shared-lammps.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pytest -q tests/test_bevel_elastic.py
python scripts/bevel_peaks.py --workers 2
python scripts/bevel_peaks.py --verify
python scripts/bevel_peaks.py --read
python scripts/bevel_relax.py --measure
python scripts/bevel_relax.py --verify
python scripts/bevel_relax.py --read
```

The [measurement script](../scripts/bevel_relax.py) stores an array file per pose. It contains starting and relaxed coordinates in Å, both complete force fields in eV/Å and the energy and free force norm at every evaluation. An excluded initial pose stores its coordinates only. Use `--measure --limit 1` to measure one new pose. The local verification recomputes the distances and forces from these arrays. The read-only mode checks the published schedule and report hashes without a simulator.

## Read the contact pairs

The [Bevel Flex tables](../cards/bevel-flex.md) separate common starting poses from the two endpoint calculations. One raw array appears once even though the fixed sites change. Every array has 10,092 rows in the drawing's original order. The two support choices select masks on the same sites.

These positions come from the test installations in the bearing game. Preserve that boundary when comparing game policies. The `case` field is the grouping key for a separate training or validation split within this force dataset. Always keep both directions, the two peak sources, all designs and the cold repeat with the corresponding installation.

```python
import json
import numpy as np
from atompile.snapshot import Snapshot
from nanollm.bevel.relaxed import pairs

pin = json.load(open("reports/bevel-flex-dataset.json"))["sha256"]
db = Snapshot("artifacts/experiments/bevel-flex", sha256=pin)
for contact, start, end in pairs(db):
    if contact["excluded"]:
        continue
    print(contact["from_state"], end.info["support"])
    print("Max displacement in Å", np.linalg.norm(end.positions - start.positions, axis=1).max())
    print("Force on the first atom in eV/Å", end.forces[0])
    break
```

After the measurements, the first three commands build the results, verify them against the archive and package the data. The following check recovers every contact row and repeats the distance and force-sum calculations from Parquet. The last command needs a local LAMMPS library. It evaluates every force component and energy on each exported structure without running the optimizer.

```sh
python scripts/bevel_flex_results.py
python scripts/bevel_flex_results.py --verify
python scripts/bevel_flex_package.py
FLEX_DIR=artifacts/experiments/bevel-flex
FLEX_SHA=$(python -c 'import json; print(json.load(open("reports/bevel-flex-dataset.json"))["sha256"])')
python scripts/check_bevel_flex.py "$FLEX_DIR" --sha256 "$FLEX_SHA" --out reports/bevel-flex-audit.json
python scripts/recompute_flex.py "$FLEX_DIR" --sha256 "$FLEX_SHA"
```

A separate diagnostic checked one shared start and both endpoints before running the full comparison. Using all tube sites as constraints gave 0.450 nN at the same pose where the anchors alone gave 0.431 nN. The Hugging Face reader opened each of the four tables. With the Mac's coordinates and an independent build on Linux, the largest difference among 90,828 force components was 1.71 × 10⁻¹⁰ eV/Å or less.
