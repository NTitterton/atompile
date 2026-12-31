# How much force remains if the teeth can bend?

In the [launch comparison](start-angle.md), starting in the middle of the available gap helped a hollow gear turn both ways. Starting at its unloaded equilibrium put too much force on the shaft in half the attempts. Those simulations assumed rigid teeth. Here we hold the hubs at the angles where the rigid drive felt the largest reaction, take away the velocities and let the remaining atoms move to a nearby energy minimum.

**This tests a static hold.** A tooth can retreat or change its shape. The instant of maximum reaction in a moving flexible gear could be different. We keep the launch grades unchanged.

## Hold the two hubs at the same angles

The [protocol](../configs/peak-contacts.json) uses the six-carbon repair of Cut 34 (move 42) and the regular Ring 94. We know how both started in the earlier launch study. The choice of these bodies and settings precedes the flexible tests. All 16 positions on each drawing get forward and reverse starts, once at the unloaded equilibrium and once midway between the two loaded equilibria. That makes **128 peaks**. Retain failed starts too.

Take the earliest maximum of support force during the first 672 ps of the [continuous runs](angle-tolerance.md), using only the 1.25 fs step. Use the signed driver angle, its starting tooth and the absolute follower angle. For every peak, place **both** bodies at exactly those two angles. Verify the same inter-gear contact energy, force, holding torques and minimum normalized distance through a separate pair search. A different interior must not change the rigid force at a fixed pair of angles.

Two comparisons answer different questions.

1. For a given drawing, position and direction, compare the relaxed force at its own Unloaded peak with the force at its own Middle peak. These peaks can come at different times and angles. Take Unloaded minus Middle in nN, so a positive value favors Middle. Report move 42 first, then Ring 94. Also give the differences for the original rigid peaks.
2. At the very same angular pose, compare move 42 with Ring 94. Take the force on the lighter gear minus the force on the regular gear. Group these differences by the drawing that supplied the pose and its starting method. A negative value here means **less** force on the lighter gear.

Use a paired mean over the 32 position and direction combinations for each comparison. Report the signs, extrema and medians as well. If any member of a pair fails the numerical or geometric checks, leave the full comparison open and report what could be matched. The positions are related parts of the same wheels. We make no statistical extrapolation to other tooth surfaces.

## Let the non-hub sites relax

Fix all carbon sites within 10 Å of either shaft at the original coordinates of the posed drawing. This includes the 10 Å boundary. Leave every other site free. The shafts remain 81.5 Å apart with −5.75 Å axial offset. The motor, brake and temperature bath are absent.

The [solver](../src/nanollm/workshop/peak_contacts.py) uses the same LAMMPS AIREBO settings as [Loaded Mesh](loaded-mesh.md). There are no periodic copies. Use cutoff 3 with Lennard-Jones and torsion enabled. The spring graph scales the optimization coordinates. LAMMPS supplies the energies and forces. The variable that usually lets the output rotate stays at zero during every evaluation. The solver projects the gradient onto the remaining Cartesian displacements. Neither hub can turn. We calculate the holding torques from the physical forces.

Use the full norm of the mobile force vector for the stopping criterion. A pilot on the unthinned calibration gear stopped when its energy change became small, leaving 0.000698 eV/Å, above the pilot target of 0.0001. We used the [gradient refinement from Loaded Mesh](../src/nanollm/workshop/loaded_mesh.py) for the calibration and every scored pose. It has a stricter target of 0.000001 eV/Å.

## Check without the minimizer

- Sum the force over the entire follower after a fresh evaluation. Report the magnitude in nN. Check both hub reactions against this result and verify that the vector sum over the full pair is close to zero.
- Translate the whole follower in each Cartesian direction by ±0.0004 Å and ±0.0002 Å while holding the driver fixed. The negative energy gradient gives another estimate of the three components of force. Rotate each entire gear about its shaft at ±0.0001 and ±0.00005 radians to recover holding moments. Combine the two centered differences to cancel the leading quadratic error.
- Compare the contact force and torques to sums from a [separate neighbor search](../src/atompile/mesh_state.py) at both endpoints. Check original edges, extra neighbors, reactive distances between components and the closest separation relative to the corresponding pair diameter. Endpoint checks do not rule out intermediate close contacts. Extra pairs within a distance cutoff do not establish that new chemical bonds formed.
- Run all 256 minimizations a second time in reverse task order, starting from the original coordinates. Compare the complete summaries and require byte equality of the final coordinates and forces. Both traversals run on the same DGX Spark.

All cutoffs appear in the protocol. The [scorer](../src/atompile/peak_contacts.py) keeps numerical failures and geometry warnings with the affected positions.

## Calibration on a third drawing

For the [fixed-hub control](../reports/peak-control.json) we took the unthinned assembly with tooth mask 963 at 0.125 driver pitch from the [earlier rigid seat](loaded-mesh.md#does-the-calibration-agree). The pair has 15,792 atoms. It first had a rigid reaction of 0.217817 nN and reached 0.145919 nN after relaxation. The final mobile force norm was 0.0000009506 eV/Å. The force from energy differences agreed within 0.0000015 nN and the two holding moments within 0.00065 pN nm. The second run returned identical coordinates and force digests. We exclude this calibration from the peak comparison.

## Did the alignment advantage survive relaxation?

**The mean reversed sign on the subset we could match.** On Move 42 the middle alignment had the smaller rigid peak on average. After relaxation the mean force at those peak angles was slightly larger for Middle. The result covers 26 of the 32 position and direction pairs. We cannot give the planned 32-pair comparison for either gear.

All forces below are in nN. Take Unloaded minus Middle. A positive difference favors Middle. The rigid rows marked “matched” restrict the original rigid results to the pairs used in the very next row. The count in the last column shows how often Middle gave the smaller force.

| Gear and measurement | Pairs | Unloaded mean | Middle mean | Mean difference | Middle smaller |
| --- | ---: | ---: | ---: | ---: | ---: |
| Move 42, rigid | 32 | 6.707 | 5.252 | +1.455 | 17 |
| Move 42, rigid matched | 26 | 5.935 | 5.204 | +0.731 | 11 |
| Move 42, held | 26 | 0.130 | 0.175 | −0.045 | 7 |
| Ring 94, rigid | 32 | 6.851 | 5.592 | +1.258 | 16 |
| Ring 94, rigid matched | 24 | 6.164 | 5.449 | +0.715 | 10 |
| Ring 94, held | 24 | 0.156 | 0.185 | −0.030 | 9 |

The six missing pairs on Move 42 all had rigid Unloaded peaks between **9.38 and 10.79 nN**. Five failed the initial spacing check and one Middle optimization stopped. These omissions remove several large benefits of Middle from the paired rigid mean. The remaining rigid comparison is sensitive to the large peaks too. Middle had the lower mean even though it won just 11 of 26 comparisons. For the held cases the median difference was −0.074 nN, with individual values from −0.170 to +0.138.

Relaxation reduced the force at **every one of the 114 valid poses** where the original drawing supplied its own peak. The largest change of any site from the drawing reached 3.017 Å. A cut surface can settle by itself. The [isolated rotor comparison](contact-bending.md) measures which shifts remain after accounting for that effect.

## Did the lighter interior reduce the reaction at the same angles?

**It depended on the pose.** Each row compares the two interiors with exactly the same hub angles. Differences are now Move 42 minus Ring 94. A negative value favors the lighter repair. Even the largest mean advantage, 0.0129 nN, came in a group where the lighter gear had a smaller force only 13 times in 31 pairs.

| Source of the angles | Pairs | Mean difference, nN | Median, nN | Range, nN | Move 42 smaller |
| --- | ---: | ---: | ---: | --- | ---: |
| Move 42, Unloaded | 25 | −0.0017 | −0.0014 | −0.1694 to +0.0684 | 14 |
| Move 42, Middle | 31 | −0.0129 | +0.0017 | −0.1480 to +0.1198 | 13 |
| Ring 94, Unloaded | 26 | +0.0024 | +0.0029 | −0.1497 to +0.0970 | 11 |
| Ring 94, Middle | 29 | −0.0023 | +0.0089 | −0.1482 to +0.1367 | 8 |

None of the four groups had all 32 pairs. See the [matched IDs and individual differences](../reports/peak-contacts.json) and [solver records](../reports/peak-contacts.json.gz).

## Which holds passed the checks?

The Spark repeated the **256 attempts** in reverse order. The 251 completed poses reproduced the same coordinates and force components byte for byte. The optimizer stopped on five cases with an excessive displacement or invalid coordinates. Another 24 started with a separation below 0.68 pair diameters. That left **227 usable holds**. All 24 spacing flags came from 12 rigid peaks applied to two interiors.

At the 251 endpoints the largest discrepancy in support force against the independent pair sum was below 4.6 × 10⁻¹³ nN. The largest discrepancy in the energy derivative was below 0.0000072 nN in force and 0.00212 pN nm in moment. No original bond was missing under the neighbor test, and no extra neighbor lay inside the inner cutoff. The static energy decrease on the accepted poses ranged from 342.47 to 377.38 eV for the two rotors together. That includes the strain already present in the initial coordinates.

## Inspect a held contact

Get the [public peak-contacts tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/peak-contacts) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py peak-contacts
export MANIFEST=23a202c07c843d6d606c3a0b7dcf92fbef31b7d59c68f15d1420cb16e5dafcda
```

Read just `contacts / practice` for the 256 holds. A row identifies the drawing that provided the **peak angles** (`source`) and the drawing that **flexed** (`drawing`). Consecutive rows with the same `peak_id` share both angles and the rigid reaction. Compare them to isolate the effect of the interior. To compare starting methods on the original drawing, restrict the rows to `source == drawing` and match both position and direction.

```python
import os
from atompile import held_peaks as holds

db = holds.evidence("artifacts/experiments/peak-contacts", sha256=os.environ["MANIFEST"])
trial = next(r for r in holds.contacts(db) if r["valid"] and r["source"] == r["drawing"])
print(trial["id"], trial["alignment"], trial["rigid_nN"], trial["held_nN"])
```

Add `study / practice` for `holds.grade(db)`. It rechecks the paired groups, including the omissions. A solver stop has a reason and no relaxed state. A flagged endpoint has coordinates and diagnostic values in `measurement_json`. Neither contributes a value to `held_nN`.

### Where did the gear flex?

With the rotor table and both sets of states, identify the site that moved farthest between the two measurements. The stored forces are the internal AIREBO forces in eV/Å, including the reactions at clamped atoms. Axis directions and distances are in the common laboratory frame. Each coordinate is in Å.

```python
import numpy as np

a = holds.read(db, trial["id"], "initial")
b = holds.read(db, trial["id"], "relaxed")
distance = np.linalg.norm(b.values[:, :3] - a.values[:, :3], axis=1)
i = int(distance.argmax())
n = len(a.assembly.driver.z)
part, site = ("driver", i) if i < n else ("follower", i - n)
print(part, site, int(a.assembly.z[i]), distance[i])
print("Raw force on this site", b.values[i, 3:])
print("Reaction on the follower in nN", holds.score.support(b.analysis))
```

The first 4,518 rows are the driver. `assembly.bonds` gives zero-based pairs on the combined drawing. `b.ase()` returns a nonperiodic ASE object with a single-point calculator and arrays for `component`, `site`, `hub` and the undeformed reference positions. The hub mask identifies the constraints used in the simulation. An ASE force query returns the raw forces on those sites. To process an entire set sequentially, use `holds.states(db, "initial")` or `holds.states(db, "relaxed")` and join on `sample.row["id"]`. The relaxed iterator skips the stops.

These angles come from the [two machines in the gallery](../site/README.md#try-half-a-degree). All states share one driver and one of two related followers. Keep that relationship in mind when splitting the data for a prediction task. A random split by atom or state can leak most of a design between sets.

## Reproduce the contact check

Use the [native build and pinned LAMMPS setup](../AGENTS.md#checks). This also needs the shared library for the [loaded gear tests](loaded-mesh.md). Use a checkout with the reference CAD and the original [alignment inputs](angle-tolerance.md#reproduce-the-comparison). The [runner](../scripts/workshop/peak_contacts.py) uses `.local/build/force/liblammps.so` on Linux by default. Use `--library` for a matching local path. Keep `RUNS` on a volume with at least 12 GB free after writing the states.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
task=scripts/workshop/peak_contacts.py
peak_digest() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
python "$task" confirm
calibration=$(peak_digest reports/peak-control.json)
```

Check the Git revision of the alignment report and selected peak angles before taking local digests.

```sh
report=$(peak_digest reports/angle-tolerance.json)
python "$task" validate --calibration "$calibration" --report "$report"
plan=$(peak_digest reports/peak-contact-plan.json)
run_holds() {
  python "$task" "$@" --root "$RUNS" --report "$report" --calibration "$calibration" --plan "$plan"
}
run_holds measure --workers 4
run_holds repeat --workers 4
run_holds verify
run_holds check
```

In a checkout without those reports use `control` before `confirm`, `plan` before `validate` and `record` before `verify`. Each completed `states/NNN.bin` contains six little-endian binary64 values per atom, the three coordinates in Å followed by the force components in eV/Å. Use the order of the posed drawing, driver then follower. The final `check` only needs the compressed public summaries and original input drawings. The AtomPile archive also provides the exact terminal coordinates and forces. To create it, use the same settings as the two runs. The builder computes the initial forces anew at every pose, even for a solver stop, and checks every available initial reading. The first audit reruns a fresh static force evaluation for both stages, including flagged states, and requires identical energy and force bytes.

```sh
FOLDER=runs/fresh/peak-contacts
python scripts/workshop/pack_peaks.py build --root "$RUNS" --folder "$FOLDER" --verify
python scripts/workshop/pack_peaks.py audit --folder "$FOLDER" --sha256 "$MANIFEST" --verify --forces
```

Use a fresh output folder. The two commands above compare with the existing receipts. Leave off `--verify` when building and auditing the package for the first time without those receipts. For a downloaded table set in its own directory `$FOLDER`, use `python scripts/workshop/pack_peaks.py audit --sha256 "$MANIFEST" --verify --tables --folder "$FOLDER"`. This checks the contact mechanics and labels from the supplied coordinates and forces. Add `--forces` to repeat the static LAMMPS calculations with the pinned build.
