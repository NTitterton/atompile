# Can the edited teeth hold the load?

A rigid gear can put the right torque on the other gear even when its own atoms are far from equilibrium. What reaches the shaft after the atoms move?

We [registered a test](../configs/static-load.json) on the S8–H16 transmissions from [Rivals](rivals.md). Keep the original selection rule. At each of eight installations, apply a steady torque in each direction and let the teeth settle. The experiment concerns engagement at rest. It measures neither efficiency nor the distance a transmission can travel.

## What happened on the first assembly?

The [pilot](../reports/static-load-pilot.json) uses opening 1. Keep S8 intact and use cut 059 on H16. Separate the shafts by 82.10 Å and offset H16 by −2 Å along its axis. Start on tooth zero with a load of +925 pN nm. The two gears contain 15,792 sites. We used this opening to set the numerical checks and exclude it from the comparison.

| Observation | Initial pose | Under load after relaxation |
| --- | ---: | ---: |
| Moment on the entire follower, pN nm | −924.986 | −924.976 |
| Moment on just the follower core, pN nm | −43,794.768 | −924.985 |
| Net force on the follower, nN | 0.2632 | 0.2065 |
| Norm of forces on all mobile sites, eV/Å | 141.406 | 0.00089 |
| Nearest pair across gears, Å | 2.263 | 2.283 |

The first column is an all-atom force evaluation at the angle chosen by the rigid model. Internal forces cancel when summed over the entire follower. They can put a large moment on its core alone. Releasing the surrounding atoms allowed the core and the mesh to balance the same external load. The core rotated only 0.00213 of a tooth further. The largest local site displacement after removing the imposed shaft motion was **2.67 Å**. No original edge left its distance cutoff. The number of extra short pairs within the two parts rose from 30 to 199, including six carbon pairs. These are geometric counts. They do not determine bond order, and the initially drawn machine may have substantial internal strain.

The Mac solver used 719 iterations and 790 potential evaluations. An independent angular energy difference at ±0.00005 rad gave −925.046 pN nm, 0.071 from the force sum. At ±0.00001 rad it gave −924.980 pN nm, 0.005 from the sum. We chose this finer check for the full comparison. Re-evaluating the four states with the Spark build changed the energies by at most 8.74 × 10⁻¹¹ eV and the endpoint force components by at most 2.98 × 10⁻¹¹ eV/Å. This checks implementation agreement within AIREBO. The [force comparison](bevel-forces.md) explains why an independent physical model still matters.

## What holds the gear?

Use the [same pinned AIREBO field](bevel-flex.md#which-angles-are-compared) in LAMMPS. Hold all sites within 10 Å of the input axis in place. The output core has the same radius and can rotate as a unit about the installed output axis. The remaining sites on both gears move in three dimensions. In the pilot there are 2,969 core sites across both gears. The other 12,823 sites have independent displacements.

Start from the usual rigid loaded angle. If the solver finds no seat, keep the failure. The [loaded potential](../src/nanollm/rival/seating.py) is

$$V(u,\phi)=E_{\mathrm{AIREBO}}(x(u,\phi))-T\phi.$$

Here $T$ is the signed external torque in eV per radian. The follower angle $\phi$ is relative to the starting seat. Apply displacements $u$ in the local gear frames, then rotate the entire output assembly. The derivative of the field energy with respect to this coordinate is minus the total axial moment on the follower. At equilibrium this balances the external torque. Verify the same balance using only the forces on the rigid core. The [checks](../src/nanollm/rival/seat_checks.py) also find cross-gear pairs with an independent distance search and compare their switched Lennard-Jones force with the sum over the full follower.

Use a bond graph to scale optimization steps. L-BFGS-B may turn the output by up to 0.15 of one tooth on either side of its starting seat, staying within 0.35 of a tooth of the nominal engagement. Keep the lowest loaded potential seen in up to 1,800 iterations. Reaching either angular stop fails the test. A large change in the unloaded potential from relaxing the drawing cannot be counted as work transmitted by the gears.

### When is a position counted?

- The free force norm must be at most 0.001 eV/Å. The core and whole follower each have to balance torque within 2 pN nm. Each net force must be at most 8 nN.
- No original edge can leave the outer distance cutoff and no new cross-gear pair can enter it. The cutoffs for C–C, C–H and H–H are 2, 1.8 and 1.7 Å. Reject any extra pair inside 1.7, 1.3 or 1.1 Å respectively. Keep outer counts even for accepted states. Inspect both endpoints.
- Rotate the whole relaxed follower by ±0.00001 rad without additional relaxation. The symmetric energy difference must agree with the summed moment within 0.1 pN nm. Require positive local energy curvature for that rigid rotation. This last check leaves all other stability directions open.

## Which designs and starts are paired?

Use the Rivals validation winner among the original six builds, all three direct winners and all three league winners. For every one, restore the original teeth at the same shaft locations and register and solve again from its own seat. Identical assemblies need only one calculation per condition. The eight installations cover every initial driver tooth once, with independent, uniformly distributed errors in shaft separation, axial offset and load from the Rivals ranges. Each sign uses the same errors. Use unmodified interaction diameters. Speed has no role at rest.

Repeat the first two installations with 15 Å cores. Report the counts for these wider supports separately. A change in core radius changes the constraints. These small panels use one gear family. The pilot, the comparisons here and the held-out motion tests have distinct roles.

## Did the cut help the teeth hold torque?

With 10 Å cores, **the league designs held both directions on 10 of 24 installations**. Restoring the original teeth at the same mountings raised that to 17. The direct and league winners all used cuts 000/059. Differences between those two rows come from where the designer placed the gears. The validation winner among the six openings used 028/059.

| Machine | Signed trials passed | Both directions passed | Signed trials with original teeth | Both directions with original teeth |
| --- | ---: | ---: | ---: | ---: |
| Best opening | 12/16 | 5/8 | 15/16 | 7/8 |
| Direct designer, uniform tests | 36/48 | 15/24 | 40/48 | 16/24 |
| League designer, learned tester | 31/48 | 10/24 | 40/48 | 17/24 |

The [paired counts](../reports/static-load.json) preserve the exceptions. On the league mountings the cut passed 4 signed trials where intact teeth failed, and failed 13 where intact teeth passed. Comparing the two trained groups at their own mountings, 28 trials passed for both, 3 only for league and 8 only for direct. The median difference in follower force among the 28 shared passes was −0.00155 nN (league minus direct). Each group has three designs tested on the same eight installations, so the 48 trials share most of their inputs.

Changing the shaft support changed the ordering. On the first two installations per design, widening the cores from 10 to 15 Å raised league passes from 8/12 to 11/12 and reduced direct passes from 10/12 to 8/12. A design chosen for [rigid motion](rivals.md) needs a separate check under the intended support constraints.

### Why were 59 trials rejected?

The Spark made 202,303 potential evaluations for 280 positions including both core sizes and both versions of the teeth. All had a starting angle. Of the 59 that failed, 29 reached an angular stop with torque still out of balance. Twelve of those also exceeded the free force limit. The other 30 failed **only** the numerical force tolerance. Their residual norms ranged from 0.001001 to 0.002244 eV/Å. They remain failures in the table. They do not establish that a stable position is impossible.

The largest displacement of any site in an accepted trial was 3.38 Å. The [second LAMMPS build](../reports/static-load-replay.json) evaluated the saved geometries again, covering 560 endpoints and 9,008,000 force vectors. The largest difference in a force component was 2.14 × 10⁻¹⁰ eV/Å. The largest difference in moment was 5.59 × 10⁻¹⁰ pN nm. This checks the force evaluation at the recorded endpoints. It leaves open whether a different optimizer would find another equilibrium.

## Reproduce the calculation

Install the [native kernels and LAMMPS library](../AGENTS.md#which-native-code-do-i-need). Use one CPU thread per worker. The first command below creates a new measured pilot and the second replays its arrays. Use a new output path for a new build. Omitting `--report` selects the archived report.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/rival/seat.py pilot --root runs/my-static --report runs/my-static/check.json
python scripts/rival/seat.py pilot --root runs/my-static --report runs/my-static/check.json --recheck
```

After [Rivals selection](rivals.md#commit-and-test-one-build-per-run), use the published selection digest as `SEAL`. The full calculation requires the candidate and selection files. Concurrent processes can share a run directory. Each holds a per-trial lock until the array file and receipt are both installed. Replaying on a second host only needs the finished folders, selections, source, kernels and a second local LAMMPS build.

```sh
python scripts/rival/seat.py plan --sha256 "$SEAL"
python scripts/rival/seat.py run --sha256 "$SEAL"
python scripts/rival/seat.py replay --sha256 "$SEAL" --report runs/static-load/check.json
python scripts/rival/seat.py verify --sha256 "$SEAL" --report runs/static-load/check.json
```

## Inspect the forces without running LAMMPS

The [data card](../cards/static-load.md) describes `trials` and `atoms`. The [reader](../src/nanollm/rival/seat_tables.py) joins them by attempt, reconstructs arrays and checks their hashes. It keeps the true order of sites and the original edge list for each assembly, including caps. Run this after building or downloading the static load tables.

```python
from atompile.snapshot import Snapshot
from nanollm.rival.seat_tables import measurements

db = Snapshot("artifacts/experiments/static-load")
example, = measurements(db, "diagnostic")
output = slice(example.split, None)
print(example.numbers[output].shape, example.core[output].sum())
print(example.arrays["final_force"][output].sum(axis=0))  # eV/Å
print(example.trial["torque_pn_nm"], example.trial["core_error_pn_nm"])
```

To build a new release, use the completed pilot and comparison folders. The results script expects the independent replay at its default path, `reports/static-load-replay.json`. It counts failures to find a starting angle, numerical failures and physical checks separately. A single failure can have several causes. Net force comparisons between two arms use positions accepted in both. Repeated designs contribute to the score of each player that selected them.

```sh
python scripts/rival/seat_results.py --sha256 "$SEAL"
python scripts/rival/seat_results.py --sha256 "$SEAL" --verify
python scripts/rival/seat_package.py build --selection-sha256 "$SEAL"
```

The last command prints the dataset manifest hash. Set `DATA` to this hash. The [audit](../scripts/rival/seat_package.py) uses the two public tables and the provenance records to reconstruct all jobs, gradients at the endpoints and comparisons. It requires the compiled contact kernels and does not need the optimizer's original run folders.

```sh
python scripts/rival/seat_package.py audit --selection-sha256 "$SEAL" --sha256 "$DATA"
python scripts/rival/seat_package.py audit --selection-sha256 "$SEAL" --sha256 "$DATA" --verify
```

## Can the language model's repair hold the load?

The static test above measures one permanent design per policy. In the [two-step repair experiment](repair-training.md), the designer makes a new choice after observing a particular installation. Which of these choices hold torque when the teeth can flex?

The [paired protocol](../configs/repair-load.json) fixes the first 18 sessions, three per opening, before either language-model experiment begins its 5 fs transfer tests. Use the saved repair with the highest 20 fs score, retaining the opening if neither proposal won. Compare six machines in every session.

| Entry | Machine |
| --- | --- |
| `opening` | Original machine before any repair |
| `base` | Untuned GPT-OSS-120B |
| `sft` | Same model after imitating six-token repairs |
| `league` | Same model after live simulator self-play |
| `readings` | Separate 95B model with measured feedback |
| `rule` | Fixed two-edit rule heading toward the sixth opening |

Apply the fresh **transfer** installation to each choice, keeping its tooth, shaft errors and load. As in the static test, use standard diameters. There is no prescribed speed. Keep 10 Å cores and try both signs. Every machine gets a result even if there is no rigid seat. When multiple methods select the same build on an installation they receive the same measurements. There are 216 signed entries before sharing.

A session passes only when **both directions** meet all static criteria. The primary count pairs `league` with `sft` across the 18 sessions, reporting how often both passed, only one passed or neither did. Also compare net forces on identical signed conditions where both succeeded. This sample describes possible failure mechanisms. It cannot settle the full experiment's question about delivered energy.

Use both published deployment hashes. The [driver](../scripts/rival/repair_loads.py) shares the static solver and independent force checks. The summary verifies the registered sessions, hashes and coverage, and counts repeated choices once when totaling simulator work.

```sh
for stage in plan run replay verify summary
do
  python scripts/rival/repair_loads.py "$stage" --sha256 "$SEAL" --control-sha256 "$CONTROLS"
done
python scripts/rival/repair_loads.py summary --sha256 "$SEAL" --control-sha256 "$CONTROLS" --verify
```

### Did the repaired machines hold the stationary load?

**Self-play and imitation made identical choices on all 18 installations.** Both held the load in both directions on 11. Four installations passed with the opening and failed with both trained policies. There was no change the other way. At nine installations these policies retained the original machine.

| Policy | Positive / 18 | Negative / 18 | Both / 18 |
| --- | ---: | ---: | ---: |
| Opening | 18 | 15 | 15 |
| GPT-OSS-120B before training | 18 | 15 | 15 |
| Imitation | 15 | 14 | 11 |
| Self-play | 15 | 14 | 11 |
| 95B with readings | 18 | 15 | 15 |
| Rule | 17 | 15 | 14 |

Sharing identical measurements left 41 installed builds and 82 signed trials. All reached the solver. Of the 10 failed trials, nine exceeded the tolerance for residual forces on unconstrained atoms, two missed the torque tolerance and two reached the angle limit. These causes overlap. A solver that stops with residual forces above tolerance leaves the equilibrium unresolved. It does not show that a tooth broke.

The [result](../reports/repair-load.json) covers 67,210 force evaluations. A [second LAMMPS build](../reports/repair-load-replay.json) recomputed the endpoints of every trial. The largest discrepancy in atomic force was below 2 × 10⁻¹⁰ eV/Å. Replaying the same potential checks the calculation. Establishing its physical accuracy would require independent evidence.

### Read both static panels

The full release puts the permanent designs in `test` and the repair sessions in a separate split called `repair`. The pilot stays in `diagnostic`. Within each split join `trials` and `atoms` on `id`. The `designs` list in the repair split contains one or more labels such as `002/league`, meaning the third deployment after 120B self-play. Each of the six players has two signed trials per session after expanding shared measurements.

```python
from collections import defaultdict
from datasets import load_dataset

fits = defaultdict(dict)
for trial in load_dataset("nicktitterton/atompile", "trials", revision="static-load",
                          split="repair", streaming=True):
    for role in trial["designs"]:
        assert trial["direction"] not in fits[role]
        fits[role][trial["direction"]] = trial["passed"]

assert len(fits) == 18 * 6 and all(set(row) == {-1, 1} for row in fits.values())
for arm in ("opening", "base", "sft", "league", "readings", "rule"):
    print(arm, sum(all(fits[f"{i:03}/{arm}"].values()) for i in range(18)))
```

For the full release use the following commands in place of the earlier single-panel packaging commands. Set `RIVALS` to the Rivals selection hash, `SEAL` to the 120B commitment and `CONTROLS` to the 95B and controls commitment. The compiler and training dependencies are required to verify the protocols. The last command reads from the archive without the measured run folders.

```sh
python scripts/rival/seat_package.py build --selection-sha256 "$RIVALS" \
    --repair-sha256 "$SEAL" --control-sha256 "$CONTROLS"
python scripts/rival/seat_package.py audit --selection-sha256 "$RIVALS" \
    --repair-sha256 "$SEAL" --control-sha256 "$CONTROLS" --sha256 "$DATA"
python scripts/rival/seat_package.py audit --selection-sha256 "$RIVALS" \
    --repair-sha256 "$SEAL" --control-sha256 "$CONTROLS" --sha256 "$DATA" --verify
```

## Can the same repair hold torque and complete a turn?

These [stationary trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/static-load) and the [moving starts](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) are public. The two tables needed for this comparison total 2,962,454 bytes with their manifests.

Use two `trials` tables to test both requirements. A **hold** needs equilibrium in both directions with the flexible teeth. A **turn** needs all four 5 fs launches to pass the [rigid motion tests](motion.md#work-and-admissibility), starting from rest and at speed in both directions. Keep the force tolerance failures visible. This is a descriptive comparison added after the transfer results. It has no role in assigning a repair or selecting a checkpoint.

The [reader](../scripts/rival/hold_and_turn.py) matches `000/league` to `transfer.000.league`, and similarly for each session and player. It requires exact agreement on both cuts, register, starting tooth, installed separation, axial offset and signed load. Within an installation all players must face the same speed and interaction scale during motion. The stationary calculation uses standard diameters. The force fields and mechanical constraints differ. Passing both checks still leaves the motion of a flexible gear untested.

There are 108 policy choices on 18 transfer installations. Counting each installed build once per session leaves **41**. To reproduce the comparison from the two releases, download only the two tables. The last command checks the counts, shared assignments and individual failures.

```sh
python scripts/download_tables.py repairs --out artifacts/tables --table trials test --limit-mb 4
python scripts/download_tables.py static-load --out artifacts/tables --table trials repair --limit-mb 4
python scripts/rival/hold_and_turn.py --root artifacts/tables --verify
```

### What passed both tests?

**12 of 41 installed builds met both criteria.** This count gives each distinct machine on each installation one vote. Of the 31 that held both signs, 19 missed at least one moving start. Five more passed all four starts but failed the stationary check. All five failures were solely due to unresolved atomic forces. A longer relaxation might change these five classifications.

| Policy | Held and turned | Held only | Turned only | Neither |
| --- | ---: | ---: | ---: | ---: |
| Opening | 4 | 11 | 2 | 1 |
| GPT-OSS-120B before training | 3 | 12 | 2 | 1 |
| Imitation | 6 | 5 | 4 | 3 |
| Self-play | 6 | 5 | 4 | 3 |
| 95B with readings | 4 | 11 | 2 | 1 |
| Rule | 7 | 7 | 3 | 1 |
| **Distinct installations and builds** | **12** | **19** | **5** | **5** |

These are 18 sessions per policy. The same hardware can appear on several rows. The [paired records](../reports/hold-and-turn.json) identify the policies, both static trials and every failed start. In session 0 the opening held the load but failed all four starts. The [energy and force checks](#did-the-repaired-machines-hold-the-stationary-load) and a complete turn answer different mechanical questions.

## Does another relaxation resolve the borderline cases?

Every stationary trial that failed **only** the residual force check stopped at a relative energy tolerance. There are 30 of these in `test` and eight in `repair`. At the scale of the total energy the remaining differences can be very small. The five builds that passed every start but missed the stationary criteria are among these cases.

We gave **all 38** a second local minimization from their archived endpoint. Subtract the starting field energy as a constant in the objective. Keep the original load, angle limits and all original acceptance thresholds. Allow at most 200 additional iterations. Retain the endpoint of lowest loaded potential, including the original endpoint. Repeat the angular probes, contact and force checks. Report all new outcomes separately as a numerical sensitivity check, without changing the primary counts or overwriting any deposited record. Apply the same procedure to any trials that miss only the force check in the [fixed gear test](permanent.md#can-the-fixed-design-hold-torque-with-flexible-teeth).

### Continue a recorded equilibrium search

The [restart plan](../reports/static-relax-plan.json) lists the source split and trial number of every included measurement alongside its original structure and force digest. The [solver](../src/nanollm/rival/relaxation.py) uses the archived coordinates at the lowest loaded potential as the origin of a new local frame. It shifts the angular bounds by exactly the accumulated rotation and retains the same bond graph. The new optimizer sees the change in field energy minus torque times the additional angle. The record keeps absolute energies, cumulative angles, the complete original history and the new history.

The [settings](../configs/static-relax.json) specify a tighter internal stopping goal of 0.0008 eV/Å, leaving the acceptance test at 0.001 eV/Å. The solver can still stop early on a line search or convergence test. The verifier checks that the new trace begins at the old minimum. A second host recomputes the fields and slopes independently.

With [Static Load](https://huggingface.co/datasets/nicktitterton/atompile/tree/static-load) at `artifacts/experiments/static-load`, check the schedule and run this comparison. Run the third command on the second host after copying the completed `runs/static-relax/trial-*` folders. Bring back `reports/static-relax-replay.json` for the fourth command.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/rival/relax.py static check
python scripts/rival/relax.py static run
python scripts/rival/relax.py static replay
python scripts/rival/relax.py static verify
```

### How many failures depended on stopping early?

**Twenty-three of the 38 positions passed after a second search.** The largest site motion between the two reported minima was just 0.000149 Å. The first pass counted some nearly balanced assemblies as failures. The relative ranking of the two sets of Rivals designs at 10 Å core radius stayed the same.

| Measurement | Original check | With the extra search |
| --- | ---: | ---: |
| Rivals, both core sizes, all signed positions / 280 | 221 | 241 |
| Direct training, 10 Å cores, held both signs / 24 | 15 | 18 |
| Self-play, 10 Å cores, held both signs / 24 | 10 | 13 |
| Same self-play mountings with intact teeth, held both signs / 24 | 17 | 20 |
| Language-model repair panel, signed positions / 82 | 72 | 75 |
| Distinct builds at their installations, held both signs / 41 | 31 | 34 |
| Held both signs and passed all four moving starts / 41 | 12 | 14 |

The two new joint passes came from session 13, where all six policies chose the same machine, and session 14, where only the rule chose the newly passing machine. For the 120B self-play and supervised repairs the joint count rose from six to seven out of 18. For the rule it rose from seven to nine. We changed no motion records.

The [second pass](../reports/static-relax.json) used 826 additional field evaluations in minimization. Twelve searches stopped at the relative energy limit again. The other three unresolved positions were repair trials 4, 37 and 51. Their line searches ended abnormally before accepting a step. All 15 retain the free-force failure. We excluded every position that missed the torque tolerance or reached the angular limit. Of the extra passes, 20 came from the first panel and three from the repair panel.

The median norm among these 38 positions fell from 0.001370 to 0.000789 eV/Å. The median drop in loaded potential was 1.58 × 10⁻⁸ eV. The [independent check](../reports/static-relax-replay.json) of energies, slopes and forces found a maximum force component discrepancy of 1.71 × 10⁻¹⁰ eV/Å. Reproduce the [analysis](../scripts/rival/relax_results.py) using `python scripts/rival/relax_results.py --verify` after the steps above.

The seven-installation difference between the self-play designs and their intact controls remains after this change. Further relaxation might resolve other numerical misses. The cases that reached an angle limit with unbalanced torque would require a different mechanical investigation.

## Restart data and verified lineage

The [Gear Balance tables](../cards/gear-balance.md) contain the 128 fixed trials, 38 continuations from Static Load and 11 continuations from the fixed trials. Each restart retains the complete earlier solver history, repeats its original starting geometry and links to its parent's final arrays by SHA-256. To measure the displacement caused by the extra minimization, compare the two `loaded` arrays. For frames with the same parent, training and testing on opposite sides of this link would be leakage.

The example below needs the [installed reader](data.md#install-just-the-reader) with Hub access. It checks the eleven links against the parent arrays' recorded digests. Only the trial and continuation metadata tables are needed for this count. Keep the signs together. A change in the number of signed passes need not imply the same change in complete installations.

```python
from collections import defaultdict
from pathlib import Path
from atompile import tables
from atompile.snapshot import Snapshot

name = "gear-balance"
parts = [("trials", "fixed"), ("continuations", "fixed_relaxed")]
info = tables.obtain(name, tables=parts, limit_mb=8)
db = Snapshot(Path("artifacts/tables") / name, sha256=info["manifest"])

def read(key):
    return [r for batch in db.batches(*key) for r in batch.to_pylist()]

parents = {r["id"]: r for r in read(parts[0])}
extra = {r["parent_id"]: r for r in read(parts[1])}
assert len(parents) == 128 and len(extra) == 11
for i, link in extra.items():
    assert link["parent_edition"] == name and link["parent_split"] == "fixed"
    assert parents[i]["failed"] == ["free_force"]
    assert parents[i]["arrays"] == link["parent_arrays"]

for retry in (False, True):
    pairs = defaultdict(dict)
    for i, row in parents.items():
        value = extra[i] if retry and i in extra else row
        label, = row["designs"]
        assert row["direction"] not in pairs[label]
        pairs[label][row["direction"]] = value["passed"]
    assert len(pairs) == 64 and all(set(v) == {-1, 1} for v in pairs.values())
    for role in ("trained", "original", "rule", "trained_intact"):
        print(retry, role, sum(all(pairs[f"{j:03}/{role}"].values()) for j in range(16)))
```

The first column distinguishes the original result from the sensitivity check. The original counts in this order are 6, 13, 11 and 10. They become 9, 14, 12 and 13 with the extra relaxations. The [full paired results](permanent.md#what-changed-after-more-iterations) include motion and show how many original advantages survive the change.

To replay the complete study from the tables, recover [Static Load](../cards/static-load.md), [Fixed Gears](../cards/fixed-gears.md) and [Gear Balance](../cards/gear-balance.md) under `artifacts/experiments`. Use the published Gear Balance manifest digest as `BALANCE`.

```sh
python scripts/rival/balance_package.py audit --sha256 "$BALANCE" --verify
```

To reproduce the solver runs, start with the [original fixed trials](permanent.md#can-the-fixed-design-hold-torque-with-flexible-teeth). Run `replay` on the second host and return `reports/fixed-relax-replay.json` to the first before verifying. Use a new output directory when building a copy.

```sh
python scripts/rival/relax.py fixed run
python scripts/rival/relax.py fixed replay
python scripts/rival/relax.py fixed verify
python scripts/rival/fixed_balance.py --continued --verify
```
