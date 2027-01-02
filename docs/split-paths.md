# Can two short cuts brace one weak diameter?

Every [Evolving Paths finalist tested](evolving-paths.md#did-the-evolving-wheels-pass-the-force-test) missed both loads across rim points 2 and 6. Four wheels cleared **every other direction**. Can we give those four a stiffer connection across the weak diameter and save more mass?

[Split Paths](../configs/split-paths.json) starts at `grown-019`, `grown-032`, `grown-033` and `grown-040`. Each has the same 8-tooth driver, 16-tooth follower, mass of 121,998.151 Da and eight releases inside the return limits. All ten earlier wheels informed the experiment. The two nearest relatives have very similar spring predictions. Treat the twelve starting conditions here as variations of a single design family.

## Where does the extra bond come from?

Remove **two** separate exposed carbon chains and fill **one** gap. The chains and the gap must have two to ten sites each. They cannot touch one another. Require a valid reverse edit on the new surface. Preserve the hub and the teeth. Rebuild all bonds and hydrogen caps, require connectivity and clearance, and keep the center shift within 0.05 Å in the wheel plane. At least one changed site must remain outside the old menu of 97 paths.

A removable chain of length `n` has two ends with two carbon neighbors each and `n − 2` interior sites with three each. Its internal bonds get counted twice in the degree sum. Removing the chain breaks `2n − 1` distinct carbon bonds. Filling a gap of the same size creates `2n − 1` bonds. When the two removals and one fill use equal total carbon, this leaves the wheel with **one extra carbon bond**. Two fewer hydrogens finish the remaining open valences.

Try three versions. The last two remove one or two additional carbons. The [builder](../src/nanollm/workshop/split_paths.py) checks the final atom and bond counts directly for each geometry.

| Net carbons removed | Follower carbon | Follower hydrogen | Carbon bonds | Pair mass in Da |
| ---: | ---: | ---: | ---: | ---: |
| Original | 6,589 | 3,506 | 11,425 | 121,998.151 |
| 0 | 6,589 | 3,504 | 11,426 | 121,996.135 |
| 1 | 6,588 | 3,504 | 11,424 | 121,984.124 |
| 2 | 6,587 | 3,504 | 11,422 | 121,972.113 |

Our geometry check found 3,220 combinations across the twelve menus. It rejected 1,339 for imbalance and one for a carbon with too few neighbors. The 1,880 remaining proposals all recovered their origin under reversal. No predicted or measured child torque entered this count.

The [registered menus](../reports/split-menus.json) match in both enumeration orders. The reader checks for a change outside the original 97 paths first. One of the imbalanced proposals from 032 also failed that requirement, so the ledger assigns one rejection to that check, 1,338 to imbalance and one to carbon coordination. Both orders accepted exactly the same 1,880 proposals.

| Start | Keep the carbon count | Remove one more | Remove two more |
| --- | ---: | ---: | ---: |
| 019 | 55 | 116 | 151 |
| 032 | 122 | 330 | 237 |
| 033 | 110 | 114 | 211 |
| 040 | 109 | 114 | 211 |
| Total | 396 | 674 | 810 |

A separate reconstruction hashed every deleted-site list from its starting geometry and edits. These 1,880 proposals represent **1,700 distinct carbon layouts**. Keep a proposal in each menu where it belongs, and measure any shared finalist once per traversal. The menu SHA-256 is `7042ec4d6f3fa5732a0ce3f5b4ec59d4769e4968d70c57b99f12629bd87eafeb`.

## Does a nearby measurement help?

Suppose a parent twists by 38 millidegrees and the new wheel has 95% of its spring stiffness on that diameter. Estimate the new twist as `38 / 0.95 = 40` millidegrees. Use the same ratio on the opposite sign, starting with the measured angle for that sign.

**Parent** starts from each evolved wheel’s measured angles and its calculated stiffnesses. **Reference** always starts from [Move 42](trim-exchange.md). This choice matters. On the unchanged wheel 019, Reference predicts a positive margin of 0.01338 millidegrees, while Parent recovers the observed miss of 0.81480. On 032 the error points the other way. Reference predicts a miss of 0.87086 compared with the observed 0.45207. We want to know which calibration gives better choices on their descendants.

## Give the two rules the same pool

1. For each start and budget solve all the valid two-cut proposals. Use a separate minimization for each of the four rim diameters. Order by the smallest distance to the edges of the 20–40 millidegree band across both signs on each diameter. Round this signed margin to 10⁻⁸ millidegrees and break ties by ascending carbon SHA-256. Keep failed solves in the counts. Only resolved estimates can win.
2. Refine the best two proposals from each ranking. The two rules can choose the same parent. In each of ten generations allow ordinary one-chain exchanges that preserve the new composition. Each parent offers children in order of its rule’s estimated margin using [local relaxation](evolving-paths.md#why-relax-the-neighboring-atoms) out to ten bonds.
3. Give each list one turn and repeat until 24 distinct new geometries reach the full spring solve or the lists are exhausted. Start with both rules’ first choices and then their second choices. Parent goes first in odd generations and Reference first in even generations. Skip invalid shapes and any structure already evaluated at that start and mass. Stop a search if no new solve succeeds.
4. The two final rankings use the same complete pool, including the first round. A third nomination, **Initial**, takes the best Parent proposal before refinement. Comparing it with Parent tests the extra search budget. All nominations come from the [same mechanical search](../src/atompile/split_paths.py). This experiment makes no comparison between trained players.

## Decide before testing

The main question is whether any of the twelve Parent nominations passes all eight independent static tests and recoveries. Use the existing nominal 1,070 pN nm load and return criteria. A solver failure, invalid state or failed release counts as a miss. Count both signs on 2–6 together as a separate outcome. Compare the number of signed passes across 96 tests per method. Repeated nominations of a drawing share the same measurements.

If any wheel qualifies, take the lightest and break ties by its worst observed angular margin, then by carbon hash. If none qualifies, take the best diagnostic wheel by pass count, returns, valid loads, worst margin, lower mass and then hash. Use the [Light Drive](light-drive.md) mounting for the separate launch test. A good launch cannot repair a failed static test.

## Rebuild the search

From the checkout use the [ASE environment and native libraries](../AGENTS.md#checks). Keep the math libraries single-threaded. The [runner](../scripts/workshop/split_paths.py) records all eligible initial edits before computing their responses. The repeat reverses the group and solve orders while keeping the search turns fixed. It compares all solved rows, including full failures and predecessor identities.

```sh
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run=scripts/workshop/split_paths.py
python "$run" menus
# Set MENUS to the printed SHA-256
python "$run" confirm --menus "$MENUS"
for phase in measure repeat record verify
do
    python "$run" "$phase" --menus "$MENUS" --root runs/split-paths
done
# Set SEARCH to the first SHA-256 printed by record
python "$run" check --menus "$MENUS" --search "$SEARCH"
```

To read the released files, skip the writing steps and use `check` with the two published digests. To make an independent record, use a separate copy with empty output paths. Keep the Evolving Paths source reports in place.

## What the spring search chose

Both rules picked the **same drawing in every one of the twelve menus**. Their signed test scores must therefore tie. We can still compare their angle errors on the same loads and ask whether the ten rounds of refinement helped over Initial.

The two Spark traversals agreed on [all 4,760 visits](../reports/split-search.json.gz). All solved, representing **3,864 distinct carbon layouts**. An independent reconstruction applied every edit to its predecessor, hashed the deleted sites, recomputed both sets of angles, and recovered all 36 tickets. The [search report](../reports/split-search.json) resolves those tickets to 17 different wheels. Eight appear in the final choices, ten in Initial and one in both. Five keep the carbon count, six lose one and six lose two.

Each cell shows the estimated worst margin in **millidegrees**. Positive values mean all eight estimates fit inside the band. Compare the first two columns of numbers to see the effect of refinement. Compare the last two to see the effect of calibration on the same geometry.

| Start | Extra carbons removed | Initial with Parent | Final with Parent | Final with Reference |
| --- | ---: | ---: | ---: | ---: |
| 019 | 0 | −0.971 | −0.882 | −0.053 |
| 019 | 1 | −0.626 | −0.626 | +0.198 |
| 019 | 2 | −0.975 | −0.974 | −0.142 |
| 032 | 0 | −0.265 | +0.660 | +0.253 |
| 032 | 1 | −0.329 | +0.850 | +0.445 |
| 032 | 2 | −0.177 | +0.807 | +0.401 |
| 033 | 0 | +0.019 | +0.197 | −0.053 |
| 033 | 1 | −0.361 | −0.042 | −0.293 |
| 033 | 2 | −0.576 | −0.030 | −0.281 |
| 040 | 0 | −0.000068 | +0.178 | −0.053 |
| 040 | 1 | −0.151 | −0.061 | −0.293 |
| 040 | 2 | −0.595 | −0.050 | −0.281 |

All three descendants of 032 crossed into the predicted band under **both** calibrations. By contrast, 019, 033 and 040 all converged on `split-150f3f478412` at the original carbon count. Depending on which parent we used for calibration, its predicted peak ranged from 39.803 to 40.882 millidegrees. The same drawing can therefore receive opposite forecasts. The force trial measures that wheel once per traversal and preserves each forecast for comparison.

## Recheck the signed loads

The [force runner](../scripts/workshop/split_loads.py) rebuilds the nominated wheels from the source drawings. It checks mass, all exterior sites, the original torque fixture, geometry hashes, center shifts, spring stiffnesses and composition. On an earlier control it reproduced the 80 reference estimates for ten Evolving Paths wheels exactly.

Use the same [LAMMPS build](bevel-flex.md#reproduce-the-comparison) and potential as the earlier trials. Set `LIBRARY` to the checked shared library, `LOADS` to a new work folder and `SEARCH` to the recorded search digest.

```sh
forces=scripts/workshop/split_loads.py
for phase in inputs measure repeat record verify check
do
    python "$forces" "$phase" --search "$SEARCH" --workers 4 \
        --library "$LIBRARY" --root "$LOADS"
done
```

Run `check` alone to replay the published measurements. The [grader](../src/atompile/split_loads.py) tracks every ticket and every distinct structure. As a calibration diagnostic it compares absolute angular errors on the same valid loaded states. That calculation counts repeated nominations, includes a valid load even when the gear fails to return, and omits invalid angles. The performance scores continue to count all attempts.

## Which wheel bent and recovered in every direction?

**One of 17 wheels passed all eight tests.** The pair with `split-e5fe5d9e31f1` weighs 121,984.124 Da. Its follower has one fewer carbon and two fewer hydrogens than `grown-032`. This saves 14.027 Da while bringing the worst twist down from 40.452 to 39.748 millidegrees. The upper limit is 40. Both wheels returned after every release.

These are the [measured twists](../reports/split-paths.json) of the winning wheel in millidegrees, with positive values following the applied load. The nominal torque was 1,070 pN nm. The magnitudes about the axle ranged from 1,038.48 to 1,080.40 pN nm.

| Rim points | Positive load | Negative load |
| --- | ---: | ---: |
| 0 and 4 | 36.439 | 36.422 |
| 1 and 5 | 36.795 | 36.778 |
| 2 and 6 | 39.748 | 39.710 |
| 3 and 7 | 38.819 | 38.134 |

The other two finalists descended from 032 each passed seven directions. With the original carbon count, `split-2a89b829f5c1` passed both signs at 2–6 but failed to return at 3–7 under positive torque. With two fewer carbons, `split-362d5adb0920` recovered every time but missed the positive 2–6 limit by **0.0144 millidegrees**. It weighs another 12.011 Da less. That near miss makes the exact load and angle limits important.

| Rule | Distinct wheels | Signed passes out of 96 | Both signs on 2–6 out of 12 | All eight out of 12 |
| --- | ---: | ---: | ---: | ---: |
| Initial | 10 | 69 | 0 | 0 |
| Parent | 8 | 71 | 2 | 1 |
| Reference | 8 | 71 | 2 | 1 |

Refinement gained signed passes in four searches, lost some in four and tied in four. It found the only complete success. Both final rules chose the same drawings. The mean absolute error across the 287 valid ticket angles was 1.307 millidegrees for Parent and 1.270 for Reference. These predictions share both wheels and measurements.

The [raw trials](../reports/split-paths.json.gz) agree across two traversals on the Spark, including the 17 unloaded states, 136 loads and 136 releases. A separate calculation used the carbon indices, residual forces, shaft angles, atom displacements and energy changes. It recovered the same 101 passes, 30 excessive twists, four failed returns and one unresolved load. None of the other outcomes can override a failed direction.

## Does the split wheel still turn under feedback?

The [motion trial](../configs/split-drive.json) takes the single wheel selected by the signed tests above. It follows **every distinct starting wheel** whose search nominated that drawing. Compare it with those parents and with `grown-032`, the [Light Drive nominee](light-drive.md) with the smallest overshoot among the four. Reuse the Light Drive launches for `grown-032` even if it is also a parent. Keep the earlier five-panel comparison unchanged. We specified this extension during the Split Paths search, with the earlier static results and the Light Drive selections visible.

- Start from rest at all sixteen openings in both directions. Use an 80.5 Å shaft spacing and a −5.75 Å axial offset. Keep the chosen 535 pN nm motor, 1,070 pN nm brake and feedback every 2 ps during the first 84 ps. Test three consecutive 672 ps intervals without resetting either gear. Limit supply to 80 eV per interval.
- Compare 5 fs and 1.25 fs integrations from the same seated position. Repeat the measurements in reverse order. A missed interval on either grid scores zero for the whole start. For each successful start, use the smaller of the two average brake work values. Average over 32 starts and divide by the moving mass of **that drawing**.
- Require all eight static passes and all 32 starts for a joint success. Report work and torque changes even for a diagnostic wheel. These are separate flexible static and rigid driving tests. They leave fatigue and deformation in motion unmeasured.

The [runner](../scripts/workshop/split_drive.py) reconstructs the search, repeats the force grading and checks every launch in the reused control. The [scorer](../src/atompile/split_drive.py) checks every nomination and the mass change. Use the environment above, the original contact build and a fresh work folder. Set `FORCES` to the digest of `reports/split-paths.json` and `REFERENCE` to the digest of `reports/light-drive-evolved.json`.

```sh
drive=scripts/workshop/split_drive.py
python scripts/workshop/light_drive.py control --root runs/split-drive --workers 2
for phase in inputs measure repeat record verify
do
    python "$drive" "$phase" --source "$FORCES" --reference "$REFERENCE" \
        --root runs/split-drive --workers 2 || exit 1
done
python "$drive" check --source "$FORCES" --reference "$REFERENCE" --sha256 "$DRIVE"
```

For an independent run, keep the two new output paths empty and set `DRIVE` to the digest printed by `record` before the final command. For a published result, run just `check` with the digest of `reports/split-drive.json`.

### The repaired start

[![The 16-tooth carbon wheel with uneven openings. White circles mark removed carbons and blue circles mark restored ones.](../examples/assembly/split-e5fe5d9e31f1.png)](../site/README.md#two-cuts-one-bridge)

*The final wheel after seven edits to 032. The markers show all 41 changed sites. The mass shown includes the driver. The [offline view](../site/README.md#two-cuts-one-bridge) can rotate the wheel or isolate either cut.*

**All 32 starts passed on both grids.** The [selected split wheel](../reports/split-drive.json) also passed all eight static tests at 1,070 pN nm. Its only parent, 032, passed six static directions and 31 starts. The split pair is 14.027 Da lighter. The two tests observe different things. A flexible wheel was loaded and released at rest. A rigid wheel with the new moment of inertia then drove the brake.

| Measurement | Parent 032 | Split wheel |
| --- | ---: | ---: |
| Positions passing in both directions | 15 of 16 | **16 of 16** |
| Brake work in eV per interval, misses worth zero | 36.9916 | 38.2010 |
| Brake work in eV per kDa per interval | 0.30321 | **0.31316** |
| Mean delivered torque in pN nm, misses worth zero | 952.86 | 984.05 |
| Mean delivered torque on successful starts in pN nm | 983.60 | 984.05 |

Try **position 1, forward**. At the end of interval three the test asks for a mean speed over its second half of at least 90% of target. The parent reached 89.9185% at 5 fs and 89.9190% at 1.25 fs. The split wheel reached 92.6186% and 92.6179%. Its narrowest pass occurred in the reverse direction at position 2 during interval two, at 90.3682% on the finer grid.

**How much changed on starts that already worked?** The score per unit mass rose 3.28%. The newly credited start contributed 38.3403 eV per interval, **99.07%** of the increase in summed work after assigning zero to misses. Taking the lower work value across the two grids for each common pass, the split wheel delivered more on 19 and less on 12. Its mean gain there was just 0.01161 eV. The average difference even changed sign between grids, from −0.00120 to +0.02492 eV. A large part of this result depends on the speed cutoff and on keeping this mounting.

Each traversal took 64,512,000 integration steps on the Spark. The [raw trajectories](../reports/split-drive.json.gz) agreed in reversed order. We also counted all 384 intervals, including both time steps and the earlier [parent trials](../reports/light-drive-evolved.json.gz), directly from the stored values. This comparison reuses the parent and the geometry search uses an observed weak spot. We have no estimate of the success rate on fresh shapes.

The [shaft spacing experiment](split-mount.md) asks whether this advantage survives at two nearby spacings. A separate control starts with full torque. [Replay either wheel from the atom and start tables](split-mount.md#replay-a-drive-at-three-spacings). The nominal launches are shared between the two studies.

## What if the load changes by five?

Chain 2 alone [comes within 0.021065 millidegrees of the upper limit](all-cuts.md#which-cuts-worked). That small margin makes a useful test. Raise or lower the torque by **5 pN nm**, less than half a percent of the original load. How many of those eight passes survive?

The [neighboring load plan](../configs/split-window.json) also takes all three final choices from 032. This was the only start where both spring calibrations predicted a positive margin for the winning design at each mass. We fixed the experiment with the other studies and the spring estimates visible, during the new force simulations and before reading their outcomes.

| Drawing | Mass in Da | Why include it? |
| --- | ---: | --- |
| `one-02` | 122,196.375 | Only balanced cut passing the original eight tests |
| `grown-032` | 121,998.151 | Common parent, six passes |
| `split-2a89b829f5c1` | 121,996.135 | Kept the carbon count |
| `split-e5fe5d9e31f1` | 121,984.124 | Removed one more carbon |
| `split-362d5adb0920` | 121,972.113 | Removed two more carbons |

Our question is whether any of the three split wheels meets the mass limit of 122,000 Da and **passes all 24 attempts**. Report the lightest if several qualify. Also show changes for the controls. Give no credit for an invalid load or failed release. Keep each level separate even if a wheel qualifies at a higher load and misses a lower one.

At **1,065 and 1,075 pN nm**, twist the rim on each diameter in both directions and release after each test. Recompute the unloaded state at each level. Require the same state, forces and measurements at zero as in the original direct test. This adds 80 signed attempts, repeated in reverse order. Regrade the 40 center attempts from their saved state digests and measurements at **1,070 pN nm**. Use a single load step each time. [Torque Bids](tested-torque.md) uses an intermediate load on a different set of wheels. This comparison asks about static loads and gives no credit for motion.

Use the [force setup above](#recheck-the-signed-loads), a fresh directory `WINDOW` and the [same solver](../scripts/workshop/service_loads.py). You can run both neighbors with only the spring choices available. Set `FORCES` to the SHA-256 of the completed Split Paths force report for the last three commands.

```sh
study=scripts/workshop/split_window.py
for phase in inputs measure repeat
do
    python "$study" "$phase" --workers 2 --root "$WINDOW" --library "$LIBRARY" || exit 1
done
for phase in record verify check
do
    python "$study" "$phase" --root "$WINDOW" --nominal "$FORCES" || exit 1
done
```

Use `check` alone with the published reports. [The runner](../scripts/workshop/split_window.py) rebuilds all five structures and verifies each historical record before [comparing the levels](../src/atompile/split_window.py).

### Which wheels kept their margin?

**Only `split-e5fe5d9e31f1` passed all 24 signed tests.** It held the peak twist on the weak diameter to 39.9338 millidegrees at 1,075 pN nm. That leaves **0.0662 millidegrees** of headroom. These are three sampled loads on a specific fixture. We have no continuous guarantee between them or above them.

Each cell gives passes out of eight, then the largest measured twist in millidegrees. The last column totals passes across the [three levels](../reports/split-window.json).

| Drawing | 1,065 pN nm | 1,070 pN nm | 1,075 pN nm | Total |
| --- | ---: | ---: | ---: | ---: |
| Chain 2 | 8 / 39.792 | 8 / 39.979 | 6 / 40.166 | 22 |
| `grown-032` | 6 / 40.263 | 6 / 40.452 | 6 / 40.641 | 18 |
| `split-2a89b829f5c1` | 7 / 55.012 | 7 / 55.189 | 7 / 55.366 | 21 |
| `split-e5fe5d9e31f1` | 8 / 39.562 | 8 / 39.748 | 8 / 39.934 | **24** |
| `split-362d5adb0920` | 8 / 39.827 | 7 / 40.014 | 6 / 40.201 | 21 |

The lightest drawing, `split-362d5adb0920`, cleared both signs at 2–6 at the lower load, lost the positive sign in the middle and lost both at the higher load. Chain 2 lost both signs at the upper load. Its mass also exceeds the 122,000 Da budget. The wheel with the original carbon count, `split-2a89b829f5c1`, missed the same positive 3–7 test each time.

The [two new levels](../reports/split-window.json.gz) agreed across two traversals on the Spark. They add ten zero states, 80 loads and 80 releases. A separate count from the residual forces, shifts and release records reproduced the added scores. The middle column reuses the 40 original attempts.

[Inspect a wheel in the offline gallery](../site/README.md#two-cuts-one-bridge). Choose a starting drawing and mass budget. Select a force score to follow the proposed edits and download the exact atoms.

## Rebuild a split wheel

[Split Gears on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-gears) contains all 4,760 visits, the 3,864-wheel index, the static records and the matched drive trajectories. The checked manifest SHA-256 is [`f9168488e10823744fbd315408c32d235d5d3b454010bb0366a089c8d26c1b32`](https://huggingface.co/datasets/nicktitterton/atompile/blob/de259bacd1f835564d34468227b41cee6852f827/manifest.json). The complete archive contains outcomes. Use the geometry tables below to study how the supports evolved.

A **visit** identifies one proposal in a particular search. A physical wheel can have several visits, sometimes with different parents. For example, in the equal-carbon search, 019, 033 and 040 all proposed the same finalist. The [reader](../src/atompile/split_gears.py) lets you trace each route separately. A visit uses the SHA-256 of the deleted carbon sites. Use the follower fingerprint to verify the finished wheel, including all its hydrogens.

Read the geometry tables with NumPy and PyArrow. Use the project environment in a source checkout.

```sh
export PYTHONPATH=src
python scripts/download_tables.py split-gears --limit-mb 16 \
  --table rotors geometry --table cuts geometry --table paths geometry \
  --table parents geometry --table edits geometry --table wheels geometry
```

```python
from atompile import split_gears as gears

db = gears.evidence("artifacts/tables/split-gears")
lab = gears.library(db)
row = next(v for v in gears.joined.rows(db, "wheels", "geometry")
           if v["carbon_sha256"].startswith("150f3f478412"))
key = row["carbon_sha256"]
for start in ("grown-019", "grown-033", "grown-040"):
    path = lab.trace(start, 0, key)
    print(start, len(path), path[0]["remove"], path[0]["fill"])
    driver, wheel = lab.build(start, 0, key)
    assert wheel.signature() == row["follower_sha256"]
    print(len(wheel.numbers), len(wheel.bonds), wheel.xyz[0])
```

The first five tables suffice to reconstruct a wheel by name, for example `lab.named("split-362d5adb0920")`. Each part has its own local coordinates in angstroms and zero-based bond indices. The `remove` column is a list of paths. `fill` is a single path. All edit indices refer to the uncut mask 963 follower.

**Check just the geometry.** The [packaging script](../scripts/workshop/pack_split_gears.py) has a geometry mode. Run `python scripts/workshop/pack_split_gears.py geometry --verify` with the original source geometry. The [geometry check](../reports/split-gears-geometry.json) rebuilt every visit and compared each distinct wheel with the original builder in two orders on the Spark. All 38,994,972 follower atoms and 57,680,760 bonds matched, including the cap positions and bond order. There were 975 unique wheels at the original carbon count, 1,398 with one less carbon and 1,491 with two fewer.

### Replay from tables

A separate check recovered all 64 starting poses and motion records of 032. We reintegrated the reverse start at opening zero with a 1.25 fs step using the rebuilt coordinates. The release and trajectory matched exactly. This was a repeat on the same Spark.

The [replay code](../src/atompile/split_replay.py) recovers the search ordering, signed force grades and paired launch credits without recomputing the physics. A complete study also contains the drive controller settings and observations. Keep repeated drawings, all load signs and related trajectories together in any evaluation.

```sh
python scripts/download_experiments.py split-gears
```

```python
from atompile import split_gears as gears

db = gears.evidence()
print(gears.replay(db))
pairs = gears.driven(db)
start = next(gears.joined.rows(db, "starts", "confirmation"))
record = next(gears.joined.rows(db, "trials", "confirmation"))
pose = pairs.release(start, record)
print(start["drawing"], start["position"], start["direction"], pose is not None)
```

With the native [drive kernel](../AGENTS.md#checks) installed, `nanollm.workshop.light_archive.simulate(pairs, start)` runs the physical trajectory from that start. A single trial tests one timestep and one direction. Use `matched` for the two-grid score.

[Explore the signed starts offline](../site/README.md#inspect-a-shaft-tolerance). Choose a position on the Split Paths start map, compare the interval readings at each spacing or download the measurements as CSV.

[Second Split](second-split.md) takes the only eight-pass wheel below 121,900 Da in three different ways. Can the same descendant preserve its static response and keep all 32 starts?

In the [second split](second-split.md#what-stopped-the-lighter-gears), all 13 lighter finalists bent beyond 40 millidegrees across contacts 2 and 6 in both directions. The original wheel remains the lightest complete pass in this family.

The [closest lighter wheel on the same motor](second-split.md#did-it-keep-the-32-starts) kept all 32 starts. It saved 122.126 Da at a cost of 0.04077 eV per interval. At position 1 going forward, its third interval ended closer to the 90% speed floor than the parent’s.
