# One transmission for two drives

An S8–H16 transmission [selected at fixed speed](permanent.md#which-machine-worked-on-new-installations) passed all four starts on 149 of 192 installations. With [steady torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down) it passed on just ten. Can we change the teeth so the **same machine** works in both settings?

The [plan](../configs/two-drives.json) starts from the twelve final GPT-OSS-120B designs from each of two self-play runs. One run used [a prescribed speed](../reports/repair-league.json), the other [a steady torque](../reports/motor-online.json). The additional optimization here is a mechanical search. It uses the original GPT-OSS proposals without updating the model. A [separate selector](drive-selector.md) later learns to choose from complete machines, including the new cuts.

## Run one transmission on CPU

[Open the replay](../examples/assembly/drives.html) from a local checkout. It compares the two drives on **the same 15,792 atoms and 23,880 bonds**. The machine is the fixed-speed self-play winner from [Fixed Gears](permanent.md#which-machine-worked-on-new-installations) on the first [Fixed Torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down) installation. Its intact driver turns a follower with mask 963. This example predates the new search.

Choose **Reverse from rest** and then **Closest atoms**. Even though the steady motor reaches 92.0% of the target speed in the second half, it misses two limits. The closest pair reaches 0.6763 contact diameters, below the required 0.68. The reaction reaches 8.039 nN, above the allowed 8 nN. Each panel shows its own closest approach. Return to **Both gears** to compare at a common elapsed time.

| Start | Prescribed speed | Steady torque | Late output speed under torque, % of target |
| --- | --- | --- | ---: |
| Forward at speed | Pass | Too slow in the second half | 87.7 |
| Reverse at speed | Pass | Slow, excessive force and insufficient clearance | 88.1 |
| Forward from rest | Pass | Pass | 90.03 |
| Reverse from rest | Pass | Excessive force and insufficient clearance | 92.0 |

Forward from rest just clears the 90% lower limit. These eight starts give a combined score of 0.3125. The sample illustrates how the failure changes with the drive. Use the complete panels to compare designs.

### Change the teeth or mounting

With a C11 compiler and the [base package](../README.md#run-the-gears-on-your-cpu), use a new output directory for each run. No model download or training dependencies are needed. The command runs one start at a time unless you pass `--workers 2` through `--workers 4`.

```sh
nanollm drives artifacts/my-drives
nanollm cuts S8 --all-rows
nanollm cuts H16 --all-rows --report artifacts/h16-rows.json
nanollm drives artifacts/changed --request artifacts/my-drives/request.json \
    --rows 64 963 --span 82.1 --axial 1 --clock 8
```

The first command recreates the example. The last keeps the installation, changes the driver and chooses a mounting. On the Spark this reduced the size to 15,736 atoms. The counts stayed at four and one, but now the successful steady-torque start was **reverse at speed**. Comparing totals alone hides that change.

Use row masks in driver, follower order. Specify shaft spacing and axial displacement in Å and follower registration in whole teeth. You can also give `--request` a [repair brief](repairs.md#make-two-edits-on-a-cpu). To edit the physical installation in a saved two-drive request, remove `normalized` first. Leave it in place for exact repeat inputs. Use `--panel refine` to halve the maximum timestep to 2.5 fs or `--panel endurance` to run 48 nominal pitches at up to 5 fs.

- Open `drives.html` offline. Playback interpolates sampled angles. The two rotors are rigid.
- Read `result.json` for the full assessments, step counts, closest sites and file checksums. Each seated run has a NumPy archive with `steps` and `motion`. The report names the columns. The samples include the true minimum clearance, maximum reaction and largest absolute phase error from the integration.
- Read `rotors.npz` for atomic numbers, local coordinates in Å, bonds and the number of driver sites. The starting teeth are already selected. Rotate each rotor about z by its saved angle. Translate the follower by the installed shaft spacing along x and the installed axial offset along z. Indices start at zero.

The Spark ran the example from an isolated wheel without Torch. Against the original measurements for `test.0000` in [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) and [Fixed Torque](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-torque), step counts, all pass decisions and all failure reasons agreed. The largest absolute difference in brake work was 1.24 × 10⁻⁹ eV under prescribed speed and 2.49 × 10⁻⁴ eV under steady torque. Fresh integration on another build can change a trajectory. The archived measurements remain the reference for scoring.

### Open one frame in a molecular viewer

After `nanollm drives`, use `pose` on the **directory** with the saved arrays. It needs the base package and the original recording. It works without a compiler or a model. For example, inspect the two limits that the steady motor missed in reverse from rest.

```sh
nanollm pose artifacts/my-drives artifacts/closest --drive torque --case cold_reverse --at closest
nanollm pose artifacts/my-drives artifacts/peak --drive torque --case cold_reverse --at largest
```

On a repeat of this example on the Spark, the largest force occurred **before** the closest approach. The following are the nearest atoms at each instant, using the one-based IDs in `pair.mol`. The force is the total support reaction across the contact. It cannot be attributed to the two listed atoms alone.

| Event | Time, ps | MOL atoms | Distance, Å | Distance / contact diameter | Reaction, nN |
| --- | ---: | --- | ---: | ---: | ---: |
| Largest reaction | 97.019 | 2236 and 15710 | 1.81539 | 0.68876 | 8.0395 |
| Closest approach | 293.888 | 2740 and 15790 | 1.78259 | 0.67631 | 6.9833 |

`closest` minimizes the distance divided by the contact diameter for those elements. `phase` selects the largest absolute tracking error in teeth. Use `initial` and `final` for the first and last measured steps, including early stops. To choose an exact stored step instead, replace `--at closest` with `--step 0` or another integer from the `steps` array. Missing steps are rejected. A start that never seated has no poses to export. The default is the closest approach for `torque` and `cold_reverse`.

- Open `pair.mol` in a viewer that reads V3000 records. The single-bond code records connectivity. Keep the supplied hydrogens and turn off automatic addition of hydrogens. The original S8 has 864 carbon sites with three neighbors. The driver comes first. The two rotors make contact without sharing any bonds. `pair.xyz` contains the same atoms in Å. A viewer that guesses bonds from distances alone may draw an extra bond between rotors.
- Use `geometry.npz` for full-precision coordinates, zero-based bonds and the cut history. `source_index` points into each original rotor. A new cap has index −1. Each row of `driver_caps` or `follower_caps` names the retained and deleted carbon in original order. `positions_angstrom` gives the installed positions, while `body_angstrom` contains the two local frames.
- Read `pose.json` for the stored measurements, pass decision, failure reasons and file hashes. The nearest pair has both combined zero-based indices and one-based MOL numbers. `request.json` repeats the original input for `nanollm drives`. Keep Tom Moore's included license with the parts.

The exporter checks both CAD rotors against the saved machine, uses the full-precision angles and recomputes the closest pair. These are rigid simulated poses. Relaxing the atoms or changing the interaction model could change the contact.

## How much can the teeth change?

An [earlier search](motion.md#the-complete-surface-row-library) used all combinations on the S8–S16 pair. Here the follower is H16. We use the same mask convention and compare changes with the 44 choices the repair model could make on each rotor.

The [cutting program](../src/nanollm/gears/carve.py) identifies ten rows of carbon sites on each tooth. Each instruction removes the selected rows on every tooth, along with their attached hydrogens. It adds one hydrogen on the retained side of each broken carbon bond. Two row sets can remove the same atoms where the paths overlap.

| For each of S8 and H16 | Count |
| --- | ---: |
| Subsets of ten rows | 1,024 |
| Rejected due to carbon coordination | 687 |
| Equivalent to an earlier cut | 150 |
| Distinct admissible shapes, including intact | **187** |
| Already available to the model | 44 |
| Additional shapes | **143** |

Across all 34,969 pairs the [greatest possible mass saving](shape-budget.md) is 6.83% relative to the two intact gears. This bound uses only atom counts, before any tests under load.

All candidates have to pass the same checks on connectivity, bond counts, cap clearance and lateral balance. Passing these checks does not establish that a structure can be made or remains stable when the atoms can move.

**Mask numbers differ from model cut IDs.** Bit zero denotes the first row, `flank-`, and bit nine the last, `lower+`. Use the smallest mask for each set of removed atoms. For instance, model cut 059 removes both flanks and both upper and lower rows. Its mask is 963, the sum of 1, 2, 64, 128, 256 and 512. The intact rotor has mask zero.

## What counts as a win?

One installation fixes a starting tooth, shaft errors, target period, brake load magnitude and contact diameter error. **All eight starts have to pass.** Each drive runs forward and in reverse, once from rest and once from motion. We retain the existing checks for [fixed speed](permanent.md#select-the-machines) and [steady torque](fixed-torque.md#hold-the-torque-and-let-the-shafts-move). The speed controller ramps up from rest. The torque drive applies constant torque from the outset. A machine cannot change its teeth or its mounting between starts.

For search and selection, average the fraction of complete installations with the fraction of individual starts that pass. A machine with seven good starts out of eight earns 0.4375 on that installation. Passing the last start takes it to 1. Break ties by averaging the product of the two work credits for each matching direction and start. A failure gets zero. The fixed-speed credit measures the fraction of supply delivered to the brake. The steady-torque credit measures brake work relative to the commanded speed and duration, capped at one. If still tied, keep the earlier design.

## Three searches with equal budgets

Choose two parents from each run using 12 common installations at a maximum timestep of 20 fs. Keep 16 nominal pitches throughout search and selection. For each parent and proposed mounting, compare three ways of changing the teeth.

| Search | What can change on the selected rotor? |
| --- | --- |
| New | Try each of the 143 additional shapes once on the driver and once on the follower. Keep the other rotor as proposed by GPT-OSS. |
| Catalog | Use shuffled cycles of the 44 original shapes, including intact. Keep the other rotor. |
| Mount | Keep both original shapes and try only the proposed mounting. |

For each of the 286 matched proposals, cycle through the same four parents and use the same shaft displacement and tooth register across searches. Score all proposals on four new installations. Retest the best 24 per search on twelve further installations. Keep eight from each group.

Each survivor gets four rounds of adjustments to its mounting. Each round tests five changes against the current mounting on eight new installations. The first round can move the axes by up to twice the installation tolerances. Halve that range each round. Carry only the winning machine into the next round.

That gives **23,744 requested starts per search**, excluding the shared parent selection. Identical machines within a stage share their measurements. All designs see the same installations within each stage. Recompute scores from scratch when changing stages.

## Did cutting the teeth usually help?

**Keeping the parent's teeth worked best on the first four training installations.** In 286 paired proposals, trying a new shape improved the joint score nine times, tied once and made it worse 276 times. Eight of the nine gains came from changing the larger rotor. The table compares scores before any work tie break.

| Rotor allowed to change | Comparison | Better | Equal | Worse |
| --- | --- | ---: | ---: | ---: |
| S8 | New vs Mount | 1 | 0 | 142 |
| H16 | New vs Mount | 8 | 1 | 134 |
| S8 | Catalog vs Mount | 13 | 9 | 121 |
| H16 | Catalog vs Mount | 3 | 3 | 137 |
| S8 | New vs Catalog | 31 | 8 | 104 |
| H16 | New vs Catalog | 71 | 26 | 46 |

All four parents already used H16 mask 963. Three used the intact S8 and one had mask 64. These parents survived the earlier self-play runs and the two-drive parent selection. A random cut from the original menu also usually performed worse than keeping the parent's shape. **The mean quality of a menu and the quality of its best surviving design are different questions.**

| Group | Mean joint score | All eight, of 1,144 machine and installation pairs | Prescribed-speed passes / 4,576 | Torque passes / 4,576 |
| --- | ---: | ---: | ---: | ---: |
| Keep both shapes (Mount) | 0.3511 | 27 | 3,875 | 2,336 |
| Original choices (Catalog) | 0.1270 | 4 | 1,639 | 654 |
| Additional shapes (New) | 0.0964 | 3 | 1,231 | 510 |

At prescribed speed 871 New starts ended in a collision compared with 14 for Mount. Under steady torque only one New start ended in a collision, but 3,687 missed the late speed check and 3,394 exceeded the shaft force limit. The corresponding numbers for Mount were 1,262 and 1,532. Failures can overlap.

Each search used 286 proposed mountings crossed with just **four distinct sets of installation errors**. The numbers count every proposal, including shared measurements. Across the 858 proposals, the 853 distinct machines required 27,296 integrations and 950,004,441 timesteps. The 24 highest-ranked designs per search proceed to new errors. These counts describe training at 20 fs.

### Reconstruct the matched comparison

Run the following with a `Snapshot` of the Two Drives data. The code needs only the `train` part of `members` and `panels`. It joins the three proposals by their slot and verifies which parts of each machine stayed the same.

```python
from collections import Counter, defaultdict
from statistics import mean
from atompile.snapshot import Snapshot

def screen(db):
    def rows(table):
        for batch in db.batches(table,"train"):
            for r in batch.to_pylist():
                if r["stage"] == "screen":
                    yield r
    points = defaultdict(list)
    builds = {}
    for row in rows("panels"):
        j = row["candidate"]
        assert builds.setdefault(j, row["build"]) == row["build"]
        points[j].append(row)
    assert len(points) == 853 and all(len(v) == 4 for v in points.values())
    grades = {j: mean(r["score"] for r in items) for j, items in points.items()}
    index = {(r["arm"], r["slot"]):r["candidate"] for r in rows("members")}
    assert len(index) == 3 * 286
    for side, slots in (("S8", range(143)), ("H16", range(143, 286))):
        for left, right in (("new", "mount"), ("catalog", "mount"), ("new", "catalog")):
            outcomes = Counter()
            for i in slots:
                a, b = index[left, i], index[right, i]
                fixed = "h16_mask" if side == "S8" else "s8_mask"
                assert all(builds[a][k] == builds[b][k] for k in (fixed,"span","axial","clock"))
                d = grades[a] - grades[b]
                outcomes["better" if d>0 else "worse" if d<0 else "same"] += 1
            print(side, left, right, dict(outcomes))
    return index, points, builds, grades

db = Snapshot("artifacts/experiments/two-drives")
index, points, builds, grades = screen(db)
```

## How did the top 24 hold up?

Each group kept its 24 highest-ranked designs and tried them on the same twelve new installations. The first two columns compare the **same 24 designs** on four screening installations and twelve new ones. The last three columns count successes on the twelve. These are still training data.

| Group | Screening mean | New mean | All eight / 288 | Prescribed speed / 1,152 | Steady torque / 1,152 |
| --- | ---: | ---: | ---: | ---: | ---: |
| New | 0.33789 | 0.22548 | 5 | 705 | 294 |
| Catalog | 0.41341 | 0.30946 | 14 | 867 | 447 |
| Mount | 0.53255 | 0.29753 | 9 | 865 | 434 |

**The leader changed in every group.** Using the work tie break, the new leaders had ranked 3rd, 23rd and 6th respectively on the original screen. The drops in score reflect both screening on favorable outcomes and changes in the installations. The 72 entries represented 71 distinct machines. The 6,816 integrations used 232,318,907 timesteps.

Five of the eight New designs that advanced changed the follower and three changed the driver. All eight advancing Catalog designs changed the driver. The different groups now contain different sets of mountings. Only the [original screening](#did-cutting-the-teeth-usually-help) compared every new cut with the same shaft positions and unmodified teeth.

## Did moving the shafts help?

All 24 survivors kept both tooth shapes for the four adjustment rounds. In each round a survivor faced five changes to the mounting on the same eight installations. Across the 96 decisions, 72 changed to a mounting with a higher score and two more changed on the work tie break. The other 22 kept the incumbent.

| Search | Changed / 32 | Higher score / 32 | Mean score before → after | All eight / 256 | Speed / 1,024 | Torque / 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New | 26 | 25 | 0.3210 → 0.3708 | 18 → 33 | 758 → 788 | 413 → 467 |
| Catalog | 22 | 21 | 0.3523 → 0.3948 | 18 → 35 | 848 → 857 | 451 → 480 |
| Mount | 26 | 26 | 0.3408 → 0.4070 | 16 → 41 | 816 → 842 | 452 → 497 |

Each pair compares the incoming mounting with the one chosen **on that round's installations**. Selection favors the highest observed scores. The 256 cases per search use only 32 distinct installations and follow the same eight survivors. They cannot tell us how much of the increase will carry over. For example, in the first adjustment round Catalog improved its complete count from two to five even as its speed passes fell from 226 to 222.

The four adjustments used 36,864 launches and 1,231,784,735 timesteps. Together with the shared parent trials, screening and confirmation, this gives **73,280 training launches and 2,492,705,639 timesteps**. The [selector](drive-selector.md#which-measurements-train-the-model) uses a subset of these measurements.

## Selection and the final test

Select the best machine per search on **32 new installations at 10 fs**. Also select from the original 24 language model proposals, the 24 machines from two [known-cut](../reports/designer-known.json) [searches](../reports/motor-known.json), and the six [openings](../configs/rivals.json). Publish all choices before the test. Keep the original GPT-OSS parent of the New winner and the two intermediate designs made by changing just its teeth or just its mounting.

The **primary comparison** is the change in the fraction of installations passing all eight starts for New minus Catalog on 192 new installations at 5 fs. Resample whole installations together in 8,192 paired draws and show the middle 90%. This compares two full searches from one set of parents. Their survivors can have different mountings. Restoring the original teeth at the same mounting tests how much the specific tooth change contributed.

Report brake work and supplied energy separately on starts where both machines pass. A higher delivered fraction can accompany a reduction in delivered work. Repeat the first 24 installations at 2.5 fs and the first 32 at three times the duration. These repeats reuse the same errors. This is one search seed, one gear family and a rigid contact model. The intervals describe variation across installations.

## Which machines survived validation?

The Spark ran the 78 distinct machines on the same 32 installations at a maximum step of 10 fs. The [selection report](../reports/two-drives-selection.json) gives every candidate and both ranking values. Its SHA-256 is `028ec11aec7de70ff3a1675f816836808b6b4918cf31b9bce3aa9f8247cbfe8a`. Use this as `CHOICES` in the replay commands.

Every winner used **H16 mask 963**. Two had a cut on the S8 driver. New removed rows `upper-`, `lower-` and `lower+`. Catalog removed `upper+`. Clock gives follower registration before applying the starting tooth.

| Role | S8 mask | Spacing, Å | Axial, Å | Clock | Speed / 128 | Torque / 128 | All eight / 32 | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New | 832 | 82.208954 | −0.353894 | 0 | 101 | 44 | 1 | 0.29883 |
| Catalog | 128 | 81.122067 | −5.637950 | 0 | 113 | 41 | 0 | 0.30078 |
| Mount | 0 | 81.035116 | −5.597457 | 0 | 107 | 44 | 1 | 0.31055 |
| Model | 0 | 81.500000 | −5.750000 | 5 | 109 | 49 | 1 | 0.32422 |
| Known | 0 | 81.600000 | −4.750000 | 6 | 104 | 40 | 3 | 0.32813 |
| Opening | 0 | 82.100000 | −2.000000 | 0 | 94 | 50 | 3 | 0.32813 |

**Opening won the tie break.** Known and Opening each passed 144 starts and three complete installations. Opening scored 0.22285 on matching work credits against 0.19658 for Known. This makes Opening the fixed choice for the [selector comparison](drive-selector.md#what-would-count-as-progress). All six remain in the menu.

New came from the second final machine of the fixed-speed repair league in report order. Its **Ancestor** has the intact S8 driver, spacing 81.975 Å, axial offset −2.5 Å and clock zero. **Recut** changes only the driver to mask 832. **Remount** keeps the intact S8 on the new axes. These three controls bring the test to nine distinct machines. The comparisons with them isolate changes relative to one parent. New and Catalog have different parents and mountings.

These 19,968 starts were used to select hardware. The test uses a fresh set of 192 installations.

## Did the additional tooth choices help?

**The test did not establish a gain from the wider search.** New passed all eight starts at 13 of 192 unseen installations. Catalog passed at 9. Both passed at 4, only New at 9 and only Catalog at 5. The paired difference was **+2.08 percentage points** with a 90% interval from −1.04 to +5.21. The [nine machines](https://github.com/NTitterton/atompile/commit/04a0140cee0c3fb281f156c9ce1b2a4084bd9a87) and the [model decisions](https://github.com/NTitterton/atompile/commit/bb52bae5eb15f00f41d0009a2a06d0ea4afdd1d3) were fixed publicly before the first test launch.

Here are the [results](../reports/two-drives.json). Each drive contributes 768 starts. The last two columns count complete installations on two overlapping subsets of the 192. The finer step covers 24 sites and the longer run covers 32.

| Machine | All eight / 192 | Speed passes | Torque passes | Joint score | 2.5 fs / 24 | 48 pitches / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New | 13 | 653 | 343 | 0.3581 | 2 | 3 |
| Catalog | 9 | 722 | 320 | 0.3626 | 1 | 1 |
| Mount | 15 | 693 | 332 | 0.3727 | 1 | 1 |
| Model | 8 | 722 | 333 | 0.3643 | 1 | 0 |
| Known | 6 | 666 | 301 | 0.3304 | 1 | 2 |
| Opening | 12 | 639 | 376 | 0.3617 | 1 | 2 |
| Ancestor | 17 | 653 | 370 | 0.3773 | 3 | 4 |
| Recut | 2 | 639 | 268 | 0.3005 | 0 | 0 |
| Remount | 11 | 591 | 341 | 0.3320 | 1 | 1 |

New gained 23 torque passes over Catalog while losing 69 prescribed-speed passes. Its overall joint score was 0.0046 lower (90% interval −0.0254 to +0.0176). **Reverse from rest under torque** was especially difficult for New. Only 23 of 192 passed, against 102, 114 and 104 for the other three torque starts. The shafts finished all 768 torque runs. The support limit failed on 395, late speed on 190 and clearance on 182. Failures overlap.

### When did the new cut help?

The four versions of one parent tell a different part of the story. On the original axes the new cut reduced the mean joint score from 0.3773 (Ancestor) to 0.3005 (Recut), a change of −0.0768 with a paired 90% interval of −0.0990 to −0.0563. On the new axes the same cut raised it from 0.3320 (Remount) to 0.3581 (New), a change of +0.0260 with an interval of +0.0036 to +0.0475.

The effect of the tooth cut changed sign with shaft placement. Jointly changing both left the score below the unmodified parent by 0.0192 (interval −0.0446 to +0.0052). The parent passed the most complete installations of the nine in this test. It was a diagnostic control outside the selector's six-machine menu. Picking it now would require another independent test.

### Where did the energy go?

Only compare output and supply directly on the **same passing starts**. Supply includes positive input work and any net decrease in mechanical energy. The table sums energy in eV across those shared starts. The fraction is total brake work divided by total supply.

| Drive | Shared starts | Machine | Supply, eV | Brake work, eV | Fraction |
| --- | ---: | --- | ---: | ---: | ---: |
| Prescribed speed | 626 | New | 41,915.06 | 27,582.31 | 65.805% |
| Prescribed speed | 626 | Catalog | 39,806.77 | 27,019.73 | 67.877% |
| Steady torque | 216 | New | 7,600.11 | 7,546.76 | 99.298% |
| Steady torque | 216 | Catalog | 7,511.18 | 7,449.06 | 99.173% |

At prescribed speed New needed 5.30% more supply for 2.08% more brake work. The delivered fraction fell by 2.07 percentage points (90% interval −2.37 to −1.76). Under torque New delivered 1.31% more work and used 1.18% more supply. Its delivered fraction rose by 0.125 points (+0.061 to +0.194).

Those high torque fractions apply to just 216 of 768 starts, across 103 installations. The brake can collect almost all the supplied energy while the shaft runs slowly. Average output speed on these starts was 93.70% of target for New and 92.56% for Catalog. None of these fractions account for a real motor, a bearing or flexible teeth.

### Which passes lasted?

Of the 24 installations tested three ways, New passed every start on **5 and 8**, Catalog on **5**, and Ancestor on **0, 7 and 11**. These are zero-based installation numbers. At each of those sites the same eight starts passed at 5 fs for 16 pitches, at 2.5 fs for 16 pitches and at 5 fs for 48 pitches. The tests vary one setting at a time.

Compare each repeat with its own subset of the first run. Lost means a pass turned into a failure. Gained means a failure turned into a pass. The finer runs cover 96 starts per drive, the longer runs 128.

| Repeat | Machine | Drive | First passes | Lost | Gained | Repeat passes |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Finer | New | Speed | 79 | 1 | 2 | 80 |
| Finer | New | Torque | 47 | 0 | 3 | 50 |
| Finer | Catalog | Speed | 85 | 1 | 3 | 87 |
| Finer | Catalog | Torque | 39 | 5 | 3 | 37 |
| Longer | New | Speed | 105 | 8 | 0 | 97 |
| Longer | New | Torque | 58 | 11 | 0 | 47 |
| Longer | Catalog | Speed | 116 | 10 | 0 | 106 |
| Longer | Catalog | Torque | 47 | 17 | 3 | 33 |

The complete successes for New and Catalog survived both checks on their respective subsets. The individual starts show why that count can be misleading. Catalog lost 17 of its 47 torque passes in the longer runs. Three other starts then passed. The [mounting study](mounting-repeats.md) records when specific limits fail and how output speed changes during a long run.

## Compare the recorded machines

Use the [standalone reader](data.md#install-just-the-reader) and the [Two Drives branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/two-drives). The first command retrieves the test panels and measurements. The comparisons that follow use that copy. They do not run the simulator.

```sh
atompile compare two-drives --download
atompile compare two-drives --left new --right ancestor --json
atompile compare two-drives --left recut --right ancestor
atompile compare two-drives --left new --right remount
atompile compare two-drives --repeats
```

The default is New against Catalog. Keep the parent mounting to compare Recut with Ancestor. Keep the new one to compare New with Remount. The last command counts which pass decisions changed on the second and third measurements. The [selector comparison](drive-selector.md#replay-the-selector-without-a-model) applies saved choices to the same physical outcomes.

### Simulate one of the nine candidates

With a C11 compiler, give the drive command a new output directory. Use `--download` once if you have not retrieved the test panels. Installation IDs start at zero. Choose `new`, `catalog`, `mount`, `model`, `known`, `opening`, `ancestor`, `recut` or `remount`.

```sh
nanollm drives artifacts/first --role new --installation 0 --download
nanollm drives artifacts/parent --role ancestor --installation 0
nanollm drives artifacts/finer --role new --installation 0 --panel refine
nanollm drives artifacts/longer --role new --installation 0 --panel endurance
```

Open `drives.html` in any of these directories. The comparison pairs the same direction, starting condition and physical installation across both drives. Use `--rows 0 963` to try restoring the original S8 on the selected axes. This last change defines another machine. The archived readings apply to the original selection. Different platforms can also change the fresh measurements. For a molecular viewer, [export the pose](#open-one-frame-in-a-molecular-viewer).

### Inspect a passing and a failing start

Take installation 5, the first one where New passed every start in all three panels. Catalog also passed every one there. For a contrasting example use installation 0, the first one in the test. New passed seven times. When the steady motor reversed from rest, the output reached 96.27% of the target in the second half and the closest pair stayed above 0.68 contact diameters. Yet **the reaction peaked at 9.27 nN**, exceeding the 8 nN limit. Ancestor and the [selector's choice](drive-selector.md#replay-the-selector-without-a-model) both passed all eight starts there.

```sh
nanollm drives artifacts/new-5 --role new --installation 5 --download
nanollm drives artifacts/catalog-5 --role catalog --installation 5
nanollm pose artifacts/new-5 artifacts/new-5-peak --at largest
nanollm pose artifacts/first artifacts/first-contact
nanollm pose artifacts/first artifacts/first-peak --at largest
```

The last two commands use `artifacts/first` from the preceding example. Compare the events in `pose.json`. On the Spark the nearest atoms at peak reaction on the two New builds had the **same MOL IDs, 1975 and 11744**. At installation 5 the peak was 7.73 nN. At installation 0 it came one integration step before the closest approach. The peak force acts across the whole interface.

## Reproduce the search

Use a [training checkout](../AGENTS.md#checks) with the native kernels. The two-drive search needs the public final designs and pinned drawings. It runs on CPU and needs no model weights. Running all stages involves over 100,000 starts and may take many hours. To check the original designs and the search logic first, run `pytest -q tests/test_two_drives.py`.

The [row library](../src/nanollm/workshop/tooth_rows.py) expands each mask into a graph and validates the original menu against the new one. In the [search](../src/nanollm/workshop/two_drives.py), alternate small and large displacements and draw a register on every fourth proposal. Rotate the first parent in each block of four so that the same parent does not always receive a new register. Reflect oversteps at the design limits. The five proposals per adjustment round draw fresh displacements and the last also draws a register.

The command resumes completed batches if their checksums, assignments, code and host match. `validation` includes all seven search stages, from the parents through the last round. To stop early, replace it with `parents`, `screen`, `confirm` or `round0` through `round3`. The second command checks the saved records and selection without integrating again.

```sh
python scripts/workshop/two_drives.py validation --workers 4
python scripts/workshop/two_drives.py validation --verify
```

Each receipt contains the installation and batch indices, an identifier for the complete plan and the scalar measurements for all eight starts. The solver checks the torque impulses and reevaluates contacts at sampled angles before discarding the full traces. Verification reconstructs the paired inputs, energy accounts, pass decisions and promotions. It cannot independently recover the step of the largest contact force from a scalar maximum.

With `CHOICES` set to the published selection SHA-256, run each final panel and then [measure the results](../src/nanollm/workshop/two_results.py). The verification command checks the report against all three panels. Each panel includes the same nine roles. The number of different machines can be smaller.

```sh
for panel in test refine endurance
do
    python scripts/workshop/two_drives.py "$panel" --sha256 "$CHOICES" --workers 4
done
python scripts/workshop/measure_drives.py --sha256 "$CHOICES"
python scripts/workshop/measure_drives.py --sha256 "$CHOICES" --verify
```

In each drive's comparison, `common` counts shared passing starts. It sums brake work and supplied energy over those starts before taking their ratio. A bootstrap sample with no common pass cannot supply a ratio. The report gives the number of usable draws for that interval. The primary success comparison always uses all 8,192 draws.

### Why two verifier versions appear in the receipts

A cold launch adds a half pitch for acceleration. With `p` picoseconds per pitch and `n` pitches, [the integrator](../src/nanollm/gears/dynamics.py) uses `p*n + 0.5*p`. The earlier verifier used `p*(n + 0.5)`. At 48 pitches those can differ by one rounding increment. For example, at 42.4 ps per pitch both request 411,280 steps. The actual step is the floating-point value immediately below 5 fs. The factored form gives 5 fs.

The verifier halted on the second endurance installation. We kept the single complete batch separate and chose to repeat the entire panel. The [corrected check](../src/nanollm/workshop/tooth_rows.py) requires exact agreement with the integrator's step and elapsed time and the same step count as the grader. It runs the original work, placement and scoring checks. The archive records the integrator step. Four of the 32 endurance inputs and 11 of the 48 Shims endurance inputs show the rounding difference. All prescribed-speed step counts agree across both studies.

The [two pairs of source digests](../configs/two-drive-verifier.json) let readers verify the earlier receipts. A single stage cannot mix versions. [The original implementation](https://github.com/NTitterton/atompile/tree/5fc1972dd072c3971e0f8479c7a39241d885e430) produced the search, validation, main test and fine repeat. The integrator, grader, installations and selected designs are unchanged. For a fresh simulation use a separate working directory with an empty `runs/` and `reports/`. Use its newly generated selection digest for follow-up simulations. The published digest identifies the original measurements, including their code and host records.

## Recover the atom graph

The [archive](../src/nanollm/workshop/two_archive.py) represents the 374 rotors as two intact geometries and one set of atom deletions and hydrogen additions per shape. It keeps the responses to all 1,024 masks, including rejected and duplicate cuts. This makes it possible to tell an invalid edit from a different name for the same atoms.

The [NumPy reader](../src/atompile/tooth_masks.py) takes the aligned base and a canonical mask. It works independently of the force code. All atom IDs in the change list refer to the original rotor. The reader computes which bonds cross the cut, adds the listed caps and renumbers the graph. It checks atomic counts, bonds, valence, radius and moment of inertia. Rebuilding each of the 374 shapes on the Spark reproduced all 2,955,008 site positions and their bonds exactly. Sites shared between shapes count each time.

To export after all panels have been measured, use the same selection digest as before. Set `RELEASE` to the manifest digest printed by the builder. The audit reconstructs the search from its receipts, checks both levels of selection and compares every released table.

```sh
python scripts/workshop/pack_drives.py build --selection-sha256 "$CHOICES"
python scripts/workshop/pack_drives.py audit --sha256 "$RELEASE"
python scripts/workshop/pack_drives.py audit --sha256 "$RELEASE" --verify
```

## Turn the search into training examples

The [choice exporter](../src/atompile/drive_choices.py) takes only `members` and `panels` from `train`, plus the original settings and credits. Each question lists a current machine, alternatives and the same installations for all the options. It asks for one of the listed machines as JSON. No score, search name, candidate number or previous rank enters the question.

| Where the choices come from | Decisions | Options per decision | What is shared |
| --- | ---: | ---: | --- |
| First screening | 286 | 2 or 3 | One rotor, both shaft positions, tooth register and four installations |
| Mounting adjustments | 96 | Up to 6 | Both rotors and eight installations |

In the first group the current option uses the parent's teeth **at the proposed mounting**. Compare those teeth with the original catalog and one new cut. In the second group, compare the incoming mounting with five adjustments. Options with the same geometry appear once in the question. The audit retains each original slot.

Score by the same [joint pass criterion](#what-counts-as-a-win) as the search. A tie in passes stays tied here even if the work credits differ. A best option gets a supervised example only if it beats the current machine. The best and worst produce a preference pair only if their scores differ. On ties favor the current machine, then the first in lexical order of the JSON. Add `--min-gain 0.05` to require a gain greater than 0.05 on the 0–1 scale.

After building the [archive](#recover-the-atom-graph), use its manifest digest. The output directory must be new.

```sh
atompile drive-set artifacts/experiments/two-drives artifacts/drive-examples --sha256 "$RELEASE"
```

Use `supervised.jsonl` for prompt and completion pairs and `preferences.jsonl` for prompt, chosen and rejected responses. Each answer is a complete machine for the `machine` field in a saved `nanollm drives` request. The [earlier 18-digit editor](motor-league.md#ask-for-a-repair-under-steady-torque) cannot name every new shape. It did not train on these examples. The separate [GPT-OSS selector](drive-selector.md) reads complete proposed machines, so it can consider every admissible shape in this menu.

Follow the same `id` into `measurements.jsonl` for per-installation start counts, exact normalized inputs, decision IDs, candidates and scores. Prompts sharing a stage use the same errors. Different rounds can descend from the same machine. Treat them all as training examples. Randomly splitting individual rows would leak information across the split.

## Play against an installation tester

The [PettingZoo environment](../src/nanollm/workshop/drive_duel.py) turns the same physical measurements into a game. It is separate from the [three mechanical searches](#three-searches-with-equal-budgets). Both players see the machine choices and the installation menu. They commit **simultaneously**. The designer chooses a machine. The tester picks the installation for that machine without seeing the designer's move.

A game lasts one step. The designer earns the [joint score](#what-counts-as-a-win) on the chosen installation. The tester receives its negative. Uniform sampling over the installations recovers the expected scores in `drive-set`. A trained tester can put more weight on hard installations. No work tie break enters the game.

### Try your own machines

Use a fresh source checkout with the `rl` extra and [built contact kernels](../AGENTS.md#checks). The first machine is the current design. Supply two to six different machines with **row masks**. `LiveDriveDuel` draws four installations, or eight with `sites=8`. Each step simulates just the chosen machine and installation, using a maximum timestep of 20 fs. It defaults to one worker.

```python
import json
from pathlib import Path
from nanollm.workshop.drive_duel import DESIGNER, TESTER, LiveDriveDuel

base = dict(s8_mask=0, h16_mask=963, span=81.5, axial=-5.75, clock=5)
env = LiveDriveDuel([base, dict(base, s8_mask=64)])
try:
    obs, info = env.reset(seed=17)
    pick = info[DESIGNER]["current"]
    _, rewards, _, _, result = env.step({DESIGNER: pick, TESTER: 2})
    sample = result[DESIGNER]
    print(sample["speed_passed"], sample["torque_passed"], rewards)
    with Path("duel.json").open("x") as file:
        json.dump(sample["request"], file)
finally:
    env.close()
```

The design in this example is the [earlier self-play winner](permanent.md#which-machine-worked-on-new-installations). The alternative removes one S8 row without moving either shaft. The Spark tested both machines at each of the four installations using the same seed. Each cell gives **prescribed-speed passes / steady-torque passes** out of four apiece.

| S8 mask | Installation 0 | Installation 1 | Installation 2 | Installation 3 | Mean score | Lowest score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 / 3 | 3 / 0 | 0 / 0 | 4 / 3 | 0.265625 | 0 |
| 64 | 4 / 1 | 3 / 0 | 1 / 0 | 4 / 3 | 0.250000 | 0.0625 |

**The choice depends on the opponent.** Keeping the driver intact gives a higher mean. A tester can choose installation 2 every time. Cutting the row then earns 1/16, since just one start succeeds under prescribed speed. Neither machine passes all eight starts anywhere in this example. These four installations are separate from the scored experiment.

The saved `request` includes the exact normalized inputs. To repeat the selected challenge at up to 5 fs and inspect both motions, run the following on CPU.

```sh
nanollm drives runs/duel-intact --request duel.json
nanollm drives runs/duel-cut --request duel.json --rows 64 963
```

Reducing the maximum step from 20 to 5 fs gave the same counts on this installation. The intact driver passed none. The cut driver still passed one prescribed-speed start and no steady-torque starts. The replay checks one chosen example. Use the full test panels for any claim about reliability.

### Train on recorded choices

`DriveDuel` reads only the training tables and settings used by [the choice exporter](#turn-the-search-into-training-examples). Install the `rl` extra. It needs no compiler, model or GPU. Once you have built the archive, set `RELEASE` in Python to the manifest SHA-256 string.

```python
from nanollm.workshop.drive_duel import DriveDuel, DESIGNER, TESTER

env = DriveDuel("artifacts/experiments/two-drives", sha256=RELEASE)
try:
    obs, info = env.reset(seed=17)
    for n, code in enumerate(info[DESIGNER]["machines"]):
        print(n, code)
    moves = {a: env.action_space(a).sample(mask=obs[a]["action_mask"]) for a in env.agents}
    _, rewards, _, _, result = env.step(moves)
    print(moves, rewards, result[DESIGNER]["request"])
finally:
    env.close()
```

Use `env.reset(options={"id": prompt_id})` with an ID from `env.ids` or `measurements.jsonl` to repeat a particular question. The move indices follow the listed order in `info[DESIGNER]["prompt"]`. That prompt matches the training text exactly and asks for the best average. Tell a text policy about the opponent separately if you want it to optimize for a different distribution.

| Observation | Shape | Columns |
| --- | --- | --- |
| `machines` | 6 × 25 | Valid, current, ten S8 bits, ten H16 bits, span and axial offset scaled to [−1, 1], clock divided by 15 |
| `installations` | 8 × 7 | Valid, starting tooth divided by 7, normalized span error, axial error, load, pitch time and diameter error |
| `action_mask` | 6 or 8 | Legal choices for that player. Zero throughout after the decision |

Bits start with the lowest bit of each mask. The text prompt lists the pitch time before the load in physical units. In normalized arrays load comes first. The two players have separate copies of their observations. After both moves, `result` gives the request, both chosen indices, pass counts and score. Use live mode to test new options. Keep all recorded menus in training, including all ties.
