# Can one irregular rim handle many installations?

A gear maker cannot recut every tooth when the shafts shift or the load reverses. The [earlier pattern game](whole-pattern.md#did-the-teeth-need-to-repeat) found 480 different opportunities to improve on a repeating tooth by optimizing for the average load. The gear could change between questions. Here the designer has to live with **one drawing across all conditions**. We want to know whether a shape that breaks symmetry can lower the **worst** cost at fixed mass.

## What is held constant?

Use the same S8 and H16 shafts, the hollow `240317-refresh-296` follower and the four [equal-mass cuts](mixed-teeth.md#what-is-allowed-to-change). The pair weighs 115,570.736 Da including the hydrogen caps. Reject any of the 17,619 words that move the center more than 0.05 Å. Keep the same stationary rigid contact and equilibrium calculation. It treats the teeth as rigid. This measures one source of torque variation. Driving a load, energy efficiency, bending and long-term survival need separate tests.

Give the designer five nested choices.

| Longest allowed pattern | Permitted drawings before the balance check |
| ---: | ---: |
| 1 tooth | 4 |
| 2 teeth | 16 |
| 4 teeth | 256 |
| 8 teeth | 65,536 |
| 16 teeth | 4,294,967,296 |

For example, a pattern of length eight repeats twice. **Every larger class includes all shorter repeats**. There is no bonus for changing teeth. Break ties by the smallest base-four drawing in physical order. The least period of the winning word tells us how much freedom it used.

## What does the tester get to choose?

After the designer commits, the tester chooses a shaft displacement, one of eight rotational registers and one signed load. Take the input torque minus half the signed output torque at every angle. Compute the mean square, **then** take the largest cost over the tester's choices. Retain the original missed-pose cost of 6,000 squared and clip individual errors to ±3,000 pN nm before squaring. Report the penalties and failures. Lower cost is better.

Use all 2,432 conditions in [Whole Pattern training](pattern-tables.md). There are eight displacement pairs, eight registers and 38 signed torques. Each setting uses the original 256 angular samples. Fit one gear to this entire grid. Repeat as a secondary exercise with the register known in advance, yielding eight fixed gears per class. In neither exercise does the design change with load or displacement.

**Primary test.** Subtract the worst cost of the best single repeated tooth from the worst cost of the unrestricted design on a new grid. A negative result favors the unrestricted design. Designate each winner from training alone. Report all five classes even if cheaper, simpler patterns win. Also show overall mean cost, the location of the largest loss and what would change if the register were known.

The [test plan](../configs/fixed-rim.json) uses eight other displacement pairs on or just inside the same tolerance ellipse, 36 signed torques from ±719 to ±1,144 pN nm in steps of 25, and all eight registers. These 2,304 settings interpolate within the known machine family. The two new angular grids sample 1/4 and 3/4 of a training interval past each old angle. Average across all 512 samples for one cost. Use the complete gear geometry at every sample. Publish the drawings before starting any test evaluation. Recompute the full grid in a second process on the Spark.

## How can we check the worst case?

The [search](../src/atompile/fixed_rim.py) works with integer squared ticks. Start with the single setting that was worst for sixteen zeros. Optimize against that setting and test the winner against **all** settings. If the full-grid score is higher, add the new worst setting and repeat. At each step the best cost on the restricted tester list is a lower bound on the full optimum. The score of that drawing on the complete grid is an upper bound. Stop at equality. This also fixes the smallest tied word, since no smaller full-grid winner could do worse on the restricted list.

For each restricted list, check every repeated pattern directly up to period eight. For the free rim, each contact cost depends on at most four consecutive teeth. Keep the first three cuts to account for the seam, and the last three to decide the next window. Work backward to find the smallest remaining cost for each tester choice in isolation. Even if those best endings differ, their largest lower bound still applies to every completion of the partial gear. We also use the rounded-up average for pairs of conditions. An average cannot exceed the maximum.

Use complete balanced drawings to put a ceiling on the search. Skip a group of endings only if its bound and smallest possible word rule out improving that ceiling. Check balance at the leaves. Count all skipped groups by size and require the total including visited leaves to equal 4,294,967,296. Reversing the direction of the search must give the same sequence of challenges and the same word at every step. Finally, sum each winner's original signed errors independently of the four-tooth tables.

## Reproduce the search

Install the [simulation dependencies](../AGENTS.md#checks) and download the [Whole Pattern training data](pattern-tables.md). Only the training panels and balance exclusions enter the optimization. To write new records use `--record` with fresh result paths first. The command below checks the published records in the opposite traversal order.

```sh
python scripts/workshop/fixed_rim.py --verify
```

## What did the training search choose?

**Five teeth in one region broke the symmetry.** The fixed winner `3000000000033303` changes teeth 11, 12, 13, 15 and 0. The positions wrap around at the seam. Even with an eight-tooth pattern available, the best shorter repeat used cut 0 everywhere. As usual, the digit specifies which row to omit. It does not remove the tooth.

| Longest allowed pattern | Worst cost with one fixed gear | Worst cost with a gear per register |
| ---: | ---: | ---: |
| 1 | 46,586.63 | 46,586.63 |
| 2 | 46,586.63 | 46,586.63 |
| 4 | 46,586.63 | 46,586.63 |
| 8 | 46,586.63 | 45,126.01 |
| 16 | **45,470.38** | **42,936.62** |

Costs are in (pN nm)². Both columns maximize across the entire training grid. With one gear, the free rim reduced the worst cost by 2.40%. Both the repeated and free winners were worst at register 5 under −1,150 pN nm with 0.300 Å extra axial offset and no change in shaft spacing. All eight settings in the final lower-bound calculation used this same load.

The [45 decisions](../reports/fixed-rim-designs.json) reduce to 20 distinct drawings. Both search directions agreed on every [challenge and intermediate drawing](../reports/fixed-rim-proof.json.gz). We also checked 10,640 costs directly from the signed training readings. The result on fresh settings is a separate test.

## Which of the five teeth matter?

After fitting, before the new measurements, we added a separate diagnostic. Start with the repeated tooth and apply every subset of the changes at teeth 0, 11, 12, 13 and 15. This gives 32 drawings including the endpoints. Check that each satisfies the original mass and balance limits. Report the consequences of removing each change from the winner and of making that change alone. The remaining combinations can reveal interactions and shortcuts. **Keep the committed winner even if another subset beats it.**

Each test uses a full, physically assembled gear. Check atoms, mass, center shifts and surface codes for every drawing before measuring it. During evaluation, reuse the force and torque from atoms that all drawings share. A point is safely out of contact if its distance to the opposite axis exceeds the opposite radius plus the 10.2 Å force cutoff and its greatest possible displacement across the lag sweep. We use arc length as a conservative bound. Keep minimum clearance separately. Find the stationary response only after combining the contributing fields for the chosen cuts, including the rim material common to all versions. The interior stays beyond the cutoff.

Compare this calculation to the direct full-assembly evaluation. For each committed design at each installation take eight angles spread around the rotation, four from each grid. For each additional diagnostic drawing take one angle per installation. Check all 36 loads. Require the same failure code and at most one tick (0.001 pN nm) difference for a numerical error. Also repeat **all** readings in a second process on the same host, reversing angle and load order. Require exact agreement of every signed tick.

## Run the new grid

Start from the published drawing file. The first verification builds all geometries and checks the [registered test settings](../configs/fixed-rim.json) without evaluating them. Use `plan --record` in place of `plan --verify` when creating a fresh roster. Run from a checkout with the [native contact kernel](../AGENTS.md#which-native-code-do-i-need) built. This study checks the kernel identity.

```sh
fixed_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
fixed_grid() { python scripts/workshop/fixed_rim_measures.py "$@"; }
DESIGNS=$(fixed_digest reports/fixed-rim-designs.json)
fixed_grid plan --verify --designs "$DESIGNS"
PLAN=$(fixed_digest reports/fixed-rim-plan.json)
fixed_grid measure --designs "$DESIGNS" --plan "$PLAN" --workers 2
fixed_grid repeat --designs "$DESIGNS" --plan "$PLAN" --workers 2
```

The [roster](../reports/fixed-rim-plan.json) contains 49 distinct geometries. At the committed mounting the free winner's follower sweeps 108.515 Å across its atom centers. Its total change in center position is 0.04333 Å under the 0.05 Å limit. The fixed and register-specific choices give 280 distinct installation and drawing pairs. Adding the diagnostic brings that to 2,192, giving 40,402,944 signed readings and 149,472 direct checks per pass.

To distribute the run, add matching `--start` and `--end` values for each measurement and its repeat. Use disjoint intervals covering sites 0 through 63. The last index is exclusive. After both passes, compare the full grid to the published outcome tables with the commands below. On a first run substitute `--record` for `--verify` before verifying.

```sh
fixed_grid pack --verify --designs "$DESIGNS" --plan "$PLAN"
fixed_grid check --designs "$DESIGNS" --plan "$PLAN"
```

The last check replays the scores from the 36 measured costs per drawing and site. It can run without the simulator. Checking every signed response also needs the binary grids.
