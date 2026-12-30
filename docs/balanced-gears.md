# From an interior edit to a deflection

The same list of interior cuts can produce two different gears. [Five Chains](five-chains.md) uses tooth profile 963. [Balanced Rim](balanced-rim.md) fits the same edits to a smaller tooth, profile 975. The second gear has a smaller diameter, a different mass center and **1,249.824 Da less material**. [Force Choices](force-choices.md) holds the atoms fixed on the drawing and changes the interaction model instead. Each test loads the isolated H16 follower, clamping the hub and letting the outer rim rotate as one piece. S8 counts toward pair mass.

## How to compare teeth at fixed interior

Start with all 32 subsets of the five chains. Two failed the first balance check. Two more fail the combined shift limit with the compact teeth. Match all 28 remaining subsets by their deleted carbon IDs. The same number on two final drawings can refer to a different atom. Use the IDs **before** the second tooth profile is applied.

For each matched pair report both decisions. Include unresolved cases as their own category. On pairs with both results resolved, subtract the original tooth’s absolute deflection from the compact tooth’s, in millidegrees. Keep each of the four signed load steps and the change in the largest absolute deflection. Report the median peak change and the largest absolute step change. This comparison uses the intersection of feasible drawings. It cannot credit a change in balance as an improvement in stiffness. This analysis is a secondary comparison of two existing experiments. It was specified while both were running.

## Which files do I need?

Get the [public balanced-gears tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-gears) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py balanced-gears
```

Use the [reader](../src/atompile/balanced_gears.py) and the trusted digest of the **archive** manifest. Each table is independent. Use `trials` to see decisions and saved counts, then select the other tables needed for the question. Splits are studies on related designs. Keep all loading steps and controls for a design together when splitting data for a model.

| Tables | Split | Contents |
| --- | --- | --- |
| `rotors` and `edits` | `geometry` | Driver, intact H16, reference follower and two sets of 16 tooth edits |
| `rules` and `plans` | `settings` and `selection` | Six rule sets and five selection records, including exclusions |
| `attempts` | `compact` | All 5,741 proposed changes, including rejections, repetitions and spring estimates |
| `trials`, `readings` and `states` | `chains` | 30 admissible subsets of five chains |
| Same three tables | `compact` | 68 distinct smaller drawings covering the 28 controls and 24 composition groups |
| Same three tables | `forces` | Seven shapes under five force settings |
| Same three tables | `pairs` | Six equal-mass two-chain subsets under the same five settings |
| Same three tables | `transfer` | 23 drawings on two tooth profiles, each measured under both primary models |
| `drive` and `launches` | `compact` | Three of the same compact gears run against a brake at two shaft spacings, 768 rigid launches |

A proposal’s `cut` is a list of carbon chains to delete. Its `fill` restores a chain. Both use indices on the 963 reference. A subset mask such as `A--D-` restores the two named chains to the parent. The [inventory replay](../src/nanollm/workshop/balanced_drawings.py) checks every proposed set of deletions and repeats the selection using the saved spring scores. The 209 assignments cover **123 distinct follower geometries**. The hash in `carbon_sha256` identifies the interior deletion set only. Use `follower` for the whole drawing. Group by `field` as well when comparing equilibrium results.

## Compare the same mass under two interactions

Use the [Paired Chains](paired-chains.md) assignments to check a selected result from Five Chains. Six members of `chains` restore two of the four long chains. Each gear weighs 113,662.578 Da including the driver. The `pairs` split runs all six again under each interaction. Its six `original` trials must equal the corresponding full nine-step histories in `chains`. They are positive checks on the measurement pipeline. Count them once in a learning dataset. Selecting a single successful gear before this comparison can make its margin look larger than it is.

```python
panel = gears.summaries(db, "pairs")
print(panel["primary"])                   # Did CD pass under both interactions?
print(panel["leaders"]["both"]["qualifiers"])
print(panel["order"]["reversals"])        # Pairs whose peak ordering changed
```

Use the `rules`, `plans`, and the `pairs` split of `trials` and `readings` with the same reader and manifest as below. Larger and smaller peak deflections can both be out of range. Distinguish a reversal in peak order from a change in passing status.

## Which smaller gears still meet the limits?

[Two Rims](two-rims.md) keeps each body’s carbon cuts fixed and rebuilds the caps after changing the teeth. The `transfer` split covers all 12 original bodies with profile 963 and 11 with profile 975. Check the missing drawing in the plan. The per-edit center limit excluded it before measurement.

Use the rules, plans and scalar `trials` and `readings` for both `forces` and `transfer`. The four resolved 963 controls from `forces` calibrate a prediction. Seventeen earlier results have to repeat exactly, including three from AIREBO-M. The reader reproduces the forecast from the controls before scoring any new measurements.

```python
result = gears.summaries(db, "transfer")
for condition in ("all", "balanced"):
    small = result["leaders"][condition]["975"]
    print(condition, small["lightest"], small["minimum_mDa"])
    print(small["forecast"]["eligible"]["lightest"])
    print(small["forecast"]["actual"]["lightest"])
```

The first line uses all measured drawings at the smaller diameter under the chosen balance requirement. The next two compare prediction with measurement after excluding both previously exposed bodies. A missing minimum means no eligible pair. Always check the number of candidates and the separate count of unresolved trials.

## Inspect a loaded state

The reader looks up the checked manifest in the table guide. Supply a different local directory as its first argument if needed. This example uses only the two geometry tables and the three tables for the compact study.

```python
from atompile import balanced_gears as gears

db = gears.evidence("artifacts/experiments/balanced-gears")
stock = gears.Stock.read(db)
trial = next(t for t in gears.trials(db, "compact") if t["saved"] >= 2)
drawing = stock.drawing(trial)
start, loaded, *_ = gears.points(db, trial, stock=stock)
print(trial["pair_mDa"] / 1000, trial["diameter_A"] / 10)
print(loaded.diagnostics["holding_pN_nm"])
print(loaded.record["angle_mdeg"] - start.record["angle_mdeg"])
print(loaded.data.shape, drawing.source[0])
```

`data` has one row per site. The first three columns give positions in Å and the last three give internal forces in eV/Å. The [source labels](gear-rims.md) give the original site or both ends of the bond that became a new hydrogen cap. With ASE installed, `loaded.ase()` returns a nonperiodic snapshot with the potential energy and these forces. Applied torque, support reactions and work are separate quantities. A clamped atom can carry a large force at equilibrium. The five force settings use different energy functions. Compare changes from the unloaded state under the **same** setting.

With the rules, plans, trials and readings, `gears.summaries(db, "forces")` rebuilds the parameter comparison. For `gears.compare(db)` use the chains and compact splits. Neither calculation needs the atom arrays. Each scalar row also stores the endpoint audit and the digest of its array. The [builder](../scripts/workshop/pack_balanced.py) uses the original state files. Its audit independently reconstructs the drawings, loads and moments from the exported tables.

The deflection band applies to static whole-rim rotation. [Pushing on a sector](rim-arcs.md#what-changed-when-we-released-the-rim) can give a much larger displacement. The stationary results alone cannot establish reliability while meshing.

## Does a gear that bends also turn?

The [Compact Drive experiment](compact-drive.md) selected three of the 68 smaller followers using only geometry and spring estimates. Each name in `launches/compact` maps to a carbon identifier through `drive/compact`. The [motion reader](../src/atompile/balanced_motion.py) matches the two final atomic structures and checks the requested steps and energy budget. The rigid launch uses the original geometry. The compliance test deforms the follower separately.

To reproduce the scores use the two motion tables plus `rules/settings`, `plans/selection`, `trials/compact` and `readings/compact`. The summaries work without the atomic arrays.

```python
from atompile import balanced_motion as drive

report = drive.scores(db)
for body, answer in report["drawings"].items():
    for mount in ("fixed", "closer"):
        both = report["motion"][body][mount]["both"]
        print(body, answer["compliance"], mount, both["passing_both"], both["starts"])
print(report["winners"])
```

Each count refers to starts passing at **both timesteps**. Each motor must pass 32 starts, and keeping one mounting for the two motors requires all 64. Failed launches contribute zero to `mean_with_zeros_pN_nm`. The minimum guaranteed opposing torque is undefined unless every required start passes. The joint result also requires a passing compliance test.

With the geometry tables, use a seated row to recover the corresponding nominal pair and velocities. A start that seated can still fail during motion.

```python
sample = next(r for r in gears.rows(db, "launches", "compact")
              if r["status"] != "unseated")
part = drive.drawing(db, sample["body"])
initial = part.launch(sample)
print(part.pair_mDa / 1000, sample["drive"], sample["start"])
print(initial["positions_angstrom"].shape, initial["velocities_angstrom_ps"].shape)
```
