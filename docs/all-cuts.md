# Do any of the other cuts work?

[Explore all 207 drawings and download the measurements](gallery-cuts.md#find-the-wheel-that-passed) in the current offline gallery. The page also shows the 246 rejected shapes as unavailable for testing.

[Four Cuts](four-cuts.md) asked seven methods to nominate one drawing at each of four masses. The methods chose **11 different wheels**. That comparison tests the first choice. It cannot tell us whether a better cut exists elsewhere in the same set.

This [follow-up](../configs/all-cuts.json) covers all **207 balanced combinations** of the 20 original paths on Move 42. The first question is how many of the **83 four-cut wheels** pass all eight signed loads and releases under **122,000 Da**. The other 124 balanced combinations cost more. Those help us measure how much the budget matters.

## What a second try buys

Use exactly the [frozen logits](../reports/four-cuts-choices.json) and the [same spring solutions](../reports/four-cuts-list.json). Order each group by each method’s original score, breaking ties by the ordered path numbers. Do this separately for all nine trained seeds as well. Check that the first drawing of every list agrees with the earlier choice. Freeze all orderings before testing the 196 other drawings.

Read down each list without changing it after a measurement. Give each method a budget of 1, 2, 4, 8, 16 or 32 distinct wheels, stopping at the size of the group. Also report the complete list. Record the best number of signed passes reached so far. Our model comparison is the **self-play ensemble minus its prior at a budget of four** in the four-cut group. Both share a first choice. Can the learned correction help on the next three?

For each budget compute what uniform sampling of distinct drawings would earn. If `m` of `n` drawings pass fewer than `s` tests, the probability that the best of `k` drawings also passes fewer than `s` is `choose(m, k) / choose(n, k)`. Subtract from one for each threshold from one to eight. The sum is the expected best signed count. The last probability is the chance of at least one full pass.

## What constitutes a solution?

Use the same 1,070 pN nm [force test](trim-service.md#two-different-tests) as Four Cuts. Reuse its 11 measured records after verifying the earlier report. First reproduce one of the four-cut wheels with the same input and compare each state. Then measure all 196 other eligible drawings and repeat in reverse load order. Each wheel gets an unloaded reference, two signs on four opposing sector pairs and release after each load. A missing or unresolved required state cannot earn a pass. Compare the state digests as well as the scores.

Report every full success, the lightest successful mass if one exists and all ties for the largest signed count at each mass. Among fully resolved wheels report the best worst-case distance to the two twist limits, in millidegrees. A positive margin alone cannot qualify a wheel. A valid load still needs to meet the other conditions and return after unloading.

This is a finite search over interior changes to one parent. Removing just the specified chains leaves the exterior, driver and tooth profiles unchanged. Static compliance does not establish motion. The same 11 wheels contribute to both reports and the same host repeats the force calculations. Count each wheel only once.

## Will the correction change the shortlist?

The [sealed lists](../reports/all-cuts-ranks.json) give 16 orderings per mass. They reproduce the first choices of all seven methods and all nine individual adapters. Only physical scores and model outputs entered these lists. There is already a consequence for the registered comparison.

**Self-play and the prior submit the same first four wheels, in the same order, below 122,000 Da.** Their difference at a budget of four will be zero whatever the measurements say. We keep that comparison. Self-play eventually changes 64 of the 83 ranks. The first change is at rank 13. The base model and the spring search each use four entirely different wheels from the prior at a budget of four.

| Cuts | Eligible | First rank changed by self-play | Different wheels in the first 4 | First 8 | First 16 | First 32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | None | 0 | — | — | — |
| 2 | 38 | 11 | 0 | 0 | 0 | 1 |
| 3 | 80 | 9 | 0 | 0 | 1 | 2 |
| 4 | 83 | 13 | 0 | 0 | 1 | 2 |

The last four columns count new inclusions compared with the prior. A swap of two entries already on the shortlist does not count. A change to the tail of a long ranking need not produce a different decision for someone with a small test budget.

## Which cuts worked?

**One wheel passed all eight loads. It was 196.375 Da over budget.** Cut chain 2 alone. The [new measurements](../reports/all-cuts.json) put the largest twist of `one-02` at 39.978935 millidegrees in the positive direction across sectors 2 and 6. That leaves 0.021065 millidegrees before the upper limit. All eight loads settled and recovered. The spring estimate for this load was 40.447508 millidegrees. It would have ruled out the only solution in this mass class. The measured margin is small enough to warrant a [check at neighboring loads](split-paths.md#what-if-the-load-changes-by-five).

| Cuts | Mass in Da | Eligible | Best score | Wheels at best | Closest fully resolved wheel | Worst twist margin in millidegrees |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 122,196.375 | 6 | 8/8 | 1 | `one-02` | +0.021065 |
| 2 | 122,098.271 | 38 | 6/8 | 33 | `two-01-15` | −0.047223 |
| 3 | 122,000.167 | 80 | 6/8 | 68 | `three-01-02-15` | −0.361210 |
| 4 | 121,998.151 | 83 | 6/8 | 37 | `four-09-10-15-19` | −0.306389 |

All 201 wheels with two or more chains removed missed **both directions on diameter 2–6**. Of those 402 tests, 399 settled outside the band on the high side and three were invalid. Two invalid tests came from `three-03-13-15`, whose unloaded reference failed to converge. The solver stopped the third before release on `four-04-07-14-15`. No reordering of this set could meet the mass and twist limits together. The [Split Paths](split-paths.md) search changes how the load travels through the wheel.

### Would another try have helped?

Every first choice in the heaviest group was `one-15`. It passed seven tests and had one unresolved load. Spring search found the solution on attempt three. Each of the 15 other rankings found it on attempt four, including the base model, all three trained ensembles and the prior. A uniform draw of four distinct wheels from this group succeeds two times in three.

In the lightest group, self-play and the prior both scored **6/8 after four tries**, an exact tie on identical shortlists. Both already picked the closest fully resolved wheel first. Base GPT-OSS went from 4/8 to 6/8 on the second try. Four draws without replacement average 5.891591 passes for the best drawing across all 1,837,620 possible sets. Every complete list tops out at six.

### What did we count?

We combined the 11 original wheels with 196 fresh wheels, preserving all 11 earlier results. Of 1,656 signed tests, 1,644 were valid, 1,590 recovered and 1,129 earned full credit. Across the new wheels the two traversals agreed on all 3,332 state records. The [compressed records](../reports/all-cuts.json.gz) preserve state digests and summaries. A separate calculation recovered the counts and all 400 ranking and budget combinations from the measurements, including the uniform expectations by counting which rank is best in each sample.

## Rebuild a balanced drawing

The [cut recipe](../reports/cut-recipe.json) is **24,178 bytes**. With the stock rotor table from [Gear Bodies](gear-bodies.md), it recovers Move 42 and all 207 balanced candidates. No model or force labels are required. Use a checkout with the [reader](../src/atompile/cut_recipe.py) and the project environment.

```python
from pathlib import Path
import numpy as np
from atompile import cut_recipe, tables
from atompile.snapshot import Snapshot

root = Path("artifacts/balanced-example")
entry = tables.obtain("gear-bodies", tables=[("rotors", "geometry")], out=root, limit_mb=4)
db = Snapshot(root / "gear-bodies", sha256=entry["manifest"])
gears = cut_recipe.from_tables(db)

name = "four-01-04-10-15"
part = gears.follower(name)
print(part.xyz.shape, part.bonds.shape)
assert part.signature() == gears.references[name]
assert part.mass_mDa + gears.driver.mass_mDa == 121998151
with (root / (name + ".npz")).open("xb") as stream:
    np.savez(stream, atomic_numbers=part.numbers, positions_angstrom=part.xyz,
             bond_index=part.bonds)
```

The example has 10,095 atoms and 14,931 bonds in the follower. Coordinates are in its local frame in ångströms. The bond array contains zero-based index pairs. The two moving parts together weigh 121,998.151 Da. This is the first wheel on the evaluation list in name order. It carries no claim of mechanical success.

* `gears.follower("both-34-042")` recovers the starting wheel. `gears.driver` is the S8 common to every pair.
* `gears.removed(name)` returns all 1,195 carbon indices removed from the example’s stock. The **reference** stock already has tooth mask 963. The common interior removes 1,171 carbons. Four more chains remove 24. Apply those removals together, before renumbering the retained atoms and adding the hydrogen caps.
* `gears.verify()` checks 207 follower hashes covering 2,090,413 atom records in addition to the parent. On the Spark we matched every element, coordinate and bond index from the public rotor table to the [original generator](../scripts/workshop/cut_recipe.py). We also recovered all 207 carbon-list digests in the sealed rankings. These checks use the drawings alone.

The two original parts are by Tom Moore. The [source license](../third_party/Diamond_Machine_Parts.LICENSE) applies to the drawings. The [interactive gallery](../site/README.md) shows the balance screen, including the 246 combinations excluded before ranking.

## Rebuild the rankings

Use the original CAD and the [project environment](../AGENTS.md#checks). No GPU or new model calls are needed. The [scorer](../src/atompile/all_cuts.py) recovers the unrounded values for the individual players from the paired A and B logits.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cuts=scripts/workshop/all_cuts.py
ranks=7fcbc2d3bfda79000a6e20131112d291591b395b5712df09d58a0cc12f5f27b4
python "$cuts" validate
python "$cuts" inputs --ranks "$ranks"
```

Use `rank` before `validate` for a fresh build without the lists. The input check reconstructs the remaining 196 drawings, including the spring problems and the exterior comparisons.

## Repeat the signed tests

Use the [pinned LAMMPS library](bevel-flex.md#reproduce-the-comparison) with the original force field. Set `LIBRARY` to the shared library and `WORK` to a new directory with adequate headroom. Use the same shell settings as above.

```sh
original=467247d0fab2779095a635b64e25e5b7790c8af34e4163d93c2cd47a2e5cb918
python "$cuts" control --ranks "$ranks" --original "$original" --root "$WORK-check" --library "$LIBRARY"
for mode in measure repeat verify
do
    python "$cuts" "$mode" --ranks "$ranks" --original "$original" --root "$WORK" --library "$LIBRARY" --workers 5
done
python "$cuts" check --ranks "$ranks" --original "$original"
```

Use `record` before `verify` when creating new results. The [runner](../scripts/workshop/all_cuts.py) rebuilds the 11 initial drawings and recovers their scores from the archived force records. Both new passes use the same LAMMPS calculation as the original study. Before each temporary state folder closes, the runner checks digests for the force and coordinate files. Repeating a wheel must give the same complete record in both orders. A wheel already saved in a partial pass is rechecked when the pass resumes.

As a calibration check, we measured the original self-play choice of chains 9, 10, 15 and 19 again before testing the rest. The unloaded drawing, eight loaded states and eight releases reproduced **all 17 records** exactly. It remains one of the 11 original nominations.

[Eight Signs](eight-signs.md) uses the remaining 196 drawings to test predictions for individual loads. It trains on the 11 old nominations and earlier studies. It has no influence on the rankings or search budgets here.

## Play a search budget

The [Balanced Cuts reader](../src/atompile/balanced_cuts.py) separates choosing a shortlist from looking up the tests. For example, give the self-play ranking a budget of four inspections in the lightest class. Change `league` to `prior` or `springs` to compare the same number of drawings at exactly the same mass.

The [Balanced Cuts tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-cuts) are public. Run `python scripts/download_experiments.py balanced-cuts` and set `folder` to `artifacts/experiments/balanced-cuts` and `manifest` to [`872a5cce8a6b2d49b952bbbdb3b9dd879c0b3be1e48e820f6e0a66b9521e339d`](https://huggingface.co/datasets/nicktitterton/atompile/blob/24d8e7e4ba07be6eb4a75d2f360a5a6f089f6c88/manifest.json). The sealed [rankings](../reports/all-cuts-ranks.json) are already available. This command reads only the list of choices.

```sh
python -c 'import json, pathlib; d=json.loads(pathlib.Path("reports/all-cuts-ranks.json").read_bytes()); print(d["ranks"]["four"]["league"]["order"][:4])'
```

With the table edition, use the manifest digest printed by the [builder](../scripts/workshop/pack_balanced_cuts.py) to open a local copy.

```python
from atompile import balanced_cuts as cuts

db = cuts.evidence(folder, sha256=manifest)
names = cuts.recommend(db, "four", "league", 4)
print(names)
parts = cuts.geometry(db)
follower = parts.follower(names[0])
print(follower.xyz.shape, follower.bonds.shape)

# Open the answers only after choosing the shortlist.
print(cuts.play(db, "four", names))
```

`play` accepts a ranking of your own. Supply different eligible names from the same group. The result gives the best count out of eight, the wheels that attained it and the failed signs for every attempt. A complete wheel must pass all eight.

| What to read | Tables |
| --- | --- |
| Rebuild any of the 207 wheels | `rotors` and `cuts` |
| Screen designs and compare lists before measurement | `drawings` and `rankings` |
| Forecast individual loads | [Eight Signs](eight-signs.md#use-the-balanced-cuts-tables) |
| Look up tests after choosing a design | `loads` and `trials` |
| Repeat the analysis | All tables, including `plans` |

Of 453 proposals, 246 failed the balance screen. They have no force labels. Each of the 207 eligible drawings has an integer score and a position within its own mass class for each of 16 methods. Scores have different meanings across methods. Use positions to compare the order.

There are two splits for the measurements. `nominated` contains the 11 earlier wheels. `fresh` contains the other 196. The trial records include state digests and measurement summaries. Rebuilding the full atomic displacement history requires rerunning the simulator.
