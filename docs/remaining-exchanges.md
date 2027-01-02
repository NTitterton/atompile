# Is there a working repair outside the shortlist?

One of the [six exchanges we tested](two-atoms.md#did-a-two-carbon-repair-work) missed a 40 millidegree limit by 0.03235 millidegrees. All six failed the positive load on the diameter across contacts 2 and 6. The spring estimates, which helped select them, have errors large enough to change a close decision.

There are **206 other exchanges** we already know how to build and whose spring estimates we know. We can answer a more precise question by checking them all. Did the shortlists leave behind any wheel that bends and recovers as specified on *every* load?

## Freeze the remaining drawings

[The follow-up](../configs/remaining-exchanges.json) keeps the model votes and official scores from Two Atoms. We know the result on all 31 direct restorations and the six earlier exchanges. None can earn credit in the new test. All 212 exchanges use the same starting wheel, fixed exterior and pair mass limit of 121,900 Da. They move a chain inside the gear and restore a longer one somewhere else.

| Net carbons added | Pair mass (Da) | Original trials | New drawings |
| ---: | ---: | ---: | ---: |
| 1 | 121,874.009 | 2 | 39 |
| 2 | 121,886.020 | 2 | 121 |
| 3 | 121,898.031 | 2 | 46 |

Test the same eight signed loads at 1,070 pN nm. Each signed twist must be between 20 and 40 millidegrees, inclusive. Check the return after each load. We will count successes even at the lowest spring rank and failures even if the first load already rules out that wheel. This gives complete labels for later analysis of how to order the tests.

## Two controls and one possible motor run

Also rerun `refill-5a9399720afc`, which passed seven loads, and `refill-f7e359f0eb71`, which failed to return on one. Check every observation against the earlier trials. In all there are 208 drawings with 17 states each. Repeat all 3,536 state visits in the reverse scheduling order and check exact agreement. A second pass on the same Spark checks repeatability.

A new eight-pass wheel earns consideration for one motor trial. Prefer the lightest pair, then the largest minimum twist margin, then the carbon hash. Compare the winner and [the original reference](split-paths.md#the-repaired-start) on the same 32 starts at both 5 and 1.25 fs. No candidate gets a second attempt. If none passes all eight static tests, stop there.

The population consists of the accepted exchanges on one parent. This comparison cannot rule out other ways to move atoms, another interior or a different starting wheel.

## How to reproduce the measurements

Use the [Two Atoms environment](two-atoms.md#rebuild-the-search) and the same LAMMPS library. The [population check](../src/atompile/remaining_exchanges.py) repeats the edits, verifies the source hashes and spring estimates, and removes the earlier six. The [runner](../scripts/workshop/remaining_exchanges.py) passes the remaining drawings and both controls to the earlier force solver. Use `plan` for the first recording and `confirm` for the same inputs in an existing checkout.

```sh
export PYTHONPATH=src
tool=scripts/workshop/remaining_exchanges.py
old=$(sha256sum reports/two-atoms.json | cut -d' ' -f1)
python "$tool" confirm --previous "$old"
plan=$(sha256sum reports/remaining-exchanges-plan.json | cut -d' ' -f1)
python "$tool" inputs --previous "$old" --plan "$plan"
```

Choose an empty work folder for `TRIALS`. Use `record` once before `verify` for a new measurement with unused result paths. To verify published results without calling LAMMPS, use just `check` after setting the variables above.

```sh
for stage in measure repeat verify
do
    python "$tool" "$stage" --previous "$old" --plan "$plan" --root "$TRIALS" --workers 8 || exit 1
done
python "$tool" check --previous "$old" --plan "$plan"
```

Each trial begins with an unloaded reference and runs every load before releasing it. We preserve the same state hashes and compare the signed responses against both original controls. The analysis puts 26+ and 26− first to calculate the cost of stopping on a first miss. We collect every load regardless.

## The recorded population

A separate calculation on the [published plan](../reports/remaining-exchanges-plan.json) started with the parent’s removed carbons, applied the deletions and restorations, and checked all 212 carbon hashes, masses and spring ranks. Removing exactly the six previous exchanges left 39, 121 and 46 untested geometries respectively. The Spark also reconstructed all 208 trial assemblies and checked their outer surfaces, balance, force fixtures and stiffnesses before the new loads.

Use `544968c75a9f1e55bb71aca3af7efcc1bc2776b0c191b5b65131f92a8aea782a` as the plan digest. The two controls are the measured seven- and five-pass exchanges. The actual work is scheduled in drawing order and its reverse.

## Motor trial if a wheel qualifies

The [motor runner](../scripts/workshop/remaining_drive.py) rebuilds the static report from the raw states and checks [who qualified](../src/atompile/remaining_drive.py). It rejects a replacement winner or a changed driver, box, diameter or carbon layout. If no new drawing passes all eight tests, there is no drive report.

For one qualifying drawing, compare it with `split-e5fe5d9e31f1` using the [Two Atoms motor test](../scripts/workshop/refill_drive.py). The reference already has 64 recorded runs. The new wheel must complete all three intervals at both timesteps for each of the same 32 starts. A miss at either timestep gives that start zero work. Otherwise use the smaller mean work of the two. Report both the mean over all starts and the work per unit mass, including zeros.

Choose a fresh `MOTOR` folder. To measure a new result, run `record` once before `verify` with unused output paths. To audit a published result, use just `check` with the published files.

```sh
tool=scripts/workshop/remaining_drive.py
result=$(sha256sum reports/remaining-exchanges.json | cut -d' ' -f1)
ref=5a768e13af1a00bdf08626dac6db5ca571251a9ebc299b06b4051c265f75f182
for stage in inputs measure repeat verify
do
    python "$tool" "$stage" --source "$result" --reference "$ref" --root "$MOTOR" || exit 1
done
drive=$(sha256sum reports/remaining-drive.json | cut -d' ' -f1)
python "$tool" check --source "$result" --reference "$ref" --sha256 "$drive"
```
