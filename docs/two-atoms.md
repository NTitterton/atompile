# Can two carbons repair the weakest diameter?

Every [Second Split nominee](second-split.md#what-stopped-the-lighter-gears) twisted too far across contacts 2 and 6. The closest wheel, `second-09572b9533b3`, recovered under all eight signed loads. It failed by just 0.087 and 0.063 millidegrees on the two remaining angles. Its pair mass leaves 38.002 Da below our 121,900 Da limit.

Can we use that small allowance to restore a connection inside this one gear? We chose the parent by the published static rule. Its diagnostic motor test was in progress. We counted gaps, checked masses, balance and reverse edits, and froze the [protocol](../configs/two-atoms.json) before computing any new spring estimates, model forecasts or loaded angles.

## Restore a gap or exchange a chain

The **primary test** fills one entire two-carbon gap on the parent’s exposed surface. This adds two carbon atoms and two capping hydrogens, a total of 26.038 Da. There are **31** such gaps. Test all 31. We will count how many of the resulting gears pass every signed load, including recovery, and whether even one can do so.

Three secondary groups each remove one carbon chain and restore a longer one elsewhere. The changes have to be separate, reversible on the new surface, and leave the follower center within 0.05 Å. Exclude wheels measured in Second Split. Keep the teeth, hub and driver unchanged.

| Repair | C added, net | H added, net | Pair mass in Da | Proposed | Accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Restore one gap | 2 | 2 | 121,888.036 | 31 | 31 |
| Exchange, one extra | 1 | 0 | 121,874.009 | 62 | 41 |
| Exchange, two extra | 2 | 0 | 121,886.020 | 163 | 123 |
| Exchange, three extra | 3 | 0 | 121,898.031 | 62 | 48 |

The two ways of adding two carbons differ by one carbon bond and two hydrogens. We also counted exchanges at the original mass during feasibility checks. The registered comparisons use only repairs that add material. A previous spring prediction on a drawing is possible. We keep track of any overlap separately.

## Who chooses a repair?

For each diameter multiply both measured twists of the parent by its stiffness divided by the new stiffness. Rank by the smallest predicted distance from a limit of 20 to 40 millidegrees. Use the best 12 eligible drawings at each mass for the [Eight Signs players](eight-signs.md). The frozen model and the supervised, fixed-opponent and self-play adapters each choose the drawing with the largest minimum forecast, then the largest sum, then the better spring rank. The installation, 1,070 pN nm load and [rules for recovery](split-paths.md#recheck-the-signed-loads) stay fixed.

Freeze all 20 tickets before signed tests. Measure every nominated drawing and the complete set of 31 direct restorations. Different methods can pick the same drawing. For the three exchange groups, a failure by every nominee would leave other possible repairs unresolved.

## What would count as a lighter working pair?

The lightest eight-pass drawing gets one chance at the [Split Drive trial](second-split.md#drive-one-candidate). Break mass ties by largest measured worst margin, then smaller carbon hash. Keep all 32 original starts, three intervals per start, both step sizes and the 80.5 Å spacing. With no eight-pass drawing, there is no motor trial. A working candidate has to pass both tests. The static assay permits atomic relaxation. The separate transmission test uses rigid parts.

## Rebuild the search

Use the [Second Split environment](second-split.md) and run from the root with `PYTHONPATH=src`. Work in a new checkout for the first write of each report. For the geometry pass use `python scripts/workshop/two_atoms.py menus`. On a checkout containing the [menu](../reports/two-atoms-menus.json), recover its digest with `sha256sum` and run `confirm --menus "$MENU"` on the same script. This rebuilds the gaps and exchanges in reverse order, including all skipped proposals.

Run `measure` then `repeat` with that menu digest and an empty working directory passed as `--root`. A completed group may be resumed while the same pass is in progress. Both traversals must agree before `record` can publish a new archive. Use `verify` with both sets of working files or `check --menus "$MENU" --search "$SEARCH"` with the published ledgers alone. The final check recomputes forecasts and shortlists from the saved stiffnesses.

## Geometry check

We recovered the same 318 edits in both orders. **243** gave distinct new test cases. The other 75 were 74 center offsets beyond 0.05 Å and one return to an already tested drawing. An independent check reapplied the sets of removals and fills, recomputed each carbon hash and inverted each change. Three accepted exchanges revisited a geometry whose spring response was already in [Second Split](second-split.md). None of the 243 had a load measurement in that round.

## What does the spring calculation predict?

The [two traversals](../reports/two-atoms-search.json) agreed on all 243 solutions. We recomputed every margin and ranking from the [four stiffnesses](../reports/two-atoms-search.json.gz) per drawing. Positive margin means the predicted twists fit the required band on every diameter and sign.

| Repair | Solved | Predicted inside | Best margin in millidegrees | Best spring drawing |
| --- | ---: | ---: | ---: | --- |
| Restore one gap | 31 | 0 | −0.05038 | `refill-abbaa9e578c5` |
| Exchange, one extra | 41 | 0 | −0.21216 | `refill-689a3ae3dd56` |
| Exchange, two extra | 123 | 2 | +0.19419 | `refill-5a9399720afc` |
| Exchange, three extra | 48 | 0 | −0.03042 | `refill-f7e359f0eb71` |

The two positive forecasts are both exchanges with two more carbons. The best direct restoration is predicted to miss by only 0.05038 millidegrees. A spring estimate cannot tell us whether the surface will return to its original configuration on release. We keep all 31 restorations in the signed test, independent of the ranking. The 48 model candidates plus the other 19 restorations make 67 distinct records in the search report.
## Check the model choices

The [voting code](../src/atompile/refill_ballot.py) reuses the GPT-OSS-120B sign forecaster and all 18 frozen adapters. Each of the four masses contributes 12 candidates. Only the mass, torque and eight predicted deflections reach the model. It never sees a carbon index or whether the repair is a direct restoration. Record which distinct drawings produce identical prompt inputs after rounding. Show the four sign orders once per distinct input. Historical controls complete a batch of 64 inputs, or 256 contexts after changing the order.

To check [sensitivity to grouping](first-miss.md#why-preserve-the-groups), also run the complete original group of 96 historical inputs. Require the same token IDs and activations for every repeated control. Save both sets of scores and report any differences. Every new prediction has to agree with its second traversal. The comparison uses exactly the new scores from the mixed batch and requires a perfect replay of the 96 controls in their original groups.

Use the [CUDA environment](../AGENTS.md#checks), the published Eight Signs weights arranged as for [Evolving Paths](evolving-paths.md#reproduce-the-nominations) and an unused folder for `READOUTS`. On a new run, register the prompts with `questions` and `--search "$SEARCH"` before requesting predictions. Use the printed digest as `PLAN`. Run `record` once before `verify` for fresh results. Use the SHA-256 of `refill-ballot.json` as `PICKS`.

```sh
tool=scripts/workshop/refill_ballot.py
python "$tool" confirm --search "$SEARCH" --checkpoints "$CHECKPOINTS" --plan "$PLAN"
for phase in predict repeat
do
    python "$tool" "$phase" --checkpoints "$CHECKPOINTS" --models "$MODELS" --output "$READOUTS" --plan "$PLAN" || exit 1
done
python "$tool" verify --plan "$PLAN" --output "$READOUTS"
python "$tool" check --plan "$PLAN" --picks "$PICKS"
```

The last command uses the public reports alone. It recomputes the signed forecasts, the nomination order at each mass and the comparison between the two control groups.

### Which options can a player distinguish?

The [recorded prompts](../reports/refill-ballot-prompts.json) give the players seven distinct inputs for the 12 direct restoration finalists. Three pairs and one group of three become identical after rounding the predicted twists to microdegrees. These drawings share all model scores. In a tie we use the original spring ranking, which retains additional precision. The 36 exchange finalists have distinct inputs. Two of the 48 finalists were screened in Second Split, without a signed test.

There are 43 new inputs, 21 old controls, four orders per input and 65,280 tokens before padding. We checked the mass and all eight estimates on every drawing against the spring report and recovered the 43 distinct inputs separately.

### Ten nominations before the load tests

The [ballot](../reports/refill-ballot.json) picked ten distinct gears for 20 tickets. Read each cell as the start of a carbon hash. All four groups offered 12 drawings. On the one- and two-carbon exchanges, every trained designer picked the spring favorite. Self-play chose a different three-carbon exchange, the same one as frozen GPT-OSS.

| Repair | Spring | Frozen | Supervised | Fixed | Self-play |
| --- | --- | --- | --- | --- | --- |
| Restore | abbaa9 | a14abb | f6bf3a | a3a58f | a3a58f |
| Add one | 689a3a | 5d7ed1 | 689a3a | 689a3a | 689a3a |
| Add two | 5a9399 | 744361 | 5a9399 | 5a9399 | 5a9399 |
| Add three | f7e359 | 226de8 | f7e359 | f7e359 | 226de8 |

The two Spark runs matched on all 52,288 new digit scores. Replaying the original groups also recovered all 116,736 earlier scores exactly. In the [mixed group](../reports/refill-ballot-controls.json), 4,019 of 25,536 control scores changed bits. The largest absolute difference was about 0.03252. Two lower rankings changed across 525 comparisons of first choices and complete orders. All 525 first choices held.

This leaves 37 distinct wheels to measure. We take the six nominated exchanges and all 31 direct restorations, including the four in this table.

## Test each signed load and release

The [static runner](../scripts/workshop/refill_loads.py) replays the shortlist and ballots, rebuilds every nomination plus every direct restoration and checks its atom counts, exterior, surface, spring constants and center. For each distinct wheel it starts from a state with no load. Apply each signed torque separately, then release it. A complete traversal has 17 states per wheel. Repeat in reverse order. Repeated nominations count in the method comparisons. The prediction error counts each resolved angle once. The sign of a residual is measured twist minus predicted twist. We give every distinct restoration equal weight for the primary question, even when none of the players selects it.

Use the [Split Paths force environment](split-paths.md), the same shared LAMMPS library and an empty `TRIALS` folder. The final `check` reconstructs all static grades from the published records without running the force calculations again.

```sh
tool=scripts/workshop/refill_loads.py
for phase in inputs measure repeat verify
do
    python "$tool" "$phase" --root "$TRIALS" --questions "$PLAN" --picks "$PICKS" --library "$LIBRARY" --workers 4 || exit 1
done
python "$tool" check --questions "$PLAN" --picks "$PICKS"
```

For a new study, run `record` before `verify` in a checkout without the two output files. Keep the original reports for comparison. The static digest is the SHA-256 of `reports/two-atoms.json`. The [grader](../src/atompile/refill_loads.py) records a separate pass count per method and mass, including any nominations that coincide.

## Drive one candidate

Only run this step if the static report identifies an eight-pass design. The [drive test](../scripts/workshop/refill_drive.py) checks the force archive, reconstructs the last qualified reference pair’s measurements from [Split Drive](../reports/split-drive.json.gz) and changes only the follower. It keeps the shaft spacing of 80.5 Å, axial offset of −5.75 Å and the same 535 pN nm motor and 1,070 pN nm brake. Feedback acts every 2 ps during the first 84 ps, with a supply limit of 80 eV per interval. It tests 16 positions in both directions. At each start it runs three 672 ps intervals, with 5 fs steps and separately with 1.25 fs steps. Repeat the simulations in reverse order.

Count zero work for a start that misses any requirement on either grid. Otherwise take the lower of the two average brake work measurements. Average those scores across 32 starts, then divide each pair’s score by its own mass in kDa. A smaller gear can improve this number even if the work delivered to the brake stays flat. Show both quantities.

Set `FORCES` to the new static digest, `MOTION` to an unused folder and `REFERENCE` to `5a768e13af1a00bdf08626dac6db5ca571251a9ebc299b06b4051c265f75f182`. The [grading code](../src/atompile/refill_drive.py) requires that the control still passes the eight load and 32 motion checks.

```sh
drive=scripts/workshop/refill_drive.py
python scripts/workshop/light_drive.py control --root "$MOTION" --workers 2
for phase in inputs measure repeat verify
do
    python "$drive" "$phase" --root "$MOTION" --workers 2 --source "$FORCES" --reference "$REFERENCE" || exit 1
done
python "$drive" check --source "$FORCES" --reference "$REFERENCE" --sha256 "$DRIVE"
```

On published data run the last command alone with the SHA-256 of `reports/refill-drive.json` as `DRIVE`. To record a fresh result, use empty output paths and run `record` before `verify`.

## Inspect a repaired gear

Use [Gap Repairs on Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/gap-repairs) with the [reader](../src/atompile/gap_repairs.py). The checked manifest SHA-256 is [`7b721819cdeb5718b8c0461b5358c596d8afcb638cb69da7bcc779cb09b4a441`](https://huggingface.co/datasets/nicktitterton/atompile/blob/28d0995ef1a5f4a56e45efbd2a7086330f5fbaef/manifest.json).

The [geometry check](../reports/gap-repairs-geometry.json) compared two ways to rebuild all 243 repairs. The stock indices and the full simulator gave the same elements, coordinates, bonds and number of new hydrogens. We counted 2,449,995 atoms and 3,623,418 bonds over the 243 followers. The common driver is separate. A second pass in reverse order reproduced the fingerprints.

With NumPy and PyArrow in the checkout, read the geometry separately from any force grades.

```sh
export PYTHONPATH=src
python scripts/download_tables.py gap-repairs --limit-mb 16 \
    --table rotors geometry --table cuts geometry --table paths geometry \
    --table parents geometry --table earlier geometry \
    --table edits geometry --table wheels geometry
```

```python
from atompile import gap_repairs as gears

db = gears.evidence("artifacts/tables/gap-repairs")
lab = gears.library(db)
wheels = gears.joined.rows(db, "wheels", "geometry")
row = next(r for r in wheels if r["group"] == "restore")
name = row["drawing"]
driver, follower = lab.named(name)
before = set(lab.removed(gears.s.START))
print(name, sorted(before - set(lab.removed(name))))
print(driver.mass_mDa + follower.mass_mDa, follower.signature())
```

The two indices identify the carbons restored to the stock drawing. The names, coordinates and bonds use the same convention as [Second Gears](second-split.md#recover-a-second-split). The `earlier` table marks prior coverage. A repeated spring estimate and a previous atomistic load trial are separate facts.

### Compare the 31 restorations

Download the entire study, including outcomes, to find out which gaps helped.

```sh
python scripts/download_experiments.py gap-repairs
```

```python
from collections import Counter
from atompile import gap_repairs as gears

db = gears.evidence()
loads = list(gears.joined.rows(db, "loads", "middle"))
names = [v["drawing"] for v in gears.joined.rows(db, "wheels", "geometry")
         if v["group"] == "restore"]
passed = Counter(r["gear"] for r in loads if r["passed"])
print(Counter(passed[k] for k in names))
print(gears.replay(db))
```

The [replay](../src/atompile/gap_replay.py) checks all four rankings, the model forecasts from the digit scores and every grade against the recorded force states. The drive tables only exist if a repair passed all eight signed tests. A missing trial gives no evidence about its outcome.

## Did a two-carbon repair work?

**All 31 single-gap restorations still twisted too far in both directions across contacts 2 and 6.** Each returned after unloading and passed the six other tests. This answers the primary question for the exposed gaps of this one parent.

Moving a chain helped one of the six exchange nominees. The 121,886.020 Da pair `refill-5a9399720afc` passed seven of eight tests and returned on all eight. Under the positive load across contacts 2 and 6, it twisted **40.03235 millidegrees** against a limit of 40. We kept that result as a failure. No gear qualified for the motor test.

| Repair | Distinct wheels tested | Signed tests passed | Returned after release | All eight passed |
| --- | ---: | ---: | ---: | ---: |
| Restore a gap | 31 | 186 / 248 | 248 | 0 |
| Exchange and add one carbon | 2 | 12 / 16 | 16 | 0 |
| Exchange and add two carbons | 2 | 13 / 16 | 16 | 0 |
| Exchange and add three carbons | 2 | 11 / 16 | 15 | 0 |

Of 296 loading trials, 73 failed at the upper twist limit and one failed the return test. The mean absolute error in the spring predictions was 0.1223 millidegrees. Both signed traversals of 629 states agreed. The [load report](../reports/two-atoms.json) counts each wheel once in these totals. We also checked the [compressed observations](../reports/two-atoms.json.gz) separately.

The spring rule and all three trained designers selected the seven-pass drawing. Counting one nomination per group, self-play earned 25 signed passes out of 32. The other methods earned 24 each. This one-test gap came from a three-carbon exchange that failed to return under one load. These choices share wheels. The results on six exchange nominees leave 206 other exchanges open.
