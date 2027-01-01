# Do the teeth beside a repair tell us where to look?

Suppose we cut tooth 0 differently. On a 16-tooth wheel its immediate neighbors are teeth 15 and 1. A change that works between two shallow teeth may behave differently between two deep ones. Can the shapes of these **unchanged** teeth help us predict which working start the proposed repair will break?

This companion to [One Inspection](one-inspection.md) changes the historical table used to choose a single check. It adds no simulations, sees no extra measurements and makes no change to the original benchmark. All comparisons use the same initial drawings and observations.

## Where did the failures occur?

On the [512 Launch training wheels](launch-repair.md) we counted 703 newly broken forward speed starts from rest. Subtract the index of the changed tooth from the opening index, wrapping around the gear. **Only three offsets had any of these failures.** Offsets 4, 5 and 6 accounted for 168, 415 and 120. By contrast, losses under torque occurred at every offset. The [development record](../reports/tooth-context-pilot.json) gives all eight conditions in [launch order](../src/atompile/launch_repair.py). Each offset counts teeth from the edit to the starting opening. It tells us nothing about the instantaneous angle when contact failed.

## Change one input to the estimate

The original [margin table](one-inspection.md#how-we-estimated-risk) gives the risk for a tooth, substitution, opening, drive and the status of the original launch. Call this risk `q`. Within each cell, count the examples with matching neighbor digits. If `f` of `n` examples switched from working to failing, use `(f + s × q) / (n + s)`. With no matching observations we get exactly the original estimate.

For example, with a risk of 25%, one failure in one matching observation and `s = 8`, the new estimate is 3/9. The neighbors stay the same when we read the edit in the other direction. The start status can change, so it comes from the new starting end. Summing all the neighbor counts must reproduce every earlier count exactly.

## Choose a setting on published gears

Fit on Launch. Choose a setting using the [2,048 Preserve gears](protected-starts.md). In each cell, the first count uses just the risk estimate. The second adds the same ridge correction fitted for the original margin table. Higher is better. Each count covers **98,304 proposals**, including the 2,529 with no regressions to catch. The original counts are 48,837 and 51,178.

| Extra information | s = 8 | s = 32 | s = 128 |
| --- | ---: | ---: | ---: |
| Previous digit | 50,121 / 51,779 | 50,204 / 52,321 | 49,842 / 52,008 |
| Next digit | 50,882 / 52,267 | 50,840 / 52,614 | 50,145 / 52,205 |
| Both adjacent digits | 51,747 / 53,291 | 50,929 / 53,122 | 49,754 / 51,992 |
| Both at distance two | 48,114 / 49,802 | 48,935 / 51,126 | 48,930 / 51,262 |
| Both at distance three | 47,481 / 49,262 | 48,654 / 50,920 | 48,791 / 51,188 |

The strongest combination caught **53,291**, up 2,113 against the original corrected estimate. We chose both immediate neighbors and a smoothing weight of eight using this sweep. These are development results. This comparison cannot establish that the neighboring tooth caused a failure.

## What to test on the new panel

Refit the tables on all 2,560 historical gears. Use the [same fresh drawings](../reports/inspection-drawings.json), one check for each edit and only original passes. Keep the 48 changes for each draft together when computing the 10,000 paired bootstrap differences. The [primary comparison](../configs/tooth-context.json) is the catch rate using both adjacent teeth and the ridge correction minus that using the same correction alone.

Other comparisons leave out the regression, use teeth two or three places away, or substitute the new table in the three self-play testers. In that last comparison, keep the frozen language model scores and repeat the original vote with the new table. This changes the estimate at inference only. The [reader](../src/atompile/tooth_context.py) must recover every original margin, ridge and self-play inspection with the old table before issuing the new selections.

Publish all choices before running the proposed edits. Keep all proposals in the denominator. Repeat the comparison for the first 32 drawings at both shorter timesteps. A hit in the combined check requires that the original launch worked at both steps and the edited launch failed at both. This smaller panel is descriptive.

## How much does the choice of teeth matter?

On the same 98,304 proposals, adding two neighboring digits changes which launch we inspect about four times in ten. Here we compare the [eight sets of nominations](../reports/tooth-context-choices.json) before running the edited gears.

| Starting method | Extra teeth used for the counts | Choices that changed |
| --- | --- | ---: |
| Margin | Immediate neighbors | 41,862 |
| Ridge | Immediate neighbors | **41,981** |
| Ridge | Two places away | 32,857 |
| Ridge | Three places away | 31,150 |
| Self-play | Immediate neighbors | 39,703 |

With the original counts the three methods reproduce their [One Inspection choices](../reports/inspection-choices.json) exactly. Changing the counts can alter an inspection even when the model’s own scores remain fixed. Only a broken launch can establish that the new choice detected a problem.

The eight submission files round-trip through the example with the source and both 1.0 packages. SHA-256 of the nomination report is `ece62c8aee0e135cf58ee0eae573d82ed888d04c7601e57abd9f83f8ddd03936`.

## Do the two closest teeth help on new gears?

**Yes.** Adding the immediate neighbors to the history table let ridge catch **2,527 more problems** in 98,304 edits. The gain was 2.57 percentage points with a paired 95% interval of 2.32 to 2.82. We used one launch per edit in every case.

| Correction to the table | Extra teeth | Regressions found | Per 100 proposals |
| --- | --- | ---: | ---: |
| None | None | 49,603 | 50.46 |
| None | Both adjacent | 53,675 | 54.60 |
| Ridge | None | 52,781 | 53.69 |
| Ridge | Both adjacent | **55,308** | **56.26** |
| Ridge | Both at distance two | 52,038 | 52.94 |
| Ridge | Both at distance three | 51,361 | 52.25 |
| Self-play | None | 48,935 | 49.78 |
| Self-play | Both adjacent | 53,025 | 53.94 |

The two ridge inspectors found 46,934 of the same failures. The new one found another 8,374 while missing 5,847 found by the earlier rule. Over 48 edits per gear, adding the adjacent teeth helped on 1,211 drafts, hurt on 533 and made no net difference on 304. The two more distant pairs fell below the original rule. Which teeth enter the table matters.

The same table change helped self-play find another 4,090 regressions with no change to the adapter weights. The table by itself still found 650 more. This suggests using the local geometry in a future tester and checking which failures the neural correction can add without losing earlier detections.

The [report](../reports/tooth-context.json) includes packed catch flags for every method. All eight submissions reproduced their scores using the source, released wheel and AtomBench archive.

## Do the same detections survive at shorter steps?

The adjacent teeth still helped on the first 32 drawings. With the ridge correction, the neighboring digits added **35 detections in 1,536 proposals** under the joint rule. The two methods agreed on 577 detections. The new one added 112 and missed 77 caught by the old one. It led on 16 drafts, trailed on ten and tied on six.

Each row uses its [original choices](../reports/tooth-context-choices.json) at all resolutions. The last column requires that the same detection also earned credit at the original 20 fs setting.

| Tester | 20 fs | 5 fs | 1.25 fs | Both shorter steps | All three |
| --- | ---: | ---: | ---: | ---: | ---: |
| History | 737 | 676 | 662 | 621 | 573 |
| History with neighbors | 808 | 745 | 736 | 685 | 640 |
| Ridge | 778 | 728 | 709 | 654 | 600 |
| Ridge with neighbors | 836 | 754 | 735 | 689 | 645 |
| Ridge two teeth away | 771 | 708 | 684 | 639 | 589 |
| Ridge three teeth away | 755 | 688 | 675 | 624 | 578 |
| Self-play | 733 | 664 | 664 | 616 | 568 |
| Self-play with neighbors | 801 | 736 | 739 | 692 | 644 |

Self-play with neighbors gained 76 detections over ordinary self-play. Its three-detection edge over ridge with neighbors came from 70 unique detections against 67. On the stricter three-way count, ridge led by one. The [shorter-step report](../reports/tooth-context-steps.json) supports the use of neighboring teeth in the risk estimate. It gives little reason to prefer either correction on this small panel.

## Reproduce

Use the [project environment](../AGENTS.md#checks) from the checkout. The [runner](../scripts/workshop/tooth_context.py) verifies an existing report by default. Add `--write` to create a new one. Verification computes neighbor bins independently from the literal digits and uses a histogram for each start. Both orders must produce identical counts and selections.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
study=scripts/workshop/tooth_context.py
python "$study" pilot
pilot=95c110fa78b52188849e5c4b76a5e622876fb57432f07fae6993caf2c2de6498
python "$study" forecast --pilot "$pilot" --inspection "$PICKS"
python "$study" grade --inspection "$PICKS" --choices "$CHOICES" --result "$RESULT"
python "$study" steps --inspection "$PICKS" --choices "$CHOICES" --result "$GRADE" --fine "$FINE"
```

Use the SHA-256 digests of the published JSON reports. `PICKS` specifies `inspection-choices`, `CHOICES` specifies `tooth-context-choices`, `RESULT` specifies `one-inspection`, `GRADE` specifies `tooth-context` and `FINE` specifies `inspection-steps`.

The [Cold Ring design search](cold-ring.md) asks a different question about these local relationships. Can a score fitted to triples of consecutive teeth help select an entire wheel that moves in more starting positions?
