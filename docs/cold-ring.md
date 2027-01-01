# Can a gear recover one more start from rest?

The [119-start gear](cut-order.md#did-the-extra-start-survive) runs at every moving start and at every forward start from rest. Its nine failures all occur when it starts from rest in reverse with a torque motor. Can another pattern of cuts make it through **120 of the same 128 starts**?

Keep the driver and follower at **115,570.736 Da**, shaft spacing 81.5 Å, axial offset −5.75 Å and nominal brake torque 925 pN nm. Use four possible cuts at each of 16 teeth. The objective is a count at this installation. A better count can still hide a loss on a particular opening, direction or torque measurement.

## Where the idea came from

We revisited the training examples from [Launch Repair](launch-repair.md) and the public results of [Protected Starts](protected-starts.md) and [One Inspection](one-inspection.md). The last two panels have already served as tests. They are now **training data for this separate design search**. A future benchmark should keep their labels sealed from any method claiming a fresh score on those panels.

There are 512 + 2,048 + 2,048 original patterns. Each comes with all 48 one-tooth changes. Each of those **225,792 distinct patterns** has 128 recorded launch estimates. Use 32 tests from rest under torque control, called cold starts below, and 96 other tests. Those 96 include the starts from rest under speed control.

In these earlier estimates seven patterns managed 24 of the 32 cold starts. None of those seven kept all 96 other starts. The 119-start gear passed 23 and 96 in direct tests. We used these observations to choose the search. A spring calculation, an indexed motion estimate and a direct rigid contact simulation answer different questions.

## Fit a score for a complete pattern

The [predictor](../src/atompile/ring_fit.py) gives each consecutive triple of teeth its own table at each position. This includes both triples across the seam. Each of the two launch counts has 16 tables of 64 values. Keep the observed mean fixed. Fit each table to the errors left by the other 15. Divide the sum at each entry by the number of observations there plus 32. Round to the nearest millionth of a start with ties away from zero. Visit all tables four times, alternating directions.

For development, fit on the first two panels and rank the third. Then fit the final tables on all three. These rankings estimate promising regions, with no guarantee of accuracy at the extremes. A [dynamic program](cut-order.md#close-the-ring) lists patterns in exact order of their integer scores over all 4,294,967,296 possibilities.

## Do heavier cold weights help on past drawings?

Among the One Inspection patterns, each row shows the best 1,024 as ranked by a fit on the earlier 2,560 families. These are 20 fs estimates. A higher cold weight found more starts from rest, at the expense of the other tests. All five lists included a wheel with 118 total successes.

| Weight on cold | Mean cold of 32 | Mean other of 96 | Mean total of 128 | At least 116 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.967 | 94.032 | **112.999** | 64 |
| 1.25 | 19.045 | 93.902 | 112.947 | 63 |
| 1.5 | 19.104 | 93.808 | 112.911 | 64 |
| 2 | 19.279 | 93.604 | 112.883 | 66 |
| 4 | **19.517** | 92.938 | 112.454 | 64 |

The [final tables](../reports/ring-fit.json) use all 4,608 families. Across that bank **no pattern** passed both directions from rest under torque at opening 3, 6 or 9. This observation about the examples does not establish a physical limit.

The best cold donor, `1212010132331220`, passed 24 cold and 94 other tests. It differs from the earlier direct winner, `3322010133222233`, at nine teeth. The donor and the winner both stay out of the new candidate lists. A new combination has to earn its own score.

## Spend the same motion budget twice

| Step for each method | Drawings | Settings | Starts per drawing and setting |
| --- | ---: | --- | ---: |
| Ranked by the fitted tables | 2,048 | 20 fs | 128 |
| 16 more rounds of 128 | 2,048 | 20 fs | 128 |
| Best measured patterns | 64 | 5 fs and 1.25 fs | 128 |
| Direct contact integration | 1 | 5 fs and 1.25 fs | 128 |

**Equal** gives each launch the same weight. **Cold** alternates between weights of 1.25, 1.5, 2 and 4 on cold starts. Skip failed balance checks, previous rotation classes and repeats within the same arm. Count shared proposals against both budgets. Compare every shared measurement. The [protocol](../configs/cold-ring.json) excludes 271,477 historical rotation classes and the earlier list of 17,619 unbalanced words.

In **Cold**, spend the first four adaptive rounds on combinations of the earlier winner and the strongest pattern among the seven cold-start leaders. They differ at nine teeth, which gives 512 combinations including both parents. Keep the first eligible occurrence in lexical order. Use any spare slots for further edits.

Both methods then give priority to 48 single edits per batch. Keep the top 24 measured designs by passes and then stricter passes, with lexical ties. Cold also draws from the best cold runs and from parents that cover cold starts still missing in the leader. Use the earlier winner as an additional parent. Exhaust one-tooth alternatives around the leading candidates in order. Fill the remaining positions with changes at one to three positions or a contiguous arc inherited from another wheel, optionally followed by up to two mutations. Keep an edit record for every descendant. All proposals in a round must be fixed before seeing any result in that round.

[Both methods](../src/atompile/cold_ring.py) select their 64 finalists by total passes, breaking ties with the [same launch priorities](../src/atompile/motion_search.py) used in Cut Order. For a refined candidate require the same start to succeed at both smaller steps. Choose one candidate per method by the same rule. **Only the Cold winner can meet the primary objective.** Check the other winner too and publish any shared choice.

This is an engineering comparison of two complete search procedures. It cannot isolate the contribution of a single feature. Neither procedure uses GPT-OSS. They set a target for a learned search policy working within the same budget.

## What did the fitted scores select?

The methods [agree on 1,524 of 2,048 patterns](../reports/cold-ring-choices.json) before the first estimate. Both start at `3302101133220131`. Cold averages 6.44 changed teeth from the earlier direct winner. Equal averages 6.76. This leaves 524 proposals unique to each method at this stage.

For Equal, 31 historical drawings fall before the final eligible pattern. For Cold, the four rankings yield 67 historical entries and 3,623 repeats within the arm, including patterns returned by another weight. No candidate in these ranges fails the balance filter. Three of the 512 parental combinations are already among the Cold proposals.

## Reproduce the screen

Use the [workshop environment](../AGENTS.md#checks) and the [indexed fields](indexed-motion.md#rebuild-the-fields). Set `FIELD` to their directory and `RUNS` to another directory for fresh calculations. Use the published SHA-256 digests of `reports/ring-fit.json` and `reports/cold-ring-choices.json` for `FIT` and `PLAN`.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
study=scripts/workshop/cold_ring.py
python "$study" refit
python "$study" validate --fit "$FIT"
for phase in measure repeat verify check
do
    python "$study" "$phase" --plan "$PLAN" --root "$RUNS/screen" --fields "$FIELD" --workers 2
done
```

Use `fit` before `refit`, `draw` before `validate` and `record` before `verify` for fresh output files. To replay just the public records run `refit`, `validate` and `check`. The [runner](../src/nanollm/workshop/cold_ring.py) replays each adaptive round from only the measurements available at that point. To verify the dynamics too, perform both simulation passes and keep every rejection and failed start.

## Check the finalists with direct contacts

The [direct solver](../src/nanollm/workshop/ring_finals.py) rebuilds atom coordinates and uses the registered contact kernels at every step. There is no interpolation grid in this test. Start each selected design at 16 openings with each motor, in each direction, from motion and rest. Run each start at 5 fs and 1.25 fs. Require the complete [launch checks](indexed-motion.md#test-the-six-drawings-in-motion) at both resolutions, then repeat every group in reverse order.

The [paired scorer](../src/atompile/ring_finals.py) recovers the earlier 119 and 111 from trajectory records. For each new candidate it reports the gained and lost openings separately. Brake torque comparisons use only common successes, including a comparison using the lower of the two torque estimates at each such start. The torque motor can deliver less than the nominal brake setting.

Set `CHOICE` to the SHA-256 of `reports/cold-ring-screen.json` and give `RUNS` a separate subdirectory for the direct runs. Keep one prediction per search even if both methods select the same winner. Shared winners need only one set of contact tests.

```sh
for phase in measure repeat verify check
do
    python scripts/workshop/ring_finals.py "$phase" --selection "$CHOICE" \
        --root "$RUNS/direct" --workers 4
done
```

On a checkout without the two final reports, use `record` before `verify`. Use `check` on its own to replay the decisions, the earlier torque references and the saved trajectories.

[Five Brake Design](five-brake-design.md) excludes the rotation classes in this entire screen from both random panels. It asks which two tooth changes to make when every start must survive five load settings.

## Which drawings reach 120 in the screen?

**Fourteen reached 120 of 128** in the [paired field estimates](../reports/cold-ring-screen.json). All 14 came from Cold. The winner, `3222010133011131`, already appeared at position 1,032 in the fitted ranking. It kept all 96 other starts, 15 forward cold starts and nine reverse cold starts. That prediction trades one forward start for two reverse starts relative to the earlier direct winner.

| Search | Best among first 2,048 | At 120 among all 4,096 | At 120 among 64 refined | Selected drawing | Paired estimate |
| --- | ---: | ---: | ---: | --- | ---: |
| Cold | 120 | 57 | 14 | `3222010133011131` | 120 |
| Equal | 119 | 0 | 0 | `3300101033222033` | 119 |

The unweighted winner appeared on trial 2,732 and ranked third at the first resolution. Refinement changed the order. Equal had the better average across the 4,096 first estimates, 116.223 starts against 115.705. Cold found more candidates at the top end. These counts describe two particular searches that also differed in parent choice and mutation strategy. They cannot isolate the effect of a single weight.

Of 8,192 slots, 1,591 drawings appeared in both lists, leaving **6,601 distinct drawings**. Every shared observation agreed. Both orders of all 1,081,344 launches agreed on the Spark. An independent pass over the [saved masks](../reports/cold-ring-screen.json.gz) recovered both complete shortlists and the same tie breaks. The two drawings in the table are the only entrants for the direct check. A field prediction has no standing in the direct record.

## Does the 120th start survive direct contacts?

**Yes.** `3222010133011131` passed 120 of 128 starts at the 925 pN nm brake setting. Its 5 fs and 1.25 fs passes agree start by start. In the [direct comparison](../reports/cold-ring.json) the pattern gained two reverse starts from rest and gave up one forward start. All three changes were under torque control. The driver, follower mass, mounting and drive schedules stayed fixed.

| Tooth pattern | Torque from rest, forward | Torque from rest, reverse | Other starts | Required both steps |
| --- | ---: | ---: | ---: | ---: |
| Earlier `3322010133222233` | 16 | 7 | 96 | 119 |
| Equal `3300101033222033` | 15 | 8 | 95 | 118 |
| Cold `3222010133011131` | 15 | 9 | 96 | **120** |

At opening **3** the new gear trades a forward start for a reverse start. The new forward trial completed the requested interval at 1.25 fs but violated the support and clearance limits. At opening **7** the new gear picked up reverse and kept forward. Eight openings now work from rest in both directions under torque control, up from seven.

The mean delivered torque over the **118 starts shared with the earlier winner** rose from 881.071 to 883.014 pN nm. These figures use the lower of the two time-step readings at each start. Restricting the comparison to the 54 shared torque-controlled starts gives 850.268 and 854.301 pN nm. This experiment used one mounting and one nominal load. The earlier winner [passed only 71 starts across five brakes](cut-loads.md#which-gear-kept-working-at-every-load).

The field estimates recovered every pass and failure for Cold. On Equal, the moving forward launch at opening 1 under torque passed at 1.25 fs, but the 5 fs trial missed settling and clearance. That made the direct score one lower than the estimate. Both searches used fitted scores and physical trials. A language model did not propose these two patterns.

The Spark reproduced [all 512 trajectories](../reports/cold-ring.json.gz) in reverse order, 173,376,000 integration steps per traversal. A separate pass over the records reconstructed the two masks from the failure lists and the 80 eV supply limit and reproduced all gains and losses. The two orders are repeat measurements on the same host.

The [five-brake comparison](cold-loads.md) follows these same two designs at four additional loads. It tracks each changed launch separately.
