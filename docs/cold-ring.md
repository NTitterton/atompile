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
