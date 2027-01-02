# Does the lead survive a smaller step?

[Separate Cuts](separate-cuts.md#does-separating-the-answers-help) measured an advantage of 0.002263 mean work credit over ordinary attention on shuffled options. We noticed the lead on the 20 fs screen. We chose to investigate **these same drawings** because of that result. The original questions were held out of training. Regrading them checks sensitivity to the simulation. A fresh estimate of generalization would require another test set.

## Freeze the physical answers

The [protocol](../configs/marker-refinement.json) keeps every physical answer for all six submissions. The first two define the primary comparison.

| Submission | What the designer saw at test time |
| --- | --- |
| Separate | Shuffled options with independent attention, after self-play |
| Ordinary | The same shuffle with ordinary attention, after the same self-play schedule |
| Fixed | Separate attention, trained against a frozen opponent |
| Supervised | The separate model before playing the game |
| Reversed | The first designer again with each whole option moved to its mirror position |
| Local | The same rule fitted to neighboring tooth triples |

Both neural training groups saw the same shuffled practice drawings. Use all 480 test questions in their original order. Look up duplicates by the full oriented 16-cut drawing. Measure each distinct wheel once in each traversal. Include the repeating wheel as a separate control, never in the score. Prior to the fine runs, recover the inputs and the original 20 fs scores from the registered decisions and launch records.

## Compare work on the same starts

Use the full indexed contact field, 128 starts and five brakes from 650 through 1,200 pN nm. Each start must pass all five brakes at **both 5 and 1.25 fs** to earn any credit. Give a common pass the average of its two work credits. Keep half units until after averaging. Divide by all 128 starts. Repeat in reverse traversal order on the same Spark and require identical physical records.

Subtract Ordinary from Separate for each drawing and average the 480 differences. Use 20,000 paired resamples with NumPy default_rng and seed 270102811. For each draw, take four drawings with replacement within each of the 120 site pairs in order. Keep the scores of all six methods together. Report sorted ranks 500 and 19,501, counting from one. A lead survives if both the mean and the lower endpoint are positive.

Report work on common starts separately from gains and losses of starts. Also check which of the original head-to-head decisions change direction. Keep all secondary contrasts descriptive. Two smaller steps can expose a sensitivity to the integrator. They still use the same rigid contact approximation.

## Reproduce the calculation

Use the same indexed contact fields as [Reward Steps](reward-steps.md#recover-the-training-measurements). The [planner](../src/atompile/marker_refinement.py) links each physical decision to its 20 fs work, then recovers the original 480 paired differences. The [runner](../scripts/workshop/marker_refinement.py) takes one list and a separate work directory.

```sh
export PYTHONPATH=src
tool=scripts/workshop/marker_refinement.py
python "$tool" confirm
PLAN=$(python -c 'from pathlib import Path; from atompile.fetch import digest; print(digest(Path("reports/marker-refinement-plan.json")))')
for phase in measure repeat verify
do
    python "$tool" "$phase" --plan "$PLAN" --fields "$FIELDS" --root "$WORK" --workers 3 || exit 1
done
```

For a fresh run with empty report paths, use `plan` before `confirm` and `record` before `verify`. The simulation can resume after `--limit` new wheels. Finish the first traversal before starting the second.

To replay the comparison from the public reports, set `RESULT` to the SHA-256 of `reports/marker-refinement.json` and run `python "$tool" check --plan "$PLAN" --sha256 "$RESULT"`. This needs neither a model nor the simulation directories. Read the rows of `against.ordinary.transitions` as the old outcomes and the columns as the new outcomes. Both axes count losses, ties and wins for Separate in that order.

## How much work do the decisions share?

The [frozen roster](../reports/marker-refinement-plan.json) contains 1,406 distinct answers for 2,880 decisions. All six chose the same wheel on 11 drawings. There were two distinct choices on 143 drawings, three on 211, four on 99 and five on 16. Adding the control yields 1,800,960 launches per traversal.

Separate agreed with Ordinary 83 times, with Fixed 419 times, with Supervised 312 times, with its Reversed version 330 times and with Local 121 times. We checked these counts from the original submissions and rebuilt the coarse scores of all six methods from the recorded per-start work.
