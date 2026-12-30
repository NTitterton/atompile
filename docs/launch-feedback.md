# Does GPT-OSS use the launch report?

On **60 of 128** new drawings, the [Launch Repair ensemble](launch-repair.md#how-often-did-the-designers-agree) chose action 31. This changes tooth 10, counting from zero, to the middle of its three legal alternatives. A position preference can work if the same tooth often causes trouble. It does not show whether the player uses the report of which starts failed.

The [diagnostic plan](../configs/launch-feedback.json) came **after seeing the submitted actions**. The launch simulations had started. We had not seen their outcomes. Nothing here revises the original players, the primary comparison against the training table or the AtomBench tasks.

## Fix the index or break its link to the drawing

1. Always choose index 31. This control uses the most frequent ensemble choice on the 128 evaluation drafts.
2. Always choose one index learned from training. Maximize total additional starts after fallback on the 512 training drafts. Retain the first index in a tie.
3. Give each draft a uniformly reassigned action from the same player's 128 submissions. Take the exact mean over permutations. Each index still occurs just as often. Only its relationship to a particular drawing is lost. This control allows the legal digit to depend on the original cut at that position.

For the third comparison, one draft's expected gain is the sum of its gains for 48 actions, each multiplied by the fraction of submissions choosing that action. Under a uniform permutation each of the 128 entries is equally likely at each position. The mean of these expectations is exact even though the action assignments are dependent. Compare each player to its own frequencies. Keeping a useful link to the drawing could reflect the original digits, the launch feedback or both.

## Change the evidence but keep the drawing

Change only the 128 pass bits. Keep the original options, prompts, order, batches, model and decision rule. A trained designer uses its score relative to GPT-OSS on that same altered input. Each decision still costs one attempt. Grade the chosen repair against the **real** outcomes at the 20 fs screening step.

| Feedback | What changes? | What is preserved? |
| --- | --- | --- |
| Next drawing | Borrow the complete report from the next of 128 drafts, wrapping at the end | Set of measured reports |
| Opposite openings | Shift each row by eight positions | Passes within each of the eight starting conditions |
| All pass | Set every flag to one | Length, formatting and cut digits |

Load GPT-OSS-120B twice for each check. The 16 familiar examples at the end retain their original inputs. Require their readouts to agree with the original run and exclude them from the comparisons. Keep all three training seeds together within each new drawing.

A changed choice tells us the input affected the decision. A lost gain tells us that change mattered under this simulator. One permutation provides one comparison, and fictitious reports may be unfamiliar. These checks cannot prove the system has learned the dynamics of the gear.

## Check the inputs

The two constant rules landed on the **same index, 31**. It earned 1,016 additional starts on the 512 training drafts with fallback. The runner reports both rules to make the duplication visible. Never count them as independent wins. Shifting the openings changes 2,844 of 16,384 displayed bits. Showing all passes changes 2,912. Both changes affect every new draft.

Use the [Launch Repair setup](launch-repair.md#submit-without-any-new-repair-labels). Supply the original training directory as `MODELS`, the local checkpoints as `CHECKPOINTS` and an empty directory as `RUNS`. For a new run, keep the feedback outputs in `reports/` separate from a previous run. The original choices are required. The altered examples read only the draft outcomes and earlier training data.

```sh
run=scripts/workshop/launch_feedback.py
python "$run" validate --checkpoints "$CHECKPOINTS"
for pass in 1 2
do
    for input in next opposite ones
    do
        python "$run" predict --checkpoints "$CHECKPOINTS" --models "$MODELS" \
            --control "$input" --pass-number "$pass" --root "$RUNS"
    done
done
for mode in record verify
do
    python "$run" "$mode" --checkpoints "$CHECKPOINTS" --root "$RUNS"
done
```

Use the following commands to replay the public choices on CPU once the scores are available. The second reads the separate Launch Repair simulation results. Run `score` in place of `rescore` when creating the first report.

```sh
choices=$(sha256sum reports/launch-feedback.json | cut -d' ' -f1)
main=$(sha256sum reports/launch-repair.json | cut -d' ' -f1)
python scripts/workshop/launch_feedback.py check --picks "$choices"
python scripts/workshop/launch_feedback.py rescore --picks "$choices" --main "$main"
```

## Did changing the launch report change the proposal?

**Yes.** Replacing every failed start with a pass changed the ensemble’s proposed edit on 42 of 128 drafts. Shifting the successes within each launch condition changed 32 proposals. Lending each drawing its neighbor’s report changed 35. The engineering table always chose the same edit for a given draft because it never reads the launch report.

| Report | Flags changed out of 16,384 | Base changes /128 | Self-play changes /128 by seed | Ensemble changes /128 | Ensemble chose 31 |
| --- | ---: | ---: | --- | ---: | ---: |
| Real | 0 | 0 | 0, 0, 0 | 0 | 60 |
| Next drawing | 2,750 | 92 | 41, 78, 18 | 35 | 73 |
| Opposite openings | 2,844 | 100 | 44, 68, 27 | 32 | 68 |
| All pass | 2,912 | 99 | 46, 82, 34 | 42 | 72 |

The [choices](../reports/launch-feedback.json) came from two runs of each intervention on the Spark. The [raw scores](../reports/launch-feedback.json.gz) matched within each repeat. The original report reduced the frequency of action 31 relative to all three alterations. The base model changed its decisions more often. The separate grading step checks whether reading the correct report earns more starts.
