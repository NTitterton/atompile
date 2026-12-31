# Does the adversary need to learn?

The [three protected testers](protected-starts.md#what-happened-during-training) all favored the same challenge on every training example. Their top choice was the reverse moving start under torque. Would training against just that condition do as well?

This [secondary experiment](../configs/one-challenge.json) shares the 2,048 drawings and all 48 measured alternatives per draft with Protected Starts. We chose the condition from training predictions before the held-out choices or grades. The original comparison between the model and its prior stands on its own.

## Train against one challenge

Start with each of the three supervised GPT-OSS-120B adapters. Replay the six-epoch continuation against a uniform tester. Check the training scores and weights against the previous run. From the same supervised starting point, run the same optimizer and present the same drafts in the same order. This time, feed it eight copies of the payoff for condition 5. Averaging these gives exactly the reward against the fixed challenger.

A strict success is still worth one point and requires preserving every previously passing start. The penalty of half a point now always applies if a reverse moving torque start is lost anywhere among the 16 positions. The reverse drive can expose a weakness even on a proposal with many new passes.

## Separate the effect on the designer from the choice of challenge

1. Compare actual edits. Require two passes of predictions to agree, then record the fixed tester’s designer choices before measuring alternatives. Count how many drafts a designer improves without losses in the 20 fs estimate. The main contrast here is learned tester minus fixed tester. Report fixed tester minus uniform as a control.
2. Hold the designer fixed. Use only the proposals from the original learned-tester branch. For each draft, mark which of the eight challenges would catch at least one broken start. Estimate how often each tester would catch a loss. Compare the learned distribution with its global average across drafts, then with a fixed challenge and with a uniform draw. A single most likely choice can hide differences in the other probabilities.

Keep the same numerical settings and the [same paired resampling by initial drawing](protected-starts.md#make-one-promise). This comparison is specific to the S8 and H16 simulations. It cannot tell us how a challenger would transfer to other gears.

## Did we reproduce the original training?

**Yes for all three seeds.** The Spark repeated the 576 updates of the uniform-opponent branches. Each intermediate batch of scores, final weight tensor and final set of policy logits matched the corresponding protected run. We then ran 576 other updates from the same supervised weights, challenging only reverse motion under torque. The two sets of continuations took 235.97 seconds together. A separate CPU pass reproduced the fixed tester's average losses to within 5.56 × 10⁻¹⁷.

| Seed | Uniform tester | Fixed challenge | Learned tester |
| --- | --- | --- | --- |
| 2731503 | 63 | 67 | 66 |
| 2731504 | 66 | 64 | 65 |
| 2731505 | 66 | 63 | 65 |

The numbers are **training drafts repaired without a loss**, out of 512. All three methods stayed close. The [fixed opponent](../reports/one-challenge-fit.json) changed between 221 and 230 of the prior's proposals, so it could choose very different repairs while matching the total. See also the [two earlier branches](../reports/protected-fit.json).

## How often did the designer change its mind?

On **132 of 2,048 new drafts** the fixed challenger and the learned tester led to different first repairs. They agreed on the remaining 1,916. Training against one challenge also changed 208 decisions relative to a uniform tester and 860 relative to the conditional estimate without the language model.

These are [proposals](../reports/one-challenge-choices.json) made before evaluating any of the replacements. Two Spark passes visited the four groups in opposite orders. All three fixed-opponent adapters produced identical [scores](../reports/one-challenge-choices.json.gz) across the two passes. Every frozen observation and base score matched [Protected Starts](protected-starts.md). The number of different repairs limits how many drafts could separate two designers, but says nothing about which choices will hold up.

## Did learning a challenger help?

**Two more wins in 2,048 attempts.** Training against a learned challenger produced 152 repairs that kept every working start. The fixed challenger produced 150 and the uniform challenger 151. The learned and fixed designers shared 143 wins. The former gained nine and gave up seven. That difference amounts to +0.10 percentage points with a paired 95% interval of −0.29 to +0.49. We cannot separate their performance on this test.

When the designer stays fixed, a challenger gets one chance to detect a broken start. The table gives the [expected fraction of all 2,048 designs flagged](../reports/one-challenge.json), including designs that have no broken start.

| Challenger against the learned designer | Detection rate |
| --- | ---: |
| Uniform random condition | 22.74% |
| Same average learned probabilities for every drawing | 57.02% |
| Probabilities learned for this drawing | 57.05% |
| Always reverse moving torque | **62.99%** |
| Choose after seeing all failures | 91.60% |

The learned tester assigned the largest probability to reverse moving torque on **every** drawing. It put 75.17% of its probability there on average. That one challenge caught 1,290 drawings. Conditioning the probabilities on each draft added just 0.026 percentage points over reusing the average distribution. This tester learned where to look in general. We found little evidence it adapted the test to individual drawings.

## Fit and replay the fixed opponent

Follow the [Protected Starts training setup](protected-starts.md#reproduce-the-protected-training-run). Keep the original activations and training directory. Set `FIXED` to a new output directory. To reproduce the control use the same checkpoint, CUDA stack, model code and batch order.

```sh
task=scripts/workshop/one_challenge.py
python "$task" fit --reference "$TRAINED" --cache "$CACHE" --checkpoints "$CK" --output "$FIXED"
python "$task" verify --reference "$TRAINED" --checkpoints "$CK" --output "$FIXED"
```

Use `record` before `verify` for a fresh fit report. The [checker](../src/nanollm/workshop/one_challenge.py) compares the initial scores on the first batch and reconstructs every loss of the new run on CPU. The [gradient check](../tests/test_one_challenge.py) separately compares the replacement reward and its gradient against a direct calculation for condition 5.

## Compare the same proposals

Use the two-pass [Protected Starts](protected-starts.md) submissions and the new fit. `PLAN`, `START`, `PRIMARY` and `CONTROL` are the SHA-256 digests of `reports/protected-drawings.json`, `reports/protected-initial.json`, `reports/protected-choices.json` and `reports/one-challenge-fit.json`. Choose two new output folders in `FIRST` and `SECOND`.

```sh
challenge() {
    python scripts/workshop/challenge_play.py "$@" --plan "$PLAN" --observed "$START" --primary "$PRIMARY" --fixed "$CONTROL"
}
challenge predict --models "$FIXED" --checkpoints "$CK" --output "$FIRST"
challenge predict --models "$FIXED" --checkpoints "$CK" --output "$SECOND" --reverse
challenge verify --output "$FIRST" --repeat "$SECOND"
```

Use `record` before `verify` to create a submission. The [runner](../src/nanollm/workshop/challenge_play.py) requires the same prompt tokens, prefix activation digests and frozen logits as Protected Starts. To check a saved submission on CPU, set `PICKS` to the SHA-256 of `reports/one-challenge-choices.json` and run `challenge check --picks "$PICKS"`.

After the primary study, set `GRADE` to the SHA-256 of `reports/protected-starts.json` and run `challenge regrade --picks "$PICKS" --score "$GRADE"`. Use `grade` first for a fresh report. The scorer verifies the shared controls and reads the original 128-bit launch results.
