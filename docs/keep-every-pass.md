# Does asking the model to protect every start help?

[Protected Starts](protected-starts.md) changed what earned a reward. It reused the training prompts from [Launch Repair](launch-repair.md), which still ask for more working starts. That wording would allow an edit that fixes two failures and breaks one working start. The strict grader rejects it.

This follow-up changes two sentences at inference. Both forms carry the same sixteen cuts and 128 launch results. Neither shows a candidate outcome. We chose the new text by meaning and token count, before seeing any replacement measurements.

| In the training text | In the explicit instruction |
| --- | --- |
| Keep the change only for more passing starts. | Keep every pass and fix a failed start. |
| Increase total passes. | Allow no losses. |

All 2,048 questions have exactly 357 tokens after adding the 17 query markers. Only ten tokens change, at zero-based positions 83–89 and 278–280. This leaves every observation and marker in the same position. The [encoder check](../src/nanollm/workshop/repair_instruction.py) verifies all token positions and allowed digit continuations before inference.

## What counts as evidence?

The [protocol](../configs/keep-every-pass.json) keeps the original inputs and fitted estimates. Use fixed weights and the original order of microbatches. Record the four groups of 512 in opposite group orders and require identical hidden states and all 1,769,472 raw output scores between passes. Each player gets one choice on each gear. The rules based only on geometry and launch statistics cannot read either sentence.

The primary contrast here is the change in strict wins for the protected self-play ensemble on the real reports. Count gears on which only one instruction produced a win. Divide the difference between those two counts by all 2,048 gears. Report a paired 95% interval over 10,000 bootstrap samples of whole drafts. The frozen base, the earlier centered self-play policy, supervised training and the uniform tester are descriptive comparisons. The [original experiment](protected-starts.md#make-one-promise) keeps its own primary comparison.

A wording effect would show sensitivity to this pair of instructions. It would not establish whether the model can follow arbitrary task descriptions or design a different machine family. All outcomes are from the same 20 fs rigid-body screen.

## How often did the new words change a choice?

The protected self-play ensemble changed **364 of 2,048** decisions when we asked it to keep every working start. Its new choices differed from the fixed statistical prior on 790 drafts. Changing the requested goal changed what the model did. Whether the new choices worked better is a separate test.

| Player | Different from its original choice | Different from the fixed prior |
| --- | ---: | ---: |
| Base | 1,362 | 2,000 |
| Earlier centered league | 257 | 2,033 |
| Protected supervision | 111 | 308 |
| Uniform opponent | 387 | 774 |
| Protected self-play | 364 | 790 |

The [choices](../reports/keep-every-pass.json) and [raw scores](../reports/keep-every-pass.json.gz) cover only the real reports. The independent GPU passes took 1,651 and 1,685 seconds of recorded inference time on the Spark and reproduced all 1,769,472 scores. The simulator ran separately during inference. We published these decisions before reading the alternative grades.

## Did the explicit instruction help?

The protected league finished at **152 wins with either instruction**. Explicitly asking it to preserve every pass gained 21 wins and lost another 21. The paired difference is zero with a 95% interval of −0.63 to +0.63 percentage points. We see a change in decisions without a gain in this test.

| Player | Original wins | Explicit wins | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Base | 57 | 56 | 40 | 41 |
| Earlier centered league | 115 | 109 | 10 | 16 |
| Protected supervision | 178 | 178 | 4 | 4 |
| Uniform opponent | 151 | 156 | 24 | 19 |
| Protected self-play | 152 | 152 | 21 | 21 |

Each column of wins is out of 2,048. The [paired grades](../reports/keep-every-pass-result.json) reuse the same 98,304 measured alternatives. The other rows are descriptive. The same total can hide different outcomes for individual machines.

## Repeat the comparison

Follow the [protected training and input preparation](protected-starts.md#repeat-the-experiment). Use a fresh directory `TEXT`. Set `NET` to the previous centered weights, `TRAINED` to the protected ones and `CK` to the checkpoint root. Use `record` before `verify` and `grade` before `regrade` only when creating new records.

```sh
script=scripts/workshop/repair_instruction.py
instruction() {
    python "$script" "$@" --checkpoints "$CK"
}
instruction tokens
instruction predict --reference "$NET" --models "$TRAINED" --output "$TEXT/first"
instruction predict --reference "$NET" --models "$TRAINED" --output "$TEXT/repeat" --reverse
instruction verify --output "$TEXT/first" --repeat "$TEXT/repeat"
CHOICES=$(protected_digest reports/keep-every-pass.json)
instruction check --picks "$CHOICES"
```

Publish the new proposals before inspecting the replacement results for this comparison. Wait for the [original grades](protected-starts.md#repeat-the-experiment), which supply the digest `GRADE`. The [paired reader](../src/atompile/repair_instruction.py) verifies that the old scores match before reporting the new ones. The last two checks need no GPU.

```sh
instruction regrade --picks "$CHOICES" --grade "$GRADE"
```
