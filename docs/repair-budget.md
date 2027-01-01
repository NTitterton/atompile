# How many repairs can one launch sweep verify?

A wheel passes 100 of its 128 starts. One way to spend another 128 simulations is to try one edit and rerun every start. But suppose the first two edits break on their first tests. A third could retain all 100 passes and recover a failure. We could know that after just **103 calls**, leaving 25 unused.

[Repair Budget](../configs/repair-budget.json) gives every player the same original machine and its launch results. A call reveals one bit for one edited gear at one start. Finding a gain is only half the job. **Every previous pass has to be checked on that same edit.** If time runs out, keep the original.

This is a retrospective experiment on [One Inspection](one-inspection.md). Its published results already told us which methods often find damaging edits. The [new ranking record](../reports/repair-orders.json) fixes the order of the second and later choices before grading the new search policies. There is no additional language model training. No edited outcome enters the rankings. These results do not extend the blind test set.

## What does a call buy?

Each of 2,048 original drawings has three possible changes per tooth and 16 teeth. For each of the 48 alternatives, the original study measured 16 openings under eight combinations of motor, direction and starting speed. The full screen has 6,144 outcomes per draft. It uses the 20 fs contact field. The original and edited pass thresholds are identical.

The main budget is **128 new launches per draft**. Count the fraction of all 2,048 drafts with a verified improvement. The original 128 observations are already available and excluded from the bill. Each team pays for its own requests, including those that other teams make too. A simulated launch counts as one even if it ends early. Model inference cost and wall time are separate from this count. The archive lets us simulate the information available to an online player without issuing the same physical jobs again.

1. Try the edits in order. Each team fixes its rankings before receiving any answers.
2. Within an edit, test the original successes in decreasing order of estimated risk. A single loss rejects the edit.
3. Insert a search for a new success among the old failures. Try the most promising first. Stop this part after the first gain. If they all fail, reject the edit immediately.
4. Return the first edit that gains a start and loses none. Record which failure it recovered first. If 128 calls pass without a proof, no change earns credit. The 128th answer counts.

The one-edit comparison gives the same designer its first choice and all 128 calls. Any success there must also succeed with early stopping. We also report what happens at 256, 512, 1,024 and 6,144 calls. At 6,144, every ordering must recover all 1,052 drafts with an available improvement.

## When do we look for a gain?

All players use the same [historical recovery table](../src/atompile/inspection_rules.py). Take the estimated chances of recovering each failed launch, in descending order. Multiply their failure probabilities to get `q`, the estimated chance none work. Add the probabilities of reaching the first test, second test and so on to get the expected cost `c` of the whole block.

For example, with two recovery chances of 50% and 20%, the chance of no gain is 40% and the expected number of calls is 1.5. For a working launch with loss probability `p`, checking it first costs `1 + (1 − p)c` in expectation. Checking the recovery block first costs `c + (1 − q)`. The working launch goes first if `p × c ≥ q`.

Count how many working launches clear this threshold using the historical margin table. The tester chooses **which** working launches to check in those slots. Then check for a gain and, if successful, finish the working launches. Independence is a scheduling assumption. Actual pass flags determine every score. The other schedules put the recovery block first or last.

## Which decisions came from the model?

The [reconstruction](../src/atompile/repair_orders.py) uses original, unshifted readouts. The **main comparison** pits the self-play designer and tester against the margin designer with the ridge tester. We resample whole drafts 10,000 times with the [One Inspection bootstrap](../src/atompile/inspection_results.py). The interval describes variation across gears for these fixed policies.

| Team | Designer | Tester |
| --- | --- | --- |
| Base | GPT-OSS digit scores | Same, restricted to original passes |
| Neighbors | Predicted net gain from geometry | Ridge |
| Margin | Estimated chance of a strict gain | Historical risk with reserve |
| Ridge | Margin | Margin risk with ridge correction |
| Adjacent | Margin | [Neighboring digits and ridge](tooth-context.md) |
| Supervised | Supervised GPT-OSS | Supervised GPT-OSS |
| Fixed | GPT-OSS against a fixed opponent | Same training regime |
| League | Self-play GPT-OSS | Self-play GPT-OSS |
| League–Ridge | Self-play GPT-OSS | Ridge |
| League–Adjacent | Self-play GPT-OSS | Neighboring digits and ridge |
| Margin–League | Margin | Self-play GPT-OSS |

The learned players add corrections to the historical scores. Average their three seed log probabilities and break ties by lower action index. Every first edit and every top-ranked inspection must match its original nomination. The players differ in their ordering, with the same stopping conditions, per-call feedback and budget.

## Check the evidence

Use the [research environment](../AGENTS.md#checks) with one numerical worker. The ordering stage only needs prior training data, the original gears and their saved scores.

```sh
tool=scripts/workshop/repair_budget.py
python "$tool" orders --verify
orders=bbbdaea0bf8ffe568485f903c6b0ac04e75835bf89c6c50ae77e9aecba4d5e34
python "$tool" grade --verify --orders "$orders"
```

Omit `--verify` to create a new file in an empty destination. The second run reverses the order of the blocks. The [scorer](../src/atompile/repair_budget.py) compares a one-call-at-a-time implementation with a separate calculation of the stopping costs. A third reader checks that every observed bit matches the saved masks and that no candidate was accepted early, abandoned while viable or tested again after rejection.

For the first 32 drafts, check the same coarse repairs at 5 and 1.25 fs. At each step every original pass on that grid must survive, and the **first observed gain** must still turn a failure into a pass. A different gain can count as a strict improvement without confirming the original finding. These are two more numerical checks of the same contact-field model.
