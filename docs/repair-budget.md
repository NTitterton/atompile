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

## How much did another attempt buy?

**With the same 128 launches, self-play increased its verified repairs from 193 to 488.** Of the extra 295 repairs, 112 came on the second proposal and 85 on the third. The best team at 128 calls used the margin designer and ridge tester. It verified 526 repairs, covering exactly half of the 1,052 drafts with a possible strict improvement.

The [comparison](../reports/repair-budget.json) counts every draft once at each budget. Single gives the first edit all 128 calls. The other columns allow early rejection and another attempt. The last two columns are averages per draft under the 128-call limit, including drafts left unchanged.

| Team | Single | 128 | 256 | 512 | Attempts | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 53 | 60 | 147 | 369 | 3.73 | 127.47 |
| Neighbors | 124 | 396 | 1,008 | 1,052 | 26.06 | 120.23 |
| Margin | 203 | 491 | 992 | 1,051 | 20.07 | 121.80 |
| Ridge | 203 | **526** | 1,008 | 1,052 | 22.25 | 119.31 |
| Adjacent | 203 | 498 | 1,006 | 1,051 | 22.07 | 119.40 |
| Supervised | 190 | 485 | 1,000 | 1,051 | 19.83 | 122.28 |
| Fixed | 190 | 491 | 993 | 1,050 | 19.70 | 121.97 |
| League | 193 | 488 | 987 | 1,051 | 19.66 | 122.05 |
| League–Ridge | 193 | 518 | **1,013** | 1,052 | 22.32 | 119.36 |
| League–Adjacent | 193 | 509 | 1,009 | 1,051 | 22.11 | 119.41 |
| Margin–League | 203 | 485 | 985 | 1,051 | 19.57 | 121.97 |

At 128 calls, League and Ridge succeeded together on 438 drafts. League alone succeeded on 50 and Ridge alone on 88. Across all 2,048 drafts, League trailed by **1.86 percentage points** with a paired 95% bootstrap interval of −3.03 to −0.73 points. Keeping the League designer and changing just its tester to ridge closed 30 of the 38 repairs in this gap. These crossings are exploratory. Strong early rejection lets the same designer try more alternatives.

At this budget, checking for a gain last tied the historical schedule in the number of repairs for every team. Seeking a gain first reduced League to 417 repairs and Ridge to 444. With 256 calls the timing mattered even when comparing the first two schedules. League reached 987 with historical timing and 965 with gains last.

### A repair on the final call

[Play this draft in the offline gallery](../site/README.md#one-more-start). Pause after any call to check the edit, change the view or save the evidence so far. You can also try your own test order.

Start at zero-based draft 421, `3122111001112221`. It passed 112 of 128 launches. Here is what the League team saw.

1. Edit 27 failed at start 116 on call 14. Discard it.
2. Edit 21 failed at start 21 on the very next call. Discard it.
3. Edit 30 changed tooth 10 from 1 to 0, giving `3122111001012221`. Start 21 passed on call 16. Start 125 changed from failure to success on call 47. That left more working starts to check.
4. The final outstanding pass was start 64. Its success on **call 128** completed the proof. One fewer call would have left the gear unchanged.

The complete screen shows a second gain at start 14. The player never queried it. That extra success was unnecessary for credit.

### Recount the calls

The [standalone judge](../examples/benchmark/one_sweep.py) also accepts [online moves or a saved game](../examples/benchmark/README.md#one-more-start). Try an agent with just the two public files and the Python standard library.

Both processing orders agreed. A separate bit-by-bit reader checked all **2,734,624** billed calls across the eleven teams against the original 12,582,912 outcomes for the alternative drawings. Reproduce this check with the variables above.

```sh
grade=3b259eeef7894ccc26decec842bfd25ff5a010e92ddad9d2af95ef366b0fa17b
python "$tool" recount --orders "$orders" --grade "$grade"
```

In the [compressed transcripts](../reports/repair-budget.json.gz), decode each team's `queries` from base64 as 2,048 rows of 128 unsigned little-endian 16-bit integers. Skip padding 65,535. Each observed call is `2 * (128 * edit + start) + passed`. The separate `full` array stores four signed little-endian 16-bit integers per draft for the unrestricted run. They give the cost, edit, recovered start and number of attempts.

## Were these the same gains on the fine grid?

**Only two of 13 distinct repairs recovered their original gain and preserved every working start at both shorter steps.** We checked the first 32 drafts. Each team spent up to 128 calls at 20 fs and kept the resulting decisions. Its first observed gain had to survive at 5 and 1.25 fs on the finer contact grid. We also counted strict improvements with any new gain on each grid.

The 11 teams made 59 choices with just 13 distinct draft, edit and gain combinations. The [per-edit results](../reports/repair-budget-steps.json) list the changed starts. Teams with identical choices share a row below.

| Team | Repairs at 20 fs | Strict at 5 fs | Strict at 1.25 fs | Same gain at both with no losses |
| --- | ---: | ---: | ---: | ---: |
| Base | 1 | 0 | 0 | 0 |
| Neighbors | 5 | 1 | 1 | 1 |
| Margin, Ridge, Adjacent, Margin–League | 5 | 2 | 1 | 0 |
| Supervised | 7 | 3 | 2 | 1 |
| Fixed, League–Ridge | 7 | 2 | 1 | 0 |
| League, League–Adjacent | 6 | 2 | 1 | 0 |

Three distinct edits were strict improvements on **both** shorter steps.

- Neighbors changed draft 1 to `2232231133110210` with edit 36. It recovered start 93 and five other starts in common across the shorter steps.
- Supervised changed draft 24 to `2222030113112003` with edit 12. Starts 45, 76 and 125 worked at both steps after the change, including the original gain at 125.
- Several teams changed draft 2 to `0331102130133203` with edit 21. They recovered start 109 at 20 fs. The only gain at either shorter step was 101. This is an improvement under all three tests, yet the original demonstration failed to transfer.

These checks show why a simulated proof needs a specified numerical setting. The key question is whether **the same launch** improves. The 32 drafts are a small subset, and the team choices overlap heavily.

```sh
refinement=c709533d67f46ae836b26100460d768c8fe137f40a663401ef097bb7f6c6a175
python "$tool" finer --verify --orders "$orders" --grade "$grade" --refinement "$refinement"
```

[Shared Gains](shared-gains.md) counts improvements among all 1,536 edits on these 32 gears and takes every edit that improves at all three field settings through direct contact.
