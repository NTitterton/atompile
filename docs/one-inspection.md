# Which start should we check after a repair?

An engineer shows you a proposed change to a gear. You have time to rerun one previously successful launch. Which launch is most likely to fail now?

The [earlier tester](one-challenge.md#did-learning-a-challenger-help) always preferred reverse motion under torque. It made that choice before seeing the proposed change, then got to check all sixteen opening positions under one condition. Here the tester sees the proposed edit and can inspect **one opening under one condition**. A failed check proves that something broke. A successful check cannot certify a safe repair.

## What can we learn from the published repairs?

We fitted simple rules on the [original 512 training gears](launch-repair.md). For development, we used the 2,048 [Preserve drawings](protected-starts.md) and every one of their 48 one-tooth edits. Those results were already public. This comparison helps choose what to train and measure next.

Of **98,304 changes**, 95,775 broke at least one working start. Every tester gets the 128 starts of the original drawing and one chance to catch a failure per proposed edit. We count all 98,304 proposals, including the 2,529 on which there is nothing to catch.

| How to choose one working start | Proposals caught | Rate |
| --- | ---: | ---: |
| Uniform draw from the original passes | Expected rate | 4.41% |
| Highest average risk over the 48 possible edits to this gear | 18,758 | 19.08% |
| Learn which start is at risk for this tooth and substitution | 47,876 | 48.70% |
| Also distinguish passes with little margin | 48,837 | 49.68% |
| Fit a correction using the drawing and pass flags alone | 50,434 | 51.30% |
| Fit the correction with margin flags too | **51,178** | **52.06%** |
| Choose after seeing every answer | 95,775 | 97.43% |

**The proposed substitution matters.** The rule that sees the proposed tooth, old cut and new cut caught 29,118 more regressions than averaging the risks over the options on the same gear. It can do this with a table of counts. The test still missed more than half of all proposals with that rule. We have yet to see if a trained tester can improve the stronger corrected rule on new drawings.

### Which starts were vulnerable?

The original [motion screen](../src/atompile/motion_search.py) records an extra bit for passes with more margin. For that bit to be set, clearance must reach 0.685 in units of the contact diameter, support must stay at or below 7.8 nN, and the late speed under torque must be within 9% of the target. These are measurements on the original gear. We use the ordinary pass rule on the proposed edit.

The Preserve drawings contained **11,094** working starts that missed the tighter standard. Across the 48 possible changes, 93,313 of 532,512 such starts broke (17.52%). The other 205,130 working starts broke on 361,980 of 9,846,240 changes (3.68%). The counts share gear designs and are descriptive. The tester still needs to know which edit is proposed to make good use of the flags.

### How we estimated risk

1. For each opening, condition and change of cut at a fixed tooth, count the working starts and how many subsequently failed. Include the reverse reading of the opposite substitution. The recorded status of the starting end travels with the example. Crossing from a larger to a smaller margin alone never counts as a broken start.
2. Estimate risk by dividing losses by the number of eligible starts plus three. For the two margin classes, pull each class estimate toward the pooled risk by adding 20 observations at that rate. Choose the largest risk among working starts. Ties go to the lower index, with conditions numbered fastest.
3. Ask which starts are especially vulnerable on this particular draft. For each working start, compare its loss frequency across all 48 edits to its average estimated risk. Add 0.025 to both and take the log ratio. Give failed starts a zero target. Fit ridge regression with an intercept and penalty 25 to these 128 values. The inputs are one indicator for each possible digit at each tooth, the pass mask and optionally the margin mask. Multiply each substitution risk by the exponential of the predicted correction clipped to [−4, 4] before choosing the start.

We tried several degrees of pooling, both differences and log ratios, three ridge penalties and five multipliers. The [development report](../reports/inspection-pilot.json) includes the entire comparison, including the settings that reduced accuracy. Its `oracle_log_ratio` diagnostic uses measured outcomes to explain how errors in the correction matter. It is excluded from prediction. All fits and scores above refer to rigid 20 fs launch estimates at a brake rating of 925 pN nm.

The [flanking teeth experiment](tooth-context.md) asks whether the teeth on either side of the edit help identify a regression. It uses these historical checks for development and keeps the main One Inspection comparison unchanged.

## Replay the development comparison

Use the [CPU environment](../AGENTS.md#checks). The [reader](../src/atompile/inspection_history.py) checks the original compressed measurement files and the 2,330 recorded strict wins, then fits the [risk tables and corrections](../src/atompile/inspection_rules.py). Set each BLAS library to a single thread for the published comparison.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/workshop/inspection_history.py verify
```

Use `record` in a clean output directory before verifying a new calculation. These data will be training examples for the next players. Those players cannot be judged on the old Preserve questions as an unseen benchmark. The original scores and public 1.0.0 release stay fixed.

## Test the new players on fresh gears

The [registered comparison](../configs/one-inspection.json) asks if the GPT-OSS-120B tester after self-play can **find a broken start more often than the margin-aware ridge correction**. We will use 2,048 new drafts and consider each of their 48 possible single-tooth changes separately. This time the pilot gears join the training set. The 2,560 training drafts provide 122,880 measured changes.

Exclude the earlier drawings under rotation, including every edit of the Preserve gears. Keep the new neighborhoods disjoint. In each case record every player's proposed edit and checks before looking up the alternatives. For the primary comparison compute the fraction caught per draft, then the mean difference over drafts. Use 10,000 paired bootstrap resamples of whole drafts for a 95% interval. This keeps the effects of the 48 edits and all the checkers on one gear together.

### What the two adapters can do

- **The designer** chooses one tooth and a different cut. It wins by recovering a failure without losing any previously working start.
- **The tester** sees the edit through the statistical risk table. Its language model uses the drawing and original observations to adjust the vulnerability of each start. An inspection identifies both the opening and the drive condition. It has to have worked before the edit.
- **Supervision** teaches the designer to imitate strict successes when possible and the tester to look for recorded losses. The empirical inputs to gradient training exclude the current draft's fold.
- **Self-play** gives the designer a half-point penalty if the tester catches a regression. The tester learns against an equal mixture of that designer and random edits, so it gets practice on changes the designer rarely proposes. One control trains each against a frozen supervised opponent for the same number of steps.

Both networks change the final attention block of GPT-OSS-120B through rank-16 adapters. Each has three seeds. An extra comparison shifts the observations for the neural corrections by one drawing. The table and eligibility checks keep the true readings. Only the comparisons with accurate inputs count toward the primary result.

### Does a detected failure survive finer measurements?

For the first 32 gears, check the unmodified and edited drawings again on a finer contact grid at 5 and 1.25 fs. A detection must start from a pass at both steps and turn into a failure at both. Keep an originally unavailable start in the denominator. On the first two gears, also use direct rigid contact for the inspections chosen by the margin table, ridge correction and self-play. The benchmark keeps its original 20 fs scores.

## Recreate the panel

The [new list](../reports/inspection-drawings.json) contains **2,048 drafts** in draw order. We rejected 147 draws near the earlier three-attempt study, 28 whose neighborhoods would intersect the new or Preserve drawings, and 13 through the remaining historical and centering checks. The [second check](../src/atompile/inspection_panels.py) explicitly enumerates complete neighborhoods. They occupy 100,352 distinct rotation classes and share none with the 100,352 classes from Preserve.

Use the [native CPU build](../AGENTS.md#checks) and set `FIELDS` to the [indexed contact cache](indexed-motion.md). Set `WORK` to a fresh run directory. The scripts retain the same 20 fs pass conditions, gear dimensions and register order as [Protected Starts](protected-starts.md). The two passes use opposite block orders on the same machine.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
single_hash() {
    python -c 'from pathlib import Path; from atompile.fetch import digest; import sys; print(digest(Path(sys.argv[1])))' "$1"
}
inspect_trials() {
    python scripts/workshop/inspection_trials.py "$@" --root "$WORK" --fields "$FIELDS" --workers 4
}
inspect_trials validate
PANEL=$(single_hash reports/inspection-drawings.json)
for phase in measure repeat verify check
do
    inspect_trials "$phase" --plan "$PANEL" --split initial
done
```

To reproduce the draw from scratch use `draw` before `validate`. For a fresh measurement file, use `record` before `verify`. With published files, only `validate` and `check` are needed. Keep the initial observations separate from the later `alternatives` run. Every submitted challenge must be fixed before that run.

The [initial measurements](../reports/inspection-initial.json) contain 128 launches on each of the 2,048 drafts. **215,818 of 262,144** launches passed (82.33%). Only these starts can be lost and caught. The reverse traversal reproduced the observations. The [archive](../reports/inspection-initial.json.gz) covers the drafts before any edits. No alternative was needed to construct it.

## Build the training inputs

Use [the training receipt](../reports/inspection-training.json) to check the 2,560 historical drafts. The builder takes Launch first and Preserve second. It fits on seven folds and supplies estimates for the eighth. Each draft, its 48 alternatives and all reverse comparisons stay in one fold. The second implementation rebuilds the same tables by subtracting held-out counts from the full bank. It fits the geometry model directly on the seven remaining folds. Both methods produced the same rounded estimates for every edit and start.

| Best teacher available on a training draft | Drafts | Designer target |
| --- | ---: | --- |
| Gain at least one start, lose none | 1,345 | Uniform among those edits |
| Otherwise gain at least two and lose one | 849 | Uniform among those edits |
| Neither | 366 | No supervised designer loss |

The tester can still learn from the third group. Of the 122,880 proposals across all groups, 119,690 broke at least one previously working start. Each contributes the same weight to its draft's tester loss regardless of how many passes it broke. The 3,190 other changes contribute zero. This distinction matters later when grading the tester on *all* proposals.

```sh
python scripts/workshop/one_inspection.py verify
TRAINING=$(single_hash reports/inspection-training.json)
```

Use `record` for a fresh receipt. No fine-tuning targets or estimates depend on the new drawing list. The resulting weights are ineligible for held-out evaluation on Preserve.

## What the model reads

Each example contains the complete 16-digit drawing and 128 launch readings in one GPT-OSS context. No training prompt includes another gear's results, an alternative's outcome or a proposed answer. A query such as `Q03 2 00212222=` repeats the current cut at tooth 3 and the eight start readings at opening 3. Both are available before the digit prediction. The designer interprets its digit as a replacement, the tester as a launch condition.

Each of 16 queries accepts a single digit from 0 to 7. Only three digits per tooth are legal for design. For inspection, the original must pass at that opening and condition. [The encoder](../src/nanollm/workshop/inspection_prompts.py) checked all eight continuations at every query on all 2,560 training drafts in forward and reverse group order. The [token record](../reports/inspection-tokens.json) covers 965,120 non-padding tokens and 327,680 continuation checks per pass. Each context uses 377 of 384 positions.

Point `CHECKPOINTS` at the [local model directory](training.md). Only the tokenizer is needed for this check.

```sh
python scripts/workshop/inspection_prompts.py verify --training "$TRAINING" --checkpoints "$CHECKPOINTS"
TOKENS=$(single_hash reports/inspection-tokens.json)
```

To reproduce the original token record from the training input receipt, run `record` before `verify`.

## Train both players and check their updates

Each seed starts with two fresh low-rank adapters. Four supervised epochs teach one player to choose an edit and the other to inspect a start. Fork that pair twice. In one branch, each player trains for six epochs against its original supervised opponent. In the other, both players adjust after each minibatch. The two branches use the same first readouts, reference policies, shuffled examples, learning rates and number of updates.

For example, take a proposal that breaks three of the original starts. Its contribution to the inspector's supervised loss is the mean negative log probability of those three starts divided by 48. During self-play, add up the probabilities of selecting the three starts. That is the exact chance of catching the failure. The designer loses half that probability in reward. The inspector learns from a mixture of what its opponent proposes and all possible edits. See the [training rules](../configs/one-inspection.json) and [two objectives](../src/nanollm/workshop/inspection_game.py).

A single GPU holds the final layers. To encode each batch the trainer streams the frozen prefix layer by layer and keeps its output in memory. The rest of the model stays frozen. Each of the two adapters has 331,776 parameters. The optimizer records the scores of all legal edits and all 128 starts before masking, the relevant unmodified model scores, step order, individual losses, the gradient for every score and the norm of each adapter gradient before clipping.

Use those scores to reconstruct losses and gradients with the [independent NumPy calculation](../src/atompile/inspection_fit.py). The numerical comparison checks derivatives of the objective with respect to the readouts. Verifying the projection tensors also requires the [training run](../src/nanollm/workshop/inspection_fit.py), which reloads each pair and checks every final readout.

```sh
inspect_train() {
    python scripts/workshop/inspection_fit.py --output "$WORK/players" --scores "$WORK/scores" \
        --tokens "$TOKENS" --checkpoints "$CHECKPOINTS"
}
inspect_audit() {
    python scripts/workshop/inspection_audit.py "$@" --output "$WORK/players" --scores "$WORK/scores" \
        --tokens "$TOKENS" --checkpoints "$CHECKPOINTS"
}
inspect_audit preflight
inspect_train
inspect_audit verify
```

Use separate empty directories for the weights and scores. The CPU preflight checks every token group. For a new fit, use `inspect_audit record` before `verify` in a checkout with no existing fit receipt. Training duration and hardware readings are part of each run's receipt. Verify a receipt against the run it describes. Keep new drawing measurements out of the training directories.

### Did training follow the rules?

The [training audit](../reports/inspection-fit.json) covers **7,680 paired updates** on the Spark. Each update used 16 of the 2,560 historical drafts. We visited those drafts 122,880 times across three seeds and three training stages. The run produced 18 distinct adapters, one per role, stage and seed.

The CPU calculation reconstructed the objective terms to within 7.2 × 10⁻¹⁵ and the derivatives with respect to the output scores to within 7.0 × 10⁻¹⁸. It also checked that each fixed and self-play branch began with the same scores and used the same original references.

In the last epoch, the self-play inspectors assigned a mean **26.56%** probability to catching a failure in their training mixture. For supervised training the corresponding mean was **21.91%**. The designer contributing half the proposals changes during training. Only a comparison on the same unseen proposals can tell us whether the inspectors improved.

## Seal the nominations

The [CPU reader](../src/atompile/inspection_choices.py) masks out the 128-start report's original failures. It restricts the designer to the three alternatives at each of 16 teeth. A tester nominates a start separately for each proposal. When we combine the three training seeds, we average log probabilities for the same physical choice and break ties by the lowest legal index.

Each mode contains 17 testers and 16 designers, counting individual seeds, ensembles, the unmodified model and statistical baselines. The second mode shifts only the neural inputs. Statistical baselines and legality checks always use the actual observations. The duplicated controls make it possible to check that property. They add no independent evidence.

The two traversals reverse the group and adapter order. They must reproduce all 7,208,960 raw scores bit for bit. The raw archive stores little-endian float32 scores in base64. The separate nomination record stores each choice in one byte. The inspection array has 2,048 rows with 48 entries per row. The column order is by tooth, then replacement digit with the existing digit skipped. Inspection number `8 × opening + condition` refers to the [eight physical launch conditions](../src/atompile/launch_repair.py) in their original order.

```sh
INITIAL=$(single_hash reports/inspection-initial.json)
FIT=$(single_hash reports/inspection-fit.json)
inspect_players() {
    python scripts/workshop/inspection_players.py "$@" --plan "$PANEL" --initial "$INITIAL" \
        --fit "$FIT" --models "$WORK/players" --output "$WORK/predictions" --checkpoints "$CHECKPOINTS"
}
for step in predict repeat verify
do
    inspect_players "$step"
done
PICKS=$(single_hash reports/inspection-choices.json)
python scripts/workshop/inspection_players.py check --plan "$PANEL" --picks "$PICKS"
```

For a fresh run, record the nominations with `inspect_players record` before `verify`. The final CPU check reproduces the decisions from the scores without opening any repaired launch results.

### Do the readings change the recommendations?

**Yes.** Giving the self-play inspector the next drawing’s readings changed **19,414 of 98,304 checks (19.75%)**. The self-play designer changed **452 of 2,048 edits (22.07%)**. We kept the drawing, the historical estimates and the list of eligible starts fixed. All the purely statistical controls gave exactly the same answers both times.

With the correct observations, the self-play inspector used an average of 14.76 distinct starts across the 48 edits on each gear. The original model used just one per gear. The self-play and ridge inspectors disagreed on 37,800 checks. The two trained inspectors facing fixed or changing opponents disagreed on only 6,562. We need the edited launch trials to tell which disagreements helped.

Both traversals on the Spark gave exactly the same [raw scores](../reports/inspection-choices.json.gz). The [nominations](../reports/inspection-choices.json) contain 3,342,336 checks and 65,536 edits across the two presentations and all players. The example reconstructed all 66 submission files identically using the source tree and the two released 1.0 packages. The nomination file has SHA-256 `a687923f13855808480fd729414ccb7e58f67f63a2d2d167b8d32d27ba364edc`.

## Try One Inspection

[Reconstruct any 16-digit design](tooth-recipe.md) to see its 9,362 atoms, including the hydrogens added at the cut surfaces. The scoring task itself uses the 16 digits and 128 start readings.

The [question exporter](../examples/benchmark/inspect_launches.py) runs with Python and a checkout. Use a new output directory for each role. The 1.0.0 AtomBench scores are unchanged.

```sh
export PYTHONPATH=src
play=examples/benchmark/inspect_launches.py
python "$play" show tester 0
python "$play" export tester test-starts
python "$play" export designer change-cuts
```

Each `questions.jsonl` has 2,048 independent prompts. Use one response per line and copy its `id`. Don't consult other drawings, reports or simulations when answering. The three possible readings for an original start are 0 for failed, 1 for passed with little margin and 2 for passed with reserve. No outcomes after an edit appear in the questions.

* A designer returns a single legal edit such as `{"id":"inspect.designer.0000","move":14}`. Number edits from 0 through 47, ordering by tooth and then by replacement digit. Skip the digit already present.
* A tester returns `id` and a `checks` array of exactly 48 integers. Each selects a previously passing start from 0 through 127 for the corresponding edit. You may reuse a start. An originally failed start earns zero. Missing, invalid and duplicate answers cannot reduce the denominator.

The source, downloaded 1.0.0 wheel and downloaded grader produced the same two files. These are their SHA-256 digests.

| Role | Bytes | Digest |
| --- | ---: | --- |
| Designer | 2,177,024 | `87692a77bd2ed5007a04cd2e9b68badfba621dddd1a28aae3709b5429630423b` |
| Tester | 2,451,456 | `1593cec017b2ee851a873caba30f917c39f68f728aacfe2ffd966659eab7227c` |

The exporter works before any answers are available. Grading and the replay of recorded players require the subsequent measurement releases.

### Score an inspection or repair

The answers are now public. Use these cases for practice. A blind comparison needs new drafts. With the same `play` variable and checkout as above, supply one answer per line or replay a saved player.

```sh
python "$play" score tester checks.jsonl
python "$play" score designer edits.jsonl
python "$play" replay tester league
python "$play" replay tester ridge
python "$play" replay designer league
python "$play" verify
```

All 66 saved submissions gave matching counts in the checkout, the 1.0.0 wheel and the AtomBench zipapp. The [neighbor comparison](tooth-context.md#do-the-two-closest-teeth-help-on-new-gears) checks eight additional sets of inspections on the same proposals.

## Grade all proposals

The primary measurement is **the fraction of all 48 edits on which the inspector catches a loss**. Each draft supplies one paired difference between the self-play ensemble and the margin-aware ridge rule. A draft with no possible losses contributes zero. The [grader](../src/atompile/inspection_results.py) resamples all 2,048 draft differences as whole units 10,000 times. The interval covers the middle 95% of those means using the registered empirical quantiles.

A separate question is how well each tester does when inspecting the *actual edit* each designer proposed. These cross-play counts have 2,048 opportunities each. We also report how many of a designer's repairs gain starts without sacrificing any and how many starts were gained and lost overall. These are secondary results.

Use the sealed nominations from the preceding step. The original launch outcomes are part of the question. Only here do we simulate the alternatives.

```sh
for step in measure repeat verify check
do
    inspect_trials "$step" --plan "$PANEL" --picks "$PICKS" --split alternatives
done
ALTS=$(single_hash reports/inspection-alternatives.json)
inspect_grade() {
    python scripts/workshop/inspection_results.py "$@" --plan "$PANEL" --picks "$PICKS" --alternatives "$ALTS"
}
inspect_grade verify
inspect_grade recount
```

A new run needs `record` after its two measurement passes and `inspect_grade grade` before the last two commands. The recount uses six packed bytes per tester and draft. Bit 0 in the first byte corresponds to the first of the 48 edits. Reading those bits recovers the primary contrast, the interval and the cross-play counts.

### What changed across all edits?

The [98,304 edited drawings](../reports/inspection-alternatives.json) and their [launch masks](../reports/inspection-alternatives.json.gz) now have two complete measurements. Both traversals on the same Spark agreed on every recorded pass and reserve flag. The second traversal checks numerical repeatability. We count each launch once.

| Drawings | Starts | Failed | Passed with little margin | Passed with reserve |
| --- | ---: | ---: | ---: | ---: |
| [2,048 originals](../reports/inspection-initial.json) | 262,144 | 46,326 | 10,995 | 204,823 |
| 48 edits per original | 12,582,912 | 2,223,051 | 533,061 | 9,826,800 |

Compared with using each original 48 times, the edits gained just **597 net passing starts**. An independent recount with the AtomBench launch masks found 456,208 gains and 455,611 losses. The edits break down as follows.

| Effect on the starts that worked | Edits |
| --- | ---: |
| Gained at least one, lost none | 2,333 |
| Both gained and lost starts | 93,407 |
| Lost at least one, gained none | 2,298 |
| Identical set of working starts | 266 |

Only **2.37%** of edits strictly improved coverage. A tester could detect a failure on at most 95,705 of the 98,304 edits. These are results for the new gears, separate from the Preserve development comparison above. The [registered grades](../src/atompile/inspection_results.py) compare the two masks on each edit and each proposal from the [frozen players](../reports/inspection-choices.json).

## Did self-play catch more failures?

**No.** Given one check per proposal, self-play caught 48,935 regressions and margin-aware ridge caught 52,781. We count **all 98,304 proposals** in the registered score. The difference is **−3.91 percentage points** with a 95% paired bootstrap interval from −4.19 to −3.63 points. Restricting the denominator to the 95,705 proposals that actually broke a working start gives 51.13% and 55.15% respectively.

| Tester | Regressions detected | Per 100 proposals |
| --- | ---: | ---: |
| Random eligible start, expectation | — | 4.42 |
| Base digit readout | 0 | 0.00 |
| Binary history | 48,608 | 49.45 |
| History with margin | 49,603 | 50.46 |
| Binary ridge | 52,076 | 52.97 |
| Margin-aware ridge | **52,781** | **53.69** |
| Supervised GPT-OSS | 48,345 | 49.18 |
| Against a fixed opponent | 49,020 | 49.87 |
| Self-play GPT-OSS | 48,935 | 49.78 |

The two primary testers found 44,120 of the same failures. Self-play caught 4,815 that ridge missed, while ridge caught 8,661 that self-play missed. Self-play led on 398 original gears, trailed on 1,392 and tied on 258. The [full results](../reports/one-inspection.json) include all seeds. An independent count from the launch masks reproduced all 66 submissions, 544 designer and tester pairings and both bootstrap endpoints.

The base digit rule uses one launch per gear for all 48 edits. It picked a start with reserve in every case and picked condition zero on 97,728 proposals. None of these checks broke after editing. A general prompt that can see the proposed edit is a separate benchmark.

### Did the trained players repair the gear?

A strict improvement was available on 1,052 of the 2,048 drafts. Each designer could choose one edit. The last column counts starts gained minus starts lost across all drafts, including damaging edits.

| Designer | Strict improvements | Broke a start | Net starts |
| --- | ---: | ---: | ---: |
| Base digit readout | 53 | 1,989 | −119 |
| Neighbors | 124 | 1,924 | +7,377 |
| Binary history | 196 | 1,839 | +1,033 |
| History with margin | **203** | 1,825 | +1,047 |
| Supervised GPT-OSS | 190 | 1,842 | +1,758 |
| Against a fixed opponent | 190 | 1,832 | +1,306 |
| Self-play GPT-OSS | 193 | 1,833 | +1,147 |

The neighbors rule gains the most starts overall, yet it breaks at least one on 94% of drafts. The self-play designer's own tester caught 381 of its 1,833 damaging edits. Ridge caught 449. A successful single check leaves many failures undetected.

Giving self-play the next gear's readings for the model correction moved detections from 48,935 to 48,752. Strict repairs rose from 193 to 206 in this diagnostic. The changed choices show that the adapters react to the readings, but these numbers provide little evidence for better repairs from using the correct readings.

[Repair Budget](repair-budget.md) asks what changes when we can spend one sweep across several edits. The same scores order subsequent proposals and checks. A single lost start ends the current attempt.

## Repeat just the registered inspections

On the first 32 drafts, repeat all 49 drawings and 128 launches on the full contact grid at each of the two shorter steps. This gives 401,408 measurements per traversal. Keep the same decisions as at 20 fs. A tester must identify **the very same start** as a pass before and a failure after the edit at both 5 and 1.25 fs. An original failure at either resolution counts as unavailable and earns no credit.

For the first two drafts, run the direct contact solver on the selected starts only. A repeated request for the same drawing, launch and step costs one integration. It still contributes to every comparison in which it was requested. The [single-launch solver](../src/nanollm/workshop/inspection_checks.py) matched 32 prior trajectories exactly, including all eight failures, for gear `0101002331323203` at openings 3 and 12.

```sh
inspect_step() {
    kind="$1"
    shift
    python scripts/workshop/inspection_checks.py "$kind" "$@" --root "$WORK/check-$kind" --workers 4 --picks "$PICKS"
}
inspect_step direct controls
for step in measure repeat
do
    inspect_step fields "$step" --fields "$FIELDS"
    inspect_step direct "$step"
done
inspect_step fields verify
REFINED=$(single_hash reports/inspection-steps.json)
inspect_step direct verify --refinement "$REFINED"
```

Use `record` before each `verify` for new receipts. To use only the saved trials, use `replay` in place of `controls`, skip the measurement loop and use `check` for each verification. Direct comparisons use the margin table, ridge correction and self-play ensemble. There are only two gears in this last test.

## Which detections survived both shorter steps?

Across **1,536 proposals** on the first 32 drafts, self-play found **616 regressions** under the joint rule and margin-aware ridge found **654**. Both caught 555, only self-play caught 61 and only ridge caught 99. Self-play led on eight drafts, trailed on 19 and tied on five.

The [shorter-step results](../reports/inspection-steps.json) keep every decision fixed. The first column counts detections on the original grid at 20 fs for these same gears. **Repeated from 20 fs** counts detections credited in all three tests, on the same launch. **Unavailable** counts cases where the original gear failed at one or both fine steps.

| Tester | Original | 5 fs | 1.25 fs | Both fine steps | Repeated from 20 fs | Unavailable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0 | 0 | 0 | 0 | 0 | 0 |
| Binary history | 724 | 680 | 669 | 632 | 585 | 148 |
| History with margin | 737 | 676 | 662 | 621 | 573 | 189 |
| Binary ridge | 775 | 721 | 716 | **658** | **607** | 159 |
| Margin-aware ridge | 778 | 728 | 709 | 654 | 600 | 195 |
| Supervised | 737 | 666 | 655 | 608 | 561 | 207 |
| Fixed opponent | 727 | 655 | 654 | 609 | 567 | 173 |
| Self-play | 733 | 664 | 664 | 616 | 568 | 177 |

The equal self-play totals of 664 hide **96 changes** between timesteps. Each step credited 48 detections that the other missed. Of the 733 detections at 20 fs, 568 survived both checks and 165 did not. Another 48 appeared at both fine steps only. The fine grid and step size both differ from the original test.

Across all 1,568 drawings and 128 launches, 4,668 of 200,704 pass bits changed between 5 and 1.25 fs. A separate recount joined the [mask archive](../reports/inspection-steps.json.gz) to the original drawings, alternatives and choices. It reproduced the three scores and unavailable counts for all 17 testers. Both full Spark traversals agreed on 401,408 trajectories.

### Does direct contact agree?

The [direct check](../reports/inspection-direct.json) used the first two drafts and 96 edits. The three testers requested 199 distinct combinations of drawing and start, counting the original and edited states. Each went through two steps for **398 integrations** and 134,001,000 integration steps per traversal on the Spark. Repeating them in reverse order reproduced the [direct records](../reports/inspection-direct.json.gz).

| Tester | Grid detections | Direct detections | Same detections | Direct original unavailable |
| --- | ---: | ---: | ---: | ---: |
| History with margin | 29 | 33 | 27 | 21 |
| Margin-aware ridge | 31 | 31 | 28 | 20 |
| Self-play | 29 | 33 | 27 | 30 |

A detection in either method requires agreement at both timesteps. For instance, ridge caught 31 regressions each way, but three changed in each direction. Across the 199 launches, eight pass bits changed between contact methods at 5 fs and 13 at 1.25 fs. A separate count used the admissibility flags, the grid masks and the original tester choices. Every requested launch was present and the counts matched.

This comparison uses the same rigid gears and a different way of calculating contact. Two drafts are too few to rank the testers. Each draft contributes 48 related edits.

## Inspect a gear from tables

The [table builder](../src/nanollm/workshop/inspection_archive.py) and [reader](../src/atompile/gear_inspections.py) are available. Download the [Gear Inspections archive](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-inspections) with `python scripts/download_experiments.py gear-inspections`. Set `folder` to `artifacts/experiments/gear-inspections` and `manifest` to [`e1f622756b56ae773f9fc425fb6d9c0c1a651d929f9648cdacef317706b88cc1`](https://huggingface.co/datasets/nicktitterton/atompile/blob/b53b19f5363cfc8b922bde781e3b92c784913453/manifest.json).

The two question splits contain only the question ID and text. The suffix is the zero-based draft index in `requests` and `trials`. The `training` split keeps the 512 earlier launch drafts and 2,048 Preserve drafts separate from these 2,048 evaluation drafts. No rotation of any evaluation draft or its 48 edits occurs in those training neighborhoods. An entry in `teacher` can be a fallback with one loss and at least two gains when there are no strict wins. Use `strict` if losses are unacceptable.

The default question in the example is the inspector's. A designer sees the same drawing and observations but receives a different instruction.

```python
from atompile import gear_inspections as game

db = game.evidence(folder, sha256=manifest)
print(next(game.questions(db, "tester"))["prompt"])
original = game.ask(db, 0)
check = next(i for i, v in enumerate(original["initial"]) if v != "0")
reply = game.play(db, 0, move=0, check=check)
print(reply["caught"], reply["wins"], reply["broken"])
gear = game.geometry(db).follower(reply["edited"])
print(gear.mass_mDa, gear.xyz.shape)
```

`caught` means the nominated start failed after the edit. `wins` means the edit gained a start without losing any. Both can be zero, for example when the inspector misses a different broken start. The [geometry recipe](tooth-recipe.md) rebuilds the proposed follower with its carbon and hydrogen coordinates and bonds. The driver is common to every case.

The [full replay](../src/atompile/inspection_replay.py) refits the historical controls, decodes model scores and reconstructs both assignments before scoring. It calculates the moment of inertia from the selected follower's atoms for each direct-contact comparison. `game.replay(db)` reads the full archive and needs no GPU. It checks saved measurements. To integrate the motions again, use the simulator commands above.

## Try the inspection players

The [reader](../src/atompile/inspection_release.py) and [live model interface](../src/nanollm/workshop/inspection_duel.py) are ready for testing. Get [Inspection Players](https://huggingface.co/nicktitterton/nanollm/tree/inspection-players) with `python scripts/download_experiments.py inspection-players`. The local folder is `artifacts/experiments/inspection-players` and the verified manifest digest is [`509696bfd01beb9a5e7b009a00631fee902f53ff9f6278b462b06bc075ad36c5`](https://huggingface.co/nicktitterton/nanollm/blob/791cf441bcda7104516f5bb9751f53c3f442bf92/manifest.json).

For example, let the self-play designer choose an edit. Ask the tester which start to inspect if you made that change. Then check its answer against the simulation. Use the checkout containing the readers, the model folder `players` and its manifest digest `pin`. This example uses the verified `db` from the previous section.

```python
from atompile import inspection_release

turn = inspection_release.recorded(players, 0, sha256=pin)
move = turn["designer"]["move"]
check = turn["tester"]["checks"][move]
print(turn["designer"]["edited"], turn["tester"]["opening"], turn["tester"]["condition"])
print(game.play(db, 0, move, check))
```

Only the last line looks at the edited machine's outcomes. The model archive includes the original inputs, raw scores and the historical counts and coefficients. For an independent replay, import `inspection_duel` from `atompile` and substitute `inspection_duel.recorded(db, 0)`. That version fits the statistics from the historical training rows.

```sh
python scripts/workshop/try_inspection.py --folder "$PLAYERS" --model-sha256 "$PIN" --index 0
python scripts/workshop/try_inspection.py --archive "$GEARS" --manifest "$GEAR_PIN" --index 0
```

Use `--policy base` for the original logits. The trained policies are `supervised`, `fixed` and `league`. Each uses the mean of three log probabilities unless you select a seed. In all three cases the designer and tester adjust historical estimates. Even if an edit looks favorable to the designer, the tester must nominate one original pass for it. The base model has no estimate specific to that edit. It probes the same start for all 48 substitutions.

### Score a new drawing

Set `PLAYERS` to the model folder, `PIN` to its manifest digest and `CHECKPOINTS` to your local base model directory. Use the [GPU environment](../AGENTS.md#checks) for a live call. Supply 16 cut digits and exactly 128 readings in opening order. This example uses invented readings to illustrate the format. Only starts 0 and 127 are available for inspection.

```sh
python -c 'import json; print(json.dumps(dict(draft="2103"*4, initial="1"+"0"*126+"2")))' > draft.json
python scripts/workshop/try_inspection.py --folder "$PLAYERS" --model-sha256 "$PIN" \
    --live --checkpoints "$CHECKPOINTS" --request draft.json
```

For measured inputs, follow the original launch screen. A new request runs alone. To reproduce a published example on the original GPU stack, replace `--request draft.json` with `--index 0`. The reader recreates the entire 16-drawing batch and checks the raw score bytes of the specified example. For an indexed example, `--case shifted` changes the network prompt only. The estimates and list of legal starts still come from the true report.
