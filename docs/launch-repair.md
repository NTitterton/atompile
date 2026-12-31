# Can GPT-OSS fix a gear that struggles to start?

Give the designer a drawing and the outcomes of 128 launches. Let it change **one tooth** and pay for one new test. Keep the new gear only if more starts pass. A tester in self-play tries to expose a starting condition that the repair neglects.

The [earlier search](indexed-motion.md#choose-for-motion-first) spent thousands of simulations on one design. Here the question is how much of the available improvement a designer can find in one try on a new drawing. We wrote these [rules](../configs/launch-repair.json) with the earlier estimates visible. The direct trials of six previous nominees were still in progress.

**The training table won the main comparison.** On 128 new drawings, its proposed change added 3.320 passing starts on average after fallback. The self-play designers added 2.479, up from 1.391 for GPT-OSS before training. Each could propose one change. [See the 20 fs results](#did-self-play-beat-the-table) and [the separate feedback checks](launch-feedback.md#did-the-right-report-help). Replacing the real feedback with an all-pass report cost the ensemble 49 starts across those 128 drawings.

## Which drawings can the model see?

Start from the [same hollow follower and S8 driver](mixed-teeth.md#what-is-allowed-to-change), a 115,570.736 Da pair. The designer gets a string of sixteen digits for the sixteen tooth cuts. Each has three alternatives of the same mass. A draft qualifies only when it and **all 48 edits** meet the 0.05 Å centering limit. Verify this against all 17,619 excluded patterns.

Draw uniform 32-bit integers, two bits per tooth. Reject a new draft if two edits or fewer can turn it into any cyclic rotation of a previous draft or of any drawing in the earlier 6,656-pattern population. This keeps the entire one-edit neighborhoods separate, even after rotation. The split measures new patterns on the same gear family.

| Group | Drafts | Information available before inference |
| --- | ---: | --- |
| Training | 512 | All 49 drawings per request with all 128 estimated starts |
| New | 128 | Draft and its 128 estimates only |
| Examples | 16 | Same input as for new drawings. These patterns have appeared in previous work |

Use the first 512 accepted words for training and the next 128 as the new group. The examples include the earlier nine development drawings, six nominees and `0123` repeated four times. Keep them out of the main comparison.

## What did the gear do?

At the nominal brake of 925 pN nm, use both motors, both directions and both starting speeds. Each of these eight conditions has 16 starting tooth pairs. The model sees a binary result for each start. It receives no measurement of the alternatives at decision time.

Use the [20 fs interpolated estimates](indexed-motion.md#did-the-screen-catch-a-bad-start) with every second angular sample and every second lag. This makes it feasible to try all 48 edits on every training gear. Repeat with reversed traversal. Before any new choices, compute 3,229,696 estimates per pass, including the 144 new and familiar **drafts only**. Release all choices before measuring the other 884,736 starts per pass.

## How much room is there for a repair?

The 512 training drafts passed **54,121 of 65,536** estimated starts. Of 24,576 possible one-tooth changes, 10,479 increased the total. At least one edit helped on 505 drafts. With the fallback rule, a uniformly random change would add 1.278 passing starts per drawing in expectation. Trying all 48 and keeping the best result, including the original drawing, would add 5.709.

The [training archive](../reports/launch-training.json) covers every combination of tooth, original cut and replacement. Each of the 192 entries in the fixed comparison table uses 107 to 157 drafts. Reversing the order on the Spark reproduced all 3,229,696 estimates. At this stage we measured only the original drafts for the other 144 requests.

## One move and one opposing choice

Supervised GPT-OSS-120B learns the edit with most successes. Break ties by the greatest minimum change among the eight conditions, then the number of passes with a safety margin and finally the first action. Actions are ordered by tooth and then by the replacement digit.

Starting with the same supervised weights, train two designers. Give one the eight starting conditions with equal probability. Train the other against a separate GPT-OSS tester that picks a condition simultaneously. Neither sees the other player’s choice before answering. Use all 48 × 8 outcomes to evaluate the expected rewards for the two distributions.

Let `g` be the increase in the number of successful starts, floored at zero. Let `d` be the signed change among the sixteen openings in the tester’s condition. The designer earns

```text
(g + 0.5 × clip(d, −g, g)) / 4
```

This reduces the reward when a net improvement costs starts in the challenged group. A change with no overall gain earns zero against every tester. Apply the [fixed penalties](../configs/launch-repair.json) for departing from the supervised designer and for departing from a uniform tester. Run four supervised epochs and six epochs per branch on each of three seeds. No selection among epochs or seeds.

## How much did a single trial buy?

**Main comparison.** At 20 fs, compare self-play with a table of average training gains for each tooth, original digit and replacement. Give each one trial with the same fallback. Average the three self-play gains for each new drawing before subtracting the table’s gain. Report the mean over 128 requests, including all zeroes. A win needs a positive difference. Include the other designers, unmodified model, uniform random expectation and the best possible gain in hindsight.

**Finer estimates.** For each new drawing and the repeated cut 0, compare the parent, table repair and the repair with the highest average log probability over self-play seeds. Use the complete rebuilt inertia and the full spatial grid. A start needs both 5 fs and 1.25 fs to pass. Show changes with and without fallback.

**Direct check.** Use the first new draft and sixteen copies of cut 0. Measure the same three entries for each by direct contact integration with the original two-step rules. Reuse earlier direct measurements only for an identical drawing and launch. Show each draft separately. These two examples cannot establish the success rate of the designer on other drawings. Even a direct pass leaves the flexible behavior untested.

## Recreate the split and the launch observations

Use the [original fields](indexed-motion.md#rebuild-the-fields), [search history](indexed-motion.md#choose-for-motion-first) and compiled [simulator](../AGENTS.md#checks). Set `FIELD` to the original field directory. Give `RUN` a separate writable path. The split check reconstructs each of the 6,656 earlier patterns, every rotation exclusion and each new one-tooth neighborhood. It also requires the old balance list to match the original measurements.

```sh
cmd=scripts/workshop/launch_screen.py
python "$cmd" validate
plan=$(sha256sum reports/launch-repair-plan.json | cut -d' ' -f1)
for phase in measure repeat record verify
do
    python "$cmd" "$phase" --split inputs --plan "$plan" \
      --fields "$FIELD" --root "$RUN" --workers 4
done
```

Use `draw` in place of `validate` only to make a fresh split. Recording needs new report paths. To replay the archive without the field files and intermediate runs, use `check` with the same plan. Each of 82 blocks has eight questions. Blocks 0–63 include every option. Blocks 64–81 include just the starting observations in this pass. Evaluation requires a separate `answers` pass and the digest of the published choices.

### Which drawings were accepted?

The Spark generated the same [split](../reports/launch-repair-plan.json) twice. The distance check rejected 18 of 658 draws. All 658 passed the centering check with every edit. The first fresh test draft is `2131122110022231`. Its direct comparison with two proposed repairs is fixed before generating the training labels.

The first attempt stopped before writing the split because the code read the search history digest from an in-memory summary. The corrected check reads the saved, verified report that contains the digest. The seed, generator and selection rules are unchanged.

## What the model can see

Each request includes the sixteen original cuts and the 128 pass bits for that draft. Read across each line for the sixteen openings. The eight lines give the starting conditions. Each logit query occurs **after** the full report. No target digits or alternate measured starts appear between queries. The trainer can see the alternate outcomes on the training split. The evaluation code receives only the starting report for a new draft.

[Tokenizing every request twice](../reports/launch-tokens.json) gave 357 tokens per request before padding to 384. The training inputs total 182,784 tokens. The 128 new requests and 16 examples add 51,408. All 17 markers address the same relative positions across all 656 prompts. [AtomBench](atombench-transfer.md) preserves the same cuts and starts, then asks for one numbered move in JSON. The trained policy scores token choices directly, so compare physical decisions separately from response formatting.

Use the [GPT-OSS-120B checkpoint](whole-pattern.md) and the same 17 query positions as Whole Pattern. Set `CHECKPOINTS` to the local model directory and `CACHE` to a new folder on the training machine. Run these commands from the project directory after preparing the inputs. The two CPU passes retokenize every legal continuation and compare their positions. A fresh run writes the receipts. If these are already present, run only the verification pass.

```sh
prefix=scripts/workshop/launch_prefix.py
plan=$(sha256sum reports/launch-repair-plan.json | cut -d' ' -f1)
inputs=$(sha256sum reports/launch-training.json | cut -d' ' -f1)
for flag in "" --verify
do
    python "$prefix" tokens --plan "$plan" --inputs "$inputs" --checkpoints "$CHECKPOINTS" $flag
done
tokens=$(sha256sum reports/launch-tokens.json | cut -d' ' -f1)
for flag in "" --verify
do
    python "$prefix" train --cache "$CACHE" --tokens "$tokens" --checkpoints "$CHECKPOINTS" $flag
done
```

The last two steps create and check the fixed training states. They do not run on held-out prompts.

## Train and independently replay the losses

For each seed, first imitate the selected edit for four passes over 512 drafts. From that same checkpoint train two branches for six passes each. One faces each start condition with probability 1/8. In self-play a second GPT-OSS adapter learns to select difficult conditions. The two players have separate optimizers. Both update from the same joint distribution at each step. We compute the full expectation over 48 × 8 pairs for a draft, so there is no rollout sampling noise. The game is limited to one turn.

Each adapter fits 331,776 parameters in the last transformer block. The original weights stay frozen. We subtract the original checkpoint's logits for **the same batch** on both sides. This gives the new designer 48 equally likely legal edits and the tester eight equally likely conditions at initialization. We also score the original unadjusted logits separately. The designer's reference distribution is the supervised policy evaluated in the original dataset order.

The training receipt covers 3 × 512 optimizer steps for the designer, including 3 × 192 simultaneous tester updates. For each, keep the chosen and frozen scores before updating. A separate NumPy implementation reconstructs the objectives and compares every epoch with the GPU log. The checker also verifies that the two branches start with identical scores and the tester starts uniform.

```sh
trainer=scripts/workshop/launch_fit.py
set -- --tokens "$tokens" --output "$MODELS" --checkpoints "$CHECKPOINTS"
python "$trainer" --fit --cache "$CACHE" "$@"
python "$trainer" --record "$@"
python "$trainer" --verify "$@"
```

Set `MODELS` to a fresh directory separate from `CACHE`. Only the first command trains. The last two read the saved weights, scores, training data and traces with no GPU. The CPU replay checks what the recorded outputs imply about the objectives. It cannot prove that a future training run will produce identical gradients.

### What the players learned on the training drawings

On the [512 training drafts](../reports/launch-fit.json), both reinforcement methods increased reward and concentrated more probability on a few edits. We scored each designer's top legal choice against a uniform distribution of the eight starting conditions using the payoff above, with no training penalties. The final column counts the distinct edits selected out of 48. Each seed gets 512 choices.

| Designer | Mean reward | Matched teacher by seed | Distinct edits by seed |
| --- | ---: | --- | --- |
| Base | 0.329 | 10 | 12 |
| Supervised | 0.554 | 45, 39, 43 | 19, 24, 25 |
| Uniform opponent | 0.601 | 47, 45, 46 | 8, 15, 7 |
| Self-play | 0.599 | 48, 45, 46 | 11, 15, 8 |

Self-play gave its top choice 57.8% of the probability on average, up from 7.3% for supervision. Reward here has different units from the number of additional starts on new drafts. A confident policy can earn a higher training reward while failing to generalize.

The frozen prefix took 377.5 seconds on the Spark. The fitting step took 371.8 seconds for all three seeds, excluding the prefix, the simulation inputs and the independent checks. The CPU replay reproduced the epoch means within 4.45 × 10⁻¹⁶.

## Submit without any new repair labels

Run each model twice, loading the complete 120B checkpoint in a separate process for each pass. Keep all 144 questions in the same batches. This checks repeatability for **this ordering**. It does not test regrouping sensitivity. Require the same prefix digest and exactly matching readouts for all 96,768 logits, including unused replacement digits. The base has 72 per question, nine designers have 64 each, and three testers have eight each.

The base chooses the highest raw legal replacement score. Each trained designer uses the change from the frozen score on that same digit and tooth. A tester uses the same subtraction on its eight condition scores. For the separate fine checks, average the three self-play designers’ log probabilities and choose the highest. Keep all individual proposals in the main comparison. Ties go to the earliest legal choice. The table always uses only training data.

```sh
play=scripts/workshop/launch_players.py
fit=$(sha256sum reports/launch-fit.json | cut -d' ' -f1)
set -- --fit "$fit" --checkpoints "$CHECKPOINTS"
for out in "$FIRST" "$SECOND"
do
    python "$play" predict --models "$MODELS" --output "$out" "$@"
done
for mode in record verify
do
    python "$play" "$mode" --output "$FIRST" --repeat "$SECOND" "$@"
done
picks=$(sha256sum reports/launch-picks.json | cut -d' ' -f1)
python "$play" check --picks "$picks"
```

Set `FIRST` and `SECOND` to separate new prediction folders. Use `record` only for a fresh release. The final check recalculates the legal edit set and submitted drawings from the scores, with no checkpoint or GPU.

### How often did the designers agree?

The [submitted choices](../reports/launch-picks.json) and [raw scores](../reports/launch-scores.json.gz) reproduced exactly on two complete runs of the Spark. No top model score was tied. The three self-play seeds chose the same edit on 72 of the 128 new drawings. Two agreed on 50. All three disagreed on six. For supervision, the corresponding counts were 51, 53 and 24.

The self-play ensemble and the table agree on 31 of 128 edits. The ensemble uses just six of the 48 action indices, choosing index 31 on 60 drawings. An index specifies a tooth and a rank among three alternatives. The physical cut depends on the starting digit. This concentration makes it especially important to compare against simple rules. The main score averages results for the individual designers.

## Grade each proposal

Measure the alternatives **only after publishing the choices**. Use blocks 64 through 81 of the split, both orders. Regrade the choices against all 48 alternatives. Keep gross gains and lost starts separate even when an edit wins. If an edit makes three new starts pass and loses two, it earns one. If it breaks as many starts as it fixes, keep the original drawing. The exact random expectation averages the gains of all 48 edits after applying this same rule. The hindsight upper bound picks the best change for each question and then applies fallback too.

For each new draft subtract the table gain from the mean self-play gain over seeds. Report the signed mean over the 128 drafts including every tie. Also show the range after leaving out each draft in turn. Estimate the 2.5th and 97.5th percentiles of the paired mean by resampling 128 drafts with replacement 10,000 times using seed 7135881. Each resampled unit keeps **all three seeds** and the same competing methods. This describes sensitivity to the choice of drafts. It omits uncertainty from training, simulated physics and transfer to other gear families. These diagnostics don't change the positive-mean decision rule.

```sh
for mode in measure repeat record verify
do
    python scripts/workshop/launch_screen.py "$mode" --split answers \
        --plan "$plan" --picks "$picks" --root "$RUN" --fields "$FIELD"
done
answers=$(sha256sum reports/launch-transfer.json | cut -d' ' -f1)
for mode in record verify
do
    python scripts/workshop/grade_launches.py "$mode" --picks "$picks" --answers "$answers"
done
```

Use `record` only when first creating a report. The last `verify` command uses the archived masks, scores and proposals. It needs no live checkpoint or new integration.

### Did self-play beat the table?

**No.** The self-play designers gained 0.841 fewer passing starts per drawing than the training table. The difference was negative on 54 drawings, zero on 51 and positive on 23. Dropping any one drawing left the mean difference between −0.903 and −0.753. The paired bootstrap interval was −1.302 to −0.398 starts. These comparisons use the [locked proposals](../reports/launch-picks.json) and [20 fs estimates](../reports/launch-transfer.json).

The starting drawings passed **13,472 of 16,384** estimated launches. At least one edit helped on 126 drawings. A perfect choice in hindsight would add 768 starts. Even that would leave some starts failing on every drawing. The table recovered 55.3% of the available improvement. Individual self-play designers averaged 41.3%.

| Method | Gains before fallback | Gains after fallback | Better, tied, worse |
| --- | ---: | ---: | ---: |
| Uniform random edit | 0.092 | 1.364 | 2,723 / 815 / 2,606 |
| GPT-OSS base | 0.367 | 1.391 | 56 / 24 / 48 |
| Supervised | 1.214 | 2.135 | 212 / 44 / 128 |
| Fixed tester mix | 1.573 | 2.500 | 223 / 36 / 125 |
| Self-play | 1.471 | 2.479 | 218 / 35 / 131 |
| Self-play ensemble | 1.578 | 2.508 | 74 / 12 / 42 |
| Training table | 2.711 | 3.320 | 88 / 15 / 25 |
| Best possible edit | 6.000 | 6.000 | 126 / 2 / 0 |

Gains are means in starts per drawing. Counts before fallback include all 6,144 possible edits for the uniform expectation, 384 attempts for each three-seed method and 128 for each single policy. The ensemble combines scores before choosing a single action. It is a separate entrant. The 16 familiar examples stay outside this table. On them the training table gained 1.313 and self-play 0.979.

**Learning the tester did not improve the selected repairs.** Self-play beat the supervised starting point by 0.344 starts per drawing, with paired percentiles 0.094 and 0.622. Against the uniform tester mix the difference was −0.021, with percentiles −0.109 and 0.070. On 110 of 128 drawings those two methods tied on average gain. The trained testers found the most damaging condition on 101 of 218 trials with unequal payoffs, counting ties for the minimum. A stronger tester during play need not yield a better repair.

Look at the [individual starts](../reports/launch-transfer.json.gz) before interpreting a win. The training table kept 88 edits, fixing 680 failures while losing 255 previously passing starts. Of those repairs, 84 introduced at least one new failure. The self-play ensemble kept 74 edits and gained 581 starts while losing 260. This is a net reliability test with equal weight on starts. It cannot certify a replacement for a particular working installation.

The Spark reproduced all **884,736** estimates in reverse traversal. The [grade](../reports/launch-repair.json) and [per-drawing scores](../reports/launch-repair.json.gz) include every proposal. The 128 new drawings account for 786,432 estimates. The other 98,304 belong to the familiar examples.

## Repeat the committed proposals with shorter steps

Use the full grid at maximum steps of 5 fs and 1.25 fs. For every new draft and the familiar uniform drawing, run the unchanged drawing, the table choice and the mean-log-probability self-play choice. Where both designers choose the same repair, integrate it once per pass and give both the same result. Rebuild the full assembly for each inertia. Reverse the traversal of the drawings, step limits and starts. Compare the entire trace digest and both masks for every configuration.

Count only the starts that pass at **both** steps. For example, two runs with different sets of 117 passing starts would score less than 117 on this rule. Repeat the fallback decision based on these paired counts. Retain the signed difference if the proposal is worse. Check how many changes that would have been accepted at 20 fs would make things worse here. The original 20 fs test remains the primary comparison. Between these tests, the field grid, timestep, inertia calculation and scoring rule all change together.

```sh
fine=scripts/workshop/launch_refinement.py
for phase in measure repeat
do
    python "$fine" "$phase" --picks "$picks" --fields "$FIELD" --root "$FINE" --workers 4
done
grade=$(sha256sum reports/launch-repair.json | cut -d' ' -f1)
for phase in record verify check
do
    python "$fine" "$phase" --picks "$picks" --grade "$grade" --root "$FINE"
done
```

Set `FINE` to a new folder separate from both the training runs and the fields. The measurements depend only on the submissions. Joining them with the primary comparison requires the published 20 fs grade. Use `check` alone to score the archived fine masks.

### Which wins survived both steps?

**The table still leads.** Counting only starts that pass at both 5 and 1.25 fs, it added 424 on the 128 new drawings. The self-play ensemble added 291. Their mean difference, ensemble minus table, was −1.039 starts per drawing with paired percentiles −1.508 and −0.555. Here we compared the single combined decision, separately from the initial test that averaged three designers’ results.

| Estimated starts | Draft passes | Table gains before / after fallback | Ensemble gains before / after fallback |
| --- | ---: | ---: | ---: |
| 20 fs | 13,472 | 347 / 425 | 202 / 321 |
| 5 fs | 13,505 | 320 / 387 | 161 / 286 |
| 1.25 fs | 13,521 | 331 / 398 | 128 / 277 |
| Both finer steps | 13,323 | 357 / 424 | 143 / 291 |

These are totals. The table’s net gain changed by only one start from 20 fs to the last row. Yet only 74 of its 88 original wins remained wins. Eleven became losses, three became ties and another 21 repairs now helped. For the ensemble, 52 of 74 wins persisted, 15 became losses, seven became ties and 18 other edits now helped. An accurate total can hide a costly mistake on a particular drawing.

Of the table’s 424 additional starts, 411 came from torque control. Its accepted repairs gained 740 previously failing starts and lost 316 passing ones. The ensemble gained 589 and lost 298, for 272 additional torque starts and 19 speed starts. Fallback here re-evaluates the proposal and draft at the same resolution. Keeping every change that looked promising on the coarse screen would give different results.

The [full grid comparison](../reports/launch-refinement.json) and [launch masks](../reports/launch-refinement.json.gz) include the separate uniform example. Across 356 distinct drawings the Spark repeated 91,136 runs in reverse order. The two time steps disagreed on 997 of 45,568 start labels. The first test drawing changed from 109 passes to 110 with the table and 108 with the ensemble. Both edits reduced the 111 passes of the uniform example. The next check replaces spatial interpolation with direct contact forces.

## Does the change hold up with direct contact forces?

The [two cases](../configs/launch-repair.json) are `2131122110022231`, the first unseen drawing, and `0000000000000000`, the uniform example. Keep them separate. Neither the 20 fs grade nor the full-grid comparison can change these choices.

Take the two submitted edits on each draft, again using the training table and the ensemble of self-play designers. Run the [direct solver](mixed-teeth.md) at 925 pN nm on both steps. For a duplicate proposal, count each launch only once. Reuse a matching result from the original controls or the [six nominees](indexed-motion.md) after checking the assembly and protocol. Repeat every new measurement in reverse group order. The archive holds only the new groups and pins both sources of earlier measurements.

Report passes at each step and the intersection by starting condition. For each edit, list every start gained and lost. Show changes in mean torque only on the starts shared with its draft, as well as the score on all starts with failures counted as zero. Guaranteed torque requires every start. Separate speed and torque drives. Also compare each fine prediction with the corresponding direct launch. Keep both results visible when they disagree.

```sh
direct=scripts/workshop/launch_contact.py
prior=$(sha256sum reports/motion-trials.json | cut -d' ' -f1)
for phase in measure repeat
do
    python "$direct" "$phase" --picks "$picks" --prior "$prior" --root "$CONTACT" --workers 6
done
refined=$(sha256sum reports/launch-refinement.json | cut -d' ' -f1)
for phase in record verify check
do
    python "$direct" "$phase" --picks "$picks" --prior "$prior" --root "$CONTACT" --refinement "$refined"
done
```

Set `CONTACT` to another fresh folder. To replay just the recorded results, use `check` without `--root`. The calculations hold each rotor rigid. These two checks can expose a failure in the estimates or a change in which design leads. They cannot establish a population improvement.

### Which repairs held up under direct forces?

**The training table gained one start on the new drawing.** It fixed five failures but lost four previously working starts. With the ensemble edit, five failures became successes and six working starts failed. Keep the table edit only. On the familiar example keep the original in both cases.

Each row covers the same 128 starts on its drawing. The two direct columns use one timestep each. For **Both** a given start must pass at both steps. The estimate uses the same intersection applied to the two finer interpolated runs.

| Drawing | Proposal | Estimate | Direct 5 fs | Direct 1.25 fs | Both | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New | Draft | 109 | 108 | 109 | 107 | — | — |
| New | Table | 110 | 108 | 109 | **108** | 5 | 4 |
| New | Ensemble | 108 | 108 | 107 | 106 | 5 | 6 |
| Familiar | Draft | 111 | 111 | 112 | **111** | — | — |
| Familiar | Table | 110 | 110 | 111 | 110 | 2 | 3 |
| Familiar | Ensemble | 109 | 111 | 109 | 109 | 2 | 4 |

On the new draft the table edit tied the original at **each step separately**. It gained one because the successful starts overlapped more across steps. The [individual decisions](../reports/launch-contact.json) changed 11 times across 768 comparisons between direct runs at the two timesteps. Against the direct intersection, the interpolated estimate incorrectly accepted nine starts and rejected three. It still gave the correct net change for all four edits.

All six drawings passed 63 of the 64 prescribed-speed starts. All gains and losses came under torque control. On the 103 starts that passed for both the new draft and the table edit, the lower of the two torque readings per start improved by 0.114 pN nm on average. Across the 64 torque-controlled starts, counting misses as zero, mean delivery increased from 584.19 to 597.49 pN nm. No drawing passed every start with either motor.

We reused the 256 direct measurements of the uniform control. The Spark measured the remaining 1,280 twice in opposite traversal orders. Both passes over 433,440,000 steps gave the same [launch records](../reports/launch-contact.json.gz). This comparison tests two particular repairs per drawing. Both drafts use the same gear family.

## Choose one tooth with a trained player

Download the [12 launch adapters and saved scores](https://huggingface.co/nicktitterton/nanollm/tree/start-players). The CPU example uses the two specified Start Repairs tables. A full training and evaluation replay needs the entire dataset.

```sh
python scripts/download_experiments.py start-players
export MODEL=faf4a60a8637bae7d8d3815fc4c09eb6882e2b2647d23b238afbd6e5c9a80f8f
# To replay the training and evaluation audit
python scripts/download_experiments.py start-repairs
```

The [CPU example](../scripts/workshop/try_start.py) reads just the prompts and decisions for one split. It uses no trial outcomes and does not open the base checkpoint. For both commands below the default request is test index zero. The reported cut replaces a single digit in the draft. The paired tester chooses a start type separately.

```sh
atompile download start-repairs --table requests test --table decisions test --limit-mb 6
python scripts/workshop/try_start.py --policy league --seed 2731503
python scripts/workshop/try_start.py --policy ensemble
```

For a saved question on the GPU, add `--live --checkpoints "$CHECKPOINTS" --model-sha256 "$MODEL"`. Preserve the original group of 16 prompts for the numerical replay. For a new draft supply its 16 digits and 128 observed pass flags. In the hexadecimal form, code zero is the least significant bit of the rightmost digit. The following example uses **synthetic** feedback for the uniform gear. It says only start zero failed.

```sh
printf '%s\n' '{"draft":"0000000000000000","passed":"fffffffffffffffffffffffffffffffe"}' > request.json
python scripts/workshop/try_start.py --live --policy ensemble --request request.json \
  --model-sha256 "$MODEL" --checkpoints "$CHECKPOINTS"
```

Use [the corrected script](release-1.0.md#sending-a-new-gear-to-start-players) for this example. On the Spark the public ensemble chose action 31, cut 2 on tooth 10 (numbered from zero), giving `0000000000200000`. This checks that the example runs. Its starting observations were invented for the example.

Here the model sees a single prompt. The original run grouped several prompts for each forward pass, which can affect numerical rounding near ties. Verify the proposed cut in the geometry and force models before accepting it. The inference command has no information about the consequences of an unseen edit. The 48 scores are relative preferences and give no forecast of the pass count.

The export contains a separate rank-16 adapter for each of the four roles and three seeds. Compare each adapted designer with the base model in the same context and subtract the logits in float32. Keep only the three legal replacements at each marker. For the ensemble, average log probabilities over the three self-play designers. For the tester, use the eight digits after the final marker. See [the decoder](../src/atompile/start_actions.py) and [the scorer](../src/nanollm/workshop/start_player.py).

To audit a full download use the training environment. The first check recovers the learning targets and rewards from the public game tables, reads every saved optimizer trace and loads each adapter with PEFT. The second needs the full checkpoint and computes all test and example logits again.

```sh
python scripts/workshop/export_starts.py audit --verify --model-sha256 "$MODEL" \
  --checkpoints "$CHECKPOINTS"
python scripts/workshop/replay_starts.py --verify reports/start-players-replay.json \
  --model-sha256 "$MODEL" --checkpoints "$CHECKPOINTS"
```
