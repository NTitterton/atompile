# Can a designer improve the same gear three times?

After changing one tooth, a second change affects a different gear. Give every designer three attempts on the same draft. After each trial, install the proposed drawing if and only if it passes more starts. Show the designer the currently installed cuts and the 128 outcomes on that drawing. Keep track of every submission, including edits that lost starts and were reversed.

## Change how the correction is trained

In [Neighbor Repairs](neighbor-repairs.md#why-did-the-trained-players-make-so-few-changes), a designer corrected a signed estimate of how many starts each edit would gain. The common shift in the 48 logits for a drawing left very little difference between some corrections. We saw this on the submissions, before inspecting their grades. The [new protocol](../configs/three-repairs.json) tests one change during training. The centering diagnostic on previously trained weights remains a separate comparison.

For each legal edit subtract its frozen GPT-OSS-120B logit from its adapted logit in float32. Convert the 48 differences to float64 and subtract their mean within the drawing. Apply the hyperbolic tangent. Add twice the estimated change from the nearest-pair fit. Now a common shift cancels out of the designer’s correction. Its gradient cancels too. Give the supervised reference policy the same treatment. Keep the tester unchanged.

Use the same 512 earlier training drawings, fold assignments, prompts, frozen layer outputs, optimizer, three seeds and update order as in [the original comparison](neighbor-repairs.md#a-new-panel-and-a-second-designer). Four epochs of supervision lead to two separate six-epoch continuations, one against a uniform tester and one in simultaneous self-play. Each tester challenges one of eight start conditions. Fit low-rank adapters to the four attention projections of the last block. Train on the original single-edit payoffs. We evaluate repeated use of that policy. There is no training on the outcome of the third move.

## Hold out entire paths

Draw 128 new gears. Reject an unbalanced gear or one with an unbalanced first edit. Exclude all previously considered patterns in both single-edit studies, the 6,656 earlier motion candidates and the [6,144 new search words](cut-order.md#which-drawings-did-the-rules-favor), including rotations. Apply the exclusion to the initial drawing, every possible first change, and any later edit considered for submission.

Require at least **seven different cuts** between every two starting patterns even after rotating the first relative to the second. Each policy can move at most three positions away from its initial drawing in three attempts. The two reachable neighborhoods cannot share a drawing, even after rotation.

The [128 frozen drafts](../reports/three-repairs-plan.json) took 1,216 draws. The distance rule rejected 1,086. Eligibility checks rejected two more. There were 69,239 excluded rotation classes and 17,619 unbalanced words. The first accepted draft for direct contact replay is `1300302023201233`.

## Give each policy three attempts

All policies see the same 16 positions with four cuts each. One action substitutes a different cut on one tooth without changing mass. Skip illegal proposals and words that the same policy has already tried on that draft. Break ties by tooth, then replacement digit. The ensemble of each fitted policy averages log probabilities across all three seeds. Compute the correction across all 48 single edits before masking unavailable actions.

| Policy | How it chooses the next change |
| --- | --- |
| Local pairs | Recompute the fitted geometric scores from the current drawing. |
| Fixed order | Keep the initial ranking of substitutions. Skip a tooth once it has been changed on the installed gear. |
| Table | Recompute the earlier training table for the current drawing. |
| Random | Draw an independent order for each draft and attempt. |
| Original | Combine the earlier nearest-pair estimate and three uncentered self-play designers. |
| Recenter | Use the same trained designers and subtract the row mean only during inference. |
| Supervised | Use the new training rule and stop at the supervised weights. |
| Uniform tester | Use the new training rule against a fixed uniform opponent. |
| Centered self-play | Use the new training rule through both stages, ending against a learned opponent. |

On rejection, the same current drawing gets its next untried move. A policy never receives another policy’s measurements. The simulator can reuse an identical trial across policies. Each still pays one attempt. If a policy has no untried legal repair, retain the current grade. Fix the parent list before measuring it, and commit every round’s proposals before launching any new drawings for that round.

## What decides the comparison?

**Primary outcome.** Compare the gain in passing starts after three attempts for centered self-play minus original self-play. Run the 20 fs launch screen at 925 pN nm. Report the paired difference averaged over all 128 drafts, resampling whole drafts together as in [Neighbor Repairs](neighbor-repairs.md#a-new-panel-and-a-second-designer). Keep every draft regardless of how many edits worked. The controls include whether recomputing the geometric estimate helps over simply trying the initial ranking in order.

**Recheck the submitted paths.** Recalculate each visited drawing using the full grid and rebuilt inertia at 5 fs and 1.25 fs. Count only starts passing both. Keep the installed drawings selected in the original run. Compare each of them with its original parent. Also check which individual accept or reject decisions the finer estimates disagree with. On the first draft only, repeat the complete paths for local pairs, original and centered self-play with direct contact integration. No rotation, draft or edit is selected after seeing the results.

All outcomes describe the same simulated 8-tooth driver, 16-tooth follower and fixed installation. They leave open whether the rule transfers to new hardware, works with bending teeth or permits long operation.

## Did the new training rule change the repairs?

Yes, on the training problems. Each cell gives **net additional passing starts retained after rejecting unhelpful edits** over the 512 drafts, followed by the number of decisions different from the local-pair estimate. The same out-of-fold local estimates alone retained 1,833 additional starts. The adapters trained on these labels. This comparison tests whether they learned to make different choices. Only the new panel tests whether those choices carry over.

| Seed | Original self-play | Centered supervised | Centered uniform tester | Centered self-play |
| --- | ---: | ---: | ---: | ---: |
| 2731503 | 1,833 / 1 | 1,752 / 116 | 1,890 / 125 | 1,873 / 123 |
| 2731504 | 1,844 / 36 | 1,794 / 111 | 1,862 / 128 | 1,883 / 132 |
| 2731505 | 1,822 / 22 | 1,749 / 108 | 1,881 / 109 | 1,875 / 106 |

Both kinds of game updates reversed the decline after supervision. Against a uniform tester the centered designers retained more starts than the self-play designers in two of three seeds. That makes the fixed opponent an important control.

The [training record](../reports/centered-fit.json) covers 12 checkpoints, 24,576 example presentations including 18,432 games, and 1,536 batch updates. Each seed branches into two continuations from the same supervised checkpoint. The GPU fit on the Spark took 393.59 seconds with cached prefix states and peaked at 7.92 GB of allocated device memory. The independent CPU loss calculation differed from the recorded averages by at most 8.89 × 10⁻¹⁶. Compare with the [earlier run](../reports/neighbor-fit.json).

## Did recomputing the repair help?

**Recomputing the local scores after each installed change recovered 124 additional starts** compared with keeping the original ranking. These two rules started with identical choices and ended with the same number of improved drafts. Their final drawings differed on 63 drafts. Recomputing won on 46, tied on 72 and lost on 10. Its average advantage was 0.969 starts per draft, with a paired 95% interval of 0.617 to 1.336.

The primary question was whether centering the model’s correction during training helped relative to the original self-play rule. **The centered ensemble gained 867 starts, the original gained 881.** The difference was −0.109 per draft (95% interval −0.336 to 0.117). Eighteen drafts favored centering, 23 favored the original and 87 tied. Centering changed the proposals but gave no clear improvement in final performance.

| Policy | Gain after one | After two | After three | Drafts improved | Starts recovered | Starts lost |
| --- | --- | --- | --- | --- | --- | --- |
| Local pairs | 397 | 706 | 886 | 114 | 1,154 | 268 |
| Fixed order | 397 | 634 | 762 | 114 | 1,052 | 290 |
| Table | 376 | 585 | 724 | 105 | 1,013 | 289 |
| Random | 155 | 248 | 348 | 95 | 632 | 284 |
| Original | 405 | 700 | 881 | 114 | 1,147 | 266 |
| Recenter | 397 | 690 | 856 | 113 | 1,119 | 263 |
| Supervised | 414 | 700 | 879 | 116 | 1,140 | 261 |
| Uniform tester | 406 | 691 | 863 | 115 | 1,138 | 275 |
| Centered self-play | 406 | 694 | 867 | 115 | 1,140 | 273 |

Gains are cumulative changes in the number of passing starts on installed drawings relative to the 13,485 initial passes. Recoveries and losses compare individual starts after the last attempt with their initial status. Reversals erase the rejected edit, but still use an attempt. A total of 3,456 attempts on 128 drafts used 1,534 distinct drawings including the originals. Both traversals of all 196,352 launches on the Spark matched.

With the centered rule, a learned tester beat a uniform tester by four starts (0.031 per drawing, interval −0.055 to 0.109). Those two ensembles ended with the same drawing on 122 drafts. The nearby-pair rule alone gained 19 more starts than centered self-play (self-play minus pairs −0.148 per draft, interval −0.391 to 0.086).

The [round summaries](../reports/three-repairs.json) and [attempts in order](../reports/three-repairs.json.gz) include the unchanged drafts. These grades use the original 20 fs screen. The shorter-step checks keep each of these paths fixed.

## Would the same paths work at shorter time steps?

**Recomputing the score after each installed repair still helped.** The nearby-pair rule gained 121 more starts than following its original order. That is 0.945 per drawing, with a paired 95% interval of 0.570 to 1.336. It finished ahead on 45 drawings, tied on 71 and behind on 12.

We kept all three proposals and decisions from the 20 fs run. No one could replace a rejected edit or roll back a new loss during this check. The first three numeric columns give the net change from each policy’s original 128 gears to its installed gears after three attempts. The last two count gears on which the final change was positive or negative when each start had to pass at both smaller steps.

| Policy | 5 fs | 1.25 fs | Both | Better | Worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local pairs | 781 | 770 | **834** | 108 | 3 |
| Fixed order | 671 | 663 | 713 | 106 | 5 |
| Table | 610 | 600 | 655 | 97 | 6 |
| Random | 203 | 232 | 219 | 66 | 23 |
| Original | 770 | 761 | 828 | 109 | 2 |
| Recenter | 748 | 755 | 810 | 106 | 2 |
| Supervised | 772 | 756 | 822 | 108 | 5 |
| Uniform tester | 734 | 734 | 792 | 109 | 3 |
| Centered self-play | 733 | 741 | 792 | 108 | 4 |

At both steps together, the original gears started with 13,310 passes. Centered self-play finished 36 starts behind the earlier self-play policy. The paired difference per draft was −0.281 with interval −0.609 to 0.016. Training against a uniform tester gave the same total as centered self-play. The two policies tied on 124 gears and won twice each.

For centered self-play, **39 of 242 accepted edits** stopped looking like improvements. Twenty lost starts on balance and 19 tied. Another 60 proposals that the original screen rejected would have helped under this criterion. These are local comparisons with the installed parent at each step. Changing an earlier decision could also have changed the later proposals.

Both passes over the [392,704 estimates](../reports/three-repairs-steps.json.gz) matched on the Spark. Of 196,352 starts on 1,534 distinct drawings, 3,532 changed status between the smaller steps. Requiring both steps changed 7,829 statuses relative to the 20 fs screen. The [full report](../reports/three-repairs-steps.json) keeps every policy and round. All three estimates use rigid teeth.

## Did direct forces change the decision?

**All nine attempts still left the first draft in place.** The three policies tested four distinct changes. The first two proposals were common to all three. On the last attempt the centered ensemble changed a different tooth from the other policies. Neither choice produced a net gain, even though each fixed several failures.

| Attempt | Drawing | Passes on the grid | Passes with direct forces | Gained | Lost |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial | `1300302023201233` | 109 | 107 | — | — |
| First, all three | `1300302013201233` | 102 | 101 | 5 | 11 |
| Second, all three | `1300302033201233` | 106 | 106 | 7 | 8 |
| Third, local pairs and original self-play | `1300300023201233` | 105 | 107 | 5 | 5 |
| Third, centered self-play | `1300302003201233` | 102 | 107 | 6 | 6 |

Passes require both 5 fs and 1.25 fs. Gains and losses compare direct results with the initial drawing under the same starting conditions. The grid estimates rejected both third proposals by several starts. The direct calculations brought both to a tie. Each proposal still falls short under the [stricter rule](protected-starts.md) of keeping every previous pass.

Across all five drawings the grid and direct calculations agreed on 622 of 640 starts. The grid missed 11 successes and counted seven failures as successes. The two step sizes disagreed on 19 direct outcomes. The Spark repeated all [1,280 direct launches](../reports/three-repairs-direct.json.gz) in reverse order. The [comparison](../reports/three-repairs-direct.json) covers only the first draft chosen in advance. It cannot rank these three policies on the other 127.

## Fit the centered adapters

Use the [training environment](../AGENTS.md#checks) and the [original launch cache](launch-repair.md#train-and-independently-replay-the-losses). Use a fresh output directory in `RUNS`. Set `CK` to the parent of the local checkpoint and `PREFIX` to the same activation directory used in the earlier comparison. Check the Git revision first. The loader verifies source and input digests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
series_digest() { python -c 'from pathlib import Path; import sys; from atompile.fetch import digest; print(digest(Path(sys.argv[1])))' "$1"; }
fit=scripts/workshop/centered_fit.py
tokens=$(series_digest reports/launch-tokens.json)
centered_fit() { python "$fit" "$@" --tokens "$tokens" --output "$RUNS/models" --checkpoints "$CK"; }
centered_fit --fit --cache "$PREFIX"
centered_fit --verify
```

Use `--record` before `--verify` when the training report is absent. The [CPU audit](../src/nanollm/workshop/centered_loss.py) verifies frozen predictions, training examples, batch order and cached inputs against the earlier uncentered run. It also reconstructs the supervised and game losses independently. The [tests](../tests/test_centered_fit.py) compare the two update loops directly and verify the gradient of the centered correction.

## Reproduce the panel and measurements

The [environment](../src/atompile/repair_series.py) enumerates edits in position order, then ascending digit order skipping the installed digit. A proposal records the current word, a 12-digit hexadecimal eligibility mask with bit zero for action zero, the action index and its resulting word. It spends the attempt even if another policy had already tried the same word. The fixed ranking excludes changed positions, so any available action still refers to the same substitution as in the initial ordering. The random order shuffles indices 0 through 47 from a fresh Python generator seeded with 260105282 plus three times the zero-based draft index plus the zero-based attempt index.

Use the same contact [field cache](launch-repair.md) and native build. Set `FIELDS` to the directory containing the indexed fields. Use the `series_digest` shell function above. The plan is deterministic. To create it on an empty checkout run `draw` before `validate`. Keep an immutable copy of each input before measuring any proposals.

```sh
series=scripts/workshop/repair_series.py
python "$series" validate
plan=$(series_digest reports/three-repairs-plan.json)
launch_turn() {
  turn=$1
  commit=$2
  for phase in measure repeat verify
  do
    python "$series" "$phase" --turn "$turn" --plan "$plan" --commit "$commit" \
      --root "$RUNS/trials" --fields "$FIELDS" --workers 4 || return 1
  done
}
launch_turn 0 "$plan"
```

For each later turn use the digest of that turn’s **choice** record for `commit`. Use `record` before `verify` when creating the launch records. A second process repeats both word order and start order in reverse. To check a published turn on CPU without field files, replace the three phases in the loop with `check` alone. The reader reconstructs earlier submissions and the installed drawing at each attempt. It requires a single launch record per distinct new word, the original draft order and a complete set of nine policies.

## Submit pending repairs

Use separate folders for each prediction pass. Set `EARLY` to the path of the trained [Neighbor Repairs](neighbor-repairs.md) adapters, `RUNS/models` to the centered training folder and `CK` to the parent of the checkpoint. Keep the same working directory for all turns.

```sh
submit_turn() {
  try=$1
  before=$((try-1))
  observed=$(series_digest "reports/three-repairs-starts-$before.json")
  move() {
    python scripts/workshop/repair_order.py "$@" --plan "$plan" --turn "$try" \
      --observed "$observed" --checkpoints "$CK"
  }
  move tokens || return 1
  for pass in first repeat
  do
    move predict --reference "$EARLY" --models "$RUNS/models" \
      --output "$RUNS/move-$try-$pass" || return 1
  done
  move verify --output "$RUNS/move-$try-first" --repeat "$RUNS/move-$try-repeat" || return 1
  submission=$(series_digest "reports/three-repairs-choices-$try.json")
  move check --picks "$submission"
}
submit_turn 1
```

Use `move record` with the same arguments as `move verify` to create a new receipt. After publishing the choices, run `launch_turn 1 "$submission"`. Alternate submissions and measurements through turns 2 and 3. The check step replays the rankings from saved raw scores on CPU. It does not use a checkpoint.

Each new prompt describes one installed word and the result of its 128 launches. Identical inputs share the same scores regardless of which policy currently uses the drawing. The [inference code](../src/nanollm/workshop/repair_order.py) sorts new words, repeats the first row of the final group until its size reaches 16, then discards the padding. Each prompt yields 72 frozen scores, 64 scores for each of 12 designers and eight scores for each of three new testers. Two independent passes must agree on the prompt activations and all 864 float32 scores per real prompt. The [decoder](../src/atompile/repair_order.py) recomputes every designer ranking from those scores and the same 336 geometric terms. The tester readouts are for inspection only.

## Score the installed drawings

The [path grader](../src/atompile/repair_rounds.py) always follows the accept and reject decisions made on the 20 fs screen. It reports the proposed drawing’s change from the installed drawing and the gains of the proposed and installed drawings relative to the initial draft. It also reports the number of starts gained and lost separately. A positive net score can hide a lost start.

At finer resolution an installed edit can turn out flat or worse. A rejected one can prove beneficial. The record counts both kinds of reversal without retroactively changing the installed design or the next request. The paired interval uses 10,000 resamples of whole initial drafts with seed 260102732.

```sh
last=$(series_digest reports/three-repairs-starts-3.json)
python scripts/workshop/repair_rounds.py verify --plan "$plan" --last "$last"
```

The verification checks the complete submission history through the third launch record. Use `record` first to make the summary and path archive when absent.

## Repeat the exact proposals

Use [the same pass criterion](../src/atompile/repair_checks.py) for every installed drawing and for the original. A start counts only if it works at 5 fs and at 1.25 fs. Intersect the two sets of successful starts *before* counting. Two runs can agree on their totals and fail on different launches.

For the finer field estimates, rebuild the moments of inertia from the atom lists. Reverse the order of the panels, words, timesteps and launches on the second pass. For direct contact forces use the same native code and both timesteps on the first draft. Reverse the queue of 16 starting positions per drawing and timestep. Each position has eight launch conditions. These direct runs check the three selected paths only. They cannot measure the population error rate.

```sh
three_score=$(series_digest reports/three-repairs.json)
recheck() {
  kind=$1
  shift
  python scripts/workshop/repair_checks.py "$kind" "$@" --score "$three_score" \
    --root "$RUNS/recheck-$kind" --workers 4
}
for phase in measure repeat
do
  recheck fields "$phase" --fields "$FIELDS" || exit 1
done
recheck fields verify
steps=$(series_digest reports/three-repairs-steps.json)
for phase in measure repeat
do
  recheck direct "$phase" || exit 1
done
recheck direct verify --refinement "$steps"
```

Run `record` before each `verify` if starting without the reports. Use just `recheck fields check` and `recheck direct check --refinement "$steps"` with the published files to regrade without launching any gear.

## Follow a repair path

Get the [public repair-paths tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-paths) with the [reader installation](data.md#install-just-the-reader). Run these commands from the repository root.

```sh
python scripts/download_experiments.py repair-paths
export MANIFEST=f6bd9d9c4ba9662ef23adc5f85a3c3bd573bef9deec102bc9c5eb098bfb57d43
```

The [reader](../src/atompile/repair_paths.py) and [archive builder](../scripts/workshop/pack_paths.py) use a source checkout.

There are 128 drafts with IDs 1,168 through 1,295. The reader uses zero-based positions. The requests table contains **only the original reports**. For example, here is how to show the prompt for draft 1,174, then replay the three proposals by the centered self-play ensemble.

```python
import os
from atompile import repair_paths as paths

db = paths.evidence(sha256=os.environ["MANIFEST"])
print(paths.ask(db, 6)["prompt"])
job = paths.follow(db, 6, "league")
for turn in (1, 2, 3):
    observation = job.before(turn)
    move = job.step(turn)
    print(observation["current"], move["action"], move["gain"],
          move["loss"], move["accepted"], move["starts"])
print("Change from the original", job.gain)
```

| Attempt | Action | New passes | New failures | Keep change? | Passing after decision |
| --- | ---: | ---: | ---: | --- | ---: |
| 1 | 31 | 10 | 10 | No | 103 |
| 2 | 32 | 11 | 5 | Yes | 109 |
| 3 | 18 | 4 | 1 | Yes | 112 |

Action 31 changes tooth ten on `3103102322300201`. It moves ten failures to other starts, leaving the total unchanged, so attempt two begins on the original gear. The prompt stays the same. Its `eligible` mask has changed. Bit 31 is now clear. Action 32 tries another cut on the same tooth. The third action changes tooth six on the drawing installed after attempt two. The nearby-pair estimate and original self-play player made exactly the same three choices on this draft.

Use `requests/test` for prompts only. A path also needs `attempts/test` and `outcomes/screen`. Paths are recorded examples, with no labels for untried alternatives. Calling `paths.replay(db)` on the complete archive checks all 3,456 moves. It rebuilds the sampled drafts from the exclusion sets, reconstructs the model rankings from 337,824 scores on 391 distinct inputs, and regrades the coarse, finer and direct launch panels. No model checkpoint or GPU is needed.

To give another player **one observation before a decision**, read only `openings` for the turn in question. Choose `first`, `second` or `third`. This table covers the five model paths. Each row contains the current drawing, pass mask, text prompt and available actions. It gives the round and position at which this drawing first needed a model prediction. It excludes the proposal, its result and the decision to install it.

```python
current = paths.before(db, index=6, turn=2, policy="league")
assert current["source"] == 1
assert not int(current["eligible"], 16) & (1 << 31)
print(current["prompt"])
```

Here the second decision reuses a score from the first batch. Read `predictions/first` and use `paths.readout(db, current)` to recover the raw scores. In a fair comparison expose only the observation to a competing policy. Later observations depend on earlier actions, so comparing proposals on a recorded path answers a different question from running an independent policy for three turns.

### Rebuild the tables

After recording all measurements, use fresh output paths for the [builder](../scripts/workshop/pack_paths.py). Use the printed SHA-256 as `MANIFEST`. In a checkout with the published receipts and a matching local archive, run only the last command.

```sh
python scripts/workshop/pack_paths.py build
python scripts/workshop/pack_paths.py audit --sha256 "$MANIFEST"
python scripts/workshop/pack_paths.py audit --sha256 "$MANIFEST" --verify
```

## Try a centered designer

Download the [12 GPT-OSS-120B adapters and saved scores](https://huggingface.co/nicktitterton/nanollm/tree/centered-players). Use the [tables above](#follow-a-repair-path) to replay the saved decisions without running the model.

```sh
python scripts/download_experiments.py centered-players
export MODEL=556630fa8a5cc9928d07a01c78df48b62c77ad3624991b5085d4c57a00b87205
```

The [decoder](../src/atompile/centered_designer.py) can score one step from the recorded predictions on a CPU. For a fresh input use the [GPU installation](../AGENTS.md#checks) and set `CK` to the base checkpoint root.

```sh
reader=scripts/workshop/try_centered.py
python "$reader" --manifest "$MANIFEST" --index 6 --turn 2
python "$reader" --manifest "$MANIFEST" --index 6 --turn 2 --policy league --seed 2731503
python "$reader" --manifest "$MANIFEST" --index 6 --turn 2 --policy base
```

The default is the three-seed self-play ensemble on its own recorded path. Compare `unrestricted`, the highest of the 48 scores, with `choice`, the best of the still available actions. Here the two values are 31 and 32. When the drawing stays the same, the player reuses the earlier scores. For a single self-play seed the output also includes the tester’s choice.

Use `--path supervised` to start from the observations that the supervised ensemble actually received, for example. The path option selects an observation. The policy option selects who acts on it. Choosing a different action leaves the recorded next turn unchanged. To test a different trajectory, simulate each proposed drawing and supply fresh launch measurements.

For a live decision, supply a JSON file as in the [one-tooth example](launch-repair.md#choose-one-tooth-with-a-trained-player). It contains `draft` and `passed`. An optional `eligible` field gives the available actions as 12 lowercase hexadecimal digits with action zero at the low bit. To bar action 31 only, use `ffff7fffffff`. In this mode the caller supplies the mask. Omit it to consider every replacement. The single-question calculation may round differently from the original batches.

```sh
python "$reader" --live --model-sha256 "$MODEL" --checkpoints "$CK" --request request.json
python "$reader" --live --model-sha256 "$MODEL" --checkpoints "$CK" \
  --manifest "$MANIFEST" --index 6 --turn 2
```

### A two-option live request

To check the mask before connecting a simulator, put this synthetic observation in `request.json`. Only actions 9 and 11 are available.

```json
{"draft":"0000000000000000","passed":"fffffffffffffffffffffffffffffffe","eligible":"000000000a00"}
```

```sh
python "$reader" --live --policy ensemble --model-sha256 "$MODEL" \
  --checkpoints "$CK" --request request.json
```

With the downloaded weights on the Spark, one request at batch size one gave `unrestricted = 4` and `choice = 9`. The edit changed the fourth digit to 1, giving `0001000000000000`. The geometry rule also preferred 9. The input token digest was `8ec4c2aca873906dd5854106c8a3e7f3a0304c6662d01aab7c9dd418f371012e`. This checks that the live model obeys the allowed actions. The supplied start mask is artificial and says nothing about how that drawing runs.

### Rebuild the players

The [exporter](../scripts/workshop/export_centered_players.py) expects the folder of centered training outputs and the first prediction folder from each turn. The [replay](../scripts/workshop/replay_centered_players.py) evaluates the base checkpoint and twelve centered adapters on the 391 inputs. It also checks the archived scores for the earlier, uncentered controls. Those earlier weights are distributed separately. Use the dataset digest for `MANIFEST` and the model digest printed by the exporter for `MODEL`. Use fresh output paths to rebuild. To check a published archive with existing receipts, run the audit with `--verify` and only the last replay.

```sh
seal=$(series_digest reports/three-repairs.json)
weights=scripts/workshop/export_centered_players.py
python "$weights" build --models "$RUNS/models" \
  --predictions "$RUNS/move-1-first" "$RUNS/move-2-first" "$RUNS/move-3-first" \
  --seal "$seal" --manifest "$MANIFEST"
python "$weights" audit --model-sha256 "$MODEL" --checkpoints "$CK"
replay=scripts/workshop/replay_centered_players.py
python "$replay" --model-sha256 "$MODEL" --checkpoints "$CK" --record reports/centered-players-replay.json
python "$replay" --model-sha256 "$MODEL" --checkpoints "$CK" --verify reports/centered-players-replay.json
```
