# Where should the material go?

A designer gets one gear and a fixed inventory of carbon and hydrogen. It can move material from any eligible patch of the exposed interior to another. Strengthen the response to a local load, including the direction where the change helps least. The eight directions matter because a small gain on average can hide one much weaker spot.

In [Sectors](sectors.md) the designer saw six assembled trades. Here it sees separate lists mixed together. One entry might say “take an eight-carbon chain here” and another “there is room for eight there”. The designer scores each endpoint. The decoder adds scores and compares **all legal pairs**. A high score for the best chain in each list helps only if the two can coexist. The designer sees rounded locations and a rough estimate from a whole-rim calculation. It gets no equilibrium result for a changed gear before choosing.

## Which edits count?

Use the [same atom and bond rules](material-swaps.md). One path comes out, a path of the same length goes in and the boundary gets new hydrogen caps. Check geometry, connectivity, mass, carbon bonds, balance and the inverse exchange. Keep the mount and the teeth. There is no preference for symmetry or for breaking it. This tests one class of surface rearrangements on a diamond lattice.

Start with the same 996 training drawings and 440 evaluation drawings used in Sectors. Exclude every possible training exchange in either direction from evaluation, including unused pairs. Exclude earlier Sectors test and Edit Ranking trades, previously offered children, training bodies and legal training children. Reject moves from training onto a reserved evaluation parent. Keep and count repeats within a split. Report drawings with no remaining move. These are **known parent designs**. The transfer question concerns fresh trades on two other kinds of search history. A prospective machine benchmark needs new families too.

## Can we afford to test every trade?

On training drawing `opening.0004`, a construction check accepted 807 of 848 pairs before historical exclusions. Applying sixteen local loads to each changed drawing from scratch would repeat much of the same calculation. The [response code](../src/nanollm/workshop/chain_response.py) instead does the following.

1. Hold the hub. Factor the parent spring matrix once. Solve for the displacement under eight unit torques and eight more rotated by half a sector. Record the response to point forces on just those coordinates touched by the candidate chains.
2. For each path, eliminate its own displacements by minimizing its spring energy with the surrounding sites fixed. Write the remaining energy as a sum of squares in the shared coordinates. For a removal, subtract this contribution. For a restoration, add the new one. A spring across two bonds needs its intermediate site. Omit restored terms that would require a removed site.
3. Apply the positive change first, then the negative one. Both use the same parent response. The calculation includes the displacement at the cut caused by a force at the fill. Ignoring this coupling can change the result. The cut on its own may even be unstable.

This solves the linear spring equations. The estimate shown to a player leaves the parent displacements fixed and uses the full rim. The grade allows the whole free network to relax under a local load. Neither calculation establishes that a carbon structure will survive an atomistic test. The [original free-rim comparison](sector-flex.md) uses known menus. The [new comparison](flexible-exchange.md) will test the selected exchanges in the same fixtures and check recovery after each push.

On three training drawings, 39 comparisons with full solves across all sixteen load positions gave maximum relative stiffness error below 4 × 10⁻¹⁵. This includes three parent results, eighteen earlier choices and eighteen further checks spaced through the available moves. The [protocol](../configs/open-exchange.json) sets the tolerance, direct checks near rounding boundaries, repeat rules and treatment of failed solves for the complete experiment.

## What will the players learn?

Start three runs of GPT-OSS-120B at the original weights. Teach the designer to choose moves with the best worst-direction improvement. Then give one copy an opponent choosing a direction uniformly and another copy a trainable opponent. Compute the expected reward over the full legal action set during training. Each side gets half its signal from the worst direction and half from the direction the opponent selects. Train only the four attention projections in the final layer with rank-16 adapters.

The main comparison is self-play against supervision on the weakest gain. Average the paired seed differences for each nonempty drawing, then average over drawings. Also compare the unmodified model, a uniform legal move, the first legal move, two engineering estimates and a linear fit. Repeat the decisions in reverse presentation order and test every choice under the shifted loads. Retain all seeds and both search histories. Ask separately whether **all eight** stiffness gains reach 0.2%. A gain is relative to each starting drawing. The task rewards stiffness and does not target a particular compliant range.

Publish the legal moves before fitting. Commit predictions and controls before grading the evaluation games. Keep each numerical failure in view.

## Build the chain inventory

Use the source checkout with the [simulation dependencies](../AGENTS.md#checks). Start with a new output directory for your intermediate drawings. To build both files from scratch, also put aside the published `reports/exchange-parents.json` and `reports/exchange-parents.json.gz` if present. To check only the two files, run the final command.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/workshop/open_exchange.py record --workers 3
python scripts/workshop/open_exchange.py repeat --workers 3
python scripts/workshop/open_exchange.py check
```

The [screen](../src/nanollm/workshop/chain_pairs.py) checks every potential trade in physical order and then in reverse. It saves one character per candidate so rejected edits can be traced back to their exact paths. The first applicable reason wins. Exclusions for historical trades and drawings precede any geometry calculation. The second run must give the same inventory, including all features and rejections.

Each row points back to a Sectors drawing by `id` and `parent`, its carbon digest. A chain records its sign (−1 to remove, +1 to restore), list of lattice sites, azimuth in degrees, mean position in tenths of an ångström (radius and z) and the estimated cost or gain in parts per million. A pair contains two zero-based chain indices in removal then restoration order. The [portable decoder](../src/atompile/open_exchange.py) checks the inventory and applies a trade to the original list of deleted carbons. All identities refer to the same numbered source lattice.

## How many exchanges survived?

Across 1,436 starting drawings there were **656,187 legal trades** in the [checked inventory](../reports/exchange-parents.json). Every parent has at least 44 choices. For one training gear there are 2,415. The [compressed inventory](../reports/exchange-parents.json.gz) retains every decision of the screen. Reversing the order of the checks gave the same outcomes.

| Count | Training | Evaluation |
| --- | ---: | ---: |
| Starting drawings | 996 | 440 |
| Candidate pairs | 683,962 | 309,393 |
| Pairs after all checks | 541,980 | 114,207 |
| Median choices per parent | 564 | 282.5 |
| Fewest to most choices | 44–2,415 | 59–455 |
| Distinct exchanges, counting both directions together | 112,348 | 9,458 |
| Distinct resulting drawings | 541,732 | 113,676 |

On the training side, balance ruled out 141,473 pairs, cap clearance ruled out 275 and connectivity ruled out 234. For evaluation, 61,509 had a candidate exchange in training, 87,982 matched an earlier evaluation exchange, 13 would produce reserved drawings and 45,682 failed balance. These are first reasons. Do not treat the excluded pairs as known mechanical failures.

The same swap can act on many different bodies. Even after excluding all training pairs, there are only 9,458 distinct exchanges in 114,207 evaluation choices. The starting drawings share search histories too. Record all of them and compare the fixed and updated search families separately. Membership in this inventory establishes the geometric checks only. It gives no stiffness or recovery result.

## Check the numerical error where it matters most

One earlier training drawing, `opening.0476`, is unusually soft. The largest sector improvement in its original six trades exceeds 52 million parts per million. The initial reduced solve differed from the direct values by at most 1.44 × 10⁻⁸ in relative stiffness there. That met the tolerance but could move a rounded improvement by a whole unit.

For every point force, the solver now reapplies the springs to the solution and solves a second time with the remaining force imbalance. This brought the maximum difference on those six trades to 1.36 × 10⁻¹³ or less. All 96 rounded readings matched. [The regression check](../tests/test_chain_response.py) uses the full direct answers. Large fractional gains on these drawings can reflect very low initial stiffness.

Each new parent gets a [direct solve](../src/nanollm/workshop/exchange_forces.py). If the error in the work identity before refinement exceeds 10⁻⁹, rebuild every trade directly too. Elsewhere, rebuild all trades close to rounding boundaries, every applicable earlier training control and one extra training action when available. At evaluation rebuild every deterministic submission and the best trade in each grid. If a direct solve rules out a leader, check the replacement. Each input with one or more trades has a complete table of 16 signed integer changes for every legal move. A failed child has the reserved value −1,000,001 in every cell and earns −1.

For a full run, supply the digest of the checked inventory. Supply the prediction digest for evaluation only, after committing both presentations and every choice. The two passes write separate per-drawing files under `runs/open-exchange/forces`. They must match byte for byte. Restart with the same settings after an interruption.

```sh
for phase in record repeat check
do
    python scripts/workshop/exchange_forces.py train "$phase" --inventory "$INVENTORY" --workers 3
done

# Only after publishing the choices
for phase in record repeat check
do
    python scripts/workshop/exchange_forces.py test "$phase" --inventory "$INVENTORY" \
        --choices "$CHOICES" --workers 3
done
```

On a long run, the [range helper](../scripts/workshop/repeat_exchanges.py) can repeat completed parents while the first pass measures later ones. It uses the original solver, sorts by decreasing number of legal trades with ties in inventory order, and rejects a range with any unfinished drawing. After the first 88 training parents in this order have finished, for example, run the following in the same environment.

```sh
python scripts/workshop/repeat_exchanges.py train --inventory "$INVENTORY" --start 0 --end 88 --workers 2
```

The end is exclusive. Use disjoint ranges and finish them before the full repeat. Always run the full repeat and check above to verify every row and the exact inventory. No range can write the training or evaluation report.

## What did the training simulations resolve?

Across 996 training gears there were **541,980** eligible trades. Each one has eight spring responses and eight more at a half-sector shift. A second traversal on the same Spark agreed byte for byte on all 8,671,680 entries including the failure codes.

The [training ledger](../reports/exchange-train.json) records 10,456 direct reconstructions. The largest recorded relative difference in the comparisons was 6.06 × 10⁻¹². No checked improvement needed a change after rounding. All eight unresolved trades came from `opening.0476`. The spring fixture left a mode unrestrained. Those moves stay available and receive the failure payoff. The training ledger supplies the supervised targets and rewards. Test trades remain unmeasured at this stage.

## What does the model see?

The [instruction](../src/atompile/exchange_prompt.py) fits on one line.

> Strengthen the weakest gear sector. Pair -cut with equal +fill. Read length minus 2, angle in 5 degrees, radius and z+500 in 0.1Å, log loss or gain. Rate A yes B no. Attack sector 0-7.

The prompt continues with a shuffled inventory of individual chains, then ` Weak sector?`. For example, read ` -600174515412?` from left to right.

| Field | Interpretation |
| --- | --- |
| − | A possible source of material |
| 6 | Eight carbon sites, since the shortest path has two |
| 00 | At zero degrees to within the rounding of the azimuth |
| 174 | Center radius 17.4 Å |
| 515 | Center 1.5 Å above the midplane origin |
| 412 | A whole-rim loss estimate, rounded in units of 1/32 of a doubling of one plus the loss in ppm |
| ? | Read A and B here, without inserting either answer into the next chain’s input |

One chain uses six GPT-OSS tokens. The two answer scores **only see the chain and what came before it**. The decoder compares sums over legal pairs with both chain indices present. The separate tester sees every chain. Each model prompt ends before any simulator feedback. Supplies with identical rounded descriptions remain separate choices. Report how often that happens.

The [token checks](../src/nanollm/workshop/exchange_prefix.py) test each allowed continuation, with and without the full preceding context. The maximum slot count is 191 chains and one tester. The model reads one request at a time through the first 35 layers. The final block uses groups of four during training with gradient accumulation to 16 requests per update and a shorter batch at the end of each epoch if needed. Present one request at a time for evaluation. Reverse the full inventory, keeping each trade and its two endpoint identities intact.

For token checks supply the directory containing the original model files as `CHECKPOINTS`. Use `--verify` to check an existing receipt. Use `--record` first in a checkout without it. After verifying the token digest, prepare a private cache for the training inputs only.

```sh
python scripts/workshop/exchange_prefix.py tokens --verify --inventory "$INVENTORY" \
    --checkpoints "$CHECKPOINTS"
python scripts/workshop/exchange_prefix.py cache --record --inventory "$INVENTORY" \
    --tokens "$TOKENS" --cache "$CACHE" --checkpoints "$CHECKPOINTS"
```

## Can the designer tell the chains apart?

All 996 training prompts were distinct. So were the 440 test prompts in each order. Within one inventory, **different physical moves can have the same pair of descriptions**. A designer might still use position and earlier entries as clues. Reversing the inventory changes both.

| Measurement | Training | Evaluation, either order |
| --- | ---: | ---: |
| Non-padding tokens | 629,796 | 287,294 |
| Prompt length in tokens | 262–1,216 | 394–814 |
| Chain entries | 83,386 | 38,349 |
| Entries beyond the first with the same description on that drawing | 237 | 218 |
| Trades beyond the first with both descriptions the same | 4,046 | 1,519 |
| All trades sharing their descriptions with another | 8,030 | 2,727 |
| Drawings with at least one such pair | 198 of 996 | 124 of 440 |

The [tokenizer record](../reports/exchange-tokens.json) accounts for every marker and its allowed next tokens in the actual prompt. The [recount](../tests/test_exchange_prefix.py) compares physical choices before considering token position. At most three legal trades in a drawing share the same descriptions. Keep every trade separate when computing rewards.

## Train both players

For a removal `i` and restoration `j`, let `z` be the difference between the A and B logits at each chain. The designer’s weight on a legal trade is proportional to `exp(z[i] + z[j])`. Every other pair has weight zero. The mask couples the two decisions. A popular source with only one legal destination need not have a large marginal probability.

Let `g` be the rounded gain in stiffness relative to the parent, in ppm. Use `g / (2000 + abs(g))` as the reward for the loaded sector. This gives ½ for a gain of 0.2% and −½ for a loss of 0.2%. Take the average of the lowest reward and the reward at the tester’s chosen sector. The [training loss](../src/nanollm/workshop/exchange_reward.py) averages over each legal trade and all eight attacks exactly. The designer maximizes this expectation. The tester minimizes it. Each update holds the opposing distribution fixed when taking the gradient. The forward KL penalties are 0.025 relative to the supervised policy and 0.05 relative to the uniform tester, respectively.

The [fit](../src/nanollm/workshop/exchange_fit.py) uses four supervised epochs. It reloads the same supervised weights for each of two six-epoch runs with separate optimizers. One uses the uniform tester, the other learns the tester from a uniform initial policy. Scores for the tester are eight logits minus the unchanged checkpoint’s eight logits on the *same batch*. The [replay](../src/nanollm/workshop/exchange_audit.py) checks every training objective against [an independent NumPy calculation](../src/atompile/exchange_strategy.py), including the final short update. Its inputs include only the original eight training loads. Neither shifted gains nor evaluation outcomes enter training.

After the training measurements are complete, hash `reports/exchange-train.json` into `TRAINING`. Use `WEIGHTS=runs/open-exchange/models` for the fitted weights, or select a different root consistently. Run the replay twice to write and then check the receipt.

```sh
python scripts/workshop/exchange_fit.py fit --inventory "$INVENTORY" --tokens "$TOKENS" \
    --training "$TRAINING" --checkpoints "$CHECKPOINTS" --cache "$CACHE" --output "$WEIGHTS"
for phase in record verify
do
    python scripts/workshop/exchange_fit.py "$phase" --inventory "$INVENTORY" --tokens "$TOKENS" \
        --training "$TRAINING" --checkpoints "$CHECKPOINTS" --output "$WEIGHTS"
done
```

## Submit first, measure second

Set `FIT` to the SHA-256 of `reports/exchange-fit.json`. Start a fresh GPU process for each of the first two commands in this loop. Each reads every nonempty test inventory twice, in the original and reversed order. Every request runs alone. Both processes must give identical hidden states and scores. The last two commands use the CPU.

```sh
for phase in record repeat pack verify
do
    python scripts/workshop/exchange_players.py "$phase" --fit "$FIT" \
        --checkpoints "$CHECKPOINTS"
done
```

The [decoder](../src/atompile/exchange_choices.py) matches each score to a physical chain before adding the two scores for a trade. On an exact tie take the first trade in physical order, using the sorted removal sites and then the sorted fill sites. Keep every tie count. Record only actual chains, also retaining the eight direction logits for the unmodified model and each tester. Together these recover the tester distributions.

Commit `reports/exchange-choices.json` and `reports/exchange-logits.json.gz`. The former includes the four deterministic controls, all ten designers including the unmodified model, and three testers. Use its SHA-256 as `CHOICES` for the test measurements [above](#check-the-numerical-error-where-it-matters-most). When both sweeps agree, set `TEST` to the SHA-256 of `reports/exchange-test.json`.

```sh
for phase in record verify check
do
    python scripts/workshop/grade_exchange.py "$phase" --test "$TEST" --choices "$CHOICES"
done
```

The last command can [regrade](../src/atompile/exchange_results.py) the public responses without a GPU or new spring solves. It compares exact physical trades and also checks separately whether the **removed** and **added** chains agree when the prompt is reversed. Holding each decision fixed, shift every load by 22.5° to test sensitivity to the measurement directions.

Count each starting gear once in the main score, even if it has hundreds of legal trades. A failed solve counts against the chosen trade. List drawings with no legal choice separately and assign zero difference on those drawings in the additional all-parent score. Keep the two search histories, their individual starting seeds, and the three model seeds visible. For the random baseline use the exact mean over legal trades on that drawing. The hindsight result shows what the best feasible trade could have achieved with access to all the measurements.

## Play a round without training

[Rebuild a gear or play an exchange](exchange-tables.md) from the portable tables. The guide explains how to reverse the prompt, retain the same physical move and check both directions of reward.

## Try an exchange player

The [adapter download](https://huggingface.co/nicktitterton/nanollm/tree/exchange-players) contains twelve GPT-OSS-120B adapters. Two independent runs on the Spark reproduced all 795,140 scores in the [replay report](../reports/exchange-players-replay.json). There are 880 prompts across both orders of the 440 drawings. The second order tests sensitivity to presentation. It adds no independent drawings.

The [player code](../src/nanollm/workshop/exchange_player.py) has two paths. Download the [tables and optional players](exchange-tables.md#play-on-cpu) first. The first command reads the first nonempty evaluation drawing and recovers the saved physical decision from float32 scores. It runs on CPU with the project’s training dependencies. Add `--gpu` with the matching adapter package and checkpoint to compute it again.

```sh
python scripts/workshop/play_exchange.py --index 0 --view reverse
python scripts/workshop/play_exchange.py --index 0 --view reverse --gpu \
    --folder "$PLAYERS" --checkpoints "$CHECKPOINTS" --model-sha256 "$MODEL"
```

Choose `--policy base` without a seed, or `supervised`, `direct` or `league` with one of `2731503`, `2731504` and `2731505`. The default is the first self-play seed, selected in advance. Only self-play also returns a tester’s answer. In the JSON response, `prompt` is the instruction for the model’s user template and `continuation` is the string **after** that template. Sending the entire text through the user template would change the input.

For a different inventory, use `--gpu --inventory one.json` instead of `--index`. Supply the result of `exchange_tables.inventory(row)` from a [game](exchange-tables.md), as one JSON object. The model accepts a declared list of legal trades. It does not establish that the supplied trades are physically admissible on a new gear.

### Export and verify

Use the archive from [the table build](exchange-tables.md#build-an-archive) and the original verified run directory. `MANIFEST` is the dataset manifest SHA-256 and `MODEL` is the resulting model manifest SHA-256. Use one GPU replay at a time.

```sh
python scripts/workshop/export_exchange.py build --root runs/open-exchange \
    --seal "$CHOICES" --manifest "$MANIFEST"
for mode in --record --verify
do
    if [ "$mode" = --record ]
    then
        python scripts/workshop/export_exchange.py audit --checkpoints "$CHECKPOINTS" \
            --model-sha256 "$MODEL"
    else
        python scripts/workshop/export_exchange.py audit --checkpoints "$CHECKPOINTS" \
            --model-sha256 "$MODEL" --verify
    fi
    python scripts/workshop/replay_exchange.py --checkpoints "$CHECKPOINTS" \
        --model-sha256 "$MODEL" "$mode" reports/exchange-players-replay.json
done
```

The twelve adapters are independent. Use `architecture.json` to find each one by seed and role. The [audit](../src/nanollm/workshop/exchange_package.py) reloads all PEFT factors, rebuilds training inputs and payoffs from the archive, rechecks optimizer traces, and reproduces the submitted moves and grades on CPU. The GPU replay recomputes both presentations from the original GPT-OSS weights and compares unrounded scores, frozen activations, and a separate one-drawing request.

## What did the players learn on the training drawings?

The [training record](../reports/exchange-fit.json) covers three seeds with 996 drawings each. The threshold requires at least 0.2% more stiffness on each of the eight loads. Mean score takes the bounded reward above on the weakest gain. The unmodified model met the threshold 80 times in 996 choices with a mean of −0.2091.

| Training | Passes, 2731503 | 2731504 | 2731505 | Pass rate | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised | 594 | 533 | 594 | 57.60% | 0.2115 |
| Uniform sector | 657 | 658 | 661 | 66.13% | 0.3791 |
| Learned tester | 664 | 658 | 669 | 66.63% | 0.3818 |

Both forms of reinforcement learning raised the pass count over supervision in each seed. Self-play gained just 15 passes overall compared with the uniform sector, with one tie between methods at the seed level. The learned testers put the highest probability on sector 1 for 678, 522 and 579 drawings, respectively. Across drawings each selected all eight sectors at least once. The mean probability of the favorite in each run stayed between 15% and 16%. Training used the whole distribution.

The Spark ran 3,024 optimizer steps across the three seeds. The two passes over the saved training traces agreed with the recorded objective means within 9 × 10⁻¹⁶. These counts describe moves on training drawings. Generalization to new trades and transfer to flexible carbon are separate questions.

## Does the order of choices matter?

The [submitted choices](../reports/exchange-choices.json) cover all 440 evaluation drawings. Each of 10 designers and three testers answered twice, once per presentation. Running the two presentations again reproduced all 795,140 individual scores exactly on the Spark. No designer had a tied best move.

Reversing the list changes the chosen **physical** trade on most drawings. Out of 1,320 comparisons across the three seeds, the supervised designer kept its choice 140 times, the uniform-opponent designer 177 times and the self-play designer 181 times. The base model kept just **one** of its 440 choices. The testers kept the same sector 745 times in 1,320 comparisons. A different trade may still perform as well, so measure gains in each presentation separately.

The [saved scores](../reports/exchange-logits.json.gz) and the 5,483 requested direct checks fix the agenda before solving the evaluation springs.

## How well did the players transfer?

**Self-play lost to supervision.** In the [predefined comparison](../reports/open-exchange.json), it scored 0.04860 lower on average. Each of the three seeds lost ground (−0.03419, −0.08203 and −0.02959). Averaging the seed differences per drawing, self-play did better on 187, tied on 24 and did worse on 229 of the 440. The gap was larger on fixed search histories (−0.06934) than on updated ones (−0.02417). Giving both histories equal weight gave −0.04676.

| Choice | Mean weakest gain score | Passed all eight | Reversed list | Shifted loads |
| --- | ---: | ---: | ---: | ---: |
| Uniform legal exchange | −0.14665 | 8.22% | 8.22% | 8.56% |
| Base GPT-OSS | −0.18002 | 8.18% | 9.77% | 8.64% |
| Supervised | −0.08833 | 16.06% | 14.47% | 16.14% |
| Uniform opponent | −0.13837 | 4.85% | 4.17% | 4.92% |
| Self-play | −0.13694 | 5.00% | 4.55% | 5.15% |
| Linear fit | 0.24284 | 33.64% | 33.64% | 30.68% |
| Binned estimate | 0.53006 | 72.95% | 72.95% | 67.50% |
| Net estimate | 0.52930 | 73.41% | 73.41% | 67.50% |
| Best possible with labels | 0.68864 | 93.41% | 93.41% | 93.41% |

The first two numeric columns use the original order and loads. The other two give the fraction passing on all eight loads after one change at a time. The uniform row averages over legal moves. The last row uses the best response on each grid after measuring it. The trained rows average over three seeds. Each seed chose once for each drawing. The net estimate passed on 323 of 440 drawings. Self-play passed on 66 of 1,320 decisions and supervision on 212. This drop from 66.63% on the self-play training set to 5% on evaluation is a generalization failure. The small difference between the two reinforcement methods leaves open whether a better opponent would help.

The [measurement ledger](../reports/exchange-test.json) covers every drawing. All 1,827,312 stiffness gains for the 114,207 trades repeated exactly. The Spark checked 6,320 direct reconstructions. The largest checked relative error was 8.66 × 10⁻¹⁵, with no rounding revisions or unresolved trades. Regrade the [individual decisions](../reports/exchange-grades.json.gz) using the instructions above. The [order experiment](two-orders.md) and [independent chain experiment](single-chains.md) use these same responses. The [flexible check](flexible-exchange.md) asks a separate question about twist and recovery.
