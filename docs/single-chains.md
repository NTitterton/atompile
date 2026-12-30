# What if GPT-OSS sees just one chain at a time?

The [Open Exchange](open-exchange.md) designer has a difficult choice. Which of many surface chains should come off a hydrocarbon gear, and where should the same number of carbon atoms go? A different place in the list gave the same chain a different history of earlier tokens. In [two orders](two-orders.md#when-did-combining-scores-change-the-proposal), the self-play players kept the same move on just 181 of 1,320 decisions.

Give each chain a separate context with **one fixed instruction and one marker**. Reuse that computation everywhere the same marker occurs. This makes the comparison independent of order by construction. It also hides which other options are available, which may hurt the choice. Two different sites can even look the same to the model. The legal-pair table still uses their actual identities.

We specified the [comparison](../configs/single-chains.json) after seeing the earlier nominations and the counts below. The spring tests on these 440 evaluation drawings had begun. We will publish the new choices before grading any designer on the new exchanges. This is a follow-up on familiar parents, including repeated exchanges on related drawings.

## Which information is available?

| Split | Gear drawings | Listed chains | Distinct descriptions | Legal transfers |
| --- | ---: | ---: | ---: | ---: |
| Train | 996 | 83,386 | 36,803 | 541,980 |
| Test | 440 | 38,349 | 4,109 | 114,207 |

Keep the [original rounded fields](../src/atompile/exchange_prompt.py). For example, `-000275474032?` means remove a two-carbon chain, at the zero angular bin, radius 27.5 Å and z = −2.6 Å. The final code 032 represents a rough whole-rim loss of one part per million. The plus sign would indicate a possible fill. The decoder permits only exchanges between chains of equal length that already passed the geometry checks.

The model sees each marker after the same 127 tokens. Read the logits for A and B immediately after the marker. Then ask which of eight directions is weak. Read the eight digit logits for the tester. The causal mask prevents that later question from affecting the earlier answer. Clear the marker context before presenting another chain. Use a separate sorted dictionary in each split, so repeated training cases cannot alter the test dictionary.

## Two starting policies

Subtract the unmodified GPT-OSS logit difference from each designer’s A minus B. In the **isolated** run this is the whole score. At initialization every legal pair has equal probability. The **guided** run adds a fixed score derived from the final three digits. If those digits are `b`, the magnitude in parts per million is `2**(b/32) - 1`. Divide by 2,000, the target improvement, and take the inverse hyperbolic sine. Use a minus sign for removing material and a plus for restoring it. Compare this prior alone with the model that learns to correct it.

Sum the two endpoint scores of every legal transfer. Use a softmax in training and the maximum in evaluation, choosing the first physical transfer on an exact tie. The tester averages the change in its eight logits over the actual listed chains, counting repeated markers with their original multiplicity. It receives no grade or sector displacement as input.

Use the same three seeds, GPT-OSS-120B starting weights and rank-16 adapters in the final layer’s four attention projections. First learn which choices most improve the weakest sector. From the same supervised weights make two independent runs with a uniformly sampled sector in expectation or a second GPT-OSS player learning to find a bad sector. Compute the full expectation over all legal pairs and sectors. Keep the [reward, update counts and controls](open-exchange.md) fixed.

## What would count as a gain?

The main comparison is **guided self-play against the fixed prior alone**. For a gain `x` in parts per million in the weakest sector, score `x / (2000 + abs(x))`. An unresolved force solve earns −1. Compare the three seeds on each drawing first. A pass requires at least 0.2% improvement in each of the eight directions.

Report results on the shifted sector centers too. Compare the isolated run, both supervised starts, both uniform opponents, the earlier self-play method and the engineering estimates. Check scores after reversing the list and after presenting odd indices before even indices. Identical choices across presentations only establish consistent formatting. A high spring score still requires [a separate flexible test](flexible-exchange.md).

## Reproduce the inputs

The [token receipt](../reports/single-tokens.json) pins the GPT-OSS revision, the full instruction tokens, the dictionary order, every input and the mapping to physical chains. Among the 4,109 distinct test descriptions, 358 appeared in training. Those 358 account for 8,150 of the 38,349 listed test chains. The exclusions apply to **pairs of actual paths**. A previously seen code is possible even when a legal transfer is new.

Use the [GPU environment](../AGENTS.md#checks) with the pinned checkpoint root in `CHECKPOINTS`. The token check only needs the tokenizer. Run `tokens` once without `--verify` when building a missing receipt.

```sh
python scripts/workshop/single_prefix.py tokens --checkpoints "$CHECKPOINTS" --verify
TOKENS=97029f091992ffb5bd075c6268523532166073037e7e1d6dc54cb07ae2d20cda
python scripts/workshop/single_prefix.py train --checkpoints "$CHECKPOINTS" \
    --tokens "$TOKENS" --cache "$CACHE"
python scripts/workshop/single_prefix.py train --checkpoints "$CHECKPOINTS" \
    --tokens "$TOKENS" --cache "$CACHE" --verify
```

`CACHE` must be a fresh private directory. The frozen layers compute keys and values once per instruction, then use the same 127 positions for every independent continuation. Before the final layer, one copy per distinct training description would take 5,005,208 tokens. The shared computation uses 331,354 positions plus a separate numerical check on six complete prompts. The saved BF16 tensors use 1,913,299,200 bytes.

[Check the gradients](../tests/test_single_player.py) against full attention and [verify that no chain can see another](../tests/test_single_prefix.py). The small tests use synthetic tensors. The complete GPU run also measures differences against unshared native computations. Changing how matrix products are grouped can affect numerical rounding.

## Supervise the designer and start the game

Use a fresh directory for `MODELS`. The shared training measurements in `GAMES` come from the [original exchange solver](open-exchange.md#check-the-numerical-error-where-it-matters-most). Both branches use the same saved activations in `CACHE`.

```sh
python scripts/workshop/single_fit.py fit --root "$GAMES" --tokens "$TOKENS" \
  --cache "$CACHE" --checkpoints "$CHECKPOINTS" --output "$MODELS"
for step in record verify
do
  python scripts/workshop/single_fit.py "$step" --root "$GAMES" --tokens "$TOKENS" \
    --checkpoints "$CHECKPOINTS" --output "$MODELS"
done
```

Each optimizer step uses up to sixteen complete drawings. Within a group of four, compute the score once per distinct description, put the scores back on all chains and form a probability distribution on the legal transfers for **each gear separately**. Two gears that share one descriptor still have different alternatives. Compute the neutral reference on the same group as the learned logits. For the saved supervised distribution, score the full training dictionary in fixed groups of up to 384 endpoints.

The [independent replay](../src/nanollm/workshop/single_audit.py) checks the two starting policies, the common supervised choices at the first update of both reinforcement runs and the initial uniform challenger. It reconstructs every minibatch from the seed. It then computes the designer’s expected gain, both divergence penalties and each epoch objective from the submitted scores and original sector improvements. This checks the recorded decisions and losses without replaying backpropagation.

## How strong is the starting rule?

Before fitting, score each control on all 996 training drawings. Each pass needs at least 2,000 parts per million of improvement in every sector. All four use the same admissible pairs. The linear control is the only one in this table that fits coefficients to these training grades.

| Rule on training drawings | All eight improved by at least 0.2% | Mean score on the weakest sector |
| --- | ---: | ---: |
| Linear fit | 413 | 0.27970 |
| Difference of the stored ppm estimates | 643 | 0.33752 |
| Difference after rounding and decoding the bins | 648 | 0.34522 |
| Fixed score in the guided run | 660 | 0.37948 |

The fixed score alone chose an action tied for the best weakest-sector improvement on 126 of the 996 drawings. Its median weakest gain was 3,597.5 parts per million. These are **training** results. Measuring the added value of learning requires the same comparisons on the reserved pairs.

## What did the players learn in training?

The Spark finished [all 24 adapters](../reports/single-fit.json). Each has 331,776 trainable parameters. In six runs the independent audit checked 6,048 optimizer steps. The largest discrepancy in a reconstructed mean objective was below 2 × 10⁻¹⁵.

| Designer on 996 training drawings | Passes in the three seeds | Mean weakest-sector score |
| --- | --- | ---: |
| Isolated, supervised | 673, 701, 668 | 0.34007 |
| Isolated, uniform challenge | 745, 747, 744 | 0.46633 |
| Isolated, self-play | 750, 745, 741 | 0.46918 |
| Guided, supervised | 736, 747, 746 | 0.45825 |
| Guided, uniform challenge | 772, 755, 761 | 0.50746 |
| Guided, self-play | 768, 760, 757 | 0.50927 |

All three guided testers gave the same sector the highest probability on every training drawing. Their mean peak probabilities ranged from 14.4 to 15.3% against 12.5% for uniform. The optimizer uses the full distribution. The small training advantage over uniform on the continuous score did not translate to more passes on average. Only the locked comparison below can show how either method transfers.

On six training descriptions, the final attention layer alone agreed exactly with the original computation. With all layers recomputed in complete sequences, the maximum absolute logit difference was 2.624. One of the six raw base sector votes changed. The six A or B votes stayed the same. This comparison motivates reporting both implementations on all test inputs.

## Check every test prompt two ways

The main run uses the same shared instruction as training. For a numerical control, run **every** one of the 4,109 distinct test descriptions through all 35 frozen layers again with a separate instruction at the start of each sequence. This is 558,824 input positions. Process eight complete sequences at a time. In the final layer use the original eager attention function, scoring the requested positions on groups of up to 32 full sequences.

Read the two designer and eight tester logits on the base model. Each learned designer supplies two values and each learned tester supplies eight. This gives 386,246 readings per implementation. Compare physical trades and tester nominations as well as individual logits. The primary score uses the shared implementation even if the other version does better. The extra check reuses the same trained weights.

Run the entire comparison again from the original checkpoint. Require matching hidden-state hashes and exact scores between repetitions of each implementation. For each set of predictions, reverse the list and present odd then even indices. Check every endpoint score and every tester vector in the original physical order before selecting a move.

```sh
FIT=$(sha256sum reports/single-fit.json | cut -d' ' -f1)
for pass in first repeat
do
  python scripts/workshop/single_prefix.py test --checkpoints "$CHECKPOINTS" \
    --tokens "$TOKENS" --cache "$WORK/cache-$pass"
  python scripts/workshop/single_players.py "$pass" --fit "$FIT" \
    --checkpoints "$CHECKPOINTS" --cache "$WORK/cache-$pass" \
    --models "$MODELS" --output "$WORK/plays-$pass"
done
for step in record verify
do
  python scripts/workshop/single_players.py "$step" --fit "$FIT" \
    --output "$WORK/plays-first" --again "$WORK/plays-repeat"
done
```

With the published files, the CPU check needs neither the model nor the test measurements. It reads the complete float32 scores, decodes the physical choices and checks the two run receipts.

```sh
python scripts/workshop/single_players.py check \
  --fit "$(sha256sum reports/single-fit.json | cut -d' ' -f1)" \
  --choices "$(sha256sum reports/single-choices.json | cut -d' ' -f1)"
```

## Count a drawing once

The three search seeds each contributed both a fixed and an updated search. Their contributions are uneven.

| Search seed | Fixed | Updated |
| --- | ---: | ---: |
| 240317 | 98 | 5 |
| 240318 | 87 | 75 |
| 240319 | 53 | 122 |

Pair outcomes on the same drawing. Average the three training-seed differences on each drawing first. Then give each of the 440 drawings equal weight, irrespective of how many transfers it allows. Report both search families, each family by search seed, and the 124 drawings where multiple physical trades share a pair of visible descriptions. Show the remaining 316 separately.

For a sensitivity check, resample the three **search seeds** as whole histories. A search seed carries both families and all its drawings. Independently resample the three **training seeds** and keep the two contenders paired in every draw. Take all 27 × 27 ordered combinations, retaining multiplicities. Report the 2.5th and 97.5th percentiles of these 729 differences and the results when omitting one seed at a time. With three seeds on each axis this describes sensitivity to the inputs we have. It cannot establish uncertainty on new kinds of gear.

Use the full response archive from [Open Exchange](open-exchange.md). The earlier 5,483 requests for direct checks stay fixed. New choices have no role in allocating more direct solves. Include the [two-order average](two-orders.md) and regrade the unshared numerical control on the same table.

```sh
python scripts/workshop/grade_single.py verify \
    --choices "$(sha256sum reports/single-choices.json | cut -d' ' -f1)" \
    --exchange "$(sha256sum reports/open-exchange.json | cut -d' ' -f1)"
```

Use `record` for new output files. The per-drawing ledger lists which physical moves each policy chose, followed by the sixteen measured gains of each distinct selection. The first eight are on the nominal axes. The other eight use the shifted axes.

## Choose two chains on a CPU

In the repository checkout, try the **fixed rule** using only the [reader dependencies](data.md#install-just-the-reader). It uses the last three digits of each description. The first question has 103 listed chains. It selects exchange 116, counting from zero.

```sh
python scripts/workshop/try_chain.py --index 0 --player prior
```

The output identifies the exact carbon IDs to remove and restore. The `chain_index` array maps each listed chain to one entry of `labels`. Two chains can have the same description. They still correspond to different sites, and the decoder uses the original set of allowed combinations. The tester sees repeated descriptions as many times as they occur on the drawing.

After the choices are published, compare the designer and its tester on the same question. The CPU command reads the saved GPT-OSS scores, reconstructs the choice, and checks it against the recorded answer. It reads no spring outcomes. Try indices 0 through 439. Use `--help` for the list of policies.

```sh
python scripts/workshop/try_chain.py --index 0
python scripts/workshop/try_chain.py --index 0 --way unshared
python scripts/workshop/try_chain.py --index 439 --player isolated-direct-2731505
```

## Predict an exchange on a new drawing

Download the [24 adapters and score dictionary](https://huggingface.co/nicktitterton/nanollm/tree/chain-players). The CPU lookup only needs the chain package. For the training and evaluation replay also fetch the original Open Exchange tables.

```sh
python scripts/download_experiments.py chain-players
export MODEL=3c03bb89abf51354fecf40005ae11162befc40dc0cbe6cc563b6368f0b7b63be
# To replay the training and evaluation audit
python scripts/download_experiments.py open-exchange
```

Save one [Open Exchange inventory](exchange-tables.md) as `gear.json`. It lists the admissible chains, their estimates and the legal pairs in physical order. The proposer accepts this inventory as input. Check the physical validity of those pairs separately.

```sh
python scripts/workshop/try_chain.py --inventory gear.json --cached --model-sha256 "$MODEL"
python scripts/workshop/try_chain.py --inventory gear.json --gpu --model-sha256 "$MODEL" \
    --checkpoints "$CHECKPOINTS"
```

The first command uses the exported scores only if **every** description already occurs in the test dictionary. It stops on an unfamiliar description. This is a lookup for new combinations of known codes. For genuinely new codes, the second command uses [the full model](../AGENTS.md#checks) with one independent 136-token sequence per distinct code. The grouping of prompts can differ from the recorded run. Rounding can matter near a tie.

The root adapter is the first guided self-play seed, fixed before grading. Each of the two starting rules has three seeds and four roles per seed. The [packager](../src/nanollm/workshop/chain_package.py) saves the 24 adapters, verifies their projections with PEFT and rebuilds the recorded objectives using the public training tables. The [GPU replay](../scripts/workshop/replay_chains.py) checks both causal computations against the saved scores.

```sh
folder=artifacts/experiments/chain-players
python scripts/workshop/export_chains.py audit --verify --folder "$folder" \
    --model-sha256 "$MODEL" --checkpoints "$CHECKPOINTS"
python scripts/workshop/replay_chains.py --folder "$folder" --model-sha256 "$MODEL" \
    --checkpoints "$CHECKPOINTS" --verify reports/chain-players-replay.json
```

## Which choices survive a change of computation?

The [predictions](../reports/single-choices.json) cover 440 drawings, 4,109 distinct chain codes and [772,492 saved logits](../reports/single-scores.json.gz). Two independent Spark runs agreed exactly for a **fixed** computation. Reversing the displayed order of the chains or interleaving them keeps every physical proposal fixed. Computing the entire 136-token sequence afresh for each code, instead of sharing the first 127 positions between codes, often **changes** the proposal.

| Designer | Different exchanges out of 440, seeds in training order |
| --- | --- |
| GPT-OSS without adaptation | 385 |
| Fixed physical prior | 0 |
| Guided, supervised | 324, 243, 219 |
| Guided, uniform opponent | 323, 273, 294 |
| Guided, self-play | 300, 274, 245 |
| Isolated, self-play | 306, 210, 209 |

The guided self-play policies change 819 of 1,320 choices. This is large enough to matter for deployment. Use the two forms of inference as separate evaluations. A repeat with the same calculation alone cannot tell us whether the two approaches are interchangeable. The scores were sealed before comparing the choices with the measured responses.

## Did an independent context fix the choice?

**No.** The [graded experiment](../reports/single-chains.json) has a drop of 0.64751 in mean weakest-sector score for guided self-play relative to its own prior. It scored higher on eight drawings, tied on one and scored lower on 431. Every one of the 238 fixed-history drawings lost ground. Even among the 316 drawings with distinct chain descriptions the gap was −0.65296. The main score difference was negative in all 729 resamplings of the three training seeds and three search seeds, with extremes of −0.74112 and −0.52735.

| Rule | Shared score | Shared passes | Full score | Full passes | Shared passes on shifted axes |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS | −0.07542 | 0.45% | −0.14702 | 0.91% | 0.45% |
| Prior | 0.54071 | 72.27% | 0.54071 | 72.27% | 65.68% |
| Isolated, supervised | −0.17689 | 0.83% | −0.15351 | 1.36% | 0.83% |
| Isolated, uniform opponent | −0.14161 | 0.15% | −0.14662 | 0.38% | 0.15% |
| Isolated, self-play | −0.13441 | 0.15% | −0.14169 | 0.53% | 0.15% |
| Guided, supervised | −0.11075 | 11.29% | −0.04176 | 13.56% | 11.29% |
| Guided, uniform opponent | −0.11540 | 1.74% | −0.11519 | 1.97% | 1.74% |
| Guided, self-play | −0.10680 | 2.88% | −0.11968 | 1.97% | 2.88% |

One success requires 0.2% more stiffness on **every** sector. The prior passed 318 of 440 drawings, against 38 passes in 1,320 choices with a learned self-play correction. Computing each context in full reduced that to 26. The learned rule improves on the earlier list-based self-play by 0.03014 in average score with sharing, but passes less often. Both methods are far below the physical prior.

Guided self-play had passed 2,285 of 2,988 training choices, compared with 660 of 996 for the prior. Reversing or interleaving a list now preserves each choice, yet the policy lost most of its effectiveness on new pairs. These data alone cannot distinguish memorization, a change in what the estimates mean, or numerical effects in prediction. The [per-drawing grades](../reports/single-chains.json.gz) include the baseline and both prediction paths.
