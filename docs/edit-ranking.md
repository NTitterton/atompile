# What if the model reads one edit at a time?

The [first Sectors designers](sectors.md#do-the-letters-change-the-design) often changed their minds when we rearranged the same six options. The self-play players picked F 782 times across 1,320 decisions. They never picked B or D. When the letters changed, only 206 of the original 1,320 physical choices survived. A model could learn the relative frequency of a letter or how to attend to its nearby words, then miss the best place to move material.

**Edit ranking** asks GPT-OSS-120B about each exchange separately. A shared scoring rule evaluates the six possibilities. A through F still identify edits in the simulator, but the model never sees an edit's letter. The question is whether that extra work improves the actual design.

## How to rate an edit

The [plain prompt](../src/atompile/edit_ranking.py) gives the total mass and original spring score followed by the ten numbers for a single option. For example, one training edit removes four carbons and fills four missing sites elsewhere. The two chains are centered near 316° and 109°. The estimated net gain is 2,701,918 ppm, a large figure on this especially flexible parent. The true sector responses remain hidden.

```text
Choose a carbon gear edit to raise stiffness by 2000 ppm around the rim. Tester seeks failure in sectors 0-7, 45 degrees each from +x counterclockwise.
Pair 114195 Da. Spring score x1000 7101.
Count, cut and fill centers (degrees, radius and z in 0.1 A), estimated loss, gain, net in ppm:
4 316 290 25 109 203 -6 946 2702864 2701918
Designer A favor B skip. Tester 0-7.
```

- Use the next-token logit for A minus the one for B as the designer's score. Choose the largest score over the six separate requests. Train over the six choices together with a softmax.
- For a tester, average the eight digit logits across the six questions. Subtract the corresponding frozen-model mean before choosing a sector. The two players act simultaneously.
- A second version, **ranked**, adds just one sentence, here `Others with greater gain 1, greater net 1.` Both counts are computed from the original displayed estimates. No new physics is available.
- Always put the six numerical tuples in lexicographic order before batching. Ties in predicted score go to the first such tuple. Map the winner back to the physical edit. Check the mapping under every one of the 720 permutations of the input.

With unique displayed tuples, the player receives the same six questions in the same order under every relabelling. Order invariance follows from construction. It says nothing by itself about the quality of the resulting gear.

## Which bodies can the players see?

Both versions train on the same 996 ellipse designs as Sectors. We checked the tokenizer on the training prompts. Each version had 5,976 distinct questions. Plain took 1,102,877 tokens and ranked took 1,174,589. For comparison, the six options together took 338,945 tokens per training pass in Sectors. Each approach can reuse frozen activations below the last block.

The new evaluation starts with the [continued search for lighter pairs](lighter-gears.md). Its scored proposals covered 351 distinct bodies. Our count found 335 candidates after excluding the two earlier Sectors splits, twelve nominees and their exact masses. Take the first occurrence of each shape. The assignments are uneven because the two searches often started from the same gear and sometimes proposed identical cuts.

| Starting seed | Once | Refresh |
| --- | ---: | ---: |
| 240317 | 20 | 82 |
| 240318 | 195 | 30 |
| 240319 | 7 | 1 |

Generate [the same kind of menu](sectors.md#what-can-the-model-change) with six new material exchanges. Exclude complete exchanges from either Sectors split, in either direction. No child can be a scored lighter design or a parent or child in Sectors. Record missing or ambiguous menus separately before fitting. Many sites and longer search histories still overlap. This is a transfer check within one H16 family.

## Which comparisons matter?

The [plan](../configs/edit-ranking.json) fixes the primary contrast as **plain self-play minus the original Sectors self-play**, using the same new menus. Average over matched training seeds first, then give each drawing equal weight. Use the original score, half for all eight sectors passing and half for the fraction passing, at the 0.2% threshold. Show each search history and training seed separately.

Compare supervision, training against a uniform opponent and self-play under both views. Use all three seeds, the original LoRA and learning schedule and a fresh copy of the same base parameters for each training run. Both new versions cost six separate requests per menu. The original players see the six offers in one question. Several changes go together here, including the amount of text processed. Any gain cannot be attributed to the removal of letters alone.

Keep all controls. The most important are the [original ridge regression](sectors.md#what-worked-on-the-new-gear-bodies), the largest estimated net gain and a second regression that also sees the two counts. Test the selected edits under shifted sector boundaries and other thresholds. Report weakening of any sector and all-eight pass rates alongside the average score. Publish the decisions and fitted parameters' digests before measuring any new sector response.

## What was fixed before fitting?

[All 335 parents](../reports/ranking-menus.json) yielded six unambiguous options each. We built the [full menus](../reports/ranking-menus.json.gz) twice. Each of the 2,010 offered edits gives a distinct final drawing. They use 1,244 distinct exchanges of material if we ignore the rest of the body and count a swap in either direction just once. That overlap is one reason to compare paired outcomes within each search history.

The generator excluded 10,396 previous drawings and 5,977 previous exchanges. For every retained offer we checked the proposed carbon sites and reconstructed the parent spring score from the full drawing. Reindexing the displayed tuples restored the expected six physical actions for all 241,200 possible menu orders across this panel. These checks on the inputs preceded the [measurements](#did-the-gears-improve).

To verify the archive against a fresh set of proposals, run `python scripts/workshop/ranking_menus.py --verify`. Use `--check` for the shorter inventory and source checks.

## How much text does the comparison use?

We counted every non-padding input token using the pinned GPT-OSS tokenizer, including the end of the request where we read out the next token's scores. None of the new single-edit questions occurred in training.

| Evaluation format | Requests | Distinct texts | Tokens | Longest request |
| --- | ---: | ---: | ---: | ---: |
| Six choices together | 335 | 335 | 114,039 | 347 |
| Plain | 2,010 | 2,004 | 370,984 | 186 |
| Ranked | 2,010 | 2,008 | 395,104 | 198 |

Three plain texts each describe three different edits on different bodies. Two ranked texts each occur twice. Rounding and the short list of features can hide real differences. Keep all of these cases, including any disagreements on the load test. The carbon-site list identifies the design.

### Reproduce the training

The [encoder](../src/nanollm/workshop/ranking_prefix.py) puts the six separate sequences from one menu in a batch at every frozen layer. It caches two groups of 498 menus per view. Each view needs about 7.16 GB for the hidden states, in addition to the checkpoint, work space and reserve. Use the same pinned numerical stack as [Sectors](sectors.md). Start with fresh paths for the caches and the results. Set `CHECKPOINTS` to the parent of the local model checkpoint and `WORK` to a directory with space on the compute host.

```sh
MENUS=ef1e0df6078103f825e2bdfe67c899c30eabc8f181391ec66589b145aeb17a45
for view in plain ranked
do
  python scripts/workshop/ranking_prefix.py --menus "$MENUS" --view "$view" \
    --checkpoints "$CHECKPOINTS" --cache "$WORK/ranking-$view" --record
  python scripts/workshop/ranking_prefix.py --menus "$MENUS" --view "$view" \
    --checkpoints "$CHECKPOINTS" --cache "$WORK/ranking-$view" --verify
  python scripts/workshop/ranking_fit.py --view "$view" --checkpoints "$CHECKPOINTS" \
    --cache "$WORK/ranking-$view" --root "$WORK/rating-games" --record
  python scripts/workshop/ranking_fit.py --view "$view" --checkpoints "$CHECKPOINTS" \
    --root "$WORK/rating-games" --verify
done
python scripts/workshop/ranking_fit.py --view joint --checkpoints "$CHECKPOINTS" \
  --root "$WORK/rating-games" --record
```

[Training](../src/nanollm/workshop/ranking_fit.py) sorts the six rows of sector outcomes by the same order as the prompts. Both versions have the same 21,405 positive observations from 47,808 training probes. We average the tester's six readings per digit with a widened sum, round the mean to float32, then subtract the base in float32. Each update sees 16 entire games except at the end of an epoch. Use the same supervised checkpoint and a fresh optimizer to start each of the two reward-based runs. The CPU check recomputes both players' objectives and verifies the label order, input counts, training traces and weight digests.

## What must be locked before measuring the edits?

Use [the original Sectors players](../src/nanollm/workshop/sector_player.py) in the original order for the reference. Give them the same 335 menus as the two new versions. For each version keep the frozen model, the supervised, direct and self-play designers and the three sector testers. Those 13 policies give **4,355 choices per version**. A tester acts at the same time as its partner. It gets no information about the chosen edit.

[Store the logits](../src/nanollm/workshop/ranking_players.py) for every decision, including A and B separately for individual ratings and the eight digit values for every candidate in a tester's batch. This takes 30,820 values for the original and 104,520 for each new view. [The portable reader](../src/atompile/ranking_choices.py) recovers the designer and tester actions on CPU. It reindexes the actual scores under each permutation, checks both winning edits and the restored sequence of tester logits, and counts ties.

Keep the original numerical controls including smallest estimated loss, and add a regression on the extra ordinal features. The uniform draw and the hindsight ceiling are exact expectations and maxima over the six realized outcomes. Neither needs a submitted action.

Publish the joint training receipt before making predictions. Publish the decision receipt and compressed logits before [running the seven drawings per menu](../scripts/workshop/ranking_test.py). Verify every solution with a second run. Use the actual SHA-256 of each completed receipt below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for step in record verify
do
  python scripts/workshop/ranking_players.py --checkpoints "$CHECKPOINTS" \
    --root "$WORK/rating-games" --fit "$FIT_SHA" --"$step"
done
# Publish the choices and logits before proceeding.
for step in record verify
do
  python scripts/workshop/ranking_test.py --seal "$CHOICES_SHA" --workers 2 --"$step"
done
python scripts/workshop/ranking_report.py --seal "$CHOICES_SHA" --test "$TEST_SHA" --record
```

[The scoring code](../src/atompile/ranking_results.py) reports group and paired differences, tester success, threshold changes, and whether identical prompts concealed different responses. As in the earlier experiment, one of the six search groups can be as small as one drawing. The primary result gives each parent equal weight. The equally weighted group average gives that single drawing a sixth of the total weight and is only a sensitivity check.

The [table guide](ranking-tables.md) shows how to apply the chosen edit to its original gear, including how to translate a row in a batch of six individual requests to a carbon drawing.

## What will a model release contain?

[Download the public players and data](ranking-tables.md#from-a-prompt-to-an-edit). The [exporter](../src/nanollm/workshop/ranking_package.py) keeps both versions together. Each has three seeds, with one supervised designer, a designer trained against a uniform tester, a self-play designer and its tester. That gives **24 separate adapters**. The plain self-play designer from seed 2731503 goes at the root. The equivalent designer with counts goes under `ranked/`. These paths are fixed before training. `architecture.json` maps every player to a folder. The original bundled-prompt models stay in the [separate Sectors export](sectors.md#what-goes-in-a-checkpoint).

Use the GPT-OSS tokenizer from the pinned revision. Run the six requests in canonical order with right padding to 208 tokens. Read the final nonpadding position. Apply just one adapter at a time. Each adapter changes only four attention projections in the final block. The designer chooses a physical edit using six A-minus-B scores. The tester gets a fresh pass over the same six options with no observation of that choice.

The [inference script](../scripts/workshop/rate_edit.py) accepts either a recorded test index or a new observation. A recorded decision uses the exported logits on CPU. A new observation needs the checkpoint and GPU. The input JSON should have exactly `mass_Da`, `score_milli` and `options`, as defined by [the public game](../src/atompile/sectors.py). Use the observation under `plain` in `example.json` for a first check. The six numbers in `decision.scores` correspond to the original physical options, while `decision.ratings` follows the model’s canonical order.

```sh
python scripts/workshop/rate_edit.py --folder "$PLAYERS" --model-sha256 "$MODEL_SHA" \
  --view ranked --policy league --index 0
python scripts/workshop/rate_edit.py --folder "$PLAYERS" --model-sha256 "$MODEL_SHA" \
  --view ranked --policy league --input observation.json --checkpoints "$CHECKPOINTS"
```

The CPU audit reconstructs both training schedules and the measurements behind every comparison. The [GPU replay](../scripts/workshop/ranking_replay.py) reads both model packages, re-encodes all three presentations, checks each hidden-state digest and reproduces every raw score and action. A last call for each individual presentation runs the new-observation route on a single menu. All neural runs use the pinned Spark stack. Transferring a player to a different inference stack can change scores and should be checked separately.

## What did the two fits learn on their own training examples?

We fixed [24 distinct sets of weights](../reports/ranking-fit.json) on the Spark. Each uses 331,776 trainable parameters. Both versions saw all 996 training menus. Training used 5,976 separate questions per view, with 1,102,877 tokens in plain form and 1,174,589 with counts. The 958 menus on which the uniform score distinguishes options supplied the supervised updates. Both reward-based branches trained on every menu.

These scores average the eight tester sectors, with equal weight to each training menu and each seed. A random choice of edit scores 0.38836.

| Training presentation | Unchanged | Supervised | Uniform tester | Self-play |
| --- | ---: | ---: | ---: | ---: |
| Plain | 0.29179 | 0.73954 | 0.76293 | 0.76531 |
| With counts | 0.20764 | 0.74713 | 0.76868 | 0.76843 |

The CPU check recovered every reported mean objective within 0.000000062. The joint check also confirmed the original regression weights. These values measure fit on the training tasks only. Both versions and all three seeds go into the same held-out comparison.

## What did the players propose?

We recorded the [proposals](../reports/ranking-choices.json) and [239,860 active logits](../reports/ranking-logits.json.gz) on the Spark before running the stiffness tests. A and F below refer to the **original positions in each menu**, even when the model only saw a single edit. Each row combines the 335 requests and three self-play seeds.

| Presentation | A | B | C | D | E | F | Same edit as original | Same as ridge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Together | 48 | 0 | 107 | 0 | 214 | 636 | 1,005 | 221 |
| Individually | 163 | 175 | 203 | 154 | 157 | 153 | 233 | 430 |
| Individually with counts | 180 | 169 | 204 | 150 | 153 | 149 | 211 | 437 |

We found no ties for the top designer score in any version. The two individual presentations passed 241,200 relabelling checks apiece. They agreed with the original regression more often than the earlier self-play policies did, but each still chose a different edit from that regression on more than half of the requests. The distribution alone cannot establish an improvement in stiffness.

## Did the gears improve?

**Reading edits separately helped the designer. A simple estimate did better.** On the 335 new bodies, plain self-play improved the score by 0.05833 over the original self-play designer. A rule that chooses the largest displayed estimate of net stiffness gain beat every learned method at both sector orientations and all three thresholds.

The [measurements](../reports/ranking-test.json) cover 2,345 drawings, each with 16 load probes. A second process on the Spark reproduced the [37,520 responses](../reports/ranking-test.json.gz). The [grades](../reports/edit-ranking.json) use a 2,000 ppm improvement over the original body at each sector. “Weakened” means stiffness went down in at least one sector. The last column averages the worst of the eight changes for each choice. Seeds for a trained model share the same parents, so its 1,005 decisions cover 335 distinct menus.

| Choice | Score | Passed all eight | Weakened | Mean worst change (ppm) |
| --- | ---: | ---: | ---: | ---: |
| Original self-play | 0.50299 | 434 / 1,005 | 298 / 1,005 | −1,253 |
| Plain supervised | 0.53097 | 440 / 1,005 | 196 / 1,005 | +1,260 |
| Plain uniform opponent | 0.54975 | 453 / 1,005 | 165 / 1,005 | +2,470 |
| Plain self-play | 0.56132 | 470 / 1,005 | 162 / 1,005 | +2,733 |
| Counts, supervised | 0.60124 | 512 / 1,005 | 160 / 1,005 | +3,742 |
| Counts, uniform opponent | 0.60852 | 523 / 1,005 | 161 / 1,005 | +3,723 |
| Counts, self-play | 0.60205 | 518 / 1,005 | 160 / 1,005 | +3,636 |
| Ridge | 0.57127 | 156 / 335 | 40 / 335 | +5,242 |
| Regression with counts | 0.59104 | 162 / 335 | 37 / 335 | +5,424 |
| Largest estimated gain | 0.72612 | 217 / 335 | 57 / 335 | +3,748 |
| Largest estimated net gain | 0.75802 | 229 / 335 | 40 / 335 | +5,504 |
| Best of six after measurement | 0.88526 | 284 / 335 | 17 / 335 | +6,185 |

The plain self-play gains for the three matched seeds were +0.00466, +0.06735 and +0.10299. Averaging seeds within each parent, **142 improved, 97 got worse and 96 tied**. The largest history, 195 parents from the first search with seed 240318, went down 0.00748. Four smaller groups improved. The single remaining parent tied. Weighting the histories equally gives +0.07961.

The new testers gave the designer little useful opposition at decision time. Every tester in both single-edit versions picked sector 1 on all 335 menus. With counts, a designer trained against the uniform opponent narrowly outscored self-play. Compare the results with a [flexible test on earlier Sectors edits](sector-flex.md). These new results concern a linear spring approximation and give no assurance that the edited gears would survive operation.

## Did repeated questions affect the result?

Three groups of three plain prompts and two pairs with counts had identical text across different menus. Every repeated offer passed all eight original probes. Yet for a given designer the A-minus-B readout could differ by up to 1.4193 for plain or 1.6311 with counts. Each request ran alongside the other five options from its menu.

We ran a [diagnostic](../scripts/workshop/ranking_aliases.py) after scoring. For each distinct repeated question, pick one recorded answer for that designer and copy it to all copies of that text. Preserve the six-option order and the original tie rule. Try every combination, 27 per plain designer and four per designer with counts.

In [all such assignments](../reports/ranking-aliases.json) all six self-play scores stayed unchanged. For seed 2731503, up to three choices changed in plain form. The only score changes across all 20 designers were at most one win in 335 for the plain base model and the plain uniform-opponent model at seed 2731504. Other inputs could also be sensitive to the batch. This check covers only the observed repeats.

```sh
REPORT=$(shasum -a 256 reports/edit-ranking.json | cut -d' ' -f1)
python scripts/workshop/ranking_aliases.py --report "$REPORT" --verify
```

A [separate batching check](ranking-batches.md#what-changed-when-we-grouped-the-same-prompts-differently) kept every prompt fixed and changed the surrounding requests. With counts, self-play changed 34 of 96 choices in that sample. The original layout reproduced every recorded value. Use the published grouping to replay the original grades.
