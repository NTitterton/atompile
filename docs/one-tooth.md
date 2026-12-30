# Which single tooth would you change?

The [ranked GPT-OSS designers](tooth-combinations.md#did-the-designer-learn-a-combination-or-a-shortcut) learned a useful shortcut. Pick the cut with the lowest individual cost at every position. All nine trained designers gave that same answer throughout training. If two cuts interfere with each other, which one should we undo?

**Start from the drawing that shortcut makes.** Keep it, or change one of its sixteen teeth to one of three other cuts. The 49 possible answers have the same mass and size. Aim for the lowest squared torque error on the worst of eight signed loads. A larger mean error can be the price of handling one difficult load better.

[Try a training example on a CPU](repair-tables.md). In question 333 the additive rule and the best answer in hindsight alter the same tooth. Their cuts differ and so do the outcomes.

## What does the designer know?

There are two sets of 49 drawings. Only the first is visible before a decision.

| Drawings | Center | Available information |
| --- | --- | --- |
| Probes | The original register-specific draft | Measured costs at all eight loads, including each one-tooth change around the draft |
| Answers | The combination of individual winners | The combined gear and 48 possible changes to it. The designer gets no new measurement. |

If the two centers happen to coincide, the designer already has all the answers. Some cases have just a few shared drawings. Report overlap in the held-out test. Keep all 480 requests and use the same two angular grids and four displacement pairs as [Tooth Combinations](tooth-combinations.md#what-is-held-out). These two experiments share their test conditions.

On the [480 held-out requests](tooth-combinations.md#which-drawings-were-available-before-the-test), the independent gear differs from the draft at a minimum of **five positions**. Every observation and every candidate answer is within one change of its own center. Those two sets of drawings therefore have **zero overlap** on all 480 requests. The known measurements cannot answer any of these questions directly. The planned subgroup comparison will have observations only in the zero-overlap group.

## How much can one repair improve?

On the **training** requests, the best single repair lowered worst-load cost on 1,018 of 1,024 gears. The mean improvement was 326.11 (pN nm)², about 1% of the original cost. That is the limit of what one change could do on these examples. The additive estimate found about half of it.

| Decision | Worst-load cost | Mean cost | Better than keeping | Worse | Best possible answer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Keep the independent choices | 32,292.80 | 29,737.63 | 0 | 0 | 6 |
| Add the individual effects | 32,130.32 | 29,990.75 | 883 | 138 | 627 |
| Best in hindsight | 31,966.69 | 29,843.21 | 1,018 | 0 | 1,024 |

To get the additive estimate, start with each of the eight original draft costs. For each altered site add its measured change from the draft. Charge any imbalance penalty once. Choose the candidate with the smallest maximum estimated cost over the eight loads. This takes one step, while the [earlier greedy rule](tooth-combinations.md#how-much-do-combinations-matter) can take sixteen.

Both traversals on the Spark checked [all 50,176 drawings](../reports/one-tooth-training.json) by two methods. Add up the four-tooth window scores. Separately read the signed error at every angle using just the positions that can affect that angle. All 102,760,448 readings were valid and within the clipping threshold. None of the training candidates tripped the imbalance penalty. The [full cost table](../reports/one-tooth-training.json.gz) contains integer sums over 256 positions in squared thousandths of a pN nm. Divide by 256,000,000 to recover the entries in (pN nm)².

## Can a model improve on adding the individual effects?

Use the [same frozen ranked prompts](../reports/combination-tokens.json) and 120B model in two new runs. The observer sees the same summaries. Both decoders start from the independent gear. They give every complete repair a score by comparing the proposed digit with rank zero at the edited position. Subtract the scores of the unmodified model in the same batch before comparing the digits. The unedited drawing has residual zero. One softmax covers **all 49 answers**.

- **Plain** starts with equal scores. Ties favor keeping the gear, then the lowest tooth number and then the lower rank.
- **Guided** adds the unrounded physical estimate from all 49 probes. Give the smallest predicted worst cost a score of zero. Subtract one point per additional 150 (pN nm)², stopping at −8. Before any updates, this decoder makes exactly the additive choice.

Teach the best single repair for four epochs. Continue for six epochs against uniform loads or against another learning player that selects a signed load. Half the loss depends on the worst load on the selected drawing, half on the tester’s choice. Average over all 392 pairs of actions at each update. The [training code](../src/nanollm/workshop/one_tooth_fit.py) keeps all three seeds and the [CPU check](../src/nanollm/workshop/one_tooth_audit.py) recomputes every objective from the scores.

The [primary comparison](../configs/one-tooth.json) is guided self-play against the additive estimate, pairing choices on worst-load cost. Also check how often a revision helps or hurts, compare the plain and supervised models, and try copying the action number at the nearest training request. This is a stationary torque exercise. A result here leaves motion, contact under deformation and delivered work open.

## How often did training help?

The guided self-play designer had the lowest average worst-load cost of the learned policies on **training**. It gave a worse result than the additive rule on more than half of the questions. The large improvements were concentrated at one installation.

| Decoder | Policy | Worst cost | Mean cost | Better than additive | Tied | Worse |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Plain | Keep | 32,292.80 | 29,737.63 | 138 | 3 | 883 |
| Plain | Supervised | 32,728.39 | 30,229.77 | 56 | 63 | 905 |
| Plain | Uniform opponent | 32,285.32 | 29,748.01 | 125 | 18 | 881 |
| Plain | Self-play | 32,276.82 | 29,800.88 | 129 | 9 | 886 |
| Guided | Additive | 32,130.32 | 29,990.75 | 0 | 1,024 | 0 |
| Guided | Supervised | 32,096.30 | 30,009.14 | 157 | 418 | 449 |
| Guided | Uniform opponent | 32,140.76 | 29,813.59 | 145 | 167 | 712 |
| Guided | Self-play | 32,076.11 | 29,971.09 | 174 | 331 | 519 |

All costs are in (pN nm)². For each request, first measure each seed's drawing, then average its cost over the three seeds. Compare that average with the additive choice on the same request. The [plain](../reports/one-tooth-fit-plain.json) and [guided](../reports/one-tooth-fit-guided.json) fits share the same ranked prompts, prefix states and unmodified readouts. Every policy keeps its own decision. There is no voting or selection of the best seed.

Guided self-play saved **517.77** on average where it won and lost **66.61** where it lost. The mean saving was 54.22, closing 33.1% of the 163.63 gap between the additive rule and the best single repair in hindsight. The median result was a loss of 3.40.

The [paired analysis](../reports/repair-effects.json) is a diagnostic chosen after training. Across 64 installations, self-play improved the mean on 15, tied on seven and lost on 42. Installation 20, which contains [question 333](repair-tables.md#play-one-request), contributed about 94% of the net gain. Leave out its 16 bands and the saving falls to **3.14**. Removing the 15 most favorable individual questions would erase the lead. All questions remain in the primary comparison.

All six testers picked the largest negative load on every training example. The hardest load was always in the last pair across the 50,176 possible answers. The negative direction was worse on 38,843 and the positive direction on 11,333, without ties. This makes a constant tester a useful comparison. The designer still faced a worst-load term in the objective even when the tester guessed wrong.

The two runs took 1,028 and 995 seconds of timed training on the Spark. All 6,144 optimizer steps passed the CPU objective check. The largest absolute discrepancy in a logged mean was below 9 × 10⁻¹⁶. To recover this table and the site sensitivity after fitting, run the [comparison](../scripts/workshop/repair_effects.py) below. Substitute `--package artifacts/experiments/tooth-repairers` for `--models runs` to read the exported training scores.

```sh
python scripts/workshop/repair_effects.py --models runs --verify
```

## Reproduce the training checks

Use the [Whole Pattern training tables](whole-pattern.md), the ranked prefix directory from [Tooth Combinations](tooth-combinations.md#can-the-two-encodings-use-the-same-training-run) and the same pinned weights and numerical libraries. The label check only needs the tables and the published files. Use `--record` before verification to create reports in a fresh experiment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmd=scripts/workshop/one_tooth_fit.py
python "$cmd" labels --root runs/whole-pattern --verify
pin=5053a1ef58de20f5d8711db263f44ecea958932fd844f61357eda3329acd90c7
for mode in plain guided
do
  set -- "$mode" --training "$pin" --checkpoints "$CHECKPOINTS" \
    --output "runs/one-tooth-$mode"
  python "$cmd" "$@" --cache runs/combination-prefix-ranked --fit
  python "$cmd" "$@" --verify
done
```

## Submit before scoring

Lock the training receipts for **both studies** before releasing the joint test probes. Use [the same probes](tooth-combinations.md#submit-both-encodings) for both passes of both studies. Each call below builds the frozen prefix once from the ranked prompts. It reads both sets of saved weights from disk. The prefix, base-model scores and each adapter’s complete digit readouts must agree on the two passes.

```sh
one_tooth_digest() { shasum -a 256 "$1" | cut -d' ' -f1; }
obs=$(one_tooth_digest reports/combination-observations.json)
set -- --fits "$(one_tooth_digest reports/one-tooth-fit-plain.json)" \
  "$(one_tooth_digest reports/one-tooth-fit-guided.json)" --observations "$obs" \
  --checkpoints "$CHECKPOINTS"
job=scripts/workshop/one_tooth_players.py
for n in 1 2
do
  python "$job" "$@" --predict --models runs/one-tooth-plain runs/one-tooth-guided \
    --output "runs/one-tooth-read-$n"
done
python "$job" "$@" --output runs/one-tooth-read-1 --repeat runs/one-tooth-read-2 --verify
```

Use `--record` before verification to create a fresh commitment. The [public decoder](../src/atompile/one_tooth_actions.py) subtracts the frozen logits in single precision before comparing alternatives in double precision. We check its actions against the training decoder and report how often the resulting drawing was already among the 49 probes.

## Which repairs did the designers choose?

The [submitted moves](../reports/one-tooth-choices.json) and [score arrays](../reports/one-tooth-logits.json.gz) cover 480 requests. Two fresh runs on the Spark agreed on all 645,120 scores. Each self-play designer changed one tooth on every request. The additive rule left six gears alone. The three plain self-play designers chose the same action as the additive rule 24, 25 and 28 times. The three guided ones agreed 54, 64 and 62 times. All six self-play testers chose the highest negative torque every time.

The [complete gear submissions](tooth-combinations.md#what-did-the-designers-submit) were frozen at the same time. The 49 possible repairs around the independent gear had zero overlap with the 49 measured examples for every request. None of these counts uses the costs of the proposed repairs.

## Grade the repairs

The scorer requires the two published Tooth Combinations commitments as well as the joint One Tooth predictions. The two studies keep separate scores. Every drawing in the repair set is checked against all signed angular errors and its exact window sum, including the candidates nobody chose. The verification pass reverses the order of placements, bands and phases.

```sh
set -- --choices "$(one_tooth_digest reports/one-tooth-choices.json)" --observations "$obs" \
  --related "$(one_tooth_digest reports/combination-choices-physical.json)" \
  "$(one_tooth_digest reports/combination-choices-ranked.json)"
job=scripts/workshop/one_tooth_scores.py
python "$job" "$@" --root runs/combination-tables --verify
python "$job" "$@" --check
```

The last command needs the released reports and a CPU. Use `--record` with the private tables to create scores for a fresh run after every submission is fixed. The [scorer](../src/atompile/one_tooth_scores.py) counts a rescue when the additive estimate would have made the independent gear worse and the new decision avoids that loss. It counts an introduced loss when the reverse happens.

## Does a gain transfer across installations?

Use the [same diagnostic as for training](#how-often-did-training-help) on all six fitted policies. The primary comparison stays fixed. Report the paired difference after leaving out each installation individually and after leaving out all eight registers at each displacement. An installation is one combination of register, shaft spacing and axial offset, with 15 related torque bands. Keep the 32 means visible. These omissions measure sensitivity to the particular sample. They do not supply independent replications.

Count the requests where the answer set and the measured set share 0, 2, 4 or all 49 drawings. Compute the same differences within each group. Also test how often a fixed choice of the highest negative torque finds the hardest load on each self-play design. This diagnostic follows the constant choices on training. Retain the positive counterpart and the original tester. A tie for the largest error counts as exact.

After both studies have committed and the scoring checks have passed, reproduce the [breakdown](../scripts/workshop/repair_sites.py) with the command below. The program rereads the predictions, verifies the complete scores and checks the primary endpoint before comparing installations.

```sh
python scripts/workshop/repair_sites.py --scores "$(one_tooth_digest reports/one-tooth-results.json)" --verify
```

## Did the training gain survive?

**No. Guided self-play lost to the additive rule by 92.41 (pN nm)²** on average across 480 held-out requests. It had saved 54.22 on training, with most of that advantage coming from one installation. In the new test the learned correction won 89 times, tied 39 times and lost 352 times. Each seed was worse on average. The losses were 78.98, 111.08 and 87.16.

The starting gear still left room for a useful repair. The best single change in hindsight improved 479 of the 480 requests. The additive rule recovered 34.4% of the available average improvement. Guided self-play recovered 5.9%. It beat keeping the gear on 303 requests and lost on 177. Of the trained methods, the guided designer facing a uniform opponent did best. It still lost to the additive rule.

| Choice | Worst load | Mean load | Worst minus additive | Better / tied / worse than additive |
| --- | ---: | ---: | ---: | ---: |
| Keep | 32,779.33 | 31,019.08 | 111.36 | — |
| Additive rule | 32,667.98 | 30,988.10 | 0.00 | — |
| Nearest training action | 33,125.64 | 31,272.68 | 457.66 | — |
| Plain, supervised | 33,111.57 | 31,344.40 | 443.59 | 72 / 0 / 408 |
| Plain, uniform opponent | 32,777.57 | 31,018.98 | 109.59 | 67 / 17 / 396 |
| Plain, self-play | 32,776.73 | 31,013.58 | 108.75 | 93 / 3 / 384 |
| Guided, supervised | 32,782.53 | 31,073.81 | 114.55 | 96 / 52 / 332 |
| Guided, uniform opponent | 32,707.02 | 30,988.75 | 39.05 | 87 / 11 / 382 |
| Guided, self-play | 32,760.38 | 31,035.78 | 92.41 | 89 / 39 / 352 |
| Best single repair in hindsight | 32,455.84 | 30,845.65 | −212.14 | — |

Both columns use squared torque error in (pN nm)². The worst column takes the maximum over the eight loads before averaging across requests. Each trained row averages three measured seed costs per request. The final column compares this average with the additive cost on each request. See [all individual seed results](../reports/one-tooth-results.json) and the [full cost table](../reports/one-tooth-results.json.gz). There are 23,520 candidate answers and 96,337,920 signed angle readings before aggregation.

### Was this another single-installation effect?

The [installation breakdown](../reports/repair-sites.json) shows losses on 25 installations and gains on seven. Each contains fifteen related requests. Removing any one installation left the guided self-play designer behind by between 77.60 and 102.77. Removing one displacement group at a time left it behind by 75.21 to 105.84. The median individual loss was 34.92. Where the designer won, the average saving was 120.86. Where it lost, the average cost increase was 156.57.

All six learned testers exactly matched the constant rule that chooses the largest negative torque. Across all 23,520 possible answers, the largest negative load was hardest 16,587 times and its positive counterpart was hardest 6,933 times. No other load was hardest. With eight actions available, the practical challenge for this tester was predicting the sign.

The [full-gear study](tooth-combinations.md#did-the-120b-designer-use-combinations) uses the same requests. Its Greedy control can make several edits. Its lower worst-load cost is a useful comparison if the one-edit restriction is lifted. These two studies share a test set.
