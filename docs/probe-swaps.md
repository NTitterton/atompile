# Does the designer use the measurements?

Unadapted GPT-OSS-120B in physical cut order had the lowest average worst-load cost among the [submitted methods](tooth-combinations.md#did-the-120b-designer-use-combinations). It picked cut 0 for 6,595 of 7,680 teeth and never picked cut 2. A useful default could explain some of its advantage. This follow-up asks two questions.

1. Can we get the same performance by always submitting one drawing?
2. Does matching the feedback to the actual installation help when the *written* placement stays correct?

This is a diagnostic on the original answers and the same 480 requests. We chose the questions after seeing the scores. The benchmark will need other geometries for an independent test. We hold the checkpoint, adapters and decoder fixed.

## Which drawing would a fixed rule use?

Try each of the four repeated cuts, including any that perform poorly. For each policy, also try its most frequent full word and the drawing built from its most frequent cut at **each** tooth. Break ties by the smaller word or cut ID. These last two controls know the distribution of the policy's test outputs. Neither uses the answer labels to select its drawing.

As a check on sensitivity to the installation, submit the previously recorded design from each of the other three displacements. Restrict these transfers to the same shaft register, load band and starting drawing. This also changes the placement printed in the prompt. It cannot isolate the influence of the sensor readings.

## How do we isolate the effect of feedback?

At a fixed register and load band, the designer sees one of four shaft displacements and a set of 49 measurements. They describe the starting gear and all 48 one-tooth changes. Take two displacements A and B and evaluate the following drawings **at A**.

| Printed placement | Source of measurements | What changed |
| --- | --- | --- |
| A | A | Original decision |
| A | B | Only feedback |
| B | A | Only printed coordinates |
| B | B | Both, as in the transfer above |

Measure the cost of **A,B minus A,A** first. A positive difference means matching the feedback helped. Report both directions of every pair. Treat the two other differences as checks. An artificial mismatch can make a prompt physically inconsistent. Harm from swapping values could reflect sensitivity to that mismatch. A gain does not establish a learned model of the forces.

This gives 120 groups of 16 prompts and 1,440 ordered pairs. The three alternatives reuse each decision. Keep the 32 installation means and four displacement means visible. Report the count of changed designs and changed teeth separately from changes in cost. Repeated loads and neighboring offsets are correlated.

The intervention replaces the single-edit ranks and gaps, the robust single-edit choices and the eight starting costs together. It must preserve the starting word, register, load band, token positions of all 17 queries, physical cut order and batch order. Use four cyclic shifts of the measurement source. Each pass includes every original request once. We require that the zero shift reproduces the original hidden-state digest, raw scores and decisions. Require two matching passes for all four shifts. Publish the new choices before measuring their costs.

The primary designer here is unadapted GPT-OSS-120B. Show all three seeds for each trained method as secondary comparisons. Include Independent and Greedy as checks. They should respond only to the feedback because neither rule reads the printed coordinates. The separate ranked decoder would change the physical meaning of a digit under the swap. Leave it out.

## How is each drawing scored?

Use the [same two-phase tables](combination-tables.md) and center-of-mass limits as Tooth Combinations. Each comparison averages the maximum of the eight load costs per drawing, in (pN nm)². Hold the target constant within each pair. Keep illegal designs, missed angles and clipped errors with their original penalties. Sum integer ticks before dividing. Require exact agreement between the stored window sums and a separate reading of each signed rotation. Check every original submission against its earlier score and repeat in reverse installation and drawing order.

## Reproduce the fixed controls

Use the [Tooth Combinations snapshot](combination-tables.md#rebuild-and-check-the-archive) and the reports in this checkout. The control run needs only a CPU. As with the original studies, `--record` requires a fresh destination.

```sh
python scripts/workshop/score_probe_swaps.py --controls --verify
```

## Recompute the crossed choices

Use the [physical-order adapter package](tooth-combinations.md) and original GPT-OSS checkpoint. The first command checks the tokenization on CPU. The two `play` commands below read the same package in separate GPU processes and write to distinct empty directories. Use the same runtime as the [combination replay](combination-tables.md). Run `seal` on CPU to compare both passes. The last command checks the measurements with no model weights.

```sh
swap_hash() { shasum -a 256 "$1" | cut -d' ' -f1; }
swap() { python scripts/workshop/probe_swaps.py "$@"; }
swap tokens --verify
MODEL=$(swap_hash artifacts/experiments/combination-players/manifest.json)
PROMPTS=$(swap_hash reports/probe-swap-tokens.json)
swap play --model "$MODEL" --tokens "$PROMPTS" --output runs/swap-one
swap play --model "$MODEL" --tokens "$PROMPTS" --output runs/swap-two
swap seal --model "$MODEL" --tokens "$PROMPTS" \
  --output runs/swap-one --repeat runs/swap-two --verify
CHOICES=$(swap_hash reports/probe-swap-choices.json)
python scripts/workshop/score_probe_swaps.py --choices "$CHOICES" --verify
```

The `--verify` commands expect published records. In a fresh experiment substitute `--record` when first creating a record. Run the controls before the final comparison. The original forward pass keeps its own [raw scores](../reports/combination-logits-physical.json.gz). The new archive contains the three changed sets only.

## Did the input lengths change?

No. The four [input records](../reports/probe-swap-tokens.json) used 172,128 tokens each. The 17 output positions stayed fixed within every request across all shifts. All 1,440 swaps changed the prompt. The text on the unchanged shift matched all 480 original token sequences.

## What happened with one fixed drawing?

**Cut 0 everywhere beat the unadapted model and every submitted method on average worst-load cost.** It saved 235.77 (pN nm)² relative to the model, winning 348 times, tying 29 times and losing 103 times. The advantage appeared at each of the four displacements. This is the same tooth that the earlier [nominal study](whole-pattern.md#did-self-play-improve-the-complete-gear) selected. We added these controls after looking at the submissions.

| How the drawing was chosen | Word | Worst load | Mean load |
| --- | --- | ---: | ---: |
| Unadapted GPT-OSS-120B | 71 distinct | 32,545.98 | 30,772.18 |
| Repeat cut 0 | `0000000000000000` | 32,310.21 | 30,622.41 |
| Repeat cut 1 | `1111111111111111` | 32,515.37 | 30,624.66 |
| Repeat cut 2 | `2222222222222222` | 40,038.06 | 36,445.61 |
| Repeat cut 3 | `3333333333333333` | 39,581.67 | 35,859.26 |
| Most frequent model output | `0030000000000010` | 33,197.02 | 31,191.69 |
| Most frequent model cut at each tooth | `0010000000100000` | 32,312.54 | 30,613.48 |

Every entry uses the original 480 requests. None of the fixed drawings in this table had a balance penalty, missing pose or clipped error. Choosing the more common cut at each tooth recovered almost the entire advantage of repeating zero and had the lowest mean cost in the table.

Taking the model's answer from another displacement changed 1,312 of 1,440 drawings and 3,160 of 23,040 tooth decisions. Transferring the drawing lowered average worst-load cost by 4.20. It helped by 10.08 and 141.61 at the first two displacements and hurt by 13.54 and 121.34 at the others. Transferring Greedy and Independent hurt by 347.27 and 206.70 on average. The [control report](../reports/probe-baselines.json) includes the seed results and counts for all teeth. This comparison changes both coordinates and measurements. It leaves open the effect of changing measurements alone.

[Fixed Rim](fixed-rim.md) asks a different design question. There the tester can select the single hardest mounting and load after seeing the gear.

## Did the answers change?

**Yes.** At the same printed coordinates, the unadapted designer submitted a different drawing in **1,343 of 1,440** swaps. In total 3,096 of 23,040 individual tooth decisions changed. That is a little over two teeth per swapped request. No tie between maximum scores was involved for that designer.

| Shift in the source of feedback | Distinct drawings | Drawings changed out of 480 | Teeth changed out of 7,680 |
| --- | ---: | ---: | ---: |
| 0 | 71 | 0 | 0 |
| 1 | 67 | 451 | 1,025 |
| 2 | 73 | 447 | 1,048 |
| 3 | 71 | 445 | 1,023 |

Two independent runs on the same Spark agreed on all 1,290,240 individual scores across the ten designers and three testers. Shift zero reproduced the original model states and readings. The [decisions](../reports/probe-swap-choices.json) and [three new sets of raw scores](../reports/probe-swap-logits.json.gz) were fixed before evaluating their costs. Changing a decision does not tell us if matching the feedback improved the gear.

## Did the right feedback improve the drawing?

**The untouched model reacted strongly but gained no average advantage from the correct measurements.** Its own readings led to a mean worst-load cost of 32,545.98. The substituted readings scored 32,539.92. Matching the readings to the installation helped on 632 pairs, tied on 97 and hurt on 711. The difference was about 0.019% of the original cost. Even the sign changed between displacements.

In the table, **positive means that correct information helped**. Each difference is the cost with one or both inputs changed minus the original cost on the same target. All costs are in (pN nm)². The drawing, tooth and win counts refer just to replacing the measurements. Each row covers 1,440 pairs and 23,040 tooth comparisons.

| Designer | Drawings changed | Teeth changed | Swap readings | Swap coordinates | Swap both | Correct readings helped / tied / hurt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untouched | 1343 | 3096 | −6.07 | −15.26 | −4.20 | 632 / 97 / 711 |
| Supervised 2731503 | 1414 | 5209 | −18.19 | +3.08 | +68.93 | 716 / 26 / 698 |
| Supervised 2731504 | 1380 | 4000 | +28.64 | +34.80 | +31.64 | 722 / 60 / 658 |
| Supervised 2731505 | 1403 | 4712 | +104.21 | +65.32 | +64.22 | 754 / 37 / 649 |
| Uniform 2731503 | 1416 | 4856 | −44.50 | −25.70 | −33.63 | 648 / 24 / 768 |
| Uniform 2731504 | 1371 | 4017 | −13.93 | −11.44 | −22.47 | 641 / 69 / 730 |
| Uniform 2731505 | 1396 | 4183 | +14.35 | +19.68 | −3.97 | 645 / 44 / 751 |
| Self-play 2731503 | 1411 | 4838 | +30.69 | +26.24 | +4.21 | 727 / 29 / 684 |
| Self-play 2731504 | 1302 | 3031 | +4.12 | +1.75 | −4.36 | 624 / 138 / 678 |
| Self-play 2731505 | 1376 | 3923 | +52.44 | +18.64 | +43.24 | 666 / 64 / 710 |
| Greedy | 1400 | 10120 | +347.27 | 0.00 | +347.27 | 992 / 40 / 408 |
| Independent | 1432 | 6284 | +206.70 | 0.00 | +206.70 | 884 / 8 / 548 |

The engineering rules provide two useful checks. They always returned the same answer when only the coordinates changed. Taking readings from another placement hurt both. The measurement swaps still affected fewer than half the teeth even for Greedy.

### Which placements benefited?

Each row below pools eight registers and 15 load bands. Each load band has three substitute sets of readings. The fitted designers average the three seed results on the same pairs.

| Spacing and axial change in Å | Untouched | Supervised | Uniform | Self-play | Greedy | Independent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +0.038, +0.277 | −27.07 | +38.98 | +38.85 | −43.75 | +605.85 | +353.07 |
| −0.092, +0.115 | −144.47 | −15.87 | −48.55 | −42.18 | +526.50 | +410.21 |
| −0.038, −0.277 | +83.33 | +101.40 | +32.95 | +116.60 | +203.38 | −37.12 |
| +0.092, −0.115 | +63.94 | +28.37 | −82.03 | +85.66 | +53.33 | +100.63 |
| Mean | −6.07 | +38.22 | −14.69 | +29.08 | +347.27 | +206.70 |
| Installation means above zero out of 32 | 15 | 16 | 12 | 14 | 26 | 20 |

All three self-play seeds benefited on average. Yet the average self-play designer with the right feedback scored **33,626.99**, worse than the unchanged checkpoint and the 32,310.21 cost of always repeating cut 0. The [matched training comparison](training.md#does-training-the-tester-help) also favors uniform testing on this task. Sensitivity to the supplied measurements and absolute performance answer different questions.

The [full results](../reports/probe-swaps.json) preserve each installation mean and the change count for every tooth. The two traversals agreed on all 53,788 combinations of drawing and target requested across the controls and swaps. The measurement swaps had no illegal drawings, missed angles or clipped errors. The same four displacements recur in both roles. Treat these as related diagnostics on one rigid contact study.
