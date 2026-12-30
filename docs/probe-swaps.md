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
