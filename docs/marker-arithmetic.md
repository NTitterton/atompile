# Why can moving an answer change its score?

In [Separate Cuts](separate-cuts.md#reversing-the-list) we gave every answer the same logical position and blocked attention between answers. Reversing the list still changed 150 of 480 self-play decisions. The program applies attention over a wide array, with forbidden entries masked. Moving a visible key through that array can change the arithmetic even if the allowed inputs stay identical. The mixture of experts introduces a second possibility. A small change before routing can affect which experts a token uses.

This [diagnostic](../configs/marker-arithmetic.json) uses the frozen GPT-OSS-120B checkpoint. Only the first eight **training** drawings enter the calculation. Keep the public trained weights, submitted designs and grades unchanged.

## Follow the first difference

Pack eight drawings and their reversals as one group of 16, just as in the [earlier probe](../reports/separate-probe.json). Reverse whole markers so each opening travels with its original cut. Recover the earlier fingerprint before the last layer and all 512 digit scores. Match each token to its counterpart before comparing anything.

Record the outputs of the query, key and value projections, the mixture entering the output projection, projected attention, selected expert sets and the layer output. Track how many marker tokens change, how many scalar values change and the maximum absolute difference. Check the prefix and padding separately. In the last layer only the sixteen marker targets need queries. This localizes the first observed discrepancy to a stage. It cannot identify a particular GPU instruction.

## Put every visible key in the same place

As a controlled change, give each marker its own attention calculation over the question and that marker alone. Compute the projections once. Keep all 200 question tokens, 11 tokens per branch, the same causal rule, rotary positions, window, attention sink and decoder weights. The key for a given token in a branch is now at the same index in every branch. Each token still goes to the original expert bank. The model sees the submitted order. We restore the order only for comparison.

Repeat this check with a separate random permutation for each drawing. Require exact equality of all restored hidden outputs and final logits for both compact layouts, including the eight unchanged examples across the two batches. Repeat the measurement in a second process. Agreement here would concern these examples and this implementation on the Spark. It would leave open the effect on training, the trained designers and their physical performance.

## Reproduce the trace

The [compact implementation](../src/nanollm/workshop/branch_attention.py) projects each input once. It reuses the projected question for all 16 branches. The [observer](../src/nanollm/workshop/marker_arithmetic.py) takes the input to the output projection as the weighted mixture of values. It compares selected expert sets after sorting their IDs, regardless of their routing weights. Each group has four examples through the first 35 layers and sixteen for the final readout.

On CPU, the values and all four projection gradients in a small double-precision GPT-OSS decoder matched individually expanded examples. The tests also check for gradients reaching a different branch. The frozen 120B calculation is a separate test on CUDA.

Use the [Spark environment](../AGENTS.md#checks) with the existing GPT-OSS checkout. Provide `CHECKPOINTS` as the checkpoint directory and `DIGEST` as the SHA-256 of `reports/marker-arithmetic.json`. For a new file, use `record` with the same checkpoint argument and leave out `--sha256`. The second process compares all fields and raw logits.

```sh
export PYTHONPATH=src
tool=scripts/workshop/marker_arithmetic.py
python "$tool" repeat --checkpoints "$CHECKPOINTS" --sha256 "$DIGEST"
python "$tool" check --sha256 "$DIGEST"
```

The [reader](../src/atompile/marker_arithmetic.py) rechecks the controls, restores the physical order and compares the two layouts without a GPU. It needs Python and NumPy to inspect the recorded arrays. The command above additionally checks the versions and files used by the Spark.

If the compact treatment passes on the eight practice drawings, the [trained-player check](compact-cuts.md) will repeat the original evaluation on 480 gear drawings with all 18 adapters held fixed.

## Where did the first change appear?

**In layer 0, the first of 36 layers.** All query, key and value projections agreed after matching the same option in the two orders. The first observed difference was in the mixture of values entering the output projection. Of 1,408 option tokens, 29 differed there. That amounted to 60 scalar values, with a largest absolute difference of 0.0078125. The [layer trace](../reports/marker-arithmetic.json) does not distinguish which operation inside attention first rounded differently.

The table counts option tokens with any change in a given quantity under the original masked calculation. Expert counts compare sets of selected IDs and ignore their order and weights.

| Layer, starting at zero | Queries | Mixed values | After projection | Expert sets | Layer output |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 29 | 19 | 0 | 16 |
| 1 | 16 | 107 | 102 | 0 | 98 |
| 2 | 98 | 223 | 207 | 2 | 205 |
| 18 | 1,210 | 1,408 | 1,408 | 82 | 1,408 |
| 34 | 1,408 | 1,408 | 1,408 | 353 | 1,408 |
| 35, terminal queries only | 128 | 128 | 128 | 53 | 128 |

There were also differences outside the 16 options. The first appeared at 20 question tokens in the output of layer 5. The inputs to that layer’s attention, its observed attention outputs and the selected expert sets agreed on those question tokens. The question cannot read any of the options. Comparing those intermediate arrays helps distinguish numerical behavior of the batch from the information a token is allowed to read. The first difference on padding appeared at layer 28.

## What changed with the compact calculation?

| Same options, different order | Changed digit scores / 256 | Mean absolute change in the digit gap | Same top option / 8 |
| --- | ---: | ---: | ---: |
| Original mask, reversed | 256 | 0.084957 | 5 |
| Compact keys, reversed | 0 | 0 | 8 |
| Compact keys, separate shuffle per drawing | 0 | 0 | 8 |

The two compact runs agreed at every recorded stage after alignment, including the question and padding. The unchanged halves also agreed across both batches. A second process reproduced the entire report on the same Spark. The [trained-player test](compact-cuts.md) can proceed.

**Changing the calculation changed the predictor.** With the original order held fixed, switching from masked to compact keys changed all 256 digit scores and four of eight top options. The compact result on the first drawing also picked a different winner from evaluating each option in isolation. The result establishes order consistency on this small probe. It leaves open which output is more useful.
