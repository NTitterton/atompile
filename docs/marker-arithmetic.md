# Why can moving an answer change its score?

In [Separate Cuts](separate-cuts.md#reversing-the-list) we gave every answer the same logical position and blocked attention between answers. Reversing the list still changed 150 of 480 self-play decisions. The program applies attention over a wide array, with forbidden entries masked. Moving a visible key through that array can change the arithmetic even if the allowed inputs stay identical. The mixture of experts introduces a second possibility. A small change before routing can affect which experts a token uses.

This [diagnostic](../configs/marker-arithmetic.json) uses the frozen GPT-OSS-120B checkpoint. Only the first eight **training** drawings enter the calculation. Keep the public trained weights, submitted designs and grades unchanged.

## Follow the first difference

Pack eight drawings and their reversals as one group of 16, just as in the [earlier probe](../reports/separate-probe.json). Reverse whole markers so each opening travels with its original cut. Recover the earlier fingerprint before the last layer and all 512 digit scores. Match each token to its counterpart before comparing anything.

Record the outputs of the query, key and value projections, the mixture entering the output projection, projected attention, selected expert sets and the layer output. Track how many marker tokens change, how many scalar values change and the maximum absolute difference. Check the prefix and padding separately. In the last layer only the sixteen marker targets need queries. This localizes the first observed discrepancy to a stage. It cannot identify a particular GPU instruction.

## Put every visible key in the same place

As a controlled change, give each marker its own attention calculation over the question and that marker alone. Compute the projections once. Keep all 200 question tokens, 11 tokens per branch, the same causal rule, rotary positions, window, attention sink and decoder weights. The key for a given token in a branch is now at the same index in every branch. Each token still goes to the original expert bank. The model sees the submitted order. We restore the order only for comparison.

Repeat this check with a separate random permutation for each drawing. Require exact equality of all restored hidden outputs and final logits for both compact layouts, including the eight unchanged examples across the two batches. Repeat the measurement in a second process. Agreement here would concern these examples and this implementation on the Spark. It would leave open the effect on training, the trained designers and their physical performance.
