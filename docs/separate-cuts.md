# Does a gear designer need to see the other choices?

The first [Two Cuts designer](marker-order.md) changed its answers on 477 of 480 wheels when we reversed the cuts. [Shuffled Cuts](shuffled-cuts.md) gives each drawing a different ordering during training. Still, the first marker can only see the question and its own text. The last marker can see every earlier offer as well.

What happens if we let GPT-OSS-120B read each of the 16 markers as if it were first? The model still sees the entire original gear and which two teeth are missing. It still sees the proposed cuts, their two local neighborhoods and an inspector’s opening. It can compare the sixteen scores at the end. It loses the ability to change an option’s score based on what came before it in the list.

## Change attention, keep all the words

Use the [same tokens](../reports/shuffled-inputs.json), including the independent shuffles of the designer and inspector options on 1,920 practice drawings. Score the next digits 0 and 1 at every marker. Keep all 200 question tokens and sixteen 11-token markers, with the same eight trailing pads. The [protocol](../configs/separate-cuts.json) changes what the model can see in all 36 attention layers.

- Each token in the question sees the earlier question and itself.
- The first token of **any** marker has position 200. The last has position 210. The marker can read the question and the causal part of its own eleven tokens. In layers with a sliding window, apply the original window to those logical positions.
- The two players share the input. Correct the digit scores against the frozen model with the same attention rule. Use the same supervised schedule and train separate branches against a fixed opponent and with self-play. This gives 18 new adapters, from three seeds, two roles and three stages. Each has 331,776 learned parameters in the last attention layer.

## Compare four presentations

Use the same 480 drawings and all 7,680 physical answers from Shuffled Cuts. We registered this [comparison](../configs/separate-cuts.json) after the shuffled fit and before collecting its test decisions or measuring its new wheels. Both studies evaluate on the very same questions. The original reversal test used an earlier set of 480.

| Presentation | Cut markers | Opening markers |
| --- | --- | --- |
| Standard | Ordered 00 to 33 | Ordered 0 to 15 |
| Shuffled | A permutation for this drawing | An independent permutation |
| Mirrored | Reverse the shuffled cuts | Keep the shuffled openings |
| Reversed | Reverse the shuffled cuts | Reverse the shuffled openings too |

The mirrored view gives each cut a different opening. The reversed view keeps the two halves of every option together. The same complete marker should see the same logical input wherever it appears. We will measure any discrepancy after restoring the physical order. A different first maximum on an exact tie is possible even with identical scores.

The primary comparison is **self-play with separate markers minus self-play with ordinary causal attention**, both trained with shuffling and tested on the shuffled view. Give each drawing its mean credit across the 128 starts in the 20 fs screen. A start that fails any brake earns zero. For a positive result require both a positive mean gain and a positive lower endpoint in 20,000 paired resamples within site pairs. Draw four questions with replacement in each of 120 site pairs. Report sorted ranks 500 and 19,501, counting from one.

Also compare with a fixed opponent, with supervision, and with the [local triples rule](brake-players.md). Report inspectors separately. Even perfect consistency when the whole list is reversed would leave open whether the choices work at smaller steps or with directly evaluated forces.
