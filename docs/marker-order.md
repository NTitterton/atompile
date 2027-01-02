# Does the model follow the cut or the position in the list?

The [two players](brake-players.md) use the same prompt. At the first marker the designer can choose two cuts labeled `00`. At that same marker the inspector can choose opening 0. Both labels have always been at the front of the list in training. A model could do well by remembering the marker positions.

We fixed this [secondary comparison](../configs/marker-order.json) while the original evaluation was running. We had observed the original choices and the results on the repeating wheel. We use the same 480 random test drawings. Reordering a list provides a new test of how the policy reads it. It does not give us new machines or an independent estimate of generalization.

## Move one part at a time

The part before `@` describes an answer and the local tooth shapes that answer creates. The part after `@` describes the opening and its neighbors on the original drawing. Move each part with its own digits. Here is the first marker on a wheel missing teeth 0 and 1 with zeros everywhere else.

| Order | First marker | Choice for designer | Choice for inspector |
| --- | --- | --- | --- |
| Original | `00:000/000@00:045=` | 00 | 0 |
| Reverse cuts | `33:033/330@00:045=` | 33 | 0 |
| Reverse openings | `00:000/000@15:004=` | 00 | 15 |
| Reverse both | `33:033/330@15:004=` | 33 | 15 |

A reversal moves position `j` to `15 − j`. It has no fixed point. Each role gets a control that leaves its own half untouched while reversing the other half. The question, the options, the amount of space for each option and the grouping of drawings stay fixed.

Use the original GPT-OSS-120B and all 18 adapters. Compute the base model's digit margins again for each prompt and correct each adapter against that exact presentation. Average probabilities across seeds, round as in the original game and choose the earliest displayed maximum. Translate the winner back into the cut or opening it denotes. As a check, recover all 291,840 original random-test logits exactly. Repeat all 1,167,360 scores in reverse group, batch and player order.

## Read the result

The primary question concerns the self-play designer when **only the cuts move**. For each drawing compare its new answer with its own original answer.

* Give +1 if it picks the same cuts.
* Give −1 if it returns to the same marker, which now means different cuts.
* Give zero if it does neither.

Report all three counts. Average the signed value over 480 drawings. Resample four questions with replacement inside each pair of missing positions, pairing the two orders. Generate 20,000 draws with NumPy `default_rng(270102301)` in draw, position-pair and question order, sorting pairs lexicographically. Use ranks 500 and 19,501, counting from one. An interval entirely above zero favors the cuts. An interval entirely below zero favors the marker. Otherwise the comparison is unresolved. Both outcomes are about the behavior of this trained policy. The changed text preceding a marker could matter even if the network ignores absolute position.

### Additional checks

Report both players on all four orders. For an additional four-request choice, average the rounded probabilities after mapping each list back to physical order. Break ties by the smaller physical index. Score designers at the original 20 fs setting across all 128 starts with all five brakes. For each inspector measure the regret at its chosen opening, both for a uniformly sampled answer and for its own team's designer. Regret is the difference from the best answer at that opening.

The four-request choice costs four times as much as one presentation. The simulation scores use the original test archive. They describe sensitivity to presentation within this experiment. Changing the wording cannot establish efficiency or reliability with direct forces.

## Reproduce the inputs and choices

Use the [training environment](../AGENTS.md#checks) and the original adapters in `runs/brake-players`. For each order we keep two groups of 240. The [input check](../src/nanollm/workshop/marker_order.py) reconstructs every token from the rendered text and checks each marker against a permutation of the original token IDs. In an 11-token marker, only the cut fields at offsets 1, 3 and 5 move when the cuts reverse. The opening fields are at 7 and 9. Each number here starts at zero.

```sh
export PYTHONPATH=src
script=scripts/workshop/marker_order.py
for phase in tokens rebuild
do
    python "$script" "$phase" --checkpoints "$CHECKPOINTS" || exit 1
done
```

Use `TOKENS` for the digest of `reports/marker-inputs.json`. Complete both traversals before recording their common scores.

```sh
for phase in predict repeat record verify
do
    python "$script" "$phase" --checkpoints "$CHECKPOINTS" --tokens "$TOKENS" || exit 1
done
```

The [choice reader](../src/atompile/marker_order.py) recovers both players’ decisions from the stored logits. To replay a published set without inference use `python "$script" check --sha256 "$CHOICES"` with the digest of `reports/marker-choices.json`.

The [input receipt](../reports/marker-inputs.json) counts 1,920 contexts, 721,920 nonpadding tokens and 30,720 markers. It repeated exactly when the Spark rebuilt the groups in reverse order, checking both answer digits at every marker. Use `TOKENS=5435866501e9029bb4b82903f5979719da9d74e92bb3a812c23b4976791cb656`.

### Score all four orders

Use the same `CHOICES` and set `SCORES` to the SHA-256 of the original `reports/brake-results.json`. The [analysis](../src/atompile/marker_scores.py) checks the earlier designer and inspector totals before accepting the additional comparisons.

```sh
for phase in record verify
do
    python scripts/workshop/marker_scores.py "$phase" --choices "$CHOICES" --scores "$SCORES" || exit 1
done
```

## The predictions

[Replay the choices](../reports/marker-choices.json) with `CHOICES=abda99ed587809d1f9b45b40e8f3913251be6bcbf62962817f4d29d2a7e80c19`. The [compressed scores](../reports/marker-choices.json.gz) have SHA-256 `2c5a4db955ba7e32e8ff20b41d842da7d6c516277337095326db5bede5c8d13e`. The second traversal on the same Spark reproduced all 1,167,360 values. The two original groups agree with the [earlier run](brake-players.md) at every digit. Separately recomputing the probabilities from the stored logits, applying the two permutations and checking all 19,200 answers recovered the same winners, including the four-request choices.

## Does it follow the cut?

**Reversing the cuts changed 477 of the self-play designer's 480 answers.** It kept the physical cuts on 3 drawings and selected the same marker on 152. On the other 325 it changed both. The paired contrast was (3 − 152) / 480 = −0.3104. The registered interval of −0.3479 to −0.2750 favors the position. It would overstate the result to say the model simply picked the same position every time.

Take the first drawing, `331122120X103Y13`. In the original order the designer chose `01` from the second marker. After reversing just the cuts it chose `33` from the first marker. Neither the position nor the pair stayed the same. Reversing just the openings gave `00`, and reversing both gave `03`. The four-request choice was `00`.

### How much work did it cost?

Each column below gives mean credit over the same 480 drawings and 128 starts per drawing. The designer receives zero on a start that fails any of the five brakes. We replayed every decision from the [20 fs measurements](../reports/brake-test.json).

| Designer | Original | Reverse cuts | Reverse openings | Reverse both | Four requests |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 0.336025 | 0.333734 | 0.335060 | 0.333968 | 0.335593 |
| Supervised | 0.337561 | 0.332036 | 0.338460 | 0.332789 | 0.338172 |
| Fixed | 0.339211 | 0.332321 | 0.339798 | 0.330607 | 0.337575 |
| Self-play | 0.339223 | 0.332441 | 0.339906 | 0.330920 | 0.337865 |

Reversing just the cuts cost self-play **403 successful starts** in total, from 34,837 down to 34,434. For scale, the [original gain over supervision](brake-players.md#did-the-players-improve-on-new-wheels) was 103. Moving just the openings also changed 337 designs, yet the number of successful starts rose by 38. A change of answer need not be a loss.

The self-play inspector kept the same physical opening 28 times and the same marker 79 times when just the openings moved. Measured against uniformly sampled answers, the mean avoidable loss it found fell from 0.146008 to 0.137000. Against its team's chosen designs the loss fell from 0.145181 to 0.130511. The team's designs also changed. The [score report](../reports/marker-scores.json) includes both checks for every method and the full distribution of answers.

These results demonstrate a dependence on how we present the choices. We trained on a fixed list in which each cut was always next to the same opening index. Reversals change the pairing of those fields and the text visible before a marker. This study cannot isolate which feature of the text the players learned.

[Shuffled Cuts](shuffled-cuts.md) changes the practice lists for both roles, then tests the resulting models on separate drawings.

## Did shuffling during training help?

[Training on shuffled lists](shuffled-cuts.md#did-training-on-shuffled-lists-help) improved retention of the same cuts under reversal on new examples. The difference in measured work on the shuffled questions remained uncertain. The original 480 drawings did not enter this comparison.
