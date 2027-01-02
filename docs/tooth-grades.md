# Can a designer forecast a failed start?

Several of the earlier [launch forecasts](machine-practice.md) reduced to a constant answer. This time each machine comes with historical examples, and the digits for pass and fail change places. The [direct experiment](three-neighbors.md) tests a three-site explanation found in an earlier panel. Can the [designers](brake-players.md) recognize which combinations work on new wheels?

## Two versions of a pass or fail question

Keep the outer 13 cuts, center cut and brake fixed within each prompt. Show all 16 choices for the two remaining cuts. The first character in each triple is site 8, the second is site 9 and the third is site 10.

- **Examples.** Show results at this brake for triples `000`, `011`, `101`, `112`, `201`, `210`, `303` and `313`. Each example comes from [Opposite Teeth](opposite-teeth.md), where the recorded grades for that triple agree on this test.
- **Rule.** Give the same examples and the proposed local rule, including its exception for the middle brake. This checks the ability to apply a stated rule separately from recognizing a pattern in the examples.

All 32 triples appear in the forecasts. The **primary comparison excludes the eight triples shown in each prompt**. Score one answer per wheel and brake. Require a pass at both integration steps. A disagreement therefore counts as a failed case.

## Compare frozen players

The [protocol](../configs/tooth-grades.json) uses the original GPT-OSS-120B and the nine frozen designer adapters trained before this follow-up. Read both next-digit logits at the end of each option. No earlier reply enters the next option's context. Reverse option order and swap the meaning of the two digits independently. Round each pass-minus-fail margin to the nearest millionth, with ties to even. Sum the signed margins over the four prompt variations and across all three seeds of an adapted player. Predict a pass for a positive total. The original model uses the same four variations.

This is a transfer test. The adapters learned to **choose** from different two-site edits using a work score across five brakes. They have never been trained to give binary answers in this format. The forecasts use raw logits without subtracting the frozen model's answers. Repeat the evaluation with group and player order reversed. Publish the raw scores before starting the new interventions.

## What to count

Compare the number of correct forecasts from the self-play designers against original GPT-OSS on 16 backgrounds × 24 unseen triples × three brake settings, with only the historical examples provided. Report gains and losses on identical questions. Include the supervised and fixed-opponent designers, the stated rule and both constant answers. Report both classes, the eight shown triples, the rule prompts and the full set separately. Each background has many related measurements. Repeating one triple across 16 wheels does not create 16 independent laws of contact.
