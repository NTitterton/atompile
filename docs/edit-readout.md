# Why did the same adapters repair 67 gears in one test and 193 in another?

The GPT-OSS self-play designers saw the same 2,048 original gears in two published runs. On [ordinary AtomBench questions](direct-events.md#what-did-the-public-questions-measure) they earned 67 strict wins. In [One Inspection](one-inspection.md#did-the-trained-players-repair-the-gear) they earned 193. A simple estimate from earlier gears already earned 203. A strict repair keeps every working start and adds at least one.

This is a [retrospective analysis](../configs/edit-readout.json). We know the published counts. We change how we turn existing model scores into choices, without fitting new weights or using a new test set. The outcome is specific to these simulations.

## What can we separate?

The **public** question asks for one number from 0 through 47. The **inspection** format uses digit choices at 16 positions. At each tooth, three changes are legal. Both archives give one score per possible edit per seed. First align those scores by tooth and replacement cut. The formats also change the text the model sees. A difference between formats can reflect the question, the choice tokens or both.

Apply five rules to each format at three stages of training.

1. **Vote.** Each seed chooses its favorite edit. The majority wins. If all three disagree, take the first seed’s answer. This is the public rule.
2. **Mean.** Take the highest average raw score across seeds. A strong preference can outweigh two slight preferences.
3. **Difference.** Subtract the frozen model’s score on the same prompt and edit from each seed’s score, then average. A high score that stays high after training gives a small change.
4. **Bounded.** Center each seed’s 48 differences on their mean and apply the hyperbolic tangent. Average the resulting log probabilities, giving each seed a bounded adjustment before taking the most likely edit.
5. **Combined.** Before computing those log probabilities, add twice the [historical score](../src/atompile/inspection_rules.py) for each edit. This is the original inspection rule. The historical score uses earlier gears and the unedited draft’s 128 grades.

For comparison, **history alone** always chooses the highest historical score. Give all methods the same measured outcomes after making choices. Report strict repairs, damaged drafts, net starts gained, the number of distinct edits used and the most common edit. Count gains and losses against the historical choice on the same draft.

## Does the adjustment need the right gear?

Leave the historical estimate in place. Shift the complete table of averaged bounded adjustments by one drawing, then two and so on, wrapping at the end. At offset 1 the first drawing gets the second drawing’s adjustment, the second gets the third, and the last gets the first. Calculate strict wins at every offset. At offset zero check that this computation agrees with Combined on every drawing.

These 2,047 wrong assignments keep the same overall preferences across the 48 edit numbers. They move **both** the drawing and its start grades together. The [earlier control](one-inspection.md#did-the-trained-players-repair-the-gear) changed only the grades in the model input. Shifts reuse the same drawings and do not supply independent trials or a fresh test. A correction that consistently helps its own gear should outperform most of the shifted versions.

The tester is separate. The public tester archive keeps the top legal nominations and unrestricted favorite per proposal. Rebuilding a complete distribution over all possible starts would require new model calls.
