# What is a good first check worth?

You have 128 simulated launches to repair a gear. An extra simulation spent on a bad edit can leave a good edit one short of proof. Can a language model identify a vulnerable start early enough to let us try another repair?

[First Check](../configs/first-check.json) connects two [public AtomBench tasks](../examples/benchmark/README.md#run-the-nine-additional-tasks) to the [one-sweep environment](../examples/benchmark/README.md#one-more-start). The model supplies just two answers per drawing. The designer selects one edit. The tester picks one originally successful launch to test **for each edit**. Everything else follows the same simple rule.

This is a retrospective study. The contact fields, original grades, the example callback and the first checkpoint’s responses are already public. We fixed this comparison while the second checkpoint was repeating its responses, before counting the combined repairs. The players receive no further training. This is separate from [Two Cuts](five-brake-design.md), which uses fresh drawings and five brake settings.

## Hold the first edit fixed

Use the original 2,048 drafts with 48 edits each. A match has 128 paid observations, each from the 20 fs contact field at 925 pN nm. To earn a point, preserve every old pass and show one new pass on the same edit. Give up the edit immediately on a loss or when no gain remains possible. The 128th observation counts. An incomplete proof scores zero.

- **Neither.** Take edits in increasing order. Within each edit, check the original passes with little margin first, then the other passes, then the failures. Use increasing start IDs within each group. The [example callback](../examples/benchmark/README.md#give-a-player-one-answer-at-a-time) scored 88 repairs with 260,998 calls this way.
- **Designer.** Move the model’s proposed edit to the front once. Keep the remaining order intact.
- **Tester.** Move the model’s nominated start to the front on each edit. Skip it when reaching its usual place in the list.
- **Both.** Apply both priorities.

The main comparison uses the three-seed GPT-OSS self-play vote from the [direct questions](direct-events.md). **Does Both verify more repairs than Designer?** The first edit stays fixed, so any extra repair must come after a rejection. Count the gains and losses on matched drafts. A tie falls short. Compare trials, calls and wins on the final call. Report how many of the first choices would have worked with the entire budget. This count must agree with Inspect Design when a model chooses the edit.

For a sensitivity check, keep the two preferred choices first and reverse the remaining edit IDs and the numeric order inside each of the three start groups. Report it separately. Also report both frozen checkpoints, each training phase and each individual GPT-OSS seed. The same drawings recur throughout. The matched counts describe this collection, without claiming independent observations across seeds or orders.

Unlike [Repair Budget](repair-budget.md), a contestant does not need to submit a complete ranking of test risks or an estimate of each gain probability. The tester cannot change the second and later checks on an edit. Any model that can answer the two ordinary questions can play.

## Reproduce a comparison

[Supply two answer files](../examples/benchmark/README.md#first-check) for your own player. The [evaluator](../examples/benchmark/first_check.py) reads only the original flags and submitted priorities to set the order. The judge then reveals one outcome per paid call.

For the recorded players, the [archive builder](../scripts/workshop/first_check.py) reconstructs both responses and checks their SHA-256 values against the nine-task scores. It counts how many failures each tester caught across all 98,304 proposals, then verifies the game by a second method. With all outcomes visible it finds the first loss or first gain in each group and counts how many earlier starts must be billed. The price, number of attempts, chosen edit and witness must agree on every drawing. A second run visits the players and drawings in reverse and reconstructs the paid transcript hashes.

The two controls for order serve different purposes. Reversing **which draft we run first** must leave the results unchanged. Reversing **the numeric tie order within a draft** can change the result. We measure that effect.
