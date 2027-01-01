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

## Did the first check help?

**No. The self-play tester cost five verified repairs and gained none.** The designer alone found 113 repairs. Adding the tester reduced that to 108. It left 67 first-edit wins intact and cut later wins from 46 to 41. Across all 2,048 drafts, the pair paid for 75 more launches and tried 1,510 fewer edits. Reversing the remaining choices cost nine wins and gained none. In both orders, all 14 players verified fewer repairs when their tester took priority over the simple rule.

| Order and priorities | First edit | Later edit | Total | Of those, on call 128 | Attempts | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Increasing · neither | 52 | 36 | 88 | 3 | 23,029 | 260,998 |
| Increasing · designer | 67 | 46 | 113 | 3 | 22,907 | 260,544 |
| Increasing · tester | 52 | 30 | 82 | 0 | 21,533 | 261,087 |
| Increasing · both | 67 | 41 | 108 | 1 | 21,397 | 260,619 |
| Decreasing · neither | 55 | 61 | 116 | 5 | 22,688 | 260,670 |
| Decreasing · designer | 67 | 59 | 126 | 4 | 22,519 | 260,560 |
| Decreasing · tester | 55 | 52 | 107 | 5 | 20,797 | 260,829 |
| Decreasing · both | 67 | 50 | 117 | 4 | 20,616 | 260,719 |

Every row with model priorities uses the same three-seed GPT-OSS self-play votes. The designer improved on the increasing baseline by 25 wins, yet simply reversing the fallback order improved that baseline by 28. Compare players under the same order.

### Where did the launches go?

The self-play tester spent **96,836 of its 98,304 nominations** on starts that originally passed with reserve. Its first check found a failure 1,015 times. Checking the first marginal pass in increasing order, falling back to the first pass with reserve, found 17,120. These are counts across all possible edits. In the game only a subset of edits get tried.

On drafts 622, 1034, 1384, 1454 and 1515 the increasing designer finished a proof on launch 128, 128, 126, 127 and 125 respectively. With the tester it reached the same attempt number in each game and ran out of calls. On draft 1384, for instance, the designer reached edit 6 after seven rejections and verified the gain on start 4. The tester left too few launches to finish the eighth attempt.

| Increasing order | Designer alone | With tester | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Inkling | 88 | 82 | 0 | 6 |
| Frozen GPT-OSS | 114 | 109 | 0 | 5 |
| Supervised vote | 113 | 110 | 1 | 4 |
| Fixed opponent vote | 113 | 108 | 0 | 5 |
| Self-play vote | 113 | 108 | 0 | 5 |

The [complete report](../reports/first-check.json) includes all seeds and both orders. In the [compressed records](../reports/first-check.json.gz) every game lists calls, attempts, verified edit and witness start in that order. The last two are −1 for incomplete proofs. Drafts, edits and starts use zero-based numbering.

## Reproduce a comparison

[Supply two answer files](../examples/benchmark/README.md#first-check) for your own player. The [evaluator](../examples/benchmark/first_check.py) reads only the original flags and submitted priorities to set the order. The judge then reveals one outcome per paid call.

For the recorded players, the [archive builder](../scripts/workshop/first_check.py) reconstructs both responses and checks their SHA-256 values against the nine-task scores. It counts how many failures each tester caught across all 98,304 proposals, then verifies the game by a second method. With all outcomes visible it finds the first loss or first gain in each group and counts how many earlier starts must be billed. The price, number of attempts, chosen edit and witness must agree on every drawing. A second run visits the players and drawings in reverse and reconstructs the paid transcript hashes.

The two controls for order serve different purposes. Reversing **which draft we run first** must leave the results unchanged. Reversing **the numeric tie order within a draft** can change the result. We measure that effect.

Verify the [protocol](../configs/first-check.json) results and recount first nominations from the checkout root with the CPU environment.

```sh
export PYTHONPATH=.:src
python scripts/workshop/first_check.py verify --grades fd7353e74ace3efc559c9b82033997decd2748744bbad0752401fcae6bb0d08c
```

```python
import json
from scripts.workshop import first_check as check

data = check.f.game.load()
report = json.loads(check.grades.SCORE.read_bytes())
players = check.replies(check.settings(), data, report)
hints = players["gpt-oss/league"]["checks"]
reserve = caught = routine = 0
for (ok, strong, after), checks in zip(check.panels(data), hints, strict=True):
    group = (ok ^ strong) or strong
    first = group & -group
    for hint, passes in zip(checks, after, strict=True):
        reserve += bool(strong & (1 << hint))
        caught += not (passes & (1 << hint))
        routine += not (passes & first)
print(reserve, caught, routine)  # 96836 1015 17120
```
