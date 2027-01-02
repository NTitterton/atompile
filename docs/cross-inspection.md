# Does a gear inspector learn to challenge other designers?

Suppose the inspector chooses a start that jams every one of the sixteen candidate wheels. It has found a hard start. The designer could not have helped. A more useful inspector would find a place where a different answer to **the same question** would have worked better.

The [self-play game](brake-players.md) trains an inspector for precisely this job. Does the skill transfer to a designer that never trained against that inspector?

## Who faces whom

Use the [same 480 drawings](shuffled-cuts.md) and 7,680 completions. Freeze each player’s physical choices before pairing the opponents. An inspector sees the incomplete drawing and chooses one of 16 openings. It cannot see which of the 16 repairs the designer picked. A designer cannot see the challenge.

| Family | What the two players saw while learning |
| --- | --- |
| Original | The same position in the list for each choice |
| Mixed | A different shuffle on each drawing, with independent orders for repairs and openings |
| Separate | The same shuffles as Mixed, with [attention restricted](separate-cuts.md) to the drawing and one choice at a time |

All families share the same GPT-OSS-120B checkpoint, seeds and training drawings. Each nominated player combines three seeds. Only the family that trains the opponent changes across a row of the main comparison.

Use each family's **self-play designer** against inspectors from the other two. For each of those six ordered pairs, compare two inspectors from the same family. Both start from its supervised weights and train for four more passes. One faces a fixed supervised designer. The other faces a designer that learns at the same time.

## What counts as a good challenge?

At a given opening, each physical answer has eight starts. A start has to pass all five brakes to earn credit. Take the mean credit at this opening for the best of the 16 answers and subtract the mean for the submitted answer. The inspector earns that difference, called **regret**. If the best repair scores 0.45 and the chosen one scores 0.30, the inspector earns 0.15. A complete failure shared by all 16 choices earns zero.

For each question, average the six changes in regret from replacing a fixed-opponent inspector with a self-play inspector. The primary result is the mean of those 480 differences on the shuffled test lists. Keep integer units until the final division. Give every crossing equal weight, including ties where the policies chose the same opening.

Resample four drawings within each pair of missing teeth 20,000 times, keeping every opponent and challenge on a drawing together. Use the [registered ranks and seed](../configs/cross-inspection.json). A win requires both a positive mean and a strictly positive lower endpoint. The three same-family comparisons, other list orders and individual crossings are descriptive.

Two references help interpret a small effect. The **uniform** inspector tests a random opening, averaged exactly over all 16. The **best response** knows the finished gear and all outcomes and chooses the most revealing opening. A designer that always picks the best cut at every opening leaves no room for either inspector to earn anything.

## What was known in advance

We saw the earlier [reversal results](marker-order.md) and the physical choices for Original and Mixed, including how often these changed with marker order. The coarse trials were running when we specified the comparison. We had yet to score these wheels or collect Separate's choices. This is a follow-up on a shared test set. The 2,880 crossings reuse the same 480 drawings and the estimates concern this simulated task at 20 fs. They cannot establish transfer to other geometries or finer dynamics.

## Reproduce the comparison

Use the source tree with its [normal Python dependencies](../AGENTS.md#checks). The [scorer](../src/atompile/cross_inspection.py) checks the two sets of digit logits, the physical choices and every motion record. It uses [Shuffled Cuts](shuffled-cuts.md) for the original two families and all launch grades. [Separate Cuts](separate-cuts.md) supplies the third family. Only the three presentations shared by all families enter the comparison.

Set `PICKS` and `GEARS` to the SHA-256 digests of `reports/separate-choices.json` and `reports/shuffled-gears.json`. Run `record` in a checkout without the output report, then `verify`. With the archived report in place, run only `verify`.

```sh
export PYTHONPATH=src
python scripts/workshop/cross_inspection.py verify --picks "$PICKS" --gears "$GEARS"
```

In the report, `views.shuffled.crossed.rows` lists each inspector family first and its opponent second. `paired` holds one vector per crossing, in the order in `primary.crossed`. Entry `i` is the signed change on drawing `i` in units of 1/8,000,000. Ties count even if both policies select different but equally revealing openings.

For each presentation, read `matrix` by **designer** first and **inspector** second. There are 13 designers and 11 inspectors. Nine in each role are trained, two use the frozen model under ordinary or isolated attention, and two designer controls use the local rule or fill both holes with zero. The uniform reference here averages openings against **one chosen wheel**. The uniform regret column in [the original score](marker-order.md) averages candidate wheels at one chosen opening. They answer different questions.

The `impossible` count comes from pass masks. An opening is impossible if all 16 choices miss all eight starts at that opening. A successful start with zero credited work is still a pass. `optimal_positive` counts only cases where the inspector finds the largest possible regret for the submitted design and this regret exceeds zero.

## Try either role

[Export the evaluation prompts](../examples/benchmark/README.md#try-cross-inspection) and submit one challenge or one design per question. You can validate the 480 answers before using any outcomes. The inspector submits a single physical opening for each drawing. That choice faces three separately trained designers. The registered comparison above excludes each inspector’s own family. A new player has no such pairing, so all three opponents count.

## What carried over to a new opponent?

On the six [registered pairings](../reports/cross-inspection.json), self-play inspectors earned **0.001061 less regret** per match than inspectors trained against a fixed designer. The interval across drawings ran from −0.002534 to +0.000396. Only the Mixed inspector facing the Original designer had a positive difference. The data leave little evidence for an advantage from changing the designer during training.

| Challenge on the shuffled drawings | Mean repair opportunity exposed |
| --- | ---: |
| Average across openings | 0.129861 |
| Supervised inspector | 0.136115 |
| Trained against a fixed designer | 0.138184 |
| Trained against a changing designer | 0.137123 |
| Best opening with the design and outcomes known | 0.274233 |

The two trained inspector variants picked the same opening in 2,564 of 2,880 matches. Averaging all six pairings for each drawing, the self-play inspector earned more on 67, the same on 337 and less on 76. No opening ruled out every design across all eight starts. This test measures how well an inspector can find a **repairable** weakness. The fixed and changing inspectors both found larger opportunities than an opening drawn uniformly on average. Both missed much of what an inspector could find with the submitted design and simulator results in hand.

Run `python examples/benchmark/cross_inspection.py verify` with `PYTHONPATH=src` to reconstruct all 27 self-play matchups in the three shared presentations from the raw masks and energy records. You can [score a submission](../examples/benchmark/README.md#try-cross-inspection) without installing the training environment.
