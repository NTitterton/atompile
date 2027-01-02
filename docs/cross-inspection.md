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
