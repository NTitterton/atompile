# Do the same choices hold up at shorter steps?

In a [one-tooth experiment](shared-gains.md#count-all-1536-opportunities), only four of 33 apparent improvements recovered the same launch and kept the previous successes across all three field settings. A designer can appear to win because it happens to find the errors in a quick simulation.

The [Two Cuts players](brake-players.md) make a decision before any tests on 480 random drawings. We will score their exact decisions a second way. No one gets to change an answer.

## Which wheels get another run?

Use all four test drawings for every pair of missing tooth sites. For each drawing take the answers from four methods.

| Player | How it chooses |
| --- | --- |
| Supervised | Six passes learning from the 1,920 training drawings |
| Fixed opponent | Same start, then four more passes against the supervised opponent |
| Self-play | Same start and training budget as fixed opponent, with changing rivals |
| Local rule | Fit a value to each ordered triple of adjacent cuts on the training set |

The learned teams average their three policies before deciding. Use the [published prediction procedure](brake-players.md). If two or more methods choose the same cut pair, simulate that wheel once per traversal and credit the same observations to every method that chose it.

We fixed the [comparison](../configs/fine-cuts.json) before training those players and before evaluating the held-out designs. The full 20 fs screen remains the main test. This follow-up changes only how we judge the designers’ choices on the random panel. The [repeating rim](five-brake-design.md#what-would-count-as-a-better-machine) has separate design and contact tests.

## What counts as a success?

For every wheel keep the 16 openings, eight starts at each opening, five brake settings and 81.5 Å shaft spacing. Restore the full field resolution. Repeat at 5 and 1.25 fs. Check against the known repeating wheel and redo the entire measurement in reverse order, including the brakes and launches.

A start earns credit only if **all ten trials** pass. For that start take the average of the two integer [work scores](five-brake-design.md#count-starts-and-useful-work-together). A lost start contributes zero to both. Average over the same 128 starts. Separately report the score at each time step and the starts gained and lost compared with the original screen.

First compare the mean self-play score with the supervised mean on exactly these 480 questions. Count how often the winner changes within a drawing. Distinguish ties from copying the same action. Repeat the 20,000 paired resamples within tooth positions and report the range of the change in the gap as well as the gap itself. These ranges describe sensitivity to which drawings are included.

The two finer settings differ in time step. Compared with the original screen, the spacing of the field samples changes too. These are rigid-gear estimates using interpolated interactions. They can disagree with [direct atomic contacts](cut-loads.md).
