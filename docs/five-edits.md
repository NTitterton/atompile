# What if we put one tooth back?

The eight-move designer changed the tips at six of sixteen sites. [Trying all 64 subsets](restore-symmetry.md#which-changes-can-we-undo) uncovered a tempting trade. Restoring site 4 to its usual cut gained eight starts and lost six in the screening calculation. That brought coverage from 80 to 82. It also raised mean credit. No simpler version kept all of the parent’s passes while preserving its credit.

Does that two-start lead survive direct contact between the atoms? We chose the five-edit wheel **after looking at the subset results**. This is an engineering follow-up. The original [Eight Moves scores](eight-moves.md) and the five [Third Grid entries](third-grid.md) stay fixed.

## Three drawings, one change

| Wheel | Follower sites with a different tip | Use |
| --- | --- | --- |
| `1010000000010101` | 0, 2, 11, 13, 15 | Only new candidate |
| `1010100000010101` | 0, 2, 4, 11, 13, 15 | Primary comparison, the self-play finalist |
| `0000000000000000` | None | Secondary comparison, Uniform |

Every pair weighs 115,570.736 Da. Site numbers start at zero. Keep the original orientation, driver and mount. The [protocol](../configs/five-edits.json) permits one new wheel and no second choice.

## What would count as a win?

Use 128 starts, both drive modes and five brake loads from 650 to 1,200 pN nm. A start has to pass all five loads at a given step. Follow the [same rule as Third Grid](third-grid.md#what-counts-as-an-improvement) for each comparison.

1. Improve the count at both 5 and 1.25 fs and on their intersection. On starts where both wheels passed every one of these ten trials, increase the fraction of charged input converted to uniform work at each step.
2. Improve the count at 1 fs and the number of starts that pass all fifteen trials.
3. On starts passing all fifteen trials for both wheels, increase the same work fraction at each of the three step sizes. Require shared successes in both work comparisons.

Also report every gained and lost start. An overall improvement can be a poor replacement if one of the losses matters for an installation. Track which gains and losses in the screen carry through to ten direct tests and which survive all fifteen.

Recheck the earlier controls against their measured trajectories. Integrate the 1,920 new launches twice in opposite orders, keeping every failure and requiring identical records. These use atom contacts between rigid bodies. The three integration steps test sensitivity to timing. They cannot establish how a flexible gear will behave.
