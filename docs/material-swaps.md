# Can the same atoms make a stiffer gear?

The [best three site-by-site drawings](body-topology.md#did-updating-the-map-help) kept about 69% to 73% of their starting stiffness after cutting the moving mass by 10%. They can no longer grow material where an earlier cut removed too much. Here we allow the search to **put material back if it removes exactly as much somewhere else**. Keep the total number of carbons, hydrogens and carbon bonds fixed at every step.

The [spring bound](body-limit.md) leaves room above the 80% target at this mass. To see whether we can use that room, compare a random order of moves with an order based on a local estimate of each move’s effect. Use the same number of full spring calculations. Give both methods the same starting gear at each seed and send the resulting designs to the same atomistic test.

## What can move?

The stock is the original tooth-edited H16. The [rules](../configs/material-swaps.json) protect the rim, teeth and hub, including all hydrogen caps on the retained material outside the editing region. A move trades **two paths of equal length** in the original graph.

- Choose 2 to 10 connected carbon sites that still exist. The only bonds among these sites run along a single chain, with no shortcuts. Each site must have exactly one carbon neighbor in the material that will remain. No other carbon may fall below two carbon neighbors.
- Pick a chain of previously removed sites with the same requirements on length, internal connections and neighbors in the remaining material. Adding it must leave no missing carbon facing two caps. The two chains cannot touch by a bond.
- Exchange the two sets of sites, restore the original hydrogens where appropriate, rebuild all caps, then check connectivity, clearance and lateral balance. Require that the move works in reverse. No algorithm attempts to carry atoms one by one along a physical route. These are design changes.

A chain of $n$ carbons has $n-1$ internal bonds and $n$ connections to retained carbon. Removing the chain eliminates $2n-1$ carbon bonds. The hydrogen count drops by $4n - 2(2n - 1)=2$ after capping the new surface. The added chain exactly replaces both totals. The new rotor can have a different moment of inertia.

The [path generator](../src/nanollm/workshop/patches.py) finds 437 possible trades on the first starting gear, 389 on the second and 358 on the third. This counts proposals before checking the resulting designs. The set changes as the rotor evolves.

## Which moves go first?

**Random** puts all proposals in a pseudorandom order. **Local** estimates what would happen if the remaining carbons kept their original response to a small twist. For each chain that could leave, subtract the contributions of every spring that would be lost, counted once. For a chain that could return, calculate the energy of the new springs after allowing only the restored sites to move. Subtract the loss from that gain and try the largest difference first. Break ties with the same random order.

This is deliberately optimistic. A spring that requires sites from both chains might not exist after the exchange. And relaxing the rest of the network can lower the energy further. The estimate proposes an order. Both methods use a [full spring calculation](body-response.md#what-the-score-means) to decide which edits to retain. We record both sets of estimates to check how well they predicted the changes.

### Budget and selection

1. Start at the updated result from the [earlier selection](../reports/body-topology.json) at each of seeds 240317, 240318 and 240319.
2. For 24 rounds, consider moves in the specified order from the current drawing. Skip repeats and reject invalid drawings. Test up to eight new legal designs by solving the whole carbon network. Count failed solves against this allowance. If the list runs out, leave unused tests in that round.
3. Keep the stiffest option including the current drawing. Prefer the current drawing on a tie, then the first attempt. Never test a drawing twice within a search. Both methods perform the local estimates for each new parent. Count those parent solves and the small local fits separately.
4. Publish all six final choices before measuring new atomistic results. Repeat the [original twist test](body-topology.md#did-updating-the-map-help) on each distinct new shape. Use the torque slope at ±0.1° for the decision. Also report the ±0.2° slope and compare the energy estimates. Keep earlier results if an identical drawing wins again.

Compare each outcome with the exact starting gear and with the other method at the same seed. The goal is still 80% of the **original reference** stiffness. Three seeds on one rotor remain a practice problem. A positive result would not establish that a machine can run under load or that a model learned to make these edits.

### What we tried before the comparison

We had seen all the earlier shapes and static twists. We tested replacing whole patches chosen by distance. Only 6 of 1,152 proposals both satisfied the drawing checks and stayed under the mass limit. That motivated the reversible chains. We counted available moves, checked representative inverse moves and sampled spring scores, including high-ranked proposals. Tests also replayed the first round of each method on seed 240318. These pilots informed the design. They used no new atomistic measurements.

## Reproduce the search

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/workshop/swap_body.py --check
python scripts/workshop/swap_body.py --verify
```

Once recorded, `--check` rebuilds all choices, recomputes parent and final responses, verifies the legal exchanges and checks each recorded decision against the saved trial scores. `--verify` also recomputes every trial score. To make a fresh log use `--record --decisions choices.json --history attempts.json.gz`.

## Did either ordering reach 80% in the spring model?

**One of six did.** With random ordering at seed 240317 we restored 68 carbon sites and removed 68 others. Its spring score rose from 384.816 to 391.829 Å². That is 80.11% of the original reference at 90% of the original mass. We can now put the best attainable spring score for this budget between [80.10% and 88.26%](body-limit.md). The lower end rounds down and the upper end rounds up. Reaching the same target with the atomistic force field is a separate question.

Each line shows one starting body and the two [drawings chosen for measurement](../reports/swap-choices.json). We count sites restored in the final design relative to the starting one. An equal number of sites disappeared elsewhere.

| Seed | Pair, Da | Start | Random | Local | Moves accepted, random / local | Sites restored, random / local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 240317 | 122,698.396 | 78.68% | 80.11% | 79.87% | 13 / 7 | 68 / 42 |
| 240318 | 122,668.411 | 79.09% | 79.70% | 79.71% | 9 / 5 | 40 / 40 |
| 240319 | 122,662.363 | 78.52% | 79.82% | 79.89% | 19 / 13 | 78 / 78 |

The local order won by small amounts on two seeds. The random order had the larger win on the other one. Each used all 576 trial solves. The [full record](../reports/material-swaps.json.gz) also includes 42 parent solves and 2,258 chain fits for random ordering, and 27 parent solves and 1,464 chain fits for local ordering. We repeated the full search and replayed the decisions from the saved trials on the Spark. None of these results uses a new atomistic calculation.

### Check each finalist with the original twist

The [measurement script](../scripts/workshop/swap_twist.py) requires the exact selection file. It rebuilds the pairs, checks the clamps and applies the earlier refinement rules. Check a saved report with `--check`. Use `--verify` instead to repeat the force calculations with the same LAMMPS build.

```sh
python scripts/workshop/swap_twist.py --check reports/swap-twist.json
```

## Did the spring winner pass the atomistic test?

**No.** The one shape above 80% in the spring model kept **70.96%** of the reference stiffness in AIREBO. Another shape kept the most, **73.06%**, at 89.98% of the reference mass. The spring model ranked this one fifth of six. The [six finalists](https://github.com/NTitterton/atompile/commit/183430e43f1ada22289d1183824b9277ef201732) were public before the atomistic measurements.

| Seed | Ordering | Stiffness at ±0.1° | Change from start, points | Stiffness at ±0.2° |
| --- | --- | ---: | ---: | ---: |
| 240317 | Random | 70.96% | +1.15 | 70.98% |
| 240317 | Local | 71.01% | +1.20 | 71.05% |
| 240318 | Random | 72.82% | −0.05 | 72.81% |
| 240318 | Local | **73.06%** | +0.19 | **73.04%** |
| 240319 | Random | 70.42% | +1.26 | 70.47% |
| 240319 | Local | 70.33% | +1.17 | 70.33% |

Five of the six improved on their own starting drawings under the primary ±0.1° test. Choosing between the two orderings by the spring result alone would have picked the better one on only 240318. The pairwise differences were small, between 0.046 and 0.234 percentage point in absolute value. The three searches share a starting lattice and the same constraints. They give little reason to prefer one ordering generally.

### How well did the angles agree?

Across the [30 endpoints](../reports/swap-twist.json), 14 satisfied the initial criteria. All 30 passed after refinement. The largest extra motion was below 0.000265 Å. No original bond left the distance limits. There were 3 extra close C–C pairs, 28 C–H and 22–28 H–H per endpoint. Repeating all the force calculations gave the same readings on the same Spark.

The two torque measurements differed by at most 0.052 percentage point of the reference on each new shape. The torque and energy estimates differed by up to 0.76% relative within an angle pair. The [original 240318 starting shape](two-twists.md) had two relaxed states, so its apparent improvement at ±0.2° deserves particular caution. These tests describe a clamped, static twist. The teeth have yet to transmit power on a flexible pair.
