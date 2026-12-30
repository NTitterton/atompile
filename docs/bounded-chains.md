# How much freedom should the designer get?

An estimate from the existing gear already tells us where carbon might help. In [Single Chains](single-chains.md#did-an-independent-context-fix-the-choice), letting GPT-OSS change that estimate freely made the proposals worse on new moves. Can a designer trained to make **limited corrections** improve a gear of an unfamiliar shape?

This study uses three new families of interiors. All start with the same hub and teeth. Locations, openings and allowed moves vary. The model must move between two and ten carbon atoms from one part of the gear to another while preserving total mass and composition. The goal is to increase stiffness in the weakest of eight sectors. This is a screening test. It gives no direct evidence on running a motor or surviving repeated loads.

## What changes in training?

The [comparison](../configs/bounded-chains.json) reuses the 996 training drawings, 541,980 legal moves, GPT-OSS-120B checkpoint, three seeds and update schedule from Single Chains. For each possible cut or fill, read the score for A minus B before and after applying the adapter. Call its change `d`. The original guided designer adds `d` to its physical prior. The new one adds `0.25 × tanh(d / 4)` instead.

Each move adds two endpoint scores. The learned term can move the difference between two complete exchanges by at most one unit. This allows the model to reorder near ties but preserves a clear preference in the initial rule. The opposing tester can still shift its probabilities freely. Keep supervision, the uniform opponent and the learned opponent separate. Start all reinforcement runs from their corresponding supervised checkpoint.

| Decision | Training | Deployment |
| --- | --- | --- |
| Physical prior | None | Start from the rounded physical estimates |
| Unrestricted | Earlier adapters | Allow their full changes |
| Limited afterward | Same earlier adapters | Apply the limit to the saved score changes |
| Limited throughout | Train with the limit | Apply the same limit |

## What changes in the test?

* **Spiral** openings turn with distance from the hub.
* **Vault** openings shift and tilt through the thickness of the gear.
* **Fork** openings can split into branches near the outer edge.

Each family contributes 32 drawings from a fresh sequence of seeds, with 20 exchanges per drawing. Exclude both directions of every swap that was possible on the training gears, earlier test gears or two [compact transfer](trim-exchange.md) gears. Keep the mass of each candidate distinct from all those training and test mass values. Mass is conserved in one exchange, so the same physical child cannot recur across those groups.

For each drawing, mix ten moves favored by a whole-rim physical estimate with ten further moves selected by a deterministic hash. Every method sees all twenty in the same order. Recompute all responses after each edit, including the sixteen directions across the two grids. A passing move improves each stiffness on the chosen grid by 0.2% or more. Keep every failure in the comparison.

The main question uses the model trained throughout with the limit and an adapting opponent. Give each chain a separate full context. Average the three rewards for each drawing and compare against its fixed prior alone. Report every drawing, even when none of its twenty moves would work. Also test the same decisions with all loads rotated by 22.5°, and compare both ways to compute the input context. The controls separate the effect of applying a limit from the effect of training with it.

## An early stop on an unstable drawing

The [first attempt](../configs/bounded-chains.json) stopped after all 64 spiral candidates, in the first eight vaulted ones. The assembly passed connectivity and chemistry checks but the spring solver detected an unrestrained mode in a starting wheel. It could not assign a reliable physical estimate. No child load case or model nomination had run.

The [second protocol](../configs/bounded-chains-2.json) keeps the same 192 candidate wheels, seeds, order and swaps. It adds one eligibility condition. The starting wheel must admit both the whole-rim and sector calculations under the original numerical tolerances. Record every refusal, keep the first 32 eligible drawings per family and stop if there are too few. A child that fails still counts. This comparison only represents wheels with a well-defined baseline.

## Some estimates exceeded the input limit

The second attempt stopped in the group `vault.008` through `vault.015`. An endpoint estimate exceeded the old reader's limit of one billion ppm. Checking the whole-rim estimate on each starting drawing found nine vaults with at least one potential value over that limit. These are optimistic estimates with the parent displacement held fixed. A very large value may indicate a weak starting structure or an unreliable estimate. It does not establish an improvement in any sector.

The [encoding amendment](../configs/bounded-chains-3.json) keeps all candidates and the original eligibility test. It accepts larger integers while retaining the exact unbinned values for selection and the net estimate control. The prior and GPT receive the original logarithmic bins, which saturate at 999. Zero out the estimates on the separate copy passed to the force solver. As before, the solver requires only geometry. Record which selected menus would have exceeded the old input limit before reading scores.

## How to read the score

The simulator returns a gain in parts per million for each sector. Take the smallest on the selected grid. A gain of 2,000 means the weakest change is a 0.2% improvement. For a resolved move with weakest gain `g`, the reward is `g / (2,000 + |g|)`. The reward is therefore 0.5 at the target, zero for no gain and negative for a regression. A failed solve earns −1. The controls include choosing uniformly from all 20 moves and the best move available with the answers revealed.

For each wheel, subtract the prior's reward from each of the three self-play rewards. Take the mean of those differences, then average over the 96 wheels. Use exact fractions to decide whether a wheel improved, tied or regressed. Record pass rates by individual choice as well, keeping three votes per wheel for the methods trained from three seeds. A single vote from a fixed rule contributes once per wheel. Its comparison with a learned method reuses that same vote for each seed.

The [grader](../src/atompile/bounded_results.py) also separates the three families, the menus with very large endpoint estimates and the cases where no offered move could pass. A rotation changes the sectors used to evaluate an edit, while the proposal stays fixed.
