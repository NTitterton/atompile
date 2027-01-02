# Does a better simulation reward teach a better designer?

The best change to the [repeating wheel](five-brake-design.md) in a fast screen fell from 91 complete starts to 74 when both finer fields had to agree. The 18th wheel moved to the front. We used that same fast screen to train [the two players](brake-players.md). Would improving the reward during training change what the model does on a new drawing?

## Run the same training game twice

Start at the supervised GPT-OSS-120B designer and inspector saved for each of the three original seeds. Select two practice questions for each possible pair of missing teeth. Draw without replacement from the 16 training questions for that pair, in source order, with a single Python generator seeded at 270102101. Then sort the 240 selected indices. Reuse all 16 possible answers on those questions. No test question enters practice.

1. **Coarse.** Keep the original 20 fs scores for those 3,840 wheels.
2. **Fine.** Measure every answer at 5 fs and 1.25 fs with the full contact field. For each start, require all five brakes on both grids. Give a passing start the mean of its two integer work credits. Give any other start zero. Retain half units. Average over eight starts per opening as in the original game. Repeat all 4,915,200 launches in reverse order.

For each set of rewards, try both self-play and a fixed supervised opponent. Each pair receives eight passes over those same 240 questions in the same order with fresh optimizers, batches of 16, and the original game objective, penalties and learning rates. Each epoch shuffles the 240 row numbers with a new Python generator keyed by seed and zero-based epoch in the [protocol](../configs/reward-steps.json). The opponent roles, prompts and parameter counts stay fixed. The comparison changes the training signal. The original supervised model has already seen the coarse data, so this tests adding finer feedback to an existing model.

## Keep the decisions blind

Draw four new questions per pair of positions with the [original eligibility checks](five-brake-design.md#choose-two-teeth) and seed 270102102. Iterate pairs in ascending lexicographic order and preserve draw order within a pair. Exclude every historical rotation used for [Eight Moves](eight-moves.md), all 121 drawings in each of its starting neighborhoods and every subsequent drawing on its published paths. Reserve the rotations of all 16 completions immediately upon accepting a question.

The four new methods supply an answer to every question. Include the original supervised ensemble, original self-play ensemble, the local triple model fitted to all 1,920 original practice questions and the constant answer `00`. Give each model the same batches. Average answer probabilities across three seeds before choosing. Record the raw scores, reverse model evaluation order and require exact agreement before releasing answers. Freeze the answers before simulating any test wheel. A shared choice uses the same recorded trajectories.

## Decision rule

**Compare self-play with fine rewards against self-play with coarse rewards** on the new 480 questions. The test score is always the joint fine credit over all 128 starts. Keep zeroes in the denominator. Take the paired mean difference. Resample the four questions within each site pair with replacement and keep all methods attached to each sampled question. Use 20,000 draws, NumPy default_rng with seed 270102103, 120 pairs in order and four indices per pair per draw. Require a positive mean difference and a positive 500th sorted value. Report the central range from rank 500 through rank 19,501, both one-based. The interval describes sensitivity to the sampled drawings at this mounting and these loads.

Separately compare fine self-play against the fine fixed opponent and all reference designers. Count wins, ties, losses, coverage, distinct decisions and the effect of changing supervision on practice rankings. The primary score measures the combination of delivered work and coverage. It cannot identify an improvement in efficiency at matched starts by itself. Finer interpolation and integration also leave uncertainty about direct contact and flexible atoms.
