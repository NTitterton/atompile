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

## Reproduce the comparison

Build [the contact kernels](../AGENTS.md#checks) and use an isolated work directory on a Linux host. The [selection check](../src/atompile/five_edits.py) rebuilds the subset trade from the original results. The [runner](../src/nanollm/workshop/five_edits.py) checks all three geometries and the engine before integrating the new wheel. Its control reproduced a 5 fs start under speed control and a 1.25 fs start under torque on Uniform.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tool=scripts/workshop/five_edits.py
python "$tool" control
python "$tool" review
plan=$(sha256sum reports/five-edits-plan.json | cut -d' ' -f1)
```

Use `plan` before `review` for a fresh plan. With `TRIALS` set to a fresh work directory, run the two orders below. Both use the same hardware. Each start has its own immutable record for each step and load.

```sh
for phase in measure repeat
do
    python "$tool" "$phase" --root "$TRIALS" --workers 10 --plan "$plan" || exit 1
done
```

Grading needs the [Third Grid archive](third-grid.md). For a new result, use `record` once and then `verify` with `--root "$TRIALS"` and both digests. Use `check` alone with the published files to recount the launches without integrating them again.

```sh
third=$(sha256sum reports/third-grid.json | cut -d' ' -f1)
python "$tool" check --plan "$plan" --third "$third"
```

## Fixed inputs

The two builds of the [plan](../reports/five-edits-plan.json) had SHA-256 `43bc80d8e265de7a30531de3a7971c2403f5a0c73475aed7dea90ef8b3b2e38a`. A separate calculation checked the 1,920 launch keys, verified the single change at site 4 and recovered the eight gains and six losses in the earlier screen. Of 3,840 control launches, 2,981 were available when we filed the plan. Third Grid supplies the other 859.

The [flexible test](loaded-edit.md) keeps the same three gears and lets the teeth bend under positive and negative loads at 32 fixed angles. We will report the held positions and the moving starts separately.
