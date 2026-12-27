# Can the same 4:1 gear start in either direction?

The [feedback controller](feedback.md) reads shaft speeds. The [starting study](starting-speed.md) isolates the disadvantages of starting from rest. Here a single physical layout must accept either sign of the command. The controller and gearing stay fixed. Each trial begins with zero shaft speed, zero spring displacement and zero translational speed. Seat the output for zero applied torque. Require both trials to start at the same contact, with the same manufacturing and installation errors. There is no opportunity to reclock the gears between the commands.

## Turn over the upper track

Both designs use the same 198,230 sites. The small input gears and large output gears share two parallel shafts. On the lower track the S32 output is `h` Å higher than the S8 input. On the upper track it is `h` Å lower. The input planes are 100 Å apart. A passive S32 disk sits 100 Å below the lower input. It contributes its full polar inertia. Each gear is rigid and the output shaft translates radially against the same spring and damper in every trial. Shafts, fasteners, sensors and a motor are ideal constraints and controls. These are computational designs.

- **Parallel** keeps both copies upright. Stagger the upper copy by `s` tooth pitches on the input and `−s` on the output.
- **Opposed** turns both upper gears 180° about the line of centers. This rotates every atom by `(x, y, z) → (x, −y, −z)` and preserves handedness. Next rotate by `s` pitches on the input and `−(1 + s)` on the output. The extra pitch accounts for the half-tooth offset in the nominal engagement.

Let `t` be the input angle in pitches including its start tooth, `p` the parked offset and `e` the output phase error. The lower pair sees `(t + p, e, h + dz)`. In coordinates fixed to the turned-over track, the upper pair sees `(−t − p − s, −e, h − dz)`. The two energies add. Transform the upper forces and torques back by reversing the tangential and axial forces and both torques. Check that this sum matches all-site contact at startup and at the largest contact force during each motion. Verify the interplane clearances against the full interaction range including mounting errors.

With `p = −s/2`, zero phase error and no axial error at tooth zero, these torques cancel. Away from that symmetry point the contacts can differ considerably. The symmetry alone predicts neither a stable seat nor good delivery.

## Lock the game

The [plan](../configs/bidirectional.json) uses ±1,620 pN nm at 150 ps per pitch, 100 N/m stiffness, 0.3 damping ratio, gain 1.4 for both signs and the same speed controller at 1 ps intervals. One nominal output turn takes 32 pitches, or 4.8 ns. Keep the [previous mechanical and work limits](feedback.md#lock-the-comparison) including the peak support limit of 8 nN. The load is viscous. Either sign denotes a separate cold launch. This experiment does not reverse an already moving machine.

1. For each orientation cross spans 121.25, 121.55 and 121.85 Å, heights 0, 3.5 and 6 Å, staggers 0.46, 0.50 and 0.54 and parked offsets 0, `−s/2` and +0.25. Use the nine familiar installations from the support game. Measure both signs at 10 fs. This gives 2,916 one-turn motions. Repeat the overlapping reference conditions of the starting study as a check.
2. Let `C` be load work divided by the charged energy on a mechanically acceptable run and zero on a failure. Give each pair of launches 75% weight on its lower `C` and 25% on its mean. In two separate games a designer chooses one of 81 builds while a tester chooses one of 84 triples of installations. Average the mean over all nine and the mean on the chosen triple. Use 16,384 rounds of self-play with a linear program to check the value. Take the best pure strategy and the two remaining builds with highest average play probability for each orientation.
3. Compare the six builds on one nominal and sixteen fresh installations at 5 fs. Select by half the mean and half the mean of the six lowest paired scores. Break ties by the larger mean, then the ascending tuple of orientation, span, height, stagger and parking offset. Freeze one winner per orientation and the overall winner before evaluation.
4. Use 32 new installations, eight per initial tooth 1, 3, 5 and 7. Vary span by ±0.25 Å, axial offset by ±0.9 Å and contact scale by ±1% independently and uniformly. Compare the two winners and each winner with only its upper orientation changed. Include the [prior layout](starting-speed.md) as a reference. Count identical builds once per installation. The **primary measure** is the change from the reference to the overall winner in the lower of the two credited deliveries, averaged over the 32 installations at 5 fs. A failed direction makes this value zero. Resample matched installations 8,192 times within tooth, keeping both directions together. Report the 5th and 95th percentiles. Report the optimized comparison and the two orientation changes separately.
5. Repeat every evaluation at 2.5 fs. Also run the reference and both winners on the first eight installations for 96 pitches at both time steps and recover reaction peaks independently in each third. Treat these as sensitivity checks on the same starts.

## Which layouts reach the test?

The [frozen decision](../reports/bidirectional-choice.json) follows 2,916 development runs and 204 validation runs. The 18 overlapping reference launches matched the earlier starting study exactly. Separate games advanced three parallel and three opposed layouts. At validation the best parallel design had the higher selection score.

| Validation leader | Span (Å) | Height (Å) | Stagger (teeth) | Park (teeth) | Mean paired score | Worst six mean | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parallel | 121.25 | 6 | 0.50 | +0.25 | 45.41% | 10.55% | **27.98%** |
| Opposed | 121.25 | 3.5 | 0.46 | −0.23 | 40.32% | 10.35% | 25.34% |

The parallel winner earned positive credit in both directions on **8 of 17** validation installations and forward only on the other nine. The opposed winner did so in both directions on seven, forward only on three and reverse only on seven. Keep both winners and both orientation controls for the 32-installation test. Changing the orientation alone distinguishes a benefit from turning the upper track over from the effects of choosing different positions.

## Could the same drive start in either direction?

The selected parallel layout passed **both signs on 13 of 32 new installations**, up from four with the reference. The [paired comparison](../reports/bidirectional.json) estimates a **24.43 percentage point gain** in work credited to the weaker direction, with a 90% interval of +13.82 to +35.27 points. Eleven installations gained a two-way pass, two lost one and two passed with either layout. The main change was that more gears could run in reverse. Four fewer could run forward.

| Layout at 5 fs | Forward | Reverse | Both | Weaker direction | Mean of both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 28 | 4 | 4 | 9.92% | 40.19% |
| Parallel, chosen on validation | 24 | 16 | 13 | 34.35% | 53.23% |
| Turn over its upper pair | 15 | 22 | 12 | 31.98% | 49.38% |
| Opposed finalist | 23 | 20 | 15 | 38.89% | 55.87% |
| Turn that upper pair upright | 25 | 9 | 6 | 15.33% | 43.44% |

Each row uses the same 32 installations. The last two columns average credited work after giving failures zero. On the only **two** installations where both reference and selected designs passed both ways, the weaker direction averaged 79.74% and 83.76%, respectively. That comparison alone gives little information about efficiency on successful machines.

**Orientation depended on the rest of the mounting.** Changing only the upper orientation at the parallel optimum cost 2.37 points (90% interval −18.28 to +13.52). At the opposed optimum, turning the upper pair over gained 23.56 points (+10.52 to +36.62). The opposed finalist led the selected layout by 4.54 points (−8.73 to +17.73). It had no reverse phase failures, though nine reverse launches exceeded the support limit. Thirteen reverse launches of the parallel winner missed the phase bound. The validation choice stands.

### What lasted for three turns?

For the first eight installations, the reference passed in both directions on installation 1, the parallel winner on 0 and the opposed finalist on 0 and 3. The parallel winner sustained all eight forward runs and just one reverse run. These are test installations 0 through 7 in the [table](../reports/bidirectional.csv), a small subset of the one-turn experiment. A reliable reversible reduction remains an open problem.

Repeating at 2.5 fs preserved every two-way pass and fail decision at both durations. One individual grade changed at one turn. The upright control for the opposed finalist passed the forward test at installation 18 after failing the late speed check at 5 fs. The primary estimated gain changed by less than 0.0001 percentage point. Both hosts recovered all 3,856 launches from the [archive](../reports/bidirectional-runs.json.gz), including 18 unchanged controls from the starting study.

## Reproduce

Build the native contact and dynamics libraries. Use a [v1 snapshot](../RELEASE.md) at `artifacts/snapshots/v1/atompile` or use the [41.59 MB rotor download](../RELEASE.md#download-selected-tables) and append `--snapshot artifacts/tables/atompile` to each measurement and contact check. Run each measurement step with `--workers N`. Jobs claim individual motions using file locks. Restarting after interruption rechecks saved records. Run the matching `--verify` after all workers exit. It requires every signed command and stores the complete ordered table used in the next decision.

```sh
python scripts/bidirectional.py development --workers 5
python scripts/bidirectional.py development --verify
python scripts/bidirectional.py shortlist
python scripts/bidirectional.py validation --workers 5
python scripts/bidirectional.py validation --verify
python scripts/bidirectional.py selection
python scripts/bidirectional.py test --workers 5
python scripts/bidirectional.py test --verify
python scripts/bidirectional.py duration --workers 4
python scripts/bidirectional.py duration --verify
```

To recover the selections and measurements, the [starting study](starting-speed.md) supplies 18 overlapping reference motions. Recompute the archive and CSV once both campaigns are complete.

```sh
python scripts/two_way_results.py --contacts
python scripts/two_way_results.py --verify
```

The verification command reconstructs the game and its linear program, checks the initial seat for each sign, regrades every motion from the recorded work and mechanical quantities and repeats each paired comparison. The optional `--contacts` flag also evaluates the positions of all three interval peaks in each completed long motion. It checks the force on the input and compares the eight contact quantities between the whole assembly and the isolated pairs.

## Checking a cold start

The C kernel forms the initial follower angle by adding the measured phase in radians to the mounted angle. A processor can fuse the multiplication and addition. The verifier computes both legal results from the same binary inputs, including an exact rational evaluation rounded once for the fused result. It requires an exact match to one of these two numbers, records the angle and checks that the two directions agree. All six initially stationary coordinates and velocities checked at the first sample must equal zero. The two independent contact computations use that actual sample.

The first development run stopped after saving 126 trials. With the opposed tracks at 121.85 Å, zero axial offset, stagger 0.54 and no parking offset, both signs gave an initial angle of 3.277037967990711 radians. The separate operations in Python gave 3.2770379679907116. That is one floating-point step. We restarted development from an empty directory after accounting for the two rounding paths. The kernel, integration settings, game, selection rule and acceptance limits are unchanged.

Run `python scripts/drive_handoff.py bidirectional freeze` after validation and selection to record the exact choices before further testing. Use the same [transfer procedure](tooth-index.md#resume-on-another-computer) with `bidirectional` as the study name and `scripts/two_way_results.py` as the result checker.

## Play from the paired launches

The `cold-starts` exporter joins both studies. From the **development data alone**, there are 1,746 pairs of opposite launches in the training split. The two experiments ran the same reference on the same nine installations. Their signs, credited deliveries and command hashes match. Deduplicating on `pair_id` leaves 1,737 pairs from 193 builds. The nominal installation occurs in training and both validation sets. Group by `installation` for a split with no repeated placements.

| Game | Designer actions | Tester actions | Value from the linear program |
| --- | ---: | ---: | ---: |
| Parallel upper pair | 81 | 84 | 26.03% |
| Opposed upper pair | 81 | 84 | 26.92% |
| [Index the upper follower](tooth-index.md) | 31 | 84 | 20.98% |

Each value is the expected paired training score when both sides mix optimally. It is neither a pass rate nor a prediction for a new installation. Running 16,384 rounds on just the training pairs reproduced both players’ average strategies to within 10⁻¹⁰ on the two computers.

```python
import os
from nanollm.transmission.cold import ColdGame
from nanollm.transmission.cold_env import ColdDuel  # optional rl dependencies

game = ColdGame.open("cold-starts", sha256=os.environ["COLD_SHA"], arm="parallel")
designer, tester = game.self_play()
print(game.bounds(designer, tester))
i = int(designer.argmax())
print(game.designs[i])
env = ColdDuel(game)
obs, info = env.reset(seed=13)
obs, reward, done, truncated, info = env.step({"designer": i, "tester": 5})
print(reward, info["designer"])
```

Set `arm` to `parallel`, `opposed` or `index`. The designer sees separation, height, stagger, parking and register. In the index game action zero means register one. The control at register zero is excluded from play. The tester sees all triples of the nine rows, with columns for starting tooth, radial and axial errors in Å and diameter multiplier. The `pair` field in the shared interface contains **three** installation indices here. Each draw gives equal probability to the full set and to the selected triple. Use `expected=True` for the exact matrix payoff.

The [exporter](../scripts/cold_package.py) requires both signed studies through the longer durations. The [check](../scripts/check_cold.py) reconstructs every recorded launch, all three games, the decisions, comparisons and CSV hashes. It also verifies the overlap between the two studies. The environment reads only `pairs/train` and its manifest.
