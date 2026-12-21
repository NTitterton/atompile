# Can either shaft drive the same pair?

A speed reducer can jam when the load becomes the input. Previously the assembly policy passed [none of the 96 S16–S8 cases](synthesis.md#complete-cycles-on-reserved-requests). This experiment keeps the atoms fixed while exchanging which shaft has a speed controller. It uses two independent starts, with the load on the other shaft each time. It does not switch the motor in the middle of a run.

## Start with a real prediction

The [edited S8–S16 assembly](../examples/assembly/adjusted.xyz) uses small-gear code `053` and large-gear code `159`. The cut choices came from the [frequency-corrected decoder](synthesis.md#six-designs-for-one-request). The experiment below adds the second track and chooses the mounting by simulation. Neither the duplication nor the new mounting came from the model. The geometry uses [Tom Moore’s original gears](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3).

Place the small wheel on the left with the large wheel displaced by a signed axial offset. To exchange their jobs, translate the large axis to the origin and rotate the whole pair by π about z. The axial offset changes sign. Keep every atom, bond and angular reference. The [swap tests](../tests/test_backdrive.py) compare atomic positions, energies, forces, both torques and clearances at matched angles. Then let the new output settle into its own loaded engagement.

Run for 16 input pitches, one large-wheel revolution or two small-wheel revolutions. Hold the time per tooth fixed. A positive 900 pN nm reference on the 16-tooth output becomes −450 pN nm on the 8-tooth output, which now turns through twice the angle. Both specifications call for the same nominal work. The actual load is viscous. Final travel, actual work and input torque can differ. On the original mounting (79.75 Å spacing and +3 Å axial shift) at 60 ps per tooth the exchanged pair reaches the collision threshold after 35.84 ps.

## How the second track works

Each shaft carries two rigid gears in planes 76 Å apart. Both contribute inertia, force and torque. The track separation exceeds the interaction cutoff even at the nearest faces. There are no atoms for a common axle or bearings. Four edited wheels use **30,208 atoms**. The single-track example uses 15,104.

- **Aligned** repeats exactly the same orientations.
- **Staggered** shifts the small wheel back by half a pitch and the large one forward by half a pitch on the second plane. This changes which teeth carry load at each instant.
- **Opposed** turns both upper wheels over by π around the line joining the two axes. This is a rigid rotation preserving handedness. On the unperturbed pair the two planes exchange under a rotation that reverses both angles. Energy and minimum separation agree after this mapping. The torques reverse. A symmetry check alone says nothing about whether either direction transmits.

The [ordinary search](../reports/backdrive-screen.json) tried 104 mounts at 50 ps per tooth and −450 pN nm on the small wheel. Thirty-eight passed the first three pitches, five passed the full 16. Only those five continued to the other three drive combinations. None of them passed the opposite rotation with the large wheel driving. One passed three of four runs. It used 82 Å spacing, −5 Å axial offset and register zero. Its four peak reactions were 6.55, 15.44, 6.02 and 4.16 nN. Rank by number of passes, then minimum and summed delivery across the passes.

A [second search](../reports/opposed-screen.json) followed this failure by trying opposed pairs on the same grid. Ten passed the three-pitch filter. None passed the long trial. Both screens are development measurements.

## Matched test design

Use [32 new installations](../configs/backdrive.json) at 55 or 65 ps per tooth and ±410 or ±520 pN nm on the small wheel. For each load and speed, draw one starting angle within each quarter of the full cycle. Independently draw spacing and axial deviations up to 0.14 and 0.65 Å and contact-width errors up to 0.8%. Move the entire shaft when imposing axial error, so the two upper and lower tracks retain their relative geometry. Test both inputs on each installation. Repeat one installation per cell at half the time step and separately from rest.

Compare the same chosen mounting with one edited pair, aligned edited pairs, staggered edited pairs, intact staggered pairs, and opposed edited pairs. The primary effect is the change from aligned to staggered with the large wheel driving. Both have identical total mass and moments of inertia. Use [the original admissibility gates and accounting for stored energy](motion.md#work-and-admissibility) at 8 nN. Credit is the delivered fraction clipped at one for passes and zero for failures. The support limit applies to the resultant reaction. Separate contacts can load an axle in bending even when the net force is small. Estimate a paired 95% interval by resampling within each signed load and speed 8,192 times.

## What survived a shaft swap?

The [480 simulations](../reports/backdrive.json) advanced **17,758,025 integration steps**. Staggering the contact tracks was the only design here that could pass on both inputs at the same installation. It did so on 10 of 32 warm starts. The four controls passed on both inputs at zero installations.

| Design | S16 drives / 32 | S8 drives / 32 | Both / 32 | Both from rest / 8 |
| --- | ---: | ---: | ---: | ---: |
| Single, edited | 0 | 10 | 0 | 0 |
| Aligned, edited | 0 | 9 | 0 | 0 |
| **Staggered, edited** | **12** | **29** | **10** | **3** |
| Staggered, intact | 0 | 7 | 0 | 0 |
| Opposed, edited | 0 | 9 | 0 | 0 |

When S16 drove, staggering added **0.276** mean credited delivery against the same aligned copies (paired interval 0.208–0.344). The gain was 37.5 percentage points in pass rate (28.1–46.9). The aligned assembly collided on every installation, so there is no like-for-like comparison of delivery on successful drives. Where the staggered pair passed it delivered a mean 73.7%.

**The direction mattered.** S16 passed 12 of 16 at negative torque and zero at positive torque. Every positive warm trial fell below the minimum separation of 0.68 times the contact length. Thirteen also exceeded the 8 nN reaction limit and four crossed the collision threshold. Starting from rest changed the outcome. Two of the four positive trials passed. Across all five designs and both inputs, halving the time step changed just one of 80 pass decisions. That change was on the aligned design with S8 driving.

With S8 driving, the staggered pair passed all 16 negative trials and 13 of 16 positive trials. On the nine shared successes against the aligned design it delivered **60.6% versus 57.3%**. Against the single pair on seven common successes, it delivered **59.1% versus 78.2%**. The two-track design doubles the number of rotor atoms. The observed reliability gain therefore has a cost in material and sometimes in delivered work.

Download [all 480 outcomes](../examples/backdrive/observations.json.gz) for a portable audit. Installation 18 from rest at 65 ps per tooth reproduced the recorded 53,625-step simulation and 82.85% delivery with `nanollm backdrive artifacts/swap/rest18 --input S16 --case 18 --mode rest`.

## Measure each track

Open [the two-track experiment](../examples/backdrive/assembly.html) from a local checkout. Pick **Forces by track** to follow one design, or **Support force** to compare the five. **Peak force** cuts through the closest contact measured in units of the contact length. Its two atom numbers index the XYZ and MOL files, starting at 1. Two atoms on different tracks can come from the same original CAD site.

On the selected mounting with S16 driving at −450 pN nm and 50 ps per pitch, the staggered pair delivered 67.39% in 800 ps. The bottom and top tracks peaked at 6.66 and 4.71 nN at 39.72 and 167.50 ps respectively. The highest **net** reaction was 6.55 nN at 39.68 ps. At that instant a hydrogen on the driver and a new cap on the follower were 1.873 Å apart. Aligned, single, intact and opposed assemblies crossed the collision threshold at 38.02, 38.00, 67.30 and 153.56 ps respectively. These are runs at a point used in design selection.

To reproduce them with the [CAD and contact kernels](../README.md#reproduce-the-machine-data), run from the checkout root.

```sh
for choice in staggered aligned single intact opposed
do
    nanollm backdrive "artifacts/swap/$choice" --input S16 --variant "$choice"
done
nanollm view artifacts/swap/assembly.html artifacts/swap/staggered \
    artifacts/swap/aligned artifacts/swap/single artifacts/swap/intact \
    artifacts/swap/opposed --labels Staggered Aligned Single Intact Opposed
nanollm backdrive artifacts/swap/other --input S8 --load 900
nanollm backdrive artifacts/swap/install-0 --input S16 --case 0
```

`--input` names the motor. `--load` is the signed torque setting on its **output**. Changing only the sign reverses rotation. To set speed, start and duration individually, omit `--case` and pass `--pitch` in ps per tooth, `--start` in small-wheel pitches and `--pitches`. Use `--mode rest` to start from zero speed or `--mode half` for steps of at most 0.01 ps. The default is a warm start with steps of at most 0.02 ps. Stored cases 0–31 fix these settings. Rest and half-step repeats exist on eight of them.

`--program` accepts a JSON file in place of `--variant`. This example specifies the staggered design. The codes here are numeric indices within each wheel’s [library](../src/nanollm/gears/retrofit.py), so 59 refers to the large-wheel cut encoded by 159 during training.

```json
{
  "program": {"small": 53, "large": 59, "span": 82, "axial": -5, "register": 0, "stagger": 0.5},
  "flipped": false
}
```

`register` selects one of 16 starting teeth on S16. Omit `stagger` for one track. On a parallel second track `trim` adjusts the large-wheel phase by up to 0.08 pitches and `upper_axial` can set another offset in Å. Set `flipped` to true for opposed tracks with no independent trim or offset.

Each export has a `pair.json` result, initial coordinates, bonds and `geometry.npz`. On two-track machines, `track_index` labels the lower (0) and upper (1) copies. Within each rotor, `source_index` is the original zero-based site or −1 for a cap. Each removed-site and cap list describes one copy. If the gears engage, `motion.npy` contains every time step including the initial state. `track_forces_nn.npy` gives the force on the follower with axes (step, track, xyz) in nN. Both use the same clock. The [exporter](../src/nanollm/gears/drive_export.py) evaluates the planes separately and checks that their energies, torques, minimum separation and vector sum reproduce the whole assembly at every sample.

```python
from pathlib import Path

import numpy as np

from nanollm.gears.drive_export import check

root = Path("artifacts/swap/staggered")
report, pair, mount = check(root)
force = np.load(root / "track_forces_nn.npy", allow_pickle=False)
motion = np.load(root / "motion.npy", allow_pickle=False)
np.testing.assert_allclose(np.linalg.norm(force.sum(axis=1), axis=1), motion[:, 9], atol=1e-8)
print(report["source"]["plane_loads"])
```

## Run the study

Start with the [reference parts](../README.md#reproduce-the-machine-data) and the two native contact kernels. The first two commands recompute the development panels and write reports. The comparison pins the original reports including floating-point measurements. Keep the tracked copies for a different host and set `--report` to separate paths for its new development results.

```sh
python scripts/backdrive_screen.py
python scripts/backdrive_screen.py --opposed
python scripts/backdrive_panel.py --workers 2
python scripts/backdrive_panel.py --verify --archive artifacts/backdrive.json.gz
python scripts/backdrive_panel.py --portable artifacts/backdrive.json.gz
```

The compressed archive retains every request, measure and failure. Its portable check recomputes gates, work balance, credited delivery, contrasts and intervals without a language model or simulator.

### Rebuild the AtomPile tables

Use the assembly part catalog under `artifacts/atompile/assemblies` and the tracked observations archive. The following commands also produce the eight development traces with the exact names used by [the table builder](../src/atompile/shaft.py).

```sh
dest=artifacts/examples/backdrive
for variant in aligned single intact opposed
do
    nanollm backdrive "$dest/$variant" --variant "$variant"
done
nanollm backdrive "$dest/reverse"
nanollm backdrive "$dest/ccw" --load 450
nanollm backdrive "$dest/forward" --input S8
nanollm backdrive "$dest/cw" --input S8 --load -900
python scripts/shaft_report.py
python scripts/shaft_report.py --verify
```

`shaft_motion` has two splits. Use `diagnostic` for all 480 matched tests and `development` for the nominal cases. Only the latter have a time series in `shaft_loads`. The 174,852 frames include the initial state of each run, the signed reaction vectors and the exact mechanical state at the terminal sample. Do not join across the splits. To obtain the atom positions at the peak of the nominal S16 run, use the checkout or point the three tables below at the corresponding configuration files in the full snapshot.

```python
import numpy as np
import pyarrow.parquet as pq
from atompile import shaft

condition = [("trial_id", "=", "reverse")]
row, = pq.read_table(shaft.ROOT / "development.parquet", filters=condition).to_pylist()
samples = pq.read_table(shaft.ROOT / "loads.parquet", filters=condition)
peak = int(np.argmax(samples["reaction_nn"].to_numpy()))
sample = samples.slice(peak, 1).to_pylist()[0]
z, xyz, bonds = shaft.reconstruct(row, shaft.catalog(shaft.PARTS), sample)
print(len(z), xyz.shape, bonds.shape, sample["time_ps"])
```

Each row stores a proper rigid transform per rotor copy. The builder checks atomic numbers, coordinates and every bond of all 488 initial geometries. It also checks the eight development traces at the peak and final samples. The second command rebuilds the original NumPy motion and force arrays in memory and compares their SHA-256 digests with the exports.

## Can self-play recover the missing direction?

The [matched test](#what-survived-a-shaft-swap) found a consistent clearance problem at positive torque with S16 driving. For a follow-up, keep the large and small tooth edits from the model and allow unequal axial offsets and a small relative phase correction. The [plan](../configs/track-balance.json) has **176,256 placements**. It fixes the original four wheels, total mass, tooth register and 76 Å separation of the small wheels. The learned policy in this experiment is a distribution over five mounting parameters. The 120B language model remains frozen.

### A faster screen

[Tabulate](../src/nanollm/gears/response.py) single contacts at eight spacings, twelve offsets and both drive orders. Cover the full angular cycle in steps of 1/32 pitch and the follower error in steps of 1/128 pitch. Shift each track to the required angle before adding energies and torques. The two planes are too far apart for cross interactions. Reversing the drive order changes the angle shifts.

The [screening integrator](../src/nanollm/gears/surrogate.c) uses bicubic Hermite interpolation of the interaction energy. Each node has two derivatives from the torques and one mixed derivative from neighboring slopes. Recover both torques from this surface and integrate 512 steps per pitch. Interpolate clearance and the force vector from neighbors. The two torques about the shaft axes determine the force component transverse to the line of centers in the gear plane. Enforce this component and adjust the other two using a local linear regression limited to one standard deviation of the transverse force.

[Tests](../tests/test_surrogate.py) compare the derivatives with energy differences, check damping against the known work for a quadratic potential, and recover direct contacts on the grid for both driving orders at unequal track heights. On the nominal negative S16 drive, the approximate model estimated 6.40 nN versus 6.55 nN directly. In the other direction the approximation predicted a collision where the direct simulation completed outside the operating limits. Use this approximation only for proposing candidates.

### Fair search and direct trials

1. At each of four seeds, compare 100 rounds of 32 duels against the identical random schedule with frozen uniform proposals. Every duel supplies each player with all four drive conditions at a shared magnitude, speed and starting tooth. Score each design by the average of mean and worst utility. Both agents start uniform. A league rival uses the current policy half the time, otherwise a random snapshot up to and including the current one.
2. In [the league](../src/nanollm/gears/balance.py), use a zero-sum payoff equal to the hyperbolic tangent of twice the utility difference. Update the proposing policy with Adam ascent on payoff times the gradient of log probability, holding the rival fixed. Include the 16% uniform component separately in the derivative of each categorical distribution. Rank distinct designs on average utility across their visits. Screen the top 48 on 16 shared operating conditions. The uniform arm has the same proposal and ranking budget.
3. Take six designs per seed and arm into [direct qualification](../src/nanollm/gears/balance_trials.py). Score the complete atomic machine at two shared settings, each with both inputs and signs. Keep the best two. Evaluate these eight contenders per arm at six fresh settings. Rank by count of installations passing all four conditions, then mean of the lowest credited delivery per installation, then mean credit, then mean utility. Lock one design per arm before testing.
4. Test the selected machines and the original staggered pair at 48 new installations. Use 380, 480 and 530 pN nm on the small output and 53 or 63 ps per pitch. Include both signs and both shaft assignments. Repeat 12 settings at half time step and separately from rest. The primary contrast is the change in warm installations passing **all four** drives between league and original. Also compare with equal-budget uniform search. Estimate paired 95% intervals by resampling whole installations within load and speed, 8,192 draws. Report the delivered fraction on the subset passing under both designs.

This is a new perturbation panel for one chosen pair. It reuses the same interaction model as the earlier experiments. It cannot measure transfer to an unseen gear family.

```sh
sh scripts/build-surrogate.sh
python scripts/track_fields.py
python scripts/track_fields.py --verify
python scripts/track_balance.py learn
python scripts/track_balance.py replay
python scripts/track_balance.py direct --workers 2
python scripts/track_balance.py verify --archive artifacts/matched-tracks.json.gz
python scripts/track_balance.py portable --archive artifacts/matched-tracks.json.gz
```

Build the original contact kernels and reference CAD first. The two learning commands run the same approximate duels and compare every stored proposal, reward and shortlist. The two direct commands use the original atomistic integrator for qualification, selection and testing. `portable` checks the direct results, selections, intervals and archive identity offline.

### Did double-track self-play recover the missing direction?

On the [48 new installations](../reports/track-balance.json), the league recovered 14 passes in the direction that the original missed every time. That allowed seven installations to drive successfully under both signs from either shaft. Equal-budget uniform search achieved the same feat in 16 installations. This small self-play agent adjusts the track positions. The language model supplied the two tooth edits used by all three designs.

| Search | Spacing | Second track shift | Large shaft drives, − and + | Small shaft drives, + and − | Total / 192 | All four / 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original stagger | 82.0 Å | 8/16 pitch | 37, 0 | 42, 48 | **127** | 0 |
| League | 82.5 Å | 9/16 pitch | 34, 14 | 35, 41 | 124 | 7 |
| Uniform | 83.0 Å | 9/16 pitch | 22, 25 | 42, 34 | 123 | **16** |

Both searches selected −5 Å on both tracks and zero trim. The primary gain in all-four passes for the league over the original was +14.58 percentage points [6.25, 22.92]. Against uniform search the difference was −18.75 points [−33.33, −4.17]. Looking only at individual starts would have ranked the original design first. Its complete loss of one direction rules it out for a reversible machine under this test.

The original step check covered 12 of 48 installations. It changed five of the 48 individual pass decisions for the uniformly selected design, one for the original and none for the league. Those 12 included **none** of the seven full league successes. Starting from rest gave two full passes for the original, three for uniform search and none for the league on this subset.

Replay the complete direct qualification, selection and test decisions from the [compressed measurements](../examples/backdrive/matched.json.gz) without the approximate search fields.

```sh
python scripts/track_balance.py portable --archive examples/backdrive/matched.json.gz
```

### Complete the step and start checks

Because the initial repeat sample missed those seven successes, keep the three designs and all errors fixed and extend both checks to every installation. Include the combination of a cold start and a finer step. Reuse earlier matched measurements. Report warmed and stationary pass counts at 20 and 10 fs. Identify installations where all four drive directions passed under **all four** combinations. This sensitivity analysis follows the main results. It cannot independently confirm them.

```sh
python scripts/track_stability.py --workers 2
python scripts/track_stability.py --verify
python scripts/track_stability.py --portable
```

The first two commands use the original host and require its completed field and direct-trial files. The last command checks the saved trials against the original archive, reconstructs the disturbances and recalculates the results.

### Sensitivity to starting velocity and step size

Each cell counts installations out of 48 where the two shafts could exchange roles and both directions worked. Each success in the final column required 16 passes on that installation. The [additional 1,440 trajectories](../examples/backdrive/stability.json.gz) bring the comparison to 2,304, including the earlier measurements. The [full results](../reports/track-stability.json) retain the installation IDs.

| Search | Warm, 20 fs | Warm, 10 fs | From rest, 20 fs | From rest, 10 fs | All four settings |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0 | 0 | 7 | 8 | 0 |
| Uniform | **16** | **15** | **14** | **14** | **10** |
| Self-play | 7 | 7 | 8 | 9 | 4 |

The same seven self-play successes survived a smaller time step on warm starts. Only four also survived starting from rest at both steps. The uniform design retained ten. Starting from rest actually helped the original design in this test. The two starts encounter different tooth contacts as the shafts accelerate. This makes it important to specify startup conditions alongside a torque rating.
