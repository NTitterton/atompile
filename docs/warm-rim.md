# Can the rim tell which way you pushed?

The [reinforced gear](reinforce.md) passed the static compliance requirement. Each push turned its rim by about 0.040°. Could you tell from the motion alone which way the load was applied if the atoms were already moving?

Compare three H16 followers. The hub and rim are the same on the starting drawings. Their interior carbon and hydrogen differ. The [earlier static test](compliance.md) shows what a slow load does. Now apply a **step in torque** and measure what happens over 1.5 ps.

## How big is the signal?

Approximate the entire structure as a single torsional spring. For each shape average the four static excursions in the requested direction, then divide 1,000 pN nm by this angle in radians to estimate stiffness $\kappa$. In a classical equilibrium model with energy $\kappa\theta^2/2$, the angular standard deviation is $\sqrt{k_\mathrm{B}T/\kappa}$. For a cold, undamped spring with only the rim inertia $I$, a step load gives the static angle times $1-\cos(t\sqrt{\kappa/I})$.

| Follower | Moving pair (Da) | Mean static response (mdeg) | Ideal scatter at 300 K (mdeg) | Ideal period (ps) | Ideal cold reading (mdeg) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Uncut interior](compliance.md) | 136,335.168 | 18.82 | 66.82 | 3.11 | 34.83 |
| [Earlier lightweight](lighter-gears.md) | 115,154.128 | 37.54 | 94.39 | 4.39 | 48.31 |
| [Five chains restored](five-chains.md) | 113,836.780 | 39.65 | 97.00 | 4.52 | 49.13 |

Static movement and mass come from previous measurements. The last three columns are **estimates from the spring model**. The reading is a mean over the last 0.4 ps of a 1.5 ps step. The spring has no other moving coordinates. The equilibrium width describes the angle at one time. A displacement between two nearby times depends on how much the motion is correlated.

For the reinforced gear the energy stored in the spring at the static deflection is only 0.084 $k_\mathrm{B}T$ at 300 K. Both the increased response and the increased scatter matter. The [control values](../reports/warm-rim-plan.json) use the project’s [mass and energy conversions](../src/nanollm/gears/dynamics.py) and [physical constants](https://physics.nist.gov/cuu/pdf/wallet_2022.pdf).

## What would count as a correct reading?

We fixed the [rules](../configs/warm-rim.json) using the published static results. Each follower gets eight independent preparations. After heating, save the coordinates and velocities. From **exactly the same start** run three separate trials at +1,000, −1,000 and zero pN nm. Turn the heat bath off during all three.

- Average the 40 sampled angles at 1.11, 1.12, …, 1.50 ps. Subtract the angle immediately before applying the load.
- Score the sign of each loaded displacement. A tie or an interrupted trial earns no credit. Give the number correct out of 16 per gear and the number of starts where **both** signs are correct out of eight.
- For diagnosis, compare each loaded branch with its zero-load twin. Also report half the difference between positive and negative readings. This isolates a load response that can be hard to see in one trial. A real observer of a single trajectory would have no access to those twins.
- Run each gear once starting from rest. Halve the timestep for the cold control and the first thermal seed on each gear. These checks stay out of the primary count.

The unit of replication is one preparation. A positive and negative pair moving in the same direction yields one correct answer, as does always guessing the same direction. The second count distinguishes a start where the two signs can be told apart.

## What moves?

The 1,866 sites at drawing radii up to 10 Å stay fixed. The 3,106 sites from 40 Å outward rotate together about the local z axis. Their combined inertia is 4,659.943 eV ps². All remaining atoms move in three dimensions. The reference has 6,302 free sites, the earlier light gear 4,326 and the reinforced design 4,198. S8 contributes to the reported pair mass. Only H16 is present in the simulation.

Use the relaxed zero-load pose from each original static run. Positive motion is counterclockwise looking down from +z. The [integrator](../src/nanollm/workshop/warm_rim.py) uses a single rim angular velocity and sums the axial moment of the internal forces on its sites. It counts rim kinetic energy once. The force engine uses [AIREBO](https://docs.lammps.org/latest/pair_airebo.html) with nonperiodic boundaries and the same hydrocarbon potential as the static studies.

1. Draw classical Maxwell velocities for the free Cartesian coordinates and rim rotation. Use the PCG64 seed pair in the inventory, with the gear index as its second value. Apply a 300 K Langevin bath at 5/ps for 1.5 ps. Each [BAOAB step](https://arxiv.org/pdf/1203.5428) comprises half a force update, half a drift, the thermostat, the remaining drift and the remaining force update. Sum the kinetic energy changes at the thermostat.
2. Restart a fresh force engine for each torque. Use velocity Verlet with a 0.25 fs step. Record the total kinetic and potential energy, the angle and angular velocity, internal moment, work and maximum displacement every 10 fs. At every step track the largest absolute imbalance between the energy change and the sum of heat and torque work.
3. At 0.125 fs use the same initial velocities. For each pair of independent fine normal arrays $z_1,z_2$, the coarse bath uses $(a z_1+z_2)/\sqrt{1+a^2}$ with $a$ the decay over one fine step. This couples the random kicks. Different timesteps may still diverge through the forces.
4. Start again from the static pose in a separate process on the same Spark. Recompute the preparation and reverse the order of the three applied loads. Compare the entire sampled history and every saved final state byte for byte. Keep a stopped trajectory and its last complete samples. An infrastructure or file error halts the run.

The static band of 20–40 millidegrees does not grade a transient. The 1.5 ps heating period is shorter than even the ideal rim periods. A 300 K bath setting alone cannot establish equilibration. There is no solvent, quantum treatment of the vibrations, mating driver or free change of rim shape. This test cannot show how a fabricated device would perform.

## Reproduce the controls and trajectories

Use the [serial build](bevel-flex.md#reproduce-the-comparison) and set `STARTS` to the root containing the three files named in the [inventory](../reports/warm-rim-plan.json). Each contains six float64 values per site from the unloaded equilibrium. The [preparation code](../src/nanollm/workshop/warm_starts.py) verifies the static input hashes, constraints, energies, forces and a two-step finite difference of the holding torque. `confirm` checks the recorded inventory. On a different build use `prepare --inventory my-plan.json` and keep the new receipt separate.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PLAN=dc1d196b222d0490991cc05a0f20dcb9e5969944be21beafc484e064d3f1d730
python scripts/workshop/warm_rim.py confirm --starts "$STARTS"
python scripts/workshop/warm_rim.py measure --starts "$STARTS" --sha256 "$PLAN"
python scripts/workshop/warm_rim.py repeat --starts "$STARTS" --sha256 "$PLAN"
```

Pass `--root` to specify output storage and `--library` for a different library location. Run a subset with `--start 0 --end 1` on both passes. The end is exclusive. For a new inventory pass `--inventory` at each step and supply the corresponding SHA-256. A full pass schedules 33 triplets including 27 preparations and 882,000 integration steps. The second pass doubles that cost. The [runner](../src/nanollm/workshop/warm_steps.py) saves every completed branch before continuing.

### Check the readings

The [audit](../scripts/workshop/check_warm.py) reconstructs all initial velocities from the seed schedule and checks each branch against the second integration. It recomputes endpoint forces and energies with a new force engine per gear. Check the Cartesian velocity of every constrained atom against the internal coordinates. Recalculate the kinetic energy from the full array of atomic velocities, and count distant bonds and close nonbonded pairs at the endpoints. These checks cover only the saved snapshots.

```sh
python scripts/workshop/check_warm.py record --starts "$STARTS" --sha256 "$PLAN" --out runs/check
python scripts/workshop/check_warm.py verify --starts "$STARTS" --sha256 "$PLAN" --out runs/check
python scripts/workshop/check_warm.py score --sha256 "$PLAN" --out runs/check
```

The last command uses the saved traces and audit without running LAMMPS. The [portable scorer](../src/atompile/warm_rim.py) checks the time grid, energy bookkeeping, shared initial conditions, refinement pairs and denominator. For each loaded branch, compare its energy imbalance with that of the matching zero-load branch at the same sample. Flag cases where the largest absolute difference reaches the magnitude of the mean torque work during the reading window. This diagnostic keeps those readings visible even if many signs agree. A small net error alone cannot certify a trajectory.

## Could the rim tell which way it was pushed?

After heating, the late angle identified **26 of 48** signs. It separated both directions on **two of the 24 starts**, both on the uncut gear. An observer that always guesses positive gets 24 signs and no complete pairs. All three gears got both signs right when started from rest without heating.

| Follower | Correct signs | Both signs right | Median absolute drift (mdeg) | Median half difference (mdeg) | Energy flags |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncut | 10/16 | 2/8 | 71.51 | 29.86 | 16/16 |
| Earlier lightweight | 8/16 | 0/8 | 201.44 | 36.87 | 12/16 |
| Five chains restored | 8/16 | 0/8 | 165.01 | 37.58 | 13/16 |

Take the first heated run on the reinforced gear. The positive push gave **−20.51** millidegrees, the negative push **−94.85**. Looking only at those signs would suggest two negative pushes. The same rim with zero torque moved **−58.47** millidegrees. The positive push reduced its travel in the negative direction.

The unloaded drift had at least the magnitude of half the split between the two pushes on 22 of 24 starts. Subtracting the matched unloaded reading gave the correct signs on all 24 pairs. That diagnostic requires an identical, independent copy of the initial state. It gets no credit in the single-trace test. The mean preparation temperature over the final window ranged from 298.91 to 299.59 K across the three gear averages.

### How stable were the numbers?

Every run finished and repeated byte for byte on the same Spark, with 882,000 integration steps per pass. The [endpoint audit](../reports/warm-rim-audit.json) found no lost bonds or flagged close pairs at 126 saved states. Recomputed energies and forces differed by at most 1.46 × 10⁻¹¹ eV and 1.69 × 10⁻¹⁴ eV/Å. This checks the states at the ends of branches. The intermediate integration has a separate limitation.

**41 of 48 heated sign trials triggered the energy warning.** The largest sampled difference in energy imbalance from the unloaded run reached or exceeded the magnitude of the mean torque work in the reading window. Those trials remain in the score. The residuals concern energy accounting. They do not directly measure angular error.

Halving the step changed none of the 12 check signs. The change in half difference at rest was below 0.000001 millidegree on all three drawings. On the first heated seed it was +7.22 millidegrees for the uncut gear, +0.10 for the earlier light gear and +0.23 for the reinforced gear. Five of those six heated signs still triggered the warning. This check changes the preparation as well as the observation. The size of the heated response remains uncertain.

[Read every decision](../reports/warm-rim.json) · [Download the sampled histories](../reports/warm-rim-samples.jsonl.gz) · [Try a fit to the full trace](torque-reading.md)
