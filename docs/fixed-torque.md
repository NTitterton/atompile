# Can the selected gears run on a steady torque?

The [self-play mounting](permanent.md#which-machine-worked-on-new-installations) had a higher pass rate and delivered a larger fraction of the energy it received than the best original machine. Its input shaft followed a prescribed trajectory. That constraint can supply large torque spikes when teeth engage. If the motor has a fixed torque, both shafts can slow down or stall.

The [plan](../configs/fixed-torque.json) tests these three designs selected before any Fixed Gears test. We set up this comparison after reading the prescribed-speed results. Each design has an intact S8 driver and an H16 follower with cut 059.

| Mounting | Shaft separation, Å | Axial offset, Å | Register |
| --- | ---: | ---: | ---: |
| Self-play winner | 81.5 | −5.75 | 5 |
| Original winner | 82.1 | −2 | 0 |
| Fixed rule | 81.6 | −4 | 0 |

## Hold the torque and let the shafts move

Use the [steady motor](torque.md) with the same fixed axes, masses, inertia, interactions, contact diameter errors and assembly errors as before. If the signed nominal output load is $L$, apply $L/2$ to the input throughout. The speed target determines the brake coefficient. It also sets the initial shaft velocities in moving starts. In stationary starts, seat the gears without load and switch on the torque. Repeat both starts in both directions.

Each run lasts the **nominal time** for one output revolution. The output may advance more or less. The motor can do negative work when a tooth pushes the driver backward. We record net work and positive work separately. Count a launch as successful only if it meets all of the existing [torque checks](../src/nanollm/transmission/torque.py).

- Complete the run with the angle ratio within 5% of ideal. Average output speed must be within 20% of the signed target overall and within 10% in the second half.
- Limit the peak reaction to 8 nN and phase error to 0.30 tooth. Each site's distance from the other rotor must be at least 0.68 times the pair contact diameter.
- Close the energy balance within 0.5% using both shafts and the contact potential. Check that the work reaching the brake is consistent with positive input and depleted stored energy.

The main comparison is the **change in the probability of passing all four starts** for the trained versus original mounting on the same 192 installations at a maximum step of 5 fs. Count a failure to seat as a failure to turn. Resample whole installations in pairs for the middle 90% of 8,192 draws. Also compare each mounting with the fixed rule, inspect launch outcomes and report delivered work on common passes. Repeat the first 24 installations at 2.5 fs and the first 32 with three times the duration. That gives 2,976 new simulations without further search.

## What comparison is fair?

The earlier prescribed-speed test ramps the input during cold starts and adds half a pitch period. A constant motor begins at full torque from rest. The fixed torque test also requires throughput. Compare the two machines **within each test** before counting transitions between tests. Reusing the original installations helps isolate where a design fails. The new conditions do not create another independent sample of mounting errors.

A viscous brake can consume energy while a shaft oscillates in place. Report the output travel and work relative to ideal alongside pass rates. An energy fraction near one is plausible for a forward turning, rigid, nearly conservative system that has finished accelerating. This fraction leaves out electrical losses, material damping and bearing drag.

## Run or audit a panel

Start with the [training checkout and compiled gear libraries](../AGENTS.md#checks) and the original rotor data. The [runner](../scripts/workshop/fixed_torque.py) uses the locked Fixed Gears deployment and regenerates its three panels. The first command prints the launch counts and schedule hashes. Select `test`, `refine` or `endurance` to simulate a panel. Each process locks its panel, validates saved records and continues with the next installation. A resumed measurement must use the same numerical build.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/fixed_torque.py plan
python scripts/workshop/fixed_torque.py test --stop 1 --workers 2
python scripts/workshop/fixed_torque.py test --stop 1 --verify --contacts
for panel in test refine endurance
do
    python scripts/workshop/fixed_torque.py "$panel" --workers 2
    python scripts/workshop/fixed_torque.py "$panel" --verify --contacts
done
```

For every step the [measurement code](../src/nanollm/workshop/constant_motor.py) checks the two angle updates, both angular impulses and the energy dissipated in the viscous brake. It then saves a smaller sequence. This includes the initial, middle and final samples, positions at or just before each nominal quarter pitch and the steps of largest shaft speed magnitude on the driver, maximum phase error, maximum contact reaction and closest approach. A failure to seat has no samples.

The last command reconstructs the pass decision from the speed, energy, geometry and elapsed time. With `--contacts` it also evaluates the interaction directly at each retained pair of angles, comparing potential energy, force, both torques and closest reduced distance with the neighbor list implementation that moved the gears. A second host can do this from the records alone with the same source drawings. It does not need the model or the discarded intermediate samples.

## Pair the records

Read the [Fixed Gears measurements](permanent.md#use-the-machine-in-another-study) for the reference motors. Only the test split of its `evaluations` table is needed for this comparison. Set `FIXED` to its manifest digest. Run these commands after the three panels finish. They [recover the reference choices](../scripts/workshop/torque_results.py) and check each installation, physical build and deployment before comparing the pass decisions.

```sh
python scripts/workshop/torque_results.py --fixed-sha256 "$FIXED"
python scripts/workshop/torque_results.py --fixed-sha256 "$FIXED" --verify
python scripts/workshop/pack_torque.py build --fixed-sha256 "$FIXED"
python scripts/workshop/pack_torque.py audit --fixed-sha256 "$FIXED" --sha256 "$TORQUE"
python scripts/workshop/pack_torque.py audit --fixed-sha256 "$FIXED" --sha256 "$TORQUE" --verify
```

For the last two commands use the digest printed by the build as `TORQUE`. The [archive](../cards/fixed-torque.md) contains four tables. The public replay uses the recorded measurements in `evaluations` to reconstruct the other three tables, including all retained samples. A machine with no recorded motion still has a trial row. Treat the first 24 finer-step and 32 longer installations as repeated measurements. For a paired comparison of the 192 main installations, use only IDs beginning with `test.`.

Within a run we measure the output travel relative to target, the work at the load relative to ideal, and the fraction of available energy reaching the load. Only the second quantity enters work credit. Invalid runs get zero credit and values above one are capped. The [comparison](../src/nanollm/workshop/constant_results.py) sums input and output energy on shared successful starts before dividing. It reports the number of starts retained and the number of bootstrap draws with any shared passes. A result based on very few common successes describes only that subset.

## Replay a launch as atoms

The motion tables store shaft coordinates and velocities. A rigid rotor needs only its drawing, its center and a signed angle and angular speed at each sample. [The ASE reader](../src/atompile/fixed_motion.py) uses these measurements directly. A reaction on the whole shaft does not specify the forces on individual sites.

Here is the first installation, with the self-play mounting starting in reverse from rest. This example uses the [installed reader](data.md#install-just-the-reader), the Hub client and ASE 3.30.0. It needs the edition `fixed-torque` in `atompile find`. It writes both endpoints and a separate zero-based bond list in the current directory.

```python
from pathlib import Path
import numpy as np
from ase.io import write
from atompile import tables
from atompile.ase import iter_fixed_torque
from atompile.snapshot import Snapshot
from nanollm.rival.drawings import Drawings

def dataset(edition, names, split):
    info = tables.obtain(edition, tables=[(name, split) for name in names], limit_mb=64)
    return Snapshot(Path("artifacts/tables") / edition, sha256=info["manifest"])

hardware = dataset("fixed-gears", ["rotors", "sites", "bonds"], "train")
motion = dataset("fixed-torque", ["panels", "measurements", "motion"], "test")
library = Drawings.open(hardware)
run = iter_fixed_torque(motion, library, "test.0000", design="trained", case="cold_reverse")
start, bonds = next(run)
last = start
for last, _ in run:
    pass

print(len(start), len(bonds), last.info["time_ps"], last.get_kinetic_energy())
write("reverse.extxyz", [start, last])
np.save("bonds.npy", bonds, allow_pickle=False)
```

The example has 15,792 atoms and 23,880 bonds. The last saved time is 636.305 ps and the final kinetic energy is 0.77303 eV. For another start use `warm_forward`, `warm_reverse` or `cold_forward`. Select `original` or `rule` to compare mountings. Check the terminal status before treating a trajectory as a complete run. An unseated start has no geometry to export.

The two axes run along positive z through the origin and through the recorded follower center. The starting tooth rotates the driver and shifts the follower register oppositely. Each velocity is the cross product of the signed shaft angular velocity with the displacement from its axis. Multiply `atoms.get_velocities()` by `1000 * ase.units.fs` to convert from [ASE units](https://docs.ase-lib.org/ase/units.html) to Å/ps. Use `atoms.arrays["component"]` and `atoms.arrays["site"]` together as the site ID. The samples are irregular. Their time differences can be long compared with a contact, so differencing positions will miss speed changes.

### Check a full stream

For bulk use, `atompile.fixed_motion.launches(motion)` yields `panel, measurement, samples` for each start. It keeps failures to seat with an empty sample list. Pass all three values after `library` to `atompile.fixed_motion.frames`. This reads each source table once. Keep the iteration going to check for missing starts and unused samples at the end.

In a checkout with ASE, run the [kinematic check](../scripts/workshop/atomic_motion.py) on the same partial tables, using the two manifest hashes as `FIXED` and `TORQUE`. It sums angular momentum separately about each installed axis and divides by the corresponding inertia to recover each signed rotation rate. It also compares the kinetic energy of all sites with the two rotational energies. The atomic mass conversion in the integrator gives a relative difference of about 9.18 × 10⁻⁹ from ASE's default conversion. The check accounts for that factor explicitly.

```sh
python scripts/workshop/atomic_motion.py --fixed artifacts/tables/fixed-gears \
  --motor artifacts/tables/fixed-torque --fixed-sha256 "$FIXED" --sha256 "$TORQUE" \
  --verify --extxyz
```

The `--extxyz` flag additionally writes and reads the endpoints of each seated trajectory in memory. Omit it to check only the in-memory dynamics, topology and counts.
