# AtomPile Governor

Follow a torque-controlled pair of hydrocarbon gears from engagement through one commanded revolution of the output. The input shaft is free to speed up or slow down. A controller changes the drive torque every picosecond. The output shaft can move sideways against a spring and damper.

This study varies the direction, installation, initial speeds and seating of a **single 4:1 drive**. It includes every passing and failed launch at two integration steps. These are approximate rigid-body simulations on a 198,230-site assembly. They do not establish durability or fabrication feasibility.

{{COUNTS}}

Download the [offline viewer](https://github.com/NTitterton/atompile/raw/refs/heads/main/examples/large/governor.html) and open it locally to compare the two directions. Choose a launch and move through its readings to see the nearest atoms on both gear tracks. The [timing analysis](https://github.com/NTitterton/atompile/blob/main/docs/starting-speed.md#where-does-an-excursion-start) explains the phase limit.

## Read one launch

The `episodes` configuration has one record for each launch. The `samples` configuration contains the 4,801 successive observations per launch. Use the string `id` to join them. Every episode has its own Parquet row group at the zero-based `offset` in the original file.

```python
import pyarrow.parquet as pq

episodes = pq.ParquetFile("governor/data/episodes/train/episodes.parquet")
samples = pq.ParquetFile("governor/data/samples/train/samples.parquet")
launch = episodes.read().to_pylist()[0]
path = samples.read_row_group(launch["offset"])
assert set(path["id"].to_pylist()) == {launch["id"]}
print(launch["seating"], launch["speed"], launch["load_pn_nm"])
print(path.select(["sample", "driver_rad_ps", "next_gain", "terminal"]).slice(len(path) - 1, 1))
```

## What the controller knows

The readings at time `t` are available before the action. A launch has 4,800 transitions. Never join a terminal observation to the next launch. `terminal` indicates the end of the recording, including on a failed launch. The last observation has nulls for the command and all subsequent interval metrics.

- The current driver and follower angles are in radians. Their signed velocities are in rad/ps. Divide them by `target_driver_rad_ps` and `-ratio * target_driver_rad_ps` respectively to obtain speed fractions.
- The controller uses only the driver fraction `u`. It chooses `next_gain = clip(1.4 + 25 * (1 - u), 0, 1.5)` for the next 1 ps. Multiplying this by the signed nominal load times the ratio of 0.25 gives input torque in pN nm.
- Other state fields describe signed phase error in teeth, radial travel in Å and velocity in Å/ps, contact forces in eV/Å, contact torques in eV per radian, minimum separation in contact diameters and potential energy in eV. Load work and mount heat are **cumulative** energies in eV.
- Fields from `net_input_ev` through `excursions` include **future measurements**. Keep them out of the current observation. Most of `episodes` is also known only after running the whole simulation.

The commanded policy is deterministic. These rows can support next-state prediction, failure detection and controller imitation. They do not measure what would have happened under a different command.

## What follows an action

Each 1 ps interval contains the integration steps ending in `(t, t + 1]`. At 5 fs this is 200 steps. At 10 fs it is 100. Net input includes any negative work. Positive input charges only steps with positive work. Also included are the signed minimum and maximum phase, smallest clearance in contact diameters, and peak reaction on each shaft in nN.

`peak_phase_tick` is the first step of the interval attaining its largest absolute phase. `first_over_tick` is the first step outside ±0.30 tooth, or −1 if none. Both are one-based when present. `over_count` counts all over-limit steps, including continuations through a boundary. `excursions` counts new excursions only. An excursion can start and end between readings.

## Reconstruct the assembly

The `sites` and `bonds` tables use a local site index for each `clock`. Read the input with the clock in the episode and the common output with clock −1. The four indexed input orientations share the same design. They are repeated to preserve the exact coordinates used by the integrator. A single installation contains 198,230 sites.

| Shaft | Sites | Contact sites | CAD bonds |
| --- | ---: | ---: | ---: |
| Driver plus passive disk | 72,122 | 8,236 | 120,108 |
| Follower | 126,108 | 126,108 | 213,724 |

The passive S32 disk adds inertia. Its distance from both active rotors exceeds the interaction cutoff at every angle. Use every site for inertia and only rows marked `contact` for the intershaft force. Hydrogens have one graph neighbor. 1,730 driver carbons and four follower carbons have three graph neighbors. The rest have four. The CAD edges specify connectivity without bond orders. No internal bond potential acts within either rigid shaft.

Rotate each body about its local z axis by the corresponding `driver_rad` or `follower_rad` observation. Translate the output by `(span_angstrom + travel_angstrom, 0, axial_angstrom)` after rotating it. The input already includes its indexing rotation. The driver clock also determines the output’s initial seating through the recorded angle.

The [live controller environment](https://github.com/NTitterton/atompile/blob/main/docs/starting-speed.md#try-a-new-controller) reads initial conditions and the two geometry tables, then integrates each action from scratch. It never reads the saved sample paths.

## How to evaluate

The same nine development installations appear at every combination of two directions, two seating rules, two initial speeds and two time steps. Keep all rows with the same installation `index` together when splitting. The 72 matched pairs of resolutions amount to 144 launches and 691,200 recorded transitions. The `train` split includes all of them. Use separate machine designs for claims of generalization.

`admissible` checks completion, ratio, progress, second-half speed, reaction, clearance, phase and energy balance. `delivery` divides load work by positive motor work plus any net drop in stored energy. `including_spin` charges the initial rotational energy and any net release of nonrotational stored energy. Both count a failed launch as zero. See `failures` for all violated limits and `first_ps` for the first phase violation.

## Provenance

[Protocol](provenance/plan.json) · [Motion records](provenance/motions.json) · [Launch results](provenance/outcomes.json) · [Event summary](provenance/events.json) · [Event table](provenance/events.csv) · [Source catalog](provenance/catalog.json) · [Source files](provenance/objects.csv) · [Part license](provenance/Diamond_Machine_Parts.LICENSE)

The simulation uses gears derived from Tom Moore’s Diamond Machine Parts. The original machine parts retain their license. New simulation data are available under CC BY 4.0.

| Input | SHA-256 |
| --- | --- |
| AtomPile v1 manifest | `{{PARENT}}` |
| Recorded trajectory manifest | `{{TRACES}}` |
