# AtomPile Rim Signals

**Public practice data, work in progress.** Can you read the sign of a step in torque from one short angle trace? How much can you reduce the static displacement by sharing a load between sectors? Use the common drawing identities to compare two experimental setups on simulated diamond gears.

After brief heating the sign of the late displacement identified the applied load on **26/48** trials. Both signs were right on 2/24 starts. Subtracting an unloaded trajectory with exactly the same starting state separated both signs on all 24 starts. That extra trajectory is unavailable in a single observation. For 41/48 heated readings the peak difference in energy imbalance with respect to the unloaded run reached the magnitude of mean work in the reading window. Interpret these as simulated diagnostic examples. The residuals and timestep controls are in [the primary report](provenance/warm-rim.json).

{{COUNTS}}

## Start with one reading

Use the [portable reader](https://github.com/NTitterton/atompile/blob/main/docs/rim-signals.md) and a trusted copy of the manifest. For the sign task select `plans/settings`, `samples/transient` and `branches/transient`. Supply a stateless predictor that accepts only `times_fs` and `angles_mdeg`. Returning −1 or +1 gives a direction, zero abstains. The [scoring code](https://github.com/NTitterton/atompile/blob/main/src/atompile/rim_traces.py) retains all 48 decisions and separately checks whether both directions worked at a given start.

Samples are spaced 10 fs apart. Use of the branch identity, load, heat history, work, forces, subsequent choices or matching zero-load curve would reveal information outside the observation. Archived samples in the same trajectory are correlated. The main event has eight preparations on each of three gears. Treat the two signs, zero, refined grid and cold checks as paired controls. All answers and the physical grouping keys are public.

## Read a state

- `rotors/geometry` gives the ideal geometry, elements, zero-based bonds and mass of each S8–H16 assembly in thousandths of a dalton. Only H16 is simulated. Match by the drawing digest across experiments.
- `starts` gives six distinct zero-load states on four drawings. The time series holds the rim together and fixes the whole hub. The static comparison fixes just the hub carbons, leaving the outer rim free. Their zero coordinates are different.
- `endpoints/transient` gives Cartesian coordinates, velocities and internal forces after completed heating and motion branches. Intermediate frames contain only scalar samples.
- `cycles/shared` holds 15 tested assignments. `loads/shared` gives the prediction, two signs, response across all eight sectors and recovery. `states/shared` contains the loaded and returned coordinates and forces. The four-sector and eight-sector optimizations chose identical shares on all three drawings. Count each such pair once for independent assignments.

Positions are in Å, forces in eV/Å, velocities in Å/ps and torques in pN nm. Site order stays fixed. The public reports contain the input and source hashes. Keep all variants of a drawing and both signs together when partitioning examples. [Thermal setup](https://github.com/NTitterton/atompile/blob/main/docs/warm-rim.md) · [Simultaneous loads](https://github.com/NTitterton/atompile/blob/main/docs/shared-load.md)

These are short classical simulations and static relaxations of isolated components. The imposed thermal preparation does not establish equilibrium. A distributed push does not establish realizable contacts or the torque delivered by a complete drive. New data © 2026 Nick Titterton under CC BY 4.0. Drawings derive from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The reference drawings are `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (SHA-256 `{{H16}}`). We changed tooth and body cuts, capped the exposed bonds with hydrogen and varied the loads on the follower. Keep the [upstream notice](provenance/Diamond_Machine_Parts.LICENSE) and [source credits](provenance/catalog.json).
