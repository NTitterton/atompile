# See the load on the shafts

Which launch put the most force on the supports? Can the same pair start from rest more gently if we turn the follower a fraction of a degree before switching on the motor?

The [alignment study](angle-tolerance.md) compares two pairs on fixed shafts. The lighter one uses a six-carbon repair to Cut 34. Ring 94 has a regular interior. Both use the same outer teeth, mounting, steady motor and brake. Each has 16 starting positions and can run in either direction. There are seven initial alignments per start. The full comparison has **448 launches** at each of two integration steps.

[Download all 448 launches](https://github.com/NTitterton/atompile/releases/download/gallery-20261231/gallery.zip) in the offline gallery. Open `alignment.html` and try [three starts](../site/README.md#try-half-a-degree) near a limit.

## Compare the drawing with the simulation

[The sampling plan](../configs/gallery-alignment.json) covers every fine-step launch, including failures. It keeps the original time, both signed angles and the magnitude of the reaction on the support. This is the force needed to maintain the prescribed shaft positions in a rigid model. It is distinct from output torque and from [rim deflection under a static load](service-loads.md).

The gallery uses one reference orientation for all drawings. Position `j` starts the small wheel at tooth `j mod 8`. Its rotation relative to the reference pose is the recorded angle plus 45° times that tooth number. The follower starts at register `(5 − j) mod 16`. Its trace already includes its absolute orientation. Subtract the reference orientation, 180° plus 5½ tooth pitches. One follower pitch is 22.5°. A positive angle is counterclockwise viewed from the positive shaft axis.

The [sampling program](../scripts/workshop/gallery_alignment.py) checks both wheels against their atoms, bonds and masses in the existing gallery. It rotates the reference coordinates and compares them to an independent placement of the simulation meshes, to within 10⁻¹¹ Å. It then repeats each fine trajectory and checks the SHA-256 digest of **every integration step together** against both earlier passes. The movie retains one step in 2,800, every 3.5 ps. It includes each interval’s peak support force and final sample even if they fall between these instants. Playback can skip samples. The largest recorded force in each interval remains available directly. Short fluctuations between samples can be invisible.

## Three starts to inspect

[Open Half a degree](../site/alignment.html) from a local copy of the current source. The [walkthrough](../site/README.md#try-half-a-degree) explains the controls. The [receipt](../reports/gallery-alignment.json) covers 259,838 samples from the [448 launches](../site/launches.js). Repeating the finer simulation on the same Spark reproduced all 722,534,400 integration steps by trajectory digest. The force threshold is inclusive at 8 nN. The speed in the second half of each interval must reach 90–110% of target.

| Drawing, position and setting | Observation at 1.25 fs |
| --- | --- |
| Move 42, 4 forward, Middle −0.5° | The support force peaks at 7.975 nN. The teeth get too close and the speed in the second half reaches 88.69% of target. |
| Move 42, 6 reverse, Nominal −0.5° | Both calculations pass the first interval. In the second the speed falls just short at 89.84% of target on the finer run. |
| Ring 94, 10 reverse, Nominal +0.5° | The reaction peaks at 8.001 nN. Two decimals would conceal this failure. |

The chart connects selected samples. **Go to peak** selects the true highest point from the finer record. The corresponding pose may occur between regular samples. The separate **Get this launch** export saves signed angles relative to the gallery drawing in radians, time in ps and force in nN. It also carries both trace digests and every interval grade. Download the pair’s XYZ from the [main gallery](../site/index.html) for the reference pose.

In the current gallery, **Hold the first peak** opens the [static comparison](gallery-deflection.md). This link is available for Middle with no error and for Unloaded. It selects the largest support reaction in the **first** interval, even if a later one is larger. Use **Replay** to return to that sample.

## Reproduce the samples

Use the [CAD and native build](../AGENTS.md#checks). Start with the placement controls. They use the earlier neutral angles and check the initial placement of all the atoms in both directions at all 16 positions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
gallery=scripts/workshop/gallery_alignment.py
python "$gallery" controls
```

Verify the revision and the [angle comparison](angle-tolerance.md#reproduce-the-comparison). Supply a new directory as `RUNS`. A capture can resume if interrupted.

```sh
pin=$(python -c 'from pathlib import Path; from atompile.fetch import digest; print(digest(Path("reports/angle-tolerance.json")))')
python "$gallery" capture --report "$pin" --root "$RUNS" --workers 4
python "$gallery" verify --report "$pin" --root "$RUNS"
python "$gallery" check --report "$pin"
```

Use `record` before `verify` to create the outputs in a checkout that lacks them. Only `capture` runs the integration. The `verify` command compares its sampled results with the published file. The final command uses the published frames and window records to reconstruct the grades, sample times, peak forces and endpoint orientations. It cannot verify intermediate trajectory samples on its own. The complete trajectory digest requires the simulation.
