# Replay the motion of a drawing

In the [offline gallery](../site/README.md), each shape starts in the same reference pose. A working gear will usually settle at a slightly different angle. To replay a launch, keep that change, together with the actual time of every displayed sample. Imposing the desired gear ratio would hide the slips we want to inspect.

## Fix the examples before looking at performance

Use the [sampling plan](../configs/gallery-motion.json) for the twelve [Service Motion](service-motion.md) pairs and the six [crossed tooth patterns](crossed-gears.md). The [second sampling plan](#the-trimmed-gears) adds seven trimmed gears. The three remaining drawings are the starting shapes for the [exchange study](bounded-chains.md).

For every measured pair take the same two starts, forward with initial motion and forward from rest. Set the driver at tooth zero, the follower at register five, the shaft separation at 81.5 Å and the axial shift at −5.75 Å. Use the steady 535 pN nm input and viscous brake rated at 1,070 pN nm at the intended speed. The motor sets the torque. The simulated contacts determine how the two gears move. The requested duration is 672 ps.

The gallery uses the 1.25 fs simulation. Preserve the complete trace digest and every 1,050th step, including the initial sample and final step even in an early stop. A completed run has 537,600 steps and 513 displayed states, 1.3125 ps apart. The output records time in ps, driver angle in radians, follower rotation from the reference pose in radians and accumulated brake work in eV. Rigid positions at a sample come from independent rotations of the original atoms around their respective shafts. Displaying one sample does not reproduce every force spike between frames.

For every launch check the full scalar record against the original motion archive. Independently repeat the contact integration and compare the digest of all 14 columns at every step. Include a failed seating as a failure with no trajectory. A displayed launch is one example. The full score still requires the same start to pass at **both 5 and 1.25 fs**, including support and energy limits. The simulated rotors do not flex while they turn. The separate static test flexes the follower in isolation.

## Reproduce the samples

Use the [compiled kernels](../AGENTS.md#which-native-code-do-i-need), the original CAD data and the [gallery geometry](../site/README.md#rebuild-the-drawings). Use a fresh directory with free space for a capture. On a system with the original numerical environment, these commands create and independently verify the samples. Rebuilding the exact trajectory digests can be sensitive to library, compiler and hardware differences.

```sh
mkdir gallery-replay
job=scripts/workshop/gallery_motion.py
python "$job" record --capture gallery-replay/samples.json
python "$job" repeat --capture gallery-replay/samples.json
```

The [driver](../scripts/workshop/gallery_motion.py) only joins the motion scores once both complete studies and their digests are available. Neither the camera nor the sample list participates in grading.

Once the captures agree, join them to the two motion archives. Run `verify` for a checkout that includes the site. Use `publish` in its place only in a fresh build without the two output files.

```sh
python "$job" verify --capture gallery-replay/samples.json \
  --service edf65014034caa798536b23b84a943f59b6cbceae1afba664718326c6054fd57 \
  --crossed ccbdb4a3c2975caae7040cdce091356d5c2bd676e034a955167d996560bf708d
```

## How can a turning gear fail?

All 36 examples in the first group ran for 672 ps. The [receipt](../reports/gallery-motion.json) covers 18,468 samples. Both integration steps passed for 34 examples. In two cases the mean speed over the second half of the run fell outside 90–110% of the target.

| Design | Forward start | 5 fs | 1.25 fs |
| --- | --- | --- | --- |
| Free 98 | From rest | Failed | Passed |
| Ring 94 with uniform teeth | In motion | Failed | Failed |

Open either example in the [viewer](../site/README.md#read-a-launch). The playback shows the finer run. Free 98 is a useful reminder that an apparently successful launch can depend on the numerical step. The full count beside the player includes both directions, all 16 positions, both starting speeds and both drive modes. These two examples per drawing cover just one position and one direction on the torque drive.

## The trimmed gears

The [extension protocol](../configs/gallery-repairs.json) uses the same two torque starts for the [three original cuts](trim-service.md#which-cuts-passed-at-1070-pn-nm) and [all four cut-34 drawings](exchange-drive.md). The two earlier probes run regardless of their static scores. Cut 33 and move 42 at cut 34 were selected with their static results visible. No motion grade is used to select the two examples per drawing.

For the three exchanges, the [extension builder](../scripts/workshop/gallery_repairs.py) verifies exactly which carbon sites changed against the unchanged parent. It records both the IDs in the original profile 963 follower and the zero-based positions in the relevant follower. A deleted atom is located on the parent, a restored atom on the child. The S8 driver comes first in the downloaded XYZ file, so add the driver atom count when locating these positions.

```sh
job=scripts/workshop/gallery_repairs.py
python "$job" validate
python "$job" record --capture gallery-replay/repairs.json
python "$job" repeat --capture gallery-replay/repairs.json
```

The original samples and drawings keep their own fixed digests. The new drawings use those same coordinates wherever the positions and elements agree exactly.

To match the stored samples to the two full sets of measurements, run the following check. Load the [extension receipt](../reports/gallery-repairs.json) to check the drawing table and replay hashes. The original table contains 18,910 distinct sites. The extension adds 157. Each drawing indexes those sites independently.

```sh
python "$job" verify --capture gallery-replay/repairs.json \
  --trim bfdb355fec651877dda9d26c9f766501761ea4099aa1fbe7e08e8c8784643880 \
  --exchange 4c9549b8a8e903e7a47be542a91aea9645f8cf012cb34065e82affd1c1ae4120
```

The red marker shows the center of the removed carbon sites in the original gear. The blue marker shows the center of the restored ones. Each detail uses the shaft as the horizontal axis. For the vertical axis, find the two chain atoms furthest apart when looking along the shaft. Use the direction between those projections. Both views use the same scale. The detail shows only bonds within each chain.
