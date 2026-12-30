# Replay the motion of a drawing

In the [offline gallery](../site/README.md), each shape starts in the same reference pose. A working gear will usually settle at a slightly different angle. To replay a launch, keep that change, together with the actual time of every displayed sample. Imposing the desired gear ratio would hide the slips we want to inspect.

## Fix the examples before looking at performance

Use the [sampling plan](../configs/gallery-motion.json) for the twelve [Service Motion](service-motion.md) pairs and the six [crossed tooth patterns](crossed-gears.md). These are the eighteen gallery drawings that share a complete load and motion protocol. The other three are starting shapes for the [exchange study](bounded-chains.md).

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
