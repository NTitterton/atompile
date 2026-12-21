# Can a cheap simulation help the designer?

The [contact comparison](contact-fields.md) gives each policy a summary of the forces in 60 numbers. A force at a prescribed angle gives little indication of how the shaft will accelerate. Can we use the same space to describe a rough simulation instead, and learn from the places where that rough model gets the physics wrong?

The [plan](../configs/fast-turns.json) fixes the experiment before seeing the new Full Turns test grades. This is a **separate screening budget**. A player can consult four approximate runs for each of the 75 choices. All players use one printed initial reading. The final decision still earns credit only on the [direct atom-by-atom tests](full-turns.md). None of the approximate runs counts as additional evidence of successful operation.

## Estimate a turn from stationary poses

Use the original [AtomPile static scan](data.md) across ten gear pairs. Every mounting has 12 input angles per tooth and 49 relative phase errors from −0.36 to +0.36 tooth. Calculate the following from all eight atomic interaction channels at the grid points.

Let `q` be the input angle in teeth and `e` the tracking error in teeth. With angular tooth pitches `a` and `b` in radians, the input angle is `a q` and the output displacement from its nominal origin is `b (e − q)`. Use a periodic cubic Hermite interpolation of the energy `U`. The partial derivatives at each node are `∂U/∂q = b τout − a τin` and `∂U/∂e = −b τout`. Average the two finite difference estimates of the mixed derivative. Derive both torques from the interpolated energy. Use the transverse force implied by torque balance and interpolate the other force components and the clearance.

For the two cases with mounting offsets, blend neighboring fields linearly in axis separation and axial offset. Clamp to the grid edges, which can affect the six-tooth pinions. Keep the reference interaction diameters in the energy and force calculation. Adjust the estimated minimum clearance ratio for the requested diameter change. Neither approximation accounts fully for a sudden close contact.

Seat the gears at the lowest connected admissible energy under the initial load, then integrate the follower with viscous resistance using 512 steps per pitch. Reverse starts begin at rest. Stop at a clearance below 0.62 contact diameters or at the edge of the phase scan. The full-turn credit gate on peak phase is 0.30 tooth, inside the range of the scan.

Each mounting needs four signed loads and five possible runs per load. The nominal trial has two possible pitch periods and the other three cases always use 36 ps per tooth. The 7,590 mountings thus need 151,800 approximations for the entire study. The original 2.48 GB scan is an upfront cost. This method needs a new scan for a new pair of gears.

## What is being compared?

- **Interpolated** chooses the largest estimated mean delivery, giving failed trials zero. Ties go to the first code in menu order.
- **Fast** receives 15 numbers for each stress in the order nominal, near, far and reverse. The 60 numbers replace the static features in the [contact network](contact-fields.md). Training targets come from the direct simulations.
- **Fast with GPT-OSS** adds the same frozen prompt state used by the earlier field model. The policy still has a shared output layer applied to each candidate position.

Keep the same physical coordinates, optimizer, three seeds, supervised examples and self-play opponents as in the corresponding contact experiment. Also train the direct-reward control. Freeze the final decisions before inspecting the new test grades. No choice depends on a direct test of a proposed mounting.

The primary estimate compares **Fast with GPT-OSS after self-play** to **GPT-OSS with static contacts after self-play**. Report the paired difference in mean delivery counting failures as zero. Use the 336 reserved prompts, paired resampling within the original 24 cells and the same 8,192 draws as [Full Turns](full-turns.md#what-remains-reserved). Report all 960 prompts separately. Keep the more restrictive seven-option study separate.

Also measure the approximation on **every** available position. A false pass can cause the model to choose a design that fails. A false rejection can throw away the only viable design. Give both counts for each pair and each stress and separate the delivery error among common passes. The 288,000 test grades include repeated physical trajectories under different prompts and limits.
