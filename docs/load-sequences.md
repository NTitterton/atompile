# How far does the gear drift over 24 pushes?

A gear might return within 0.01 Å after every individual cycle yet move further away from the starting position over a series of pushes. The [previous test](prepared-gears.md) always starts from the same reference. Here each released state becomes the next starting point, even after a resolved cycle that missed the target. A position change can persist, reverse or grow.

We chose the [sequence and scoring](../configs/load-sequences.json) with the original [service measurements](service-loads.md) and [repair choices](return-exchange.md#which-edits-did-the-models-choose) visible. The independent tests on the prepared and edited gears were running. We had not read their outcomes.

## Follow the same gear through every cycle

Start with the 96% irregular gear in its initial equilibrium. For a second entry, give it the extra negative 1,265 pN nm pulse on sectors 0 and 4 and use its earlier released coordinates. A third entry starts fresh after the [edit nominated by GPT-OSS](gear-recovery.md#inspect-the-proposed-repair). All three weigh 130,736.706 Da with their drivers. Compare the 96% repeated pattern, the lighter 92% irregular design and the intact control, each starting from its initial equilibrium.

* **Descending** starts with the high torque, then the middle and finally the low torque. At each setting apply the negative and positive torques on sectors 0 and 4, then 1 and 5, 2 and 6, and 3 and 7.
* **Ascending** starts again from the original reference for this entry and follows the entire list in reverse. It finishes with the push that shifted the original 96% gear.

This gives 24 steps per path at nominal torques of 875, 1,070 and 1,265 pN nm. Verify the first push and return against the corresponding independent test. Retain each path’s complete order when repeating the experiment, and run the two paths in the opposite order in a new process.

## Keep two references

At each step measure twist relative to the last unloaded state. Require 20–40 millidegrees along the push, a maximum shift after release of at most 0.01 Å and a change in energy of at most 0.00001 eV in magnitude.

Also keep the very first unloaded coordinates of this path, after the extra cycle for the prepared gear. Check every returning atom and the total energy against that reference using the same limits. The hub stays fixed. Include hydrogen and use the original atom order, without fitting a rotation. Stop at an unresolved load or return and count the remainder as failures.

**Can the prepared gear pass all 48 steps?** Give the same score to each other entry. Report the step of the first miss, changes relative to starting each test independently and the largest drift along each path. A prepared pass costs one extra cycle per path. One traversal in each order cannot establish a fatigue lifetime. These are static relaxations of a supported gear.
