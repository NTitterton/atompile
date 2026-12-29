# How much lighter can the compliant gear get?

The [first site searches](body-topology.md) stopped expanding a body as soon as the pair lost 10% of its mass. That rule leaves useful questions unanswered. How much mass could we save by **continuing**? At these lower masses, is it still useful to update the map of which sites carry the twist?

This is an exploratory extension of the public [compliant gear exercise](compliance.md). We specified the search before inspecting the six new static test results or the full load and release cycles. We had seen the original three torsion curves, the two spring-guided openings and all prior spring scores. We also replayed two short prefixes to check proposal and rejection behavior. These practice tasks all use the same H16 rotor family.

## Start both methods at the same drawing

Use the three updated designs from the previous experiment, one for each seed. Each pair already meets the original mass budget. Keep every previous deletion. Leave the hub, rim and teeth unchanged. Compare two methods on **each** starting design.

1. **Once** uses the carbon spring energy map of that starting design throughout.
2. **Refresh** recomputes the energy map on the actual parent of the new cut.

Both methods compute a new spring solution after each successful edit. Only the ranking used to propose a cut changes. Both use the [same spatial averaging, balance correction, hydrogen caps and rejection checks](body-topology.md#from-a-network-to-a-new-drawing).

## Spend the same search budget

Each method gets 512 attempts on each seed. Count duplicates, failed edits, unbalanced designs and solver failures. Use the same sequence of random draws within each pair of methods, starting at the original seed plus 8,000. Search outcomes can change the future pool of parents.

The mechanical goal is 20 to 40 millidegrees of rotation in each direction at 1,000 pN nm with recovery after unloading. The original gear’s fixed-angle stiffness suggests a movement near 19 millidegrees at that load. A shape with 50% to 85% of that stiffness would give roughly 22 to 38 millidegrees under a linear approximation. Since spring predictions can be wrong, keep three overlapping ranges with **lower limits of 50%, 60% and 70%**, all with an upper limit of 85%. Fractions are relative to the unthinned, tooth-edited reference. Spring predictions serve only to choose candidates.

- For each range, keep up to six parents. Rank by lowest mass, then highest spring score, then earliest proposal. The starting drawing is available in every range that it meets.
- Choose one range uniformly. With 10% probability start again from the common starting gear. Otherwise choose uniformly among the parents in the range, falling back to the start for an empty range. Draw a smoothing width, axial scale and target of 42 to 184 more carbon sites.
- Only accept a body if the finished pair gets lighter. Count the driver and all caps. Preserve the [complete rules](../configs/lighter-gears.json) and the [algorithm](../src/nanollm/workshop/lighter.py) with the proposal history.

## Which shape wins?

For each method and each seed, nominate the lightest drawing in each range using the same tie rules. Include the starting drawing if it wins. Leave any empty range empty. A drawing can earn several nominations but only gets one set of measurements. Publish all nominations before testing new designs.

Apply all nine points of the [load and release test](compliance.md#the-design-brief) to every distinct nomination. Within each seed and method, report the lightest passing pair among the three nominations. If none qualifies, report that fact. A release failure, stiffness outside the permitted range or unresolved numerical result cannot be counted as a pass. Show the shared starting gear separately.

Report the outcome for all three seeds. Do not assume the lightest design found is a global minimum. This test asks whether the **isolated follower** deflects by the intended amount and recovers under a static load. It cannot establish the torque available from a moving transmission, service life or generalization to new machines.
