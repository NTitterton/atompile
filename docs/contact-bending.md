# How much of the movement comes from contact?

An atom can move even when nothing pushes on its gear. The original coordinates come from a drawing. Freshly cut surfaces and their hydrogen terminations can settle when we minimize the energy. If we color an atom by how far it moved from the drawing, a bright spot could be a feature of the surface itself.

This [secondary study](../configs/contact-bending.json) adds a control to the [held contacts](peak-contacts.md). We know the counts of completed holds and flags. We chose the comparison before seeing the matched forces or relaxing the isolated gears. Keep every original exclusion.

## Let each rotor settle by itself

Place the two axes 150 Å apart. Check that even the closest projected surfaces remain farther apart than the largest cutoff, 10.2 Å. The atoms on each gear interact only with their own gear. Fix the same hub atoms, relax all the other atoms and keep the coordinates, forces and energies. Repeat at 200 Å. The two settled shapes must agree to within 0.0001 Å at every site. Check the common eight-tooth driver across the two different followers as well. Repeat all runs in reverse order on the Spark.

## Put the hubs back at the measured angles

Rotate each settled shape to the recorded angle and put its hub on the original shaft. Match atoms in drawing order. Compare each site with its corresponding site in the [static hold](peak-contacts.md#inspect-a-held-contact), leaving the hubs in place. No fitting or recentering is needed.

For the main comparison, find the follower carbon that moved farthest from this reference. Take the distance on Move 42 minus the distance on Ring 94 at the same two shaft angles. The two sites may differ. Keep the four groups of 32 pairs separate by which gear supplied the angles and how it started. If a pair lacks a reliable measurement, only the available subset gets a mean.

## How much energy went into the gears?

Translate the held shapes apart without allowing any atom to settle again. Subtract the potential energy of the separately relaxed gears. This difference measures excess energy in the two shapes together. As a check, adding the independent energy between teeth to the energy of the separated held shapes must recover the original held energy. Also check the net force on the follower. Repeat at both large spacings.

The result can include movement to a different local minimum. We keep any negative differences and all failed checks visible. These static tests cannot determine how the gear responds to an impact or prove that any state is stable.
