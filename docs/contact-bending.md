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

## How much did the isolated gears settle?

The follower carbons on Move 42 moved as much as **2.651 Å without touching the driver**. On Ring 94 the largest carbon shift was 2.891 Å. We therefore use the individually settled coordinates when measuring the change associated with contact.

| Follower | Largest carbon shift, Å | RMS carbon shift, Å | Energy released by both gears, eV | Largest site difference between spacings, Å |
| --- | ---: | ---: | ---: | ---: |
| Move 42 | 2.6513 | 0.8644 | 376.436 | 0.000000352 |
| Ring 94 | 2.8908 | 0.9087 | 342.325 | 0.000000796 |

The first three columns use the 150 Å spacing. The last column compares each follower with itself at 200 Å. The shared driver agreed across all four measurements to within 0.000000020 Å. None of the original neighbors were lost under the distance test. Additional pairs entered the wider proximity cutoff, including eight carbon pairs on Move 42 and seven on Ring 94 at 150 Å. None entered the inner cutoff. The counts do not establish a change in chemical bonds.

Both Spark traversals produced identical [reference states](../reports/separated-gears.json.gz). The [energy and coordinate checks](../reports/separated-gears.json) passed. Repeating the minimization from the same initial shape tests numerical consistency. Another initial conformation could still find a different local minimum.

## Where did the largest shifts occur?

For a concrete example, start Move 42 in the middle alignment at position 1 going forward. Hold both hubs at the recorded angles. The most displaced follower carbon on Move 42 lies **0.714 Å** from its isolated reference. Fit Ring 94 on the same shaft at the same angle and its most displaced carbon lies **1.780 Å** from its own reference. Reverse the direction at that position and the order changes, 0.219 versus 0.200 Å.

These are the mean maximum carbon distances on each follower, in Å. The last two columns compare each pair first and then summarize the differences. A negative difference favors less movement on Move 42.

| Angles from | Alignment | Pairs of 32 | Move 42 | Ring 94 | Median difference | Move 42 lower |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Move 42 | Middle | 31 | 0.386 | 0.527 | −0.024 | 17 |
| Move 42 | Unloaded | 25 | 0.341 | 0.415 | −0.020 | 16 |
| Ring 94 | Middle | 29 | 0.374 | 0.430 | −0.005 | 15 |
| Ring 94 | Unloaded | 26 | 0.450 | 0.537 | −0.027 | 15 |

Move 42 had the smaller maximum on 63 of 111 pairs. The averages are sensitive to a few large differences. With Middle and the angles from Move 42, the mean difference was −0.142 Å, six times the size of the median difference. Looking across all follower carbons also changes the picture. For this group the mean RMS shift was 0.052 versus 0.057 Å. In the two groups with Ring 94 angles the mean RMS shift was slightly larger on Move 42.

The [full comparison](../reports/contact-bending.json) includes 227 usable holds. The original gap check excluded 24 poses and the optimizer stopped outside tolerance on five others. All 227 passed the additional checks. In both spacings the energy balance closed to within 7 × 10⁻¹⁰ eV and the force balance to within 6 × 10⁻¹³ nN. The [per-pose readings](../reports/contact-bending.json.gz) repeated exactly in reverse order.

The median excess energy was 0.0091 eV. In **16 of 227** cases the separated held shapes had *lower* energy than the two isolated reference shapes, by up to 0.0382 eV. Contact can take the optimizer to a different minimum. This limits how much movement we can attribute to reversible bending. The [starting shape experiment](contact-preparation.md) tests this directly by repeating the hold from another initial state.

Use [Where the gears bend](gallery-deflection.md) to inspect each displacement at its actual size and export the field for every usable hold.

## Repeat the comparison

Use the [Peak Contacts tables](peak-contacts.md#inspect-a-held-contact) and the same [LAMMPS setup](peak-contacts.md#reproduce-the-contact-check) for both measured passes. Set `MANIFEST` to the trusted AtomPile manifest digest for that edition. Check your project revision before taking the report digests. During the force evaluation the engine translates both bodies by the same amount so the midpoint of their axes lies at the center of the simulation box.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bending_digest() {
  python -c 'import sys, hashlib, pathlib; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
contact_bending() {
  python scripts/workshop/contact_bending.py "$@" --manifest "$MANIFEST" \
    --folder artifacts/experiments/peak-contacts \
    --measured "$(bending_digest reports/peak-contacts.json)"
}
contact_bending repeat-reference
contact_bending validate
reference=$(bending_digest reports/separated-gears.json)
contact_bending repeat --separated "$reference"
contact_bending check --separated "$reference"
```

For a first run with empty destinations, use `reference` before `repeat-reference` and `measure` before `repeat`. Both repeated passes reverse the order. The two modes `validate` and `check` use previously stored states and measurements. They do not invoke the external engine. All distances refer to atom centers. The root mean square includes clamped carbons. Site indices start at zero within each gear.
