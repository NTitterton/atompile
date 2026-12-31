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
