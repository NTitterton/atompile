# Where the gears bend

[Download the gallery](https://github.com/NTitterton/atompile/releases/download/gallery-contact-20261231/gallery.zip), [verify and extract it](../site/README.md#build-a-portable-copy) and open `deflection.html`. The first view uses Move 42, Middle, reverse, position 11 to select an instant. Ring 94 occupies the same follower shaft. Switch the held gear to Move 42. At the same angles the largest follower carbon displacement drops from **1.389 to 0.206 Å**. This example was selected for its large contrast. Across [all matched cases](contact-bending.md#where-did-the-largest-shifts-occur) the typical difference is much smaller.

## Follow a single carbon

Select **Slice**. The ring marks the reference position of the most displaced carbon on the follower. Switch repeatedly between **Isolated** and **Held**. Neither the camera nor the choice of nearby atoms changes. The movement is shown at actual scale. The slice contains sites at most 0.75 Å above or below that site in the reference and at most 12 Å from it in the plane. Changing the held gear centers the slice on its own most displaced carbon. Use **Teeth** or **Pair** to see the two designs in a common frame.

Use **Replay** to open the [rigid trajectory](gallery-alignment.md) at the first interval’s force maximum. The link uses the drawing that provided the peak, even when the other gear occupies the shaft in the contact view. The return link on that page is available for the unperturbed Middle and Unloaded cases. Other start angles have no matching static study.

## Read the force table

All three rows use the same pair of shaft angles. The columns use different follower interiors. In each column the teeth on both gears can change shape.

* **Drawing** uses the rigid geometry at the first interval’s peak.
* **Isolated** uses coordinates minimized far apart and then frozen at those angles. For 18 of the 256 poses the gears are too close to score this contact. Their isolated coordinates are still useful as a geometric reference.
* **Held** starts from the original drawing at the peak. The hubs stay fixed and the remaining atoms on the two gears can settle together. We display the 227 usable holds. The [flags](peak-contacts.md) explain why the rest are missing.

Isolated and Held are the results of separate minimizations. The drawing is the starting point of both. The change in support magnitude between the first and third rows includes a [large initial shape effect](contact-preparation.md#how-much-of-the-lower-force-came-from-the-initial-shape). The two views do not show the path the atoms take. We cannot infer impact forces, work or efficiency from this comparison.

## Read the atom file

The colors show the magnitude of the difference between the two configurations, even when viewing the reference. A square root scale resolves small movements and saturates at 1 Å. The renderer rounds to the nearest of 101 positions on that scale. Shading helps distinguish spheres and affects their brightness. Use **Get atom shifts** for quantitative work. The CSV contains every atom in the selected pair, independent of the camera or slice. It includes the contact ID, peak source, motor direction, starting alignment, held drawing, peak time, gear, site, element, reference position, shift vector and its length. Sites start at zero within each gear. Add the vector to the reference coordinate for the displayed held position in the laboratory frame.

Each displacement component in the gallery and CSV is rounded to 0.0001 Å. The largest error in a vector was 0.00008640 Å or less across 3,377,412 sites. The reference coordinates use 64-bit floats. The renderer converts positions to 32-bit floats for display. The table uses the full precision [measurements](../reports/contact-bending.json) before rounding for display. For original coordinates and forces use [Peak Contacts](peak-contacts.md#inspect-a-held-contact) and the [isolated references](../reports/separated-gears.json.gz).

## Verify the display

The exporter checks all 256 peak times, angles, forces and trajectory identities against the [launch records](../reports/gallery-alignment.json). It checks site order, bonds and elements against the gallery geometry before encoding any shifts. The second check matches the independently [prepared gear calculations](../reports/contact-preparation.json) by drawing, source, position, alignment, direction and recorded peak. A dash is a missing measurement. A gray pose is a reference with no usable held result.

Use a trusted revision of the project with the Peak Contacts files at `artifacts/experiments/peak-contacts`. Use the same software environment as for the [bending comparison](contact-bending.md#repeat-the-comparison).

```sh
contact_sha() {
  python -c 'import sys, hashlib, pathlib; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$1"
}
python scripts/workshop/gallery_deflection.py verify \
  --folder artifacts/experiments/peak-contacts \
  --manifest 23a202c07c843d6d606c3a0b7dcf92fbef31b7d59c68f15d1420cb16e5dafcda \
  --measured "$(contact_sha reports/peak-contacts.json)" \
  --separated "$(contact_sha reports/separated-gears.json)" \
  --bending "$(contact_sha reports/contact-bending.json)"
python scripts/workshop/gallery_support.py verify \
  --folder artifacts/experiments/peak-contacts \
  --shifts "$(contact_sha site/shifts.js)" \
  --frozen "$(contact_sha reports/contact-preparation.json)"
```

Use `record` in place of `verify` only in a fresh build without those generated files. The [display receipt](../reports/gallery-deflection.json) contains the hashes and the maximum measured vector error. The geometry and calculations are simulations derived from Tom Moore’s Diamond Machine Parts. See [the credits](../NOTICE.md).
