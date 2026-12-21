# AtomPile Hydrogen Contacts

Find local force calculations near two shapes seen in a simulated hydrocarbon gear. Each selected hydrogen has two carbon neighbors arranged like those in the compressed or opened preparation. These are examples from other structures. A local shape match does not establish either the sign of the gear's force or its stability.

The data comes entirely from the **training split** of AtomPile Carbon. It is a small, deliberately selected subset for fitting and inspection. The older model did not train on this supplement. Do not treat its distribution as a random sample of hydrocarbons or score generalization on it.

{{COUNTS}}

## Read an example

```python
from datasets import load_dataset

root = "./contact-training"
def table(name):
    return load_dataset(root, name=name, split="train")

questions = table("supervised")
sites = table("sites")
frames = table("frames")
hit = next(r for r in sites if r["preparation"] == "damped" and r["disposition"] == "selected")
frame = next(r for r in frames if r["carbon_row"] == hit["carbon_row"])
q = next(r for r in questions if r["id"] == hit["prompt_id"])
print(q["prompt"][0]["content"])
print(q["completion"][0]["content"])
print(frame["method"], frame["forces_ev_a"][hit["hydrogen"]])
```

Feed only the user message to the model. The assistant message is one letter. The six options correspond to the positive and negative local x, y and z axes. The response identifies the largest signed component of the force on the central hydrogen. The prompt includes the electronic method and up to eight nearby sites in a frame defined from their coordinates. It has no force, energy or match label.

**Watch the class imbalance.** Always answering D (local −y) gets 1,378 of the 2,141 selected examples right, or 64.36%. The compressed group contains 57 prompts. Report results by direction and preparation as well as overall. A high training accuracy alone says little about force prediction on the gears.

## Join and interpret

- `frames` preserves the full Carbon records. `carbon_row` is the zero-based position within the parent's training split. Coordinates and cell vectors use Å. Energies use eV. Forces use eV/Å. Do not merge energies or compare forces across different calculations without checking their conventions.
- `sites` keeps all matching hydrogen occurrences, including examples excluded from supervision. Join to `frames` on `carbon_row`. The zero-based `hydrogen` and `indices` give the central H and two nearest C sites. Add `translations @ cell_angstrom` to the two C positions to recover their images. Each triangle edge must agree within 0.05 Å. `edges_microangstrom` holds the two H–C lengths in ascending order and then the C–C length. `error_microangstrom` gives the largest absolute edge difference to each [reference](provenance/contact-references.json) in [selection order](provenance/contact-selection.json).
- `force_ev_a` is the force on H in the original coordinates. Its scalar projection onto the unit vector from the second C toward H is `outward_ev_a`. The physical identity of that carbon changes between the two preparations. `basis` has the three local axes as columns. Right-multiplying the original force row by that matrix gives `components_ev_a`. Derived float fields use ten decimal places.
- `supervised` follows the AtomPile SFT schema. For the source of a question join `id` to `prompt_id` and require `disposition == "selected"`. Drop torque flags, sites without a local frame, force magnitudes outside the open interval (0.05, 30) eV/Å, and sites with a second absolute component above 93% of the largest. Keep the existing local-force rule excluding ANI-2x from this chat table. Its corrected vectors are available in the frames. Exclude conflicting eligible prompts and keep one copy of repeated agreeing prompts.
- The [selection counts](provenance/contact-counts.json) separate compressed (`damped`) and opened examples. A site can match both reference hydrogens in the same preparation. It appears once per parent row. Avoid counting the same geometry twice when forming development splits.

## Provenance

The matching rule uses two 57-atom fragments from the nanoLLM gear study, derived from Tom Moore's Diamond Machine Parts. See the [license](provenance/Diamond_Machine_Parts.LICENSE). The measured forces belong to the original calculations specified by each frame. Use the [catalog](provenance/catalog.json) for authors, upstream terms and attribution, and the [object list](provenance/objects.csv) for versions. Review the terms before redistribution.

The independent ANI-2x force mapping comes from K. Huddleston, R. Zubatyuk, J. Smith, A. Roitberg, O. Isayev, I. Pickering, C. Devereux and K. Barros, [ANI-2x Release](https://doi.org/10.5281/zenodo.10108942), 2023, CC BY 4.0. See the [alignment receipt](provenance/ani_reference.json).

| Input | SHA-256 |
| --- | --- |
| Carbon manifest | `{{CARBON}}` |
| All-split site index used to select training rows | `{{INDEX}}` |
