# AtomPile Drive Cycles

This **training-only** research dataset follows two proposed placements from a two-pitch screen through a complete engagement cycle. It covers every v1 training drive with at least one placement that passed the entire short stress grid. Use it to test objectives or teach a designer about longer runs. The original labels were selected on the short tests alone.

{{COUNTS}}

## Join the tables

- `requests` includes the original prompt, operating conditions, both three-digit target codes and their counts of short tests passed. `strict_contrast` means the old answer failed at least one of 36 short conditions. On `same_code` rows both teachers chose the same placement. Keep these rows for the overall comparison. The four delivery columns average over the four complete-cycle cases with failures scored zero.
- `motions` has one row per physically distinct set of simulator inputs. Its `token` identifies the installation, operating point and numerical settings within this build. It does not encode the goal or the support limit. Multiple requests or both teachers can share a motion. The stored measurements are summaries of the integration. They cannot reconstruct every intermediate atomic position.
- `grades` connects the request `id` and teacher to each motion `token`, with the condition, integration phase, physics checks, utility, credited delivery and failed checks. A given request and teacher have nine grades. `accurate` indicates that the completed run passed the numerical energy checks. Each `admissible` run must also meet clearance, reaction, gear ratio and phase constraints. `delivery` here is zero if inadmissible. A raw delivery fraction can still exist for such a run.

```python
from datasets import load_dataset

folder = "./robust-cycles"
def rows(name):
    return load_dataset(folder, name=name, split="train", streaming=True)

case = next(r for r in rows("requests") if r["strict_contrast"])
print(case["prompt"])
grades = [r for r in rows("grades") if r["id"] == case["id"] and r["phase"] == "primary"]
wanted = {r["token"] for r in grades}
motion = {r["token"]: r for r in rows("motions") if r["token"] in wanted}
for r in grades:
    m = motion[r["token"]]
    print(r["code"], r["condition"], r["delivery"], r["failed"], m["peak_reaction_nn"])
```

For a first proposal, the only model input should be `prompt`. Treat target codes, grades and motions as labels. A candidate-specific prediction can take its code and operating condition as extra inputs. Keep complete pairs and shared motions together when splitting for development. Use separate test geometries for evaluation.

## What was simulated?

- `nominal_target` optimizes the original nominal utility. `robust_target` requires success on all 36 short conditions and maximizes a mixture of 25% nominal, 25% mean and 50% worst utility.
- `short` repeats the two-pitch nominal test at 20 fs. `primary` runs a full engagement cycle at 5 fs. `refined` repeats it at 2.5 fs. Full cycles last the least common multiple of the two tooth counts, measured in pitches. Cold starts add half a pitch for the ramp.
- `nominal` keeps the original speed and load. `near` and `far` alter spacing by −0.19 and +0.19 Å, axial placement by +0.71 and −0.71 Å and contact diameter by +0.5% and −0.5%. Both use 36 ps per pitch and 1.35 times the load. `reverse` changes direction from rest at 36 ps per pitch.
- Distance is in Å, time in ps, force in nN, torque in pN nm and energy in eV. `clock` is a discrete tooth offset. Ratio is relative to ideal gearing. Phase errors are in teeth. Closest approach is divided by the contact diameter. Delivered work is divided by positive drive work plus any net release of stored energy. The grade excludes cases with excessive energy error.
- The prescribed driver and rigid rotors simplify motion. The results measure a simulated comparison under this model. They do not establish durability, manufacture or generalization to new gear families. The units of comparison are requests. Reused motions mean that requests are statistically dependent.

## Provenance

[Protocol](provenance/protocol.json) · [Numerical checks and paired results](provenance/results.json) · [Short conditions and label inputs](provenance/labels.json) · [Source catalog](provenance/catalog.json) · [Object revisions](provenance/objects.csv) · [Machine parts license](provenance/Diamond_Machine_Parts.LICENSE)

The gear geometries derive from Tom Moore's Diamond Machine Parts. Review all upstream terms before distribution. The source snapshots remain separate.

| Input | SHA-256 |
| --- | --- |
| AtomPile Machines manifest | `{{MACHINES}}` |
| Robust Placements manifest | `{{LABELS}}` |
| Solver inputs and build | `{{BUILD}}` |
