# AtomPile Machines

Train a policy to fit nanotube bearings, mount hydrocarbon gears or change their teeth. Each response specifies an exact program in a finite set of designs. The tables link the language tasks to atomic coordinates and simulated measurements. This is a private research snapshot.

## Train on the prompts

Use the Hugging Face Datasets library with a local directory. The default configuration is `machine_prompts`. Only its `train` split carries targets.

```python
from datasets import load_dataset

train = load_dataset("./machines", name="machine_prompts", split="train", streaming=True)
sample = next(iter(train))
print(sample["task"], sample["prompt"])
for allowed, target in zip(sample["legal_codes"], sample["target"], strict=True):
    assert target in allowed
    print(len(allowed), "allowed codes", target)
```

Preserve leading zeros. Read one code from each ordered menu. A policy can learn a categorical distribution per field. At deployment, reject unavailable choices and use a simulator to check the resulting program. A training target can be the best among poor candidates. Imitating it does not guarantee a usable machine.

| Task | Fields | Training label | Evaluation |
| --- | --- | --- | --- |
| `bearing` | One three-digit choice for sleeve, length and axial register | Highest nominal utility on the grid | Side load, overload and axial drift |
| `gear` | One choice for spacing, axial offset and tooth registration | Highest nominal utility on the static grid | Load and mounting error under a static contact scan |
| `drive` | The same three digits interpreted on the moving request's own grid | Highest nominal utility in motion | 36 paired load, speed and installation cases per action |
| `assembly` | Driver edit, follower edit, spacing, axial position, tooth registration | Best program in a sampled nominal competition | Unseen speeds, loads, disturbed starts and reversed gear order |

The `prompt` column contains the model input. `legal_codes` gives the output constraints. `id` is SHA-256 of the exact UTF-8 prompt. For the first three tasks it also identifies a `design` row. For assembly, use `request_id` to join to `assembly_prompts`. The five prefixes 0 through 4 identify the five menus. Strip the first digit before looking up the edit in `assembly_parts`, keyed by part and edit. Code 000 or 100 retains the original corresponding rotor. No field authorizes arbitrary text or executable code.

Use `play` for additional interactions on training machines, select on `validation` and evaluate on `test` once. Placement keeps whole shafts and mesh pairs in one partition. The static and moving tasks use the same mesh split. Group results by geometry, since many requests share it. Assembly uses familiar parts at new operating points. Its final test includes S16–S8, the reverse of a training pair. Report that reversed pair separately.

## Reproduce the measurements

The lower-level tables are evidence for study and replay. They contain measurements, and the original `design` records retain nominal answers on every split. Keep these out of the policy input. The `play` partition of `design` has internal row label `train`. In `machine_prompts` partitions and row labels agree.

- `cad` retains coordinates, topology, chunk identifiers and source paths from [Tom Moore’s machine parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). The CAD files may contain placeholders. Inspect `n_placeholders` before using them as physical systems.
- `bearings` includes the generated tube assemblies with atomic numbers, coordinates, edges, angular scans, axial registers and support, torque and binding measurements.
- `gear_loads` and `gear_moving` carry rigid contact results. Read distances in Å, time in ps, load in pN nm, reaction in nN and work in eV. A completed run can violate clearance, support, timing or work balance. The estimated work fraction is specific to this drive and loss model.
- `assembly_parts` gives 44 admissible edits per spur gear, including both original parts. Edges use zero-based indices in the edited geometry. Retain the source map when comparing removed rows or added hydrogen caps. Detailed rollout histories and the large static contact fields remain in the full dataset.
- `environment/drive.json.gz` contains one compressed arena with all 75 action outcomes per drive request. It can be read directly by `nanollm.drive_game` using the Python standard library. The environment reveals measurements for each selected action. The data are visible to local researchers, so the benchmark cannot enforce secrecy against participants.

From the nanoLLM checkout, with this dataset at `./machines`, these commands play a baseline match and recover the exact training prompts and simulator tables.

```sh
python3 src/nanollm/drive_game.py machines/environment/drive.json.gz --split validation --budget 5
atompile workspace machines study --tasks bearing gear drive assembly
```

## Reconstruct an atomic graph

With nanoLLM installed, run `atompile pair ./machines ./proposal --table assembly_prompts --row 0` to build the nominal training target. Add `--codes 000 100 204 303 400` to place intact gears on the same mount center instead. The reader uses the exported edited rotors without opening a CAD archive. `geometry.npz` stores driver-first sites and zero-based bonds. `contacts.npz` separately stores inter-rotor edges in the rigid screen. Full measurements and their seated geometries are in the parent edition.

## Probe individual atoms

The diagnostic tables describe two nearby rim hydrogens on the same follower, before and after opening a tight contact. The boundaries are capped fragments of fixed relaxed geometries. Keep all these closely related examples outside training.

- `interface_forces` stores atomic numbers, positions, source IDs, forces and method settings. Compare AIREBO, GFN2-xTB and PBE-D3(BJ) at fixed geometry. Positive projected force points away from the bushing carbon. The 115-atom integer-occupation PBE panel was excluded because the electronic checks failed.
- `interface_scans` gives the change in energy and projected force when displacing that hydrogen with all other sites held fixed. The PBE scan has 11 points on each retained fragment. The other two methods use 51 points.
- `contacts_file` and `contacts_local` are paired questions about the largest signed force component on each original site in four 57-atom fragments. Their source format carries `test` as the internal row split. Join `object` to `input_sha256` and the first entry of `source_rows` to `center` in `contact_steps`. These 3,072 energy differences measure actual 0.005 or 0.025 Å displacements in a GFN2-xTB calculation. The labels for the questions use PBE and can disagree with the energy changes.

## Lineage and limits

The parent AtomPile manifest has SHA-256 `{{PARENT}}`. [The edition receipt](provenance/edition.json) lists the exact source files and per-task counts. [The manifest](manifest.json) binds the derived tables, raw simulation tables and reference files. The [catalog](provenance/catalog.json) and [source lock](provenance/objects.csv) identify the wider project inputs. This edition omits the general chemistry collections, the base models and the adapters.

Preserve the [original CAD notice](provenance/Diamond_Machine_Parts.LICENSE). Review the sources and terms before distribution. These are computed research examples. No design here has been experimentally validated for synthesis, lifetime, efficiency or safety.

## Configurations

{{COUNTS}}
