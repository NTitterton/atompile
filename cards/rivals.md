# AtomPile Rivals

Train a model to diagnose a mechanical failure and propose a repair. Each decision starts with four simulations of a rigid hydrocarbon transmission. The driver has eight teeth and the follower has sixteen. The proposed moves can change both rotors, the distance between shafts, the axial offset and the relative tooth position.

The [training study](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md) asks whether an opposing policy can teach a designer to build machines that survive new installation errors. The [language-model study](https://github.com/NTitterton/atompile/blob/main/docs/repair-training.md) uses the winning edits for supervised learning. Both are confined to a single family of simulated gears.

{{COUNTS}}

## What did the tester change?

The [three-seed comparison](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md#did-learning-the-tester-help) used 192 new installations. For each seed we chose a fixed machine from validation before running the test. The learned tester's group passed all four starts in 455 of the 576 seed and installation pairs. The uniform tester's group passed all four in 386. The three paired score differences were positive. These pairs share installations, so use whole installations for resampling. The [static load comparison](https://github.com/NTitterton/atompile/blob/main/docs/static-load.md#did-the-cut-help-the-teeth-hold-torque) demonstrates why a moving rigid-body pass is insufficient to establish that the teeth will hold torque after deformation.

## Start with one repair

```python
from datasets import load_dataset
def stream(name):
    return iter(load_dataset("nicktitterton/atompile", name, revision="rivals",
                             split="train", streaming=True))

case = next(stream("decisions"))
print(case["input"])
print(case["output"])
replies = stream("replies")
for i in range(5):
    trial = next(replies)
    assert trial["id"] == case["id"] and trial["candidate"] == i
    print(trial["action"], trial["passed"], trial["score"], trial["selected"])
```

The first three digits give the most common first failure among the failed launches. The target is zero if all four passed. The next two groups of three name the new driver and follower cuts. The last three are zero-based indices into the allowed changes of span, offset and register. Keep the leading zeros. Look up the valid digits in [layout.json](provenance/layout.json) and the physical increments in [rivals.json](provenance/rivals.json). The diagnosis is observed from the parent and supplied as a label for each candidate.

## Was the extra movement necessary?

To train on commands that work without the extra displacements, [export supervised and preference examples](https://github.com/NTitterton/atompile/blob/main/docs/rivals.md#train-on-changes-that-worked-as-written). This reads the training decisions and the direct checks of each command. It writes prompt and response messages separately from their scores. The [partial downloader](https://github.com/NTitterton/atompile/blob/main/scripts/download_tables.py) can fetch just those two training tables with the command definitions and credits.

The [command audit](provenance/label-audit.json) evaluates the exact six-token answer in `decisions.output`. Join `targets` by `id`. Its `parent_score` is the original machine's score, `winner_score` includes the extra random displacement used during search and `score` is for the command alone. `candidate` identifies the winning source proposal. `reuse` says whether the commanded build matched the parent or winner exactly, or needed a new measurement. The installation errors are unchanged. `target_launches` gives all four resulting starts. `target_records` stores additional trajectories for replay. Even when the command loses, later decisions still refer to the original training history. Keep these outcomes out of model inputs.

## Split by whole histories

- `decisions` gives the 2,304 training and 1,152 validation examples for language-model imitation. Use only the `input` as the model's observation. The selected output, winner, reward and diagnosis are answers. An ID contains the trajectory seed, strategy, round and lineage. Keep every row of a trajectory seed together. Controls share offers and sometimes measurements. Seed 725903 is for validation.
- These are decisions from the **training rounds** of four separate mechanics strategies. All three seeds trained mechanical policies. Use `panels/test` and `measurements/test` to evaluate a validation-selected mechanical design. The imitation split does not define the mechanics study's final test.
- `replies` has five rows per ID. Candidate 0 is a hold. Each of the four sampled edits records its discrete log probability, the commanded build, Gaussian perturbations in standard deviations, and the clipped build that was physically tested. The perturbations affect the winner. The six output fields request the discrete edit before those perturbations. The score is half the mean plus half the minimum credited delivery over the four starts. The training reward adds 0.05 times average simulator utility. The highest reward wins, with ties to the earlier candidate.
- `offers` records all 32 installations considered per parent, the sampling probabilities and the choice. Only the chosen installation was simulated. `launches` records four cases per candidate, warm forward, warm reverse, cold forward and cold reverse. Join on `id` and `candidate`. A failed launch earns zero credit. Count the failure even if the gears never seated.
- `panels` stores the permanent machines and their measured scores. `labels` lists all players sharing a build. The validation panel tests the six final lineages. Each later panel includes those selected builds and a second version with both sets of teeth restored to their uncut state. `measurements` gives the individual launches. The refine and endurance panels repeat part of the test set. Challenge uses deliberately difficult installations. Keep them separate when estimating generalization.
- `transcripts` and `evaluations` preserve the original replay records as JSON, one training round or one assessment installation per row. They contain future information. The [recovery script](https://github.com/NTitterton/atompile/blob/main/scripts/rival/package.py) uses the [trained policies](https://huggingface.co/nicktitterton/nanollm/tree/rival-policies) to reconstruct and audit these trajectories.

## Read a physical installation

The `build` fields use cut IDs, nominal shaft separation and axial displacement in Å, and a tooth register modulo 16. An installation contains the integer starting tooth and five normalized perturbations in [−1, 1]. Multiply span and axial errors by 0.23 and 0.92 Å. Load magnitude is 925 + 275 times the normalized load in pN nm. Pitch period is 42 + 10 times the pitch perturbation in ps. The diameter multiplier is 1 + 0.01 times the diameter perturbation. Each group of four starts shares those values.

The motion tables include the realized dimensions, signed load, elapsed time in ps, work in eV, reaction in nN, torque in pN nm and minimum separation divided by the interaction diameter. `dt_ps` is the actual integration step after fitting an integer number to the requested duration. Unseated machines have no time step or subsequent motion. Use the failure list and admissibility flag together. Work delivered on valid trials is divided by positive drive work plus any fall in stored energy. This penalizes drawing on the initial rotation.

Shared `rotors`, `sites` and `bonds` tables in the train split cover the 44 legal cuts on each gear. Local positions use Å. Site indices start at zero within each edited rotor. `original_site` addresses a retained atom in the uncut drawing. New hydrogen caps instead identify the carbon and former neighbor in that drawing. Use the [pose reader](https://github.com/NTitterton/atompile/blob/main/src/nanollm/rival/drawings.py) for a seated launch. It advances the driver by `start` teeth and uses the measured phase and corrected register on the follower.

These rigid-body launches assume ideal shafts and prescribed input speed. They cannot establish chemical stability, wear, fabrication, or performance of a freely moving atomistic device. The [protocol](provenance/rivals.json), [selection](provenance/selection.json) and [results](provenance/results.json) document the split and all tested controls.

Derived from Tom Moore’s [Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3), `Diamondback Blocks/8T_gear.mmp` (SHA-256 `{{S8}}`) and `Diamondback Blocks/16T_gear_hex.mmp` (`{{H16}}`). The simulations use edited and hydrogen-capped versions. Preserve the [original notice](provenance/Diamond_Machine_Parts.LICENSE). [Catalog](provenance/catalog.json) · [Object list](provenance/objects.csv)
