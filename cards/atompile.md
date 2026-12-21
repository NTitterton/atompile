# AtomPile

AtomPile connects electronic-structure calculations, mechanical CAD and simulated design tasks. The configuration and the source ID determine how to interpret each record. Use this local research release to reproduce a screen, evaluate a new design policy or build another curriculum. No claim of experimental operation accompanies a machine score.

**For new training use `tasks_aligned` when present.** It is the default in the complete snapshot. If `ani2x` is included, exclude the original force arrays and their force questions from new training or scoring. They preserve a site-order issue observed in the pinned [ColabFit source](https://colabfit.org/id/DS_rde4chkdmm18_0). The frozen training examples preserve the original measurements for reproducibility. The local force study excludes this source.

<!-- include: tasks_aligned library_prompts powered_prompts force_local design -->
To evaluate a new model with the matching package and a full snapshot, run `atompile exam ./atompile ./practice`. This prepares 4,564 validation questions. Give the model only `prompts.jsonl`. Save one JSON object with `id` and string `answer` per line. Run `atompile score ./practice ./responses.jsonl` separately. Keep the answer key, simulations, correction tables and original predictions out of the model inputs. Use `--split test` for final evaluation after making all selection decisions.

<!-- include: * -->
## Contents

The source inventory lists {{INDEXED}} bytes. This snapshot covers **{{VERIFIED}} verified source bytes from {{SOURCES}}**. The package carries selected derived views and provenance. Original archives are available from their depositors. The recorded verification level is “{{CHECK}}”. The table below lists every configuration and split available in this copy.

{{COUNTS}}

<!-- include: frames/pool -->
```python
from datasets import load_dataset
data = load_dataset("./atompile", name="frames", split="pool", streaming=True)
row = next(iter(data))
print(row["source"], row["source_row"], row["atomic_numbers"])
```

<!-- include: * -->
## Reading the data

The inventory distinguishes processed and missing objects within the selected scope. The complete source lock may include other data. A physical record refers to the original object, source row and computational method. Atomic numbers and positions are aligned. Energies are in eV, forces in eV/Å and Cartesian coordinates in Å. Native stress conventions vary. Null entries indicate absent or rejected measurements. Periodic structures use row lattice vectors and separate boundary flags.

<!-- include: density -->
Density tables carry selected grid measurements and integrals. Population tables describe the native electronic state and Mulliken analysis. OMol25 frame charges use Löwdin analysis. LeMaterial per-site charges use Bader analysis. A phonon summary can have no matching supercell. Join on source, object and system ID, or on source row for charge data.

<!-- include: orbitals -->
PubChemQC frame charges use the Mulliken partition. Its `orbitals` configuration includes Löwdin charges where available and one HOMO and LUMO per reported orbital channel. Values ending in `_native` retain source units and conventions. In particular, keep these energies separate from the normalized frame energies. The optional `method_pairs` configuration aligns PM6 and B3LYP calculations on the same PM6 geometry. The charge differences describe disagreement between methods. They do not estimate experimental error.

<!-- include: provenance/orbital-units.json -->
When included, `provenance/orbital-units.json` verifies the interpretation of **HOMO, LUMO and the difference between them in eV** for every retained channel. The audit checks a [published molecule](https://arxiv.org/pdf/2305.18454#page=47) and the [cclib energy convention](https://cclib.github.io/data.html). No additional conversion is required. This interpretation does not qualify the total energies or dipoles for pooling across methods. The accompanying numerical example fits a linear correction on single-channel singlet training pairs. It predicts B3LYP orbital gaps given PM6 calculations and never consumes a held-out B3LYP value at prediction time.

<!-- include: tasks -->
The physical pool has no machine-learning train/test boundary. A collection containing a single reduced composition may put every question in the same split. Use the task splits for grouped evaluations. Task groups keep reduced compositions, whole bearing shafts and whole gear pairs together within a task family. For model input use the prompt and legal actions. The answer and details are target or audit fields. Split equivalence does not imply chemical or structural novelty across families.

With the matching package, `atompile question ./atompile ./example --split train --row 0` checks an answer against its physical inputs and writes the prompt, label, full structures and source credits separately. Use `--id` with a question ID instead of `--row` to retrieve a particular prompt. This uses `tasks_aligned` when available. ANI-2x requires both the aligned questions and the authors’ forces.

<!-- include: trial_science -->
The optional `trial_science` and `continuation_science` configurations preserve the exact model inputs and labels used for this experiment. Combine the two training partitions to reproduce the science mixture for the second stage. The expanded `tasks` pool can contain those same observations and must not be counted as an independent evaluation. Consult the source inventory for availability of each underlying object in a partial snapshot.

<!-- include: design -->
In the optional design configuration, the train and play partitions contain distinct requests for the same training machines. Each play row therefore carries the internal family split `train`. Use its requested conditions and the physical tables to run a contest. The label optimizes nominal utility alone. It can be a least-bad fallback when every placement fails. Only a separate check on the perturbed measurements can establish robustness in the model.

<!-- include: gear_fields -->
Where included, gear fields use turn-major and error-minor order. Gear programs index axis spacing, axial offset and tooth registration. Bearing programs index a sleeve, length and registration. Steering the follower quasistatically can hide dangerous reaction spikes. Moving runs use a warm start and prescribed input, record failures explicitly and sample a short output trace. Rigid contacts and short flexible simulations cannot establish friction, fatigue life, synthesis feasibility or safety.

<!-- include: bearing_retention -->
### Flexible bearing test

`bearing_retention` records 16 ps of spin under a fixed 4 nN side load for sleeves chosen by placement policies on eight held-out shafts. Join to `design` on the question `id`. Read `bearing` for the tube pair and register and `policies` for all policies selecting it. Each trial starts with 0.5 rad/ps after minimization and heating to a target of 300 K. Reconstruct the rotation estimate by integrating `lz_amu_a2_per_ps / izz_amu_a2` over `time_ps` and dividing by 2π. The last quarter's mean momentum divided by its starting value gives `tail_momentum_ratio`. Repeated choices share a trajectory per seed. Average seeds within a shaft before comparing [policy results](provenance/spindown/report.json).

<!-- include: bearing_drift_frames -->
### Trajectories of four bearing sleeves

`bearing_drift_frames` records 641 configurations every 0.1 ps from release through 64 ps for each of the four sleeves in the first registered heating draw. Match `result_sha256` to both `bearing_drift` and `bearing_drift_parts`. The first `shaft_count` atoms belong to the spinning shaft, the rest to the sleeve. The graph gives atom numbers, initial bonds and clamped sites, all indices zero-based. Coordinates are in Å, velocities in Å/ps and the applied forces in eV/Å. They include the prescribed lateral load and zeros on the clamped rims. Exclude these forces from unconstrained potential fitting. The frames are correlated samples from four diagnostic trajectories. Do not mix them into the original placement test or split individual frames across training and evaluation.

<!-- include: bearing_drift -->
### Displacement of a heated shaft

`bearing_drift` contains a separate 64 ps crossover on the A8x17 shaft, selected after looking at bearing retention. The `diagnostic` split has eight new heating seeds on four sleeves. In this table `id` names the follow-up and `policies` contains one arm label. `register_only` and `length_only` change just one part of the supervised sleeve. Recompute the peak drift by subtracting the first z center before taking the absolute maximum over time. Group all four arms by `seed`. The [paired comparisons](provenance/drift/report.json) describe this particular shaft.

<!-- include: gear_cycles -->
### Optional complete cycles of the deployed placements

`gear_cycles` gives full engagement cycles on three held-out pairs. Match `id` to the drive question in the `test` split of `design`. Each row identifies an action, the policies that returned it and a test case. A shared action is simulated once per case on a request. Expand `policies` when comparing methods. The installed pose and requested duty are present even for a failure to engage. Forces use nN, loads use pN nm and work uses eV.

Use the four cases `nominal`, `near`, `far` and `reverse` for comparisons. Score failed motions as zero for unconditional delivery. The `half_step` case is a numerical check on a subset. The [complete selection](provenance/cycles/plan.json) records proposal sequences including lower-ranked options. [Results](provenance/cycles/report.json) include paired uncertainty conditional on the three meshes. All rows here are for evaluation, including unsuccessful actions.

<!-- include: gear_retrofits -->
### Editing gears at a fixed mount

`gear_retrofits` asks whether cutting the teeth helps at the very same mounts. Join by drive `id` and installation `action`. Use `driver_edit` and `follower_edit` with the `carve.PLAN` codes in the project. For the thick S32 follower only the four upper and lower rows are available. The `short` panel tests all 36 stresses. Its policy labels identify the mounting strategy, proposal source and one-based rank. The `cycle` panel uses the longer trials and labels each selection by mount and controller. Repeated choices share a row. The [observation archive](provenance/retrofit/observations.json) includes the two-pitch prompts and the complete model distributions. The [selection receipt](provenance/retrofit/locked.json) was written before simulating the chosen edits over complete cycles. These records reuse the evaluation requests. Keep them out of training for these tasks.

<!-- include: environment/drive.json.gz -->
### Portable drive environment

The complete `environment/drive.json.gz` stores short-screen observations for all 10,944 original moving requests in one 58 MB archive. Verify its SHA-256 against the supplied receipt. From the project root, run `python3 src/nanollm/drive_game.py path/to/drive.json.gz --split validation`. It requires only Python 3.11 or later. Each action reveals the result of 36 stress conditions. Give the players their individual observations and keep the full outcome table private. For the individual trajectories, join the requests to `design` by ID and use the underlying `gear_moving` tables.

<!-- include: drive_revisions -->
### Revising a moving drive

Each row of `drive_revisions` asks for a new installation after one to four previous attempts. The answer maximizes robust utility among the **unused** moves. Keep the best of the incumbent and the new move. The league compares those final utilities. `details` is JSON with the source ID in `parent`, the brief, the sequence of past codes and whether measurements were visible. Rows in `play` retain the internal training split. Keep all histories for one source request together. Join training, league and validation IDs to the same split of `design`, with task `drive`.

The 576 additional test requests in `revision_requests` use new grids on three previously studied test meshes. Each grid specifies 75 mount programs. Join test histories to this table. The test split of `drive_revisions` contains the histories visited by the validation-selected policy. Its answers are oracle next moves. `revision_decisions` contains actual sequences and selected designs for all policies. In that table, `passed` counts the 36 stresses met by each trial, `returned` tracks feasibility of the best-so-far design, and `first_pass` is one-based or null. Use `revision_cycles` for longer tests on 72 prespecified requests. Score the four main cases separately from the time-step check.

<!-- include: cycle_filter_choices -->
### A nominal turn before selection

`cycle_filter_choices` contains six decisions for each of 192 further `revision_requests`. These requests exclude the 72 in `revision_cycles`. They share test meshes and can share physical installations. Treat both tables here as test data.

For each policy, `actions` gives the original order of five different proposals. Other lists in that row follow the same order. `short_utility` is the robust score from two pitches. `nominal` records whether each proposal passed a longer run at the requested installation. `original` is the best short score. `filtered` is the best short score among nominal passes, falling back to `original` if all five fail. Ties go to the earlier proposal. **Keep `hidden_*`, `hindsight*` and every arm’s delivery and pass columns away from the selector.** These use three additional stress trials. Failed trials contribute zero to mean delivery. The hindsight action maximizes this mean and is only a diagnostic.

Join `cycle_filter_trials` by `id` and `action`. Units match `gear_cycles`. The policy names end with the one-based proposal position. A shared action has just one record for each case. Use `nominal` for selection, `half_step` for time-step sensitivity and `near`, `far` and `reverse` for scoring. The [decisions made before the challenges](provenance/cycle-filter/locked.json) link to a [plan](provenance/cycle-filter/plan.json) and [report](provenance/cycle-filter/report.json). The compressed motion records preserve the original numeric types for checking the individual measurement hashes.

<!-- include: integrated_drives -->
### Combining placement and tooth edits

`integrated_drives` extends the 72 requests in `revision_cycles`. All rows are test data. The first five placement actions are in `revision_decisions` under the recommended policy named in `provenance/revision/locked.json`. Start with its best uncut installation. The integrated policy tries three additional, distinct nonzero tooth edits nominated by the assembly model. Controls add uniform edits, reassigned proposals from another request on the same mesh or unused intact mounts. Keep the original installation on a tie with it.

Use the same units and physical acceptance checks as `gear_retrofits`. One row records one distinct measurement. Join to revision requests by `id`. On the `short` panel, a `policies` entry of `integrated/5` identifies the incumbent after five trials. A suffix from 6 through 8 identifies a new candidate. There are 36 conditions per candidate. On the `cycle` panel, the list identifies all policies that returned the measured design. Use only the four ordinary conditions for scored comparisons. The half-step run is a numerical check. The policy receipts in `provenance/integrated` preserve input measurements, exact legal menus, predicted log probabilities, proposals, selected actions and the full comparison. Reassignment within a mesh is a diagnostic control. Scores share requests across all approaches.

<!-- include: geometry_index -->
### Optional geometry index

`geometry_index` contains one row per normalized frame. A pointer names the source, original object, source row and lock ID. In the matching `frames` split the filename is the source ID, a hyphen, the first 16 characters of the lock ID and `.parquet`. Read the zero-based `frame_row` in that file. Label flags distinguish missing measurements. `pbc_mask` uses bits 0, 1 and 2 for the three lattice directions.

`geometry_sha256` identifies exact ordered atomic numbers, cell, Cartesian positions and boundary flags at the stored precision. It is sensitive to site order and rigid translations or rotations. It ignores method, charge state and energy. `copies` counts rows with this key and `sources` counts contributing sources. `first_within_source` marks the earliest copy in a source. `first` marks one representative across the snapshot, visiting audit sources first, then the pool, in source, object and frame order. No label quality ranking is implied.

For a distinct training sample from the pool, require `composition_split == "train"`, `first` and a false `in_audit`. Use `atompile extract` to filter by label availability before picking representatives. The reduced composition grouping is coarser than exact geometry matching. Some full trajectories and many distinct structures share a group. See `provenance/geometry_index.json` for coverage and multiplicity.

With the matching project installed, `from atompile.stream import frame_batches` provides aligned blocks directly from this snapshot. For instance, `frame_batches("./atompile", split="train", required=("forces",), batch_size=512)` yields PyArrow record batches. For ANI-2x, use the independent vectors with `force_origin` set to `ani_reference`. The other measured forces have origin `frame`. Split membership follows reduced composition. The reader keeps separate measurements by default. Use `distinct="source"` to select the first indexed occurrence within each source.

To take a portable sample, run `atompile extract ./atompile ./sample --per-source 4 --seed 1900 --split train --extxyz`. This keeps up to four distinct structures per source. A geometry shared across sources can occur in each. Keep the included credits and selection receipt. `frames.extxyz` contains the cell and coordinates in Å, energies in eV and forces in eV/Å wherever measured. ANI-2x force arrays use the authors' data aligned with these positions. Use `frames.parquet` for the other measurements. Check methods and energy references before combining sources.

<!-- include: source_comparisons -->
### Force checks

The following diagnostics are keyed to the published frame order.

- `source_comparisons` pairs the first occurrence in each source for every shared geometry. Each side identifies its object, row, method and energy. Force errors use all components. Direction counts require both sides to have magnitudes strictly between 0.05 and 30 eV/Å and second-largest absolute components at most 93% of their respective largest. Sum `same_direction` and divide by the sum of `eligible` for a site-weighted fraction.
<!-- include: isolated_forces -->
- `isolated_forces` uses the `pool` and `audit` splits of `frames`. Join on `lock_id` and `frame_row`. For nonperiodic frames with forces, it records net force and net torque about the centroid. Flagged rows exceed both 0.05 eV in torque and 0.1 Å in torque divided by the force array's Frobenius norm. This heuristic misses some ordering errors. Other effects including numerical error can also give a residual.
<!-- include: ani_force_order -->
- `ani_force_order` joins to `source_comparisons` by `geometry_sha256` for the ANI-1x and ANI-2x pair. A one-to-one assignment minimizes the sum of squared differences between vectors. In 47,769 of 75,534 cases a permutation was necessary to make every difference at most 0.0001 eV/Å in norm. It always moved vectors within elements. The ANI-1x torque was lower on all 47,769. No force labels were reassigned from this comparison. Replaying the pinned raw objects matched the normalized arrays at their stored precision. See `provenance/force_diagnostics.json` for thresholds, raw hashes and quantiles.

<!-- include: ani_reference -->
- `ani_reference` gives the [authors’ original ANI-2x](https://zenodo.org/records/10108942) ωB97X/6-31G(d) forces in eV/Å in the order of `frames`. Join by `lock_id` and `frame_row` and check `source_row`. Each `native_indices[i]` is the original zero-based atom for site i. `reference_row` indexes the HDF5 group given by the three-digit atom count. Unique element and position matches identified 498,857 of 1,556,776 rows with a force discrepancy above 0.0001 eV/Å. The original coordinates matched exactly. Credit K. Huddleston, R. Zubatyuk, J. Smith, A. Roitberg, O. Isayev, I. Pickering, C. Devereux and K. Barros, ANI-2x Release (2023), CC BY 4.0. The independent reference archive is counted separately in `provenance/ani_reference.json`.
<!-- include: ani_force_labels -->
- `ani_force_labels` records each affected-source question's raw and referenced answers, target vectors and eligibility in the actual prompt axes. Join by `collection`, `split` and `id`. An ineligible new answer is null. `tasks_aligned` contains the same prompts as `tasks` with these vectors and answers replaced and ineligible questions removed. The training and evaluation splits stay fixed. These are alternatives for the same observations. See `provenance/tasks_aligned.json`. The frozen model inputs retain their original targets.

<!-- include: science_examples -->
### Optional science examples with full geometries

Use `science_examples` to obtain the exact frozen prompts alongside their complete source evidence. Fields in `frames` follow the physical table. Energy comparisons have two frames in prompt order. For corresponding tasks one of `density`, `phonons` and `population` contains the linked record. The frame itself contains any force, energy or Löwdin charges. `stage` and `ordinal` recover the original row order within each split of `trial_science` and `continuation_science`. The latter contains additional examples. Training the continuation uses both.

Pass the prompt and menu only to a predictor. Never supply the answer, detailed labels, frames or measurements. These rows repeat material from the other science and physical configurations. Use composition-group splits to avoid training on the same systems under another name. Check `provenance/science-evidence.json` for exact input hashes, frame counts, source coverage and task frequencies.

<!-- include: tooth_study -->
### Optional tooth-shape study

`rotor_edits` holds the assembly-derived rotor geometry for each edit, before the run's angular, axial and spacing transforms. Coordinates use Å. Each `edges` pair indexes the row's atom arrays from zero. `assembly_index` maps retained sites to the input assembly, with −1 for appended hydrogen caps. For each cap, in append order, `cap_bond_source` gives the retained and deleted endpoints in the original assembly. Edit zero is unmodified. Repeating a cut preserves the tooth count. Geometric and bond checks alone cannot establish stability.

`tooth_study` contains physical runs from a separate search on **one training-family assembly**. Its splits separate stages in a study, with new operating conditions for evaluation. They do not hold out a new machine. The proposal is given by the two edit IDs, nominal axis spacing, nominal axial offset and registration. Add the recorded placement errors before simulation. Turning the driver forward by the starting tooth index moves the follower back by the same number of pitches.

Join challenge rows by split, arm, seed, epoch and episode. Training opponents share the arm, seed and epoch. The opponent column points to the other episode. Only the training records carry returns. `refinement` reruns a subset of evaluation cases at half the time step. Keep those paired with the originals. Count aborted and unseated episodes in the failure rate. Read the measured work fraction only with an accuracy flag. Repeated machine geometry across challenges and repeated proposals across training rounds are intentional.

<!-- include: assembly_prompts -->
### Optional joint rotor design study

The archived files in `provenance/assembly-inputs/` reproduce the exact feature-cache inputs and geometry observations. Use the checkout’s `atompile workspace` command to restore them. Their internal `answer` field is a staging placeholder. Use the five-token `target` from `assembly_prompts` for supervision.

These four configurations use the two **standalone CAD gears**. Their body-frame positions differ from the assembled machine in `rotor_edits`. Use the part and edit together as a key. The order of driving and following parts matters. Load sign determines drive direction.

| Configuration | One row | How to use it |
| --- | --- | --- |
| `assembly_parts` | One of 44 bond-preserving variants on each of S8 and S16 | Read coordinates in Å and zero-based edges. Negative source indices mark new H atoms. Cap pairs index the retained and removed neighbors in the source part. |
| `assembly_prompts` | A single request with a center measurement | Supply only `prompt` and the five groups in `legal_codes` to the policy. Training targets are five strings, including leading zeros. All other targets are null. |
| `assembly_scores` | One comparison option for one supervised request | Join on `request_id` and choose the best utility, breaking ties in favor of the earliest candidate. Six requests share a sampling window. |
| `assembly_motion` | One condition of a proposed assembly | Use `window_id` and `candidate` to recover the measured trajectory summary behind each training comparison. The physical table records the first objective and support setting. The comparison table holds the other ratings. |

In the motion table, spacing and axial offset already include the operating error. The two start columns specify the actual driver and follower tooth indices relative to the zero mesh. Start the driver at its index times the driver's tooth period. Start the follower at π plus its period times the sum of 0.5, its index and the measured initial phase. Angles are radians. A run that cannot seat has no measured phase. Treat inaccurate or failed motion as zero credit in unconditional delivery.

<!-- include: provenance/assembly.json -->
In a full snapshot, `play` records four sampled matches for each request in each one-based league epoch. Join on request, epoch and challenge, then use the opponent field to find the other candidate. Each pair receives opposite returns. Validation includes stage names and epoch zero. The seven test methods share operating cases. The two methods ending in `_uncut` hold the proposed mount fixed while removing the edits. Exact repeated programs within a challenge can reuse a physical result. The held-out S16–S8 transfer order uses familiar components. Check availability and procedure in [the study manifest](provenance/assembly.json) when present.

<!-- include: assembly_motion -->
With nanoLLM installed, `atompile pair ./atompile ./sample --split test --row 125` reconstructs the measured starting arrangement from `assembly_motion` and `assembly_parts`. It writes XYZ, V3000, indexed covalent bonds, initial contact forces and the source record. The initial phase comes from a seating calculation. To build a geometry **before** that calculation, use `--table assembly_prompts --split train --row 0 --codes 000 100 204 303 400`. Do not feed recorded equilibrium or failure information to a policy choosing its first design.

<!-- include: assembly_edits -->
### Correcting how often the teacher shows a tooth cut

Both of these tables are test only. `panel=original` uses the 96 earlier operating windows where we noticed an advantage for adjusted self-play. `panel=fresh` uses 128 new ones from the whole-program test, with different speeds and loads. Use that panel for the planned comparison. Join on `request_id` to `assembly_prompts` for the original panel and `library_prompts` for the fresh one. Both use the five unconstrained fields of the original assembly model. Neither changes its weights. A row with `policy=self_play` uses the alternative checkpoint from that experiment. The main assembly release keeps the supervised checkpoint.

- `assembly_edit_fields` contains 448 policy responses. For each group, `logp` gives natural log probabilities in `legal_codes` order. `original` takes the largest value in each field. `adjusted` divides the joint probability of the two edit fields by an estimate of their frequency in the teacher's proposals. With menus of size `n` and `m`, the estimate for edits `i,j` is `(20/(n*m) + 4*(i==0)/m + 4*(j==0)/n + 4*(i==0 and j==0))/32`. `uniform` draws the same pair of random cuts for both checkpoints. All three methods keep the last three fields from their own original choice.
- `assembly_edits` gives four challenge measurements for each policy and rule, totaling 5,376 rows. Join the two tables on `panel`, `request_id` and `policy`. Filter by `rule`, average delivered work fraction over **all** trials with failures set to zero, and pair results by request. A repeated program has a row for each method that picked it. Count measurements once per request, `codes` and `challenge` for physical totals. The independent controls in `assembly_motion` or `library_motion` are repetitions of these same conditions.

The forecasts and outcome records in `provenance/edits/` let you reselect every program and check the physics scores. They include the held-out outcomes and should stay out of training and validation.

<!-- include: library_prompts -->
### Whole gear programs

The four `library_*` tables reuse the standalone parts in `assembly_parts`. Each five-code program specifies a driver edit, follower edit, spacing, axial offset and follower registration in that order. The six training objectives for a window share the same 16 possible programs. Entry zero is the uncut pair at the requested center. The later entries come from a coverage search over 64 distinct training nominations. Their span and axial targets are projected into the requested mounting range. Index 1 can describe different programs on different meshes or mounts.

| Configuration | Contents and joins |
| --- | --- |
| `library_prompts` | Read `prompt`, `legal_codes` and `programs` as inputs. Use `target_index`, `target` and `target_utility` for supervised training only. The target maximizes the robust score across three motions. |
| `library_scores` | Join on split, `request_id` and zero-based `candidate`. Use the play partition as a reward table. Keep validation and test scores and policy choices hidden during training. Test can contain additional programs from the two unrestricted controls. The `in_library` flag distinguishes them. |
| `library_motion` | One physical measurement per program and challenge. Join on split, `window_id` and `candidate`. Filter out `method=nomination` when looking up final programs. Nominations have their own numbering and stress draws. The physical training rows use the delivery objective at 6 nN. Other objectives reuse those motions with their own scores. |
| `library_games` | Observed paired choices in the play split. Within a request and zero-based `epoch`, `duel` runs from 0 to 15. A `rival_epoch` of −1 indicates the current policy. Otherwise it identifies the frozen policy at the beginning of that epoch. Join both indices to `library_scores`. |

For each challenge, unsuccessful trajectories keep their failure penalties. The robust return is ¼ of nominal utility plus ¼ of mean utility plus ½ of the lowest utility. With difference `d` between two robust returns, the left payoff is `0.5 * (sign(d) + tanh(3*d))`. The right payoff is its negative. Multiple games with the same program share the underlying simulations. They provide repeated policy samples.

Training, play and validation reuse the earlier five-field prompts with new measurements and targets. The test windows are new and use different signed loads and periods. Keep all measurements of a window together. S16–S8 reflects a reversal rule for a familiar pair. Do not interpret it as a test of wholly new parts. When present, `provenance/library/` contains the saved menu, projected test input, settings, evaluation and selection receipts. The raw test input carries a placeholder answer.

<!-- include: powered_prompts -->
### The same designs under constant torque

The four `powered_*` configurations let you test what happens when the motor cannot supply whatever torque it takes to maintain a fixed speed. The input now sees constant torque. The output can move along the line between the shafts, against a 100 N/m spring with a damping ratio of 0.3. Both rotors are rigid. The load is viscous. Keep the earlier `library_*` and new `powered_*` rows for a given operating window in the same split.

| Table | Rows and keys |
| --- | --- |
| `powered_prompts` | 7,880 questions with the same text, initial measurement and menu as `library_prompts`. Only train has labels. The highest robust score under torque sets the label. |
| `powered_scores` | 126,080 measured utilities. Join by split, `request_id` and zero-based `candidate`. In test, `chosen_by` lists policies that picked the program. The prescribed policy is the earlier library model. |
| `powered_games` | 98,304 actual training duels. The proposal and rival indices refer to the same observation. An epoch of −1 in `rival_epoch` denotes a sample from the current model. |
| `powered_motion` | 76,288 measured runs. Join by split, `window_id`, `candidate`, `challenge` and `refined`. Challenges 0–3 are nominal, misaligned, overloaded and reversed from rest. Train and play use 0 and 3. Filter out `refined` when estimating the main test results. |

Physical training measurements apply to six combinations of support and goal. Their raw verdicts use 6 nN. A different support limit changes the verdict when peak reaction exceeds that limit. The remaining requirements use actual speed, travel, phase, clearance and energy balance. For each challenge `credit` is useful work divided by the nominal target work, capped at one and zeroed for a failed run. `delivery_fraction` divides by positive motor work plus net depletion of stored energy. Guide damping is an energy loss. Both values differ from the robust utility used for training. For each split use the targeted labels in `powered_scores` for policy learning.

Positions are in Å, angles in turns or radians as labeled, loads in pN nm, reaction in nN, times in ps and energy in eV. `pitches` is a duration in nominal pitch periods. Actual rotation can be shorter if the motor stalls. `driver_start` and `follower_start` include the prescribed shift. The archived operating windows, field scores, contracts and compressed blocks in `provenance/powered/` allow replay of selection and work accounting. The test rows use the same 128 requests as the fresh tooth panel. Treat re-evaluations of a design as paired observations.

<!-- include: * -->
## Selection, rights and limitations

Across the project, selection favors machine elements and specified carbon, crystal, density and lattice studies. Large background datasets use a fixed hash sample. This mixture is unsuitable for inferring natural material prevalence. Calculations come from multiple methods with different errors. Force labels can depend on atoms outside a language task’s truncated neighborhood.

<!-- include: provenance/catalog.json provenance/objects.csv provenance/Diamond_Machine_Parts.LICENSE -->
Review [source credits and licenses](provenance/catalog.json), [the pinned object list](provenance/objects.csv) and [Tom Moore’s notice](provenance/Diamond_Machine_Parts.LICENSE). Cite each upstream study you use. The source licenses remain applicable to the corresponding portions. Processing includes subsetting, unit normalization, additional measurements, grouped splits and derived tasks. No blanket license is asserted for new material in this private candidate.

<!-- include: mobile_topology -->
### Optional flexible motion

These four configurations use a single `diagnostic` split. The manual and single-beam studies compare an edited machine with its intact control at the same mounting. Their short intervals target a rigid contact spike or collision in the control. These cases are outside the independent model benchmark. Join all tables by `study`, `design` and `pair_sha256`. Join scalar and vector measurements by `plan`, `stage` and `step` within each assembly. Files named `provenance/mobile-*.json` record the integration and relaxation settings, source identities, force checks and paired summaries. For `search` and `opened` use the numeric edit IDs and actual mounting coordinates. These two studies share the same machines and rigid trajectories. The second tests a different initial relaxation before the two matched thermal trials. Count each rigid observation only once. The five string tokens in `program` apply to standalone rotors in the manual and policy studies.

The `fast` and `collision` studies use the tip-cut candidate at 79.75 Å spacing, +6 Å offset and registration zero. Here `driver_edit` and `follower_edit` are surface-row masks, 12 and 963 for the edited pair and zero for both intact rotors. The first study uses the fastest screened pitch time at which both rigid trajectories finished with a verified work balance, 54 ps per tooth. The second uses 39 ps and ends at the intact rigid model's collision stop. These simulations start from separately relaxed and heated poses. They are not continuations of a thermal trajectory lasting hundreds of picoseconds.

The `policy-model` and `policy-uniform` studies compare two independently selected pairs, one from each 131-call search on the same brief. Both machines appear in both windows. The study name identifies the rigid peak that fixed the window. The design name identifies the machine being measured. Keep each mounting and its actual incoming speed intact. The two windows reuse the same rigid trajectories. Count each trained policy and each underlying design only once.

- `mobile_topology` has one row per design. It stores the bodies, initial rigid clip, relaxed coordinates, elements, bushing and support masks, original site mapping and edges. The driver comes first. The `source_index` field uses the local order of each rotor. The `reference_index` field indexes the actual CAD record identified by the driver or follower ID. In the search study this is the complete beam assembly. Appended H sites have index −1. In append order their cap bonds refer to the retained and removed endpoints in each of these two index systems. The edge list indexes the exported combined system. All indices start at zero.
- `rigid_control` contains the full rigid trajectory on the original clock. Angles are radians. The starting time in the topology table selects a local interval for flexible simulation.
- `mobile_frames` gives positions in Å, velocities in Å/ps and internal force-field forces in eV/Å every 0.1 ps. Support velocities represent their constrained motion. Drive and load forces are external. The first frame of each stage has no preceding checkpoint. Full precision is retained.
- In each frame, `extended_bond_ids` indexes rows of `bond_index` outside the original distance cutoffs (C–C ≥ 2.0 Å, C–H ≥ 1.8 Å). Read the corresponding `extended_lengths_angstrom` in order. `nearby_ch` contains [H, C] site indices for non-parent pairs below 1.8 Å, with separations in `nearby_ch_angstrom`. The cutoff is a geometric diagnostic. A close pair can occur in the absence of a bond and a sampled extension does not establish permanent rupture.
- `mobile_steps` gives energies and work in eV and angular speeds in radians/ps at every integration step. Stage time starts at zero. During `bath` the clamps stay at rest and temperature uses all mobile velocities. During `driven` the bath is absent and temperature removes the best rigid rotation of each mobile group. The two driven angles measure boundary rotation relative to the start. Reaction is the net force magnitude on the follower, in nN. Support force covers only the constrained follower sites. Inapplicable fields are null.

The flexible model uses AIREBO. It begins from an independently relaxed pose with either a cold or thermally prepared internal state, then adds the measured incoming rotation. It does not replay the whole prior motion with mobile atoms. Do not infer steady-state efficiency, durability or failure probability from this interval.

<!-- include: endurance -->
### Optional integration sensitivity

`endurance` repeats the same 48 measured conditions per design as `tooth_study/evaluation`. Join by arm and challenge. The `half` and `quarter` splits request the original 16 pitches at 0.005 and 0.0025 ps. The first eight half-step trials per design also occur in `tooth_study/refinement`. The `ten_turns` split requests 160 pitches at 0.005 ps. Use `provenance/endurance.json` for comparisons. These extra measurements were introduced after observing numerical sensitivity. Keep the original and repeated scenarios together.

<!-- include: mount_game -->
### Optional load and alignment game

`mount_game` uses the same `rotor_edits` as `tooth_study`. Join by driver and follower edit. Within the game, `program_id` indexes `programs` in `provenance/mount_game.json` across all three splits. Each unique machine has one row per condition. Policies can share machines. Look up their programs in `decision.choices`. For the portfolio use `decision.portfolio.arms` and the corresponding weights. The `energy_index` in a policy summary is local to that split's energy array.

- `development` contains the complete finite game on 94 programs. `stratum` is −1 for the nominal point and 0 through 11 for the signed load and two signs of mounting error in the split's `regimes`. Pair machines on `split` and `challenge`. `credit` equals zero for any inadmissible outcome and the delivery fraction capped at one otherwise.
- `evaluation` and `transfer` measure the locked selections on fresh conditions. These splits share the nominal measurement at challenge zero. Transfer changes both loads and speeds. No new rotor family appears.

To score a distribution over machines, take its weighted credit at each condition, then compute 15% nominal plus 50% uniform stress mean plus 35% lowest group mean. The experiment followed the original tournament. Its evaluation applies to these selections and conditions only.

<!-- include: gear_confirmation -->
### Optional crossover confirmation

`gear_confirmation` compares eight fixed combinations of rotor edits and placements in `confirm`. The candidate `mix1` was chosen after inspecting the previous game. These fresh load and speed combinations were reserved for the follow-up. Compare `mix1` with `trim_league` using its pass rate over 192 stresses. The two crossover designs swap their driver edits while keeping follower edit 59. Two controls use intact rotors on the same mountings.

A row contains a whole trajectory summary. Join on driver and follower edit IDs to obtain the two rotors. Pair programs and match across splits by `challenge`. Zero is nominal. In `refine` and `long` four designs repeat 48 cases and the nominal point using a smaller timestep and a longer trajectory respectively. Those repeats are paired observations. `provenance/gear_confirmation.json` gives the entire grid, source hashes and paired statistics.

<!-- include: surface_rows -->
### Expanded tooth shapes and speed comparisons

`surface_rows` contains the 187 accepted shapes on each of the S8 driver and S16 follower. It uses the same fields as `rotor_edits`, with **different edit numbers**. Here `edit` is a decimal bit mask of surface rows. Use `operations` for the corresponding names. See `library.original` in `provenance/row_search.json` for the mapping from the older numbers to masks. These masks also identify rotors in `row_search` and `row_holdout`. Use both rotor role and mask for the join.

`row_search` covers four development stages. Each `survey` program substitutes at most one rotor. Its episode utility is mean delivery with failures assigned zero. In `training` join by arm, epoch, episode and challenge. Even episodes are incumbents and the following odd episodes are challengers. The two contestants share the same mutation label and operation probability. `match_return` is signed for each competitor and `selected` records survival. In `qualification` and `selection` this flag marks advancement and final selection. For the non-survey stages `episode_utility` includes a worst-speed contribution. The nominal condition is separate in both selection stages. The timestep column is a maximum, rounded down in simulation to end exactly on the specified duration.

`row_holdout` uses different loads. Its primary endpoint is pass fraction at 21 through 33 ps per pitch in `confirm`, excluding nominal challenge zero. `credit` is delivery clipped to one on a pass and zero for all failures. Use `challenge` to pair machines, including the shorter-step and longer-duration repeats. Two policies can select the same program. Identical programs use one simulation and appear under each policy name for paired analysis. See `report.distinct_runs` in the provenance file for physical run counts. All stages reuse the same gear family.

<!-- include: load_steps -->
### Loads that change during operation

`load_steps` tests eight fixed S8–S16 transmissions on 48 installations. Each pair of `design` and `case` at `regular` resolution has three load orders. One stays at ±900 pN nm. The other two change magnitude twice, returning to 900 on the last turn. The signed values in `schedule.loads` specify viscous torque at the target speed, one setting per driver revolution. The direction is fixed throughout one trial. Twelve installations also have `refine` runs at half step. Keep the three profiles together when resampling and separate the numerical repeats.

The first two numbers in `program` specify the two edits. For `source=beam` the last three numbers give spacing in Å, axial offset in Å and registration. For `source=standalone` they are three discrete choices for the fixed assembly request. Read `span_angstrom`, `axial_angstrom` and `clock` for the actual perturbed installation. `blocks` gives each attempted turn, its initial and final states, and the step of peak reaction. Endpoints contain cumulative `load_work_ev`. Turn metrics use only the differences. A pass requires both the full trajectory and every turn to meet the mechanical and work criteria. `credit` is the whole-run delivery capped at one on a pass and zero otherwise. See `provenance/load-steps.json` for the selections, code hashes, perturbations and paired analysis.

<!-- include: motor_response -->
### Constant input torque

The diagnostic table `motor_response` compares the eight fixed pairs across 96 shared installations. For `source=assembly` use `assembly_parts`. For `source=speed` use `surface_rows`. Match `driver_edit` to the S8 rotor and `follower_edit` to the S16 rotor. The span and axial position in Å include installation errors. The driver starts at `driver_start` pitches. The follower starts at half a turn plus `0.5 + clock + initial_phase_teeth` follower pitches. Its `clock` already includes the negative of the driver's initial offset.

Each `case` has two constant-torque trials, `warm` with both shafts in motion and `rest` from stationary engagement. `prescribed` supplies a matched warm control with a prescribed input speed. Torque is in pN nm. `load_pn_nm` is the requested signed torque at nominal speed. The resisting force depends on actual output speed. `applied_torque_pn_nm` is null on prescribed trials. Measured peak motor torque and RMS torque are present for those controls when seated. Use only `regular` for primary counts. The `refine` subset halves the time step on 24 installations. A row covers a fixed duration in nominal pitch times or the interval to failure.

`throughput` and `late_throughput` measure signed output displacement relative to the target over the whole elapsed interval and its second half. `delivery_fraction` accounts for depletion of stored energy. `work_vs_ideal` measures load work relative to the ideal over the full planned interval. `credit` caps that result at one and sets failures to zero. A passive stall can retain its initial alignment. The speed checks guard against credit for this. Keep the two constant-torque starts paired when resampling. `provenance/torque.json` records the exact designs, operating conditions and paired contrasts.

<!-- include: radial_support -->
### Passive shaft support

`radial_support` uses the same 96 installations and eight programs as `motor_response`. Join `design`, `case` and `resolution` to the `prescribed` condition there. The `motor_block_sha256` value must equal the motor table's `block_sha256`. This is a sensitivity study. Keep all versions of one installation together.

The `support` column names the spring in N/m or a repeated locked-shaft calculation called `check`. The output axle can move toward or away from the input axle against the spring and a damper. Travel relative to the unloaded span is in Å. `mount_heat_ev` is lost at the guide. `load_work_ev` alone is useful output. Add the changes in contact, spring, rotational and translational energy to these two registers to reconstruct net input work within the reported integration error.

Use the ratio, clearance, phase, energy and support limits of the original full cycles and reject a travel beyond 1.5 Å. Credit is the fraction of supplied work delivered on passing cases and zero on failures. The motor table also has speed and late throughput checks and a different credit. Recompute its prescribed control on the radial criteria before comparing. The damped mount is an idealized model with its own assumptions. The stiffness is a sensitivity parameter. The repeated checks and comparison appear in `provenance/radial.json`.

<!-- include: torque_support -->
### Combined motor and guide motion

`torque_support` lets both shafts accelerate while the output shaft slides on a 100 N/m spring. Compare each observation to `motor_response` using `design`, `case`, `resolution` and `condition`. For the warm starts also compare the `prescribed` motor control and `support="100"` in `radial_support` on the same first three keys. Exclude `clamped=true` from performance estimates. The 192 clamped rows repeat the earlier motor control through the new kernel on starting tooth zero. The remaining 1,920 are warm and stationary starts including 384 step refinements.

The energy audit includes changes in both rotational kinetic energies, the contact, the spring and the translating follower. Heat in the support is a loss. The useful work, acceptance rules and credit match the constant torque study. The columns with `final_` and `halfway_` allow reconstruction of the kinetic changes, spring energy and speed in the second half. Angles recorded in turns are relative to the initial pose. For launch failures, performance fields are null and credit is zero. Use these rows for diagnosis on the original eight machines. All four support and actuation combinations share the same mounting errors.

<!-- include: large_parts -->
### The 32-tooth follower

`large_parts` supplies four complete atom graphs. Join `large_cycles.driver_edit` to `edit` on rotor S16 and `follower_edit` to `edit` on rotor S32. The positions are in Å before reorientation. The zero-based `bond_index` addresses the edited rotor. `retained` identifies original indices in order, followed by one new hydrogen per `cap_edges` entry. Its two indices identify the original retained and deleted carbon.

All eight designs use the same 32 installations at five rates for 32 pitches each. The `start` is measured in driver tooth pitches, `clock` already includes the corresponding follower offset, and the span and axial coordinates include the prescribed errors. Use `setup` to pair all comparisons. The 320 fine-step repeats are numerical controls on eight of the original setups. `credit` equals the delivered fraction for a pass and zero otherwise. The mounts and edits were chosen from an exploratory search, so use [this study](provenance/large/manifest.json) for diagnostics. Keep it separate from tests of the placement model.

<!-- include: long_drive -->
### Three turns without resetting the gears

`long_drive` uses the same four rotor graphs in a [separate study](provenance/long-drive/recipe.json). The 64 fresh setups use the even starting pitches. Match only within this table on `setup` and `mode`. The main comparison uses `warm`. Sixteen setups also appear at half the time step and with a one-pitch-time acceleration from rest, as modes `half` and `cold`.

One row follows a single run up to three consecutive output turns. `whole` and `cycles` describe the full motion and individual turns. Peak steps are relative to the start of the relevant interval. `samples` uses absolute steps, elapsed ps, unwrapped angles in radians, angular velocity in rad/ps, phase in output pitches, energies and torques in eV, dimensionless closest distance, contact force in nN and cumulative load work in eV. It includes both endpoints, each cycle’s peak force and regular 15 ps samples. Use the supplied integrated work, since the samples omit most time steps. Failed launches have no samples, a null whole-motion summary and zero credit. A pass requires the whole motion **and every turn** to pass.

<!-- include: large_motor -->
### Maintaining speed with a constant input torque

`large_motor` holds 384 matched diagnostic records. Join to `long_drive` by `design`, `setup` and `mode`. Check `prescribed_sha256` against the parent row's `sha256`. The inputs use the same atom graphs, initial teeth, signed reference loads, displacements and diameter multipliers. The motor applies half the signed reference torque. The output can travel on a 100 N/m guide. The interval lasts 14.4 ns unless integration stops early. In the `cold` condition both shafts start at rest and there is no externally imposed acceleration.

`target_turns` gives the ideal magnitude of output rotation. Use the signed `follower_turns` for actual motion. A completed interval can include a stalled machine. `failures` and `admissible` apply the steady-motor gates including late speed. The main `credit` is capped load work relative to ideal work, with failures at zero. The prescribed study used delivery as credit. Compare their pass flags and raw physical metrics before combining scores.

`samples` contains every tenth of a nominal tooth period, the midpoint and endpoint of the actual trace and samples at the extrema used by the checks. Each sample includes shaft angles and speeds, guide displacement and velocity, cumulative mount heat and load work, forces and torques. Add `travel_angstrom` to the row's initial `span_angstrom`. The samples are too sparse to reconstruct every force spike by interpolation. Use the stored extrema and the [validation record](provenance/large-motor/manifest.json).

<!-- include: shaft_motion -->
### Exchanging the motor and the load

`shaft_motion` contains the 480 matched trials in `diagnostic` and eight reference simulations in `development`. Join the latter only to `shaft_loads` by `trial_id`. Use the same `installation` and `mode` to compare designs and drive orders. The signed load is specified at the follower. Swapping the shafts reverses the sign and scales the reference torque to preserve the target work. `credit` is zero for a failure, otherwise the fraction delivered capped at one. The [study receipt](provenance/shaft/backdrive.json) reports paired contrasts. These are rigid-shaft diagnostics.

To recover coordinates, read each transform in order. Select the corresponding `assembly_parts` row by `part` and numeric `edit`. Apply `positions_angstrom @ rotation.T + translation_angstrom`. Then rotate around z by `drive_rad` on the input or `output_rad` on the follower. For a static request use `initial_angles_rad`. Translate only the follower by `[span_angstrom, 0, axial_angstrom]`. Concatenate atoms and offset each bond by the previous atom count. The reaction in nN is the norm of the vector sum of `lower_nn` and `upper_nn`. The latter is empty on single-track runs. The table preserves every step through completion or collision.

<!-- include: idler_motion -->
### A shared idler

`idler_motion` measures one coupled S8–S16–S16 transmission. Use the S8 and S16 entries in `assembly_parts` to recover each edited geometry. The three cuts come first in `program`, followed by spacing index, axial index and registration for each of the two links. The actual disturbed center distances and axial offsets in Å are already in the row. The middle rotor is shared. Its angles, velocities and mass must be counted once.

Use `train` for the 12 proposal rounds. Group by arm, seed, epoch and duel. A side’s payoff repeats on its three conditions and is the negative of its opponent's. The same nominal condition is used across proposals. These matches train a nine-field policy initialized from fixed model outputs or uniform sampling. The model itself was fitted earlier on pairs. `validation` holds qualification and full-cycle selection. In `test` use the stage named `test` for independent comparisons, with `refine` and `endurance` as repeat measurements. Different stages can test the same program and condition. Preserve failed proposals.

`ratio_fractions` compares idler and output travel to their respective targets. The three `phase_peaks` are input mesh, output mesh and end-to-end error in teeth. Read `reaction_peaks_nn` in driver, idler, output order. The maximum on the idler uses the vector sum at each step. `credit` is zero on a failed trajectory and equals delivery capped at one otherwise. For the exact inputs, conditions and model provenance see `provenance/idler/`.

<!-- include: interface_forces -->
### Optional local force comparisons

The interface configurations use the `diagnostic` split. They come from the intact control of the S8–S16 transmission at 691 ps, immediately after relaxation. `damped` links to the `search` mobile study and `opened` to `opened`. Join on the parent hashes in `provenance/interface-checks.json`. These contacts were selected because a nearby edge had crossed a distance cutoff.

- `interface_forces` gives fixed nonperiodic C/H fragments, termination, geometry, force vectors, method settings and central projections. The ordered `center` contains the local indices of H, its rim carbon and the bushing carbon. `source_ids` maps the original sites to zero-based full-machine indices. Additional H atoms follow in `cap_edges` order. Each pair in this field names the retained and omitted carbon in the full machine. `bond_index` uses local indices. The projection direction points from the bushing C toward H. `full_airebo_h_ev_a` always comes from the whole machine. `central_ev_a` gives an independent finite energy difference where available.
- `interface_scans` contains 51 fixed-geometry displacements per AIREBO or GFN2-xTB profile. Where included, the PBE-D3(BJ) profiles give 11 fixed displacements for the 30- and 57-atom fragments. The zero displacement reuses the corresponding force record. The other points have independent electronic gradients. Join using `fragment`, `method` and `input_sha256`. Replace just the first center atom's position with `h_position_angstrom`. A positive displacement increases the bushing separation. Each energy difference is relative to that method and fragment at zero displacement.
<!-- include: interface_predictions -->
- Optional `interface_predictions` has one row per member of the four-model [AIMNet2 ensemble](https://huggingface.co/isayevlab/aimnet2-wb97m-d3) and fragment. Match the positions using `fragment` and `input_sha256`. The complete `force_ev_a` array is at zero displacement. The vectors of offsets, relative energies and projected H forces share an index. `provenance/interface-ensemble.json` gives the checkpoint hashes and comparisons to the PBE-D3(BJ) profile.

<!-- include: interface_fermi -->
- Optional `interface_fermi` stores 12 fixed fragments with 300 K electron occupations and one 3,000 K control. The nuclei are fixed. Join on `fragment` and `input_sha256`. Use `electronic_kelvin` to distinguish the repeat. Each force matrix includes the hydrogen caps. `central_ev_a` is the negative central difference of the free energy along `direction`. `internal_slope_ev_a` uses the same sign with the internal energy. The step is 0.002 Å. The integer-occupation reference is absent for the 115-site shell. `provenance/thermal/` includes all three numerical records per geometry with occupancies, iteration histories and digests of the unbundled density matrices.

<!-- include: interface_forces -->
Compare forces on common geometries, and energy differences within a method and composition. The shells have different boundaries. These calculations depend on the caps and assume a neutral singlet for the electronic methods. The 1D scans constrain all other degrees of freedom. They cannot establish the electronic ground state, a reaction barrier or a service lifetime.

<!-- include: contact_steps -->
- `contact_steps` stores 3,072 GFN2-xTB single-atom energy changes at 0.005 and 0.025 Å. For each original site of a 57-atom fragment, apply `step_angstrom * direction` to the atom at zero-based `center`, leaving every other site fixed. `frame` is either `file` for the XYZ axes or `local` for axes tied to the neighbors. Join with `interface_forces` by `input_sha256`. Each `change_ev` is relative to `origin_ev`. Positive changes cost energy.
<!-- include: contacts_local -->
- `contacts_local` and `contacts_file` contain the corresponding PBE force questions. These diagnostic files use the model's `test` row format. Match their `object` to `input_sha256` and their first `source_rows` entry to `center`. The correct signed force component need not give the lowest finite-step energy on another surface.

<!-- include: provenance/science-sources.csv -->
### Sources used in training

In a complete release, [science sources](provenance/science-sources.csv) gives one row per collection with upstream credit and source revision. The `aligned_` columns describe the corrected pool available for reuse. The `trial_train` and `continuation_train` columns count selected placement questions. The `force_train` and `force_play` columns describe additional local-force inputs. Count one question per scientific example regardless of epochs or opponents. A question can use more than one source row. The `fit_sites` column counts all atoms in distinct underlying geometries for that source. Many of those atoms are outside the model's prompt.

Read the [global counts and overlap checks](provenance/science-sources.json) for deduplicated totals. The coordinate key uses ordered species, float32 positions, cell and periodicity. It preserves translations and site order. Each entry of `coordinate_aliases` maps a geometry stored at multiple addresses to its question IDs and partitions. Check the methods before treating any labels at a common geometry as interchangeable.

<!-- include: force_frames -->
### Optional paired force questions

`force_frames` contains a full source frame with coordinates, cell and reference forces for every question pair. Join `id` to `force_local` and `cartesian_id` to `force_cartesian`. Only the prompt goes to the policy. In the local format, multiply the selected signed one-hot row vector by `local_to_file` from the JSON `details` field to recover the unit move in the frame's native coordinates. The six `alignment` values are direction cosines with the target force, ordered A through F. A and B denote positive and negative x, C and D positive and negative y, E and F positive and negative z. The Cartesian parent uses the independent signed permutation in `basis`, so undo it with its transpose.

The Cartesian examples also occur in `tasks`. Count the two views as a single measurement. The `play` split has its own source rows within the training compositions, retaining `train` in the internal split column. The frame inventory excludes exact source rows used by the primary science mixture. The distribution favors C and H centers and force-bearing structures. The generator excludes environments that lack two unambiguous local axes. Sampling and file hashes are recorded in `provenance/direction/`.

<!-- include: reducer_prompts -->
### Four-to-one transfer

The `reducer_*` configurations test the S8 driver with a 32-tooth follower at one fixed mount per request. They share the assembly program codes. This combination, the 4:1 reduction and the requested pitch times are outside the designer's training distribution. The eight graphs in `reducer_parts` use the assembly reference schema. Match `part` and `edit`. All other reducer tables are held out. Do not include them in a training set for this task.

- `reducer_prompts` gives the 64 two-pitch observations and the 16 legal choices per request. No training labels are supplied. Only the reference-status field and the prompt refer to the initial observation.
- `reducer_scores` links each `request_id` and `candidate` to four-condition mean work credit. The score table contains model choices and may leak the comparison. Use it only for evaluation.
- `reducer_motion` contains 4,096 full tests at 20 fs and 1,024 repeats at 10 fs. Join on `request_id` and `candidate`. Within this group `challenge` 0 through 3 denotes nominal, perturbed, overloaded and reverse-from-rest operation. Filter `refined=false` for the primary comparison. Work credit is the delivered load work divided by ideal work for one output turn, capped at one and set to zero on failure. Each measurement includes the checks that failed. Missing responses to unseated starts are null.

**Every recorded program scored zero.** Of 4,096 primary trials, 4,030 reached the end, 54 slipped and 12 could not seat. Every seated trial missed the second-half speed requirement. The best completed trial achieved 69.96% of the target rotation, below the 80% minimum. All 1,024 repeats failed too. Use the motion columns to study why these designs fail. This menu cannot distinguish policies by work credit.

The 4:1 transfer evaluation uses an applied torque of one quarter of the signed reference load with a translating 100 N/m support. The provenance folder contains the protocol, recorded observations, adapter receipts, sealed predictions and the compressed simulation records.

<!-- include: commission_prompts -->
### Adjust a known steady motor

The commissioning data concern the S16–S32 installation in `large_motor`. A prior comparison motivated this follow-up. Use these configurations to study adjustments on the known pair. Exclude them when evaluating unseen rotors or the original 4:1 transfer.

- `commission_prompts` holds 320 short readings and the allowed replies. Use `prompt` alone for inference. Only training rows with different measured utilities have an `answer`. For each of the three digits count from zero. Add −0.4, 0 or +0.4 Å to the spacing, add −1.5, 0 or +1.5 Å to the axial offset, then use the stock or relieved follower. `111` leaves the reference installation alone.
- `commission_motion` holds 6,656 measurements. Join on `split` and `setup`. Match `observation_sha256` with the `sha256` of the eight-pitch `read` row. `warm` runs each candidate for 32 nominal pitches in train, play and validation, and for 96 in test. `half` and `cold` are paired test repeats. The recorded starting tooth and contact multiplier are privileged simulator inputs. Hide them and all candidate outcomes from a policy. Find coordinates and bonds in `large_parts` by rotor and edit.
- `commission_duels` holds 12,288 games over 96 training installations in `play`. The left side learns. Opponent −1 samples the current policy, 0 samples the selected pre-league policy and a positive integer samples that earlier league epoch. The two sides can choose the same action. The signed reward combines the result and the margin in utility.

Inspect the [plan and held-out installations](provenance/commission/recipe.json), [validation curve](provenance/commission/fit.json), [locked predictions](provenance/commission/sealed.json) and [paired test](provenance/commission/report.json). The same physical installation recurs across alternatives and numeric checks. Split and resample whole installations within signed load.

<!-- include: md22_sequence -->
## MD22 frame order and local forces

Use `md22_sequence` in `audit` to recover the order of the buckyball catcher and the double-walled nanotube. Join a record to the `frames` audit table using `source`, `object` and `source_row`, or join to the geometry index on `lock_id` and `frame_row`. Check `geometry_sha256`. The numerical MD22 index is `frame`. The tube also shares this index with the `md22` potential comparison.

For pairs of adjacent frame numbers, `delta_energy_ev` is the change in the labeled total energy. `estimated_delta_ev` is the negative of the summed work of the average endpoint forces. The residual is actual minus estimated in eV. `max_step_angstrom` and `rms_step_angstrom` give the maximum and root mean square site displacement in Å. The final frame has null interval fields. Intervals are adjacent **records**. No elapsed time or velocity is inferred.

`md22_direction` holds four local direction choices for each of 1,024 sites sampled without force information. Join on `source` and `frame`. `center` is the zero-based site. Each row of `local_to_file` is a unit axis expressed in the original coordinates. `alignment` follows +x, −x, +y, −y, +z, −z in local coordinates, corresponding to A through F. `away` chooses B, `radial` is a regression control and `placement` and `force` are two frozen adapters. Their probability vectors condition on those six letters. The two `legal_mass` fields report the corresponding unconstrained probabilities of producing any of those letters. Keep the whole trajectories out of training. See [the protocol](provenance/md22-motion/plan.json) and [paired results](provenance/md22-motion/report.json).
