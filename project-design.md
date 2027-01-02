# Atomic machine design

## Research question

Given dimensions, load, allowable mounting error and a goal, can a model propose an efficient assembly in fewer simulator calls than an engineer’s rule or a search over the same design space? Does training against other versions of itself improve performance under perturbations?

The intended output is geometry with a measured response. Code generation was the focus of the earlier project, preserved at `archive/lammps-v0.2`. The replacement separates atom-level evidence, a physics environment and the trained designer. Each can be used independently.

### Would an optimized machine still look like a familiar gear?

Moore’s [diamond machine parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3) give us a starting point and an engineering control. The motivation for the project is to find out what changes when a designer can work at atomic scale without having to reproduce the square edges, repeated teeth or solid bodies of familiar machinery. A part might evolve an irregular contact surface, a hollow interior or a pattern of ribs. It might also recover a regular shape because it must transmit a load at every angle. Let the measurements decide.

A useful first comparison would hold the shafts, material, target ratio, load, speed, environment, input energy and search budget fixed. Test three levels of design freedom.

1. Tune the mounting of the original pair.
2. Let the designer change a tooth profile while repeating it around the rim.
3. Allow independent edits around the rim and through the body. Keep the interfaces fixed. Permit a population of variants to evolve by adding, removing and moving bonded groups, with a learned proposer and ordinary search competing under the same rules.

The free search can always submit a conventional part. Give **no points for looking unusual**. Keep each passing design unless another carries at least as much load at equal or lower mass and improves on one of those measures. Compare with and without the extra freedom at each budget. For any surprising shape, put back the missing material or restore symmetry one edit at a time and measure what the change actually bought.

[Restoring individual teeth](docs/restore-symmetry.md) tests this on the self-play gear from Eight Moves. It differs from the repeating wheel in six places. All 64 combinations of those edits keep mass, tooth count and shaft positions fixed. Compare the starting states that remain usable when each change is undone.

A broken symmetry also breaks a shortcut in the simulation. Test the entire repeat of the two rotors, including different initial registers and reverse starts. Reject disconnected fragments, invalid bonding and interfering parts. Recompute masses, centers of mass and inertias after every edit. Measure imbalance and shaft loads. A rigid body can make a very thin support appear unbeatable because it cannot bend or break. Require flexible tests with the intended supports and loads before crediting thin structures, elastic mechanisms or durability. The [Rebuild tooth choices](docs/rebuild.md#what-can-change) cover only a small part of this search space. The [first independently editable rim](docs/mixed-teeth.md) allows four cuts at each of sixteen positions while holding mass, diameter and thickness fixed.

The first interior experiments now let the design [remove sites without an opening template](docs/body-topology.md), [put material back at identical mass](docs/material-swaps.md) and [test eight positions around a flexible rim](docs/sectors.md). A selection from six new exchanges gives the language model some control over the body. [Regrow](docs/regrow.md) gives the designer 36 chances to change the same drawing. [Open Exchange](docs/open-exchange.md) lets it specify both ends of a trade from the exposed chains without seeing six preselected combinations. Growing an entirely new lattice remains open. A localized spring test still leaves contact, motion and material stability open.

## 1. AtomPile

The [catalog](sources/catalog.json) records authorship, upstream location, version, license, format and role. The [object lock](sources/objects.csv) includes URLs, exact byte counts and source checksums. Refresh it in scratch with `python scripts/lock_sources.py`. Review changes before using a new version. Source objects and accepted frames are different units of accounting.

| Layer | Where it lives | What survives |
| --- | --- | --- |
| Raw input | `.local/pile/raw` | Original files. Completed files have SHA-256 receipts. Range downloads must return the requested interval. |
| Physical views | `artifacts/atompile/frames` | Source and row ID, element numbers, positions, periodic cell, boundary flags, method and available labels |
| Other measurements | `density`, `population`, `phonons`, `orbitals`, `method_pairs` | Electron density probes, site charges, harmonic modes, frontier orbitals and paired calculations keyed back to their observations |
| Machines | `reference.parquet`, `gears`, `bearings` | CAD assemblies, connectivity, interaction fields, mechanical responses and load cases |
| Language tasks | `scripts/curriculum.py` | Questions with legal answers, source references, grouped splits and machine-readable supervision |

Use decimal gigabytes for download budgets. A full Git LFS object is verified against SHA-256. Zenodo and OC20 supply MD5. Caltech publishes multipart tags, recomputed with 5 MiB parts. Recompute SHA-256 before materializing a raw object and record hashes of the derived Parquet tables. Partial range samples are separate fixtures. The primary training pipeline ignores them. Stream archive members in bounded buffers without disk extraction or unpickling.

Coordinates use Å, total energy uses eV, forces use eV/Å and densities use electrons/Å³. Native stress sign and units vary by source. Keep the convention field and avoid pooling stress labels without a separate conversion. Energies are only compared within matched systems and methods. The Caltech density view checks the grid integral against valence and converts bohr-based quantities. LeMat charge grids use the physical cell volume. Preserve both charge analyses when estimating molecular site ordering. A partial charge depends on the chosen partition and is distinct from a local density.

Keep every structurally valid frame in the focused carbon, solid, lattice and density collections. Elsewhere retain structures composed solely of H, B, C, N, Si and Ge plus a stable one-in-64 background sample. OC20 uses a one-in-64 sample across trajectories with a stable block and row key. Decode all compressed blocks to count source frames. Validate vectors, sites, cells and label lengths. Report losses from sampling and rejected inputs separately.

Group reduced compositions globally before splitting questions so repeated structures, atom reorderings and supercells stay together. Drop prompts with conflicting labels or group assignments. Reserve the nanotube and host–guest MD22 trajectories and the graphene dispersion comparisons for checks. Readers do not presume statistical independence between simulations in related studies.

### Link an action to its atoms

A short program has meaning only with its drawings, numbering, installation and motor. In [the repair game](docs/data.md#follow-the-first-repair-from-prompt-to-launch), connect the prompt to the conditional probabilities of each number, the executed edit, the placed gears and the four launch results. Keep the original proposal separate from any later displacement or fallback. Retain a failed attempt even if no starting pose exists.

The [table guide](docs/data.md#find-a-table-before-downloading) describes each published configuration and split. The new editions share drawings, some early training rounds and a number of test installations. To count independent examples, [check their ancestry](docs/data.md#which-repair-examples-can-be-combined). To reproduce a claim, pin the manifest, join the launch keys and state which starts were included. A repeated trial ID may refer to one simulated trajectory scored in several comparisons.

## 2. Physics environment

### Bearings

Generate armchair and zigzag shafts with hydrogen-terminated rims. Pair each with feasible sleeve chiralities, lengths and axial registers. A rigid bearing scan uses 73 angular samples and four lateral or axial probes. The 3,700 measured realizations span 38 shaft geometries. A whole shaft, all its sleeves and every probe belong to one split. The design game tests a positive 0.35 Å drift and overload in four combinations. The gap-rule control targets 3.4 Å and favors longer sleeves. The cost combines log torque and sleeve atom count under a support constraint.

### Gear pairs

Extract complete rotors from [Moore’s source data](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Center each shaft, align the rim plane, and align the angular origin by the phase of the tooth harmonic. A full discrete cycle covers the least common multiple of the two tooth counts. Three clockings sample different tooth contacts. The contact kernel sums cross-component C–C, C–H and H–H interactions with the switched Lennard-Jones parameters in `CH.airebo`. Internal motion and chemistry are frozen. Very close contacts invalidate a proposal.

Map 25 transverse spacings × 13 axial offsets × 3 clockings per mesh. At each spacing and axial offset sample 12 input angles per pitch and 49 follower positions within ±0.36 teeth. Use measured torque to interpolate equilibrium positions, check them by direct bisection, then apply nine loads in each direction. Measure phase ripple, step discontinuity, contact margin, reaction forces and positive work. The quasistatic work follows from changing interaction energy and the opposing load. It omits thermal friction.

Each brief offers a subset of 75 placements and one central trial measurement. All contenders receive the same observation. A perturbation suite crosses three spacing errors, three axial errors and three neighboring torque magnitudes, including nominal values. All 27 conditions enter the score. No invalid program can outperform a feasible placement on the same condition. The complete score is defined in [arena.py](src/nanollm/posttrain/arena.py), including the smooth, precision and support objectives.

Independently integrate a rotor with physical moment of inertia and a viscous output load. Prescribe only the input motion. Test warm starts and acceleration from rest, record energy balance, compare time steps and stop on slip or collision. Report the useful work relative to positive input work plus any drop in stored energy. This is a short-run delivery fraction for a specified load and trajectory. It cannot establish an efficiency rating for a real device.

### Validation ladder

1. Check signs and derivatives against finite differences. Recompute controls inside [LAMMPS AIREBO](https://docs.lammps.org/pair_airebo.html) for independent implementation checks.
2. Compare coarse and refined solutions, motion at multiple step sizes, and off-grid perturbations. Report infeasible cases and unknowns.
3. Test the force approximation itself on independent electronic-structure data. Compare to a zero estimator as well as other classical and learned potentials. A correct implementation can still have large physical bias.
4. Flexible finite-temperature dynamics, repeated cycles, larger holdouts and eventually independent calculations for the designed interfaces are needed before physical claims. No fabrication process is assumed.

## 3. Language-model training

The [comparison](docs/comparison.md) fixes the selection metric and seed schedule. Large models run one at a time on the Spark. Separate supervised training, policy-gradient training and independent evaluation. The model is trained to choose from a constrained program language. A new arrangement can be generated without producing a simulator script. The simulator receives only typed coordinates, component IDs and bounded parameters.

The matched run keeps transformer weights frozen, computes the final prompt state and records the log partition over untouched vocabulary rows. Train a low-rank update to the output matrix over single-token answers. For logits given by the frozen projection plus the adapter, apply the model’s native soft cap when present. Combining the cached background partition and the updated tokens yields a full-vocabulary normalization. This makes repeated experiments inexpensive and permits direct export to a language-model adapter. It also limits what can be learned inside the model.

Self-play compares independent moves from the current designer and current or historical snapshots. A margin-sensitive zero-sum win reward is computed after both proposals. Use a leave-one-match-out baseline, entropy bonus and KL penalty to the supervised policy. Rehearse physics examples to measure and limit loss of earlier abilities. The simulator has access to the physical scores. The policy never reads a table of rewards.

For the [second training stage](docs/training.md), retain all prompt positions at the input to the final four transformer blocks. Learn low-rank updates to query, key, value and output projections along with the language head. This allows the model to learn how to combine local observations, part dimensions and operating constraints. Include moving gear problems and a larger set of scientific questions. Use the validation score to check for regressions, then run the selected policy on the reserved sizes and compositions.

### Joint design and force prediction

Train separate adapters from the [selected placement checkpoint](docs/training.md). [Joint assembly](docs/synthesis.md) trains five distributions over edits and mount choices. Their Cartesian product defines a design policy over as many as 1,951,488 assemblies per request. Opposing policies sample complete programs. Integrate the contacts afresh on every new condition. Compare each proposed mount with its unedited counterpart to isolate the effect of reshaping both rotors.

The local force continuation asks which signed direction along a neighbor-defined axis aligns best with an atom's force. Predict on sites withheld by reduced composition. Compare with an analytic radial model. In a separate diagnostic, move individual atoms in fragments extracted from the follower bushing. [Measure the change in electronic energy](docs/contacts.md) after each move. The reference force and the finite-step measurement use different approximations. A sign prediction does not establish that repeated steps will converge.

### Revising a proposal

For a [five-call episode](docs/revision.md), keep the placement policy’s opening. Supply action history, stress results and remaining legal moves. Train a separate model to maximize the best observed utility by the end of the episode. Compare its four follow-up moves to a fixed ranking and to rollouts with the measurements hidden. The learning target is a single improvement at a fixed state. The rollout is what tests whether this compounds over more than one revision.

The [whole-program experiment](docs/library.md) starts from the selected assembly adapter. It ranks complete programs shortlisted on training conditions. This preserves dependencies between edits and spacing that the five independent choices can lose. Controls include the same unmodified adapter on that shortlist and predictions from nearby training windows. Every entrant gets the same number of simulator calls in each comparison.

### Learn a repair and keep a machine

The [six-token experiment](docs/repair-training.md) adapts GPT-OSS-120B directly from the base model. The first token identifies a fault. The next two specify the driver and follower cuts, and the final three specify mounting changes. Fit 851,776 parameters on 2,304 decisions from earlier games and choose an epoch using 1,152 decisions from a separate seed.

In [live self-play](docs/repair-training.md#run-live-self-play) the designer competes with a tester that can choose among 32 offers per machine. The tester sees the current design. The language model sees its four motion results. Each round has twelve machines, four proposed repairs per machine and four starts for every original or edited build. Over 24 rounds that gives 5,760 training launches. Save the full decision, including proposals that were rejected and holds that reproduced the parent.

Three questions call for different experiments.

| Question | What to take out of training | How to test it |
| --- | --- | --- |
| Can the policy repair a new installation? | The model weights | Compare [two consecutive edits](docs/repair-training.md#compare-successive-edits) with imitation, the base model and fixed rules. Keep the best observed build and transfer it to a new installation. |
| Can one machine work across many installations? | The twelve final builds | [Choose one](docs/permanent.md#select-the-machines) by mean validation score, freeze its cuts and mounting and use it on every test installation. |
| Did updating the designer help the search? | A validation winner from each search | [Match the launch budgets](docs/controls.md). Freeze only the supervised designer in one run, let both testers learn, and compare with two local searches. |

The uninterrupted training run lets each surviving machine compete again in the next round. [Two-round episodes](docs/repair-training.md#does-returning-to-the-starting-machines-help) instead restore the opening machines every other round while both players keep learning. The number of decisions with four physically identical proposals fell from 133 to 46 of 288. Transfer improved on [12 of 96 deployments](docs/repair-training.md#did-short-episodes-improve-repairs-on-a-changed-installation) and tied on 84. The entire difference came from trying a known cut more consistently. A [conditional switch](docs/repair-training.md#did-the-reset-policy-reproduce-a-single-cut-rule) to exactly that cut matched all 96 deployments.

[Motor League](docs/motor-league.md) repeats the distinction with steady input torque. Both shafts can accelerate. A repair that improves one opening under one installation can still fail elsewhere. Score one committed action per installation separately from the single piece of hardware selected for the whole test. [Reassigning the answers](docs/motor-league.md#does-it-matter-which-installation-gets-each-repair) within each starting design holds the frequency of each physical edit fixed. This checks how well the policy matched its edits to these installations.

The [two-drive search](docs/two-drives.md) starts from the final machines from both kinds of training. It compares a new tooth shape with an old shape and unchanged teeth at **the same mounting**. During the next stage the teeth stay fixed and the shafts move. All eight starts have to pass on the same machine to count as a successful installation. These choices can supply examples for a new model. The existing repair adapter has no code for the added tooth shapes.

The [two-drive game](docs/two-drives.md#play-against-an-installation-tester) uses the same proposals and errors for a different objective. The designer and tester see all the options, then choose a machine and installation simultaneously. Against a uniform tester the expected grade is the measured mean over the panel. Against an adaptive tester the best fixed design can change. The live environment accepts new menus. The recorded one uses only training outcomes.

### Composing a transmission

The [shared-idler experiment](docs/idler.md) combines two pair predictions into a single 8–16–16 transmission. Both contacts act on one freely accelerating middle rotor. Measure how using the language model as a prior changes outcomes after an equal number of self-play duels. Reassess the best machines over full cycles with the complete three-rotor dynamics.

### What survives a change in physics?

Use the same parts and mounting errors to separate three effects. [Changing the load](docs/motion.md#a-changing-load) tests the ability to survive a transition. [Constant torque](docs/torque.md) releases both angular speeds. [A sliding shaft](docs/radial.md) allows one translational degree of freedom, first with prescribed input speed and then under constant torque. Measure the work dissipated by the guide separately from the work delivered to the load.

Use higher fidelity where disagreements affect decisions. In the [mobile-atom experiments](docs/motion.md#short-flexible-transmission-test), hold selected axle atoms and heat the rest. Inspect alternative starting geometries to distinguish a bad tooth encounter from a trapped bearing. Check selected forces on [small fragments](docs/contacts.md) and compare against changes in electronic energy. None of the short tests measures sustained behavior under real wear.

### What changes when the shafts cross?

Use the [right-angle drive](docs/bevel.md) to test two independent nanotube reactions and a free follower on a different axis. Moving an entire shaft and rotating a stationary bearing affect different terms in the work balance. Require the same installation to transmit power in both senses. Hold out complete combinations of installation error and operating conditions.

### What can the designer see before committing?

[Full Turns](docs/full-turns.md) scores all 75 positions under four conditions. Each of three pairs contributes 320 requests, of which 112 are reserved. Some physical launches serve more than one request, for example when only the allowed support force changes. Use the [seven-position comparison](docs/disjoint-turns.md) when it is important that the 9,408 scored trajectories have distinct, previously unused simulator settings.

Run three kinds of experiments on the same 336 reserved requests. Keep the input budget visible. A policy can use information that the language model alone cannot obtain from its original prompt.

| What is available? | Decision and control |
| --- | --- |
| Prompt and the central trial | The [language adapter](docs/full-turns.md#replay-gpt-oss-on-a-cpu) scores XYZ codes. Compare the same training labels with [physical coordinates](docs/full-turns.md#what-if-each-code-is-converted-to-a-physical-position) for each candidate. |
| Stationary contact fields or approximate motion at every position | Supply [local interactions](docs/contact-fields.md) or [interpolated motions](docs/fast-turns.md). Check the same policy with pair averages, with the GPT-OSS state removed and against selecting the best estimated mean directly. |
| Five short physical tests | Let the designer [choose each test from previous observations](docs/five-probes.md). Compare a fixed list with the same opening and the same final selection rule. |

A new [joint designer](docs/joint-design.md) can also change one of the two gears. Earlier model proposals define seven edits. A second menu matches the affected gear with seven different edits. A mounting selector scores each program first. A separate designer and tester then play over eight complete assemblies, including the intact option. Measure actual launches on fresh errors and exchange mounts between the chosen and intact gears. The sensor input still comes from the unedited pair.

On the [112 reserved installations](docs/joint-design.md#what-changed-on-the-112-reserved-requests), earlier edit suggestions produced a large gain over the original teeth. Using 059 throughout did just as well as the learned selection. With four known stresses, a direct optimizer already sees every failure. The next [designer and tester](docs/rivals.md) learn about continuous installation errors, speed and load. A separate [two-edit comparison](docs/repairs.md) tests whether giving a language model the measured failures helps it propose better repairs. The [six-token adapter plan](docs/repair-training.md) tests whether self-play adds to imitation on this task.

### Which mechanical gains survive a change of conditions?

These experiments optimize physical programs without another language-model update. Separate the benefit of having more design choices from the contribution of the opponent. In particular, compare the game with a static rule, average score or the same controller on the original geometry.

| Test | Fixed | Changed |
| --- | --- | --- |
| [Two directions from rest](docs/bidirectional.md) | Both starts use the same seat and controller on a 4:1 drive | Face orientation, stagger, shaft spacing and axial setting |
| [Tooth index](docs/tooth-index.md) | Original hardware, spacing and half-tooth stagger | Which upper output tooth engages |
| [Smaller motor](docs/bevel-control.md) | A feedback command every 0.5 ps with a 2× torque limit | Mounting, gain and bias on a right-angle drive |
| [Flexible contacts](docs/bevel-flex.md) | The two measured angles at the largest rigid mesh load | Installation, bearing restraints and zero-temperature relaxation |
| [Flexible launches](docs/bevel-launch.md) | Both end groups respond to motor and load torque | Mounting, controller, integration step, preparation and rotation direction |

Check matched trajectory prefixes when extending a run. A speed criterion calculated over the final half can recover with time. A force peak above the limit cannot. Report each failure reason and keep the original thresholds when comparing a longer run with its opening.

### Can the designs carry load under different assumptions?

Start with the [two unadjusted S8–H16 validation winners](docs/permanent.md#which-machine-won-validation). They have identical cuts, so changing the shaft spacing, axial position and tooth alignment gives a complete eight-point experiment. [Simulate all combinations](docs/mounting-changes.md) because an edit can reverse sign depending on the other two settings. These are explanations of one measured gain.

- **Prescribed speed** gives the driver whatever torque it requires. Count failures in the score. Compare the brake work and supplied energy on exactly the same passing starts and report how many remain. [Brake work can rise when speed fluctuates](docs/permanent.md#recover-speed-variation-from-the-brake-work).
- **[Constant torque](docs/fixed-torque.md)** lets both shafts speed up or slow down. Check the work delivered in the available time, including cold starts. A high fraction of a small energy input may do little useful work.
- **[Flexible teeth at rest](docs/static-load.md)** allow individual atoms to move. Require a balanced reaction in both directions. Record incomplete relaxation separately from a physical failure. Passing a stationary check does not demonstrate operation at speed.

Use the same installation errors across these comparisons where the models permit it. A rerun at a finer timestep or with a different motor is another measurement of the same installation. Treat it as such in uncertainty estimates.

### Which results can be used for selection?

| Question | What can change | What stays out of training |
| --- | --- | --- |
| Which base to continue? | Output adapter for each model and seed | All moving conditions and final test results |
| Does self-play improve placement? | Attention and output adapters, then league snapshots | Complete held-out pairs and shafts, including the 32-tooth gear |
| Can [changing the placement labels](docs/robust.md#what-changed-in-the-model) improve the first move? | Fifteen separate output adapters with nominal, all-condition or soft targets | The original 2,432 mechanical test requests and 72 of those held out of the prior full-cycle panel |
| Does measured feedback improve the next move? | A separate [five-call adapter](docs/revision.md) from the selected placement model | 576 new grids within the same three test meshes, plus a complete-cycle subset |
| Can the model redesign both rotors? | Five choice distributions from the placement checkpoint | New loads and speeds, reversed S16–S8 order |
| Can ranking the whole program help? | A [library adapter](docs/library.md) and a 16-program menu per ordered mesh | 128 new operating windows, including the reversal |
| Does motor physics change design choices? | [A second whole-program policy](docs/library.md) trained under steady torque on a translating guide | Same 128 fresh operating windows, with a new motor test |
| Can these policies transfer to a 4:1 ratio? | No updates to the three [frozen assembly policies](docs/four-to-one.md) | S8–S32 with 64 new installations and a 16-program menu |
| Can a known 32-tooth drive be adjusted from a reading? | A separate [commissioning policy](docs/commission.md) from the placement checkpoint | Fresh errors and loads, longer runs, step refinement and cold starts |
| Does the location of the cut matter? | Separate single-mesh search over both components and their mount | Matched [crossover and speed trials](docs/motion.md#fresh-crossover-study) with fresh perturbations |
| Can two pair proposals share one idler? | Nine-field policy trained in the coupled environment | Odd initial teeth with new loads and periods |
| Does a learning [tester](docs/rivals.md) produce a more robust permanent build? | One geometric designer and an opponent over installations. Compare with direct reward on uniform installations | 192 common new installations plus separate challenges, finer timesteps and extra turns |
| Can GPT-OSS [use the previous failure](docs/repair-training.md) to make a better machine? | Final attention block and numeric decoder. Select the imitation epoch on one reserved seed and then train for 24 live rounds | Independent sessions on the same gear family, locked before the 5 fs tests. [A separate force check](docs/static-load.md#can-the-language-models-repair-hold-the-load) uses the first 18 selected machines per method |
| Does giving the designer a fresh start help? | [Two-round resets](docs/repair-training.md#how-did-the-resets-change-training) from a common checkpoint | Requests 96–191 kept separate from the first 96 GPT-OSS comparisons. An earlier control used the full set. |
| Does adapting the designer improve the final hardware? | [Four searches](docs/controls.md) with the same launch budget and two stages of evaluation | 24 validation installations for selection and 192 separate installations for scoring. No adjustments on test. |
| Can GPT-OSS choose a machine for two drives? | [Shared scoring](docs/drive-selector.md) with final-layer attention LoRA, trained first on winning choices then against uniform and adaptive testers | 48 groups of four new installations. The selector gets the same six finalist roles per group and has to keep one machine for the whole group. |
| Can a designer use measured mounting errors to withstand both drives? | [Shims](docs/shims.md) trains two GPT-OSS-120B policies on 1,536 installations. One picks a mounting and the other challenges it with a start. Compare three initializations with supervision and a uniform tester. | 256 fresh installations, plus repeats of the same decisions on the first 32 and 48. A [timestep check](docs/shims.md#are-the-training-verdicts-stable-at-5-fs) repeats 128 training installations at test resolution. No corrected training labels enter the fit. |
| Do local axes help? | Force-specific checkpoint on new frame IDs | Held-out compositions and finite energy steps |

The single-mesh search and small sequential editor have their own learned parameters. Attribute the designs to the method that actually proposed them. The late [complete-cycle check](docs/motion.md#complete-cycles-on-held-out-meshes) and the [reader comparison](docs/training.md#v1-adapter-snapshots) assess deployment. They cannot change the chosen language model. Use a fresh held-out split to evaluate a change prompted by those results.

## How to choose the next experiment

1. [Compare the hardware](docs/two-drives.md#selection-and-the-final-test) under prescribed speed and steady torque on the same installations. Check all eight starts, load work and energy input separately. A gain under one drive can hide a loss under the other.
2. [Check the training labels](docs/shims.md#are-the-training-verdicts-stable-at-5-fs) against shorter timesteps. Count both which starts change and what choosing a coarse winner costs at the finer setting. A large change in verdicts can leave the best mounting intact.
3. [Test the learned policies](docs/shims.md#what-both-players-learn) against simple choices given the same information. Ask whether training against a tester helps beyond the same number of direct updates. Keep all seeds and repeat the locked choices for longer and finer trials.
4. If the numerical changes dominate the policy differences, prioritize resolving the drivetrain dynamics and check any correction on fresh installations. If the labels hold up but a fixed choice or simple correction matches the model, address the training distribution and the available actions first. If a learned improvement holds across the checks, test transfer to another geometry before scaling up.

### What would count as progress this week?

The working plan for **28 December 2026 through 3 January 2027** is to put one proposed machine and its strongest practical alternative through the same tests. The schedule is approximate. A numerical problem can move the training run back.

| When | Work | Decision or deliverable |
| --- | --- | --- |
| 28–29 Dec | Finish [Two Drives](docs/two-drives.md), the [selector](docs/drive-selector.md) and [Shims](docs/shims.md). Repeat the published choices with smaller steps and for longer durations. | Public WIP data and weights, paired results, and an example someone can run without a GPU. |
| 29–30 Dec | [Match the physical launches](docs/mounting-repeats.md) across step sizes. Check late speed, work, contact loads and pass decisions separately. Investigate failures that appear only after the first 16 pitches. | An AtomPile training subset with repeat measurements and uncertainty attached. Preserve disagreements and failed runs. Avoid counting repeated simulations as new installations. |
| 31 Dec–1 Jan | If the rankings hold up, [let a designer change the teeth and the mounting together](docs/rebuild.md), then revise them after a measured failure. Let the opponent search for difficult starts. | Compare supervised GPT-OSS, self-play, a fixed correction and ordinary search. Give each method the same information and limit on new simulations. Account for offline training separately. |
| 2–3 Jan | Lock candidates before running fresh installations. Reserve another gear geometry for a transfer check if the solver is stable there. | For each machine, publish its atoms, bonds, assembly, operating conditions, work and failures. Include a replay of a demanding start and a comparison with the best simple method. |

The [first timestep check](docs/shims.md#what-changed-when-we-reduced-the-step) motivates the order. A small change in total passes can hide a reversal of the recommended mounting. Compare methods on the same installations with their choices fixed. Report how much the **paired score difference** moves under refinement. If refinement reverses the conclusion or shifts the difference as much as the apparent gain, resolve that sensitivity before spending more compute on training.

A useful result improves the chance of passing every start while retaining delivered work at the requested load. Report input and output work on common passing starts, the number of common starts and the failures across the entire panel. Keep the call budget visible. A rule that matches the learned policy is a useful design result and limits what we can attribute to learning.

**30 December update.** The [practice benchmark](docs/machine-practice.md) now has 384 questions in seven events. The [machine catalog](docs/machine-catalog.md) lets you compare 53 shapes by mass, diameter, loading and startup requirements. We found different winners for different jobs.

- At 1,070 pN nm, [nine uneven openings](docs/service-loads.md#which-design-worked-across-loads) saved 2.11% against the lightest passing regular design. Check the same drawings [in motion](docs/service-motion.md). Static recovery does not establish drive performance.
- With a smaller rim, [one repair](docs/balanced-rim.md#one-repair-clears-both-limits) met the mass, shaft and static limits. [All three moving designs](docs/compact-drive.md#what-happened-on-the-brake) fell short of 64 passing starts. Track the number of successful starts alongside torque and mass. A missing guarantee at one load leaves the maximum sustainable load unknown.
- The [one-tooth game](docs/launch-repair.md) gives each policy the same first 128 starts and one proposal. Compare the three GPT-OSS training routes against a table built from training cases alone. Lock edits before measuring new alternatives. Check the selected proposals at two shorter steps, then [run direct contact tests on the two prespecified drafts](docs/launch-repair.md#does-the-change-hold-up-with-direct-contact-forces). These are new tooth patterns in one family. A transfer trial still needs a different geometry.

**31 December update.** After moving six carbons, [Cut 34](docs/exchange-drive.md#did-the-six-carbon-repair-pass) saved 4.29% of pair mass against the lightest regular interior that passed all eight static checks and all 64 prescribed-speed starts. Two simple estimates proposed the successful move. The learned choice passed six of the eight static checks. Keep the unassisted, steady-torque result separate. All four equal-mass drawings missed the same 16 starts. The [starting-angle trial](docs/start-angle.md) holds the teeth and the drive fixed.

For [one tooth edit](docs/launch-repair.md#did-self-play-beat-the-table), the table learned from 512 training drawings kept its lead over the self-play ensemble at both finer steps. [Changing only the reported starts](docs/launch-feedback.md#did-the-right-report-help) hurt the ensemble on average. The [two direct checks](docs/launch-repair.md#which-repairs-held-up-under-direct-forces) support the four individual accept or reject decisions from the finer estimates. Neither experiment establishes transfer to unseen tooth profiles or another gear family.

**1 January update.** [Eight Moves](docs/eight-moves.md) lets each GPT-OSS designer choose the cuts at all 16 teeth, two at a time, before any feedback from the simulator. Use the same eight moves for a local rule. Compare completion quality with and without showing the designer the result of its previous choices. Keep a later engineering search, which can see measurements, separate from the test of a single complete proposal.

**2 January update.** [Two Cuts](docs/brake-players.md) gained 103 successful starts over supervision at 20 fs. That lead [fell to nine when both 5 fs and 1.25 fs had to pass](docs/fine-cuts.md#does-the-advantage-survive). Keep the same choices when testing [separate attention for each action](docs/marker-refinement.md) at finer steps. Test whether [the arithmetic depends on option order](docs/marker-arithmetic.md) before treating reversal as a different opinion. Expose the score uncertainty alongside the winning proposal.

For the same five loads, measure the [five-edit gear](docs/five-edits.md) and its parent across the three direct integration steps. Keep the flexible tests separate. Check whether [one less cut helps a loaded tooth](docs/loaded-edit.md) and whether the [close carbon pairs](docs/close-carbons.md) appear with no mating gear at all. A result that depends on one time step or one distance threshold needs a sensitivity check before it becomes a target for training.

## A public site for AtomPile and the machines

The [offline site](site/README.md) brings the model, data, benchmark and 28 atomic drawings together. Visitors can inspect the two gears, zoom in on one tooth, look through the middle of a wheel and download a drawing with its measurements. Each export credits the original CAD. [The illustrated studies](examples/assembly/README.md) show why the designs differ. A hosted version remains on the roadmap.

The [motion replay](docs/gallery-motion.md) shows two measured forward launches on each of 25 drawings. Visitors can stop at any of 513 samples, compare the grade at two integration steps and see all 128 starts summarized alongside. The same sampling plan includes successes and failures. The new [exchange comparison](docs/gallery-motion.md#the-trimmed-gears) links each edit to its original atoms. The fixed estimate and the spring calculation both filled the same six sites. Which six they removed changed the outcome. A full deployment should give each public release a permanent, reproducible URL.

| Section | What a visitor can do |
| --- | --- |
| AtomPile | [Browse the tables](examples/data/tables.html), see what was measured, check reuse terms and download the smallest useful example. Distinguish the raw source collection from the published datasets. |
| GPT-OSS designer | [Choose a fine-tune](docs/training.md), see the base revision, adapter and training method, then replay a prediction on CPU or run the model on compatible hardware. |
| Machine gallery | See images of the best designs found so far, compare each with its starting design, inspect a failed start and download atoms, bonds and operating conditions. Start with the [fixed transmission](docs/permanent.md), [two drive modes](docs/two-drives.md) and [corrected mountings](docs/shims.md). |
| Benchmark | Compare current general-purpose LLMs and our fine-tunes on identical design briefs. Open a score to see the proposals, allowed simulator calls, failures and evidence for the comparison. |

For the gallery, render the actual atomic coordinates from a named run. Start with a clear view of both rotors and a close view of the teeth at a critical instant. Give corresponding designs the same camera, scale and load. Pair the image with a short result such as the fraction of installations that passed every start, delivered work on common successes and a link to the moving assembly. Credit the source CAD and distinguish simulation from physical validation. Include cases where a simpler design wins.

### What belongs in the benchmark?

Give each model a scorecard across different kinds of tasks. An example brief might say, “Use the same two shafts. You have 80% of the reference mass and must fit inside its swept envelope. What is the largest load you can drive through a full repeat in either direction?” The 80% figure illustrates a task that would require new geometry. [All 34,969 current tooth combinations](docs/shape-budget.md) exceed even 93% of the intact mass. Establish feasible ranges on working practice machines before freezing the scored briefs.

| Event | Fixed by the brief | What to measure |
| --- | --- | --- |
| Most output | Mass limit, space limit or both, input limits, speed band, ratio and minimum duration | Largest sustained opposing torque on a common load schedule. Also report useful work and power. A momentary torque spike earns no credit. |
| Smoothest drive | Operating load range, shaft offsets, mass, size and ratio | Minimize RMS input torque error over a full repeat. Test the worst load and previously unseen angles. Include both a repeated tooth and the best shorter pattern selected during development. |
| Lightest working gear | Required torque, speed, ratio, fit and passing starts | Minimum total moving mass among machines meeting every requirement. Count caps and attachments. |
| Smallest working gear | Same service requirements and specified mounting interfaces | Minimum swept diameter, thickness or occupied envelope, as named in the brief. Check clearance over the whole motion. |
| Elastic response | Required load range, angular deflection band, return tolerance and number of cycles | Does the gear deflect and recover as specified? Compare mass among passing designs using a flexible solver. |
| Predict a failure | One assembly, initial state and load, with no simulator call | Predict pass or fail, identify the first violated limit and give a probability of success. Report the fraction of actual passes and actual failures identified correctly, plus the mean squared error of the probabilities. |
| Meet a requirement | One design brief with hard tolerances and a fixed attempt budget | Pass or fail on unseen starts. Include reverse from rest, mounting errors and starts in motion. |
| Repair a failure | A measured draft and one edit opportunity | Change in pass rate and useful work after repair, including any new failures on starts the draft passed. |

Publish **mass, size, load and reliability together** for each machine, with units and conditions. Define the moving assembly and any exempt fixture before scoring. Use the union of occupied space through the full motion, including clearance, for size. Keep the input source, startup energy, load and measurement window explicit. Score all submissions on feasibility first, then compare performance at matched budgets. Report how often each method produced any passing design. A model with one light success and many failures should be easy to spot.

For the smoothness event, freeze a conventional reference on the same development cases as the learned designer. In [Whole Pattern](docs/whole-pattern.md#did-self-play-improve-the-complete-gear), repeating a single tooth picked at one nominal setting beat all three training methods on average. The best pattern computed with the test measurements is a separate upper bound on performance. A score based on stationary contact cannot substitute for driving a load through a turn.

Choose angles separately for search and scoring. In [Angle Transfer](docs/angle-transfer.md#did-the-advantage-survive) independent teeth improved mean squared torque error by 2.60% at 16 angles per pitch and lost by 5.03% on the new positions. At 64 design angles per pitch the unrestricted winner generalized on the mean in all 480 cases. It still lost on the worst of eight loads in 328. Freeze the angular origin, offset checks and definition of worst load in advance. Report the two objectives separately.

Report a separate count of usable settings before comparing torque. In [Loaded Mesh](docs/loaded-mesh.md#did-independent-tooth-cuts-still-help) independent cuts gave 315 usable poses against 281 for a repeated tooth, but the repeated tooth had lower RMS error on the 275 common poses. Publish both denominators, the intersection and the cases missing on each side. Require full coverage to win a full-turn event. When comparing rigid and flexible models, always recompute the rigid score on that same intersection.

Require the same body to recover at every load in the brief. In [Service Loads](docs/service-loads.md#the-missing-return), an irregular gear deflected within the band at all 24 settings but missed one return. Record the measured residual, the displacement limit and the original zero state. Specify any allowed preparation before the attempt and grade unprepared and prepared parts separately.

For moving gears, split the score by drive type, direction, and whether the machine started from rest. On [one stationary winner](docs/indexed-motion.md) a steady input torque started the cold pair successfully at twelve of sixteen forward registers and only five in reverse. Use the same launch rules on the reference design. Include both newly passing and newly failing starts in any claimed improvement.

Report whether the gear may change between cases. [Fixed Rim](docs/fixed-rim.md) gives the tester a choice of shaft displacement, register, load and sign **after** a single drawing is submitted. The designer can use more freedom around the rim only if one pattern works under all these conditions. This is a different task from choosing a new part for each setting.

Include a repair task where the tester can change the worst load after the edit. In the [five-tooth training comparison](docs/fixed-rim.md#could-a-designer-find-the-five-edits-one-at-a-time), all five individual edits hurt while a particular pair helped. Compare a single attempt with a two-site edit on the same feedback and simulation budget. The [public pair problem](examples/assembly/tooth-puzzle.md) asks for a drawing and its remaining margin. It already has a published answer. Select fresh cases before training, include the ones that admit a simple repair and report the fraction of each kind solved.

Count what each query reveals. In [Pair Trial](docs/pair-trial.md), a draft and 48 individual changes determine 648 distant pairs exactly. Allow a single measurement among 432 closer pairs. Report the value of that last trial against adding the single effects and transferring interactions from neighboring training installations. Show both the proposed gear and the accepted one so a safe fallback cannot hide poor choices.

For any design with ordered options, score the rule that always chooses the first legal item. Compare **actual decisions** as well as mean scores. In [Tooth Combinations](docs/tooth-combinations.md#did-the-designer-learn-a-combination-or-a-shortcut), all nine ranked designers chose exactly the lowest individual-cost cut at every one of 16,384 training sites. To test whether a designer can handle interactions, include requests where the best combination contains individually weaker choices. Establish that subset from physics, keep all requests in the main score and compare both physical and shuffled presentation orders.

For a task with measurements, test both **responsiveness and improvement**. Keep the placement and action budget fixed. Exchange the readings between matched requests and record how often the drawing changes. Score both drawings on the original placement and compare with a fixed drawing chosen on training data. The [first feedback swap](docs/probe-swaps.md#did-the-right-feedback-improve-the-drawing) changed 93% of the original checkpoint’s designs without an average benefit from the correct readings. Compare a learned tester with a [uniform tester given the same designer updates](docs/training.md#does-training-the-tester-help).

For a compliant machine, separate the static range and recovery requirements from [the ability to read a small applied torque through thermal motion](docs/warm-rim.md). Compare isolated starts with a fixed heating and observation time. Use paired unloaded trajectories to diagnose what caused the signal. For the [angle-only exercise](docs/rim-signals.md#guess-the-sign), give the observer a single run. Even the work column discloses information about the hidden input. Group shared thermal starts and any timestep refinements in one split.

For a compliant gear, specify the force distribution, support and displacement being read. Score the amount of bending and the return to the unloaded shape separately. In [the local test](docs/rim-arcs.md#what-changed-when-we-released-the-rim), two lightweight whole-rim passes bent too far at all eight locations even though every sector returned. A task about recovery alone would give the same credit to a design that barely moves and to one that bends several times too far.

For robustness across force models, publish the original pass, the second pass and the intersection. Declare which interactions enter this score before looking at the rankings. In the [seven-drawing comparison](docs/force-choices.md#which-designs-passed-both-models), four gears passed in AIREBO, two in AIREBO-M and just one in both. A solver that stops at an angle bound before loading gives no usable deflection. Report it separately from a gear that reaches equilibrium but bends too far.

In a load event, show the full set of tested loads that pass. A pass at one load does not imply passing every lower setting. In the [reverse-start diagnostic](docs/brake-margin.md#what-changed-when-we-eased-the-brake) a 0.1% decrease in the brake setting was enough for a light gear to fail. Include a robustness event with a fixed neighborhood of setpoints and require the machine to clear each one. Show the smallest clearance margin alongside useful output.

Use separate events for predicting, choosing, generating and repairing. For example, [Shims](docs/shims.md) is a useful practice case for predicting starts and choosing mountings. Its six options use the same two rotors, so it cannot test lightweight design. [Five Loads](docs/five-loads.md) adds a choice of bodies at two mass limits under a common size limit. It requires the same design to drive a load on every specified start and gives a separate result if none qualifies. The rigid simulator can screen geometry and motion. The separate [elastic response exercise](docs/compliance.md) loads and releases a flexible gear in both directions. It does not yet model meshing under deformation. [Small Rim](docs/small-rim.md) crosses the smallest existing tooth profiles with four interiors. It separates the effect of changing diameter from the effect of removing material inside a gear.

### Does the machine change the model’s choice?

In [Paired Supports](docs/paired-supports.md) we give two wheels the same four possible repairs. The damage to each wheel differs. A fixed preference for a particular restoration or answer letter cannot improve when we match the model’s decisions to the right wheels. Measure the gain over swapping the two decisions, alongside their absolute value and the best common repair. Retain pairs where both wheels have the same optimum. Report how often the wheels actually require different repairs. Separate comparisons based on spring estimates from the held-out atomic load tests.

In [Two Bridges](docs/two-bridges.md), let GPT-OSS score pairs of edits once, then compose its corrections into proposals for more than two million possible wheels. Train on one restoration per wheel and test on two. Compare against direct elastic estimates and a fitted coefficient for every pair. Report the costs of obtaining the interactions, rejecting invalid drawings, solving shortlisted candidates and evaluating the selected designs separately.

In [Five Brake Design](docs/five-brake-design.md), require the same start to work at all five brakes. Ask the designer to choose two tooth shapes on a fixed-mass rim. Hold out all completions of a question together, including rotations. Compare a single learned choice with exhaustive search in a separate repeating-wheel challenge and verify both with direct measurements.

In [Shuffled Cuts](docs/shuffled-cuts.md), test whether training on independently permuted design choices and openings makes self-play work on an unfamiliar list. Keep the simulation and training budget fixed. Use new drawings and check for a tradeoff on the original presentation.

In [Separate Cuts](docs/separate-cuts.md), keep those shuffles and read each option as if it were first. Test the same physical choices, then distinguish reversal of complete options from a reversal that also changes the opening paired with each proposed cut.

In [Outer Pairs](docs/outer-pairs.md), ask whether displaying the complete neighborhood around each edit improves a learned designer. Check the original advantage on both finer grids first. If it changes by as much as the gain itself, pause this training comparison. Otherwise keep the rewards, optimizer, action set and input lengths matched while changing which neighboring teeth are explicit.

[Decision on the original models](docs/outer-pairs.md#decision-before-training) · The original mean advantage over supervision was 0.001661985. With the same answers at both finer settings it was 0.000255084. This meets the predeclared condition for training both views.

In [Cold Ring](docs/cold-ring.md), treat a completed and published evaluation as training history for a new design search. Exclude all previous orientations, preserve every resulting decision and verify the selected drawings in direct contact calculations. Never score that fit as a new blind entry on its own source panels.

In [Evolving Paths](docs/evolving-paths.md), recompute the editable surface after each chain exchange and insist on changing at least one carbon beyond every original edit. Test whether this freedom improves the worst load at fixed composition. Separate the search that creates the candidates from the GPT-OSS forecasts that choose a finalist. Give every ticket a full load test.

In [Second Split](docs/second-split.md), take a measured static and motion success back into search. Use the same mass and shortlist for the learned and spring rankings. Report the cost of making the drawings separately from the cost of deciding which one to test. Require a single wheel to pass both tests before calling it a lighter working design.

In [Two Atoms](docs/two-atoms.md), try a repair inside the mass allowance on the closest static failure. Test every two-carbon restoration. Keep that exhaustive result separate from the smaller test of nominated chain exchanges.

After those nominations, check the [remaining 206 exchanges](docs/remaining-exchanges.md). Compare how many twists and returns a shorter spring ranking would have missed. Record all eight loads for each candidate so a later benchmark can replay any ordering of the tests without simulating again.

In [Split Paths](docs/split-paths.md), try to repair the common failure across rim points 2 and 6. Cut two paths for each restoration. Compare the old calibration with the measured response of the nearest parent on exactly the same proposals, then repeat the signed test on every nominee.

In [Light Drive](docs/light-drive.md), give the same brake to one 121,998.151 Da drawing from each search. Freeze each nominee after its static tests and before its first drive. Compare the lower delivered torque over both numerical grids and every signed start. Require both compliance and sustained motion from the same design. Keep the empirical results of the two simulations separate.

In [First Miss](docs/first-miss.md), give a designer a different way to reduce cost. Can it tell us which direction to test first on each candidate? Freeze the orders, then replay them on the complete set of signed loads. Compare against the weakest spring margin, record every invalid attempt and keep all eight tests mandatory for a pass.

### How to compare current LLMs

Run the [nine public tasks](docs/direct-events.md) through a common set of answer markers. Test whether the same starting text and legal choices bring out different decisions when we swap the attention adapter. Preserve the original task-specific scores separately. Compare the self-play vote with the frozen checkpoint on the very same drafts.

Three results from the [public practice set](docs/machine-practice.md#what-did-the-models-get-right) affect the proposed evaluation.

* **Separate the requirements.** A gear can [pass compliance and miss every launch](docs/small-rim.md#did-the-smaller-gears-work-in-motion). Give credit for the property requested. If the brief requires a transmission, a good isolated spring is insufficient. Keep empty leaderboards when no design qualifies.
* **Score failures explicitly.** Of 96 forecasts, 72 launches passed. Inkling called all 96 passes and every GPT-OSS player called all 96 failures. Both have 50% balanced accuracy. Keep both class recalls and compare predicted probabilities with an estimate fixed using training cases only.
* **Change the presentation.** On Exchange the advantage of self-play over supervision fell from 0.0534 to 0.0035 when options moved. Record scores for each order, preserve the mapping to physical designs and [compare preferences for the same two machines](docs/practice-pairs.md#which-machines-did-the-models-prefer). A combined choice costs two requests. Compare like budgets.

For the design and repair events, compare a single submission for a specified load and tolerance with one revision after seeing a draft’s measured failures. Use the same machine representation, information, tool access and simulation budget within each task. Score selecting an offered design separately from proposing new geometry.

1. Publish practice cases and an offline scorer. Our [first 384 public questions](docs/machine-practice.md) cover seven events with a second prompt order for six of them. Hold out fresh installations by [group](docs/installation-groups.md) and reserve different geometry families for a transfer test. Exclude training repeats, gallery examples and public demonstration answers from the scored set.
2. Freeze the evaluator, operating ranges, scoring rules and budget before collecting predictions. Record model and adapter revisions, hardware, date, prompts, padding, inference batches, decoding settings, retries, invalid answers, latency and cost. Check [sensitivity to regrouping](docs/ranking-batches.md#what-changed-when-we-grouped-the-same-prompts-differently) separately from choice order. Compare the unmodified GPT-OSS checkpoint, supervised and self-play variants, current external models and simple engineering or search baselines.
3. Lock each proposal before private grading. Report reliability across all starts, delivered work and energy use on matched successful starts, paired uncertainty and sensitivity to timestep and duration. Keep invalid designs and failed launches in the denominator. Publish enough evidence to reproduce each comparison and retire exposed tasks before using them to rank a new model generation.

Select the model roster at evaluation time. Paid inference and any external transfer of evaluation inputs are separate decisions from publishing public practice cases.

## Operational boundaries

Keep private checkpoints and generated release folders under `runs/` and `artifacts/`. A local Spark run uses no billable cloud API. The first version has an overall ceiling of $200, including the $15 comparison ceiling. Record any paid commitments before starting them. Publish only after checking attribution, model and data rights, and the intended namespace. Preserve hashes, trial configurations and failures alongside successful checkpoints.
