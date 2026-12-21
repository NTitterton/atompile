# Adding a shared idler

Can a model trained on **two rotors** help design a three-rotor transmission? Use the learned assembly probabilities twice, then ask whether that prior helps in direct competition over the complete machine. This is an additional transfer study on one new mechanism. No three-rotor observations change the language model.

## Coupled motion

The input is an eight-tooth spur gear. It turns a 16-tooth idler which in turn drives a second 16-tooth gear. All axes are parallel on a straight line. The output turns in the **same direction at half the speed** of the input. The idler is a single edited rotor whose teeth contact both neighbors. Its angular acceleration responds to both torques and the support feels the vector sum of both forces. A test of two independent pairs cannot measure this. All bearings and the housing remain ideal constraints.

The [implementation](../src/nanollm/transmission/dynamics.py) uses the [same contact law and limits](motion.md#work-and-admissibility) as the pair. At the default mount, the input-to-idler distance is 80.75 Å and the idler-to-output distance 99.95 Å. The relative axial offsets start at zero. Three cuts and two sets of three placement fields give **86,552,395,776** discrete programs. Each rotor accepts 44 choices. Each mount allows ±1 Å of transverse adjustment in steps of 0.25 Å, ±3 Å axial in 1 Å steps and 16 registrations. Programs need not be feasible.

Measure each angle in pitches of its own rotor. Let a, b and c be the changes since the ideal aligned start. The two mesh errors are u = a + b and v = b + c. End-to-end error is c − a = v − u. Shifting the input ahead by one tooth moves the nominal idler back one and the output forward one. A common period is 16 pitches. The two outside rotors remain beyond cutoff at every angle. Reject any mounting geometry for which the radius bound cannot prove this.

1. At fixed input, minimize the sum of both contact energies plus opposing torque times output angle. Set this initial torque to zero for a cold start. Scan a 9 by 9 grid from −0.32 to +0.32 pitches on each mesh and initialize from the best point in the connected region containing zero. Disallow reduced gaps below 0.62 and tilted energies above 40 eV on that grid. Refine with analytic torques in the ±0.35 box. Require an interior solution, positive finite-difference curvature and gradient components below 10⁻⁴ eV per pitch. Report seating failures separately.
2. Prescribe the input with the same warm or cold protocol as the [pair simulation](motion.md). The [integrator](../src/nanollm/transmission/chain.c) uses two independently refreshed contact lists. The idler receives the two simultaneous torques. Only the output feels viscous braking. Apply its damping exactly in the middle of each split step. Count a loss of engagement beyond 0.45 teeth on either mesh as slip. Halt on a reduced gap below 0.62.
3. Check the energy balance including both potential energies and **both** free rotors' kinetic energies. Divide load work by positive input work plus any draw from storage. Require relative energy error at most 0.005, output and idler travel within 5% of target, reduced gap at least 0.68, all three phase deviations at most 0.30 teeth and no support above 8 nN. Credit equals the work fraction capped at one on passes and zero on all other outcomes. Work here is specific to prescribed motion and this brake.

[Tests](../tests/test_transmission.py) check analytic derivatives against energy differences, recompute contacts from direct summation at separate poses, reconstruct both free-rotor velocity updates and brake work from the recorded torques, and check sensitivity to step size. These tests establish numerical consistency. They cannot address chemical stability or the load capacity of a physical bearing.

## Build an explicit machine

From the project root, install the numerical dependencies, build the contact libraries and load the [reference parts](../README.md#try-it). Recreate the two controls in new folders.

```sh
nanollm idler artifacts/examples/idler/manual --program 28 59 28 0 6 0 8 0 7
nanollm idler artifacts/examples/idler/center --program 0 0 0 4 3 0 4 3 0
```

Read the nine fields as cuts A, B and C followed by placement indices x, z and register for each successive mesh. Spacing indices 0 to 8 start 1 Å below the center and add 0.25 Å per step. Axial indices 0 to 6 start at −3 Å and add 1 Å per step. Use `nanollm cuts S16` to see the edit IDs. The larger masks from the speed study have a separate numbering system.

Each export includes `train.xyz` and `train.mol` with full Cartesian coordinates and the latter with explicit covalent bonds. Read the part counts from `transmission.json`. In `geometry.npz` the retained source index is local to each original rotor and −1 marks new caps. A seated machine also includes every integration step in `motion.npy`. Its columns, units, source digests and pass flags are in the JSON file. Load both NumPy files with `allow_pickle=False`. The exporter rechecks the bond partition, rigid coordinates, aggregate motion, and direct contacts at a regular sample of times and at the force, clearance and phase extremes.

Both commands turn the output once at the nominal 900 pN nm load. For the edited control, two pitches at 5 fs gave a 5.892 nN peak. The complete cycle peaked at **8.118 nN on the idler**, over the limit. The intact machine peaked at **33.676 nN** with minimum reduced distance 0.637. Both completed the motion and both received zero credit.

To inspect the motion, open the output of the following command locally. Jump to **Largest force** or **Idler peak** and examine each contact. The displayed angle is between the two forces applied to the idler. Opposite directions cancel in the vector sum. Click on a site for its element and parent ID.

```sh
python scripts/idler_view.py artifacts/examples/idler/controls.html \
  artifacts/examples/idler/manual artifacts/examples/idler/center --labels Manual Intact
```

## What changes in self-play

The [predeclared settings](../configs/idler.json) use a single requested duty of 900 pN nm, 50 ps per pitch and 8 nN support. The first [prompt](../examples/briefs/assembly.json) requests S8–S16. The [second](../examples/briefs/assembly-return.json) requests S16–S16 with the opposite sign because the idler turns backwards. At this ratio both prompts use the same torque magnitude. The nominal pair measurements are observable inputs.

Form a product distribution by requiring exactly the same edit on both appearances of the idler. Add the two log probabilities of each shared choice before normalizing. Temper each resulting field at 1.5 and mix with 20% uniform sampling. Keep the untempered most probable joint program as a separate control. Three other controls are the intact center, a hand-selected development example and the selected model-guided installation with all three original rotors.

Use four seeds for each of four arms. Cross a uniform or model prior with a frozen or updated proposal policy. Within a seed, share random numbers, starting teeth and disturbances across arms. Evaluate 12 rounds of eight duels against the current or an earlier policy. Both sides of every duel receive the same nominal test, one warm disturbance and one cold disturbance. Use two pitches at 20 fs for these games. A replay of the same program costs the same budget. Never send simulator outcomes to the language model.

### Selection and independent comparison

Within each seed and arm, retain eight distinct programs from the game. Evaluate them in the same eight four-pitch qualification trials. The best three then run four complete 16-pitch cycles at 10 fs. At each selection stage rank by mean credit, pass count and mean utility with lexicographic ties. Lock one winner per seed and arm. Choose a representative of each arm by the same validation score before running the test. The hand-edited control was chosen from six development runs with the default warm start. Its design is fixed in the settings.

Test each locked champion on **24 starts**. Each of three loads gets all eight odd starting teeth. Rotate among three periods and use two cold starts per load. Keep the perturbations paired between programs. For the representative of each arm and controls, repeat two starts per load at 2.5 fs and over four complete cycles at 5 fs. Keep the ordinary 5 fs full-cycle comparison primary.

The primary estimate is mean held-out credit of model-initialized self-play minus uniform-initialized self-play over seeds and stresses. Report pass fractions and the two frozen-prior controls alongside. Resample whole seeds and paired starts within loads, retaining the same case resample across seeds. Use the central 95% interval of 8,192 draws as a sensitivity check. Four seeds on one gear train give limited evidence of generality. No outcome here selects the original model, its adapters or any two-rotor result.

### Training rule

The [player](../src/nanollm/transmission/play.py) samples eight current proposals each round. Each opponent independently uses the same policy with probability one half and a uniformly chosen snapshot including the current one otherwise. For a pass, utility is 0.45 + 0.55 times credit. A violation has negative utility based on clearance, phase, travel and reaction. An unresolved engagement scores −1. Average the worst utility and the mean utility across the three trials of each proposal. The current player receives half the sign of its margin and half the hyperbolic tangent of twice that margin. The opponent receives the negative.

For the two learning arms update the nine arrays of logits by Adam ascent on reward times log probability. Differentiate through the 20% exploration mixture. Keep the opponent fixed for this update and shrink the distance to the opening logits by 2% per round. The other two arms use the same proposal counts with frozen logits. This optimization changes the proposal distribution for this machine. Only the earlier paired league changed the language model.

Each arm and seed uses 192 proposed machines in 576 short trials followed by 64 qualification trials and 12 full cycles. The script can resume a completed round. Keep just one writer per experiment directory. Reproduction requires the reference library, the compiled kernels and the two recorded distributions.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
sh scripts/build-contacts.sh
python scripts/idler_study.py fit --arms uniform uniform_play --workers 5
python scripts/idler_study.py fit --arms model model_play --workers 5
python scripts/idler_study.py lock
python scripts/idler_study.py test --workers 5
python scripts/idler_study.py verify
```

## What survived a full turn

[Inspect eight installations](../examples/idler/train.html) · [All scores and selected programs](../reports/idler.json)

The four seeds in each arm contributed one validation winner each. Under 24 fresh combinations of load, period, start, offsets and contact scale per winner, **self-play with the model prior had no demonstrated advantage**. Its mean credit difference from uniform self-play was −0.0170 with a paired 95% resampling interval from −0.0771 to +0.0296. By credit it won twice, tied 87 times and lost seven times.

| Proposal distribution | Passes / 96 | Mean credit | Collisions | Completed over 8 nN |
| --- | ---: | ---: | ---: | ---: |
| Uniform, fixed | 0 | 0.0000 | 26 | 70 |
| Uniform, updated | 7 | 0.0391 | 9 | 77 |
| Model, fixed | 9 | 0.0527 | 8 | 79 |
| Model, updated | 4 | 0.0221 | 17 | 75 |

Three additional completed uniform self-play trials failed on clearance alone. All four model self-play passes came from one seed, 87881, at the reverse load of −840 pN nm. Of its arm’s 75 completed failures, 57 also lost clearance and 15 also exceeded the phase limit. Five did both. Count each failure once in the table.

The manual control passed 6/24. The original, greedy and uncut version of the model self-play mount each passed 0/24. The viewer uses a separate, **nominal** forward cycle of 800 ps at +900 pN nm. No candidate shown meets all limits on that request. The manual peak is 8.118 nN, the fixed model representative reaches 9.288 nN and the model self-play representative reaches 13.605 nN. Select a design to see its separate 24-case test count.

### Repeat a particular installation

Use `--policy` to name a validation representative, an explicit seed such as `model-96079` or a control. The report fixes the nine integers. `--case` reconstructs both spacing errors, both axial errors, the interaction scale, signed torque, period, initial tooth and ramp. Omit it for a nominal run. Substitute `--program` for `--policy` to try a different geometry on the same installation.

```sh
nanollm idler artifacts/examples/idler/nominal --policy model_play
nanollm idler artifacts/examples/idler/full --policy model_play --case 15
nanollm idler artifacts/examples/idler/fine --policy model_play --stage refine --case 3
nanollm idler artifacts/examples/idler/long --policy model_play --stage endurance --case 3
```

The test panel numbers its 24 cases from zero. Each smaller panel uses test cases 1, 7, 9, 15, 17 and 23, in that order. Check 16 pitches at 5 fs in `test`, 16 at 2.5 fs in `refine` and 64 at 5 fs in `endurance`. Only the four validation representatives and four controls entered the smaller panels. Two of the 48 pass flags changed at the finer step, both on the manual control.

One of 48 four-cycle checks passed. The 26,170-atom model self-play assembly `52 59 18 1 5 15 3 2 14` started from rest at tooth 15, −840 pN nm and 53 ps per pitch. Its output completed four turns in 3,418.5 ps. The primary Spark run delivered 55.65% with a 7.276 nN peak. Rebuilding the same installation on the Mac delivered 55.72% with a 7.970 nN peak. Such sensitivity makes a single long pass weak evidence about reliability.

This last result motivates an exploratory [sensitivity check](../scripts/idler_margin.py) of just that installation. Repeat all four turns at steps of 5, 2.5 and 2 fs. At 5 fs also shift each mesh separately by ±0.01 Å in each mounting dimension. The script keeps all eleven trajectories, compares each turn’s three peaks to the whole-run maximum and records the architecture and native code hashes. Use a fresh report path when repeating it elsewhere.

```sh
python scripts/idler_margin.py --report artifacts/idler-margin.json
python scripts/idler_margin.py --report artifacts/idler-margin.json --verify
```

On the Mac, the [11 checks](../reports/idler-margin.json) completed all four turns. At 2.5 and 2 fs the nominal peak was 7.27598 and 7.27597 nN, respectively. The delivered fractions were 55.44% and 55.98%. At 5 fs, three of eight shifts of just 0.01 Å pushed the peak above the 8 nN limit.

| Shift from the endurance installation | −0.01 Å peak | +0.01 Å peak |
| --- | ---: | ---: |
| First center distance | 8.46 nN | 7.24 nN |
| First axial offset | 7.29 nN | 7.26 nN |
| Second center distance | 7.27 nN | 10.36 nN |
| Second axial offset | 9.39 nN | 7.29 nN |

The step size also affected the original installation. To distinguish numerical and mounting effects, repeat **all eight** displacements at 2.5 and 2 fs, including the five that passed. `python scripts/idler_steps.py` reads the preceding report and requires the same original native libraries. Repeat with `--verify` to recompute each summary from the stored motion.

The [16 smaller-step reruns](../reports/idler-steps.json) all completed the four turns. The number of passes went from 5/8 at 5 fs to 7/8 at 2.5 fs and 4/8 at 2 fs. Only three installations gave the same verdict at every step. Moving the second shaft pair 0.01 Å closer or increasing its axial offset by 0.01 Å passed all three. Moving the same pair 0.01 Å farther apart failed all three, with peak reactions of 10.36, 10.65 and 10.74 nN.

At 2 fs the negative shift of the first axial offset failed even though the peak was just 7.29 nN. The closest contact reached 0.67693 diameters, below the 0.68 clearance threshold. Three of eight decisions differed even between the two smallest steps. Counting the model's original four-turn success as a reliable gearbox would overstate the evidence.

## Reusing the match data

```sh
python scripts/idler_report.py
```

The builder reconstructs each policy and historical opponent from its seed. It checks the selected actions, hashes, physical accounting and final decisions, then reads back the typed Parquet files. The `idler_motion` configuration holds 9,216 training measurements, 1,216 validation measurements and 576 test measurements. The 3 stages overlap in their use of this machine family. Split names describe which measurements each search policy could learn from.

For each training round, group by `label`, `epoch`, `duel` and `side`. There are three measurements of a move per group and only one payoff. A policy trained on these results should consume just the request and outcomes available before the current move. Use `provenance/idler/` for the two input prompts, token distributions, exact search recipe and original validation choices. Read [the dataset card](../cards/atompile.md#a-shared-idler) for units and linkage.

To audit the Parquet edition on a second computer, copy the exported `artifacts/atompile/idler` folder, `reports/idler.json` and the reference CAD. Run `python scripts/idler_report.py --verify`. The [portable replay](../src/atompile/idler_replay.py) recreates both priors, samples the complete sequence of programs, checks each opponent and replays the updates and qualification decisions. It allows absolute differences up to 2 × 10⁻¹⁵ in calculated rewards and finalist means for platform differences in sums and hyperbolic tangents. Moves, opponent indices, saved files and winners must match exactly. The native run verifier requires the original arithmetic for byte-identical intermediate records.
