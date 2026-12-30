# Reading nanoLLM

[Run a match in under a minute](../README.md#run-a-match-in-under-a-minute) · [Open a gear simulation](../README.md#run-the-gears-on-your-cpu) · [Choose a release](../RELEASE.md) · [Read the research question](../project-design.md#research-question)

## Start with the product you want

| Goal | Start here | Then try |
| --- | --- | --- |
| See the machines | [Machine gallery](../examples/assembly/README.md) · [Watch a gear evolve](../examples/assembly/evolution.html) | [Find a gear under budget](machine-catalog.md) · [Compare load paths](load-paths.md) · [Practice events](machine-practice.md) |
| Train on AtomPile | [Structure and label guide](data.md) · [Elements and formulas](formulas.md) | [Export a sample to ASE](data.md#export-a-labeled-sample-for-ase) or read a [few tables](../RELEASE.md#download-selected-tables) |
| Use the language model | [Base model comparison](comparison.md) · [Seven v1 adapters](training.md#how-the-seven-adapters-fit-together) · [Motor Repair](motor-league.md#get-the-released-motor-adapter) | [Run a new design on the Spark](training.md#run-one-design-on-the-spark) or [replay on CPU](full-turns.md#replay-gpt-oss-on-a-cpu) |
| Build an agent | [Repair an actual simulation](repairs.md#train-another-policy) · [Play on saved outcomes](../examples/drive/README.md) · [Compare observation budgets](../project-design.md#what-can-the-designer-see-before-committing) | [Gymnasium and PettingZoo](../examples/drive/README.md#gymnasium-and-pettingzoo) · [Change motor torque during a run](starting-speed.md#try-a-new-controller) |
| Reproduce a result | [v1 manifests](../RELEASE.md#recover-the-exact-v1-files) · [Later experiments](../RELEASE.md#download-the-follow-up-experiments) | [Test and build instructions](../AGENTS.md#checks) · [Chronological log](log.md) |

## Follow a question

1. **Can the model pick a useful mounting?** Start with [full turns](full-turns.md) and the [definition of delivered work](motion.md#work-and-admissibility). Compare [robust labels](robust.md), [nonredundant proposals](disjoint-turns.md), [adversarial testing](stress-play.md), [atomic contacts](contact-fields.md) and [approximate motion](fast-turns.md).
2. **Can it change the design after a failure?** See [revision](revision.md), [five experiments per request](five-probes.md), [tooth synthesis](synthesis.md), [whole programs](library.md) and [joint edits and placement](joint-design.md#what-changed-on-the-112-reserved-requests). Check each study's fixed rules and lookup controls.
3. **Can it drive a real load in the simulator?** Compare [steady torque](torque.md), [a movable shaft](radial.md), [commissioning](commission.md), [driving either shaft](backdrive.md) and [adding an idler](idler.md). The [4:1 reducer](four-to-one.md) led to a [free idler](free-idler.md), [speed feedback](feedback.md), [initial speed tests](starting-speed.md), [cold starts in both directions](bidirectional.md) and [tooth indexing](tooth-index.md).
4. **Do the mechanics survive a change in assumptions?** Follow [nanotube bearings](bearings.md), [contact forces](contacts.md) and [local hydrogen motion](hydrogen.md). For crossed shafts, start with [prescribed speed](bevel.md), then try a [torque limit](bevel-motor.md) and a [smaller motor](bevel-control.md).

## Active experiments

| Study | What the new experiment checks |
| --- | --- |
| [Shaping the body without a template](body-topology.md#did-updating-the-map-help) | Updating the map retained 69–73% of the stiffness after cutting 10% of pair mass. [Follow each cut](../examples/assembly/evolution.html). |
| [Adding a few carbon chains](reinforce.md#how-much-material-did-the-lightest-pass-need) | Restoring 322.366 Da to a failed design yielded a pair 16.50% lighter than the reference. Three drawings passed, five failed and ten remained unresolved. |
| [Repairing a gear that bends too far](regrow.md) | All 25 distinct repairs recovered. [The closest](regrow.md#how-close-did-the-repairs-come) still bent 0.407 millidegrees too far. |
| [Where to push on the gear](sectors.md) | [Ridge regression](sectors.md#what-worked-on-the-new-gear-bodies) chose an all-sector pass on 69.5% of menus, compared to 40.0% for self-play. Only [three of fifteen predicted successes](sector-flex.md#did-the-spring-winners-also-pass-with-a-free-rim) passed both arcs in AIREBO. |
| [A compact gear under load](compact-drive.md) | Keep the pair under 82.5% of the original mass. Try a compliant gear on two motors with 64 starts at each spacing. |
| [One rim across many settings](fixed-rim.md) | [Five edits](../examples/assembly/five-teeth.png) each hurt alone but together reduced worst squared torque error by 2.40% on the training grid. They [increased it by 10.85%](fixed-rim.md#did-the-five-teeth-transfer) on the new grid. [Try all 32 combinations](../examples/assembly/five-teeth.html). |
| [Combining single-tooth edits](tooth-combinations.md#did-the-120b-designer-use-combinations) | All nine trained ranked designers chose the independent winner at each tooth on all 480 held-out requests. [Repeating cut 0](probe-swaps.md#what-happened-with-one-fixed-drawing) beat every submitted method in the follow-up. |
| [What does feedback buy?](probe-swaps.md#did-the-right-feedback-improve-the-drawing) | Changing the supplied readings changed 93% of untouched GPT-OSS drawings. The correct readings gave no mean advantage. The Greedy rule benefited at every displacement. |
| [One more simulation](pair-trial.md) | With 49 measurements known, which of 432 nearby pairs should get the last try? Transferring interactions from a nearby installation captured 84% of the possible gain in training. |
| [Changing two teeth](distant-teeth.md) | Only one of 1,080 pairs beat the starting rim on the training grid. [Find it from the single changes](../examples/assembly/tooth-puzzle.md). |
| [One Tooth](one-tooth.md#did-the-training-gain-survive) | Guided self-play beat the additive rule on seven of 32 new installations and lost on 25. [Inspect a failure](repair-tables.md). |
| [Reading one edit at a time](edit-ranking.md#did-the-gears-improve) | On 335 new bodies, separate ratings raised the self-play score from 0.503 to 0.561. Adding counts gave 0.602. The largest estimated net gain gave 0.758. |
| [Choosing both ends of an edit](open-exchange.md) | Can the model move material to strengthen a gear under local loads when it can choose any legal pair of exposed chains? |
| [Do the edits work on a flexible wheel?](flexible-exchange.md) | Compare six methods on six fixed gears. Require a stiffness gain in both sectors and a return to the unloaded shape after all eight pushes. |
| [Trading material at fixed mass](material-swaps.md) | What can a shape gain by putting back one chain of carbon and removing another of the same length? |
| [How light can a stiff gear be?](body-limit.md) | At 85% of the starting mass, even the best allowed cut retains at most 75.12% of the spring score. Check the mathematical bound from integer data. |
| [Resistance to twist](body-response.md#did-the-better-spring-score-predict-the-stiffer-gear) | The spring model found stiffer designs in both families but predicted the wrong winner. |
| [Three gear bodies](body-cuts.md) | Two shapes reduce total mass by 10% with the same teeth. [See the openings](../examples/assembly/body.html) or [check the limits of tooth edits](shape-budget.md). |
| [Mounting changes](mounting-changes.md) | When the teeth stay the same, how much of the change comes from shaft spacing, axial offset and starting register? |
| [Designer updates](controls.md#did-updating-gpt-oss-improve-the-machine) | Updating GPT-OSS passed all four starts on 144 installations, frozen GPT-OSS on 137. The score difference was inconclusive. [Repeat the comparison](controls.md#compare-the-designs-from-the-public-tables). |
| [A steady torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down) | Only 10 of 192 self-play installations passed all four starts. [Rebuild positions and velocities in ASE](fixed-torque.md#replay-a-launch-as-atoms). |
| [Seven practice events](machine-practice.md) | Choose designs under mass and size budgets, judge load cycles, forecast a failure and repair a draft. [Open the questions](../examples/benchmark/README.md). |
| [Changes that persist after unloading](rim-recovery.md#which-gears-returned) | Of 416 completed releases, 17 settled at a lower energy. All 17 followed positive torque. [Inspect the atomic positions](rim-responses.md#read-one-release). |
| [Follow a change atom by atom](rim-histories.md) | Trace each positive push, reverse attempt and sampled path on six drawings. Keep shared starting shapes together. |
| [Can a reverse push restore the previous shape?](rim-reversal.md) | Start at the changed zero. Reverse the torque and release it. Check for two complete cycles on all 17 earlier misses. |
| [Two paths between the same two shapes](shape-change.md) | Bending lowered the sampled peak for all [15 resolved histories](shape-change.md#did-bending-lower-the-peak). With the original positive torque, just three still favored bending. Two other histories missed the force tolerance. |
| [Local bending and recovery](rim-arcs.md#what-changed-when-we-released-the-rim) | All three bodies returned after every load. None passed the prescribed deflection at any of eight locations. |
| [Sharing a torque](shared-load.md) | Can several pushes on a free rim give enough resistance? The four selected sectors cut peak motion by 9.57% on the reinforced gear. All 30 pushes exceeded the ceiling. |
| [Rim thresholds](rim-thresholds.md) | The highest joint passes tested were 388, 408 and 458 pN nm. [Inspect the two signs at 409](../examples/assembly/sharing.html). |
| [Service loads](service-loads.md) | Test all four axes at 875, 1,070 and 1,265 pN nm. [Choose a gear under a mass limit](rim-limits.md#find-the-lightest-working-shape). |
| [Opposed loads](opposed-loads.md) | Only the solid reference passed all eight pushes. The free cut had no valid initial zero. [After matching the preparation](conditioned-rim.md#what-changed-after-preparation), both competing shapes recovered but bent too far on all four opposing pairs. |
| [Load paths](load-paths.md#which-gear-was-lightest-after-the-load-test) | Nine irregular openings saved 2.11% in pair mass against the lightest regular design to pass all eight static load and recovery tests. [Compare the ten bodies](../examples/assembly/paths.html). |
| [Reading the direction of a load](warm-rim.md) | Can a moving rim distinguish positive from negative torque after heating? Compare the reference with two lighter gears under the same supports. [Score a single trace](rim-signals.md#guess-the-sign). |
| [A compliant gear](compliance.md) | [Five of eleven](compliance.md#which-designs-passed-both-cycles) passed two load and release cycles. The lightest weighs 10.28% less than the reference pair. [Continuing the cuts](lighter-gears.md#how-light-was-the-best-passing-pair) saved 15.54% at the same required load. |
| [Adding back material](reinforce.md) | Can local changes save mass against the lightest passing pair by filling one or two short carbon chains per step? |
| [From an edit to a force measurement](elastic-gears.md) | Follow the carbon IDs through each change, check the stored force on each atom and distinguish the two definitions of applied torque. |
| [Flexible teeth in contact](loaded-mesh.md) | Check whether a pattern that reduces torque variation on rigid bodies keeps the advantage after both gears deform together. |
| [Five carbon chains](five-chains.md#how-many-chains-were-necessary) | Keeping just C and D gave a passing pair 16.63% lighter than the original. [Inspect all 32 drawings](../examples/assembly/chains.html). |
| [A smaller rim on a lighter gear](balanced-rim.md) | Can we save 17.5% of pair mass, stay balanced and retain the required deflection? Compare two ways to choose a cut at the same mass. |
| [Two chains at equal mass](paired-chains.md#did-the-lightest-repair-survive-the-second-test) | One of six repairs passed AIREBO. All six reached the angle limit before loading under AIREBO-M. |
| [Sensitivity to the force model](force-choices.md#which-designs-passed-both-models) | Only the ring with six regular openings passed both models. The reinforced gear reached the angle guard before loading in AIREBO-M. |
| [Two force models at two diameters](two-rims.md) | Transfer the twelve earlier passing bodies to the lightest minimum rim. Predict the lightest pair that works under both AIREBO and AIREBO-M. |
| [Minimum follower diameter](small-rim.md#how-small-could-a-compliant-follower-be) | At 10.4155 nm, 18 of 36 followers passed the isolated compliance test. The lightest passing pair was 16.45% lighter than the reference. Motion is a separate requirement. |
| [Designing all sixteen teeth](whole-pattern.md#did-self-play-improve-the-complete-gear) | Self-play reduced worst-load cost by 3.42% against supervision. A repeated tooth chosen at the nominal mounting still did better. [Play a round on a CPU](pattern-tables.md). |
| [Angular resolution](angular-resolution.md) | Can an irregular gear still win on unseen angles if we choose the teeth using a finer grid? |
| [Individual tooth shapes](mixed-teeth.md) | An [irregular pattern](mixed-teeth.md#did-a-repeating-pattern-win) reduced stationary torque error by 3.09% against a uniform tooth on the search grid. [Quadrupling the angles](mixed-teeth.md#what-happened-between-the-sampled-angles) reversed that result to 5.24% more error. |
| [Five Loads](five-loads.md#how-much-torque-did-the-lighter-gears-deliver) | Under a 90% mass budget, ten pairs reached about 1,141 pN nm at prescribed speed. At steady torque none passed every start. [Check a body and its loading history](gear-bodies.md). |
| [Reverse clearance](brake-margin.md#what-changed-when-we-eased-the-brake) | Easing the brake by 0.1% turned a narrow pass into a failure. Changing follower inertia with the atoms fixed reproduced all twelve donor minima. |
| [Brake torque and power](brake.md) | Recover the mean resisting torque and the share of brake work due to changes in output speed. |
| [Mounting Repeats](mounting-repeats.md#what-changed-at-a-smaller-step) | The change from 5 to 1.25 fs reversed 315 of 3,048 torque decisions and left 12 of 128 sites with no common winner. [Try the training labels](mounting-repeats.md#check-the-labels-without-a-model) or [combine training editions](installation-groups.md). |
| [One rebuild after a failure](rebuild.md#did-a-single-retry-improve-the-installed-gear) | All eight starts passed at 31 sites with the draft, 47–50 with self-play and 61 with a rule based on nearby installations. [Compare two repairs](../examples/assembly/rebuild.html) at [sites 20 and 74](rebuild.md#how-much-better-was-the-best-rule), [try a replacement](rebuild.md#try-the-repair-on-another-installation) or [recover atomic positions](rebuild.md#restore-a-measured-start-as-atoms). |
| [Correcting one mounting](shims.md) | [Self-play](shims.md#did-self-play-improve-the-mounting) scored 0.4109 and the best training correction 0.4229. [Inspect all starts](../examples/assembly/shims.html) or [fit your own installation](shims.md#choose-a-mounting-for-a-new-installation). |
| [GPT-OSS drive selector](drive-selector.md) | [Self-play](drive-selector.md#did-the-opponent-improve-selection) scored 0.3590 and supervision 0.3600. [Compare the choices](../examples/assembly/choices.html) or [replay a group](drive-selector.md#replay-the-selector-without-a-model). |
| [One transmission for two drives](two-drives.md) · [Inspect eight starts](../examples/assembly/drives.html) · [Run your own](two-drives.md#change-the-teeth-or-mounting) · [Play against a tester](two-drives.md#play-against-an-installation-tester) | The [new tooth choice](two-drives.md#did-the-additional-tooth-choices-help) passed all eight starts on 13 of 192 installations, the catalog machine on 9, and the original parent on 17. |
| [Motor League](motor-league.md) · [Play one training round](motor-league.md#play-one-training-round) | The selected machine passed all four starts on [16 of 192 installations](motor-league.md#did-training-under-torque-improve-the-machine). As an editor, Motor raised [single-start passes](motor-league.md#did-one-motor-repair-help) from 154 to 179 of 384 over supervision. |
| [A permanent machine](permanent.md) | Can we take a single transmission from the last round of GPT-OSS self-play and use it unchanged on new installations? |
| [Training a six-token repair policy](repair-training.md) | Does live self-play improve the 120B designer beyond imitation? |
| [Filtering the supervision](repair-credit.md) | Do commands that improved the actual machine teach a better repair policy? Can we reuse self-play to learn preferences? |
| [Two-step repairs](repairs.md) | Can a 95B language model use four real simulation results to select better edits under fresh installation errors? |
| [Loaded teeth](static-load.md) | Do the teeth and shaft balance the same torque after local deformation? |
| [Continuous disturbances](rivals.md) | Does a learning tester lead to a more robust permanent build than random stress tests on the same budget? |
| [Measuring speed](bevel-launch.md#what-happened-after-36-ps) | The timestep changed the ranking. [Exchanging recorded commands](bevel-open-loop.md#what-happened-when-we-exchanged-commands) explains most of the change in reverse tracking. |
| [Flexible shafts](bevel-launch.md) | Do the motor and teeth report the same speed during a 9 ps launch? What if a [second model takes over](bevel-launch.md#what-if-a-second-model-takes-over-during-the-reversal)? |
| [Forces on the same atoms](bevel-forces.md) | Does a second force model agree at [fixed and relaxed poses](bevel-flex.md)? What do electronic calculations on smaller pieces say? |

The [release guide](../RELEASE.md) separates the frozen v1 files from the later work. A pass in one study need not count as a pass in another. Compare the load, duration, allowed adjustments and failure rules before comparing numbers.
