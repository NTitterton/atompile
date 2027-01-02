# Reading nanoLLM

[1.0.0 guide](release-1.0.md) · [Quickstart](../README.md#try-it) · [Examples and commands](../GUIDE.md) · [Results by question](../RESULTS.md) · [Two ways to improve a gear](../RESULTS.md#two-ways-to-improve-a-gear) · [Choose a release](../RELEASE.md) · [Research question](../project-design.md#research-question)

## Start with the product you want

| Goal | Start here | Then try |
| --- | --- | --- |
| See the machines | [3D gallery](../site/README.md) · [Replay method](gallery-motion.md) · [Machine gallery](../examples/assembly/README.md) · [Watch a gear evolve](../examples/assembly/evolution.html) | [Find a gear under budget](machine-catalog.md) · [Compare load paths](load-paths.md) · [Practice events](machine-practice.md) |
| Compare designers | [AtomBench](atombench.md) · [All prompts](atombench-data.md) · [Two transfer tests](atombench-transfer.md) · [Try the practice questions](../examples/benchmark/README.md#try-it-yourself) · [Read the event scores](machine-practice.md#what-did-the-models-get-right) | [Score your own answers](practice-tables.md#score-a-submission) · [Reorder the options](practice-pairs.md#which-machines-did-the-models-prefer) |
| Train on AtomPile | [Structure and label guide](data.md) · [Elements and formulas](formulas.md) | [Export a sample to ASE](data.md#export-a-labeled-sample-for-ase) or read a [few tables](../RELEASE.md#download-selected-tables) |
| Use the language model | [Base model comparison](comparison.md) · [Seven v1 adapters](training.md#how-the-seven-adapters-fit-together) · [Motor Repair](motor-league.md#get-the-released-motor-adapter) | [Run a new design on the Spark](training.md#run-one-design-on-the-spark) or [replay on CPU](full-turns.md#replay-gpt-oss-on-a-cpu) |
| Build an agent | [Repair an actual simulation](repairs.md#train-another-policy) · [Play on saved outcomes](../examples/drive/README.md) · [Compare observation budgets](../project-design.md#what-can-the-designer-see-before-committing) | [Gymnasium and PettingZoo](../examples/drive/README.md#gymnasium-and-pettingzoo) · [Change motor torque during a run](starting-speed.md#try-a-new-controller) |
| Reproduce a result | [13 recorded decisions](release-1.0.md#replay-the-seven-adapters) · [v1 manifests](../RELEASE.md#recover-the-exact-v1-files) · [Later experiments](../RELEASE.md#download-the-follow-up-experiments) | [Test and build instructions](../AGENTS.md#checks) · [Chronological log](log.md) |

## Follow a question

1. **Can the model pick a useful mounting?** Start with [full turns](full-turns.md) and the [definition of delivered work](motion.md#work-and-admissibility). Compare [robust labels](robust.md), [nonredundant proposals](disjoint-turns.md), [adversarial testing](stress-play.md), [atomic contacts](contact-fields.md) and [approximate motion](fast-turns.md).
2. **Can it change the design after a failure?** See [revision](revision.md), [five experiments per request](five-probes.md), [tooth synthesis](synthesis.md), [whole programs](library.md) and [joint edits and placement](joint-design.md#what-changed-on-the-112-reserved-requests). Check each study's fixed rules and lookup controls.
3. **Can it drive a real load in the simulator?** Compare [steady torque](torque.md), [a movable shaft](radial.md), [commissioning](commission.md), [driving either shaft](backdrive.md) and [adding an idler](idler.md). The [4:1 reducer](four-to-one.md) led to a [free idler](free-idler.md), [speed feedback](feedback.md), [initial speed tests](starting-speed.md), [cold starts in both directions](bidirectional.md) and [tooth indexing](tooth-index.md).
4. **Do the mechanics survive a change in assumptions?** Follow [nanotube bearings](bearings.md), [contact forces](contacts.md) and [local hydrogen motion](hydrogen.md). For crossed shafts, start with [prescribed speed](bevel.md), then try a [torque limit](bevel-motor.md) and a [smaller motor](bevel-control.md).

## Follow the measurements

| Start here | Check for yourself |
| --- | --- |
| [How much gear can we cut away?](balanced-gears.md) | Compare two repairs of equal mass. Follow the [bonds to each spoke](bond-routes.md), the [order of cuts](trimmed-gears.md) and the [twist measurements](two-twists.md). |
| [Can we keep the original shape?](gear-recovery.md) | Compare preparation with a carbon exchange. [Track 952 sites](rim-patch.md), test [four exceptions](steady-patch.md) or see what happens [over a sequence of loads](load-sequences.md). |
| [What if the initial state changes?](sector-restarts.md) | Check a [close decision at 409 pN nm](torque-precision.md). For a heated gear, [infer the sign of the load](torque-reading.md) and [change just the step size](same-temperature.md). |
| [Which starts did we gain or lose?](tooth-launches.md) | Keep the start, direction, drive and timestep together. See [how many atoms have to move in the solver](rotation-cost.md). |
| [Choose a better gear body](ranking-tables.md) | [Regroup the same prompts](ranking-batches.md), [exchange two chains](exchange-tables.md) or [let GPT-OSS see only one chain at a time](single-chains.md). |
| [Repair one fixed rim](fixed-tables.md) | [Pick a full pattern from single edits](combination-tables.md) or [give the designer the load that caused the worst miss](feedback-tables.md). |

Several studies are in progress. Check the [release list](../RELEASE.md#download-the-follow-up-experiments) before downloading.

## Active experiments

| Study | What the new experiment checks |
| --- | --- |
| [Does the gear need all six changes?](restore-symmetry.md) | Turn off each departure from the repeating tooth one at a time and in every combination. Can a simpler pattern cover all of the original successful starts? |
| [What if we put one tooth back?](five-edits.md) | Follow one five-edit wheel into direct contact tests at three step sizes and track the starts it gains or loses. |
| [Will the edited gear hold the load?](loaded-edit.md) | Let the five-edit wheel flex and compare the same 64 signed load cases with the six-edit parent and Uniform. |
| [Answer the nine public tasks](direct-events.md) | Can the trained attention adapters select better edits from ordinary prompts without their task-specific scoring rules? Compare GPT-OSS, its tuned players and Inkling. |
| [Why did the same adapters repair 67 gears and 193 gears?](edit-readout.md) | Change the question format, voting, subtraction of the frozen scores and the historical estimate one step at a time. |
| [Two patterns at a stronger brake](crossed-gears.md) | Hold the mounting at 81.5 Å and compare three interiors with two tooth patterns each. [Gear Service](gear-service.md) joins the signed and rotating tests to twelve earlier drawings. |
| [Cut Walk](cut-walk.md) | Change one cut at a time at the same mass. Does feedback help a designer improve the best wheel in three exchanges? |
| [Five Brake Design](five-brake-design.md) | Fill two missing teeth. Which starts survive five brake settings and how much useful work reaches the follower? |
| [Eight Moves](eight-moves.md) | Put each of the 16 teeth under the same designer’s control. Does it help to see its own earlier edits? |
| [Rim Replays](rim-replays.md) | Get the starting wheels separately, then trace all eight decisions to the prompts and five-brake scores. |
| [Does the answer fit this wheel?](matched-cuts.md) | Hold the two missing positions fixed and swap the designer’s choices between four different rims. |
| [Showing the surrounding teeth](outer-pairs.md) | Does making every affected triple visible help GPT-OSS choose two cuts on a new drawing? |
| [Training on finer rewards](reward-steps.md) | Does the same self-play schedule help more on 480 new drawings if both fine grids have to agree during training? |
| [Which choices survive smaller steps?](fine-cuts.md) | Take the same four designers’ answers on all 480 random drawings into two finer fields. |
| [Which motor benefits?](drive-modes.md) | Separate the work gained on shared starts from gains and losses in coverage for each motor and direction. |
| [First Miss](first-miss.md) | Which direction should you test first if a single failed load rules out the gear? Compare 35 schedules against complete scans. |
| [Ranking all the cuts](all-cuts.md) | Test all 207 balanced wheels, including 196 that the first nominations missed. How much does a budget of four tests buy? |
| [Taking four chains off the wheel](four-cuts.md) · [Try a cut](gallery-cuts.md) | Can the GPT-OSS designer keep all eight loads and releases below 122,000 Da? Compare four mass budgets and a spring solve of each proposed shape. |
| [Light Drive](light-drive.md) | Compare five interiors with the same mass, teeth and mount. Ask which clear all eight bends and drive the brake from every start. |
| [Evolving Paths](evolving-paths.md) | Look for new sites to move with every generation. Compare strain-guided and shuffled exchanges at fixed mass, then let the model nominate a wheel. |
| [Two Atoms](two-atoms.md) | Can two carbons restore stiffness where every lighter finalist bent too far? |
| [Remaining Exchanges](remaining-exchanges.md) | Did the two-carbon repair shortlist leave an eight-pass gear behind? |
| [Second Split](second-split.md) | Evolve the supports inside a working wheel. Compare the trained model and an elastic ranking below 121,900 Da. |
| [Split Paths](split-paths.md) | Remove two chains and fill one gap. Compare design rankings based on the original gear and the nearest measured wheel. [Try the adjacent loads](split-paths.md#what-if-the-load-changes-by-five). |
| [Split Mount](split-mount.md) | Test the same starts at three shaft spacings. Try the two related wheels with full torque from rest. |
| [Finer Mount](finer-mount.md) | Halve the shorter time step to 0.625 fs. Count starts that work at every spacing on all three grids. |
| [Move the shaft spacing](mount-window.md) | Keep the same tolerance. Can the split wheel pass all 32 signed starts at five spacings around a closer nominal setting? |
| [Two Bridges](two-bridges.md) | Choose six cuts and two restorations across three mass limits. Estimate how any two edits affect each other before solving a complete wheel. |
| [Paired Supports](paired-supports.md) | Give the same four restoration sites to two damaged wheels. Can the designer adapt the repair to the cuts? |
| [Restoring one carbon path](restored-paths.md) | Take out five chains and put one back. Which placements keep all eight loads working below 122,000 Da? |
| [Torque Bids](torque-bids.md) | Choose one torque on each of four familiar gears. [Bid directly or forecast the signs](torque-bids.md#try-it-with-atombench). |
| [Torque at equal mass](tested-torque.md) | Which of the four nominations below 122,000 Da can take the highest tested load and return? |
| [A push in steps](load-steps.md) · [A second resting shape](second-rest.md) | Does unloading return every atom to its starting position? [Follow one tooth](../site/README.md#follow-one-tooth-after-release), then repeat from the shifted shape. |
| [Smaller trims under load](trim-service.md) | Test thirteen trimmed interiors and [try seven transfers](trim-exchange.md) suggested by five methods. [Drive the six-carbon repair](exchange-drive.md) alongside three equal-mass controls. [Change the angle at rest](start-angle.md) or [change how fast the motor pushes](torque-rise.md) to test why the start direction matters. The [Trim Repairs tables](trim-repairs.md) distinguish a spring forecast, a measurement and a model nomination. |
| [Speed feedback during startup](startup-feedback.md) | Ease off the motor when one gear runs ahead. Compare an 84 ps correction to three fixed commands and full torque throughout. |
| [Six speed readings per shaft](sparse-feedback.md) | Hold the drive for longer between updates. Try readings that arrive late, just the input speed and a clock alone. |
| [Starting alignment errors](angle-tolerance.md) | Test the lighter repair and the regular rim at the unloaded angle, two alignment targets and offsets of half a degree. Score three continuous intervals from one release. |
| [Relaxing a peak contact](peak-contacts.md) | Hold both hubs at the moment of peak rigid force. Compare the support reactions after the teeth can move. |
| [Bending from contact](contact-bending.md) | Relax the same gears far apart. Check how much an atom moves when its partner is present and how much energy the change stores. |
| [Shape before contact](contact-preparation.md) | Measure force on already settled teeth. Check whether two preparation methods reach the same final shape. |
| [Do the launches survive a change of shape?](prepared-launch.md) | Turn the gears after they settle separately. Use the original alignment, transfer an earlier correction or recalibrate each tooth pair. |
| [Can closer shafts restore engagement?](shaft-spacing.md) | Separate changes in tooth shape from changes in inertia. Choose one shaft separation on the even positions and test the odd positions. |
| [Slide one gear along its shaft](axial-search.md) | Try 153 combinations of center distance and axial shift on the prepared parts. Carry one choice to the other positions and a second gear. |
| [Speed feedback on prepared teeth](prepared-feedback.md) | Try the six-reading motor after a separate spacing calibration. Keep the same start for three intervals and both steps. |
| [What happens on the next push?](repeated-loads.md) | Compare two starting states of the same wheel. Apply [two paths of 24 cycles](repair-sequences.md) to four new repairs with the same mass and [recover each atomic state](repair-cycles.md). |
| [Do the models choose the same sites?](site-preference.md) | Check how often a trained policy repeats a location across different wheels. [Limited updates](bounded-chains.md) helped against previous self-play on 96 new wheels. The engineering prior retained the better mean reward. |
| [Repair one tooth](start-repairs.md) | Use only the draft and its starting failures to choose one edit. [AtomBench](atombench-transfer.md#launch) keeps new designs separate from the sixteen repeated examples. |
| [Shaping the body without a template](body-topology.md#did-updating-the-map-help) | Updating the map retained 69–73% of the stiffness after cutting 10% of pair mass. [Follow each cut](../examples/assembly/evolution.html). |
| [Adding a few carbon chains](reinforce.md#how-much-material-did-the-lightest-pass-need) | Restoring 322.366 Da to a failed design yielded a pair 16.50% lighter than the reference. Three drawings passed, five failed and ten remained unresolved. |
| [Repairing a gear that bends too far](regrow.md) | All 25 distinct repairs recovered. [The closest](regrow.md#how-close-did-the-repairs-come) still bent 0.407 millidegrees too far. |
| [Where to push on the gear](sectors.md) | [Ridge regression](sectors.md#what-worked-on-the-new-gear-bodies) chose an all-sector pass on 69.5% of menus, compared to 40.0% for self-play. Only [three of fifteen predicted successes](sector-flex.md#did-the-spring-winners-also-pass-with-a-free-rim) passed both arcs in AIREBO. |
| [A compact gear under load](compact-drive.md#what-happened-on-the-brake) | The best pair under 82.5% mass passed 21 of 64 starts at the closer spacing. None passed at the original spacing. |
| [Measuring between the chosen angles](angle-transfer.md#did-the-advantage-survive) | The irregular teeth went from 2.60% better to 5.03% worse. Using four times as many design angles cut test error by 0.071%. |
| [One rim across many settings](fixed-rim.md) | [Five edits](../examples/assembly/five-teeth.png) each hurt alone but together reduced worst squared torque error by 2.40% on the training grid. They [increased it by 10.85%](fixed-rim.md#did-the-five-teeth-transfer) on the new grid. [Try all 32 combinations](../examples/assembly/five-teeth.html). |
| [Combining single-tooth edits](tooth-combinations.md#did-the-120b-designer-use-combinations) | All nine trained ranked designers chose the independent winner at each tooth on all 480 held-out requests. [Repeating cut 0](probe-swaps.md#what-happened-with-one-fixed-drawing) beat every submitted method in the follow-up. |
| [What does feedback buy?](probe-swaps.md#did-the-right-feedback-improve-the-drawing) | Changing the supplied readings changed 93% of untouched GPT-OSS drawings. The correct readings gave no mean advantage. The Greedy rule benefited at every displacement. |
| [Feedback about loads](load-feedback.md) | [The cue reduced self-play’s gain by 5.82%](load-feedback.md#did-the-load-cue-improve-the-installed-gear) on 960 requests. [Read the probabilities](load-incentives.md#did-anything-change-when-the-top-choice-stayed-the-same) even when the tester always chooses load 7. |
| [One more simulation](pair-trial.md) | With 49 measurements known, which of 432 nearby pairs should get the last try? Transferring interactions from a nearby installation captured 84% of the possible gain in training. |
| [Changing two teeth](distant-teeth.md) | Only one of 1,080 pairs beat the starting rim on the training grid. [Find it from the single changes](../examples/assembly/tooth-puzzle.md). |
| [One Tooth](one-tooth.md#did-the-training-gain-survive) | Guided self-play beat the additive rule on seven of 32 new installations and lost on 25. [Inspect a failure](repair-tables.md). |
| [Reading one edit at a time](edit-ranking.md#did-the-gears-improve) | On 335 new bodies, separate ratings raised the self-play score from 0.503 to 0.561. Adding counts gave 0.602. The largest estimated net gain gave 0.758. |
| [Choosing both ends of an edit](open-exchange.md) | Can the model move material to strengthen a gear under local loads when it can choose any legal pair of exposed chains? |
| [Two orders of the same list](two-orders.md#when-did-combining-scores-change-the-proposal) | Pooling scores from both orders turned 399 of 1,320 self-play decisions into a third choice. |
| [Do the edits work on a flexible wheel?](flexible-exchange.md) | Compare six methods on six fixed gears. Require a stiffness gain in both sectors and a return to the unloaded shape after all eight pushes. |
| [Trading material at fixed mass](material-swaps.md) | What can a shape gain by putting back one chain of carbon and removing another of the same length? |
| [How light can a stiff gear be?](body-limit.md) | At 85% of the starting mass, even the best allowed cut retains at most 75.12% of the spring score. Check the mathematical bound from integer data. |
| [Resistance to twist](body-response.md#did-the-better-spring-score-predict-the-stiffer-gear) | The spring model found stiffer designs in both families but predicted the wrong winner. |
| [Three gear bodies](body-cuts.md) | Two shapes reduce total mass by 10% with the same teeth. [See the openings](../examples/assembly/body.html) or [check the limits of tooth edits](shape-budget.md). |
| [Mounting changes](mounting-changes.md) | When the teeth stay the same, how much of the change comes from shaft spacing, axial offset and starting register? |
| [Designer updates](controls.md#did-updating-gpt-oss-improve-the-machine) | Updating GPT-OSS passed all four starts on 144 installations, frozen GPT-OSS on 137. The score difference was inconclusive. [Repeat the comparison](controls.md#compare-the-designs-from-the-public-tables). |
| [A steady torque](fixed-torque.md#what-happened-when-the-motor-could-slow-down) | Only 10 of 192 self-play installations passed all four starts. [Rebuild positions and velocities in ASE](fixed-torque.md#replay-a-launch-as-atoms). |
| [What if each option goes first?](six-orders.md#did-the-model-recognize-both-outcomes) | All 28 players switched from 96 predicted failures to 96 predicted passes. Balanced accuracy stayed at 50%. [Explore each call](../examples/benchmark/six-orders.html). |
| [Seven practice events](machine-practice.md) | Choose designs under mass and size budgets, judge load cycles, forecast a failure and repair a draft. [Open the questions](../examples/benchmark/README.md). On 96 starts, [both model families missed an entire outcome class](machine-practice.md#recognizing-a-failure). |
| [Changes that persist after unloading](rim-recovery.md#which-gears-returned) | Of 416 completed releases, 17 settled at a lower energy. All 17 followed positive torque. [Inspect the atomic positions](rim-responses.md#read-one-release). |
| [Follow a change atom by atom](rim-histories.md) | Trace each positive push, reverse attempt and sampled path on six drawings. Keep shared starting shapes together. |
| [Can a reverse push restore the previous shape?](rim-reversal.md#did-a-reverse-pulse-bring-the-rim-back) | None of the 17 reverse pulses restored the earlier shape. All 124 unloaded measurements returned to the changed one. |
| [Two paths between the same two shapes](shape-change.md) | Bending lowered the sampled peak for all [15 resolved histories](shape-change.md#did-bending-lower-the-peak). With the original positive torque, just three still favored bending. Two other histories missed the force tolerance. |
| [Local bending and recovery](rim-arcs.md#what-changed-when-we-released-the-rim) | All three bodies returned after every load. None passed the prescribed deflection at any of eight locations. |
| [Sharing a torque](shared-load.md) | Can several pushes on a free rim give enough resistance? The four selected sectors cut peak motion by 9.57% on the reinforced gear. All 30 pushes exceeded the ceiling. |
| [Rim thresholds](rim-thresholds.md) | The highest joint passes tested were 388, 408 and 458 pN nm. [Inspect the two signs at 409](../examples/assembly/sharing.html). |
| [Service loads](service-loads.md#which-design-worked-across-loads) | Regular cuts won on mass at 875 pN nm and free cuts at 1,070. Only the solid control passed 1,265. [Choose a gear under a mass limit](rim-limits.md#find-the-lightest-working-shape). |
| [Compliance and motion](service-motion.md) | Can the lightest passing gear at 1,070 pN nm start under a brake in both directions? Keep the static and moving tests separate. |
| [The one missed return](prepared-gears.md#what-changed-after-preparation) | The 96% free gear passed 23 of 24 static cycles. One extra push moved it to a new state. From that state it passed 24 of 24, with 0.232 millidegrees to spare. |
| [Repairing the missed return](return-exchange.md#one-push-then-release) | All three trained methods chose the same edit. The solver stopped during the push. In all, 49 edits returned, 21 missed and 18 remained unresolved. |
| [Opposed loads](opposed-loads.md) | Only the solid reference passed all eight pushes. The free cut had no valid initial zero. [After matching the preparation](conditioned-rim.md#what-changed-after-preparation), both competing shapes recovered but bent too far on all four opposing pairs. |
| [Trimming the edges](edge-trimming.md#which-drawings-will-face-the-atomistic-test) | Can the nine irregular openings grow to reach a tighter weight limit? Eight drawings and four matched controls face the same load and recovery tests. |
| [Load paths](load-paths.md#which-gear-was-lightest-after-the-load-test) | Nine irregular openings saved 2.11% in pair mass against the lightest regular design to pass all eight static load and recovery tests. [Compare the ten bodies](../examples/assembly/paths.html). |
| [Reading the direction of a load](warm-rim.md) | The late angle separated both pushes on [2 of 24 heated starts](warm-rim.md#could-the-rim-tell-which-way-it-was-pushed). With access to a matching unloaded run it separated all 24. [Score a single trace](rim-signals.md#guess-the-sign). |
| [A compliant gear](compliance.md) | [Five of eleven](compliance.md#which-designs-passed-both-cycles) passed two load and release cycles. The lightest weighs 10.28% less than the reference pair. [Continuing the cuts](lighter-gears.md#how-light-was-the-best-passing-pair) saved 15.54% at the same required load. |
| [Adding back material](reinforce.md) | Can local changes save mass against the lightest passing pair by filling one or two short carbon chains per step? |
| [From an edit to a force measurement](elastic-gears.md) | Follow the carbon IDs through each change, check the stored force on each atom and distinguish the two definitions of applied torque. |
| [Flexible teeth in contact](loaded-mesh.md#did-independent-tooth-cuts-still-help) | The indexed gear worked at 34 more poses. The repeated gear had lower RMS torque error on the 275 common poses. |
| [Held Shapes](held-shapes.md) | Compare signed torque changes and read positions and forces for a 13,880-atom pair. |
| [Released Shapes](released-shapes.md) | Follow the same atom from the drawing through contact and relaxation with the load removed. |
| [Loading each rim again](reloaded-rims.md) | Compare the same driver and applied torque with two different starting states of each follower. |
| [Five carbon chains](five-chains.md#how-many-chains-were-necessary) | Keeping just C and D gave a passing pair 16.63% lighter than the original. [Inspect all 32 drawings](../examples/assembly/chains.html). |
| [A smaller rim on a lighter gear](balanced-rim.md#one-repair-clears-both-limits) | Of 36 drawings within the mass and shaft limits, CD alone passed the static test. [Inspect its two chains](../examples/assembly/compact-cd.png). |
| [Two chains at equal mass](paired-chains.md#did-the-lightest-repair-survive-the-second-test) | One of six repairs passed AIREBO. All six reached the angle limit before loading under AIREBO-M. |
| [Sensitivity to the force model](force-choices.md#which-designs-passed-both-models) | Only the ring with six regular openings passed both models. The reinforced gear reached the angle guard before loading in AIREBO-M. |
| [Two force models at two diameters](two-rims.md#which-design-passed-both-force-models) | The same gear interior won on both rims. On the smaller rim, it saved 3.14% against the regular cut and passed under AIREBO and AIREBO-M. |
| [Minimum follower diameter](small-rim.md#how-small-could-a-compliant-follower-be) | At 10.4155 nm, 18 of 36 followers passed the isolated compliance test. The lightest passing pair saved 16.45%. [No compliant follower passed all the speed starts](small-rim.md#did-the-smaller-gears-work-in-motion) at either mounting. [Recover the atoms](gear-rims.md). |
| [Designing all sixteen teeth](whole-pattern.md#did-self-play-improve-the-complete-gear) | Self-play reduced worst-load cost by 3.42% against supervision. A repeated tooth chosen at the nominal mounting still did better. [Play a round on a CPU](pattern-tables.md). |
| [Best reply](best-reply.md#did-a-stronger-opponent-help-on-new-installations) | Against the learned tester, an exact reply in training led to 46 wins, 27 losses and 887 ties on the original prompt. The gain changed sign between the two test radii. |
| [A route between two winners](tooth-path.md#try-it) | Reach the target without accepting too large an intermediate error. Editing two teeth together reduces the best achievable penalty by 99.24%. |
| [Choosing a gear for a known mix](reversible-teeth.md#what-if-we-know-the-exact-mix) | Seventeen patterns take the lead as the fraction of positive loads increases. On the search grid, a uniform tooth catches up near 59.55%. |
| [Reversible teeth](reversible-teeth.md#which-teeth-survived-the-two-directions) | One change beat the reference at a 40–60% mix of positive loads on [three new grids](reversible-teeth.md#did-a-single-tooth-still-help-on-new-angles). The smallest margins were below a single reading’s rounding increment. |
| [Angular resolution](angular-resolution.md#did-the-finer-grid-help) | A finer search reduced midpoint torque error by 0.14%. [Which direction the load turns](angular-resolution.md#does-it-help-in-both-directions) can reverse the ranking. |
| [One repair after a bad start](launch-repair.md) | Let the designer choose one of 48 edits. [Change the launch report](launch-feedback.md#did-the-right-report-help) or [check the same edits with direct forces](launch-repair.md#which-repairs-held-up-under-direct-forces). |
| [What changes when neighboring teeth differ?](neighbor-repairs.md) | Fit a local estimate on 512 training drawings. Give a GPT-OSS-120B designer the chance to correct it. Test both on a fresh panel and regrade the same repairs with smaller steps. |
| [Does the adversary need to learn?](one-challenge.md) | Compare self-play to practicing against the one condition that all three testers preferred in training. |
| [Does asking for protection change the choice?](keep-every-pass.md) | Change ten tokens while holding the observed launches, marker positions, weights and estimates fixed. |
| [Can a repair preserve every working start?](protected-starts.md) | Make one edit on each of 2,048 new gears. Compare a conditional estimate and a GPT-OSS-120B designer against a tester that can expose lost starts. |
| [Will a consistent gain survive direct contact?](common-gains.md) | Check eight repairs at both direct integration steps. Two must repeat the same recovery without sacrificing any other pass. |
| [Does the useful cut move with the contact?](opposite-teeth.md) | Swap a repair between opposite teeth on 64 fresh drawings. Turn each wheel halfway and score both openings. |
| [Forecast a failed start](tooth-grades.md) | Can the designer predict which neighboring cuts will pass, with eight examples or with a stated rule? |
| [Cross-inspection](cross-inspection.md) | Can the self-play inspector expose a weakness in a designer from another training run? |
| [Marker arithmetic](marker-arithmetic.md) | Where does the first difference appear when we move intact choices, and what happens if we put every visible key in the same place? |
| [Compact Cuts](compact-cuts.md) | Hold every adapter fixed and compare two ways of calculating attention. Count changed scores, decisions, starts and work. |
| [Pair every offer](partners.md) | Give each cut all sixteen possible inspector openings and measure what changes in the vote. |
| [Recheck the lead](marker-refinement.md) | Does the result for independent attention survive a smaller simulation step? |
| [Separate Cuts](separate-cuts.md) | Can a designer compare 16 isolated options without using their positions in the list? |
| [Shuffled Cuts](shuffled-cuts.md) | What does independent shuffling during self-play do to performance on 480 fresh drawings? |
| [Reverse the list](marker-order.md) | When the cuts and openings move separately, which part of the prompt does each player follow? |
| [Three Neighbors](three-neighbors.md) | Change all three cuts independently in 16 new backgrounds. Can one local rule predict all 3,072 direct launches? |
| [Why did an accepted repair lose?](repair-sensitivity.md) | Vary contact grid, inertia calculation and timestep separately on the same 229 edits. |
| [Does the extra cold start survive five brake settings?](cold-loads.md) | Compare both Cold Ring wheels at four more loads and check delivered work on the same starts. |
| [Does the lead survive a third time step?](brake-steps.md) | Repeat the complete starts at 1 fs. Revisit all 195 disagreements at 2.5 and 1 fs. |
| [A third grid for every finalist](third-grid.md) | Measure every five-brake start at 1 fs and compare the chosen rims with Uniform across all fifteen trials. |
| [Bending under load](flexible-finals.md) | Compare the four nomination rules at the same signed poses, allowing both gears to deform. |
| [Close carbons](close-carbons.md) | Locate the atom pairs flagged on every usable pose and compare with each gear relaxed on its own. |
| [Release the load](released-rims.md) | Remove the driver and brake from three loaded positions. Compare each relaxed shape to its isolated control. |
| [Which wheels did the shortlist miss?](rim-survey.md) | Measure every oriented one- and two-tooth change at both finer settings. |
| [Contact Checks](contact-checks.md) | Group 4,998 cases by time step, rebuild the wheels and check the closest atom pairs. |
| [Can another tooth pattern recover a cold start?](cold-ring.md) | Try to beat 119 out of 128 by combining patterns and testing the offspring. |
| [Where should we check a repair?](tooth-context.md) | Compare inspection choices using the two teeth beside the change or two farther away. |
| [Which single start should we inspect?](one-inspection.md) | Given the edit and the original observations, try to expose a broken start in one test. |
| [How many repairs can one launch sweep verify?](repair-budget.md) | Use 128 calls to reject bad edits and verify a gain without losing an old pass. |
| [What is a good first check worth?](first-check.md) | Combine one design choice with a tester’s first guess on each edit. Count the repairs that fit into 128 calls. |
| [Which launches improved at every setting?](shared-gains.md) | Follow all six edits that preserved working starts on three numerical settings into direct contact. |
| [Three successive repairs](three-repairs.md) | Let nine policies change the same gears over three rounds. Test whether centering the correction during training helps. |
| [Choosing teeth for motion](indexed-motion.md) | The [earlier pattern](mixed-teeth.md#did-the-irregular-teeth-help-the-gears-turn) passed 103 starts to the uniform gear’s 111. The [motion search](indexed-motion.md#did-the-irregular-teeth-help) predicted 119 passes for a different irregular pattern. Direct simulation confirmed 118. |
| [Using a repair rule to choose every tooth](cut-order.md) | Rank a space of 4,294,967,296 possible gears. Test the same number of proposals with nearest pairs, single teeth and random choice. |
| [Five brake settings for the same cut pattern](cut-loads.md) | Count the starts that a drawing passes at every load and both step sizes. Check torque, input and output on matched successes. |
| [Individual tooth shapes](mixed-teeth.md) | An [irregular pattern](mixed-teeth.md#did-a-repeating-pattern-win) reduced stationary torque error by 3.09% against a uniform tooth on the search grid. [Quadrupling the angles](mixed-teeth.md#what-happened-between-the-sampled-angles) reversed that result to 5.24% more error. |
| [Tooth recipe](tooth-recipe.md) | Turn a 16-digit drawing into 9,362 ordered atoms and their bonds with a 2 MB download. |
| [Common Drive](common-drive.md) | Give the intact S8 and H16, Shims, Ring 94 and Move 42 the same search over shaft positions. Compare brake work per moving mass on the remaining starts. |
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
