# nanoLLM

[**AtomPile on Hugging Face**](https://huggingface.co/datasets/nicktitterton/atompile) · [**GPT-OSS adapters**](https://huggingface.co/nicktitterton/nanollm) · [**Editions and licenses**](RELEASE.md) · [**Study index**](docs/INDEX.md)

nanoLLM trains **GPT-OSS-120B** to design hydrocarbon gears and nanotube bearings. Give it a load, speed and mounting limits. It chooses parts, edits the teeth and places the shafts. In self-play a second policy looks for installations that make the design fail. The simulator builds the atoms and bonds and measures how much work reaches the load.

[![The adjusted eight-tooth driver in blue meshing with a sixteen-tooth output gear in orange. The light sites are hydrogen.](examples/assembly/adjusted.png)](examples/assembly/learned.html)

*An [assembly of 15,104 atoms](docs/synthesis.md#six-designs-for-one-request) proposed by GPT-OSS-120B after adjusting for how often each tooth cut appeared in training. It passed 9 of 15 simulated stresses on this request.*

[**Machine gallery**](examples/assembly/README.md) · [**Find a gear under budget**](examples/assembly/limits.html) · [**Compare eight starts**](examples/assembly/drives.html) · [**Place the gears yourself**](examples/drive/lab.html) · [**Run a match**](#run-a-match-in-under-a-minute) · [**Simulate a machine on CPU**](#run-the-gears-on-your-cpu) · [**Read a repair offline**](#explore-atompile-offline)

<details>
<summary>More offline examples</summary>

[Switch the five edits](examples/assembly/five-teeth.html) · [Edit individual teeth](examples/assembly/patterns.html) · [Watch the cuts change a gear](examples/assembly/evolution.html) · [Compare three gear bodies](examples/assembly/body.html) · [Compare the first and second release](examples/assembly/settling.html) · [See which atoms stay displaced](examples/assembly/return.html) · [Read the 10% mass challenge](docs/body-cuts.md) · [Inspect six designs for one motor](examples/assembly/learned.html) · [Turn 73,560 atoms](examples/large/assembly.html) · [Estimate a turn](docs/fast-turns.md#try-an-estimate) · [Watch the shaft reverse](examples/bevel/shaft.html) · [Drive around a corner](examples/bevel/drive.html) · [Compare fixed speed with torque](examples/large/motor.html) · [Track a shaft inside a nanotube](examples/placement/drift.html) · [Inspect the failed 4:1 designs](examples/large/reducer.html)

</details>

The viewers work offline. Open the HTML files from a local checkout. The gears come from [Tom Moore’s Diamond Machine Parts](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). All performance numbers here come from simulations.

| Product | What you can do | Guide |
| --- | --- | --- |
| **AtomPile** | Explore 36 million structures drawn from 2.268 TB of verified inputs, train on worked designs or learn from duels | [Find a table](examples/data/tables.html) · [Interactive breakdown](examples/data/breakdown.html) · [Reader and training guide](docs/data.md) · [After v1](docs/data.md#what-came-after-v1) |
| **Designer** | Run GPT-OSS-120B with a trained adapter, or replay its saved predictions on a CPU | [Model comparison](docs/comparison.md) · [Choose a game](docs/training.md#which-game-should-i-start-with) · [Training pipeline](docs/training.md#how-the-seven-adapters-fit-together) · [Run sizes](docs/training.md#how-much-training-ran-on-the-spark) · [Use the Spark](docs/training.md#run-one-design-on-the-spark) |
| **Environment** | Play against frozen policies, revise a mounting after a failed test or design both rotors | [Repair a machine](docs/repairs.md#make-two-edits-on-a-cpu) · [Test a motor on CPU](docs/motor-league.md#test-a-repair-with-a-constant-motor) · [Inspect closest contact](examples/assembly/contact.html) · [Live assembly game](examples/drive/README.md#simulate-your-own-assemblies-during-play) · [Gymnasium and PettingZoo](examples/drive/README.md#gymnasium-and-pettingzoo) · [Designer vs tester](docs/stress-play.md#play-the-training-game-from-machines-v1) · [Right-angle bearings](docs/bevel.md#play-the-bearing-game) · [Geometry programs](docs/synthesis.md) · [Motion tests](docs/motion.md) |
| **Practice benchmark** | Choose a light gear, drive a load under a mass budget, predict a launch or repair a failure | [Try seven questions offline](examples/benchmark/README.md#try-it-yourself) · [All 384 prompts](examples/benchmark/questions.jsonl) · [Read the rules](docs/machine-practice.md#what-counts) · [Compare the results](docs/machine-practice.md#what-did-the-models-get-right) · [Replay a prediction](docs/practice-tables.md#replay-one-player-without-loading-weights) |

## What worked

**Which machine would you pick?** Try the [seven practice events](examples/benchmark/README.md#try-it-yourself) before you [review the answers](examples/benchmark/README.md#review-after-an-attempt). On the 48 questions about moving material inside a gear, self-play lifted the GPT-OSS score from 0.333 to **0.488**. A rule estimating the net gain scored **0.780**. On 96 launch forecasts, every GPT-OSS player always predicted failure and Inkling always predicted success. [Check the scores by event](docs/machine-practice.md#what-did-the-models-get-right) or [see what changed when the options moved](docs/practice-pairs.md#which-machines-did-the-models-prefer). These public questions include familiar machines.

**How light can we make a compliant gear pair?** [CD](examples/assembly/compact-cd.png) kept two carbon chains inside a smaller rim. It was the [lightest static pass among 68 tested drawings](docs/balanced-rim.md#one-repair-clears-both-limits). The pair weighed **112,412.754 Da**, 17.55% less than the solid reference with trimmed teeth. It had just 0.0855 millidegrees of twist to spare. Against a 925 pN nm brake it passed [21 of 64 starts at its better spacing](docs/compact-drive.md#what-happened-on-the-brake), all under speed control. [Compare the static and moving records](docs/balanced-gears.md#does-a-gear-that-bends-also-turn) or [find a gear that meets your limits](examples/assembly/limits.html).

**Does the gear always come back?** A free-form cut under a 96% mass cap passed 23 of 24 static tests. In the one failure, [952 atoms stayed displaced](examples/assembly/settling.png). An extra push established a new reference. From there [the same gear passed 24 of 24](docs/prepared-gears.md#what-changed-after-preparation) with only 0.232 millidegrees of headroom. We chose the preparation after seeing the failure. [Compare both references](examples/assembly/settling.html).

**Can we skip that extra push?** [Move eight carbons](examples/assembly/README.md#can-a-repair-keep-the-original-shape) without changing the mass. Four edits kept the original rim shape in all 24 independent tests. We found them by looking at the first result for all 88 edits. [Compare the repairs](examples/assembly/carbon-map.html) and [check the 92 further tests](docs/steady-patch.md#did-the-repairs-hold-at-other-loads).

**Can a smaller compliant gear still drive a load?** At a follower diameter of 10.4155 nm, [18 of 36 designs](docs/small-rim.md#how-small-could-a-compliant-follower-be) flexed and returned within limits. At the original mounting **none** passed even one paired launch. Moving the shafts 0.218 nm closer helped. The best compliant designs passed 30 of 32 starts at prescribed speed and zero at steady torque. [Follow the same drawings into motion](docs/small-rim.md#did-the-smaller-gears-work-in-motion).

**Does a gear need identical teeth?** [Choosing each tooth independently](docs/mixed-teeth.md#did-a-repeating-pattern-win) cut RMS input torque error by 3.09% against the best repeated tooth on a rigid, stationary grid. [Four times as many input angles](docs/mixed-teeth.md#what-happened-between-the-sampled-angles) reversed the result. At the same mass and size, the selected irregular pattern had **5.24% more error**. On the original grid only [256 of 4.29 billion balanced patterns](docs/mixed-teeth.md#how-common-is-a-better-pattern) improved by more than 3%. All 256 share eight cuts. [A finer search](docs/angular-resolution.md#did-the-finer-grid-help) selected a different pattern with 0.14% lower error at unseen angles. It helped in one direction and hurt in the other. [Inspect tooth 8](examples/assembly/patterns.png) or [change any of the teeth](examples/assembly/patterns.html).

**Can GPT-OSS choose a whole tooth pattern?** On 480 [simulated requests](docs/whole-pattern.md#did-self-play-improve-the-complete-gear), self-play cut worst-load squared torque error by 3.42% relative to supervised training. [Uniform testing](docs/training.md#does-training-the-tester-help) with the same number of designer updates cut it by 5.16%. A fixed repeating tooth still beat the trained designers. [Try a pattern](docs/pattern-tables.md#try-a-round) or [download the players](https://huggingface.co/nicktitterton/nanollm/tree/pattern-players). For [moving material inside a gear](docs/edit-ranking.md#did-the-gears-improve), rating the edits separately helped, but the simplest rule using estimated net gain did better.

**[A lighter gear can flex and return.](docs/five-chains.md#how-many-chains-were-necessary)** Of six repairs with exactly the same mass, one passed. [Adding only two chains](examples/assembly/two-chains.png) to a gear that bent too far gave a pair **16.63% lighter** than the reference. Its follower deflected 39.904–39.913 millidegrees at ±1,000 pN nm inside a target band of 20–40 under AIREBO. With [a second interaction model](docs/paired-chains.md#did-the-lightest-repair-survive-the-second-test), all six hit the relaxation limit before loading. [Try all 32 combinations](examples/assembly/chains.html) or [step through an earlier pair of cycles](examples/assembly/flex.html). This test holds the rim together. When we [loaded just one eighth](docs/rim-arcs.md#what-changed-when-we-released-the-rim), the earlier five-chain repair bent too far at **all eight locations**. It returned after every load. With [the load shared across four sectors](examples/assembly/sharing.html), both directions passed at **408 pN nm** and [one missed at 409](docs/rim-thresholds.md#which-signs-actually-passed).

**How much load can a lighter machine drive?** Under a [90% mass limit](docs/five-loads.md#how-much-torque-did-the-lighter-gears-deliver), ten pairs passed all 32 prescribed-speed starts at 1,200 pN nm. Nine of them failed a reverse start at 925. With steady torque none passed every start at any of the five settings. [Try the machines](docs/gear-bodies.md#reconstruct-a-shape).

**Does the gear still look regular if the search can cut anywhere inside?** [Compare the actual designs](examples/assembly/paths.png). At 94% of reference mass the free search made twelve nearly evenly spaced cuts. At 92% it made nine, including two long irregular cuts. At 1,070 pN nm that nine-opening gear passed all eight static tests and was **2.11% lighter** as a pair than the lightest passing regular pair. At 1,265 it passed only two of eight. A [different gear at 96%](docs/service-loads.md#the-missing-return) passed seven and missed the return requirement after a single negative push. [Explore the ten designs](examples/assembly/paths.html) or [check every result](docs/load-paths.md#which-gear-was-lightest-after-the-load-test).

**Can we cut 10% of the mass and keep 80% of the stiffness?** The best of the first ten [kept 72.87% in a static twist test](docs/body-topology.md#did-updating-the-map-help). Moving carbon chains at fixed mass raised that to [73.06%](docs/material-swaps.md#did-the-spring-winner-pass-the-atomistic-test). A different design reached 80.11% in the spring model used for search, then fell to 70.96% in the atomistic calculation. [See the shapes](examples/assembly/evolution.png).

**With prescribed speed, one design from GPT-OSS self-play improved reliability and the fraction of input work reaching the brake.** The [fixed S8–H16 transmission](docs/permanent.md#which-machine-worked-on-new-installations) passed every start on **149 of 192 new installations**, compared with **124** for the best starting machine. The two used the same teeth. On the 626 starts that both passed, the self-play mounting used 11.8% less input and delivered 2.1% less load work. The fraction reaching the load rose from 62.08% to 68.90%. [Smoother motion](docs/permanent.md#does-this-account-for-the-other-installations) explains most of the small drop in load work.

**What happened under steady torque?** After [training with a steady motor](docs/motor-league.md#did-training-under-torque-improve-the-machine), the selected machine passed every start on **16 of 192** new installations. The design from speed training did so on **14** and the best starting machine on **24**. The trained [repair policy](docs/motor-league.md#did-one-motor-repair-help) did better than supervision on a separate set of installations, passing **179 of 384 starts** versus **154**. Just seven of its 96 repairs passed all four starts. A single opening design accounted for 78% of the score gain. A [fixed pair of cuts](docs/motor-league.md#did-the-editor-match-repairs-to-installations) passed 173 starts without changing any mounting.

**Can the same transmission work with both motors?** In [Two Drives](docs/two-drives.md#did-the-additional-tooth-choices-help), the new tooth design passed all eight starts on 13 of 192 installations. The narrower search passed 9 and the original GPT-OSS parent passed 17. The [selector](docs/drive-selector.md#did-the-opponent-improve-selection) had to pick one machine for each group of four installations. Self-play passed all starts on 11 installations and supervision on 12. [Explore the decisions](examples/assembly/choices.html) or [try a design](docs/two-drives.md#compare-the-recorded-machines).

**Can an installer correct the axes?** In [Shims](docs/shims.md#did-self-play-improve-the-mounting), correcting a known mounting for two measured errors raised complete successes from 10 to 23 of 256 installations. GPT-OSS supervision learned that rule. Self-play passed 21, 22 and 20 in three runs. The 32-neighbor rule passed 27, with an uncertain advantage over the correction. [Inspect the starts](examples/assembly/shims.html) or [try a mounting from training games on CPU](docs/shims.md#choose-a-mounting-for-a-new-installation).

**Moving gear placement improved after self-play.** GPT-OSS-120B beat Inkling 2 Mini Base on the [matched three-seed comparison](docs/comparison.md#result-on-the-spark). Inkling did better on the science questions. We continued GPT-OSS with supervised updates to the last four attention blocks and output head, followed by 1,248,768 self-play duels. On 960 [moving gear requests](docs/training.md#held-out-placement-results), the original model solved 42 on the first try, supervision raised that to 86 and self-play to 175. The gain narrowed to one additional pass in [288 longer trials](docs/motion.md#what-survived-a-full-cycle).

<details>
<summary>Which changes helped the transmission and where it failed</summary>

**The changes worked together.** [Testing all eight combinations](docs/mounting-changes.md#what-worked) showed that narrowing the span alone reduced the number of complete installations to 114. Shifting the follower along its shaft alone reduced it to 65. Doing both brought the count to 146. Changing the starting tooth as well gave 149.

**The advantage depends on the test.** In the [first torque test](docs/fixed-torque.md#what-happened-when-the-motor-could-slow-down) we repeated the 192 installations from the fixed-speed test. The later Motor League used a fresh sample. In the first test, only **10 of 192** installations passed all four starts with the self-play mounting and **13** with the original. The difference was inconclusive. Both mountings finished all 768 starts, but clearance failed on 336 starts for self-play and 99 for the original.

With [flexible teeth at rest](docs/permanent.md#what-held-at-rest-and-turned-under-load), the same self-play mounting held the load in both directions on 6 of 16 installations. The original held 13. [Further relaxation](docs/permanent.md#what-changed-after-more-iterations) raised those counts to 9 and 14. These checks use a different force model from the rigid motion test.

**How much did updating GPT-OSS help?** In a [matched search](docs/controls.md#did-updating-gpt-oss-improve-the-machine) both designers saw measured failures and could keep successful edits. On 192 new installations, updating GPT-OSS passed all four starts on 144, compared with 137 when its supervised weights stayed fixed. The mean score difference was +0.020 with a 90% interval of −0.011 to +0.051. A search using simple mounting changes and a known pair of tooth cuts also reached 144. This leaves the contribution of the weight updates uncertain.

[Reproduce both motor comparisons from 3.5 MB](docs/data.md#compare-two-machines-without-running-a-simulation), [check the fixed-speed numbers in Python](docs/permanent.md#check-the-headline-numbers-in-python), [inspect all 192 installations](examples/assembly/installations.html), [run an exported design on a CPU](docs/permanent.md#inspect-one-installation) or [inspect the gears in motion](examples/assembly/permanent.html).

</details>

<details>
<summary>First proposals on unseen machines and transfer to longer runs</summary>

| First proposal on unseen machines | Original GPT-OSS | Supervised | Self-play | Solvable on the grid |
| --- | ---: | ---: | ---: | ---: |
| Moving gears, 960 requests | 42 | 86 | **175** | 241 |
| Static gears, 960 requests | **267** | 196 | 245 | 450 |
| Bearings, 512 requests | 501 | **504** | 491 | 512 |

These are pass counts. The placement adapter has 2,904,192 trainable parameters. The original model led on static gears, and supervision led on bearings. The [weighted score](docs/training.md#held-out-placement-results) includes partial credit and 2,502 science questions. It rose from 0.4269 to 0.4644 to 0.4801. All solvable moving requests were on H16–S16. Longer [complete-cycle tests](docs/motion.md#what-survived-a-full-cycle) narrowed the difference between self-play and supervision to 70 versus 69 passes in 288 cases.

**Where the result changes.** Given all 75 mounting choices, the [earlier attention adapter](docs/full-turns.md#what-did-full-turn-self-play-improve) passed all four turns on 58 of 336 requests. A policy with [motion estimates](docs/fast-turns.md#did-the-approximations-help-the-policy) reached 76. An [eight-neighbor lookup](docs/library.md#what-would-the-same-eight-neighbors-choose-under-torque) also beat the model on whole programs under torque. No method has yet improved both efficiency and robustness across unseen gear families.

**Where engineering helped.** A [73,560-atom pair](docs/motion.md#three-turns-without-a-reset) finished three turns at prescribed speed in 64 of 64 installations, up from 29. The edited pair delivered more work on those 29 shared passes. With torque limits and a movable shaft, [leaving the mounting alone](docs/commission.md#what-happened-over-three-turns) beat the learned adjustment. These are different tests.

On [S8–H16](docs/joint-design.md#what-changed-on-the-112-reserved-requests), an edited follower passed 149 of 448 launches, up from 16 with the original teeth. One fixed cut passed 154. Self-play, direct reward and a selector with less information made identical choices on all 112 requests. Try [choosing an assembly](docs/joint-design.md#ask-for-an-edited-assembly) with the [released policies](https://huggingface.co/nicktitterton/nanollm/tree/joint-head) or train on the [measured game](https://huggingface.co/datasets/nicktitterton/atompile/tree/joint-design).

</details>

<details>
<summary>How the trained repair policies compare with simple rules</summary>

**Can the model repair a failed machine?** Given two edits, [GPT-OSS-120B](docs/repair-training.md#did-self-play-improve-repairs) passed 215 of 384 launches after the installation changed. Supervised training raised that to 281, then live self-play reached 294. On the 276 launches both trained policies passed, they delivered the same energy fraction. A fixed rule passed 308. A [follow-up control](docs/repair-training.md#was-it-better-to-install-the-cut-every-time) using the model’s usual cuts 000/059 and leaving the shafts in place passed **327**. The extra benefit of self-play remains uncertain. [Removing the simulator readings](docs/repair-training.md#did-seeing-the-readings-help-on-transfer) reduced the trained self-play model’s passes from 294 to 258.

**Shorter training episodes improved repairs on a second set of 96 requests.** [Resetting the machines every two rounds](docs/repair-training.md#did-short-episodes-improve-repairs-on-a-changed-installation) raised transfer passes from 249 to 286 of 384. Every one of the 12 changed decisions improved the score. [Trying a single known cut and adopting it on improvement](docs/repair-training.md#did-the-reset-policy-reproduce-a-single-cut-rule) reproduced all 96 choices. Always installing it passed 313 starts.

**A useful design came out of self-play.** When the model repeated a machine, [aiming its second attempt at the learned shaft mounting](docs/repair-training.md#did-the-second-attempt-improve-the-repaired-machine) raised passes from 294 to 337. A rule using that mounting without calling the model reached 340. In the [second group](docs/repair-training.md#did-the-trained-mounting-help-on-the-second-group), the trained target reached 326 versus 294 for the best original target. The rule reached 321 and agreed with the trained fallback on 94 of 96 choices.

In a [separate stationary test](docs/static-load.md#what-passed-both-tests), 12 of 41 installed builds passed both load directions and all four moving starts. [A second relaxation](docs/static-load.md#how-many-failures-depended-on-stopping-early) raised this to 14.

**Can an opponent teach a designer to handle more installations?** In a [separate test of small geometry networks](docs/rivals.md#did-learning-the-tester-help), machines trained against a learned tester passed all four starts in 79.0% of cases, up from 67.0% with random tests. Both groups chose the same cuts. They mounted them differently. On shared passes, the self-play group delivered 68.93% of total supply versus 69.32% for the control. [Allowing the teeth to flex under a stationary load](docs/static-load.md#did-the-cut-help-the-teeth-hold-torque) exposed another weakness.

[**Compare three mountings of the same gears**](examples/assembly/permanent.html) · [Energy and load work](docs/permanent.md#how-much-energy-did-one-installation-deliver) · [Try the self-play design on CPU](docs/permanent.md#use-the-machine-in-another-study)

[Get the repair adapters](https://huggingface.co/nicktitterton/nanollm/tree/repair) · [Use Motor Repair](docs/motor-league.md#get-the-released-motor-adapter) · [Replay the torque league](docs/motor-league.md#build-offline-examples-for-the-same-game) · [Run the reset model](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) · [Export 1,305 measured repairs](docs/rivals.md#train-on-both-gpt-oss-leagues) · [Train on the measured game](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) · [Explore 288 self-play decisions](examples/data/self-play.html) · [Reproduce the first one](docs/data.md#follow-the-first-repair-from-prompt-to-launch) · [Try an edit on your CPU](docs/repairs.md#make-two-edits-on-a-cpu) · [Recover a repeated attempt](docs/repairs.md#try-a-different-mounting-on-a-repeat) · [See how to measure a flexible launch](docs/bevel-launch.md) · [Compare two force models on the same coordinates](docs/bevel-forces.md) · [Browse the studies](docs/INDEX.md)

</details>

<details>
<summary>How full turns, contact measurements and motion estimates changed the ranking</summary>

**The simulator can catch mistakes the short tests miss.** On [384 further requests](docs/robust.md#did-longer-labels-improve-actual-motion), switching to full-turn training labels improved delivered work by 1.67 percentage points after supervision and 0.15 points after short-test self-play. Seven model proposals contained a design that passed all four full turns on [77 requests](docs/robust.md#did-the-model-propose-a-workable-design). Requiring that design to pass all 36 short tests first would reduce the count to 51.

**Self-play over full turns helped on one pair.** From the model’s five choices on [96 more requests](docs/robust.md#did-complete-cycle-self-play-help), a selector trained on [Cycle Play](https://huggingface.co/datasets/nicktitterton/atompile/tree/cycle-play) raised mean delivery from 16.87% for a linear predictor to 17.41%. Only H16–S16 improved. A [separate revision test](docs/revision.md#did-the-reviser-generate-better-options) found no clear gain from updating the proposals after trial runs. [Score an entry on CPU](examples/drive/README.md#score-an-entry) with no model or data download.

**When all 75 placements are available**, [full-turn self-play](docs/full-turns.md#what-did-full-turn-self-play-improve) improved the GPT-OSS output adapter's mean credited delivery from 14.83% to 15.58% on 336 reserved requests. Complete passes slipped from 49 to 47. The earlier attention adapter reached 17.92% with 58 complete passes. A policy given approximate motion data reached 20.90% with 76. Only 101 requests had any placement passing all four trials, all on the same gear pair. [Compare 26 policies on the same installations](examples/drive/turns.html) or [reproduce the scores on CPU](docs/full-turns.md#score-two-players-offline).

**What the model could measure made a large difference.** On those same 336 requests, a selector given both physical positions and a GPT-OSS state achieved 13.54% delivery after league training. Adding [atomic contacts at each position](docs/contact-fields.md#did-the-contact-at-the-proposed-position-matter) raised it to 19.38%. Replacing contacts with [approximate motion](docs/fast-turns.md#did-the-approximations-help-the-policy) raised it to 20.87%. With motion data, supervised learning reached 21.00%. The strongest evidence here favors better information. Whether an opponent helped depends on the task and the starting model. [Compare input and test budgets](project-design.md#what-can-the-designer-see-before-committing).

</details>

<details>
<summary>Editing teeth and choosing whole assemblies under torque</summary>

**Designing the teeth remains harder.** A [second adapter](docs/synthesis.md#complete-cycles-on-reserved-requests) chose both tooth cuts and the mount. Supervision passed 119 of 384 complete-cycle tests, self-play 116. Correcting for how often the teacher showed each cut helped on [128 fresh requests](docs/synthesis.md#does-the-corrected-self-play-model-generalize). With the self-play model and mounts fixed, passes rose from 156 to 197 of 512 and delivery on their 138 common passes rose from 77.8% to 82.4%. The adjusted policy still failed every test on the reversed gear pair. A separate [single-pair search](docs/motion.md#fresh-crossover-study) raised passes from 59 to 98 in 192 trials but delivered slightly less work per unit of input on their common successes. The project has yet to demonstrate simultaneous gains in efficiency and robustness across unseen machine families.

**Choosing a complete program helped.** From a library of 16 programs per request, [self-play passed 217 of 384 tests](docs/library.md#full-cycles-on-96-familiar-and-32-reversed-requests) on familiar mesh orders, up from 198 after supervision. An engineering control using one fixed index per mesh passed 209. A lookup using the eight nearest training examples led with **254**. On the reversed pair, self-play tied the fixed rule at 44 of 128.

**[Training under steady torque](docs/library.md#full-cycles-under-steady-torque) improved work delivered to the load.** With both shaft speeds free, the motor policy passed 265 of 384 tests on familiar gear pairs, up from 250 after supervision and 240 for the policy trained at fixed speed. It delivered 64.7% of target work, counting failures as zero. The eight-tooth pair accounted for 24 of the 25 additional passes over fixed-speed training. The [lookup with motor scores](docs/library.md#what-would-the-same-eight-neighbors-choose-under-torque) passed 273. On the reversed pair, it led the motor policy 60 to 41 in 128 tests.

</details>

<details>
<summary>Three turns on the larger pair and the crossed-shaft tests</summary>

**On [one larger gear pair](docs/motion.md#the-large-pair-at-five-speeds), simulation search improved both measures.** At 150 ps per tooth the compact edited design passed [three consecutive turns](docs/motion.md#three-turns-without-a-reset) in all 64 installations, compared with 29 for the wide intact gears. On those 29 common passes it delivered 69.6% of input work to the load, up from 56.1%. The study used a speed chosen after exploring the pair, prescribed shaft motion and rigid rotors.

**A longer motor test caught a failure.** With a torque source and a movable shaft on that larger pair, [keeping the mount unchanged](docs/commission.md#what-happened-over-three-turns) passed 52 of 64 fresh installations. The model selected after a one-turn validation passed 41 and the best self-play checkpoint passed 40. The adjustments helped some slow drives but introduced 18 tracking failures.

**The [right-angle gears](docs/bevel.md#did-the-selected-machine-improve-on-fresh-installations) worked in both directions on 32 of 32 installations**, up from 21 for the pilot. In a separate game a designer picked shaft positions and tube angles against a tester choosing mounting errors. On the 53 launches both designs passed, the work fraction rose from 85.00% to 91.31%. The selected assembly passed 16 of 16 longer launches and 15 of 16 cold starts. At prescribed speed, its peak torque still reached 24 times the load. [Inspect two installations](examples/bevel/selected.html) and compare the same instant on three builds. With a [smaller motor](docs/bevel-control.md#what-did-the-smaller-motor-deliver), both self-play and mean selection passed all four starts at 64 of 64 installations. [Relaxing the atoms](docs/bevel-flex.md#did-the-selected-mounting-reduce-the-force-after-relaxation) largely erased the difference in static mesh forces at matched angles.

</details>

<details>
<summary>What failed on the 4:1 reducer and which changes helped</summary>

**The [4:1 reduction test](docs/four-to-one.md#where-did-the-output-stop) exposed a limit of the available designs.** The frozen motor policy chose the same two cuts at all 64 installations. None of the 16 choices passed any of the 4,096 trials. Even the best full-duration run achieved only 70% of the requested rotation. This test cannot separate policies by work credit. A separate [engineering study with a flywheel](docs/four-to-one.md#did-the-extra-inertia-help) reached nearly one turn at the nominal load. Its three-turn test exceeded the support limit on both computers at the finest integration step. A [softer support](docs/four-to-one.md#did-the-softer-support-help) brought that nominal peak under 8 nN but missed the required speed. Both supports failed every new overload.

**A [speed controller](docs/feedback.md#did-live-feedback-improve-the-drive) improved a separate 4:1 design.** With two gear tracks and a flywheel, the controller passed 20 of 32 fresh starts, compared with 15 for scheduled torque and 11 for replay of an earlier run. Assigning zero to failures, delivery rose from 39.8% to 53.0% over scheduled torque. On 13 common successes it fell from 84.8% to 84.3%. All eight reverse starts failed. Inspect the [contact between the two gears](examples/large/governor.html) in 144 recorded launches or change torque every picosecond in the [live control environment](docs/starting-speed.md#try-a-new-controller).

**[Rotating just one of the 4:1 gears](docs/tooth-index.md#what-changed-on-32-fresh-installations) by three teeth improved two-way cold starts.** Seven of 32 installations passed both directions, up from one. The static rule chose four teeth and reached six. In the longer test none of eight installations passed both directions at both durations. On a separate panel, [varying shaft position and orientation](docs/bidirectional.md#could-the-same-drive-start-in-either-direction) improved the selected design from 4 to 13 of 32 two-way passes. Only one of eight worked for three turns.

</details>

<details>
<summary>AtomPile coverage, corrected labels and rare contacts</summary>

**AtomPile is larger than the training run.** We [verified 2.268 TB](docs/data.md) of inputs from 61 sources and kept 36,028,913 structures with 1,217,739,432 atom positions. The [model curricula](docs/training.md#data-boundaries) use subsets of the questions and simulated briefs. For new training, start with the 2,955,770 questions in `tasks_aligned`. The [ANI-2x audit](docs/data.md#independent-alignment-with-the-authors-archive) found 498,857 retained rows with different site ordering. The release keeps the original labels to reproduce earlier runs. A [search for compressed contacts](docs/data.md#what-the-search-found) found just 57 matching hydrogen sites in the Carbon training split. All 57 are in a separate [force training supplement](docs/data.md#train-on-the-contact-sites). Including structures with other elements raises the count to 282. None match the [eight neighbor distances](docs/data.md#how-close-is-the-rest-of-the-neighborhood) within 0.05 Å.

</details>

[Research design](project-design.md) · [Experiment log](docs/log.md) · [Contributor guide](AGENTS.md) · [Source catalog](sources/catalog.json)

## Explore AtomPile offline

After [installing the reader and Hub client](docs/data.md#install-just-the-reader), try a single GPT-OSS repair. The first download takes 840,620 bytes including the public and training manifests, machine definitions and credits. The other two commands work offline.

```sh
atompile download repairs --table edits test --take 1 --limit-mb 1
atompile download repairs --table edits test --take 1 --verify
atompile inspect artifacts/tables/repairs edits test --take 1 --columns id policy code
```

Use `atompile find --field forces_ev_a` to locate atomic forces, or `atompile find --edition repairs --config edits --split test --commands` to estimate a download before making it.

For a small training set, these two commands [export steady-torque repairs](docs/motor-league.md#export-measured-repairs-and-preferences) from 5.42 MB of public data. You get **396 supervised examples** and **592 preference pairs**, with all measured alternatives in a separate file. Only the first command needs a network connection.

```sh
atompile download motor-league --table decisions train --table replies train --table measurements train --limit-mb 6
atompile repair-set artifacts/tables/motor-league runs/motor-lessons --torque
```

| Question | Open in a browser | Read the measurements |
| --- | --- | --- |
| Which systems and labels are present? | [61 collections](examples/data/breakdown.html) · [Physical labels](examples/data/breakdown.html#labels) | [Table index](reports/tables.csv) · [Export to ASE](docs/data.md#export-a-labeled-sample-for-ase) |
| Which atoms occur together? | [Periodic table](examples/data/elements.html) · [Formulas](examples/data/formulas.html) · [Pair distances](examples/data/pairs.html) | [Full formula index](docs/formulas.md) · [Check very short distances](docs/data.md#inspect-or-exclude-very-close-pairs) |
| How much does the model learn? | [Matched questions](examples/data/matched.html) | [Science results](docs/data.md#what-did-gpt-oss-learn-from-the-science-questions) · [Simple controls](docs/data.md#how-much-can-simple-rules-explain) · [Score a model](docs/data.md#score-a-new-model) |
| How does this relate to the machines? | [Moving contacts](examples/contacts/moving.html) · [Drive lab](examples/drive/lab.html) | [Hydrogen displacement](docs/hydrogen.md#try-a-site) · [Solvable designs](docs/data.md#how-many-machine-requests-have-a-solution) |

## Use the v1 snapshots

**Work in progress.** The [download guide](RELEASE.md#recover-the-exact-v1-files) lists ready editions and immutable revisions. After installing the Hub extra, run `python scripts/download_v1.py preferences nanollm` for a small dataset and the main adapter.

To start with the gears, `atompile download --rotors` retrieves all three rotor tables and 5,120 reducer trials in **41.59 MB**. The [same command](RELEASE.md#download-selected-tables) can retrieve a range of training questions or a single dataset split.

The [release index](reports/snapshots.json) lists 5,469 files totaling 47.45 GB. The folders live under `artifacts/snapshots/v1/`, outside Git. Copy just the folder for the task you want. Each smaller dataset includes data derived from the parent, so the sizes overlap in content.

| Folder | Size | Contents |
| --- | ---: | --- |
| [`atompile`](docs/data.md#assemble-the-complete-edition) | 42.85 GB | 98 tables covering structures, calculations, questions, parts, training inputs, design trials and held-out measurements |
| [`machines`](docs/data.md#build-atompile-machines) | 758 MB | 38,528 requests, simulator inputs and the tables for bearings, placement and assembly |
| [`carbon`](docs/data.md#train-on-carbon-sites-and-forces) | 3.10 GB | 2,073,047 carbon and hydrocarbon structures with 109,862,867 aligned site forces |
| [`sft`](docs/data.md#train-from-conversation-pairs) | 280 MB | 2,552,128 worked examples in six training sets |
| [`preferences`](docs/data.md#train-on-self-play-comparisons) | 12.9 MB | 118,171 comparisons of two designs on the same request |
| [`nanollm` and six specialists](docs/training.md#how-the-seven-adapters-fit-together) | 453 MB | Seven GPT-OSS adapters with training records, evaluation reports and examples. The base weights are separate. |

[Download the WIP supplements and experimental adapters](RELEASE.md#download-the-follow-up-experiments) separately. Their data include matched science questions, contacts during motion and GPT-OSS states for training on CPU.

**A separate [training supplement](docs/robust.md) uses the same placement requests.** It contains 8,563 answers that pass every short stress test and 3,752 comparisons against nominal choices that fail under stress. The seven v1 adapters predate these labels. On [72 further requests](docs/robust.md#first-proposals-over-complete-cycles), a model trained on this subset passed 72 of 288 full-cycle trials. The nominal control passed 55 and the original v1 policy passed 88. The [Drive Cycles supplement](docs/robust.md#what-survived-a-complete-cycle) follows both answers on 1,414 training requests. A second [matched training experiment](docs/robust.md#what-changed-on-the-short-tests) changed 479 answers after comparing both placements over complete cycles.

With the [reader](docs/data.md#install-just-the-reader) installed, verify a single dataset or the whole release offline. The last command reads one training question.

```sh
atompile verify artifacts/snapshots/v1/machines --v1
atompile verify artifacts/snapshots/v1 --all --v1
atompile inspect artifacts/snapshots/v1/atompile tasks_aligned train --take 1 --columns source task prompt
```

For model development, try the [balanced sample](docs/data.md#balance-design-and-science-in-a-training-file) and [7,238-question test](docs/data.md#check-the-recorded-predictions). A [CPU replay](docs/training.md#check-the-release-in-a-clean-directory) rebuilds the saved proposals and checks their measurements.

## Run a match in under a minute

From the checkout root, use Python 3.11 or newer. The [small environment](examples/drive/) and the two policies' moves are included. No installation or GPU is needed.

```sh
python3 src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 1
python3 src/nanollm/drive_game.py --split test --left self_play --right supervised --budget 5
```

These commands score the two frozen 120B placement policies on 72 requests. Raising the budget from one proposal to five changes their pass counts from 13 versus 9 to 14 versus 15. Each pass requires every one of 36 short tests. Both policies return the best measured utility, so a pass count can rank them differently from the training objective. See [the Python interface](examples/drive/README.md) to supply your own policy or play against a different opponent.

## Run the gears on your CPU

From the checkout with uv and a C11 compiler, run the [offline example](examples/drive/README.md#try-your-own-tooth-cuts).

```sh
uv run --isolated --frozen --no-dev nanollm demo artifacts/first-pair
```

Open `artifacts/first-pair/comparison.html`. Compare two readings of the same recorded GPT-OSS prediction at a fixed mount. Both gears turn, but the uncut pair exceeds the 8 nN support limit. Switch designs and select **Peak force** to inspect the contact. Add `--program 001 102 204 303 404` to compete with both designs. Add `--challenge` for 15 load and installation conditions. Each run needs a new output directory. After installing the dependencies, the simulation works offline.

To [play two policies against each other](examples/drive/README.md#simulate-your-own-assemblies-during-play) with fresh atomic simulations, try the two programs proposed by the trained motor adapter. This uses the same bundled parts and a CPU. The trial includes a cold reverse start.

```sh
uv run --isolated --frozen --no-dev nanollm match examples/briefs/assembly.json \
  --portable --motor --full-cycle --seed 1900 \
  --left 057 124 206 300 412 --right 060 159 200 303 400
```

To [replay GPT-OSS on a CPU](docs/full-turns.md#replay-gpt-oss-on-a-cpu), apply a trained output adapter to any of 960 saved prompts. Change its strength or compare the updated ranking with the original base distribution.

```sh
uv run --isolated --frozen --no-dev nanollm turns replay --index 3
uv run --isolated --frozen --no-dev nanollm turns replay --index 3 --policy log.league
uv run --isolated --frozen --no-dev nanollm turns replay --index 10 --policy motion.direct
```

The last command [combines GPT-OSS with motion estimates](docs/fast-turns.md#try-the-language-and-motion-model). You can [export a single prompt and its model state](docs/fast-turns.md#use-one-prompt-on-another-computer), then simulate the chosen designs on another machine.

To [rank 75 mounts for one request](docs/full-turns.md#ask-a-trained-policy-for-a-physical-placement), try a geometry policy trained against an opponent that looks for failures. This uses only the printed brief. The [other six policies](docs/full-turns.md#ask-a-trained-policy-for-a-physical-placement) include the supervised and self-play controls.

```sh
uv run --isolated --frozen --no-dev nanollm turns design --index 413 --policy short-conditional
```

To test an installation of unedited gears, give two players the same brief and run the [four-condition placement match](examples/drive/README.md#test-a-new-mounting-under-load). The command saves atom coordinates, bonds and measured work. Try `--left short-league+mean` to give the learned player five short tests before committing.

```sh
uv run --isolated --frozen --no-dev nanollm turns simulate artifacts/placement \
  --request examples/briefs/cycle-placement.json --left short-league --right 121
```

To test one transmission in both directions with two drives, run `uv run --isolated --frozen --no-dev nanollm drives artifacts/my-drives`. [Inspect all eight starts](examples/assembly/drives.html), [open a measured frame in a molecular viewer](docs/two-drives.md#open-one-frame-in-a-molecular-viewer) or [change the carbon rows and shaft mounting](docs/two-drives.md#change-the-teeth-or-mounting). The example passes all four starts at prescribed speed. Only the forward start from rest passes with steady torque. To pit a design policy against an installation tester, [play the simultaneous game](docs/two-drives.md#play-against-an-installation-tester) with your own machines.

### Choose the teeth and mounting together

Use a [saved GPT-OSS observation](docs/joint-design.md#ask-for-an-edited-assembly) and the new policy to select a gear edit, write out the atoms and compare it with the intact pair on one installation. A checkout contains the required inputs. If you installed a wheel, run `nanollm joint fetch` once to retrieve the additional 19.14 MB.

```sh
uv run --isolated --frozen --no-dev nanollm joint choose --index 1
uv run --isolated --frozen --no-dev nanollm joint simulate artifacts/joint --index 1 --draw 480
```

## Turn a corner

Try a [pair of bevel gears inside crossed nanotube bearings](docs/bevel.md#run-a-launch-on-a-cpu). The command runs both directions and saves the 10,092-atom structure, bonds, loads, motion and an offline replay in `drive.html`. Add `--original` with a new output folder to compare with the original drawing.

```sh
uv run --isolated --frozen --no-dev nanollm bevel artifacts/corner --index 1858 --refine
uv run --isolated --frozen --no-dev nanollm bevel artifacts/controlled --motor feedback --dt-fs 5
```

The second run lets both gears move freely and caps torque at three times the nominal load. With this feedback, [30 of 32 reference installations passed in both directions](docs/bevel-motor.md#how-often-did-the-reference-drive-meet-the-target). Build 1858 passed all 32 on the same motor and errors. The paired difference is uncertain. Both builds passed just six of eight installations from rest. [Compare five controllers](examples/bevel/motor.html) or [adjust the torque and cadence](docs/bevel-motor.md#try-the-motor-on-a-cpu).

## Design for a new load on a CPU

The [eight-neighbor control](docs/library.md#build-a-gear-pair-from-nearby-training-examples) can choose and simulate a new assembly offline. Copy the [request](examples/briefs/lookup.json) and change the signed load, pitch time, alignment, goal or gear order. Choose a support limit of 6 or 10 nN. From the checkout root, run

```sh
uv run --isolated --frozen --no-dev nanollm compose examples/briefs/lookup.json artifacts/my-gear --neighbors
```

Open `artifacts/my-gear/prescribed.html` to see the motion or `pair.mol` for the atoms and bonds. For the [control trained with a torque source](docs/library.md#choose-the-ranking-and-the-drive-separately), run

```sh
uv run --isolated --frozen --no-dev nanollm compose examples/briefs/lookup.json artifacts/my-motor --motor-neighbors
uv run --isolated --frozen --no-dev nanollm view artifacts/my-motor.html artifacts/my-motor --motor
```

The second run records both drives for a 15,344-atom assembly. Open `artifacts/my-motor.html` to compare them. Read `motor.json` for work, speed and failure reasons. Try `--budget 4` in a new directory to screen four programs. In the [two-cycle comparison](docs/library.md#two-cycles-on-each-installation) this helped warm starts and lost some cold reverse starts. See [both example designs at fixed speed](examples/library/lookup.html) or [the 120B model's first choice and its best of four](examples/library/motor.html).

## Try it

Open [a 700-atom bearing](examples/armchair-8/bearing.html) locally in a browser. The page is self-contained. This early example comes from the small bearing baseline. The [XYZ coordinates](examples/armchair-8/A8x17_Z22x8_0.525.xyz) and [sensitivity measurements](examples/armchair-8/sensitivity.json) are alongside it.

To use **AtomPile on its own**, [install the reader](docs/data.md#install-just-the-reader) and start with `atompile list --v1`. Use [`atompile inspect`](docs/data.md#read-a-few-rows-before-copying-everything) to find the files for a few questions or machine designs from a snapshot. Both commands run outside the checkout without a GPU or Torch.

For a small data build, use Python 3.11–3.13, uv and a C compiler. Run from the checkout root.

```sh
uv sync --frozen --extra hub --extra train --extra rl
. .venv/bin/activate
sh scripts/build-contacts.sh
atompile list
atompile fetch carbon-gap --max-gb 0.07 --reserve-gb 2
atompile build carbon-gap --reserve-gb 2
atompile status carbon-gap --verify
python scripts/curriculum.py carbon-gap --output artifacts/carbon-demo --report artifacts/carbon-demo.json
pytest -q
```

This example puts all 17,234 questions in training because they share one reduced composition. The [four-source example](docs/data.md#build-and-verify) creates a local Hugging Face dataset with validation and test questions and a separate graphene audit. It uses 62.3 MB of source data.

The [original question pool](reports/curriculum.json) has 2,956,419 distinct prompts before the force correction. Use `atompile list --selection sources/v1.json` to inspect the [exact subset](docs/data.md#reproduce-the-audited-subset). The full [download plan](sources/objects.csv) lists 3,357,546,620,070 bytes. Use `atompile status` to distinguish verified files from unprocessed inputs, normalized structures and retained labels. The model consumes an explicit curriculum drawn from these structures. A terabyte of density grids represents many fewer training examples than a terabyte of small geometries.

## Try a gear edit

After the installation above, build the CAD reference once. This fetches a pinned 132 MB archive from Tom Moore's repository. These commands run on a CPU and require no trained weights. Use a new output directory for each design.

```sh
nanollm build reference
nanollm synthesize examples/briefs/assembly.json artifacts/demo \
    --recorded examples/recordings/assembly.json --adjust-edit-prior
nanollm match examples/briefs/assembly.json --left 001 102 204 303 404 --right 000 100 204 303 404 --rounds 2 --seed 1900
nanollm challenge artifacts/demo
nanollm view artifacts/demo.html artifacts/demo
nanollm torque artifacts/demo --stiffness 100 --dt 0.01
```

The recorded GPT-OSS prediction and [adjusted edit ranking](docs/synthesis.md#does-the-teacher-overrepresent-intact-gears) rebuild the 15,104-atom assembly. The match uses two explicit programs to demonstrate a separate duel. The [five codes](docs/synthesis.md#what-can-change) specify two tooth edits and three mounting choices. Open `artifacts/demo/pair.xyz` in a molecular viewer or use `pair.mol` for the bonds. Inspect `pair.json` for mechanical constraints. A `match` compares both programs on identical disturbances. A `challenge` runs a longer panel on the exported design. The last command releases the speed constraint and lets the [output shaft move](docs/radial.md#try-the-torque-source-and-spring-together). See the [Python environment](docs/synthesis.md#play-a-match) to write a policy.

To [revise the design using simulated feedback](docs/synthesis.md#optimizing-a-new-brief), run `nanollm optimize examples/briefs/assembly.json artifacts/optimized --uniform --full-cycle`. A model start uses `--adapter artifacts/snapshots/v1/nanollm-assembly` in place of `--uniform`. Check the reported admissibility before treating any exported assembly as a candidate.

To rebuild the [15,072-atom gear pair](examples/assembly/candidate.xyz) or try other cuts, use the [187-shape library](docs/motion.md#the-complete-surface-row-library). The two numbers below are decimal masks of surface rows. A separate set of codes controls the trained model.

```sh
nanollm cuts S8 --all-rows
nanollm cuts S16 --all-rows
nanollm carve artifacts/tips --rows 12 963 --span 79.75 --axial 6 --clock 0
nanollm view artifacts/tips.html artifacts/tips
```

For placement alone, `nanollm design drive configs/beam.json artifacts/mount --opening 220` tests a single action using the precomputed drive tables. With the [trained adapters](docs/training.md), replace `--opening 220` by `--adapter artifacts/snapshots/v1/nanollm` or replace `--recorded examples/recordings/assembly.json` above by `--adapter artifacts/snapshots/v1/nanollm-assembly`. Both adapters use the full selected language model.

## Explore the experiments

| Offline viewer or example | What to look for |
| --- | --- |
| [One retry under load](examples/assembly/rebuild.html) | Compare each model with a rule based on nearby installations. At [Site 20](docs/rebuild.md#how-much-better-was-the-best-rule), one reverse start decided whether all eight passed. Inspect the atoms or download the machine to run it yourself. |
| [75 placements over full turns](examples/drive/turns-validation.html) | Compare short-trained policies on 384 validation requests. Inspect the four measured runs for any placement. |
| [Gear placement lab](examples/drive/lab.html) | Try five placements and compare with five policies on 72 requests. |
| [Pick one of five](examples/drive/practice.html) | Compare short tests with full cycles. Inspect all 20 practice trials, [play the 96 test requests](examples/drive/cycles.html) or [export the questions](examples/drive/README.md#pick-one-of-five-on-96-unseen-requests). |
| [Eight into sixteen](examples/beam/gears.html) | Scrub a force trace. Completing one rotation can still count as a failure. |
| [Editing the teeth](examples/assembly/teeth.html) | Choose **Peak force** to see the closest two atoms. New hydrogen caps appear in pink. |
| [Search and controls](examples/assembly/search.html) | Compare [25 passes with one](docs/motion.md#measured-tooth-changes) for edited and unedited teeth at the same mount. |
| [Watch a repair under load](examples/assembly/repairs.html) | Inspect the atoms at peak force and compare two [manual edits](docs/repairs.md#make-two-edits-on-a-cpu) and recheck the winner at 5 fs. |
| [Six designs for one request](examples/assembly/learned.html) | Compare [the original model, reranking, adaptive searches and a manual edit](docs/synthesis.md#six-designs-for-one-request) under identical loads. |
| [Edit a fixed installation](examples/retrofit/h16-s16/comparison.html) | Compare 23,188 atoms with 22,388 at the same mount. [Replay both machines](docs/synthesis.md#replay-two-installed-machines), inspect a [revised mount](docs/revision.md#when-the-short-test-misses-an-impact) or try the [8-tooth driver](examples/retrofit/s8-h16/comparison.html). |
| [Swap the teeth and mount](examples/assembly/crossover.html) | Isolate the effect of each change. Download the [coordinates](examples/assembly/candidate.xyz) or [bonds](examples/assembly/candidate.mol). |
| [A shared idler](examples/idler/train.html) | Examine the forces on three shafts. [Replay a four-turn pass](docs/idler.md#repeat-a-particular-installation) and the failures under different loads. A [free 4:1 train](docs/free-idler.md#what-passed-a-full-output-turn) also tests both contacts under steady input torque. Just [one of 32 installations](docs/free-idler.md#which-results-held-up) passed all step and duration checks. |
| [Sharing the load](examples/backdrive/assembly.html) | [Exchange the input and output shafts](docs/backdrive.md#measure-each-track) or inspect how staggered tracks change the support force. |
| [A 32-tooth output gear](examples/large/assembly.html) | [Rebuild the pair](docs/motion.md#turn-the-s16s32-gears) or open its [coordinates](examples/large/compact.xyz) and [bonds](examples/large/compact.mol). Compare the peak reaction before and after cutting the teeth. |
| [Why the 4:1 drive stalled](examples/large/reducer.html) | Compare the distance turned and work delivered by all 16 designs at [64 installations](docs/four-to-one.md#where-did-the-output-stop). |
| [Speed trials](examples/assembly/speed.html) | Inspect the peak reaction and delivery of nine designs or [repeat a case](docs/motion.md#repeat-a-particular-case). |
| [A twisting motor shaft](examples/bevel/shaft.html) | Compare [shaft and tooth speeds](docs/bevel-launch.md#when-does-the-shaft-end-turn-backward) as a controller drives a flexible gear through its first quarter pitch. |
| [Follow a moving hydrogen](examples/contacts/moving.html) | Compare two gear contacts over time. [Try a site](docs/data.md#read-a-moving-contact) where three methods prefer three different steps. |
| [A hydrogen at the bushing](examples/contacts/forces.html) | Compare force models and [inspect four electronic structure calculations](docs/contacts.md). |
| [A model-selected bearing](docs/bearings.md) | Inspect the [658 atoms](examples/placement/bearing.xyz) and [all five proposals](examples/placement/bearing.json) at 4.2 nN. |

## Reproduce the machine data

Build [LAMMPS](https://github.com/lammps/lammps/tree/stable_22Jul2025_update3) with the supplied script or set `NANOLLM_LMP` and `NANOLLM_CH` to an existing executable and the pinned `CH.airebo` potential. The downloaded source tree is outside version control.

```sh
sh scripts/build-lammps.sh lammps-stable_22Jul2025_update3
nanollm build reference
nanollm simulate --jobs 4
nanollm build bearings
nanollm verify
python scripts/map_gears.py P6-P6 B8-B8 S8-S8 S8-S16 S16-S16 B8-S16 B8-S8 S8-H16 H16-S16 S16-S32 --workers 6
python scripts/export_gears.py
python scripts/benchmark_drive.py
```

These are long, resumable experiments. A single smaller check is `nanollm measure A8x17_Z22x8_0.35`. The original bearing control in `weights/` is useful for regression tests. The language-model runs use `scripts/encode.py` and `scripts/train_spark.py`.

## What a score means

A design is a constrained program specifying geometry. A gear program selects center distance, axial offset and tooth register. A bearing program selects a sleeve radius, length and register. The environment exhaustively evaluates these placement options, giving an upper bound on this grid. The separate [assembly experiment](docs/synthesis.md) also edits carbon rows on both gears and caps exposed bonds with hydrogen. This larger search samples up to 1,951,488 possible assemblies per request. The [worked example](docs/synthesis.md#worked-manual-example) explains how to export coordinates, a bond graph and a trajectory.

A static score is only a screen. [A moving follower](reports/gear-checks.json) tracked the intended ratio while producing a force spike about twenty times the predicted static reaction. [Independent DFT checks](reports/md22.json) expose large torque errors in compressed carbon interfaces. No result establishes synthesizability, lifetime, physical efficiency or safety.

## Artifacts and attribution

Raw files, full models and runs stay in ignored directories. The code and reports are tracked. Preserve the upstream attributions in [the catalog](sources/catalog.json) and the [Moore license](third_party/Diamond_Machine_Parts.LICENSE) with any derived release. Each [model](configs/models.json) has its own upstream license. No automatic uploads or remote training calls run during installation, tests or data inspection.
