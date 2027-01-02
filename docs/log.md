# Experiment log

Times use UTC. [Design](../project-design.md) · [Usage](../README.md)

Follow an experiment through the log using the links below. Each entry describes what was known at the time. The guides in the first column collect later checks and corrections.

| Experiment | Milestones in order |
| --- | --- |
| [AtomPile](data.md) | [2.268 TB acquired](#2026-12-19--frozen-inputs-and-matched-inference-budgets) → [Raw files rechecked](#2026-12-19--final-source-recheck) → [All structures streamed](#2026-12-19--reading-the-whole-physical-pool) |
| [Force labels](data.md#verify-force-labels-before-fitting) | [Atom ordering](#2026-12-19--attention-selection-and-an-atom-ordering-problem) → [ANI-2x alignment](#2026-12-19--independent-ani-2x-alignment) → [Carbon edition](#2026-12-20--make-the-force-data-usable-independently) → [MD22 time order](#2026-12-20--recover-both-trajectories-in-time-order) |
| [Placement](training.md) | [Matched comparison](#2026-12-19--matched-model-choice) → [Selection](#2026-12-19--placement-model-selection) → [Held-out machines](#2026-12-19--held-out-placement) → [Full cycles](#2026-12-19--complete-cycle-placement-results) |
| [Tooth edits](synthesis.md) | [Five-field designer](#2026-12-20--the-five-field-designer) → [Installed shafts](#2026-12-20--editing-teeth-on-installed-shafts) → [Teacher frequencies](#2026-12-20--tooth-frequency-adjustment) |
| [Feedback](revision.md) | [Three policies](#2026-12-20--combining-three-policies) → [Validation decision](#2026-12-20--seal-the-revision-policy) → [Five calls](#2026-12-20--compare-five-proposals-on-new-requests) → [Full cycles](#2026-12-20--test-the-revised-mounts-over-complete-cycles) → [Add tooth edits](#2026-12-20--combine-the-three-learned-decisions) |
| [Whole programs](library.md) | [Candidate library](#2026-12-20--ranking-complete-assemblies) → [Steady torque](#2026-12-20--training-reward-under-a-steady-torque) → [Powered test](#2026-12-20--finish-the-steady-torque-comparison) → [Transfer to 4:1](#2026-12-20--freeze-the-41-extrapolation-test) |
| [Large gears](commission.md) | [Three turns](#2026-12-20--three-turns-on-the-32-tooth-output) → [Motor and guide](#2026-12-20--complete-the-powered-large-pair-and-the-longer-bearing-crossover) → [Calibration data](#2026-12-20--measure-commissioning-choices-before-training) |
| [Distribution](data.md#install-just-the-reader) | [Offline reader](#2026-12-20--check-the-atom-records-and-portable-reader) → [Game](#2026-12-20--run-a-measured-contest-outside-the-checkout) → [Individual snapshots](#2026-12-20--verify-one-copied-folder) |
| [Flexible motion](bevel-launch.md) | [Launch plan](#2026-12-22--register-flexible-motor-launches) → [Forty trajectories](#2026-12-27--check-all-forty-flexible-launches) → [Forces](#2026-12-27--share-the-forces-with-the-original-coordinates) → [Work error](#2026-12-27--trace-the-work-error-in-a-flexible-gear) |
| [Repairs](repair-training.md) | [Environment](#2026-12-27--repair-a-gear-pair-through-a-live-simulator) → [Supervised fit](#2026-12-27--select-the-six-token-repair-adapter) → [Self-play](#2026-12-27--complete-the-120b-repair-league) → [First deployments](#2026-12-27--freeze-the-first-120b-deployment) |
| [Learning from alternative commands](repair-credit.md) | [Measure the edits](#2026-12-27--measure-the-commands-without-exploration-noise) → [Sample the same number](#2026-12-27--match-the-training-decisions) → [Pair similar diagnoses](#2026-12-27--check-preference-learning-before-fitting) |

## 2026-12-19 · Reset and pilot

Preserved local commit `a9c9bf7` on `main` and `archive/lammps-v0.2`. It was two commits ahead of the previous remote main. Moved the previous training material under ignored `.legacy/` before replacing the script-generation project on a new `atompile` branch.

- Parsed 93 MMP assemblies from [Tom Moore's source](https://github.com/mooreth/Diamond_Machine_Parts/tree/31d160c0a70598eb1a60697d1df93352579ee3c3). Retained 91 distinct ordered structures containing 2,478,276 physical atoms, plus 39,174 placeholder sites. Kept provenance for the two aliases. Matched the classic hydrocarbon bearing against its XYZ export. X was inaccessible, so the actual CAD files supplied the geometry.
- Scanned 3,700 generated shaft and sleeve pairs with LAMMPS, giving 1,080,400 rigid placements. A 6,388-parameter policy and a separate 1.7B text adapter provided early baselines. Neither is the target design model.
- On 80 static briefs across eight held-out shaft sizes, direct self-play picks matched the best catalog score 36 times versus 38 for supervised picks. Selecting the measured best of the top five gave 77 and 74 hits. Repeating five seeds gave averages of 76.8 and 74.6. These are [catalog results](../reports/test.json) and [seed repeats](../reports/replicates.json). On the repurposed Moore pinion shaft, five-candidate verification found the catalog best in all ten briefs. One part is a case study.
- The [small text adapter](../reports/adapter-test.json) parsed 90/96 templated briefs and classified 120/120 hidden atom sites. It mapped an unseen armchair size to the wrong number of rings in six cases. A simple neighbor-count rule solved 110/120 site examples. This task says little about machine design.
- [Flexible 300 K runs](../reports/stress.json) changed the interpretation. In 48 trajectories at 4 nN, only 17/24 policy trials stayed within 0.20 Å lateral offset versus 19/24 for the gap rule. The policy median was lower but the worst was 0.401 Å versus 0.284 Å. All minimizations reached the force threshold. The 2 ps measurement window is too short to infer service life or friction.

## 2026-12-19 · Scale and validation

The revised goal is to curate terabytes across sources, compare pretrained and post-trained open weights under a fixed budget, and continue the stronger designer through simulator-based self-play. The small bearing experiments serve as controls. The budget covers a matched Tinker trial of Inkling 2 Mini Base and GPT-OSS-120B and a larger run on the winner.

- Pinned 1,763 objects from 49 inputs totaling 2,062,623,816,606 bytes. This is the source inventory. Collected bytes and processed training material must be measured independently. Began retrieval on the DGX Spark with 900 GB of disk headroom. Anonymous public data requests need no AWS account.
- Reserved the MD22 nanotube and host–guest trajectories for independent checks. Matched frame numbers, all atomic identities and positions within 0.000051 Å against the [original archive](https://www.sgdml.org/). The official nanotube file reports PBE+MBD, 400 K. The ColabFit method field spells it MBE. The original NPZ supplies the highest precision values for the replay.
- The [MD22 replay](../reports/md22.json) exposes a serious limitation. In all 5,032 frames, the inner wall has 216 sites and the outer wall 154. The median closest C–C contact across walls is only 2.26 Å. For lateral force, Pearson correlation is about 0.89 with either AIREBO or REBO + ILP. For axial torque, errors exceed a zero predictor in all three classical models. Use this compressed trajectory as a stress case. Do not extrapolate it to ordinary clearances or claim that a low static torque establishes low friction.
- Replayed every frame on the Spark with a [four-member AIMNet2 ensemble](../reports/md22-aimnet.json). The per-site force RMSE was 0.768 eV/Å. The axial torque RMSE was 1,259 pN nm, well above 354 for zero. Agreement on the per-site target did not transfer to net torque.

## 2026-12-19 · Machine controls and matched trial

The preferred provider changed to the DGX Spark. Suspended its vLLM container temporarily with permission. The two [pinned public releases](../configs/models.json) totaled 84,832,640,432 bytes including configs and tokenizers. Acquired both without paid compute. The [packed expert check](../reports/mxfp4-check.json) tests the on-device unpacking used to fit GPT-OSS-120B in memory.

- Frozen [12,200 nominal science questions and 1,331 validation questions](../reports/trial-science.json). Pre-registered [three seeds and a fixed validation metric](comparison.md). Matched inputs have different token counts under the two native prompt formats. The comparison updates only the output projection with rank-64 LoRA.
- Added actual gear pairs. On [three benchmark cases](../reports/gear-checks.json) agreement with LAMMPS single-point forces and torques was within 1e-8 in the native units. The free follower simulation of the six-tooth pair at 600 pN nm and 18 ps per pitch reached about 43 nN, versus 2.1 nN in the static screen. Load delivery and peak contact need separate measurements.
- Expanded the lock without changing the preceding 1,763 objects. Added ten CC BY 4.0 collections including low-dimensional crystals, amorphous carbon, vacancies, nonbonded interactions and [Open Molecules](https://huggingface.co/datasets/colabfit/OMol25_train). The revised lock is 2,374,876,174,567 bytes across 59 sources. At 09:09, 271,277,486,713 bytes were verified, 198,367,364 frames examined and 11,398,183 retained. This is an in-progress count.
- In the first phonon file, mp-1432 had a summary and no matching static supercells. Kept the summary, counted the orphan and joined the other 718 matching MP IDs. In the first 500,000 OMol25 rows, 47,626 retained geometries had a charge table. The population task compares sites only when both Löwdin and Mulliken partitions agree and differ by at least 0.06 e within each scheme.

## 2026-12-19 · Transfer checks and moving tests

- Rehashed a [complete core subset](../reports/atompile-core.json) of 664 objects and 223,749,454,964 verified bytes. The frame readers examined 184,938,776 structures. Sampling omitted 172,641,522 and validation rejected three invalid geometries, leaving 12,297,251 frames. The separate CAD archive is included in the bytes. A [smaller local mirror](../reports/atompile-sample.json) generated [158,253 deduplicated science tasks](../reports/tasks-sample.json). An offline Hugging Face client opened 27 configuration and split combinations in a local snapshot including machine briefs and some moving traces.
- [Inkling](../reports/checkpoint-inkling.json) occupied 52.186 GB and [GPT-OSS](../reports/checkpoint-gpt-oss.json) 65.296 GB on the Spark. In a changed-suffix check, GPT-OSS changed two of 80 prefix argmaxes across executions. The first changed activations appeared in the first expert layer. Attention weights on future positions were exactly zero across all 36 layers. Equal prefixes with unequal suffixes matched bitwise when batched together. The forward KL across calls was 0.00407 nats per token. Reuse fixed layouts and report numerical sensitivity. The earlier Inkling probe measured 0.044 relative state difference across batches. No label token is processed when building a prompt state.
- The first three P6–P6 moving tables contained 18,424,864 integration steps. Out of 11,700 warm starts, 2,970 completed, 7,012 collided and 1,718 slipped. Maximum relative work residual among completions was 0.000177. Of 960 training briefs, 569 had an admissible nominal action and 142 allowed an action admissible at all 36 conditions. Under an initial flat penalty for aborted runs, 333 briefs had no nominal preference. Added a small credit for surviving longer before failure. All failures still score below any completed run. The [motion protocol](motion.md) records the scoring thresholds.
- Started a separate, private [Materials Project grid check](data.md#independent-real-space-check). On the first manual example, mp-1523378, charge and localization grids matched 10 positions and the integrated valence charge was 68.00000003 electrons. This pack is outside the public-source catalog and excluded from training.

## 2026-12-19 · Expanded science and larger gears

- Locked two [PubChemQC subsets](data.md#comparing-computational-methods), bringing the public catalog to 3,357,546,620,070 bytes in 2,585 objects across 61 inputs. The first complete file from each method yielded 24,176 matches across 747,507 sites. Taking a mean absolute Mulliken charge difference per molecule and then averaging molecules gave 0.053 e. Eleven retained B3LYP inputs had no match in the first PM6 file.
- A [50-source curriculum](../reports/curr-a.json) yielded 1,692,368 unique examples. Dropped 101 ambiguous questions. The [second-stage set](../reports/continuation-science.json) adds 25,001 training questions, 321 validation questions and a separate 2,502-question test with eight tasks. Twenty of the 13,531 exact comparison prompts differed on regeneration across machines, including one changed angle label after a nearest-neighbor tie. Kept both competitors on the original frozen bytes, excluded a repeated source observation from the supplement and added coordinate tie breaks to future builds.
- Finished the three registrations of all ten gear pairs. The 9,750 mounting configurations cover 81,408,600 static poses and 175,500 signed load cases. Froze 960 held-out gear briefs and 512 held-out shaft briefs. No score from these groups enters model selection.
- A second Mac snapshot passed 33 offline Hugging Face configuration and split checks including frozen science and machine test data. At 10:25 UTC, 634,367,430,521 bytes had passed verification on the Spark. At that time the physical readers had examined 323,831,621 structures and retained 20,446,081.
- The three supervised GPT-OSS projection adapters averaged 0.4570 versus 0.4628 before training on the matched validation score. The best seed chose one code for 449 of the 512 gear problems. Added comparisons against a fixed priority list, random sets of five and shuffling ranked choices within the same part group.
- [Strict repeatability failed](../reports/prefix-inkling.json) on Inkling. In [follow-up tests](../reports/inkling-mask.json), exact duplicates placed in different batch slots had relative state differences of 0.037–0.038 versus 0.032–0.033 for shared prefixes with changed endings. Both first differed in the first expert layer. At prefix lengths 10 and 23, future attention, future gradients and cross-row gradients were zero. Resumed frozen input collection under fixed batch layouts.

## 2026-12-19 · The assembled eight- and sixteen-tooth gears

- Matched the 15,824 sites of both rotors with their four attached bushings in Moore's 83,540-site [beam assembly](../reports/beam-reference.json). Used the assembly coordinates. The mounting structure is excluded from the simulation. Changing the axes would require new supports.
- In the [beam panel](../reports/beam-panel.json), 25 of the 75 placements passed the nominal two-pitch condition. None passed all 36 perturbations. Expanding to all 759 interior positions and registers raised the maximum to 20 simultaneous passes. In the 16-case full-turn panel, the original axes completed 2 runs, the central placement 14, and the best short-run choice 13. None passed every constraint on any long trajectory. A completed run can still violate reaction, contact, phase, ratio or numerical limits.
- A second staggered contact improved the short-run pass count from 30 to 34 across 132 attempts, with completions falling from 103 to 99. On full turns the selected single pair completed 13 of 16 cases and passed one. Its doubled counterpart completed eight and passed none. This does not justify its extra rotor mass.
- In a separate four-bushing AIREBO check, FIRE on the initial CAD pose reached 3,500 steps with a mobile force norm of 2.963 eV/Å against a target of 0.01. Added a separate restart check with conjugate gradients and per-atom force diagnostics.
- At 11:04 UTC on the Spark, 858,906,907,244 bytes were verified, 825,999,382,268 processed, 388,093,030 structures examined and 23,447,158 retained. Unfinished files are excluded from this total.

## 2026-12-19 · Matched model choice

- At 11:05 UTC the [selection rule](comparison.md#result-on-the-spark) chose GPT-OSS-120B for further training. Mean validation scores were 0.456986 and 0.436683. Both full models ran on the Spark for $0 in cloud fees. The GPT-OSS projection update averaged below the unadapted policy. Began encoding 8,208 fresh training briefs for its league experiment.
- The isolated Materials Project pilot verified 883,138,568 bytes from 48 matched systems and produced 3,149 site pairs without a rejection. These private inputs and observations stay outside the public corpus.

## 2026-12-19 · Tooth editing and simulation checks

- The [offline playback](../examples/beam/gears.html) compares the original, middle and short-run choices under 16 conditions. Checked both screen sizes, the reported 42.08 ps stop, changing the sign of load and the terminal work against the original simulator. Rendered from the 15,824 rotor atoms.
- The initial assembly's additional 1,800 CG steps reduced the force norm to 0.760 eV/Å but still missed 0.01. In the unmodified follower, two hydrogen sites sit just 1.341 and 1.382 Å from bushing carbons other than their bonded parents. Both approach 1.300 Å during relaxation. Treat this interface separately from the inter-gear contact.
- At 11:20 UTC began the [four-way tooth study](motion.md#reshaping-teeth). Each rotor has ten repeated surface rows. All-program checks on both rotors admitted 44 choices including the original, rejected 15 for carbon coordination, and removed two duplicate programs. Both hosts agreed on the initial contact and counts. A short preliminary calibration used 44 matched edits for timing. Final selection uses independent, full-turn trajectories and is separate from the model comparison.

## 2026-12-19 · First language-model league and format correction

- At 11:28 UTC, 1,002,628,644,619 bytes in 2,023 complete objects had passed verification. The readers had examined 415,525,311 structures, retaining 25,865,888 with 635,314,257 atoms. Partial OC20 training data is excluded.
- The GPT-OSS projection league processed 2,030,790 new prompt tokens and played 2,363,904 matches over three seeds. Mean validation improved by 0.0161 with mixed seed results. The best constrained seed lost nearly all full-vocabulary probability on allowed machine answers.
- [Testing a loss for valid codes](training.md#retaining-valid-outputs) recovered over 99.8% average legal mass for both machine tasks on CPU. Two replays agreed on every aggregate. Added weight 0.10 to the decoder self-play settings before fitting attention. Tests compare the exact gradient against a dense full vocabulary.
- All four original FIRE trials reached their iteration limit. The peak-contact forces for the middle and short-run choices fell from 18.75 to 2.28 nN and from 12.92 to 0.64 nN. The residual forces leave both estimates provisional. The [beam report](../reports/beam-panel.json) records each terminal norm.
- Restored all splits of frozen science, gears and bearings from a 115,387,984-byte snapshot subset and played two complete five-call episodes from the new directory. The tooth study pipeline test exported 88 rotor variants and all five trial stages. The Hugging Face Datasets streaming client opened 38 configuration/split combinations offline. These small test episodes are excluded from the principal tournament.

## 2026-12-19 · Decoder and coordinate checks

- On the Spark the [attention replay check](../reports/decoder-gpt-oss.json) reproduced the final states exactly for the first, middle and last bearing training batches. All sixteen attention projections had nonzero gradients. The adapter has 2,904,192 trainable parameters. Peak measured CUDA allocation was 70.65 GB. The three gradient checks processed 5,690 to 7,009 tokens/s.
- Began caching the nonmoving training, self-play and validation inputs. Implemented the [coordinate checks](training.md#does-the-model-read-the-coordinates) separately from policy selection. Testing the transformation rules on 1,050 validation prompts produced 3,536 distinct variants. The final evaluation awaits the lock.

## 2026-12-19 · Static solver follow-up

- On the original CAD pose, near contact 15559–5374, moving the H from 1.300 to 1.301 Å changed the projected force from +0.880 to −3.275 eV/Å. The central energy derivative at the previously relaxed distance matched the projected force within 0.00001 eV/Å. Added a [graph preconditioner](motion.md#static-force-convergence) with extra stiffness only in these directions.
- The original CAD pose reached a free force norm of 0.00956 eV/Å after 395 new evaluations. At the original axes' high-reaction pose it reached 0.00803 in 413 evaluations. In a separate LAMMPS process the maximum final force-component difference for the CAD pose was below 1.5 × 10⁻¹⁰ eV/Å. The CAD rim displacement was 0.962 Å RMS. These static, freely relaxing endpoints do not constitute a successful drive.

## 2026-12-19 · Extending control to both rotor surfaces

- Froze 384 moving validation requests. A feasible nominal placement exists for 375. A program passing all 36 tests exists for only 61. The [query-budget controls](motion.md#a-five-call-editor) now distinguish visiting a valid solution from returning one.
- At 12:07 UTC began the [joint assembly experiment](synthesis.md) on S8–S8. Each training window has 32 physical proposals. The first 256 trials completed 178 motions. The 120B model will control 44 possible edits on each part and three mount fields. The reverse S16–S8 direction is reserved for transfer testing.
- With only 438 support sites clamped, the initial CAD pose reached a mobile force norm of 0.00921 eV/Å and a reaction of 0.411 nN. With 1,824 sites clamped the corresponding reaction was 0.431 nN. All 23,656 original CAD bonds remained within the outer switching distances.

## 2026-12-19 · Motion and corpus milestones

- At 12:13 UTC, the Spark had 1,517,284,800,897 verified bytes across 2,199 source objects, including all 316,671,932,040 bytes of the three OC20 collections. At that time 1,187,319,054,990 bytes had been processed and 29,644,752 frames retained from 455,559,851 examined.
- Completed the [matched motion survey](motion.md#comparing-the-screens). Of 31,611 static passes at the common load support, only 8,659 at the faster speed and 19,232 at the slower speed also passed in motion. The training and play splits contain 4,800 moving requests each. Validation contains 384 and test contains 960.
- With full bushings clamped, all four selected frames met the free-atom force tolerance after preconditioning. In the [local force scans](../reports/bushing-derivatives.json) the two short contacts had strong changes in slope as the H–C separation passed 1.30 Å. The check using remote supports is still underway.
- At 12:21 UTC locked the [standalone editor](../reports/editor.json) after 624,384 duels. Its validation utility averaged over five budgets rose from 0.0682 after supervision to 0.0972 after self-play. Hiding feedback gave 0.0933, with a similar score on the fifth call. The editor is a separate control for the 120B proposal model.

## 2026-12-19 · Full-cycle assembly checks

- At 12:30 UTC the verified input count reached 1,624,241,858,342 bytes and 30,480,836 retained structures. Froze the 768 center measurements for joint self-play alongside 72 validation measurements. Tested two-stage optimization, restart, checkpoint selection, export and corruption detection on a miniature native network with synthetic outcomes.
- Ran an [edited pair](synthesis.md#worked-manual-example) and its uncut control on the same mount for 80,000 steps each. The two repeated flank cuts lowered peak support reaction from 28.31 to 6.99 nN. Delivery fell from 59.19% to 46.91%. These programs were supplied by hand.

- The portable pair now carries body-frame coordinates for further experiments. Under the [operating conditions](synthesis.md#worked-manual-example) excluding numerical refinement, the edited pair passed 8/15 to the uncut control's 0/15. At half step the nominal verdicts were unchanged and utility moved by less than 0.0024 for either. The rigid uncut trace had its maximum reaction at 781.13 ps. Chose the same 777 to 783 ps interval of both trajectories for a local flexibility check.

## 2026-12-19 · Introducing flexible motion

- At the common start of the [mobile-atom check](motion.md#short-flexible-transmission-test), the two relaxed geometries met the 0.01 eV/Å force criterion with all original bonds inside the outer cutoffs. Both keep 438 sites on the two supports per shaft. The remaining 15,146 edited and 15,386 intact sites are free. Began matched driven trials with the preset 0.1 fs step at 12:41 and 12:42 UTC.
- Tested analytic damping, second-order energy convergence, paired noise, checkpoint restart and detection of a damaged checkpoint on a small controlled system. Also exercised the thermal and moving paths with the real atom count over 30 pilot steps.

## 2026-12-19 · Orbital units and a paired control

- The [PubChemQC audit](data.md#comparing-computational-methods) checked the published water record against both input objects. All 10,256,100 frontier values and gaps available during the pilot lay on the expected eV grid. The maximum discrepancy was 3.6 × 10⁻¹⁵ eV.
- On the first paired shard's 1,863 singlet test molecules in 269 held-out composition groups, direct PM6 substitution gave 3.664 eV mean absolute error against B3LYP. A constant gave 1.084 and a linear fit 0.306 eV. Reserve the same split and formulas in the full study. This pilot is a subset of the later analysis.

## 2026-12-19 · Paired controls and playable environment

- At 13:00 UTC all eight [static support checks](motion.md#relaxed-reactions) had converged and passed the force replay. Both boundary choices preserve the ranking of the three loaded poses. The largest initial force fell from 37.48 nN to 0.965 or 0.954 nN when free to relax.
- Added `nanollm cuts`, `synthesize`, `design`, `challenge` and `match`. The manual pair beat the unchanged pair by mean payoff +0.854 across two [short rounds](synthesis.md#play-a-match). Both proposals are committed before the first score is returned. Checked all 143 tests locally.
- At 13:02 UTC, 2,297 verified source files contained 1,825,759,086,122 bytes. Of those, the preprocessing pipeline had examined 1,418,961,433,871 bytes and retained 31,526,878 geometries with 964,515,921 sites.

## 2026-12-19 · Atomic contact inspection

- Built the [offline contact explorer](../examples/assembly/teeth.html) from the two verified trajectory folders. Recomputed the minimum normalized distance from the full three-dimensional coordinates at both extrema. The edited pair has 192 new H sites. Its minimum occurred 352.41 ps after its peak force. Both events coincide for the intact pair. Tested both player sizes, seeking, picking, switching designs, force and gap extrema, playback and tamper checks.
- At 13:10 UTC all 149 PM6 files passed source verification. The 397,251,368,577 input bytes remain separate from the normalized sample. The B3LYP set had 97 of 149 verified.

## 2026-12-19 · Mobile trajectory pilot

- Replayed the first 7,000 unheated steps of both designs. Independently recomputed the energy and every force component at each retained 0.1 ps frame. Both runs agreed with those saved values. Maximum absolute work-balance errors were below 2.5 × 10⁻⁸ eV in that early interval.
- Opened four pilot configurations with the offline Hugging Face reader. The sample included 16 full coordinate, velocity and force frames, 14,002 scalar rows, both topologies and 160,002 rigid reference samples. The release check rejected the deliberately truncated study.

## 2026-12-19 · An edited transmission under reserved conditions

- At 13:17 UTC the [independent tooth study](motion.md#measured-tooth-changes) finished all four arms. Verified the training updates on the Spark and copied the records and 88 rotor geometries to the Mac. Recreated each objective and both paired controls. The self-play edits passed 25 of 48 challenges. Keeping that mount and removing both edits passed one. Uniform search over edits passed 23 and finished more often.
- At 13:20 UTC started the [follow-up on all nine designs](motion.md#secondary-integration-checks). Five of the 72 original numerical repeats had a different pass verdict. The new measurements use the same conditions and frozen programs. They also extend the finer-step trajectories to ten cycles. Keep this analysis separate from the original selection and panel.

## 2026-12-19 · Four portable machines

- Exported the four [nominal mechanisms](../examples/assembly/search.html), replayed their on-disk atom arrays and verified the force peaks, load-work totals and closest atom pairs. The edited league contender passed ten of the 15 portable challenges to its intact control's zero. The edited nominal reaction peaked at 1.665 nN. The intact version peaked at 10.962 nN.
- Set aside the common 691 to 697 ps interval for a second mobile-atom check, based on the intact control's peak at 694.75 ps. Kept the manual and optimizer studies distinct in the dataset. Began step refinement for both earlier manual runs at 13:27 UTC.

## 2026-12-19 · Assembly supervision and two terabytes

- Finished all 36,864 two-pitch trials for the assembly teacher. Of the 12,288 proposals per pair, 8,502 completed for S8–S8, 9,787 for S8–S16 and 12,088 for S16–S16. Expanded the measurements into 221,184 scores for six objectives. Verified the operating windows and proposals independently on the Spark. The supervised, self-play and validation sets contain 6,912, 768 and 72 prompts respectively.
- At 13:37 UTC, 2,352 complete source files held 2,038,255,458,832 verified bytes. The processed portion covered 1,641,136,931,948 bytes with 32,905,119 retained geometries and 1,017,633,239 atom sites. These measurements include incomplete collections and sampled views. Frozen model inputs have separate receipts.

## 2026-12-19 · A common failure before transmission

- Neither direct 691 ps relaxation of the selected [tooth pair](motion.md#sensitivity-to-the-path-of-relaxation) passed the original CAD edge check. The same C–H edge failed at 690 and 692 ps and on a separate machine at 691 ps. Retain all eight failures. Tested a different minimization path on both machines at 691 ps with the original forces and constraints. Both new preparations passed, with ~1.28 eV less potential energy than their direct counterparts.
- Started the Spark dynamics from the two new preparations at 13:42 UTC. Recomputed all ten static states on the Mac with the standalone executable. Maximum force difference was 1.21 × 10⁻⁹ eV/Å. The largest cross-platform difference in reconstructed support positions was below 10⁻¹¹ Å. Both early 300 K manual runs showed a different C–C edge over cutoff at 0.2 ps. Track its persistence and identify the site types before drawing conclusions.

## 2026-12-19 · Model packaging checks

- Prepared [two local model card layouts and an export audit](training.md#v1-adapter-snapshots). Verified the prompt templates and legal menus with the pinned GPT-OSS tokenizer. Checked the archive path and the standard PEFT and sparse readers on a small synthetic Transformer. Deliberate extra weights and changed epochs failed verification. Full-size forward comparisons require the validation locks and final exports.
- At 13:48 UTC both new warm runs showed one or more cutoff crossings during the initial heat bath. In the manual pair, edge 4606–4607 stretched to 2.28 and 2.25 Å by 0.2 ps. This bushing bond adjoins one of the two short extra H–C contacts. Check an alternative initial geometry with the same topology. Keep this targeted experiment separate from the selected machine and existing tests.

## 2026-12-19 · A different interface minimum

- The [contact separation trial](motion.md#separating-the-contacts-before-heating) retains the same atom count and CAD edges. A 2.0 Å temporary target cleared all eight initial non-parent contacts shorter than 1.8 Å. Both 691 ps local minima were about 1.73 eV lower than after the damped approach alone. Started two pairs of heated comparisons at 13:57 UTC.
- At 14:01 UTC all 298 pinned PubChemQC objects had passed verification. Across the collection 2,377 files held 2,136,702,589,511 bytes. The remaining incomplete sources were MP phonons and QM9 density. Conversion was still running.
- Added edge IDs and distances, non-parent hydrogen–carbon separations and time-resolved extensions to the motion data. The offline Datasets client opened four pilot configurations after the change. The release validator rejected the partial study. Replayed both new contact preparations with standalone LAMMPS and reconstructed their starting displacements to within 1.5 × 10⁻¹⁴ Å on another host.

## 2026-12-19 · Transfer to two bushing sites

- Took the two compressed H contacts in the uncut control at 691 ps. Prepared three fragment sizes, with matched termination between the damped and opened geometries. Finished 1,224 AIREBO and GFN2-xTB displacement measurements. For each of the four 30-atom poses, the PBE-D3(BJ) radial force agreed with a central energy difference within 0.00008 eV/Å. Larger fragments and sensitivity calculations were still running.
- Added [site queries](contacts.md) and four small sample frames. Checked byte parity with the frozen training questions for four tasks and verified axis remapping through all 24 proper signed permutations. Defined the 512-question transfer diagnostic in advance of the final checkpoint.
- Finished the PM6 and B3LYP conversions. Limited the QM9 density mirror to 23 complete archives to preserve Spark training space. At 14:29 UTC the inventory had 2,395 complete files totaling 2,256,042,414,771 bytes. MP phonons continued. The model inputs were already frozen.

## 2026-12-19 · Matched molecules and displacement tests

- At 14:38 UTC the two 149-object collections produced [3,065,769 matched PM6 and B3LYP records](data.md#measured-across-the-two-complete-collections). A linear correction of the PM6 frontier gap yielded 0.2282 eV MAE on 2,468 reserved reduced compositions. The training-mean control yielded 0.8691 eV. Use the [full report](../reports/spectra-final.json) for per-split results.
- At the first compressed contact in the 57-atom fragment, moving H outward by 0.01 Å raised AIREBO energy by 0.190 eV and lowered the GFN2-xTB result by 0.028 eV. At zero displacement, PBE-D3(BJ) forces on the two H sites were +3.688 and +3.656 eV/Å in compressed poses, −2.243 and −2.256 after opening. Specified ten more direct displacements per site and preparation at two fragment sizes. Keep this follow-up separate from the validation metric.

## 2026-12-19 · Attention training and frame replay

- At 14:47 UTC the final 9,984 moving prompts finished encoding and the Spark started loading GPT-OSS-120B for training. Total exposure for the supervised attention stage is 11,775,500 input tokens per epoch. The complete frozen-prefix replay gave zero measured relative error. Before the first update the expanded validation score was 0.426665, including a moving-drive component of 0.24345.
- Regenerated all 38,853 supervised and validation science examples on the Spark and checked the resulting records on the Mac. Solving equal-radius neighbors in the original order made the check independent of the later sorting change. Maximum angle discrepancy was 1.21 × 10⁻⁶ degrees. The [compact training configuration](data.md#recover-the-geometry-behind-a-science-question) covered 50 sources in 61.61 MB, including both frames for energy comparisons.
- The Mac's first Datasets single-row read succeeded but Arrow hung while shutting down. Limiting its thread pools and closing the stream explicitly allowed the reader to exit. Applied the same precautions in the offline release checker.

## 2026-12-19 · Self-play against load and misalignment

- At 15:03 UTC started the [mount game](motion.md#playing-against-operating-conditions). The prior selection tables yield 94 distinct machines including nearby placements. Use 4,606 development trials to pick both individual machines and a four-machine portfolio, then lock before evaluation and load transfer.
- Checked the optimizer on a game with a known mixed equilibrium and a dominated option. Verified all three condition generators and the same-mount controls. The GPU continued attention training on the Spark with no paid service.

## 2026-12-19 · Portable choices and grid convergence

- The four 57-atom PBE-D3(BJ) force projections at grid level two changed by 0.0049–0.0106 eV/Å relative to level one. Started the 30-atom fixed displacements at 15:11 UTC. A +0.01 Å change at the two compressed sites lowered the electronic energy by 0.0357 and 0.0327 eV in these smaller fragments.
- At 15:16 UTC the 120B run was at supervised update 328 of 1,895. Added [single-observation replay](training.md#replay-the-proposals-on-a-cpu) to the deployment commands. With fixture logits, all 32 leading assemblies matched direct prediction. Replaying the five manual codes gave the same 15,584-atom motion summary field for field. This checked the replay implementation before the trained checkpoints were selected.
- Independently audited the first 49 stress trials including 26 collisions, 23 completions and four passes. Wrote and read the typed table and checked machine IDs, condition identity and delivery credit.

## 2026-12-19 · Frozen inputs and matched inference budgets

- The two remaining phonon downloads finished. At 15:22 UTC there were 2,404 complete files and **2,268,438,651,571** verified bytes with no pending partial files. Kept 20 of 90 MP phonon and 23 of 134 QM9 density archives. The other 59 sources were complete. Started a fresh rehash of every object and normalized table and a final curriculum merge. The separate supervised run kept its frozen curriculum.
- Fixed a [deployment study](synthesis.md#does-the-learned-proposal-help-at-a-fixed-search-budget) for the selected assembly model before the first supervised attention epoch ended. Four search methods, three seeds, four pair requests, 111 screening and refinement measurements per search. The checks passed on short fixture runs with a controlled input distribution, including cold reversal and independent replay. The full comparison follows the primary and assembly tests.

## 2026-12-19 · First attention epoch and exact coordinates

- At 15:26 UTC the first pass over 51,209 supervised examples raised mean science accuracy from 0.36887 to 0.49996 and the moving-drive component from 0.24345 to 0.26669. The bearing component fell from 0.61937 to 0.55020 and static gears from 0.42486 to 0.34600. Overall validation fell from 0.426665 to 0.418224. Keep the initial state in the original selection rule.
- The [merged question pool](data.md#question-pool) contains 2,956,419 prompts across 55 sources. It is larger than the frozen model inputs.
- The 1,015,758-frame Mac pilot yielded 928,851 distinct coordinate records. The offline reader opened both halves of the [geometry index](data.md#get-coordinates-and-labels-from-a-local-snapshot). Extracted three distinct periodic carbon cells with energies and forces. Tested cross-source duplicates, evaluation overlap, atom ordering, signed zero, method changes, input corruption and reproducible sampling.

## 2026-12-19 · Replaying questions

- Recovered all 1,652 validation prompts from their full source frames for an [offline quiz](data.md#try-the-science-questions-in-a-browser). Tested answer reveal across all eight tasks and examined phone and desktop layouts. Added checks for a changed prediction file, wrong label, invalid menu choice and mismatched density-probe distance. Test outcomes stay hidden until the model selection is frozen.

## 2026-12-19 · Two signs of the energy change

- Completed all 40 nonzero 30-atom PBE displacements and verified the four zero-displacement forces by independent finite differences. The largest absolute discrepancy was below 0.000072 eV/Å.
- The default SCF solver did not converge in 150 cycles on the damped H15558 fragment at −0.15 Å. A [shifted iteration](../scripts/cluster_retry.py) converged in 36 cycles with unshifted orbital-gradient norm 0.0000161 and projection +6.21194 eV/Å. The other 39 points used the original solver. The audit accepts a retry only with the corresponding method and provenance.
- For both sites and both preparations AIREBO and the electronic methods disagreed on the sign of a 0.01 Å [energy change](contacts.md#what-changed-at-001-å). This challenges the contact model locally. It gives no quantitative correction for transmission efficiency.

## 2026-12-19 · Second attention epoch and full-cycle selection

- The second supervised pass reached 0.466099 validation against 0.426665 at the start. Components were 0.55169 science, 0.62671 bearings, 0.39901 static gears and 0.27199 moving gears. The held-out comparisons remain sealed.
- Added `nanollm optimize` for [a new brief](synthesis.md#optimizing-a-new-brief). Verified each individual strategy follows the same proposals and decisions as in the matched deployment study. Added a separate, optional full-cycle qualification after a short-run winner collided at 322.59 ps. The alternative design passed eight primary cases against two for the original on the same 15-case panel. This was uniform initialization with physical feedback. It used no language model.

## 2026-12-19 · A fourth local force model

- At 16:12 UTC the four 0.1 fs unheated motion runs had finished on the two hosts. None of the four final blocks showed an edge over its cutoff. Half-step and heated runs continue.
- Evaluated the four [AIMNet2 members](https://huggingface.co/isayevlab/aimnet2-wb97m-d3) at 13 positions per fragment. The largest component difference on rotating, translating and reordering the central inputs was 0.000039 eV/Å. The largest central derivative discrepancy was 0.00559 eV/Å or less. At the compressed H sites of the 57-atom fragments the models overestimated the outward projection relative to PBE. GFN2-xTB gave the smallest native-site component error of the [three inexpensive methods](contacts.md#how-well-do-cheaper-models-reproduce-these-forces).
- The 115-atom default iteration was still oscillating at step 36. Started independent shifted iterations for the other three centers using the same geometries and Hamiltonian in a separate directory. No forces from unconverged calculations enter the comparison.

## 2026-12-19 · Portable assembly training inputs

- Recovered the [assembly workspace](data.md#recover-the-assembly-training-inputs) from an independent local release candidate. The train and validation subset occupied 53,959,448 bytes in 11 files, including the original CAD parts. Read all 6,912 supervised labels, 768 play requests and 72 validation requests from a new directory. The native loader reconstructed the legal codes and measurement text. A changed final decision was rejected on test restoration in a fixture. Original test inputs have a separate destination.

## 2026-12-19 · Connecting the data and adapter releases

- Replayed the initial [comparison](comparison.md) receipts against the pilot release. The same 21,408 training and 2,179 validation prompts produced 5,484,284 GPT-OSS tokens and 4,126,329 Inkling tokens. The projection league reused 8,208 requests.
- Matched the active attention run to the exact local source files using their SHA-256 digests and row counts. Its three self-play files contain 13,008 requests and 3,269,818 prompt tokens. The five validation files contain 2,884 questions and 662,087 tokens.
- Added a [combined verification](training.md#match-model-snapshots-to-atompile) step. The offline dataset client also opened the revised assembly partitions from the pilot snapshot. A complete release check requires both final evaluations.

## 2026-12-19 · Third attention pass and local coordinates

- The third supervised pass ended with 0.475063 validation, comprising 0.63611 bearings, 0.40232 static gears, 0.57226 science and 0.27679 moving gears. Force accuracy fell from 20.3% to 16.3%. The fourth pass is running. At 16:47 UTC the 94-design game had locked its mixture on development conditions with a 0.000666 gap between the equilibrium bounds.
- Generated a [matched local force set](training.md#local-force-study) from the verified frame tables. The 584,558 training force questions included 11,636 frames excluded by the original training corpus. Of 25,600 candidates, 537 lacked unique axes and 63 had repeated questions or frames. Reproduced all 22,016 retained training, play and validation pairs from the saved frames on the Mac. Kept the mechanical experiments independent.
- Repeated each of the 128 contact questions after eight random proper rotations, translations and atom permutations. Each gave the same printed prompt and rotated the moves back correctly. The [energy evaluations](contacts.md#does-a-small-move-lower-the-energy) included both axis systems. The maximum centered force discrepancy at 0.005 Å was 0.000954 eV/Å or less. All 128 exported native sites reproduced the calculated local prompts from XYZ.
- Completed the eight independent 57-atom finite-difference calculations. The maximum absolute difference from the analytic PBE projection was 0.000210 eV/Å. Started the longer displacement profiles and a separate shifted solver for H15558 after 51 oscillating iterations on its largest boundary.

## 2026-12-19 · Final source recheck

- Finished the [second pass over all downloaded bytes](../reports/atompile.json) at 16:55 UTC after 91 minutes. Rechecked every raw checksum and normalized file, then matched all 2,585 inventory rows to the source lock on a separate host. There were 2,404 verified objects, 2,403 physical views and one separate Moore CAD archive. The 61 sources include two partial collections described in [the data guide](data.md).
- Verified the force pairs' six new dataset configurations in the offline client on a development snapshot. Tested supervised and league updates, resume, rotation covariance, deterministic geometry export and mismatched recording rejection. The previously verified training inputs stay unchanged.

## 2026-12-19 · Exact geometries and a second electronic solver

- Verified the [source selection](../sources/v1.json) on both machines and against all 2,404 receipts. The [full coordinate index](../reports/geometry-index.json) took 464 seconds on the Spark and occupies 1,487,860,527 bytes in 38 pieces. Of 35,226,727 distinct keys, 632,719 occurred more than once. The maximum multiplicity was 465. No audit key appeared in the ordinary pool. The definition is sensitive to rotation, translation and atom order.
- Tested [PySCF's second-order solver](https://pyscf.org/user/scf.html) to address the largest clusters where the ordinary iteration oscillated. On the earlier difficult H15558 point at −0.15 Å, a shifted coarse-grid guess followed by a full-grid Newton calculation gave a 1.92 × 10⁻⁶ orbital residual. Across all 90 components, the maximum difference from the independent shifted calculation was 0.0000681 eV/Å. Their energies differed by less than 3 × 10⁻⁹ eV. This checks the implementation on 30 atoms. It does not establish convergence of the larger fragments.

## 2026-12-19 · Attention selection and an atom ordering problem

- Fourth supervised validation was 0.473331. Selected epoch three at 0.475063. The league resumed from that state and captured opponent zero. All choices still use validation. Stopped the oscillating default H15558 three-shell damped calculation after 2 h 52 min. The last printed energy was cycle 56. The shifted run continued separately and the second-order calculation started on the three-shell opened state.
- The [cross-source comparison](../reports/source-comparisons.json) found 75,534 exact geometric overlaps between two ANI collections with identical stored energies and only 66.41% agreement on screened force directions. Re-reading all 1,635,852 retained ANI rows from 94 verified raw objects reproduced their positions, atomic numbers, energies, configuration IDs and forces. In 47,769 of the shared cases the vectors matched only after permutation. ANI-1x had smaller residual torque in every one. The [independent checks](../reports/force-diagnostics.json) include the nonperiodic frames with forces from every source.
- Preserved the pilot, then excluded all raw `ani2x` forces from the new study and [rebuilt](training.md#local-force-study) the 22,016 pairs. Replayed every pair on the Spark and the Mac. On validation, the radial control now scores 0.286 alignment and the constant negative x choice scores 0.206. The original placement run had seen 596 force examples from this source during supervised training. Preserved its inputs and scoring. Began downloading the [authors’ release](https://zenodo.org/records/10108942) to check site order independently.

## 2026-12-19 · First league epoch and a new challenger

- The first attention self-play pass scored 0.468817 against a supervised 0.475063. Moving gear credit rose to 0.30061 and static gear credit to 0.45005. Bearing credit fell to 0.56489. Force accuracy rose to 21.3% and energy comparison accuracy fell to 44.6%. Selection still uses the predeclared aggregate.
- At 17:29 UTC the [load-and-alignment game](motion.md#measured-load-game) finished 6,066 simulations. The four-machine fleet raised the mean credit of its weakest group from zero for the robust single machine to 0.129 in evaluation and 0.048 in transfer. The earlier champion had more passes on transfer. The second fleet member passed 42 of 96 evaluation cases and 19 of 48 transfer cases.
- After observing this result, fixed [a prospective test](motion.md#fresh-crossover-study). Its primary endpoint is the new design's paired difference in pass fraction against the earlier league champion over 192 new stress trials. Started the new cases at 17:32 UTC. Keep these measurements separate from the data that suggested the candidate.

## 2026-12-19 · Duration, duty and chemistry checks

- The [1,296 follow-up simulations](../reports/endurance.json) finished at 17:40 UTC. The original league edits passed the same 25 conditions at each one-turn timestep. Of those, 24 also passed the ten-turn run. Taking the intersection across settings gave 19 of 48 for uniform cuts, one each for the placement searches and zero for intact teeth at either selected cut placement.
- Replayed both primary designs from the new study independently on the Mac. The nominated program passed 98 of 192 stresses and the previous champion passed 59. The new program won 45 previously failed cases and lost six. The paired 95% interval was +14.1 to +26.6 percentage points. On the 53 common passes the new design delivered 71.05% of the work supplied versus 74.09%. Crossover controls and repeated long runs remained in progress.
- Stopped the stalled shifted solve on H15558 opened at cycle 31. Its independent Newton solve continued. Started a separate shifted solve on the other opened contact. Added checks of orbital history, unshifted energy, gap and residuals for Newton results and replayed the independent 30-atom control.

## 2026-12-19 · Geometry and validation cross-checks

- At 17:54 UTC, self-play epoch two reached 0.474568 on validation. The supervised leader remained at 0.475063. Drive and gear utility improved relative to that checkpoint, while energy answer accuracy fell from 62.5% to 42.9%.
- Compared six [portable assemblies](motion.md#inspect-the-geometry). Both cut choices passed 13 of 15 at the new placement and 10 of 15 at the old placement. The two intact controls passed seven and zero. Exported the new tip-cut pair to XYZ and V3000 and verified the site counts, caps, edges and both sizes of the offline replay.
- The level-shifted H15558 damped calculation was also oscillating at cycle 21. Replaced that individual run with the second-order protocol. The H15703 damped calculation approached a stable energy with the shifted method.

## 2026-12-19 · Independent ANI-2x alignment

- Verified the 3.706 GB archive against the authors’ MD5 and recorded the archive and member SHA-256. Matched 1,556,776 structures by original ID and all sites by position and element alone. All 498,857 changed frames had a different coordinate sequence but retained the authors’ vector sequence. Applying the position map reduced the maximum error from 96.33 to 0.00000763 eV/Å. See [the independent test](data.md#independent-alignment-with-the-authors-archive).
- The separate labels preserve the frozen experiment and allow a sensitivity check on unchanged predictions. A full development build retained 2,481,800 training and 244,047 validation questions. It changed 5,985 and 435 answers respectively and omitted 558 and 48 newly ineligible questions. The original source is excluded completely from the independent force study.

## 2026-12-19 · Testing a larger library of gear teeth

- Verified all 1,544 initial runs from the fresh crossover. On the new placement the tip cuts, diagonal cut and intact controls passed 98, 87 and six of 192 stresses. On the previous placement they passed 48, 59 and zero. The direction of the difference between cuts depended on the placement. The tip cuts on the new placement passed none of the 48 fastest cases.
- Enumerated 187 geometries per rotor including all 44 earlier designs. Retired the first 32-program speed pilot after finding a filename mismatch in replay. Restarted the [one-rotor survey](motion.md#the-complete-surface-row-library) with explicit record names. Tested the new policy loop and a replay of a short pilot before launching three equal-budget searches at 18:11 UTC. Fixed the speed comparison before any of the three winners were known.
- The third GPT-OSS-120B self-play epoch reached 0.476296 against 0.475063 for the leading supervised pass. Its mean utility improved from −0.4464 to −0.3738 for moving drives and −0.1954 to −0.0503 for static gear mounts. Bearing utility fell from 0.2722 to 0.1313. These are validation measurements.
- Verified `nanollm cuts S16 --all-rows` returned 187 distinct masks with 963 corresponding to the older edit 59. Rebuilt the crossover candidate with `nanollm carve`. Its XYZ, connection table and every step of the motion file were byte-identical on the Mac.
- Replayed the 48 paired cases with half the integration step. The tip-cut design changed three outcomes, passing 23 versus 24 on the original step. The previous winner retained the same 13 passes.
- The 4,476-run speed survey finished at 18:20 UTC. Reconstructed all 373 rankings and work checks on the Mac. Masks 588 and 963 led with 0.59557 credit. Added the larger shape library and the training duels to the snapshot builder and checked a complete toy replay with failed engagements.

## 2026-12-19 · Thermal checks of the crossover candidate

- At 18:25 UTC, the [matched turn screen](motion.md#the-tip-cuts-under-flexible-motion) found that the intact design hit the collision limit at the first three speeds. The tip edits passed all four. Selected 701–707 ps of the 54 ps per pitch run. Added a separate check of the interval leading to the first collision at 39 ps per pitch.
- All four minimizations passed the edge and mobile-force checks. Started the two fresh paired heat seeds on both machines and both windows. These results cannot establish full-cycle flexible operation.
- At 18:29 UTC the fourth self-play epoch reached 0.481268 on validation. Bearing, gear, science and drive components were 0.57507, 0.47728, 0.54942 and 0.31818.

## 2026-12-19 · Releasing all tables together

- Passed 264 tests before adding the [complete release recipe](data.md#assemble-the-complete-edition). The Spark input check found all files required for the original design and placement studies. The 12 locations still outstanding at 18:38 UTC cover test labels, assembly, speed, longer checks and flexible motion.
- Added coverage checks for every listed Parquet file and rejection of extra shards in the data directory. The offline reader opened all 27 splits of the earlier design snapshot. Passed nine focused release tests, including a relabeled partition, false row counts, an unexpected file and a missing mechanical table.
- At 18:41 UTC, replayed the first two programs of the 160-pitch crossover. The tip cuts passed 19 of 48 disturbances versus eight for the former league winner. Both lost five cases relative to one full engagement cycle. The nominal measurement is separate.

## 2026-12-19 · Full cycles on reserved sizes

- At 18:44 UTC chose a separate [long-duration comparison](motion.md#complete-cycles-on-held-out-meshes) of ten deployment methods, including the root model, single-move supervision, self-play, five-call policies and exhaustive short screening. Recorded the rule in `c1edbeb` before finishing placement training. No outcome filters enter request selection.
- The fifth self-play pass reached 0.477527, behind 0.481268 at epoch four. Its science and moving scores increased slightly. Added a separate complete-cycle table to the v1 build.
- Ran the deployment protocol on two development placements from the S8–S16 library. On 220, all four conditions and the time refinement reached completion but none passed. On 440, two cases collided. These development checks do not enter the 72-request benchmark. Thirteen tests of the new panel and dataset staging passed.

## 2026-12-19 · Solver and environment checks

- Stopped the level-shifted H15703 opened calculation at cycle 21. Its energy had risen from −2426.8981 to −2426.6192 Hartree. Retained the input for the [second-order solver](contacts.md#measuring-forces). The first Newton iteration on H15558 opened reduced the reported orbital-gradient norm to 0.000213. No force is accepted until the final unshifted checks pass.
- At 18:54 UTC started independent PBE-D3(BJ)/def2-TZVP measurements on the four 57-atom fragments. This tests the basis at the original level-1 grid and fixed locations.
- Passed 272 local tests. Checked [the direct GPU dependencies](../configs/spark.txt) against the running environment with an offline dry run and `pip check`. All requirements present. The comparison and both subsequent placement stages used the Spark with zero paid API calls.

## 2026-12-19 · Training directly on physical labels

- Added the [streaming reader](data.md#stream-structures-for-training) for composition-separated batches of coordinates, forces and other measurements. It can distribute entire source objects between workers, retain all measurements or select the first copy of a geometry and verify every opened object. The ANI-2x path checks the keyed independent forces and the site permutation before yielding a batch.
- Built a local hard-linked test snapshot on the Spark. At 19:05 UTC the independent reader had rehashed all 1,302,557 training geometries from ANI-2x, covering 20,474,415 sites. All were joined to original vectors. The independent comparison flagged 442,143 rows with a force difference above the threshold. The training split had 1,240,899 first occurrences across sources.
- The larger search selected the masks 64 and 963 at 80 Å, −5.25 Å axial offset, register zero. The independent `nanollm carve` replay on the Mac passed one nominal cycle of the 15,160-atom assembly at 54 ps per pitch with 61.75% delivery and peak reaction 4.39 nN. No independent speed results contributed to the selection.

## 2026-12-19 · Final question audit

- After placement selection, recovered the 2,502 science test questions from 2,691 unique source frames. The [separate checker](../reports/science-evidence.json) verified all 41,355 questions across the frozen splits, including the raw force answers.
- The [author-aligned labels](../reports/ani-labels.json) differ for three of the 53 ANI-2x force test questions in this experiment. All 53 still qualify. Leave the original test intact for comparison and measure the effect of the corrections separately.
- Across the complete 55-source question pool, realignment changes 6,729 answers and disqualifies 649 questions. The default `tasks_aligned` view retains 2,955,770 prompts with the same group assignments.

## 2026-12-19 · Placement model selection

- At 19:06 UTC the last of six GPT-OSS-120B league passes finished on the Spark. Across the two attention stages the model processed 71,066,853 positions and completed 1,248,768 self-play duels. With cached frozen layers, the two optimizations took 3 hours 29 minutes in total. No paid calls.
- The [validation rule](training.md#placement-selection) retained supervised epoch three and self-play epoch four. At 19:07 UTC locked `8cd4e758459ce3b0ae9d2dd75536c8a000f928c985feac20cf15827c7400232a` before starting held-out inference. Matched the [lock](../reports/placement/locked.json) to both training results and their validation curve digests after transfer.

## 2026-12-19 · Confirmation runs

- Finished the [crossover study](motion.md#confirmed-results) on the Spark and checked all 1,936 simulations on the Mac. The new tip-cut assembly passed 98 of 192 individual stresses and 19 of 48 ten-turn trials. The prior league choice passed 59 and eight respectively. On common passes it retained the higher aggregate delivery.
- Added the three tables to AtomPile. The six-assembly viewer uses a different set of 15 tests. Neither protocol accounts for a flexible thermal rotor over a complete turn.

## 2026-12-19 · Electronic convergence and three rotors

- The 115-atom H15558 opened Newton calculation converged in three macro iterations, yet its unshifted gap was negative, −0.00078635 Hartree. The independently checked orbital-gradient norm was 1.20 × 10⁻⁶ and the energy discrepancy 1.27 × 10⁻¹¹ Hartree. Rejected the solution before gradient evaluation. At 19:17 UTC began the corresponding H15703 calculation separately.
- Added [coupled motion with a shared idler](idler.md). The C implementation advances the angular rates of the idler and output and sums both simultaneous contact forces on the middle support. All six Mac tests passed. At 5 fs, two pitches of the manual example gave delivery 0.58489300 and peak reaction 5.89199 nN on both hosts. The 16-pitch Mac check then gave **8.11766 nN**, above the 8 nN limit.
- Fixed the [idler study](../configs/idler.json) before the joint assembly model trained. The baseline is an intact 27,130-atom machine. The edited control `28 59 28 0 6 0 8 0 7` was chosen from six nominal development trials. Measure whether the model helps on this coupled system with the same simulation budget as a uniform prior.

## 2026-12-19 · Reading the whole physical pool

- At 19:26 UTC the first full batch-reader check completed on the hard-linked snapshot on the Spark. [All four partitions](data.md#stream-structures-for-training) matched the frame index, including composition assignments, distinct first occurrences and ANI-2x reference counts. The check rehashed every one of the 36,028,913 geometries. This is a preflight for the combined dataset.
- The unchanged three-rotor control balanced its energy to 4.53 × 10⁻⁶ over two pitches at 20 fs. Its peak force rose to 33.68 nN over 16 pitches at 5 fs. The minimum reduced distance fell to 0.6366. These results informed no model selection.

## 2026-12-19 · Thermal handoff

- At 19:31 UTC the independent replay stopped on a strict scalar comparison. The original files, completion hashes and every integrated time step checked out. In all seven completed warm driven stages examined, only a fresh evaluation of the starting forces differed in the displayed reaction or torque. The largest reaction discrepancy was 5.65 × 10⁻¹⁴ nN. Reconstructing from the verified terminal bath forces matched all seven exactly.
- The [updated checker](motion.md#replay-diagnostics-and-data) checks the bath handoff first and retains the exact comparison of every scalar with the original history. No trajectories changed. Fifteen thermal and dataset tests passed before the replay.

## 2026-12-19 · Flexible gears after heating

- The [mobile comparison](../reports/flexible-search.json) passed the exact scalar replay across 640,000 integrated steps on the Spark. The maximum component difference on independent force evaluation was 5.85 × 10⁻¹¹ eV/Å. In both thermal seeds the edited gear reduced peak net contact by just over 1 nN. Both assemblies had the same two original C–C edges over 2 Å in the bushing. High work residuals preclude a delivery claim.
- The [shared-idler study](idler.md) started its uniform control arms on five Spark CPU workers. A development replay tested the proposal updates, saved seeds, qualification and typed dataset rows. All 29 tests in the combined transmission, release and flexible-motion check passed.

## 2026-12-19 · Separating the bushing contacts

- Audited all 280,000 integration steps after the revised preparation. No original edge exceeded its cutoff in any of 288 archived frames. The [second warm comparison](motion.md#separating-the-contacts-before-heating) showed smaller maximum work residuals and lower peak contact forces for both edited runs than for their intact controls. Peak support forces remained high.
- The new three-rotor export reproduced both control cycles from explicit programs on the Mac. The reader checks XYZ order and V3000 bonds, the independent force samples and the extrema in playback. All 11 tests passed. Exercised the motion and close-up controls at desktop and narrow widths for both two- and three-rotor designs.

## 2026-12-19 · Independent temperature check

- A 3,000 K electronic-temperature control on the 30-atom H15558 fragment gave a fractional-occupation force within 0.000016 eV/Å of a free energy difference. A difference of internal energies was off by 0.758 eV/Å. At 19:53 UTC began the separate [300 K electronic check](contacts.md#sensitivity-to-orbital-occupations) on the 115-site opened fragment. This preserves the failed integer-occupation calculation.

## 2026-12-19 · Excluding an incomplete reference panel

- Both 115-atom H15558 cases failed the positive-gap check after three Newton iterations. Preserved [the rejection evidence](../reports/rejected-contacts.json) separately. For the integer-occupation comparison require complete 30- and 57-atom panels. The [contact protocol](contacts.md) keeps all 12 geometries for the computed AIREBO, GFN2-xTB and AIMNet2 predictions.
- Rebuilt the smaller panel with the dense-grid control. Verified 36 central measurements and 1,224 points from AIREBO and xTB. The PBE displacements and larger basis runs are separate calculations.

## 2026-12-19 · Held-out placement

- Opened the 4,934 test questions after locking the supervised and league selections. The [self-play continuation](training.md#held-out-placement-results) gained 0.01568 over supervision. All 241 solvable drive requests came from H16–S16. The original model retained a static-gear advantage. Replacing three incorrect force labels lowered the overall score by 0.00005.
- The [five-call test](motion.md#five-calls-on-held-out-machines) found almost identical utility from the standalone editor and the language model followed by the editor. Prepared the 72-request complete-cycle study from these exact proposal traces and launched disjoint partitions on the Mac and Spark.
- Exercised all 2,502 held-out science questions in the offline reader and checked narrow and wide layouts.

## 2026-12-19 · Coordinate interventions and fixed installations

- Measured three model states on 5,471 variations of 1,640 held-out site prompts. The [paired results](training.md#paired-coordinate-results) show strong hidden-element performance. With the same physical force in rotated axes the placement policy got both signed directions right on 14 of 500 pairs.
- Defined the [fixed-mount edit experiment](synthesis.md#can-the-designer-improve-a-fixed-installation) and checked the recurring bond paths on the H16 and S32 parts. Found 44 and 12 distinct valid choices including the intact part. Started the uncut and uniform controls before training the assembly adapter.

## 2026-12-19 · Replaying the exported designer

- The [PEFT comparison](../reports/reader-placement.json) agreed on the five leading moves. The verified placement snapshot contains 22 files totaling 63,381,235 bytes. Its manifest SHA-256 is `8edff3e6dd65f11f62326ced5520f54f0c6a216572d5822b43fb3350fc8f5d9e`. Base model files remain separate.
- The [three recorded requests](../examples/recordings) replayed on CPU. The bearing returned a passing Z17 shaft and four-band Z25 sleeve. Neither gear example cleared all short-screen constraints within five calls. Launched complete turns and relaxation checks for three different selected placements on the beam.
- The independent full-cycle partition for S16–S32 finished 174 distinct placements. Before collecting tooth-edit scores, an independent local replay reproduced the short utility of all six intact reference choices in three sampled requests across both mount policies.

## 2026-12-19 · Feedback on mounting choices

- Committed the [revision protocol](revision.md) before building the extra held-out grids. It keeps the original opening for every language arm and compares visible measurements to hidden ones.
- Reconstructed the 4,800 training, 4,800 league and 384 validation sources. Checked that measured rewards agree with the original motion tables on sampled histories. Exercised supervised updates, the league, per-call replay and treatment comparisons on test fixtures.
- The separate joint tooth and placement experiment completed native prompt capture on 6,912 supervised rows, 768 league requests and 72 validation requests.

## 2026-12-19 · Portable measured matches

- The [drive environment](../examples/drive/README.md) now runs in an isolated Python 3.12 interpreter, with no third-party imports. The 850,554-byte preview reproduces all four history lengths for two policies on each of 168 requests. One-call league and supervised programs passed 13 and 9 of the 72 deployment prompts. With five choices they passed 14 and 15. These are the short tests.
- Exported 10,944 requests with 820,800 action measurements on the Spark. Verified the SHA-256 of the 58,019,374-byte archive on the Mac and matched all example IDs to the original four Parquet files before including it in the AtomPile build.
- The first joint-assembly epoch improved mean validation utility from −0.3260 to −0.2062. Two mesh families improved while S8–S16 became worse. Native forward replay on the 251 cached batches had zero observed relative error.
- The larger orbital basis preserved the signs in all four [57-atom fragment probes](contacts.md#what-changes-with-the-basis). The maximum difference in projected force was 0.0772 eV/Å when rounded up.

## 2026-12-19 · Independent replay and mounting tests

- Built the [placement lab](../examples/drive/lab.html) from 5,400 short-screen placements. Checked all 194,400 pass marks and the histories of five policies for each of 72 requests. Tested the scene and controls at two sizes using a local JavaScript DOM and canvas.
- Rechecked source split labels in every stored Parquet row that carries one. The reader now accepts internal `train` labels for revision league play. Three smaller snapshots with 83 combined splits passed.
- Restored a 47-file demonstration workspace of 364,026,903 bytes from the machine data. The isolated [CPU replay](training.md#check-the-release-in-a-clean-directory) selected the same bearing, gear and beam designs with identical JSON and coordinate hashes. The seven-case replay waits for the remaining weights.
- All three new mounts on [the original beam](motion.md#what-the-trained-model-changed-on-the-beam) passed only the overload case. They exceeded 8 nN in nominal operation. FIRE ended at the 3,500-iteration limit on all three. Started the same CG and preconditioned relaxations used on the control mounts.

## 2026-12-19 · Reference forces on the follower

- Completed the 40 displaced PBE-D3(BJ) calculations on the 57-atom boundaries. The [force reference](contacts.md#what-changed-at-001-å) now includes 40 central calculations and 1,312 scan positions. Profiles share the undisplaced geometry with the force table. The classical model and the two electronic methods agree on the sign of a 0.01 Å move in the opened 57-atom fragments. They still disagree in the compressed ones.
- Checked the [interactive profiles](../examples/contacts/forces.html) at both contact sites and two screen sizes. The missing 115-atom PBE values remain explicitly unavailable. All 24 tests of the contact tables and site questions passed. The electronic calculations are diagnostics outside training.

- Neither the original 115-atom Fermi iteration on opened H15558 nor the experimental density mixing control passed. Retained the standard iterations, added an independent population test and checked the free energy derivative again on the 30-atom control. Both control gradients agree with finite differences within 0.00003 eV/Å. Added four offline checks of the [thermal audit](contacts.md#checking-the-electron-density).

## 2026-12-19 · Speed and placement

- Verified [4,049 full-cycle integrations](motion.md#results-at-higher-speed). The expanded surface search improved coverage over the earlier tip cuts, 65 versus 37 passes in 240 cases. Uniform mutations yielded 70. On the cases passed by both the expanded and earlier pairs the earlier one delivered a higher fraction of the input work.
- Audited 4,032 displayed results for the 384 primary and secondary starts and two smaller panels. Repeated 161 on the Mac with both catalog entries and a locally exported pair. The expanded design gave identical answers from the two geometry paths. Also reproduced a cold collision on 4 with the halved step. All 12 speed tests passed.

## 2026-12-19 · Machine training data

- Added [AtomPile Machines](data.md#build-atompile-machines) to recover a focused training dataset from the full edition. Verified the first 36,000 prompts before assembly selection, covering supervision, play and validation. The 14,008 placement targets each contain one code. The 6,912 assembly targets each contain five. All 13,776 play and 1,304 validation targets were absent. The 23 packaging, reader, workspace and prompt tests passed.

## 2026-12-19 · Changes in load

- Checked unbroken motion through three changes of the drag coefficient over four turns. The reversed example delivered 0.64214 with 172,801 trace samples. Its first turn matched the constant run exactly. All seven tests passed, including analytic flywheel decay, early collision and comparison to an uninterrupted native trajectory in both directions.
- Fixed [the load-step protocol](motion.md#prospective-comparison) before measuring its results. The primary comparison uses the existing S8–S16 brief and two searches with 131 calls apiece.
- The temporary, combined AtomPile build had 4,458 listed files in 47 configurations. The offline client opened all 94 splits on the Spark. The check excluded work still in progress.

## 2026-12-19 · Paired mobile controls

- Independently checked all 138 completed changing-load records available at the first audit. The tests included three collisions. Turn boundaries, energy accounting, the final decisions and zero credit on failure matched. The first 26 table and integration tests passed.
- The opened H15703 contact passed the unshifted check at the 115-atom boundary. Its integer gap was only 0.00814 eV. The projected force of −2.2393 eV/Å differs from the 57-atom result by +0.0166 eV/Å. Keep these results outside the scored panel.
- The five-field training recipe and simulator digests matched after changing the test runner to free the decoder once proposals are fixed. Eleven assembly and replay tests passed.
- Fixed the [two-window comparison](motion.md#testing-two-policies-with-mobile-atoms) before the model-guided search. The uniform control has a 377.19 ps rigid peak. The opening procedure put all eight close non-parent H–C contacts outside the 1.8 Å cutoff at 374 ps. Twenty-six tests of window choice, mobile trajectories and release assembly passed.

## 2026-12-19 · Complete-cycle placement results

- Reconstructed and verified all 514 placements across two builds. The [full-cycle comparison](motion.md#what-survived-a-full-cycle) measured 70/288 passes following self-play versus 69 after supervision. The difference in mean credit was +0.00225 (paired 5th–95th percentile range −0.01319 to +0.01792). The five-call small editor passed 78. No policy passed an S16–S32 trial.
- Created a fresh checkout from the tracked files and installed the pinned environments offline. All 315 tests needing no external data passed. The other 32 required local assets. The included standalone replay reproduced 13 versus 9 of 72 at one call.

## 2026-12-19 · Inspecting AtomPile offline

- Scanned the complete index in a temporary snapshot. The [source browser](data.md#browse-the-sources-offline) resolved 183 examples across all 61 sources with 13,328 sites, 147 labeled with forces. The train plus audit subset had 177 examples. Both silicon collections were absent from that subset.
- Checked saved JSON and extended XYZ against every included row at two canvas widths. Rotating the view preserves the original coordinate and force axes. The eight geometry-index tests passed. The initial audit preview exposed a role mismatch on two graphene controls. The reader now applies the same reserved-source rules as the geometry index.

## 2026-12-19 · Cross-checking electronic occupations

- The last integer-occupation Newton solve failed the unassisted check. [Three of four](../reports/outer-contacts.json) 115-site fragments failed in total. The accepted H15703 opened case differed from the 57-site result by about 0.017 eV/Å. The whole shell stays outside the scored comparison.
- Tried a [potential mixer](contacts.md#producing-an-independent-starting-point) to initialize a separate Fermi-occupation calculation. Repeated the gradients and free-energy differences on a 30-atom control. The change from the original density-checked force was below 2 × 10⁻⁸ eV/Å. The six thermal solver and audit tests passed.

## 2026-12-19 · Manual transmission in motion

- Replayed the 640,000 steps of the paired [manual edit](motion.md#what-the-manual-edit-changed) and packaged 532 frames with velocities and forces. The edited peak was lower on both heated runs, by 0.73 and 2.23 nN. The intact follower ended with positive travel under both seeds, opposite to the target of −2.7°. The two incoming speeds differ. Both preparations still show extended bushing bonds.

## 2026-12-19 · Provenance check on the contact questions

- The first model run on the fragment panel stopped before inference. An outer-shell diagnostic had changed the code digest of the original contact-table writer. Moved the diagnostic's alternate input directory handling into its own script and restored the original writer. The retained tables and force labels are byte-identical. The outer-shell report also reproduced exactly.
- Both hosts verified the contact table digest and all fragments. Added a regression check against the published local receipt. All 31 contact, thermal and single-site tests passed.

## 2026-12-19 · Joint assembly choice at 23:22 UTC

- Locked the supervised weights from epoch 5 at −0.12894 on validation. The fourth self-play epoch reached −0.15934. All 12,288 duels finished, covering 222,843,117 integration steps. Started the original test on 96 reserved briefs.
- The supervised policy proposed intact teeth on every validation example. While the test inputs were caching, specified a [secondary correction for biased code frequencies](synthesis.md#does-the-teacher-overrepresent-intact-gears) with controls at identical mounts. Keep that measurement independent of the main selection.

## 2026-12-19 · Two mobile stress intervals

- Replayed 576 saved frames in the [54 and 39 ps/pitch studies](motion.md#did-the-rigid-collision-survive). No tracked edge exceeded its cutoff in the saved configurations. The largest absolute work residual in the driven intervals was 0.02085 eV.
- The rigid collision reached 22.10 nN for the intact part. After heating, its instantaneous contact stayed below 1 nN in both six-ps comparisons. The unedited follower came closer to the requested angle at both speeds. Tip removal lowered the largest 0.1 ps average force on all four comparisons.

## 2026-12-19 · Scoring the joint edit distribution

- Implemented the paired adjustment and a uniform tooth control, with a fixed mount per model. The analysis replays each unadjusted result and checks the original full-cycle outcomes. Of the 6,912 supervised target programs, 6,162 changed at least one gear, even though the most frequent individual edit code is zero on each gear.
- Fifteen assembly and replay tests passed, including an actual cold reversal. The brief recorder can now reuse the loaded joint model for the fixed-mount experiment in one invocation.

## 2026-12-19 · Operating rate of the largest follower

- Among 695 exploratory trials with some repeated controls, all seven passing programs used 125 ps per pitch. Fixed [two mounts and two independent cuts](motion.md#large-rotor-protocol) before generating 32 new installations. The five-rate comparison includes 1,280 full-cycle attempts and 320 numerical repeats.
- The four-part graph catalog and paired outcome table now have an exporter. The first 192 measurements round-tripped through Arrow exactly, preserving each program and metric hash. All 22 large-rotor and release tests passed. Added the missing load-step option to the subset packager.

## 2026-12-19 · The recorded assembly policy

- Saved [five sets of predictions](../examples/recordings/) and used the model's own codes at 900 pN nm, 50 ps per pitch. Its first eight proposals kept both gears intact. The prior adjustment proposed `053 159 200 306 400` at the same first-choice mount. It took peak reaction from 24.51 to 4.58 nN and delivery fraction from 0.640 to 0.594.
- Added optional `--adjust-edit-prior` decoding and kept the original default. Verified exact top-k order and both log probabilities against a complete small product space. Both code paths produced byte-identical coordinates and trajectories for the adjusted example. The fingerprint of the training code stayed unchanged. Eighteen tests passed.
- The model and uniform 131-trial searches produced different edits. Both passed the nominal test. Their rigid force peaks were at 231.63 and 377.19 ps respectively. Started the crossed thermal comparisons at 229 and 374 ps.

- Replayed the S8–S16 example under 15 conditions and a separate half-step repeat. The adjusted design passed 9, the original passed none and uniform search earned more delivery credit than either. All six nominal decisions held at the finer step. The [comparison](synthesis.md#six-designs-for-one-request) opens each design and jumps to its peak at desktop and phone widths. Added the adjusted proposal to snapshot replay.

## 2026-12-20 · A motor that can slow down

- The rigid, prescribed input reached a motor torque of 64,388 pN nm at the first proposal. Wrote the [fixed-torque protocol](torque.md) before testing it on the rotors. The input and output now both have inertia. Constant torque and freely decaying flywheels agree with analytic solutions in both directions. A second integrator agreed on all 14 trace columns through contact and aborts. Nine tests passed.

## 2026-12-20 · The five-field designer

- Opened the [assembly test](synthesis.md#complete-cycles-on-reserved-requests) with supervised epoch 5 locked. Its 119 passes in 384 conditions came entirely from changing placement. Self-play edited 20 of the 96 assemblies and passed 116 conditions. Neither trained proposal passed on the reversed pair.
- Replayed the assembly adapter through PEFT and the project reader. The five greedy codes and final hidden states matched. Built and verified a private 18-file model snapshot.
- Compared all 6,912 teacher winners on the two machines. All programs and physical values matched. Seven reference utilities and three winner utilities differed by at most 1.11 × 10⁻¹⁶. The portability check now allows up to two binary64 spacings only for those re-evaluated utilities, keeping the originally recorded values. Altering a single bit of the contact clearance still fails validation.

- Rebuilt all eight [constant-torque machines](torque.md#reproduction) from the recorded decisions and matched the original coordinates and bonds. A 450 pN nm input on the adjusted example gave 85.8% of target output speed in the second half. This misses the 90% threshold even though the reaction stayed under 8 nN. Started the paired trials. Twenty torque and changing-load tests passed.

- Added the `motor_response` diagnostic table. Independent checks of the first 114 saved measurements recovered their net work, both kinetic energy changes, output displacement, pass criteria and credit. Verified the fixed-torque and prescribed controls against synthetic cases and checked the paired resampling units. All 25 tests in the focused run passed.

## 2026-12-20 · Transfer to the bushing

- Compared the base model and placement checkpoint on 512 questions from the four 57-atom PBE fragments. The placement adapter gave hydrogen for 123 of 128 masked sites, including 105 carbons. It scored 17/128 on force direction. Its 0.005 Å steps reduced the GFN2-xTB energy at 49 sites.
- Verified the labels and movements independently. Added [recorded prediction replay](contacts.md#replay-the-contact-predictions) to the query command and checked every question for both sites and both preparations. Started the separate local-axis force continuation on the Spark.

## 2026-12-20 · Ranking complete assemblies

- Registered a [follow-up](library.md) using 16 whole assemblies per mesh. Nominations and the selection panel use the training partition only. The primary test compares retraining with the earlier adapter restricted to this same library. The new loads and periods are distinct from all earlier assembly partitions.

- Generated 64 admissible nominations with different edit pairs on each of the three training meshes. Verified legal projections for every nomination in all 72 training screens and on the 128 new window definitions, including the reversal. This checks inputs only. The training simulator now records each candidate's nominal and perturbed motion.

## 2026-12-20 · Relaxing the model-selected mounts

- Completed the six [supplementary bushing tests](motion.md#do-the-models-choices-relax-the-same-way). The first proposal moved from fourth among six peak poses to first under either support arrangement, measured by least reaction. The moving panel and static relaxations answer different questions.

## 2026-12-20 · Whole-program implementation

- Verified the original supervised epoch 5 and all 7,752 cached prefixes across 251 batches. Prepared a joint categorical loss and a league over complete programs. Reordered validation trials by request so the simulator's physical ordering cannot be confused with the shuffled model input.
- Checked training restarts, individual duel returns, manual probability products, exact uniform expectations, corrupted measurements, CPU prediction replay and a round trip through the Hugging Face and PEFT readers. These checks use fixtures and an old training window. The [whole-program follow-up](library.md) still needs training and fresh test measurements.

- Added four tables for [complete programs](../cards/atompile.md#whole-gear-programs). Tested typed menus and blank targets outside supervision, the exact margin reward for both opponents, and rejection of a partial motion panel. The bundle verifies each feature-cache digest against the archived assembly input or the separate library test input.

## 2026-12-20 · Movable output axis

- Added [passive radial travel](radial.md) and compared the native implementation to direct force evaluation, the fixed-shaft integrator, potential differences and energy accounting. The 15,104-site example passed at three trial stiffnesses. The softest increased the maximum reaction from 4.577 to 4.954 nN.
- Fixed the 96-installation comparison before measuring the new conditions. The script checks each locked release against the same initial position and angular speed used in the motor experiment. Recovered the work and support metrics for the first 27 moving cases after Parquet serialization. The 41 focused simulation and data checks passed.

## 2026-12-20 · Checking two releases together

- Fixed the [combined conditions](radial.md#release-both-constraints) during the separate motor and support runs, before measuring any machine with both degrees of freedom released. Reuse every installation. Estimate the risk missed by testing each change separately.

- Verified all 17 columns of the combined trajectory against direct contact calculations and the fixed-axis limit against the motor run. The focused integrator suite passed 36 checks. In an 800 ps test on the adjusted pair, the peak fell by 0.94 nN with the moving axis. It still missed the speed requirement by 1.47 percentage points. Halving the step changed the peak by 0.0002 nN.

- Added a diagnostic table for the simultaneous releases. Verified the energy and speed calculations after Arrow conversion on the first 16 recorded trajectories and checked that all eight designs share each resampled installation. All 55 focused checks passed.

## 2026-12-20 · Reproduction and inference

- Built a clean Git archive. The offline install passed 401 tests and skipped 35 that need external data or simulators. With the two pinned source files restored, the README built 17,274 carbon frames and 91 CAD assemblies. It reproduced both the 15,104- and 15,072-atom exports byte for byte and recovered the nine passes on the adjusted design. Updated the copy of the assembly command on the Spark to match the decoder option and checked the adjusted files there too.
- Added a [single-backbone session](training.md#change-tasks-without-reloading-gpt-oss). On small fixtures, alternating policies produced identical logits to loading each independently. Tests cover failed and interrupted updates, incompatible parents, changed token IDs, nonfinite factors and attempts to use a closed session. The 25 focused checks passed. Full-size task switching still needs all the final adapters.

## 2026-12-20 · A failed numerical control

- One clamped trajectory failed the fixed-rate comparison on case 8. Isolated the [switching gradient order](radial.md#reproducing-the-fixed-axis-trajectory) with two builds. Matching the original grouping recovered eight identical columns across 46,401 frames. Preserved 130 earlier support and 105 joint case files outside the release and restarted both dependent studies. The constant-torque and prescribed baselines remain unchanged.
- Added a regression in the switching region that distinguishes the two orders even on two three-atom fixtures. The previous implementation differed on 207 of 730 torque readings in that fixture. The corrected build matched every one. All 56 focused tests passed.

## 2026-12-20 · Intermittent load and warm bearings

- Verified the [changing-load panel](motion.md#load-results) and its 1,440 table rows. Both standalone searches scored zero on the new stepped profiles. Most failures preceded the first change in load. Fixed beam edits passed 73 of 96.
- Rebuilt the [spin comparison](bearings.md#what-changed-when-the-shaft-could-move) from 99 distinct records. Overlapping workers returned identical bytes on the repeated seed, counted once. Supervision and self-play made the same choice on seven of eight shafts. The one change reduced peak axial drift for all three seeds. This secondary observation motivates a targeted length and register comparison.

- Locked the [sleeve crossover](bearings.md#separating-sleeve-length-and-register) in `c7ce119` before starting any longer trajectories. Rechecked all 99 short measurements with the shared simulator path. Thirty focused tests passed, including the paired interaction estimate, missing seeds and a corrupted follow-up summary.

## 2026-12-20 · Electronic solution check

- Compared [three converged density pairs](contacts.md#do-the-two-solvers-find-the-same-density) at the same nuclei. On both 115-atom H15558 geometries the normalized distance was below 1.6 × 10⁻⁸, starting the alternative potential mixer from intermediate densities. Added checks for the metric under a basis change, particle conservation, individual occupations and the first valid stopping iteration.

## 2026-12-20 · Counting training data

- Counted the coordinates behind the [selected science inputs](data.md#how-much-of-the-collection-reached-the-model). Across supervised and play inputs, 57,681 questions point to 60,077 rows and 59,989 distinct geometries. Found 39 shared geometries between placement and force fitting despite disjoint frame addresses. None of the checks on the available validation or original test partitions found a shared composition or coordinate with fitting.
- Added a per-source CSV, an exact coordinate reuse list and an independent reader for the complete staged dataset. Verified 35 tests with a synthetic seven-frame release and cases for duplicated geometry, repeated rows and incorrect partitions. The complete reader check still awaits the local force test.

## 2026-12-20 · Reproducing numerical tests on Linux

- Two checks in the clean Spark CPU build failed initially. Python’s aggregate score differed by the last bit with all seven joint design programs in identical order. The test now compares against an exhaustive accurate sum, requires the exact program order and allows at most one floating-point spacing in each sum.
- Compared optimizer updates on the interrupted and uninterrupted paths. The first difference occurred on update one, before the interruption. Only the uninterrupted fixture had reloaded the inference representation, which scales the output factor and rounds it. Starting both paths from that file gave bitwise matching parameters at the end of both stages. Strengthened the test to require exact recovery of every parameter, Adam buffer and step. No model or training code changed.
- Reran the archived CPU suite on the DGX Spark with CUDA hidden. It passed 424 tests and skipped 35 with absent inputs. Python 3.12 warned about the start method in the optional paired-grid conversion.

## 2026-12-20 · The 32-tooth transmission

- The [large-rotor study](motion.md#the-large-pair-at-five-speeds) finished 1,600 measurements on the Spark. Revalidated all trial records, rebuilt the graph-checked parts and checked the exported tables with the same Linux binaries. The strict study verifier detected the Mac's different native libraries as intended. Only the hashes of `_contact.so` and `_trajectory.so` differed.
- In the planned comparison at 125 ps per pitch the compact edited pair passed 25 of 32 against two for the wide intact control. At 150 ps the corresponding counts were 32 and 19. On the 19 shared passes the edited pair delivered an additional 13.5 percentage points of supplied work. This second measurement motivates a longer test on new setups.

## 2026-12-20 · Three output rotations

- Froze the [three-cycle comparison](motion.md#can-the-large-pair-keep-turning) in `b17ab5b`. A single native call keeps the load work and all state variables continuous across cycles. It saves one sample every tenth of a pitch time plus the exact peak of each cycle and the final step. Six P6 checks reproduced all ten motion columns exactly, including both directions, smaller steps and starts from rest. All 22 focused checks passed.

- Checked the full-size final training states of placement and assembly [against their inference factors](training.md#check-an-interrupted-training-run). The four runs ended at 1,895, 814, 336 and 96 updates. All 2,904,192 parameters per run matched after applying the saved feature normalization. Six focused tests passed, including deliberate one-bit changes, skipped steps and damaged optimizer buffers.

## 2026-12-20 · Rebuild the large transmission

- Added `nanollm large` and [four nominal simulations](motion.md#turn-the-s16s32-gears). Each finished 240,000 integration steps on the Mac. The compact intact installation exceeded the support limit even though the gear completed a rotation. Checked the full and narrow layouts, peak times, pass flags and delivered work for all four designs. Sixteen command and exchange tests passed.

- One second thermal seed stopped before dynamics because the reader for the initial pose changed between seeds. Restored the exact reader used for all relaxations (SHA-256 prefix `df1556b8`), then resumed the second seed on its own. The large viewer now checks the program against the original CAD independently. Rebuilding the four-design page produced identical bytes. All 17 focused tests passed.

- The whole-design library completed its separate validation panel of 72 installations and 41,006,578 steps. Reassigned those CPU slots to the three-rotation comparison. Checked two full trajectories across machines without opening their outcomes for model selection. A [typed archive](../src/atompile/long_drive.py) now rechecks signed motion, each turn’s work and the planned within-load bootstrap. The 28 focused tests include a complete 384-row failure archive, a changed credit field and an altered trajectory.

## 2026-12-20 · Offline reading and supervision

- Staged a private preview of the completed tables on the Spark. The 4,524 payload files formed 59 configurations and 121 splits. The offline Hugging Face reader checked hashes, schemas and counts and opened each split. Across the science questions used for fitting, validation and final scoring, all three pairs of partitions were disjoint by question, composition, original row and indexed geometry.
- Built an [SFT preview](data.md#train-from-conversation-pairs) with 20,920 machine programs, 2,481,800 aligned science pairs and 16,384 local forces. The three train-only configurations occupied 266 MiB. Checked every conversion and sample reads through Datasets. All 24 focused tests passed. This preview precedes the separate revision experiment.

- Rechecked the 39 GiB preview on the Mac with an external manifest digest. The 121 split reads, the [science account](../reports/science-sources.json) and the placement and assembly training receipts agreed across hosts. A streaming [loss-mask check](data.md#check-the-loss-mask) reproduced the separate prompt and answer encodings under both tokenizers for 150 examples per configuration, 900 in total. Fifteen focused tests passed.

## 2026-12-20 · Free input velocity

- Completed [2,880 torque and speed controls](torque.md#steady-motor-results) for eight existing programs. The edit-frequency correction improved the original mounting from 0 to 33 steady-motor passes in 192. The earlier beam search still passed more often, at 74 of 192. Halving the step changed 17 decisions out of 576 repeats.
- The first package check detected a source filename collision between the speed config and its report. Matched each against the pre-run commit, verified both selected programs and stored the paths separately. Checked the exported Parquet results on both hosts. The 48 focused checks passed.

## 2026-12-20 · Local force selection and transfer

- Completed [four supervised epochs and 262,144 league duels](training.md#did-learning-the-local-axes-help). Selected supervision on validation by 0.0010 in mean alignment. On 2,048 held-out sites the parent, supervised and league policies chose 578, 844 and 875 best directions. A radial regression got 823 and scored higher in mean alignment than either new policy. The paired intervals against the selected model include zero for both the regression and the league.
- On [128 bushing sites](contacts.md#does-a-small-move-lower-the-energy), 83 supervised moves lowered GFN2-xTB energy at 0.005 Å, 49 at 0.025 Å. The parent did better on these fragments. Replayed all 128 recorded moves, checked the parent and source links, compared inference factors with the last resumable states and opened the packaged PEFT adapter. The two readers agreed on the example. All 43 focused tests passed.
- The [revision study](revision.md) started on the Spark after the force reader released the device. No external compute charges.

## 2026-12-20 · Loaded shaft exchange

- Matched the [energies and reversed torque signs](backdrive.md) for a second gear track turned over by a proper rotation. On the same 104 development mounts that gave five long passes with staggered copies, the opposed track gave none at the selected speed and torque. The best ordinary two-track mounting passed three of four motor and direction combinations.
- Locked a follow-up across both inputs, five designs and 32 installations, with 160 additional half-step and stationary-start trials. Twelve checks passed, including translation of both tracks by the same shaft error.

## 2026-12-20 · Pairwise training

- Checked both supervised tokenizers on every example in the three-configuration preview. The 2,519,104 pairs occupied 587,423,889 GPT-OSS tokens and 437,686,767 Inkling tokens. No complete sequence exceeded 983 or 966 tokens respectively. These counts measure potential training inputs, separate from actual exposure.
- Added [preference examples](data.md#train-on-self-play-comparisons) from recorded self-play. Reconstructed all 12,288 assembly duels from 73,728 measurements and removed two ties. The Hugging Face reader opened the training split. Both tokenizers verified every pair of prefixes and answer suffixes. Checked 150 streamed pairs per tokenizer against separate encodings. The 29 focused tests passed.
- Extended the offline replay to include the fifth policy's complete-program menu and the rank selected after one and four screens. All 20 focused checks passed, including a tampered program list.

## 2026-12-20 · Fractional occupations

- The [115-site audit](contacts.md#results-for-all-four-outer-fragments) accepted four central solutions and all eight displacements at fixed nuclei and 300 K electronic occupations. Maximum force versus free-energy discrepancy was 0.0000262 eV/Å. The integer-occupation rejections remain separate. The 3,000 K control and all four outer calculations reproduced their original audit after adding support for the smaller fragments.
- Started the same 300 K calculations on 30 and 57 sites to isolate changing the shell. The [portable reader](../src/atompile/thermal.py) compares electronic states, gradients, entropy and free energies against the original coordinates. All 41 focused tests passed.

## 2026-12-20 · Replaying both shafts

- Added [two-track exports](backdrive.md#measure-each-track). Rebuilt the five nominal S16 installations and all four load and input combinations for the staggered pair. Recovered the resultant force from the signed vectors of the individual tracks at all 40,001 samples of the 800 ps reference run.
- The [viewer](../examples/backdrive/assembly.html) can trace both contributions and identify the CAD source of an atom in either copy. Checked every design, the closest contact, both force views and time controls at widths 327 and 800. All 19 targeted tests passed.

## 2026-12-20 · The matched installations

- Completed and [verified all 480 shaft swaps](backdrive.md#what-survived-a-shaft-swap). The staggered design worked in both drive orders on 10 of 32 installations. None of the controls passed in both orders. With S16 driving, every positive warm-start load failed the clearance rule.
- Reconstructed all 488 initial geometries from the assembly catalog including rotated copies, plus the peak and terminal poses for the eight development runs. Verified the original motion and force hashes on both hosts for all 174,852 samples. The reader checks signed forces even if they cancel. All 28 archive and packaging tests passed.

## 2026-12-20 · Matched shell sizes

- Finished all eight smaller fragments with the same 300 K occupations as the 115-atom calculations. Checked 39 states including the separate hot control. The maximum absolute difference between projected force and free-energy derivative was 0.0000281 eV/Å.
- The [new comparison](contacts.md#hold-the-electronic-conditions-fixed) isolates a 0.42–0.71 eV/Å change with boundary size on damped geometries. Changing the occupation protocol on the small systems accounts for less than 0.0002 eV/Å. Enabled the 13-row diagnostic in the full private build.

## 2026-12-20 · Two-track follow-up protocol

- Locked the [two-track design game](backdrive.md#can-self-play-recover-the-missing-direction) to test whether equal-budget self-play can address the failed S16 clearance condition. The primary outcome requires every combination of shaft and sign to pass on a fresh installation.
- A shorter time-step check on a quadratic well exposed a finite-step damping effect. Added a test for its analytic scale and convergence. Checked the mixed proposal gradient numerically, tested superposition in both orientations, and checked all 144 axial pairs for separation. Ten focused tests passed. The screening model disagreed with one reference trajectory on how the failure occurred, so the finalists require the unabbreviated simulation.

## 2026-12-20 · Shared idler and independent replay

- A clean Spark checkout of `a0f0c0f` with both native builds, CUDA hidden and deprecation warnings treated as errors passed 500 tests and skipped 49. The clean checkout has no private training runs or large source data.
- Completed [all 11,008 shared-idler motions](idler.md#what-survived-a-full-turn). Self-play from the model prior passed 4/96 versus 7/96 from a uniform prior and 9/96 for the frozen model distribution. The 95% sensitivity interval includes zero. The manual example passed 6/24.
- A second host exposed arithmetic differences up to 2.22 × 10⁻¹⁶ in match payoffs. Changed the three aggregate sums to `math.fsum` for identical summaries and added an independent decision replay. Reproduced all moves, opponent epochs and selections on Linux and on macOS with Python 3.11 and 3.12. The stored run records and native game code stayed unchanged.
- Added matched case selection to `nanollm idler` and rebuilt the sole passing four-cycle case. Its peak changed from 7.276 to 7.970 nN across hosts. Started a follow-up on time-step and mounting sensitivity. Checked all eight nominal viewer choices at 327 and 870 px, including force peaks and playback.

## 2026-12-20 · Reusable RL interfaces

- Added [PettingZoo and Gymnasium interfaces](../examples/drive/README.md#gymnasium-and-pettingzoo) for measured placement and whole-program contests. The original standard-library match still runs without installing either framework.
- The first parallel seed check repeated a used placement because it sampled without supplying a mask. Each side's discrete action space now uses its own mask when sampling by default. Both games passed the parallel API, parallel seed and Gymnasium checks. The suite also runs three vector environments, tests observation isolation and verifies illegal actions leave both histories unchanged.
- [Checked all 820,800 placement actions per player](../reports/rl-drive.json) against the original environment in 164,160 five-step matches across all four splits. Both examples in the guide and the preview audit passed. These replays compare behavior, without any policy updates.

## 2026-12-20 · Additional calls to the simulator

- Isolated checkouts of `ff37e27` passed 512 tests each on macOS and Linux, with 50 skips each. Both built the contact and interpolation kernels. Linux used the locked optional RL packages in a separate directory with CUDA disabled.
- Locked the [screening budget protocol](library.md#does-screening-four-proposals-help) during training-set measurement, before any library model fit or reserved prediction. Compare four calls to one for the selected adapter, with the previous adapter, nearby training conditions and an exact uniform expectation as controls.

## 2026-12-20 · H15703 density checks

- Completed the [potential-mixing comparisons](contacts.md#do-the-two-solvers-find-the-same-density) at the two remaining 115-site contacts. Verified the hashes of the starting states. The damped calculation reused iteration 38 and the opened one started from the converged reference. The final matrices differed from the references by 1.61 × 10⁻⁸ and 1.04 × 10⁻⁸ in relative norm. This tests local solver stability. The measured dependence on fragment size remains.

## 2026-12-20 · Editing teeth on installed shafts

- Reconstructed all 102,343 [fixed-mount measurements](synthesis.md#measured-edits-at-fixed-mounts) on the Mac from the exported tables. Screening eight proposals from the assembly adapter on top of the placement adapter gave 98 passes in 288 tests, compared with 70 intact and 91 with eight random proposals. Reassigning the predictions within a mesh gave 97 passes. The main benefit was in the proposal distribution.
- Built `nanollm retrofit` and [two replays](synthesis.md#replay-two-installed-machines). The Mac matched both prompts and selections, plus 16 pass decisions. Checked both comparisons at widths of 327 and 800 pixels, including playback, peak selection, metric readings and the five case rows. Kept the extra time-step repeat out of the four-condition pass count.
- All four [whole-design training tables](library.md#form-a-library-from-training-measurements) passed their independent integrity checks, including 1,152 supervised windows and 768 league windows. Reserved evaluation still awaits the policy lock.

## 2026-12-20 · Combining three policies

- At 05:31 UTC, during revision training, fixed the [integrated design protocol](revision.md#when-to-edit-the-teeth). The eight-call test allocates five trials to placement and feedback. It compares using the final three for model edits, reassigned edits, uniform edits or more mounting trials. No revision test predictions were available. The two previous studies informed the choice of controls.

## 2026-12-20 · Three-rotor sensitivity

- Recomputed the peaks in all eleven [four-turn idler traces](idler.md) on the Mac. The two finer time steps give very similar nominal peaks near 7.276 nN. Three of the eight 0.01 Å shifts at 5 fs crossed the 8 nN threshold. Began both finer steps on every displacement to separate a change in verdict from numerical sensitivity.

## 2026-12-20 · Passive support results

- Checked the [radial panel](radial.md#what-changed-when-the-output-could-slide) on the Mac and Spark. In the 100 N/m condition the adjusted model passed 67/96 versus 1/96 for its original proposal. The same adjustment with a clamp had passed 58/96. Allowing motion helped the uniform search as well. It still led the model-initialized search in that comparison.
- Recomputed the work accounts for 2,976 runs and compared 96 independently repeated fixed controls. At the smaller step, 20 of the 576 decisions for moving supports changed. This experiment still prescribes the driver's angular speed.

## 2026-12-20 · Flexible motion at the two policies’ highest loads

- Completed and rechecked [eight mobile-atom runs](motion.md#measured-peak-contacts) with two seeds per design and window. The mean of the 0.1 ps peak forces was 2.223 nN from model-guided search and 1.790 nN from uniform search. The ordering changed between the selected contacts. All outputs moved in the intended direction. Their angular travel varied from 0.99° to 3.05° against a target of 2.70°.
- Verified the stored frames on the Spark and staged the two new panels for AtomPile. They contribute 576 frames and 560,016 step rows, including the initial states and thermal preparation.

## 2026-12-20 · Tooth frequency adjustment

- The [secondary comparison](synthesis.md#measurements-on-all-96-requests) passed its exact baseline replay on the original host. The adjusted supervised model passed 133/384, up from 119. The primary robust utility interval still included zero. For self-play the same correction raised passes from 116 to 148 and delivery with failures set to zero by 5.33 points.
- Before fitting the library or scoring its 128 requests, fixed the [new contrast](../configs/edit-repeat.json) of adjusted self-play against adjusted supervision on the library's test conditions. Their apparent order on the earlier 96 is a post hoc observation.

## 2026-12-20 · End-to-end design and replay

- Added [one command](revision.md#from-one-drive-brief-to-both-rotors) for the three adapters. It measures fresh contact feedback and saves all six model observations and eight short tests. A synthetic failure case exercised both the session and the CPU replay, including rejection of a changed prompt and a changed recording.
- The two real example briefs produced identical first prompts, IDs and rounded feedback between the fresh simulator and original drive tables. The new portable checker also recovered all 102,343 earlier retrofit measurements from Parquet and regenerated each row. A synthetic 72-request comparison passed selection, export and tamper checks. Model decisions for the new comparison are still pending.

## 2026-12-20 · Fixed-budget assembly search

- Finished the [four-brief comparison](synthesis.md#what-did-the-feedback-buy) and regenerated its decisions from the saved draws and outcomes. Among searches updated from feedback, the learned starting distribution improved the primary utility by 0.1020. It passed 76/156 compared with 80/156 for uniform initialization.
- Keeping the model distribution fixed led this panel on utility, passes and delivery. Its 93 passes included 29/39 in the original unequal order and none in the reverse. Four briefs and three seeds per brief limit this observation.

## 2026-12-20 · Replaying edit probabilities without the model

- Created the [AtomPile edit tables](data.md#reproduce-the-six-choices-on-a-held-out-assembly). Both machines independently selected 576 programs from 192 policy responses and recovered 2,304 physical outcomes from the first panel. The two pairs of Parquet files matched byte for byte. All 768 original controls matched the joint assembly experiment.
- An artificial all-failure panel exercised the full 128-request format, including comparisons with extra candidates outside the program library. Changing a single control spacing by 0.01 Å or one forecast failed the check. The fresh panel awaits the two frozen models' predictions.

## 2026-12-20 · Three turns on the 32-tooth output

- Verified [384 trajectories](motion.md#three-turns-without-a-reset) on the Spark and independently checked the exported archive on the Mac. The two-cut and driver-only designs each passed 64/64 installations over three turns. The wide intact machine lost 13 of its 42 initial successes.
- The gain in delivery for both cuts versus wide intact was 36.30 percentage points with failure at zero. On 29 common successes the gain was 13.52 points. Against driver-only on the same mounts, adding the follower edit increased delivery by 3.23 points across 64 shared passes. These designs came from simulation search on one mesh.

## 2026-12-20 · Training reward under a steady torque

- Fixed the [paired motor study](library.md#will-a-real-motor-constraint-change-which-gears-the-model-picks) before making the first physical measurement. Both training regimens use the same GPT-OSS weights, input cache and nominated programs. The first 1,920 trials passed the checks on the Spark in the separate training environment.
- Checked all four gear orders with the independent work calculation. Verified the first two 16-action boards on the Mac against site masses and inertias from the exported standalone parts. Altered motor torque, inertia and load work each failed validation. The full training trials are running.

## 2026-12-20 · Two-track layouts

- Restored the [matched 48-installation results](backdrive.md#did-double-track-self-play-recover-the-missing-direction) after replaying all eight search runs and checking the 192 interaction fields on the Mac. The original pair passed no four-drive panels. A categorical league found a design passing seven and equal-budget uniform search found one passing 16.
- None of the league’s seven successes were in the original 12-installation step check. Defined a follow-up covering every combination of two step sizes and two initial velocities before collecting the remaining cases.

## 2026-12-20 · Motor and spring acting together

- Both hosts validated [2,112 measured runs](radial.md#a-failure-the-separate-tests-missed). Of the 108 warm starts that passed all three earlier conditions, 25 failed when both degrees of freedom were released together. All 25 failed the late-speed requirement. Nine of 384 step repeats changed decisions.
- The older beam tip cuts passed 89/192, compared with 55/192 for the expanded search. Correcting the tooth frequencies on the supervised example raised joint passes from zero to 30/192. The comparison covers the fixed eight designs and their original installations.

## 2026-12-20 · Paired motor conversations and games

- Added the same 16-entry program menu to both conversational training formats, with separate instructions for prescribed speed and steady torque. The original 120B models share the same text and carry their action menus separately. The SFT builder now verifies the label is the best of all 16 measured rewards on each training request. The preference builder regrades both torque starts and checks the recorded signed margin.
- Exercised all three preference configurations and both new SFT configurations on generated fixtures. Checked two actual powered boards and 64 responses against the portable record format on the Mac. Cross-platform tests for 41 motor, paired edit and RL cases passed in the Spark CPU environment. The real league outcomes still require training.

## 2026-12-20 · Displaced idler under smaller steps

- Tested every one of the eight 0.01 Å displacements at 2.5 fs and 2 fs. Read all saved motions back through the independent checks. Only two shifts passed at all three tested steps. The two finer steps disagreed on three verdicts. [Results and procedure](idler.md#repeat-a-particular-installation) include a failure on clearance despite staying under the support limit.

## 2026-12-20 · Reconstructing an assembly from a dataset row

- Added [an atom and contact reader](data.md#from-a-program-to-its-atoms-and-contacts). The proposal path builds an unseated graph from the menu. The diagnostic path preserves starting errors, equilibrium phase and failed placements. Both work from the dataset files alone.
- On the preview, checked every original rotor variant and all 115,872 original mounting records on both computers. Compared 497,486 interaction edges across 46 sampled starts with the native total energy, reaction, torques and closest pair. The largest absolute torque difference was 1.11 × 10⁻¹⁰ eV.
- Recomputed 619,310 steps in 20 distinct test strata on both hosts. All verdicts matched. The original host reproduced every metric within tolerance. Three Mac trajectories had numerical differences. The largest absolute change in delivery was 0.005795 on a cold reverse start. Also replayed 32 warm starts and 32 starts from rest from the first two powered training blocks on the Mac. All matched within tolerance.

## 2026-12-20 · One program under both drive conditions

- Extended [the adapter release checks](training.md#v1-adapter-snapshots) to the paired motor study. For each program policy the PEFT comparison now checks the 16 complete designs as well as five fields. The session can load either policy from the common assembly parent.
- Added [constant-torque evaluation to compose](library.md#measure-the-same-proposal-under-both-drives) and tested it on the adjusted five-field proposal with the same initial pose, including an independent run from the exported coordinates. All 31 publication, session, replay and motor deployment tests passed on each CPU host. The six-policy GPU and recorded examples still await the selection runs.

## 2026-12-20 · Extending the 32-tooth trial to free angular speeds

- Froze the [constant-torque comparison](motion.md#can-the-32-tooth-output-maintain-its-speed-without-an-imposed-input) before taking powered measurements on this pair. Test all four arms and 64 earlier installations, plus the same 16 half-step and cold checks per arm. The 96-pitch window fixes the intended run time. Actual shaft travel is an outcome.

## 2026-12-20 · Matched measurements on the large pair

- Implemented the 14.4 ns torque-driven check with the existing two-rotor motor and translating support. Added a typed table and an independent verifier for the paired geometry, reactions, angular travel, dissipated heat, work and mechanical verdicts. Recomputed the moments directly from the released atom graphs. All 34 tests passed on each host.
- At the first installation the updated code measured 2.784 output turns for both cuts, 2.747 for driver-only and less than one quarter turn for each intact design. Both intact designs missed the speed target. These four examples are part of the planned 384 trials.

## 2026-12-20 · Reconstructing the 32-tooth follower

- Added [frame selection by actual integration step](data.md#follow-an-individual-atom-on-the-large-gears) to the snapshot reader. Verified 7,722 saved starts, endpoints, extremes and intermediate poses for four large machines under both drives using the direct contact evaluator. The largest discrepancy in recorded torque was below 2 × 10⁻¹¹ eV.
- Independently integrated the first 32-pitch run and the first 73,560-atom drive under each constraint on the Mac. The prescribed results matched within tolerance. The constant-torque verdict agreed. Final guide travel differed by about 10⁻⁸ Å and the two kinetic energy changes by at most 6.14 × 10⁻⁸ eV.

## 2026-12-20 · Four ways to start each shaft swap

- Completed [all 2,304 trajectories](backdrive.md#sensitivity-to-starting-velocity-and-step-size) at two integration steps and two starting conditions. Across all four directions, the original design passed at all settings on 0 of 48 installations, self-play on 4 and uniform search on 10. Replayed the portable measurements on both hosts. This is a sensitivity check on the same 48 installations.

## 2026-12-20 · Two drives on the same clock

- Added [`atompile turns`](data.md#compare-the-two-drive-conditions) for side-by-side inspection of matched calculations. Checked 41 tests on both hosts, then checked the two shaft directions, graphs, time controls, zoom and hydrogen labels on the first installation. Verified the 300 px and 534 px panels using the offline canvas renderer.

## 2026-12-20 · Freeze the 4:1 extrapolation test

- Registered the [new pairing](four-to-one.md) of an S8 driver with the S32 output. No S8–S32 performance measurements preceded the protocol. The terms use the existing cut catalogs and earlier S16–S32 operating range. The first three policy choices per installation will be fixed before the 4,096 full trials and 1,024 smaller-step repetitions.

## 2026-12-20 · Observe the unmodified S8–S32 combination

- Measured one intact two-pitch reference for each of the 64 requests in the new [4:1 test](four-to-one.md). Thirty-three met the collision cutoff and 31 finished the observation period. This is the input to all three models. The full motor tests remain unmeasured.
- The Mac and Spark recovered identical observations, program catalogs and source receipts, SHA-256 `42a9020dfa1962cd5d8a2fefbf0a432f3071aea43b7b113ba9d5700577f5b781` over the canonical JSON. Checked 19 tests on each machine, including independent torque balance on an ideal fixture.

## 2026-12-20 · Reconstruct the 4:1 test without CAD

- Added the [test-only game and geometry reader](four-to-one.md#test-a-new-policy). Recovered 67,172 atoms and 112,845 bonds for both full edits from the eight-part table. Checked the table joins, resampling, work identity and all 5,120 measurement slots using synthetic fixtures in temporary folders. No new integration or policy prediction was used in these tests. All 87 targeted tests passed on the Mac and Spark.

## 2026-12-20 · Check messages independently of prompt identifiers

- Verified 2,519,104 distinct visible prompts across the initial three supervised configurations. Found 12,286 distinct strict comparisons on 768 assembly requests and no exact message overlap with supervision. This preview predates the two whole-program leagues and revision examples.
- Added [weights for repeated duels](data.md#repeated-encounters-and-different-winners) and an audit that distinguishes a repeated encounter, conflicting choices under repeated stresses and different preferences after changing the motor experiment. Checked 24 tests including two different labels for the same installation under different operating constraints.

## 2026-12-20 · A specialist for the larger motor

- Verified all 256 primary warm measurements in the large motor experiment. The uncut designs passed zero of 64 each, the driver cut 31 and the two-cut program 49. All 15 misses of the last design failed the late-speed constraint. The half-step and cold repetitions are separate.
- Registered a [specialist model](../configs/commission.json) for this known pair. Give the selected 120B placement adapter a short powered trial and let it change spacing, axial position and the 32-tooth surface. Train and play on new installations, then test under fresh errors for three nominal turns. Neither the six earlier model selections nor the [4:1 test](four-to-one.md) can use these updates. The specialist addresses a known design. It cannot measure transfer to unseen pairs.

## 2026-12-20 · Check the steady motor and large-drive training inputs

- Verified the paired motor data for 6,912 supervised requests, 768 self-play requests and 72 validation requests. These reuse the whole-program menus and prompt states, with fresh outcomes for steady input torque.
- Began [commissioning](commission.md) with a fixed plan and 320 new installations. The first training reading returned a work score of 0.910012688773 on the Mac and Spark. Ten of 18 adjustments passed one nominal revolution for this first case. All 19 original measurements were recovered by hash from Parquet.
- Verified the policy-gradient estimator on an exactly enumerable game and the full selection sequence with artificial scores. Ran 34 targeted model and mechanics tests and a separate 33-test release suite on both machines. Rehearsed the full commissioning package with 19 real records and unseated fixtures elsewhere in a temporary folder. Model selection and the longer test still require actual measurements.

## 2026-12-20 · Complete the powered large pair and the longer bearing crossover

- [Large motor](motion.md#when-the-motor-must-supply-the-torque). Reconstructed all 384 trials from the archived motion, verified the work accounts against the speed-controlled parent and checked the tables independently on the Mac and Spark. Of 64 warm setups, both edits passed 49, versus 31 with the driver alone and zero for either intact control. All 64 paired half-step verdicts agreed. From rest the compact two-cut drive passed 11 of 16.
- [Bearing crossover](bearings.md#what-kept-the-shaft-centered). Verified 32 LAMMPS runs, four sleeves by eight fresh seeds. On A8x17, the mean peak displacement fell from 3.334 Å for the supervised choice to 0.344 Å for self-play. Extending the sleeve at zero offset alone gave 0.317 Å. Selected the first registered seed for a replay with atomic dumps, independent of the means.
- Added a commissioning command and adapter receipts. The new code passed switching, snapshot and replay tests with miniature weights. A manual CPU test on a teaching case exported 73,560 atoms and 122,783 bonds. GPU selection and the fresh three-turn test are pending.

## 2026-12-20 · Check the atom records and portable reader

- Reproduced every thermodynamic reading and final position for [four bearing runs](bearings.md#watch-the-shaft-move). From the dumps, verified 1,625,576 site records, with velocities and forces, in 2,564 frames on both systems. Checked the controls and rendered six sleeve comparisons using the first registered seed.
- The existing checkout passed 709 tests with all local inputs. Isolated source archives ran 642 tests on each machine with 67 missing optional fixtures, including LAMMPS, parts and trained predictions.
- Built the [standalone reader](data.md#install-just-the-reader) and checked its source selection outside the repository on macOS and Linux. Both reconstructed the same manifests for the 20,920 machine conversations and 12,286 assembly comparisons in a development snapshot. The fresh Mac installation also recovered 17,274 carbon structures and all 38,528 machine prompts. These checks used no Torch. Added two tests for bundled sources, cards and explicit overrides.

## 2026-12-20 · Register the moving-system check

- In the retained MD22 source objects, row zero is frame 1,114 for the buckyball catcher and 1,987 for the nanotube. The normalized collection retained source row and configuration but no numerical frame label. Specified the [order, work and force test](training.md#transfer-to-two-moving-carbon-systems) before scoring transitions or predicting on these sites. All model checkpoints in that comparison were already fixed.

## 2026-12-20 · Make the force data usable independently

- From a development snapshot, built [AtomPile Carbon](data.md#train-on-carbon-sites-and-forces) in 3.10 GB. A second pass inspected atomic numbers on all 29,805,485 force-bearing records and checked every output field for the 2,073,047 retained structures. All 109,862,867 site forces matched the aligned reader.
- Found a macOS Arrow shutdown hang after a check stopped at one row. Reading the first Parquet shard to completion solved it in eight repeated runs across the Torch and reader-only installations. The latter also reopened all 121 splits of the earlier preview. Checked 78 targeted tests on the Mac and 39 on the Spark. Independently opened all 137 splits in the later Linux preview.

## 2026-12-20 · Recover both trajectories in time order

- The [work calculation](training.md#check-the-recorded-work) agreed on the energy change sign for 8,830 of 8,830 adjacent changes at least 0.05 eV in magnitude. The mean absolute errors for the catcher and nanotube were 0.00289 and 0.00578 eV, versus 3.831 and 1.790 eV for file order. This uses the two reference forces. No policy participated.
- Both systems independently created the same 1,024 prompts with SHA-256 `6c7cad9b6f2d35c91db6ee0da0b59ad590874b2466956966551c2fe119846f0a`. No exact prompt match was found in the training inputs of the radial control. Verified the example join over all 5,032 tube records, 46 tests on each machine and a rehearsal of the two tables with artificial model responses in an isolated temporary directory. The two GPU predictions remain pending.

## 2026-12-20 · Run a measured contest outside the checkout

- Added the 168-request preview, its digest, five recorded opponents and the upstream notice to the wheel. The [installation example](../examples/drive/README.md#gymnasium-and-pettingzoo) works in an empty directory. A local file named like the preview cannot override the installed game.
- A separate environment on the Mac and the same extracted wheel on Linux passed both API checks on all four splits without Torch. Repeated the [complete placement audit](../reports/rl-drive.json) against all 820,800 actions per player. The split counts, matches and longest observations were unchanged.
- Repeated the README walkthrough from a clean archive. Rebuilt 91 part assemblies and reproduced both sets of XYZ and MOL files byte for byte.

## 2026-12-20 · Verify one copied folder

- [The reader](data.md#verify-a-single-copy) verified the 41,581,515,817-byte development parent on the Mac, three smaller datasets and the first three adapter exports. The later Spark development parent passed with 42,715,547,898 bytes in 4,625 files, counting the README and manifest.
- The direct game tests found a missing receipt in the Spark development checkout. Added that asset to the checkout and repeated all 20 integrity and interface tests on both systems. The synthetic 12-folder check rejected an edition tied to a different parent.

## 2026-12-20 · Measure commissioning choices before training

- The Spark finished all 320 initial readings and 4,608 calibration trials in 111 minutes 46 seconds. A second pass verified [the inputs](commission.md#before-model-fitting) and reproduced the fixed choice `111`. Twelve supervised installations gave all 18 choices equal utility and carry no preferred answer. The 64 long-test installations have only the short reading at this stage.

## 2026-12-20 · Seal the revision policy

- The [fourth self-play epoch](revision.md#which-model-advanced) gave mean validation utility −0.2463, up from −0.2537 for the fourth supervised epoch. The [lock](../reports/revision-fit/locked.json) has SHA-256 `52af64c93914d77e039e5721f585911c83d12893911b8d3c714eae54229abf27`. Verified both training records against it. These one-step results predate the comparison on 576 fresh requests.
- The Spark ran 1,172 optimizer updates across both stages. Peak GPU allocation was 65.38 GB. Cloud cost remained $0.

## 2026-12-20 · Compare five proposals on new requests

- The [selected reviser](revision.md#five-calls-on-new-requests) and the original top five each returned 103 robust placements. The reviser increased mean utility by 0.0101. The comparison with its own hidden-feedback control was inconclusive. The largest utility gain came from S16–S32, where the grid had no fully robust move.
- Recovered all 576 decisions in 24 cells from the saved actions on the Mac, including 4,096 paired bootstrap draws. The [report](../reports/revision.json) refers to the same pre-test lock. The selected 72-request subset and full-cycle plan matched the Spark under SHA-256 `2cefec45726db3e954af9e578914a75b25925ac903620b47c1833e2479d351e8`.

## 2026-12-20 · Replay the measured corrections

- The [five calls](revision.md#replay-the-measured-s8s16-example) for the 810 pN nm brief chose `441`. It passed the nominal case and 15 of 36 conditions in all. Matched the controller key order when writing saved and live results. The full JSON files and 15,824-site XYZ were byte-identical in both CPU replays and the original 120B run. Thirteen regression tests passed on each host.

## 2026-12-20 · Package the fourth adapter

- Compared the feedback model to [PEFT 0.22.0](../reports/reader-revision.json) on the Spark and matched the predicted action. The [standalone replay](revision.md#check-the-adapter-from-a-portable-copy) using the development Machines edition passed on the Mac. Verified all 19 snapshot files totaling 62,960,844 bytes, including the manifest.

## 2026-12-20 · Reproduce the first four studies with just the reader and C kernels

- With a development index, [replayed eight cases](training.md#replay-without-torch-or-the-full-dataset) using the portable Machines dataset in a fresh environment without Torch or Transformers. Compared against the original model audit path. All 29 files from the cases were byte-identical. The summary separately records the input index digest.
- Added checks for swapped adapters, changed parentage and loading the CPU modules without the training dependencies. The Mac passed 48 relevant regression tests.

## 2026-12-20 · Test the revised mounts over complete cycles

- The [72 reserved drives](revision.md#what-survived-complete-rotations) gave 71 passes for the chosen reviser, 79 for the original ranking and 82 for the smaller editor across 288 trial conditions. Admissible delivery fell 1.44 percentage points relative to the original ranking. Six of 13 robust short selections survived all four longer cases.
- Recomputed all 322 mount records on the Mac from the measurements. Python 3.11 gave 26 last-bit differences, all in unconditional delivery averages. Python 3.12 reproduced the Spark report exactly. Rechecked the archive in Python 3.11 including every prefix, all 4,608 recorded decisions and 1,386 motion results. No archived measurement or scoring rule changed.

## 2026-12-20 · Register a follow-up on the selection rule

- The short-screen ranking reversed over full turns. Before measuring any further full turns, set aside 192 other [requests for a nominal check](revision.md#does-one-nominal-turn-help-choose-among-five). This uses the same model weights and saved proposals. The primary outcome uses only stresses hidden during selection. Costs are local CPU time.

## 2026-12-20 · Ship a small example that simulates the gears

- Bundled the original two [MMP gear files](../examples/drive/README.md#try-your-own-tooth-cuts) with the fixed operating point, model prediction and MIT notice. They compress to 241,130 bytes. Both parsed records matched the original 91-assembly table.
- The Mac ran the installed wheel without Torch or a checkout in its working directory. Linux used the same wheel on the Spark. Both reproduced the XYZ and MOL files for the adjusted design byte for byte. In the Mac nominal trial, peak reaction fell from 24.51 to 4.58 nN at the 8 nN limit. The unadjusted pair would deliver more work if we ignored the support limit.
- The Linux demo passed 0, 9 and 8 of the 15 stress tests for the original, adjusted and manual `001 102 204 303 404` programs, respectively. On the Mac the player switched between all three designs at two widths. Nineteen relevant tests passed.

## 2026-12-20 · Count the work behind the adapters

- Added separate totals for [supervised and league training](training.md#match-model-snapshots-to-atompile), with checks on the epoch history of the commissioning model. Across the four snapshots already packaged, the run receipts record 103,254,064 supervised token exposures and 44,412,569 self-play tokens, 5,136 updates and 2,137,600 duels. The initial comparison is separate. These totals precede the whole-program and commissioning snapshots.
- Ran the new `uv run --isolated` example in a fresh archive with uv and the model libraries in offline mode. It matched both adjusted geometry files and left the checkout without a Python environment.

## 2026-12-20 · Combine the three learned decisions

- On the 72 revision requests, [trying three proposed edits](revision.md#what-three-extra-calls-bought) increased mean admissible delivery over uniform editing by 2.10 percentage points with a paired range of +0.53 to +3.78. The reassignment control scored 0.94 points higher than the matched model. No S16–S32 proposal passed.
- The [report](../reports/integrated.json) covers 31,295 tests and 188,211,908 integration steps. Verified the short-trial choices and full-cycle outcomes on both hosts. The Spark also exported and rechecked the trial table for AtomPile.

## 2026-12-20 · Freeze the whole-program ranking

- The [seventh self-play epoch](library.md#which-model-advanced) improved six-pitch validation utility to 0.1254 from the supervised 0.0587. It passed all four validation cases for 32 requests, up from 29 of 72. The [selection record](../reports/library-fit/locked.json) has SHA-256 `020319543d8e9b72dc2fe0a8fcb12124f375edfa6077a7faba0bf833a59774c8`.
- Matched both training receipts and checked all 251 input comparisons. Maximum absolute discrepancy was zero. The whole-program fit ran locally on the Spark at $0 cloud cost.

## 2026-12-20 · Audit the 128 complete programs before simulation

- Verified all five batches against the reference cache. On the Mac, independently mapped the menu to each mounting window and summed the five raw log probabilities over each legal program. Matched the [sealed forecast](../reports/library-fit/forecast.json), both unconstrained controls and the hashes of all four adapter files. The 128 windows have 2,300 distinct window and action combinations across the library and controls.
- Checked [assignment frequencies](library.md#which-programs-did-the-model-actually-use) before measuring the outcomes. Self-play makes the same choice as the single engineering rule for each mesh on 90 requests. The reversal contributes 32 of those matches.

## 2026-12-20 · Check every demo verdict on two platforms

- Repeated [45 cases at 10, 5 and 2.5 fs](synthesis.md#do-the-demo-verdicts-survive-a-smaller-time-step) on the Mac and Spark. Reproduced the original challenge panels on their respective hosts and rechecked the records independently. All 270 decisions matched their corresponding 10 fs verdicts. The largest cross-platform discrepancy in peak force occurred at the finest time step, 11.32 nN for an already failing uncut case.
- The full rerun recorded 20,666,328 integration steps on the Mac and 20,666,329 on the Spark. A collision in the original `joint_cold` trial stopped one step later on Linux.

## 2026-12-20 · Select the steady-torque policy

- Matched all 251 training input comparisons with zero maximum absolute difference. Fitted 2,904,192 parameters on the Spark in 224 supervised and 104 self-play updates at $0 cloud cost. Verified the two training receipts against the [selection lock](../reports/motor-fit/locked.json), SHA-256 `9251ba0d880423c7b2cc28ffc0213d0b7e21d3f484ea2e4ad405c7a2eed51c05`.
- [Validation](library.md#which-steady-torque-policy-advanced) advanced self-play epoch five. It passed all four conditions on 30 of 72 requests compared with 28 after supervised learning. Five of the successes came from S8–S16. Complete cycles and fresh requests remain separate tests.

## 2026-12-20 · Audit the sealed motor proposals

- Locked all 128 decisions before running the powered test. Independently reconstructed the two trained checkpoints' actions on the Mac from the field log probabilities and the original 16 programs per request. Verified five input batches, the speed-controlled selections and all adapter hashes. The decisions have SHA-256 `0c68b72fcc61b0979bcaaed5a073186f139c01559f73112856754af9f66f3ac3`.
- The motor and prescribed-speed models [selected different tooth edits and mounts](library.md#did-steady-torque-change-the-proposals) on 68 of the 96 familiar windows and eight of the 32 reversed windows.

## 2026-12-20 · Seal the three 4:1 predictions

- Ran all three adapters with one GPT-OSS backbone on the Spark, verified their joint record there and recovered all 192 actions on the Mac before starting the one-turn simulations. Matched each adapter manifest and its actual weight file. The [forecast file](../reports/four-to-one-forecast.json) has SHA-256 `35fe9910d1a5a76abaf5fd3a61b3242ac3b656e6c0bab7e06804c1c9c3cedd28`. Its canonical content hash is `37f0f246a654a4ab54eaa9725d4ea1c86aad08fb9e0c5737b60f272938e2cb0c`.
- The [64 distinct prompts](four-to-one.md#what-the-models-chose-before-the-test) changed scores, yet the assembly policy always chose index 0 and both library policies always chose index 9. The permutation control therefore ties the motor model by construction.

## 2026-12-20 · Repeat the edit-frequency correction on 128 fresh requests

- Measured 2,828 distinct cycles in 105,359,006 steps on the Spark. Verified the saved prediction and 32 measurement file hashes on the Mac. Recomputed pass counts, admissible delivery and shared-success delivery from work and changes in stored energy. Each arm kept its original mounting for all 128 requests.
- [The adjustment](synthesis.md#does-the-corrected-self-play-model-generalize) improved self-play from 156 to 197 passes in 512 trials. Among the 138 common passes, delivery rose from 77.80% to 82.44%. The [primary comparison](../reports/edit-repeat.json) with adjusted supervision gave +2.29 percentage points across all trials [−0.66, +5.27]. The reversal still had zero self-play passes.
- Verified the duplicate measurements against the independent whole-program evaluation. All 1,024 original and adjusted supervised control trajectories matched exactly, including failures.

## 2026-12-20 · Measure every library entry over complete gear cycles

- Verified and exported [9,200 motions](library.md#full-cycles-on-96-familiar-and-32-reversed-requests) across 128 requests on the Spark. Compared the chosen adapter against its restricted parent, unrestricted controls, supervision, random choices and fixed designs. Mean robust utility on familiar pairs improved by 0.3124 [0.2319, 0.3951] over the restricted parent. Self-play beat supervision by 19 passes in 384 tests. Eight-neighbor regression beat self-play by 37 passes.
- Verified [the short screens](library.md#what-the-extra-tests-bought) before analyzing the budget contrast. Four proposals raised self-play passes from 217 to 239. Its utility interval for that change included zero. The lookup started at 254 and slipped to 239.
- Reconstructed the [neighbor score](../reports/library-neighbors.json) from the exported tables on the Mac and verified all 448 recorded edit distributions and 5,376 program outcomes on both hosts. Tested [both RL interfaces](../reports/rl-library.json) across all 7,880 library requests at 16 joint moves per request.

## 2026-12-20 · Select the large motor adapter

- Trained the seventh adapter on the Spark. All 20 cached input comparisons matched and the [selection](commission.md#what-changed-during-training) favored supervision at epoch five, 0.6724 against 0.6636 for the original setting. All eight self-play epochs returned the same code for all 32 validation windows.
- Locked 64 test predictions under SHA-256 `93fe822f95f5903bdd9115d5a5edc9057633a6c0d7cad6d89eb9b0eb7df9c8a2`. Matched the model manifest, training history, choices and duel file digests on the Mac. An independent PEFT load chose `021` on the reference prompt.

## 2026-12-20 · Make the lookup usable on new briefs

- Exported the [eight-neighbor control](library.md#build-a-gear-pair-from-nearby-training-examples) from the training split and menu alone. Rebuilt the same model on Linux with uncompressed SHA-256 `ddc275d8fee7a8dcf7a9703e4e8fa7e7c107a61d0da4805f6cdf55676cd2a760`. Its first choices match the original regression on all 128 benchmark requests.
- Used a single wheel in private working directories on macOS and Linux. The two hosts emitted byte-identical XYZ and MOL files for the 15,544-atom first choice and the 15,344-atom winner under steady-torque screening. Checked the standalone snapshots and [combined viewer](../examples/library/lookup.html) at 327 and 800 pixels with contact display, peak selection, seeking and playback.
- Fixed the notice path after an out-of-checkout test caught a missing license in the private simulator build. Repeated the two CPU examples in the wheel on both hosts and ran 34 focused Mac tests.

## 2026-12-20 · Check local force predictions on two reserved carbon trajectories

- Ran the placement and selected force adapters on the 1,024 preselected site questions. Scored on the Mac, verified the same predictions and 11,134 sequence entries on Linux and independently reconstructed all six direction scores per site from the saved local axes and original force vectors.
- [Force training improved alignment](training.md#did-the-force-adapter-transfer) from 0.0109 to 0.2455. The radial control reached 0.6119. It chose an axis with a positive projection on 916 of 1,024 sites against the force adapter's 680. These are single-site projections on correlated frames of two systems.

## 2026-12-20 · Lock the nominal-turn choices

- Measured 2,597 distinct request and placement combinations and 323 half-step repeats in 274,014,420 integration steps. Locked 1,152 decisions at SHA-256 `748b47d1096d212671b10a23dca67b4d4a0408a0eaaa12fa3a5fdfa092e1c2a4` before starting any hidden challenges. An independent reconstruction matched all decisions and the concatenated measurement hashes.
- The [nominal screen](revision.md#how-often-did-a-nominal-run-change-the-decision) changed the self-play recommendation on 17 of 192 requests. One of 323 numerical checks changed a verdict. Isolated [request 96, code 002](../reports/clearance/registration.json) for a separate six-step-size comparison without changing the benchmark.
- Rechecked clean source archives on macOS and Linux. Both passed 699 tests with the same 67 asset-dependent skips. A separate Mac rebuild of the first 17,274 carbon frames and 91 CAD assemblies reproduced the two example designs' XYZ and MOL exports byte for byte.

## 2026-12-20 · Replay the selected library adapter

- Exported and verified a [library adapter](library.md#check-the-selected-program-on-the-example) with 20 files and 63,029,801 bytes at manifest SHA-256 `dd8c57786e57895d091742d6f1f5dc3bc8ca2e9c3e2bd5b776fdc8ae175dc823`. Native and PEFT readers agreed on the complete program. PEFT tied two choices apiece for separation and register.
- Rebuilt the 14,816-atom choice from the recording and compared both XYZ and MOL to the live Spark output. The top choice passed one of 15 stresses on the Mac and screening four found a different proposal passing two. Both exceeded the nominal force limit. Clarified that `challenge` uses 15 conditions and a separate numerical sensitivity repeat.

## 2026-12-20 · Repeat the one clearance reversal on both hosts

- Replayed the locked H16–S16 request at six step sizes each on macOS and Linux and checked all 12 saved trajectories' summary measurements. The [minimum separation failed to converge](revision.md#did-the-clearance-reversal-converge). The two builds disagreed at 0.625 fs and both stopped for collision near 269.6 ps at 0.15625 fs.
- Retained the original benchmark choices and kept these measurements outside training and checkpoint selection.

## 2026-12-20 · Replay the motor design under both drives

- Verified the [torque model's probabilities](../reports/reader-motor.json) with an independent PEFT load on the Spark. Reproduced its 14,816-atom first choice on the Mac with identical XYZ and MOL. The choice missed the lower speed limit. Simulating four proposals selected a different program that earned 91.07% of target work. Under the separate prescribed-speed challenge the two passed 1 and 11 of 15 trials.
- Added [synchronized replay](library.md#watch-both-motors-on-the-same-clock) of the measured torque and speed-controlled trajectories. Reconstructed the motor verdicts from the complete traces. Tested one and two designs, the large reference pair, common timing, chart selections, program and drive switches, narrow and wide canvases and the new hydrogens. All 25 targeted Python tests passed.

## 2026-12-20 · Verify the whole collection with the installed reader

- Added `atompile verify DIRECTORY --all --index INDEX` to check a complete transfer with one command. It verifies each file against the manifest selected by the index, checks that the four smaller datasets came from the same parent and compares logical totals. One-folder verification still works on a renamed copy.
- Tested the twelve-folder check on small fixtures, including moved directories, repeated entries, a linked directory and a changed byte count. All 11 integrity tests passed. The full transfer depends on the remaining simulation tables.

## 2026-12-20 · Run the three adapters from one drive brief

- Ran an H16–S16 [feedback episode](revision.md#when-the-short-test-misses-an-impact) on the Spark, saved all six calls and reintegrated it on the Mac. The two builds agreed on every pass and termination across the sensor reading, 288 short stresses, four complete trials and the nominal refinement. The coordinates and bonds matched exactly. The changed mount passed three long conditions, including the one that defeated the fixed-mount tooth edit. It overloaded at nominal speed after passing its two-pitch check.
- Compared both strategies in the same player. Corrected the displayed parent part names for the two hexagonal-gear installations and labeled the retained, intact program separately from the three proposed edits. Verified the previous four traces and their entire measurement records were unchanged. All 30 targeted tests passed.
- Checked the additional [self-play reader](../reports/reader-assembly-rl.json) and put its forecast step before the library test in the reproduction guide. The separate adapter leaves the original supervised choice in place.
- Clean archives at `c653df5` passed 702 tests with 67 skips on each of macOS and Linux. The offline wheel reproduced both the one- and two-design motor players byte for byte. A fresh Mac build of the overview commands also reproduced both assembly examples' positions and bonds.

## 2026-12-20 · Verify all seven adapters on one backbone

- The [shared session](training.md#change-tasks-without-reloading-gpt-oss) ran for 512.2 s, including 377.8 s of initial loading. All 15 comparisons against independent native loads had zero probability error. Every repeated policy produced identical logits, including the final placement check after exercising the designers. Rechecked the seven adapter and reader hashes and the three pairs of exported coordinates and bonds. All 12 session tests passed.
- The [commissioning example](commission.md#repeat-a-model-adjustment-without-the-gpu) chose `021`. The model and unchanged installation both passed in the Mac replay. They respectively supplied 114.81 eV and 111.60 eV to the load over 14.4 ns. This is the first test window, counted within the existing panel.
- Finished the last Spark GPU job at 14:18 UTC. Restored the original vLLM service and confirmed a successful health response. The remaining calculations use CPUs. Paid compute to date totals $0.

## 2026-12-20 · Freeze a secondary engineering control under steady torque

- Before reading motor test outcomes, rebuilt the eight-neighbor choice using 1,152 motor supervision windows with six operating objectives and limits per window. Kept the same distances, neighbors, menus and tie rules. Reproduced the original 128 prescribed-speed choices exactly. The motor labels changed 100 of them.
- Sealed [the additional decisions](../reports/motor-fit/neighbors.json) at SHA-256 `f450187503915b984a09dbeca27288464c253e5feae4dfcb3fde5d4c80be4208`. This secondary analysis was added during test integration and leaves the registered primary comparison unchanged. Seven lookup tests passed.

## 2026-12-20 · Inspect a partial copy of AtomPile

- Added `atompile inspect` and a [Python reader](data.md#read-a-few-rows-before-copying-everything) for the data tables. Planning a copy uses just the manifest. Reading rows checks each selected file against it.
- A range test caught an offset error at the last short row group of a shard. After the fix all 75 combinations of starting row and length matched, including ranges extending past the end of a split. The 30 reader and integrity tests passed on both hosts. Seven real questions across two files matched a full read of both files with the same three columns.
- Read one record from each of the 121 splits in the earlier Mac preview and 137 splits in the later Linux preview. The latter covered 72 configurations. The Mac suite with local assets before this addition passed 771 tests.

## 2026-12-20 · Verify the handoff to self-play

- Rebuilt inference factors from all six resumable policies' optimizer states on both hosts. Each supervised selection matched both the league recipe and its starting weights. The [audit](../reports/restarts.json) covered 4,120 supervised updates and 1,672 league updates.
- The placement scale differed in one final double-precision bit between the original reports on Python 3.11 and 3.12. All model tensors already matched exactly. The checker now sums the squared norms with `math.fsum` and records the float32 multiplier applied to the factor. Both hosts produced identical reports. No training state or deployment weights changed.
- Five checkpoint tests passed on each host. They include separate cases where the starting tensors disagree with the recipe and where both mistakenly use the final supervised epoch. The [separate commissioning run](commission.md#reproduce-the-study) preserves epoch weights and has no Adam restart.

## 2026-12-20 · Transfer site labels to ASE

- Added an optional [Atomic Simulation Environment reader](data.md#use-atompile-with-ase). It works with aligned Arrow batches and preserves single-point energies and forces. The optional dependency left the existing 85 dependency records unchanged.
- Tested an installed wheel without Torch or Datasets. Read five examples, saved and reloaded an ASE trajectory and verified the procedure for reading seven aligned training prompts from two files. The optional test environment passed 36 checks covering the reader, carbon selection and ASE.
- The [trajectory check](../scripts/check_ase.py) read the carbon development copy and round-tripped 76 representatives from all 34 sources. They covered 4,364 sites, 75 energies, 52 periodic cells, three corrected ANI-2x examples and a flagged torque residual. ASE 3.30.0 preserved all tested coordinates, site forces and present energies and left one missing energy absent.

## 2026-12-20 · Finish the steady-torque comparison

- Verified [76,288 measurements](../reports/motor-policy.json) spanning 1,236,871,600 integration steps, including 8,192 complete-cycle tests and 2,048 smaller-step repeats. The original Linux and independent Mac readers recovered the same motor tables and paired conclusions. The [arena check](../reports/rl-powered.json) exercised both players on all 16 choices across 7,880 requests and 126,080 matches.
- The prespecified contrast on familiar meshes was +6.06 percentage points [2.17, 10.00] of useful work compared with learning from prescribed speed. The self-play gain over motor supervision was +3.52 points [0.38, 6.78]. On 243 common passes the fraction of input work delivered fell slightly, from 97.84% to 97.78%. The [full results](library.md#full-cycles-under-steady-torque) include the reversed order, the original drive and a half-step check. Seven verdicts changed across 2,048 repeats. None involved the selected policies.
- Recreated all forecast neighbors and program choices from the motor training split. The [torque lookup](../reports/motor-neighbors.json) passed 273 versus 265 conditions on familiar meshes and 60 versus 41 on the reversal. Its interval for the familiar comparison included zero.
- Packaged the sixth private adapter. The complete model's [PEFT readout](../reports/reader-motor.json) and the project reader again chose the same program for the example. The checkout with ASE passed 736 tests before adding local assets and 803 with them. A fresh README walkthrough matched both reference geometries and bond graphs.

## 2026-12-20 · Run the motor lookup without a GPU

- Exported the [torque-based control](library.md#choose-the-ranking-and-the-drive-separately) from the training split. Rebuilding it on both machines gave the same 2,979,509 uncompressed bytes. All 128 first actions and eight neighbor IDs per action agreed with the forecasts saved before reading the outcomes. The speed-based control retained its original data and behavior.
- The command `nanollm compose … --motor-neighbors` uses the motor scores to rank the 16 programs and simulates the winner with constant torque. The two motor controls can also be applied to the other drive. Test runs covered all four combinations.
- On the example brief, the motor lookup found the same 15,344-atom assembly in one proposal as the speed lookup in four. Linux and macOS produced identical XYZ and MOL files. Both CPU builds credited 91.07% of the target work. With the gear order reversed, the first proposal missed the speed tests. A wheel installed outside the checkout reproduced the original controls, coordinates, both traces and ranking receipts.

## 2026-12-20 · Check the motor descriptions in training pairs

- Built a temporary machine-only text dataset from the complete supervision and play tables on the Mac. Its three supervised configurations held 34,744 different prompts. Recomputed the teacher decisions and every strict preference before looking for matching menus.
- The [pair comparison](data.md#repeated-encounters-and-different-winners) found 2,381 changes of winner among 6,196 shared comparisons. For 67 of these, only the preferred design passed its whole panel in each study. The studies differ in drive, support, disturbances and run length. A changed winner cannot isolate the physical reason.
- Added their row addresses to the audit. Reopened all 134 records, confirmed the pair identities and exchanged winners, and verified the actual pass counts. Checked the [first example](data.md#two-programs-that-exchange-places) through both CLI queries. The 25 preference and supervision tests passed.

## 2026-12-20 · Check the specialist over three turns

- The Spark finished 1,728 longer trials after sealing the choices. Verified [6,656 total measurements](../reports/commission.json) and 2,576,640,000 integration steps from the fitting and test tables on both machines. Two fresh Mac replays reproduced all verdicts for the example, with absolute differences below 3 × 10⁻⁹ eV for work delivered to the load.
- The [selected adjustments](commission.md#what-happened-over-three-turns) cost 14.83 percentage points of target work relative to unchanged `111`. Of 64 warm installations, 52 passed unchanged, 41 with supervision and 40 after self-play. Fifteen of the selected model’s 18 tracking failures occurred with negative loads. The finer-step check changed six of 288 outcomes including one selected action.
- Packaged the seventh adapter with the validation decision intact and a warning on the card. Recommend retaining `111` on this test. The saved `021` example happens to be a success.

## 2026-12-20 · Set the motor screening test

- Froze the [one versus four proposal comparison](library.md#is-it-worth-screening-four-proposals-under-torque) after the original motor test, before generating any of the new challenges. Use the saved motor and supervision rankings, the shipped lookup and one seeded random order per request. The primary contrast, step repeats and test conditions are in the [plan](../configs/motor-budget.json).
- This follow-up uses only CPU time. The main dataset and adapter selections stay fixed.

## 2026-12-20 · Locate the first tracking error

- Reintegrated the [64 unchanged and 64 selected motors](commission.md#when-did-the-adjusted-gears-lose-tracking) for 92,160,000 steps. All 128 final hashes matched and all 64 unchanged eight-pitch prefixes reproduced their original observations. Checked prefix scoring against independent runs in both directions.
- The short test would have favored adjustment by 45 to 33 passes. Seventeen of the 18 tracking failures passed the short test and all 18 crossed the bound between 9.26 and 31.92 nominal pitch periods. At 32 periods, the original training duration, the unadjusted installations already led 47 to 41. This is a retrospective explanation on the same test data.

## 2026-12-20 · Seal the four motor proposals

- Checked all 128 top choices from each trained policy and all 1,024 neighbor IDs before scoring the deployment screens. CPU integration measured 1,190 distinct candidates in 10,036,000 steps. The Mac rechecked every screen against the deployment grading and recomputed the [decisions](library.md#the-choices-before-two-cycles).
- The four-call rule changed the first choice on 68 requests for self-play and 60 for the motor lookup. Sealed 560 distinct programs within windows for the longer comparison, plus 142 for a repeat at half the step.

## 2026-12-20 · Play the full assembly space from an installed wheel

- Added [live two-player design](../examples/drive/README.md#simulate-your-own-assemblies-during-play) with the five independent menus, private measurements after each round and optional steady torque. The installed package builds the kernels in a temporary directory, keeps them resident for subsequent games and exports the selected geometry, trajectory, source license and match history. The two measured games are still available. The original training module is unchanged.
- Checked the fixed-speed step against the training arena, including shared work when both players submit the same move. Twenty interface and isolation tests passed, including PettingZoo's parallel and seeding checks and Gymnasium's environment checker. The isolated wheel replayed the original two rounds with mean payoff 0.85381.
- The [Mac wheel](../reports/rl-live.json) and [Linux simulator](../reports/rl-live-linux.json) performed the same full-cycle four-condition match. The screened motor design passed three trials and the original first pick passed none. Both hosts exported identical coordinate and bond files with 15,344 atoms and 22,888 bonds. Rewards differed by under 2 × 10⁻¹². The command line and both Python interfaces gave identical measurements on the Mac. The replay required no Torch or GPU.

## 2026-12-20 · Check labeled exports from all 60 structure sources

- Added [per-source sampling and extended XYZ](data.md#export-a-labeled-sample-for-ase). Exports carry calculation methods, source credits, aligned ANI-2x forces and file addresses. Kept the default limit and individual geometry files available.
- In a local preview, read all 550 sampled structures back through ASE. All 26,587 positions, 501 energies and 24,282 force vectors matched their Parquet records exactly. The sample included 303 cells with off-diagonal entries and 12 ANI-2x structures. One of the 12 had a discrepancy between the two upstream force arrays.
- Rebuilt 540 distinct coordinate keys from ASE. The three ordinary splits shared neither coordinates nor reduced compositions. The reserved trajectories shared one composition with training and no matching geometry. The remaining source supplies CAD files, tracked separately.

## 2026-12-20 · Make the evaluation portable

- Added [validation and test exams](data.md#score-a-new-model) with separate prompts and measured keys. The 4,564 and 7,238 messages in the local preview shared no prompt IDs. Cross-checked one corrected ANI-2x answer on validation and three on test.
- The [independent replay](../scripts/check_exam.py) checked supervised, self-play and selected actions. The scorer reproduced the held-out placement and science score of 0.480018 after corrections. It also recovered 875 correct local directions after self-play, 844 for the selected supervised adapter, 217 fixed-speed passes and 265 steady-motor passes. The original models had structured program menus. This grades saved choices without making claims about generation from the added text.
- Installed the reader outside the checkout. Taking the first option on all 4,564 validation prompts produced a placement and science score of 0.371850. The CLI and isolated Python standard library script returned identical score files. Tests covered missing, duplicate, illegal and swapped answers and changes to all five protected files.

## 2026-12-20 · Define a late failure on the two-cycle motor panel

- Specified the [prefix test](library.md#when-does-a-short-motor-test-give-the-wrong-verdict) before reading the aggregated two-cycle results. Each prefix keeps the drive, perturbations, starting state and time step of the longer test. Count cases that fail after a successful first cycle and cases that recover. Include independent short runs for the first request of each gear order.
- The seven private adapter folders now have verified copies on the Mac and the Spark. The CPU reader on the Spark checked the Mac's manifest digests. The large model server remains available.

## 2026-12-20 · Measure the value of four powered proposals

- Finished [2,240 two-cycle trials and 568 time step checks](library.md#two-cycles-on-each-installation). Including the short screens, the simulator integrated 393,072,000 steps. The Mac independently checked the decision records and recomputed the Spark's aggregate report.
- Screening lifted self-play by 1.56 points of target work on familiar gear orders, with a paired interval from −1.01 to +4.22. The extra simulations lost three installations that survived every duty, all on cold reverse. On the reversed mesh the screened lookup passed 63 duties to self-play's 39. Both passed all four duties on six installations.
- Verified the truncation procedure separately on the Mac with 32 independent shorter runs before interpreting the late-failure counts.

## 2026-12-20 · Check for disguised repeat requests in the training editions

- Compared all 11,802 validation and test messages with 2,670,299 messages across the training previews. No exact text matched. The 200 independent gear requests still had no match after stripping the drive instruction and program menu, including against the assembly messages.
- Extended the [exam audit](../scripts/check_exam.py) to refuse repeated observations across training and evaluation even if the motor instruction or option order changes. All 16 exam tests passed.

## 2026-12-20 · Try AtomPile with four small inputs

- A partial build had links to studies outside its inventory. The [card template](../cards/atompile.md) now includes sections according to the actual tables, splits and files. The full build requires every section. Added the smaller packaging command's missing flags for the heated bearings, MD22 dynamics and commissioning.
- The [new example](data.md#build-and-verify) uses 62,323,454 source bytes to exercise all three task splits and both physical partitions. Checked 19 files totaling 36,129,954 bytes. The offline Datasets reader opened eight splits. Exported 12 distinct training geometries. The smaller Carbon GAP example puts all questions in training. Verified that all 17,274 force-bearing frames stream back in that split.
- All 53 focused packaging tests passed. A separate local review opened the seven model cards and scanned 717,212,139 strings in an earlier 59-configuration preview for local paths and common credential formats. Counted the 7,848 archived assembly input rows separately from the Hub tables.

## 2026-12-20 · Trace questions to their source observations

- Added [offline question replay](data.md#resolve-a-question-by-id-or-row) for the full corrected pool and smaller builds. The command verifies the question against the underlying frames and any density, spectrum, population or phonon measurement. The export separates the inference prompt from the full answer and evidence. It keeps the presentation order of energy pairs.
- Replayed all 23,583 questions from the four-source build and 623 examples from 209 combinations of source and task in the 59-configuration preview. The latter covered all nine question types. Loaded 11 exports in ASE, including both population conventions. The installed wheel without Torch or Datasets also recovered a corrected force, a two-frame copper energy comparison and a PM6 vibrational band.
- All 63 focused tests passed. Checks include duplicate source rows, missing labels, changed frame bytes, all 24 allowed molecular orientations, an incorrect target atom in ANI-2x and the two charge conventions.

## 2026-12-20 · Reconcile the training work across adapters

- The [seven training records](training.md#how-much-training-ran-on-the-spark) total 118,032,976 supervised tokens and 47,923,633 league tokens, including repetitions. Recorded 4,168 supervised updates and 1,720 reinforcement updates, with 2,346,496 duels across seven policies. Four selections came from league play and three from supervision. The fitting timers total 36,505 seconds. The adapter folders occupy 452,991,739 bytes.
- Linux and macOS independently exported identical question files, answers and extended XYZ from 11 training examples in the earlier preview. The two-host comparison includes one change to the force direction from +y to −z after aligning atom 9 to the original calculation's atom 18.

## 2026-12-20 · Rebuild the four-source example on two systems

- Rebuilt from the same four raw objects on macOS and Linux. The physical tables and geometry index matched byte for byte. In the question tables, the only differing values were the angle details of 469 train, 12 validation and 10 test examples. The maximum difference was below 1.93 × 10⁻¹¹ degrees. The prompt, legal options, label and split were unchanged in every row.
- The [reference answers](../reports/question-demo.json) now let an independent builder [compare all 23,583 questions](data.md#compare-two-independent-builds) after checking its own manifest. Verified both builds through that command. The Mac copy with the new card has 19 files totaling 36,130,361 bytes. Its build used the hub and ASE extras without Torch.
- Passed 64 focused tests, including modified answer and out-of-tolerance comparisons.

## 2026-12-20 · Test the environment from a clean install

- A Python 3.13.11 wheel installation without Torch reproduced the 23,583 answers in the four-source build. The 168-request preview passed the Gymnasium and PettingZoo checks on all four splits. The demo exported the same 15,104-atom XYZ and MOL files as before. The live game exported another design with 15,344 atoms and 22,888 bonds. Both game interfaces gave the same live match record.
- Added a [4:1 game check](../scripts/check_rl.py) that tests all ordered action pairs and compares the utilities against load work. It agreed across a synthetic standalone export and the same fixture in a snapshot. All 23 focused tests passed. The long physical trials are still running.

## 2026-12-20 · Trace late motor failures to the same motion

- On the Spark CPU, all 2,240 two-cycle simulations reproduced their original result hashes. The 32 independent shorter integrations agreed with the truncated trajectories. Rechecked the [duration report](../reports/motor-prefixes.json) from the archived evidence on the Mac.
- For screened self-play on the familiar pairs, [267 passes at one cycle became 266 at two](library.md#when-does-a-short-motor-test-give-the-wrong-verdict). Seven duties on six installations lost a pass and six duties recovered. Every late failure missed the second-half speed limit. Starting from rest accounted for 55 of the 58 failures at four pitches that passed by two cycles.

## 2026-12-20 · Check every science question in the preview

- Replayed all 2,955,770 aligned answers from 55 sources on macOS, including 44,041 force questions with ANI-2x author references. Resolving the rows touched 2,398 objects, 2,971,283 frame references and 889,549 auxiliary measurements. Repeated references count each time.
- The Python 3.11.15 wheel passed with the oldest declared runtime versions of NumPy, SciPy, PyArrow, HTTPX and safetensors. Read the first row of every split in the main preview and three smaller editions, rebuilt all 23,583 questions in the four-source example, exported the three demo designs and checked force, energy and frequency answers. Also passed 155 tests in the full environment with the ASE extra.

## 2026-12-20 · Sample tasks without losing paired motor examples

- Added an [optional sampler](data.md#balance-design-and-science-in-a-training-file) for the conversation edition. Source order, row choice and output shuffle use separate seeded rankings. The three assembly forms share the same request key. Sampling never uses the teacher answer.
- Tested a 28,672-row science and machine sample and a separate 12,288-row machine sample that includes the two menu configurations. Independent sorting recovered every chosen row in both samples. Checked each field against its parent and read each file through the offline Datasets client. These are overlapping checks.
- For 2,048 matched installations the motor change altered 1,600 teacher answers. Both tokenizers retained the full answers for all 12,288 machine examples. Passed 69 tests including changes in shard boundaries, missing motor requests, damaged inputs and repeated IDs.

## 2026-12-20 · Reconstruct the aligned science answers on Linux

- The Spark CPU independently rebuilt all 2,955,770 questions from the physical evidence in the later preview. The ordered ID and answer hashes, task counts, sources and largest angle discrepancies agreed with the Mac on all three splits. The Linux process took 1,082 seconds and used less than 1 GB of resident memory.
- The [sampler](data.md#balance-design-and-science-in-a-training-file), encoders, game and transfer checks passed 56 focused Linux tests. No language model ran for these CPU checks.
- While the S8–S32 integration continued, verified the [installation comparison](data.md#test-transfer-to-a-larger-output-gear) against synthetic trials. Checked all 1,024 combinations, row links and the separation between the original and refined measurements. Passed 63 related tests on the Mac.

## 2026-12-20 · Test the extra nominal turn on the hidden panel

- Finished 7,791 hidden stress simulations for 2,597 distinct request and mounting pairs. Together with the nominal trials and step checks the [study](../reports/cycle-filter.json) covers 10,711 motions and 820,276,761 integration steps. Verified the exported choices, motions and report on the Mac and Spark.
- Filtering raised the reviser’s three-challenge delivery by 0.42 points with a 90% paired interval of −0.16 to +1.06. Passes went from 145 to 150 out of 576. All were on H16–S16. Even the best choice in hindsight yielded only one pass on S8–H16 and none on S16–S32.
- Independently recomputed the pass flags and choice values from the two Parquet tables. When [counting nominal operation too](revision.md#what-if-nominal-operation-must-pass-too), filtering kept 26 all-condition successes and gained ten. This retrospective comparison includes the condition used for selection.

## 2026-12-20 · Replay one motor request on both CPUs

- Tested the [Spark instructions](training.md#run-one-design-on-the-spark) with the saved ranking from the earlier GPU call. Checked its library file against the packaged motor adapter. The new verification ran with CUDA disabled.
- macOS and Linux exported identical XYZ and MOL files for both designs. The 14,816-atom first choice failed the late speed criterion. Screening four options picked the 15,344-atom pair with 91.07% of target work. Credit differed across hosts by less than 7 × 10⁻¹⁴.

## 2026-12-20 · Measure every 4:1 program

- Integrated and verified the [4:1 design grid](four-to-one.md#where-did-the-output-stop). The 5,120 trials took 1,153,059,435 steps and 6 h 22 min of elapsed time on the Mac. The Spark CPU independently checked the archived results. A second reader recomputed the verdicts and work from the shaft and energy records, all 1,024 action values and the paired comparison.
- None of the 4,096 primary tests passed. All seated trials missed the late speed window. All 1,024 repeats at the finer step failed too. Every competitor tied at zero in 16,384 ordered action comparisons. The trial cannot establish a policy advantage.
- The [installation comparison](../examples/large/reducer.html) reports travel and load work through the last measured step. Negative travel means reverse motion relative to the signed request. The original test, credit and failure flags are unchanged. Confirmed the same display from the raw experiment and the packaged data. Exercised all 1,024 combinations and passed 32 related tests.

## 2026-12-20 · Assemble and verify the private v1 snapshots

- Assembled the complete AtomPile dataset on the Spark. The [model and dataset check](../reports/v1.json) verifies 98 configurations with 190 splits, the prompts used in each training stage, the recorded policies and the associated model files. All 13 CPU examples reproduced their decisions and measurements from a clean workspace.
- Copied the parent snapshot to the Mac and built the [four smaller editions](data.md#assemble-the-complete-edition) independently on each computer. All 322 derived files were identical. The [12 snapshots](../reports/snapshots.json) occupy 47,454,156,308 bytes across 5,469 files. Verified each file on both systems. The wheel includes the verification index. The GPT-OSS weights, seven adapters and full datasets stay outside the wheel.
- Replayed 432,704 measured matches through the four game environments. Verified that the three established games retained their results and the [4:1 utilities](../reports/rl-reducer.json) agree with the work calculations. The rotor audit also uncovered an invalid request for the large-pair diagnostic split on ordinary assemblies. The audit and reader now take the valid splits from the same table. Checked a default test-only assembly and passed 41 related tests.
- Both readers reproduced the [balanced sample](../reports/sft-mix.json) with 34,816 rows. The [preference set](../reports/preferences.json) has 118,171 pairs. An independent reader checked the 67 requests and program pairs where the all-pass winner reversed between the two motor conditions.

## 2026-12-20 · Check scoring on both CPUs

- Verified an exact-text separation of all 11,802 validation and test prompts from the 2,670,299 supervised and preference rows. Checked whole-program prompts both with and without menu descriptions. Replayed all three sets of 7,238 answers against the original evaluations. The [test report](../reports/exam.json) includes the distinct checks for local forces and the two motor conditions.
- The two hosts produced identical prompts. In the initial test keys, 3,628 computed placement utilities and 332 work averages differed by at most 2.23 × 10⁻¹⁶. Used 12 decimal places for the placement key with a check for newly tied actions and accurate summation for four-condition work. Compared all 281,200 utilities and 6,400 work averages in the two splits before and after conversion. The rankings and ties were unchanged. All other key fields and the saved responses were identical.
- The revised validation and test packs matched byte for byte on Linux and macOS, as did the selected score report using standalone Python. The placement and science score on corrected labels was 0.480018. All 17 focused exam tests and 40 index and installation tests passed.

## 2026-12-20 · Read the finished data from scratch

- Recovered all [2,955,770 science answers](../reports/question-replay.json) on the Mac. The ordered answers, source coverage and splits match the independent rebuilds. The [Spark stream check](../reports/frame-stream.json) verified every coordinate key and composition split. Independently repeated the [carbon selection](../reports/carbon-audit.json) on all 29,805,485 frames with forces.
- Counted [both tokenizations](data.md#check-the-loss-mask) across all six supervised configurations. A pass costs 611.2 million GPT-OSS tokens or 460.4 million Inkling tokens. Both contain 5,270,144 scored tokens with these masks. Actual training exposure is in the [run ledger](training.md#how-much-training-ran-on-the-spark).
- Read the [exported structures](../reports/extxyz.json) into ASE from all 60 physical sources. Checked the offline atlas at two widths with 183 examples including Moore CAD. Reconstructed all [741,880 contact samples](../reports/large-contacts.json) on the large gears and tested both the [drive](../examples/large/motor.html) and [shaft](../examples/placement/drift.html) players.
- Restored the simulation workspaces, with 6,912 labeled assembly examples and no labels on play, validation or test. The full and compact editions produced identical [CPU artifacts](training.md#replay-without-torch-or-the-full-dataset) for all 13 examples. Tested the installed wheel on Python 3.11 and 3.13. A live two-player drive agreed with the Spark CPU on every pass and within 2 × 10⁻¹² on both rewards.

## 2026-12-20 · Fix a follow-up on the 4:1 machinery

- After opening the failed test, examined 75 single-track and 60 double-track mountings over a quarter of the target duration. All failed. In a separate set of 72 half-pitch designs with variable motor torque, five passed for 1.2 ns.
- Fixed [the full-turn check](four-to-one.md#full-turn-protocol) before extending any case. Test all five at three integration steps and compare two of them to single-track, aligned and original-torque controls on fresh installations. Keep this engineering study separate from the model and all v1 scores.

## 2026-12-20 · Measure sensitivity of the recorded motions

- The [cross-platform audit](data.md#how-reproducible-is-a-fresh-simulation) checked 322,664 mountings including the reduction study and reintegrated 98 selected rows on each host. The original pass decision changed once on the Mac. Two additional cold starts changed termination status while still failing.
- Repeated all three cases on both CPUs at 10, 5, 2.5 and 1.25 fs. All 18 finer trials failed. The initial phases agreed, while the subsequent trajectories diverged. Retained the numerical differences, including one 5 fs disagreement about collision, without changing the scores.

## 2026-12-20 · Account for storage by column

- Read the Parquet footers of all five checked datasets on the Mac and Spark. The [231 table and split entries](../reports/tables.csv) include row counts, complete field lists and compressed file sizes. [Per-column page sizes](../reports/storage.json) and the CSV matched byte for byte. The checks reconcile all table, provenance, card and manifest files with the trusted snapshot pins.
- Of the 42.85 GB parent, 51.3% consists of position and force pages in `frames`. The largest simulation table is `mobile_frames` at 3.39 GB. Passed 21 table and storage tests.

## 2026-12-20 · Reject a step-sensitive 4:1 result

- Rebuilt all 135 exploratory mounting trials under the saved script. Every recorded value agreed. Verified the five passing cases and the two frozen selections from the 72-case motor grid.
- The [full-turn study](four-to-one.md#did-any-of-the-short-successes-last) integrated 85 trials and 23,287,830 steps. The benchmark's input validator blocked the new 5 fs convergence test. Used a separate follow-up class that preserves all mechanical constraints, leaving the v1 code untouched. All 14 observations made before the restart were reproduced exactly.
- Only one nominal drive passed, and only at 20 fs. At smaller steps it stalled. All 64 tests on fresh installations failed, including four staggered drives that met the late speed gate but overloaded the supports. Checked energy accounting and every failure flag against the archived measurements. Passed all 17 reduction and sensitivity tests.

## 2026-12-20 · Fix the flywheel comparison

- Probed the possibility of carrying the drive through a stall using an extra wheel behind the input. No short design with extra inertia passed at torque multipliers of 1 and 1.1. At higher torque three of 12 exploratory full-duration runs passed at 20 fs.
- Fixed [a separate matched comparison](four-to-one.md#matched-flywheel-protocol) before extending those three. Keep the material cost, startup energy, changed motor work and ideal shaft assumptions visible.

## 2026-12-20 · Count every element in the physical frames

- Checked every atom position on the Spark and independently reconciled the counts on the Mac. All 102 elements have force measurements somewhere in AtomPile. Of 1,217,739,432 sites, 982,292,038 have force vectors. The carbon subset divides into 178,041 elemental carbon and 1,895,006 hydrocarbon frames.
- Added an offline [periodic table](../examples/data/elements.html) and [CSV](../reports/elements.csv) with source, split, geometry and label counts. Checked all six views across 118 element choices. Reconciled the counts with the carbon subset and frame stream. Passed all 23 element, storage and snapshot tests.
- Updated the [question table](data.md#question-pool) to show the aligned split counts by default. Preserved the older totals for reproducing experiments.

## 2026-12-20 · Compare nominal decisions and all-condition solutions

- Regraded 2,286,600 placement options over 60,376,200 conditions, checked the complete portable drive feedback and counted the tested alternatives for the assemblies. The Mac and Spark generated identical [coverage reports](../reports/machine-coverage.json). Of 10,944 moving requests, 10,006 have a nominal solution and only 3,114 have a single option that passes all 36 short tests.
- Built a [training supplement](robust.md) independently on both hosts. The 95,101,347 bytes match across the two builds. Hugging Face Datasets opened all three configurations offline. Recovered every supervised example and comparison from the stored scores, with no changes in the highest ranked passing option after rounding. Ran both loading examples and checked the [first drive contrast](robust.md#one-choice-on-the-eight-tooth-gears).
- The new tests initially supplied Python tuples for the menus instead of the lists returned by Parquet. Normalized that representation in the checker, reran the entire audit with the same receipt and passed all eight coverage and element tests.
- Froze the [comparison](../configs/robust.json) before beginning longer simulations. Check every qualifying drive request at both integration steps. The sizes of this new export and the number of additional checks are separate from the frozen v1 edition.

## 2026-12-20 · Change the placement examples and retrain paired controls

- Locked [five recipes and three seeds](../configs/placement-study.json) before fitting. Recovered the frozen final states for 14,008 teaching requests, 13,008 separate league requests and 1,232 validation requests. Checked the GPT-OSS vocabulary partition on the Spark CPU with no GPU visibility. The full model had produced these states in the original Spark run.
- Fitted 15 rank-64 output adapters and ran 18,731,520 league matches on those requests. Locked validation before reading the new test states. The [matched supervised difference](robust.md#what-changed-in-the-model) was +0.00998, with one negative seed. It was −0.00554 after validation selection. V1 remains the recommended placement adapter. No paid compute was used.
- Replayed 111,872 decisions, checked all 45 compact checkpoint files and expanded the selected adapter for PEFT. The first verification attempt lacked the original placement report on the Spark. Restored that report, reran and [verified all choices](../reports/placement-replay.json) and all 2,432 expanded-adapter decisions. Passed seven study tests. The Mac and Spark have identical 52,460,404-byte experimental copies. Manifest SHA-256 is `87b9cb315cd3d75d925081fb724f21968355cd6af5f3c14d405831217c6e6449`.
- Sealed the full-cycle first proposals for the next 72 requests in the fixed transfer ordering. The all-condition subset won validation, so the four labels denote three distinct policies.

## 2026-12-20 · Connect sources, science tasks, placements and storage

- Built an [offline guide](../examples/data/breakdown.html) from the audited reports. All 61 sources have individual measurement counts, training use and attribution. Solvability can be inspected for each machine part and split. The field view covers 121 tables across five overlapping editions.
- Checked all four ordering options, 61 source selections, 15 placement views, 231 table and split combinations and 2,806 field entries in the DOM. Both tests passed, including reproducibility from reports, rejecting inconsistent data and escaping source text. The check covered interactions and numerical totals. It did not compare browser screenshots.

## 2026-12-20 · Check the 72 additional requests

- Completed 919 measurements on the Spark. The SSH client lost its connection while the Mac was under high load. The finished records on the Spark passed a fresh read and scoring run. The [all-condition subset](robust.md#first-proposals-over-complete-cycles) passed 72 of 288 primary trials, nominal-all passed 55 and v1 passed 88. All 17 extra passes over nominal-all came from H16–S16. On 47 shared passes, delivery fell from 61.74% to 59.00%.
- Recovered the full report on the Mac under Python 3.12. Under Python 3.11 the strict check failed on 13 last-place differences in the native float sum. All trial hashes agreed. Both machines recovered identical [CSV measurements](../reports/placement-trials.csv) from the Linux records, including the 71 finer repeats. Checked the proposal lock, measurement hashes and physical grades without private data. All nine tests passed on each host.
- Replayed the 45 experimental adapters, base and expanded PEFT winner on the Mac. The 111,872 decisions and the 2,432 expanded results matched. One weighted historical score rounded differently by 5.6 × 10⁻¹⁷.

## 2026-12-20 · Compare drives with and without a flywheel

- [The 4:1 trial table](four-to-one.md#did-the-extra-inertia-help) covers 217 physical settings. The two CPU builds supplied 267 distinct trajectories and 178,848,000 integration steps. At the original integration step the wheel improved pass counts from 0 to 4 of 24. Three disturbed installations of B succeeded at all three steps. Repeated the successful subset on the Spark at 10 and 5 fs.
- Without changing the two gear tracks or their motor torque, the added S32 gave B 0.958 output turns at the nominal load, up from 0.234 at 10 fs on Mac. It also adds 63,886 atoms and 3.026 eV of stored energy. The B cuts are program 15. The model supplied the cuts of program 9 in A and C.
- With no reset over 14.4 ns, B failed at 10 fs, passed at 5 fs and failed at 2.5 fs on both hosts. Both finest runs reached 8.755 nN at the input and fell below the late speed requirement. Kept every failure. Verified the atoms and bonds, replayed all contacts at 9,608 stored poses, ran the coordinate example on both assemblies and passed nine summary and reduction tests.

## 2026-12-20 · Measure how much the carbon data resembles a compressed contact

- Scanned 41,728,839 hydrogen sites across all 2,073,047 force-bearing carbon and hydrocarbon structures. Used a separate compiled neighbor search on each CPU with different batch sizes. The per-site digests and both summary files agreed byte for byte.
- At the [fixed 0.05 Å threshold](data.md#what-the-search-found) the train split contains 57 hits for the two compressed reference triangles and 2,389 for the opened ones, allowing a site to match either H15558 or H15703. Across all partitions [2,896 sites](../reports/contact-sites.csv) matched. ASE agreed on every match, closest example and additional sample. Checked all 39,033 H sites in those 3,133 frames, ran the row lookup and passed four coverage tests.
- Joined the matching sites to all 59,989 distinct geometries behind the v1 science fitting prompts. There were two matches for the opened preparation, both in population questions, and none for the compressed contacts. The method compares triangles. No force extrapolation or energy agreement is implied.

## 2026-12-20 · Make the matched contact forces available for training

- Built the [hydrogen contact supplement](data.md#train-on-the-contact-sites) on the Mac and Spark. Both copies have the same manifest SHA-256 and contain 3,770,062 bytes. Discarded no physical evidence. The training filter retained 2,141 distinct eligible conversations from 2,446 matched sites.
- Recovered all 2,445 frame rows from Carbon. Used ASE to check the local coordinate frames, neighbor order, prompt rounding and option selected by the force vector. Opened all three tables through Hugging Face Datasets, executed the card example and passed eight contact tests.
- A constant −y prediction matches 64.36% of the selected answers. A positive projection away from the second carbon occurs on 46 of 57 compressed contacts. The remaining 11 have negative projections. Avoid using these training counts as accuracy estimates on other machines.

## 2026-12-20 · How representative are the eight nearest neighbors?

- Extended the [contact search](data.md#what-changes-when-other-elements-are-allowed) to every force-bearing structure in the main frame stream. Recovered all Carbon observations and examined 243,629,550 additional hydrogen sites with carbon and other elements. Verified 6,584 matches at their original site indices. The Mac and Spark produced identical site digests, locators and [neighborhood summaries](../reports/contact-shells.json) with different batch sizes.
- An additional 225 training sites match the compressed triangles. Only three have no element beyond H and C within 5 Å. Four additional opened matches occur at geometries used for fitting the science tasks. None of the 282 compressed matches occur there.
- Checked the eight visible neighbors, including all assignments of like elements. Six of the 277 training matches to H15558 have the right element counts. None pass the test on radii alone. Verified the matching code against all 40,320 permutations in a synthetic case and passed seven tests.

## 2026-12-21 · Carry both bushing contacts through the moving trajectories

- Fixed the [moving-contact protocol](contacts.md#does-the-disagreement-persist-during-motion) before computing new energies. Recovering the two 57-atom fragments from the 14 topology records yielded 5,008 observations. All eight displayed neighbors at every contact were the same as on the full gear, in the same order.
- Verified the original indices, rim and bushing assignments and cut bonds. The two hosts extracted identical inputs from the seven motion studies. The input SHA-256 is `0792707377db8bd71e191232e97b529d1d340efdd9cf01e1f1f12db1b873079e`. The 4,908 distinct fragments omit repeated starts and identical heating boundaries from the calculation queue. All observations remain in the diagnostic set.
- Began AIREBO and GFN2-xTB comparisons on every unique fragment and PBE checks at eight predetermined midpoints. Passed four tests covering the schedule, coordinates, site numbering and cached measurement integrity.

## 2026-12-21 · Recompute every AIREBO contact energy and force

- The Mac and Spark each evaluated 14,868 single points on the extracted moving fragments. [All 4,908 decisions matched](../reports/moving-replication.json). The maximum difference was 2.21 × 10⁻¹⁰ eV or less in energy and below 3.08 × 10⁻¹⁰ eV/Å in any component of 839,268 force vectors.
- Measured the projected forces against centered energy differences for the 72 driven midpoints on each host. The largest difference was below 0.000016 eV/Å. Among 3,360 warm observations during rotation, 1,032 favor no move under AIREBO. The two displaced positions move by 0.01 Å in opposite directions. Passed six motion contact tests.

## 2026-12-21 · Teach with complete engagement cycles

- The longer training comparison at 5 fs gave a 5.81 percentage point advantage in admissible delivery to the stress teacher. Selecting between its answer and the nominal answer improved the training sample from 803 to 947 drives passing all four conditions, and from 61.41% to 65.86% delivery. This uses both outcomes when choosing an answer.
- Locked the [matched comparison](robust.md#does-teaching-the-full-cycle-change-the-design) before fitting. Changed 479 supervised labels in 8,563 prompts. Trained three seeds per recipe using GPT-OSS-120B states and 7,492,608 league duels on CPU. Repeated all nine original control weights byte for byte. Checked all 46,208 decisions on the Spark and the Mac. Seventeen contrasts differed only in the last few digits of sums. The largest difference was 1.56 × 10⁻¹⁷. Counts must match exactly.
- On the [short tests](robust.md#what-changed-on-the-short-tests), the new placement score fell by 0.01506 after supervision and rose by 0.00288 after league play and validation selection relative to the respective controls. The original stress teacher led on validation. Kept the new recipe's best validation seed as a [research adapter](../cards/cycle-head.md). Its nine files total 52,308,453 bytes. They reproduced on both computers. The previous adapter still rebuilds without changes.
- Passed 17 targeted tests on each host. Started the separate complete-cycle comparison on 384 held-out requests across 24 cells. Its 13 sets of proposals require 9,793 distinct integrations. No test request participates in training or model selection.

## 2026-12-21 · Compare checkpoint answers within each scientific source

- [Matched 2,502 test prompts](data.md#what-did-gpt-oss-learn-from-the-science-questions) from 1,734 compositions to the three placement policies. Rechecked the original score and the [force corrections](../reports/force-sensitivity.json). The selected model answered 1,339 correctly. Its overall count is seven below the supervised result. Its gains on element identification and charge comparisons were much larger than those on force or energy.
- Built a frequent-letter control from the 25,001 continuation training answers and calculated the exact expected count after shuffling predictions inside 135 source and task combinations. The selected model predicted stable on every phonon question. That matched the frequency control exactly at 29 of 42. All 300 charge comparisons came from OMol25.
- Both hosts independently generated byte-identical [results](../reports/science-scores.json) and [source rows](../reports/science-scores.csv). Checked the expectation against all permutations of a small example and tied the eight task totals back to the placement and alignment reports.

## 2026-12-21 · Select an output support and define a layout game

- [Calibrated 45 settings](four-to-one.md#calibration-result) with 185,704,366 integration steps. Checked the schedules and all 405 reported work balances and decisions independently on the Mac. Every setting earned zero on its worst three installations. The chosen setting had five passes and missed nominal late speed. Locked SHA-256 `7ed56760320880af9333f749b17ffe3d9520d781937ef6219622b882869d85c4`.
- Started the 128 fresh support trials and 24 three-turn checks. Fixed the [separate layout and torque experiment](four-to-one.md#can-a-different-layout-and-torque-schedule-survive-more-starts) with new validation and test draws. Only the completed calibration measurements can enter its training game.

## 2026-12-21 · Check which physical labels can be used together

- Counted all 36,028,913 physical frames in 1,072 [groups](../reports/label-coverage.csv). Matched the source, split, force-alignment, carbon and periodicity totals independently. The [training table](data.md#which-measurements-occur-together) separates exact combinations from the counts that require specified fields and accept any extras.
- Checked 111 selections in [Labels](../examples/data/breakdown.html#labels), including every choice of required fields on all four splits and on the combined data. Checks covered all 60 sources with normalized frames. The Moore CAD collection is in the machine data. The 44 sources with both energy and force training labels cover 795,704,874 atom positions.
- With a separate research index, `atompile verify` can check the post-v1 adapters or the individual supplemental datasets. A research index cannot replace the original set of five datasets and seven models in a v1 check.

## 2026-12-21 · Reproduce label counts and check a missed contact

- The Spark independently read the complete physical streams and regenerated both [label coverage files](../reports/label-coverage.json) byte for byte. The 29,690,286 records with energy and site forces include 24,656,537 training, 2,428,395 validation, 2,594,220 test and 11,134 audit frames.
- The first [moving PBE comparison](contacts.md#does-the-disagreement-persist-during-motion) missed convergence at geometry 4706 after moving toward the bushing. Kept the failure. Defined the [electronic sensitivity check](contacts.md#sensitivity-check-after-a-convergence-failure) for all eight contacts. Started the stricter integer solver with that same displacement.

## 2026-12-21 · Compare ways to choose a placement

- Fixed the [short simulation protocol](robust.md#can-short-tests-pick-a-better-design) before comparing scores from the full cycles. Confirmed 1,713 distinct placements among the 2,688 proposals from seven checkpoints. Looked up 61,668 existing short cases. All 93 solvable menus on this panel use H16–S16. The v1 first answer passes 70 and at least one of the seven answers passes on 78. A passing solution means all 36 short cases meet the constraints.
- Wrote separate fitting and scoring commands. Five tests on each host cover the stress averages, failure accounting, ridge normalization, tie rules and a bound that must keep the same design across operating conditions. The stricter midpoint calculation also missed convergence for 4706 toward. That reading stays in the failure count.

## 2026-12-21 · Check what the science scores measure

- Ran [eight simple rules](data.md#how-much-can-simple-rules-explain) on 1,652 validation and 2,502 test questions. The standard library reader and exam scorer agree with the original records. Mac and Spark regenerated all three files byte for byte. The controls were chosen after viewing v1. No scores affected the frozen model.
- A lookup by the two central elements gets 286 of 300 charge comparisons right, just two behind GPT-OSS. A rule looking only at the four element choices gets 347 of 500 masked atoms. The angle and count answers can all be recovered from the rounded offsets.

## 2026-12-21 · Define a matched set of science questions

- An initial feasibility scan of the aligned questions found groups with the same ordered neighbor elements and different answers. The two smaller splits had no eligible pairs of distance-tied density questions with matching ordered elemental pairs, sources and opposite winners.
- Fixed the [selection rules](../configs/matched.json) for three tasks. Select on the answers to form balanced diagnostic groups, keep the original splits and hold back previous science and local-force inputs. Keep the earlier v1 questions and scores unchanged.

## 2026-12-21 · Verify Matched Science on both hosts

- Built [129,210 questions](data.md#matched-science) from 38 sources. The grouping audit checked 30,379 blocks and the exclusions. A separate reader resolved all questions against their coordinates, force vectors and charge analyses. Both builds agreed on all 16 files and on both audits. The Hugging Face reader opened seven splits across the three configurations.
- The simple controls answered 700 masked elements, 59 forces and 62 charge comparisons correctly on test. These are the exact uniform expectations by construction. The previously evaluated model has no scores on the new questions.
- Started the independent fractional-occupation calculation for all eight moving contacts on one low-priority CPU thread while the original and stricter solvers continue.

## 2026-12-21 · Define a geometry retrieval comparison

- Fixed [one nearest-neighbor rule per task](../configs/matched-neighbors.json) to test whether any useful signal survives matching. Use the positions or distances printed in the questions, and fit only through the supervised training table. Freeze the rules for validation and test. Evaluate these separately from GPT-OSS.

## 2026-12-21 · Check geometric retrieval and tied references

- [Geometry retrieval](data.md#what-can-distances-tell-us-after-matching) got 1,093 / 2,800 elements, 67 / 354 forces and 95 / 124 charge comparisons correct. Four distance vectors in the element test occurred in other training compositions. Retrieval missed all four.
- The first cross-platform check had identical answers, but a silicon question retrieved different copper examples. Both computed distances agree through 55 significant digits. Recomputed all close comparisons at higher precision to honor the original first-tie rule. Three validation answers changed and one test answer changed between incorrect elements. All test accuracies stayed fixed. The resulting report was identical across hosts.

## 2026-12-21 · Compare related neighborhoods

- The [matched examples](../examples/data/matched.html) contain 48 training groups, covering every contributing source and task. Checked all 234 examples at two display widths, including the original question text, reveal and hide controls, charge measurements and joint rotation of the projected offsets. Regenerate the examples with `python scripts/matched_view.py` and compare an existing copy with `--check`.

## 2026-12-21 · Release candidate for the training cycles and freeze the selector

- Compared two answers across all 1,414 solvable training drives. [Drive Cycles](robust.md#what-survived-a-complete-cycle) contains 6,714 distinct motions. Stress choices gained 5.81 percentage points of credited delivery at 5 fs and 5.47 at 2.5 fs, with a loss on S16–S16. Both hosts independently regraded the frozen package, reproduced the teaching answers and agreed on every pass. Tested all three configurations with the offline Hub reader and executed the streaming example.
- Fitted a separate score using only the 1,233 training pairs with different positions. Reproduced all [five choice rules](robust.md#fixed-choices-before-evaluating-the-proposals) for the 384 held-out requests across CPUs before comparing their long runs. All inputs and decisions are frozen. No paid jobs.

## 2026-12-21 · Complete the mount comparison and reserve a new search panel

- [The softer support](four-to-one.md#did-the-softer-support-help) gained one pass on 32 fresh starts at 5 fs and lost one pass at 2.5 fs. Only the original setting passed a three-turn trial, and only at the intermediate step. Verified all 557 rows and recovered the selection and primary estimate from the portable table. Both machines reproduced the two reports exactly from the same raw data.
- Froze [five proposals per request](robust.md#can-gpt-oss-narrow-the-search) for each of 96 further drives using the v1 self-play checkpoint. Both hosts matched on the complete menu, v1, random controls and every screen choice. Short tests found solutions in 16 model lists, 13 uniform lists and 20 full menus. Scheduled 4,366 distinct motion checks, including the finer repeats.

## 2026-12-21 · Compare separations in model inputs with the source geometries

- Inspected all 65,419 science and force prompts without loading the answer labels. The [visible pairs](data.md#which-short-separations-are-visible-in-the-questions) include 785 element combinations at 2 Å or less in the fitting inputs. Nine appear in at least 1,000 questions. Both computers wrote byte-identical summaries.
- Checked the closest-distance calculation on a deterministic sample across all 2,403 input tables. ASE's independent neighbor list agreed on 17,097 element-pair classifications. The full physical scan runs separately.

## 2026-12-21 · Check all 5,253 element pairs and locate short distances

- [Measured](data.md#how-close-do-two-elements-get) minimum separations throughout v1. Independent scans on the two hosts, with different batch sizes, yielded identical reports. Checked every one of the [lookup](../examples/data/pairs.html)'s 462,264 bin totals against the physical and prompt tables. Exercised the selectors and all element buttons with two simulated viewport widths.
- [Located 1,365 frames](data.md#inspect-or-exclude-very-close-pairs) with at least one pair at 0.5 Å or closer. Verified the exact site images with ASE. All 1,395 frame and element-pair counts agreed by source and split. An opt-in reader can exclude them from new work. Replayed the exclusions across the full index, Carbon, SFT and Matched Science. The results were identical on both hosts. All earlier model scores use their original inputs.

## 2026-12-21 · Full-cycle feedback for self-play

- [Locked a new comparison](robust.md#can-gpt-oss-learn-from-the-consequences-of-full-turns) on the same 96 five-proposal requests, before reviewing their complete-cycle outcomes. Matched the selected GPT-OSS-120B adapter to the saved conditional policy and recovered all 24,000 training proposals. Both hosts agreed on 27,724 distinct motions, including 2,023 identical settings from the earlier teacher experiment. Began measuring the rest using low-priority CPU workers on the Spark. The GPU service remains available.

## 2026-12-21 · Keep long outcomes private during a match

- Independently extracted all [short training measurements](../reports/league-features.json), the proposals and the confidence values of the 96 test lists on the Mac and Spark. Both sets of records agreed. The 24,000 training placements included 2,903 that passed every short test, spread over 947 requests.
- Added a [two-player environment](../src/nanollm/cycle_duel.py) for the [complete-cycle rule](../src/nanollm/gears/cycle_game.py). PettingZoo's parallel API and seed checks and Gymnasium's environment checker passed on fixture games on both hosts. Exercised simultaneous moves, ties, repeated resets, malformed grades and separate copies of each player's observation. The full training archive is still being measured.

## 2026-12-21 · Check the original coordinates of all flagged pairs

- [Rehashed the 535 upstream objects](data.md#are-the-closest-pairs-already-present-upstream) on the Spark. Reading 594.86 GB and validating the source geometry, force maxima and 1,790 distances took 26 min 40 s. No flagged distance exceeded 0.5 Å in the source. The largest distance change was 0.000012624 Å.
- The Mac independently read the first three objects and matched all three receipts. Replayed the complete summary from the Spark's 535 receipts on the Mac, then matched the [full set of site comparisons](../reports/close-distances.csv.gz) byte for byte. Cost stayed at $0 for paid compute.

## 2026-12-21 · Replay a real complete-cycle game

- One self-play request has all 20 full motions in the teacher study. Both hosts reconstructed the identical [S8–S8 example](../examples/drive/README.md#pick-from-five-proposals-over-a-full-cycle). Regraded all outcomes and tested all 25 possible simultaneous action pairs. Proposals 121 and 111 passed 28 short checks each but retained 67.2% and 45.4% credited delivery over the four complete turns. Both exceeded 6 nN in the closer-spacing overload case.
- Tested the Cycle Play writer on that one request in a temporary folder. Read both Parquet configurations with the offline Hugging Face reader and ran the card example, the PettingZoo checks and the Gymnasium checker. The issued training list stays fixed at 4,800 requests.

## 2026-12-21 · Verify the full-cycle training controls

- Compared the [actual GPT-OSS input states](robust.md#check-the-training-pipeline) used by the two hosts. Every digest agreed. Tests changed the measurements supplied to the prompt control and the confidence values supplied to the screen control. The respective predictions stayed fixed. Repeated training on fixture data produced identical choices and update traces.
- All 12 tests of the new game, input schedules, policy losses and scoring rules passed on the Spark CPU. The original routing of the GPU and the model checkpoints has not changed.

## 2026-12-21 · Learn displacement forces from AtomPile Carbon

- [Locked](hydrogen.md) the model, controls and split before fitting a scalar energy response for a single movable hydrogen. Validated the native gradients on rotated, reflected, reordered and triclinic test cases. ASE and a separate NumPy calculation recovered all 134 coefficient gradients on the 2,446 gear-like sites to within 6.42 × 10⁻¹⁵. A central difference at ±10⁻⁶ Å differed by at most 1.76 × 10⁻⁹.
- The Spark and Mac independently fitted all 32,116,391 hydrogen sites in training and compared penalties on 4,110,125 validation sites using batches of 192 and 157 frames. The small sample retained 497,722 sites. Excluding all copies of the compressed matches removed 894 sites. All four arms selected 10⁻⁷. The [maximum absolute coefficient difference](../reports/hydrogen-replication.json) between hosts was 1.20 × 10⁻⁹ or less. Kept the [Spark coefficients](../weights/hydrogen.json) for evaluation. Paid spend remained zero.
- On [5,110,059 test sites](hydrogen.md#which-part-helped), the 134 coefficients gave a mean vector error of 0.21278 eV/Å versus 0.33561 for pair distances alone. The smaller sample gave 0.21284. Six of the 18 sources favored a zero predictor. On the two MD22 trajectories, angular reduced the error by 27.3% against pair only. The two machines agreed to within 2.5 × 10⁻¹⁴ over 1,464 floating point results.
- Reused the [512 MD22 hydrogen prompts](hydrogen.md#how-much-can-eight-neighbors-tell-us). The new angular control picked the best axis 437 times versus 214 for the force adapter and 367 for the earlier radial fit. Both hosts emitted identical predictions. Added `nanollm hydrogen` and tested projection signs at four fitted settings. In the [damped example](hydrogen.md#try-a-site) it agrees with PBE on the sign but estimates just 0.43 meV released against 35.95 meV.

## 2026-12-21 · Decide how to test feedback before seeing the scheduled winner

- Fixed a [30-policy controller game](feedback.md) on the layout and gain schedule selected by the ongoing design study. Added new validation and test seeds. Include a replay of the control signal learned on calibration, a maximum torque comparison and an exact work balance at the level of each step. The ideal motor may measure both speeds. It cannot prescribe either shaft's motion.
- Implemented [sampled torque and replay](../src/nanollm/transmission/governor.py) with a dedicated [time integrator](../src/nanollm/transmission/governor.c). The Mac and Spark passed the same 19 tests of the drive and controller. Verified the constant-torque limit, literal replay of every feedback decision, signed work and independent Cartesian force calculations on small rotors.
- Checked the [feedback game](../scripts/feedback.py) on both CPUs. Each schedule preserves identical disturbances across controls, and the seeds for fresh installations are disjoint from the layout study. Before selecting any controller, exercised two pitches of the original 198,230-site layout under ordinary and overload commands and a reverse start. Both machines reproduced each constant control and all 840 active readings under literal playback. The largest relative energy imbalance of those active trials was 1.26 × 10⁻⁷.

## 2026-12-21 · Compare small moves during gear motion

- Recovered all 5,008 observations in 2,504 v1 frames. The [moving-contact comparison](contacts.md#what-changed-as-the-gears-turned) contains 4,908 distinct capped fragments. AIREBO and GFN2-xTB agreed on 1,222 of the 3,360 primary moves. Using the AIREBO choice under GFN2-xTB cost an average of 18.00 meV above the best move. Segmenting by contact distance gives 4.04 meV inside 1.65 Å and 23.58 outside.
- Of 24 planned PBE points, 20 converged. Of six complete comparisons, four agreed with GFN2-xTB and none with AIREBO. Both complete compressed sites disagreed with GFN2-xTB. Retained the failed point at geometry 4706 and all three failures at 4846. The separate [sensitivity study](contacts.md#sensitivity-check-after-a-convergence-failure) is ongoing.
- The [Carbon response](hydrogen.md#transfer-to-a-moving-gear) chose toward on all warm primary observations. It matched GFN2-xTB 3,298 times, the same as a constant action. On the unheated subset it chose away on 758 of 960, compared with 960 for GFN2-xTB and zero for the pair fit.
- The first independent package builds differed by 35 bytes. BLAS reduction order changed 10,449 entries in the local axes, projections and distances by at most 3.56 × 10⁻¹⁵. Every question was identical. Kept the originals separately and rebuilt the derived geometry with a fixed summation order. Both hosts emitted identical files and independently regraded 9,822 questions against 29,760 attempted calculations and every parent frame. Read all four tables offline through Hugging Face Datasets. Tested both optional fits and all 128 trajectory segments at two display widths, including the eight PBE checkpoints.
- Both machines verified the same [research index](data.md#what-came-after-v1) covering five supplementary datasets and two experimental adapters. No changes to v1, no uploads or paid compute.
- Implemented the [feedback metrics and replay](../scripts/feedback_results.py). The grader independently recovers work, stored energy changes, motion, throughput, support and the failed checks on all 557 previously reported support trials. On both hosts the deliberately changed readings failed verification.

## 2026-12-21 · Search 4:1 layouts under three commanded loads

- Completed 864 development runs for the [layout game](four-to-one.md#what-survived-development). Reused 54 matching support measurements, for 371,520,000 new steps and 396,288,000 total. Only 111 runs passed. Only one fixed combination passed the first reverse start.
- Each search had a unique policy with the most passes. Keeping the same layout and reducing torque under overload moved the best single design from six to seven passes in nine. Rebuilt both games from the trial table and reproduced the values of 34.09% and 46.32% with a linear program. Started separate validation on 17 cases at 5 fs.
- Reran the local suite with ASE, LAMMPS and the compiled simulation kernels. All 1,036 tests passed.

## 2026-12-21 · Look at the first tooth on a cold reversal

- On the first development reversal with the best single fixed layout, the output rolled back after 0.23 tooth. Ten short on/off profiles at a 1.5 gain cap and six short speed-based cutoffs failed to advance it past a full pitch. These exploratory tests changed when torque was supplied and were confined to a known failure.
- Kept the original gain of 1.4 and changed the starting angle instead. Over six requested pitches, the output advanced 0.14 at zero offset, 3.53 at +0.25 tooth and 3.11 at +0.5. Locked a [new study](four-to-one.md#does-the-angle-at-rest-matter) before calibration. The initial contact energy changed from −0.3502 to −0.2127 eV at +0.25. The primary outcome retains the standard work accounting. A second measure charges the positive change again.
- Confirmed the unshifted two-pitch case against the original constant motor integrator. Both computers passed the independent tests of flywheel inertia, relative rotations, commands and matching. Started the nine-angle calibration.

## 2026-12-21 · Let a CPU read the five proposals

- Built [Cycle Inputs](data.md#start-from-the-prompt-states) on Mac and Spark independently. Both machines emitted the same 12 files, 26,792,662 bytes. The player sees the prompt, gear pair, five GPT-OSS proposals and 50 short measurements for each one, plus the frozen 2,880-component base model state. The five pairs used for training are disjoint from the three in the test set. Full-turn targets remain in a different archive.
- Compared every prompt and menu to Machines and the saved placement run. Verified the BF16 payload of all 14,100,480 entries through the Arrow reader and through Hugging Face Datasets offline. Both machines verified the same 96 research files after adding the new dataset to the [index](../reports/experiments.json).
- Added a [NumPy policy reader](../src/nanollm/gears/cycle_picker.py) for the short and joint readouts. The two hosts passed tests using nonzero synthetic readouts checked against PyTorch and PettingZoo, including rejecting a terminal observation. The fits still require the complete Cycle Play simulation ledger.

## 2026-12-21 · Test a change of proposal policy

- Used the [remaining revision histories](revision.md#prospective-comparison) to reserve 192 further requests and leave 120 untouched by the long tests. Compared six sources of five proposals, all collected before the new cycle policy. The full-cycle grading study is prospective. The short tests were already known.
- Both computers obtained the same ordered 5,760 proposals and independently recovered all short measurements. The self-play reviser had 334 actions in common with the top-five ranking. Under the original short score, 158 of the 192 final placements differed. Both lists had a robust short solution on 34 requests.
- Reconstructed the same schedule from the rotor files and the gear grids. It contains 8,791 different complete motions. The new loader can regrade identical measurements from the two preceding studies. Both machines passed the tests of history, ordering, placement codes and CPU readouts. The six proposal sources share a frozen screening rule independent of language-model confidence.

## 2026-12-21 · Select the 4:1 finalists

- Completed the 76 distinct validation runs in 69,120,000 steps. Only 22 passed. Reconstructed all 864 earlier work balances from CSV, both development games and the [validation decisions](four-to-one.md#what-changed-on-the-next-17-starts). The scheduled search chose 0.50-tooth stagger with gains of 1.4, 1.2 and 1.2. The fixed search kept the 0.46-tooth layout with 1.4 throughout.
- All eight scheduled validation passes were at ordinary load. Neither finalist survived an overload or reversal. Locked the choices, launched the 32-installation test and began the speed-feedback comparison on the selected half-tooth layout.

## 2026-12-21 · Count reduced formulas and element sets

- Reconciled every physical group with [the selected science inputs](formulas.md). Both machines independently produced the same logical CSV with 2,491,925 ordinary formulas and four audit rows. A [lookup](../scripts/formula_counts.py) accepts equivalent atomic ratios and can combine all ratios with the same element set. Its carbon and hydrocarbon force counts recover the 2,073,047 rows of AtomPile Carbon.
- Although 98% of test frames use elements seen together in a training frame, 1,257 of the placement model’s 2,502 science test items cover element sets absent from its own fitting set. The base model scored 379, supervision 602 and self-play 605 on that subset. The three checkpoints and all 24 task and exposure cells matched across hosts.
- Ran five checks on both machines including a deliberately wrong split, the distinction between a formula and a set of elements and a modified digest. The earlier splits, labels, scores and model decisions remain fixed.

## 2026-12-21 · Freeze the starting angle and try extra tracks

- Measured [nine starting angles on nine reverse starts](four-to-one.md#which-starting-angle-survived-calibration) over 38,880,000 steps. The quarter-tooth angle passed three, the unshifted angle one. Selected the quarter tooth, already the primary treatment. Started the 128 test measurements on 32 new installations.
- Implemented [coaxial tracks](../src/nanollm/gears/stack.py) with independent offsets on ideal shafts. Both hosts passed five tests and exactly reproduced their two-track, one-pitch benchmark. Recomputed forces, energy and torque at the first and peak contact from the complete atomic assembly and a sum over isolated meshes. Began a [51-run exploratory comparison](../scripts/stack_screen.py) at 10 fs on three familiar development starts.

## 2026-12-21 · Inspect a formula offline

- Added a [lookup by atomic ratio](../examples/data/formulas.html) to the main [data guide](../examples/data/breakdown.html). Its 75,326 rows cover every one- and two-element formula plus all combinations restricted to H, B, C, N, Si and Ge. The full private copy covers 2,491,929 rows, including four audit rows. It only decompresses a single block per query.
- Built both editions independently on both hosts, yielding identical HTML hashes. Checked reduced formulas, atom order, paging, ranges, reserved examples, empty queries, wrong input, all seven count fields and the element-set totals with a local JavaScript DOM. Verified all 64 blocks in the portable copy and recovered the exact force-labeled carbon total.

## 2026-12-21 · Put a single idler between the small and large gears

- Built the [S8–S16–S32 drive](free-idler.md) and checked torque balance, braking, the sliding support and both contact lists against direct calculations. All 11 mechanical and search tests passed on both hosts.
- Six starting designs failed. One of 12 further short runs passed. All three full-window runs failed. Began screening 7,200 combinations at three loads with the middle angle held fixed.
- The [separate occupation check](contacts.md#sensitivity-check-after-a-convergence-failure) completed 40 Fermi calculations. All eight projected forces agreed with the free-energy slopes within 0.000023 eV/Å. The four opened cases favored moving toward the bushing and the four compressed ones favored moving away. The stricter integer calculation is still in progress.

## 2026-12-21 · Repeat the training measurements independently

- Finished the Mac repeat of 6,714 trajectories in 703,471,859 integration steps. Changing the time step switched over 60 of the 1,414 placement choices on each machine. Changing the computer switched one at 5 fs and three at 2.5 fs.
- Recomputed [all four sets of answers](robust.md#how-often-did-the-two-machines-choose-the-same-answer) and the losses from transferring one choice across settings. Both hosts produced identical CSV files for the 1,414 requests, including 66 sensitive cases. Saved 45,248 full-cycle grades. The training protocol and labels stay fixed.

## 2026-12-21 · Freeze a comparison for the three-gear reducer

- Chose three static criteria and locked [the evaluation](free-idler.md#prospective-test) before ranking the full fields. The 12 screened layouts and one uncut control each have the same five torque settings. The validation installations and final comparison have independent seeds.
- Verified control selection, paired installations, missing minima, failure ordering, stored trial identity and peak contacts on the Mac and Spark. Field collection is still in progress.

## 2026-12-21 · Select feedback candidates

- Finished 279 [development trials](feedback.md#which-controllers-survived-development) and checked the scheduled controls on all nine starts. The two leading feedback rules each passed six starts, covering opposite overloads. None of the 62 reverse trials passed.
- Replayed the controller game against 84 possible triples on the Mac. The three choices matched the Spark. Launched 51 validation measurements on the reserved 17 starts.

## 2026-12-21 · Check whether more tracks help

- Completed the [51 multi-track runs](four-to-one.md#does-sharing-the-torque-across-more-tracks-help) on 22,848,000 steps. Three two-track controls matched the preceding game. All 48 trials with more tracks failed. The four cases under the support limit were stalls on reversal.
- Both computers recovered identical summaries from the original measurements. All 12 tests passed on each, including the energy, angle, support, clearance and pass checks on every row. The full assembly and sum over isolated tracks agreed at the recorded checks within 5 × 10⁻¹⁰.

## 2026-12-21 · Apply the force alignment to the question viewer

- The historical viewer used the original site order. Reprojected 53 ANI-2x test forces and six validation forces from the authors’ matched site indices. Three test answers and one validation answer changed. All questions now agree with the [aligned exam](data.md#try-the-science-questions-in-a-browser). Retained each earlier key for comparison.
- Both hosts generated identical validation and test documents. Checked navigation, source filters, all 4,154 questions, every answer and all 2,502 historical questions in a JavaScript DOM with a native canvas. Original prompts, atomic positions, model choices and probabilities remained identical.

## 2026-12-21 · Compare 13 placements on each of 384 requests

- Recovered all [9,793 motions](robust.md#did-longer-labels-improve-actual-motion) from the measurements on both machines. Replacing short labels improved supervised delivery from 12.48% to 14.15% across three seeds. The difference after league play was +0.15 points with a paired 5th to 95th percentile range from −0.17 to +0.47.
- The best [selection rule](robust.md#which-short-test-predicted-delivery-over-a-full-turn) by mean delivery was the short delivery average, 17.27%, versus 16.75% for the learned rule. The league reward found 63 of the [77 requests](robust.md#did-the-model-propose-a-workable-design) with a proposal passing all four long tests. Adding earlier supervised checkpoints raised the attainable count to 88. All 88 used the same gear pair.
- Verified all choices and measured scores on both computers. The selector now rejects nonfinite inputs before matrix multiplication. No measured choice changed.

## 2026-12-21 · Screen a three-gear drive before releasing the shafts

- Measured 2,672,640 contact poses, then [joined the two contacts](free-idler.md#what-did-the-static-screen-reject) at a shared middle angle. Of 7,200 layouts, 5,566 had a candidate equilibrium at every sampled load and angle. Of those, 1,039 stayed within all four static limits.
- Recomputed the 12 choices on both computers. The motion comparison includes the uncut control and all four middle cuts, including one that never passed the static phase check.

## 2026-12-21 · Give the five-proposal question set an offline interface

- Both computers reproduced the [96 questions](../examples/drive/README.md#pick-one-of-five-on-96-unseen-requests) with no full-turn results in the export. These are the same 480 proposals used for the full-cycle evaluation. Kept the 164 leading zeros intact. All three reference rules gave identical choices to the frozen shortlist.
- Replayed the training example and exported the prompts and picks from a fresh wheel without Torch or the repository. All 26 tests of the commands, games and data readers passed on both computers.

## 2026-12-21 · Select shaft feedback and record three commands

- Recovered the [controller selection](feedback.md#how-did-the-validation-starts-change-the-choice) on the Mac after 51 validation trials. Every controller failed all four reversals. Speed feedback with coefficient 25 at 1 ps passed ten starts, including one overload. The other two passed nine each.
- Stored 13,440 commands at 1 ps. No missing samples required replacement. Both the test and duration studies use their own new starts plus the nominal reference. The first covers 264 trials with four control laws. The second extends three laws over 96 pitches in 36 trials.

## 2026-12-21 · Play one request through every condition

- Added a [practice round](../examples/drive/practice.html) with all 20 measured outcomes from the S8–S8 example. Open one cell to see the actual work, phase, gap and reaction. The initial choice uses only the prompt, the locations and short-test information. Each placement faces the same four conditions.
- The two builds have SHA-256 `ac5a157364d39c93da66f0759d4436f12e615d0866b2d8832d5ce7662de33ee4`. Matched the stored measurements and all five rewards, exercised all 100 combinations of first choice and inspected trial in a JavaScript DOM and checked the separate scorer with constructed outcomes. No reserved test results entered these checks.

## 2026-12-21 · Cover the entire mounting grid

- Recovered all 10,944 v1 moving placement requests. The [Full Turns schedule](full-turns.md) has 3,283,200 grades on 147,072 distinct physical settings. The 4,800 supervised prompts require only 87 additional motions beyond all 75 placements on the 4,800 self-play prompts.
- The remaining 336 requests after the four test panels are uneven across loads and speeds. There are 112 per mesh and one to 30 per cell. Checked every earlier ID and every motion address on the Mac and Spark. Both builds produced the same schedule hash.
- Checked the simulation queue with concurrent workers, resumed it, and verified all 75 codes against the original trial constructors. No paid provider is involved.

## 2026-12-21 · Fix the 75-action GPT-OSS comparison

- Locked [two supervised and four continued policies](full-turns.md#which-part-of-training-benefits-from-longer-runs) with three matched seeds. Each uses all 75 legal choices, the original final GPT-OSS prompt states and a separate output-layer adaptation. The protocol compares short and full feedback, including changing horizon between supervision and self-play.
- The primary measure is mean credited delivery of the first choice, comparing full-cycle league training with its supervised starting point on 336 reserved requests. Reuse the remaining requests as a separate sensitivity analysis. Select the exported member of the three-seed ensemble by validation alone.

## 2026-12-21 · Check the Full Turns inputs

- Recovered 10,944 GPT-OSS prompt states on two machines. The legal action logits and the remaining vocabulary mass reproduce the full log denominator on every request. The compressed [inputs and short labels](full-turns.md#what-information-does-each-player-get) occupy 97,303,015 bytes on the Spark.
- The two hosts agree on 29,548,800 short grades, including 12,074,073 passes. All 36 conditions pass on 38,666 placements covering 3,114 requests. The earlier composite score has tiny rounding differences on 161 placements. They never change the winner.
- Checked the expanded referee on the 25 ordered matches in the five-move example. It returns the same utilities and zero-sum rewards.

## 2026-12-21 · Supervise and play on all 75 placements

- Trained the [short controls](full-turns.md#does-short-self-play-concentrate-on-too-few-moves) on 4,800 supervised and 4,800 self-play prompts using the saved GPT-OSS-120B states. Six fits, 189,120 parameters each, 1,843,200 duels. Verified the weights and recovered the exact 384-request short validation report on both hosts.
- Mean delivery increased from 31.62% to 34.00%. The all-stress count fell from six to one. The ensemble chose code `102` on 307 requests. Keep the locked full-cycle study and the best-possible counts separate from this observation.

## 2026-12-21 · Test torque scheduling on 32 new starts

- Verified all 1,174 [game readings](four-to-one.md#did-the-new-policies-beat-the-reference). The scheduled choice passed 14/32 versus 10/32 for fixed and 16/32 for B at 5 fs. The mean improvement over fixed was 10.67 points, paired interval +0.09 to +21.22. Both policies used 1.4 on ordinary loads, where the scheduled design gained six passes through the layout change.
- At 2.5 fs both finalists kept the same pass sets. B lost two and its score fell below the scheduled choice. No overload passed. The Mac and Spark regenerated identical files and replayed both choices from the CSV alone.

## 2026-12-21 · Compare the electronic treatment on moving contacts

- Repeated the eight moving PBE checks with a [stricter integer solver and 300 K Fermi occupations](contacts.md#do-fractional-occupations-change-the-direction). Checked 64 saved points. Six of 24 strict integer points failed. All 40 thermal points converged, with the free energy slope within 0.000024 eV/Å of the force at all eight midpoints. All six shared decisions agreed.
- The thermal treatment favored toward for the opened contacts and away for the compressed ones. AIREBO agreed once, GFN2-xTB four times. Retained the failures and separate comparison in the diagnostic set. The original dataset is unchanged.

## 2026-12-21 · Check for shortcuts in the new output adapters

- Always choosing `102` beat the original 75-action short league by 0.28 points of mean delivery on validation. Kept that comparison separate from the three constant rules based only on supervision.
- Measured the [effect of the shared prompt direction](full-turns.md#short-feedback-and-the-shared-direction) at three scales with two objectives. Thirty additional fits used 9,216,000 matches. Reducing this component raised the delivery league's all-pass count from one to seven. The corresponding supervised policy had the same seven successes by count and slightly higher mean delivery. Directly prioritizing complete passes gave no further improvement.
- Reproduced all 86,016 validation and test actions from the saved weights on the Mac. Four individual actions over the three splits change if the linear projection is folded into the saved weights before float32 inference. Retain the original calculation order for replay.
## 2026-12-21 · Start the reverse drive from a different angle

- The quarter-tooth start won calibration and passed six of 32 new [reverse installations](four-to-one.md#which-installations-started-and-kept-going) at 5 fs. The original passed two. A higher starting-energy charge changed the shifted result by 0.03 point. Verified all 297 readings and 365,280,000 integration steps on the Mac and recomputed the report on the Spark.
- All four longer checks used starts where both policies already failed. Locked a separate exploratory comparison of three turns on the same 32 installations. Include every failure and reuse measurements only where the entire request matches.
## 2026-12-21 · Retrain from a portable set of Full Turns observations

- Tested the [snapshot-only fitter](full-turns.md#refit-from-the-snapshot) on both hosts with the 36-condition league. The Spark reproduced all six checkpoints and all 48 epoch summaries byte for byte. The Mac produced different weights and changed 44 of 384 validation and 61 of 960 test choices.
- Restoring both sets of weights on the Mac recovered all 2,688 decisions exactly. Recorded hashes and the validation comparison without reading long test results.
## 2026-12-21 · Open the entire grid to other players

- Checked the [PettingZoo game and Gymnasium wrapper](full-turns.md#play-all-75-moves) on both machines. The game reveals a placement's measured outcomes only after both agents act. Checked all 4,800 short self-play requests with two fixed moves against the independent array calculation.
- Tested [the 75-row PEFT export](full-turns.md#export-one-model-for-inference) on short league seed 617. No change of choice on any of the 10,944 prompts. The loader tests on both machines rejected a weight deliberately added outside the allowed vocabulary.
## 2026-12-21 · Publish the v1 research checkpoint

- Published the code in [a clean repository](https://github.com/NTitterton/atompile). Preserved the older work in separate private history. Applied MIT to original code, CC BY 4.0 to new AtomPile contributions and Apache 2.0 to new adapters. Checked upstream license records at 55 Hub revisions, three DOI records including the force alignment source, OC20 and the CAD archive. See [credits](../RELEASE.md#licensing-and-attribution).
- Marked the public [models](https://huggingface.co/nicktitterton/nanollm) and [datasets](https://huggingface.co/datasets/nicktitterton/atompile) as work in progress. Opened all 12 cards anonymously, verified the seven models and four smaller datasets on the server, and started the full parent transfer. Downloaded Preferences and the placement adapter into an empty folder without credentials and compared all 57 files to the original records.

## 2026-12-21 · Verify the full public release

- Completed the 42.85 GB parent and rechecked all 5,469 original files across the 12 [archived snapshots and public branches](../reports/hub-verification.json). The public branches add the license files and revised cards and manifests. Every data table and learned weight matches v1.
- Verified [the streaming examples](../RELEASE.md#stream-a-few-rows-first) anonymously. Read three complete rows per edition and streamed all 12,286 training comparisons for assembly. All 229,923 corrected science test rows in the main stream matched the local files in order and content. Checked the configurations and learned matrices of all seven adapters. The sample reader uses one direct Parquet batch to avoid an intermittent hang when a Mac stops a PyArrow 25 dataset stream early.
- Rebuilt the worked assembly and tooth-cut example from a public checkout. Both sets of coordinates and bonds matched the published examples byte for byte.

## 2026-12-21 · Check placement inference without Torch

- Combined the three seeds of each of nine [placement selectors](full-turns.md#use-the-coordinate-policies-without-torch) from a separate Mac refit on the short measurements. All 12,096 validation and test choices agreed with Torch, both in batches and one request at a time. The largest absolute probability change was below 0.0000023. This checks deployment and uses no test scores.
- Each geometry-only ensemble occupies 58,156 bytes. Each selector that also reads GPT-OSS uses 2,304,800 bytes. The paired seed and input checks passed on Mac and Linux. The Spark will supply the reference training runs.

## 2026-12-21 · Retrain a placement policy from the public measurements

- Ran [geometry self-play](full-turns.md#train-directly-from-the-public-machines-edition) directly from Machines. It reconstructed both training delivery tensors exactly. On the Mac, the saved three-seed policy, 48 epoch summaries and all 1,344 decisions matched the separate training run. The fit took 44 seconds on a single CPU thread and used 1,843,200 matches.
- Repeated the spatial fit with the frozen GPT-OSS states from a temporary input-only Full Turns archive. All 48 summaries, the exported policy and all 1,344 decisions again matched the independent Mac training run. Both checks use short feedback.

## 2026-12-21 · Register the designer and tester comparison

- Locked [a second player that chooses the disturbance](stress-play.md) after the short coordinate trial and before any training of this player. Use the same supervised start in each comparison. Uniform tests, a single learned distribution and a perfect training-set tester provide controls for a player that can target the proposed mount.
- Use the original long-test split and record every treatment before examining full test grades. The primary comparison requires evidence for both resilience and delivery.

## 2026-12-21 · Check the controller against recorded and constant torque

- The [active speed controller](feedback.md#did-live-feedback-improve-the-drive) passed 20 of 32 new starts, the scheduled control 15, the previously recorded sequence 11 and the maximum gain 10. The live gain in credited delivery over the schedule was 13.21 points. Delivery on the 13 common passes fell by 0.47 point. All four failed all eight reverse starts.
- Halving the step preserved all 128 one-turn classifications. Three-turn checks were less stable for two of the controls. Recomputed the analysis on both hosts and checked 633 integrated trials and all three command profiles.

## 2026-12-21 · Freeze the first placement and disturbance policies

- Restored the 27 [short coordinate policies](full-turns.md#did-physical-coordinates-help-on-the-short-validation-panel) on both processors. All 48,384 choices matched. Coordinates alone beat the policies with GPT-OSS states on short validation after supervision. Each form of designer league training reduced the count of choices that survived all 36 tests.
- Trained [24 policies with a second player choosing a test](stress-play.md#did-the-tester-find-the-weak-conditions). The designers sampled 14,745,600 moves over 9,600 updates. Learned opponents made 4,800 updates. A conditional tester found a failure with 76.1% probability on the spatial supervisor's mixed cases, compared with 54.9% under uniform testing.
- Replayed the 43,008 decisions on the Spark. Identical choices on both hosts. Use the registered full-turn comparisons for the primary results.

## 2026-12-21 · Make the seven geometry players usable offline

- Exported all eight designers trained against disturbance testers. The portable predictions recovered the frozen actions on both computers.
- Bundled the seven geometry-only ensembles in the wheel. All 6,720 blind choices agreed with the records. Tested the [single-request command](full-turns.md#ask-a-trained-policy-for-a-physical-placement) and batch output in a fresh directory with no Torch installation.

## 2026-12-21 · Publish the first follow-up data and two placement experiments

- The [new WIP branches](../RELEASE.md#download-the-follow-up-experiments) contain six datasets and two experimental GPT-OSS output adapters. Checked source notices, ownership and the local tables before publication. Kept v1 and its checksums intact.
- With authentication disabled, restored all 96 files (349,304,314 bytes) from their immutable archive revisions. Verified the card changes, license files, names and stored object digests on the public branches. PEFT opened both rank-64 configurations. Their weights matched. Streamed three rows on each dataset branch and matched the local rows field by field.

## 2026-12-21 · Restore the design and disturbance game from public inputs

- Added the [sequential stress game](stress-play.md#play-the-training-game-from-machines-v1) with separate observations, two Gymnasium roles and the PettingZoo AEC interface. The simultaneous design duel can use the same data.
- From the verified Machines archive recovered 25,920,000 short grades across the two fitting partitions without a native build, Torch or a CAD cache. Matched the original pass flags and delivery arrays by digest. Refit the geometry league on the Mac with this reader. All 48 training records, weights and 1,344 choices were unchanged.

## 2026-12-21 · Read the opponent and reproduce its training

- Exported all [four learned challenge policies](stress-play.md#play-against-the-trained-opponent) for CPU readers. Tested all 100,800 combinations of validation or test question and mount, each with 36 test probabilities, on both computers. Used no held-out outcomes.
- Repeated 1,843,200 proposals from the public Machines archive and the released supervised geometry weights. Matched both learned players, their training histories and every frozen choice. A fresh supervised fit on the Mac gave 69 different choices out of 1,344.

## 2026-12-21 · Lock a two-direction design game

- [One motor, two command signs](bidirectional.md) asks for a single layout that can start from the same free seat either way. Compare 81 parallel and 81 opposed layouts in separate games against a mounting adversary.
- Checked the opposed pair by independent contact calculations on the trimmed S8 and S32 parts. At zero phase with centered parking, the nominal torques canceled to within 10⁻¹² eV in the three heights tested. Reserve the 32 fresh installations for the selected builds and orientation controls.

## 2026-12-21 · Reproduce gear experiments from selected tables

- Restored the [gear tables](../RELEASE.md#download-selected-tables) from Hugging Face anonymously. The 13 files took 41,589,219 bytes including credits, the public license notice and both manifests. Rechecked the three rotor libraries, reconstructed the two-shaft and three-shaft fixtures and verified all 5,120 reducer motions without reading the full snapshot.
- Requested seven aligned training questions spanning two shards. The two Parquet files held 50,000 rows. Confirmed that the reader returned only the requested seven.

## 2026-12-21 · Register self-play over a complete search

- The [five-probe policy](five-probes.md) learns which positions to test and which one to recommend. It will receive a terminal reward on its final choice. The primary control freezes the order after the opening and keeps the same final selector.
- Use existing cached GPT-OSS prompt states and the same physical cases as Full Turns. No new GPU time. The 336 reserved requests stay out of training and decision making.

## 2026-12-21 · Give each designer a private history

- Added the six-decision [probe environment](five-probes.md#play-both-roles). The first five moves return only the selected short readings. The last move returns the outcome for the chosen mount and a signed reward.
- Checked PettingZoo, Gymnasium, seeding, rejection of evaluation splits and independence of the two players' histories on both hosts with synthetic rewards. Full-turn training awaits the new fitting measurements.

## 2026-12-21 · Check sampled histories and deployment before fitting

- [The trainer](../src/nanollm/posttrain/probe_policy.py) draws all five moves and the final recommendation. It compares them to a separately sampled rival and scores the same six steps with the supervised reference for the KL penalty.
- On synthetic rewards, the [portable reader](../src/nanollm/gears/probe_picker.py) matched all six Torch distributions in double precision. Changing all measurements outside the five queried actions left the history and probabilities unchanged. Both hosts passed the checks. These are software tests only.

## 2026-12-21 · Check three-gear motion at two step sizes

- Completed 273 [free-idler trials](free-idler.md#what-passed-a-full-output-turn). The selected train passed 9 of 32 new starts at 5 fs and 6 at 2.5 fs. The uncut control exceeded 8 nN on the middle shaft on all 32 starts at both resolutions.
- Cases 6, 16, 19 and 31 passed at both steps. Seven decisions changed, four at the support limit and three at the speed limit. Rebuilt starting, final and peak contact readings from the saved states on the Mac and Spark, then repeated the check using the partial public download.

## 2026-12-21 · Lock the free-idler sensitivity checks

- [Halve the step again and extend the window](free-idler.md#is-the-gain-stable-under-further-refinement). Repeat all 64 one-turn measurements at 1.25 fs. Extend the selected design at every installation to three nominal output turns at 2.5 fs, checking its first third against the one-turn run. Keep the same layout, motor settings and acceptance criteria.

## 2026-12-21 · Save every decision in a five-test search

Added a [reproducible runner](five-probes.md#reproduce-a-search). It binds each supervised or reinforcement learning stage to its own inputs and parent, exports all three seeds, and records both the fixed and adaptive sequences. Checked 18 small demonstration fits with synthetic scores on both hosts, including restoration, tamper detection, short-score tie handling and paired analysis. The real fits await the training rotations. The prospective test remains sealed.

## 2026-12-21 · Resolve a one-step difference in a seated angle

The [bidirectional study](bidirectional.md#checking-a-cold-start) stopped on an exact-equality assertion in the measurement code. Replayed the pair with both positive and negative commands and recovered its exact fused multiply-add result independently. Added a regression test rejecting the adjacent representable values on either side of the two admissible numbers and any nonzero starting velocity. The revised launch audit passed on both hosts. Restarted all 2,916 development trials with an empty run directory. Retained the incomplete earlier run for comparison.

## 2026-12-21 · Put the placement policies on a live simulator

Bundled all six unedited CAD files with the original notice and [wired the policy to fresh integrations](../examples/drive/README.md#test-a-new-mounting-under-load). Verified the six decompressed CAD digests on both machines and checked a two-rotor graph export. A clean installation without Torch replayed the four full turns of a 9,036-atom training example. All 180 new short runs of five alternate placements matched the original pass flags and credited deliveries exactly on the Mac. Checked both players’ initial coordinates against the independently read CAD. The [three examples](../reports/turn-lab.json) include a case where improving short delivery cost the designer a long pass, and an S8–S16 installation where both choices failed. None uses reserved Full Turns grades.

## 2026-12-21 · Compare direction, seating and speed over 144 launches

The [4:1 launch study](starting-speed.md#what-changed-the-outcome) measured 103,680,000 steps at two time steps. At 5 fs the same hardware and gain passed 30 of 36 positive launches and six of 36 negative launches. Starting in motion changed which installations worked but left the total unchanged. The 0.30-tooth phase bound accounted for 24 of 30 negative failures on its own. All 72 grades survived step refinement. Both machines reconstructed the trial table and comparisons from the same records. The installations are repeated development cases.

## 2026-12-21 · Replay the controller at each reading

Started the [launch replay](starting-speed.md#where-does-an-excursion-start) after the phase-only failures. Preserve both the state read by the controller and extrema between readings. Require the same action digest, work, phase, speed and contact summary before accepting a trace. The first replays agree exactly. Both computers passed the sample ordering and interval tests.

## 2026-12-21 · Check what the reserved requests actually hold out

Found 16,056 of 35,046 distinct physical settings in the 336 reserved requests already scheduled by six related experiments. Registered [a second test](disjoint-turns.md) before opening the new grades. Seven options fit every request with no shared long trajectories. A set of 39 requests prevents going to eight. The two hosts independently reconstructed the menu and its feasibility bound and passed all 15 exam tests. The restarted bidirectional trial also recovered all 126 records from the interrupted run exactly.

## 2026-12-21 · Freeze the test menu and check the control archive reader

Recovered all 2,352 short-policy decisions in the seven-way exam identically on the Mac and Spark. On synthetic labels both hosts passed all 28 tests including restricted scoring, hidden histories and full-menu reproduction. Finished and checked all 8,791 scheduled revision motions. Started the 43,665-motion Full Turns test run with 17,499 exact prior measurements available. Proposals are still being trained and the new test scores remain closed.

The [controller archive](starting-speed.md#read-one-control-trajectory) passed both machines’ synthetic checks. Independently recomputed the energy balances, phase limits, support reactions and grades in the first 15 replays from the measurements stored in Parquet.

## 2026-12-21 · Step the actual drive from Gymnasium

Added [live torque control](starting-speed.md#try-a-new-controller) to the 4:1 drive. Each choice advances 1 ps and recomputes contact from the current atomic coordinates. The two speed observations match the archive sensors. The environment can open a dataset containing just the initial parameters, sites and bonds. It has no need for a file of outcomes. The placement and assembly training games remain separate.

The same sequence of 48 deliberately varied commands produced identical values in the live and uninterrupted solvers at all 9,601 states on each CPU. The Mac then recovered all 4,800 reference actions, 960,000 steps and the original phase failure on a complete unloaded negative launch. A clean wheel installation without Torch ran the positive, loaded, at-rest nominal launch from the initial parameters and geometry alone. The 5 fs result passed and recovered the original 80.8326% delivery. These are reproduction checks of one controller on two development starts.

Each assembly includes 72,122 driver sites and 126,108 follower sites. The [new geometry tables](../cards/governor.md#reconstruct-the-assembly) retain four input orientations and a common follower. We verified the rigid rotations, disk clearance, polar moments, translating mass, contact masks and graph degrees. The original CAD edges do not specify bond orders.

## 2026-12-21 · Freeze the complete-cycle selectors before opening the scores

[Cycle Play](../reports/cycle-play.json) contains 4,800 training requests with 96,000 grades. The Spark verified all 27,724 distinct motions, including 2,023 reused under identical settings. We counted 18,425 completed, 9,129 collisions and 170 slips. Both machines reconstructed identical data and [checked all 120,000 ordered matches](../reports/cycle-play-audit.json). The first placement passed all four conditions for 1,136 requests. At least one of the five placements did so on 1,736.

Finished [27 fits](../reports/league-fits.json), including 5,529,600 self-play duels, using short measurements, saved GPT-OSS states or both. The two CPUs independently computed the same [3,456 decisions](../reports/league-choices.json) for 96 held-out questions. The [largest difference](../reports/league-replay.json) across 12,960 probability values was below 10⁻¹⁵. The [exported weights](../reports/league-export.json) and all [3,648 decisions on 192 revision requests](../reports/revision-choices.json) also match exactly. The outcome tables for both comparisons remain closed. The separate 75-option simulation is under way with 28,625 earlier training measurements reusable across 75,897 settings.

## 2026-12-21 · Release Cycle Play and open the two tests

The new [public WIP branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/cycle-play) restores exactly from the [research registry](../reports/hub-experiments.json). Checked all 109 original files across nine follow-up folders on both hosts. Recovered the new branch anonymously, streamed three games and retested both experimental adapters. The old v1 revisions are unchanged.

On [96 questions](robust.md#did-complete-cycle-self-play-help) the joint selector gained 0.54 percentage point of mean credited delivery over the linear predictor (+0.14 to +0.94). Only H16–S16 improved. On [192 separate revision questions](revision.md#did-the-reviser-generate-better-options) replacing the five initial proposals with those of the self-play reviser gained 0.36 point under the same selector (−0.47 to +1.20). Counts are paired within each comparison. The two experiments can share individual trajectories.

The two portable refits on the Mac agreed with the Spark fits on 96 of 96 choices each. Fitted parameter files differed between processors. Both hosts passed the 84 relevant tests. A clean wheel with no Torch reproduced every decision, the primary difference and both interval endpoints. In the live S8–S16 example, the two rules chose different placements and neither passed any full cycle. The 75-option training and test simulations are still running.

## 2026-12-21 · Check every placement in the interactive comparison

The [offline comparison](../examples/drive/cycles.html) includes the training example and all 96 held-out questions. Both hosts recovered the same choices, 1,920 scored readings and summary measures. Exercised all five practice choices and the 20 trial controls on each request, including the work and failure details.

## 2026-12-21 · Extend every reverse start

The [three-turn follow-up](four-to-one.md#did-the-quarter-tooth-advantage-last) removed the one-turn advantage. At 5 fs the original angle passed on one of 32 reverse installations. The quarter-tooth angle passed on none. It still avoided 13 stalls, but every shifted drive that moved exceeded the support limit at some point. At 2.5 fs one shifted installation passed. It had reached 8.202 nN at 5 fs. The two hosts independently recovered the results of all 128 runs, including when support overload first occurred.

## 2026-12-21 · Register an atomic contact comparison

The gain in the five-action game came from H16–S16. Added an [experiment](contact-fields.md) that gives the designer measurements from the atomic interaction field for each possible mounting. Fixed the five sampled phase errors, reductions, fitting budget and controls before training with those inputs. The 75-action simulation continues. Existing scores on other panels and the short tests have already been reported.

## 2026-12-21 · Translate static atomistic fields into placement observations

The Mac and Spark rebuilt [the same compact table](contact-fields.md#use-the-contact-data) from 8,307,000 poses. A reconstruction using only the selected v1 tables also matched. Independent checks recovered the locations for all 820,800 actions from the original settings and the printed menus. Both hosts regenerated all 5,400 values in a sample from the six original CAD files. Started checking the remaining locations from CAD on the Mac at background priority.

## 2026-12-21 · Fit the contact policies on short trials

With the contact projection set to zero, both CPUs verified identical predictions to the coordinate networks. After fitting the projection and the shared network, [short validation](contact-fields.md#did-the-contacts-help-in-short-validation) delivery rose from 33.74% to 41.01% for GPT-OSS self-play. The geometry and contact model reached 42.68% without a language state. It passed every condition on 30 validation requests, down from 35 after supervision. We froze all trained variants. Neither the full-turn fitting nor the reserved evaluations use these validation results to select a model.

## 2026-12-21 · Reproduce the contact model from public files

The [portable runner](contact-fields.md#use-a-trained-contact-policy-on-cpu) now uses a static scan and three fitted policy networks without a model server. The first Mac implementation flipped one close decision. Aligning the linear layers and log-softmax with training restored agreement on all 15,120 decisions across both CPUs. In a clean wheel on S8–S16 both players lost all four tests to collisions. Repeating the full two-stage fit from the public Machines files on the Spark recovered the same weights and all 48 epoch summaries. The independently trained Mac policy agreed on 1,322 of 1,344 decisions.

## 2026-12-21 · Register a fast simulation comparison

The short contact policies saw an interaction summary at stationary poses. The [Fast Turns plan](fast-turns.md) replaces those 60 inputs with 60 estimates from approximate motion on the same field. Cost the 300 approximate trials per prompt separately. Retain the complete, direct simulations for training and grading. Check the errors in the physics as well as the policies' decisions.

## 2026-12-21 · Reproduce Fast Turns and check the force peaks

The Mac and Spark independently reduced the 2.48 GB static fields to the same [5.43 MB table](../examples/drive/fast-turns.parquet) of 151,800 approximate runs. Both recovered all 3,283,200 direct schedule addresses. Recording the positions at peak force preserved every estimated value and decision. On the training games alone, [false rejections](fast-turns.md#why-were-the-estimates-too-pessimistic) outnumbered false passes 17,069 to 2,379. Doubling the number of time steps reduced false rejections by 242. At 12,594 of 15,040 incorrectly rejected support peaks, evaluating the atomic forces directly at that pose gave a reaction within the requested limit. The command `nanollm turns estimate` labels these results as approximate.

## 2026-12-21 · Test the training path with estimated motion

[Rehearsed the complete training loop](fast-turns.md#train-with-estimated-motion) from the public Machines files using approximate motion as input and short direct trials for feedback. Recovered a portable policy and 1,344 unscored choices. In a separate live example on S8–S8 the analytical choice passed none of four direct trials. The short contact policy passed two with 45.40% mean delivery. The verdicts were unchanged at half the time step. The registered training comparison still needs the full-cycle feedback.

## 2026-12-21 · Publish the observation tables

Released [Gear Screens](https://huggingface.co/datasets/nicktitterton/atompile/tree/screens). Both machines built the same 7,560,160 bytes, including the original v1 source hashes and Tom Moore’s CAD notice. Verified every file on the public branch, recovered the archive without credentials and joined an estimated motion with its static readings using the example in the card. Both raw and published tables match the files used by the CPU players. The [research registry](../reports/hub-experiments.json) now has eight datasets and two adapters. The v1 files are unchanged.

## 2026-12-21 · Register an experiment on tooth alignment

Several cold reverse starts reached their largest phase error at roughly the same output angle. That observation comes from the [development traces](starting-speed.md). Registered a [separate comparison](tooth-index.md) that turns one copy of the output gear by whole teeth. Keep the launch, controller and installation unchanged within each pair. Compare a static torque calculation and an adversarial design game on new starts. The earlier studies keep their original measurements and selection rules.

## 2026-12-21 · Compare all 32 rotations of the upper output gear

The selected four-tooth rotation moved the outermost S32 sites a median 0.939 Å from the nearest original site of the same element. However, the [static selection](tooth-index.md#how-far-does-a-whole-tooth-move-the-atoms) depends on overlapping poses, well outside the useful range of the interaction model. Added separate counts of severe overlaps. The choice and all 64 original torque quantiles stayed fixed. Both computers agreed on the entire ranking. The motion protocol keeps this rule as a control.

## 2026-12-21 · Release the controller recordings

All 144 [launches](starting-speed.md) replayed with the original command hashes and measurements. At 5 fs, the 26 negative-command phase failures had a median first crossing at 626.76 ps. Four crossed during the first pitch and six did so after the first requested driver turn. All 26 had both their first violation and maximum error within [one output pitch](tooth-index.md#where-on-the-output-did-the-phase-slip). Five successful reverse launches reached that sector too. This pattern is descriptive.

Released [Governor](https://huggingface.co/datasets/nicktitterton/atompile/tree/governor) with 691,344 readings, 691,200 actions and the CAD geometry. Both hosts built the same 117,635,911 bytes and independently recovered all grades. The [offline view](../examples/large/governor.html) follows both gear contacts on 9,216 recorded poses. The minimum scaled separation agreed with the direct measurements at each pose before rounding. Downloaded and verified the complete [research registry](../reports/hub-research-check.json) without credentials and read three launches with the Hub example. The public branch includes a WIP card, licenses and attribution.

## 2026-12-21 · Register a comparison of training rewards from static measurements

A [training pilot](fast-turns.md#why-change-the-interpolation) with a logarithmic energy scale and force derivatives cut mean delivery error from 14.27 to 6.54 percentage points but made 1,680 more false passes in 96,000 grades. Test whether that tradeoff helps a GPT-OSS policy trained with supervision and self-play on the estimated rewards. Freeze those decisions before joining any new full-cycle test grades. Keep the original training study and export independent.

## 2026-12-21 · Train GPT-OSS on approximate cycle rewards

The first two builds of the [logarithmic interpolation](fast-turns.md#did-the-forecasts-reproduce) disagreed on six of 96,000 training grades. After matching the floating-point operations, both hosts produced identical tables and all 151,800 estimated motions agree. Measured 4,077 false passes and 4,515 false rejections on the original development games. In a fresh wheel, the [analytical choice](../reports/scan-example.json) passed three of four direct trials at both resolutions. It missed the overload in the remaining case.

Trained two matched sets of rank-64 output adapters on the fixed GPT-OSS-120B states using only estimated supervision and estimated self-play rewards. Recovered all 24,192 decisions on both hosts. The two league ensembles disagreed on 453 of 960 test prompts. Wait for the original direct training runs and commitments before scoring these choices.

## 2026-12-21 · Replay a language model update on a laptop

Published [CPU replay](full-turns.md#replay-gpt-oss-on-a-cpu) for the 960 fixed test questions. Independently rebuilt the 18 short and estimated-reward adapters on macOS and Linux. Replaying their updates and the six ensembles matched 23,040 saved decisions on both machines. A fresh wheel without Torch matched the 960 choices of `log.league` and recovered the unmodified base at zero strength. This check uses no test grades.

## 2026-12-21 · Convert compact weights to standard adapters

Added [single-seed PEFT export](full-turns.md#expand-one-checkpoint-for-peft) without Torch. Tested a fresh installation, then loaded all 18 expanded output adapters with PEFT 0.22.0 on both hosts. Every excluded logit stayed fixed. Both hosts recovered 17,280 of 17,280 recorded decisions. The [report](../reports/peft-replay.json) records the portable file digests and the per-model errors against the compact controls. This check covers the output layer only.

## 2026-12-21 · Prepare the full comparison for distribution

Extended the [Full Turns exporter](full-turns.md#export-one-model-for-inference) to carry the compact controls alongside a single PEFT model. Check that the selected control recreates both standard PEFT files byte for byte and that the three compact files appear only in this experiment. Verified this path using a previous short fit on both hosts. Direct full-cycle simulations are still running.

## 2026-12-21 · A right-angle drive on fixed nanotube supports

Recovered a separate [10,092-atom assembly](bevel.md) with both bearings in the original drawing. The first fast pilots at the CAD position stopped for close contact. The slower 1.375 Å outward adjustment gave a promising bidirectional reference. Verified the two periodic support curves, direct gear forces, torques and integration prefixes on both hosts. The commanded input can hide high instantaneous torque requirements. Record these alongside the work and clearance checks.

Fixed the [bevel game](../configs/bevel.json) after the pilots and before the 2,592-design study. Both directions share one atomic installation. Compare with the pilot choice on separate installation errors, speeds and loads. Use extra launches from rest, finer time steps and sustained operation to test the limits of any improvement.

## 2026-12-21 · Start the right-angle design comparison

Started the [development panel](bevel.md#reproduce-the-design-game). One physical integration covers 32 input bearing angles. The drive follows the prescribed path and the opposite support lies outside the force cutoff. For a cold negative and a warm positive pilot, independently rotating the drive tube before integration left every output angle, speed and load work value unchanged. Recomputing its forces and input work reproduced both full traces within 3 × 10⁻¹² in simulation units.

## 2026-12-21 · Compare the reference position with the raised bevel assembly

[All 16 launches](bevel.md#did-the-pilot-survive-a-smaller-time-step) agreed in classification at 10 and 5 fs. The drawing stopped for close contact in both directions at both loads. Design 1280 delivered 86.42% and 84.62% at 810 pN nm and 36 ps per pitch but exceeded the guide and mesh limits at the faster setting. Both hosts recovered the scores from the archive. The new [CPU command](bevel.md#run-a-launch-on-a-cpu) reproduced both reference summaries in a fresh wheel and saved the structure, bonds, axis locations, trace and work data.

## 2026-12-21 · Trace load through the corner

Reintegrated eight 5 fs launches. Checked their outcomes, loads, peak torque and work against the diagnostic archive. The [offline comparison](../examples/bevel/drive.html) keeps 12,121 views including five extrema per launch. A cold reversed run reconstructed all 10,092 sites within 0.00087 Å at its launch, endpoint and minimum gap using the display precision. The [guide](bevel.md#inspect-eight-launches-offline) describes both cuts through the nanotube bearings and the limits of prescribed velocity. The CLI now creates a replay for each new design, including an overlap at the starting pose.

## 2026-12-21 · Specify the paired bearing report

Locked the [paired analysis](bevel.md#compare-the-selected-installation-with-the-controls) while collecting development launches. The tests use controlled scores and the original 16 pilot launches. Both hosts reproduced the primary bootstrap on synthetic differences, handled coincident controls and detected a change in the output when resetting only the input bearing.

## 2026-12-21 · Check the 4:1 control on a second CPU

Replayed a nominal 10 fs development launch on the Spark. Both hosts reached their largest absolute tracking error at step 12,574. Both classified the drive the same way. Delivery differed by less than 4 × 10⁻¹⁴, while the binary trajectory hashes differed. [Keep a single saved selection](tooth-index.md#resume-on-another-computer) across hosts and run both time horizons together on the same numerical build.

## 2026-12-21 · Register the finite-torque corner test

Explored a [bounded motor](bevel-motor.md) on the nominal right-angle installation. Steady torque at the specified load stalled. Adjusting the control or adding ideal inertia improved travel. Locked the five control settings and a fresh [32-installation comparison](../configs/bevel-motor.json) after the pilot launches. Both CPU builds passed the independent contact check on four short prefixes. The main outcome is the fraction passing in both directions at the target travel and rate.

## 2026-12-21 · Recover a turn with finite torque

Ran all [ten nominal examples](bevel-motor.md#what-happened-at-the-pilot-mounting) on both hosts at 5 fs. On the reference mounting, steady nominal torque moved the output just 3.46% of a turn forward and 0.51% backward. A speed controller capped at three times the load recovered 101.16% and 100.98% of a turn and passed the mechanical checks without extra inertia. The largest cross-host difference in fractional travel was below 6 × 10⁻¹⁵. One fresh CPU wheel also recovered the feedback pair. The [replay](../examples/bevel/motor.html) keeps all changes in applied torque. These are exploratory examples used to select the control settings.

## 2026-12-21 · Fix the bounded-motor comparison before testing

Added an [analysis of matched launches](bevel-motor.md#reproduce-the-measurements) for the five controls, including torque saturation, travel, stored energy and step-size sensitivity. Both machines recovered a known paired change, interval and counts on synthetic results. These checks used only synthetic values and the ten nominal examples.

## 2026-12-21 · Test a fresh checkout

An export of the public Git tree found two tests reading the research copy of `reference.parquet`. Both now build a private reference from the same bundled S8 rotor as the live command. Repeated the twelve affected checks on each computer and verified all 75 predicted positions against CAD. The fresh environment passed 1,303 checks and skipped 89 with additional requirements. Running [the two interpolation rules](fast-turns.md#inspect-a-case-where-the-support-load-matters) from an empty directory reproduced 0 and 3 passes out of 4.

## 2026-12-21 · Identify repeated right-angle settings

The [physical grouping check](bevel.md#read-the-bearing-game-as-data) found 72 training paths scheduled twice. Keep both choices in the game and compare repeated measurements field by field during the dataset audit. A local preview including 16 prescribed launches and ten motor examples opened through the Hugging Face reader in all six configurations. Both hosts recovered the nominal gear positions, an additional offset pose, and the original records from the tables. The complete data still require both studies.

## 2026-12-21 · Count feasible full-turn validation requests

The Spark integrated 1,518,937,924 steps on 27,510 settings. The Mac rebuilt all 115,200 grades from the archived validation readings. A [constraint analysis](full-turns.md#where-is-the-grid-too-restrictive) using both the local cache and the portable tables agreed with the Spark. A single placement can pass all four conditions in 89 of 384 requests. Even allowing a different placement per condition adds only 35 requests. All 89 feasible requests involve B8–S8. The frozen training and selection protocols are unchanged.

## 2026-12-21 · Shortlist right-angle assemblies

Both processors recovered the same seven builds from [31,104 scores](bevel.md#which-designs-survived-training). The tables also reproduced the original archive and all 2,304 repeated installed launches matched exactly across drawings and mounting errors. Builds 1789 and 1885 shared shaft extensions and tube positions, differing in lateral placement by 0.25 Å. They led on mean score and worst tester respectively. Both passed every training launch.

## 2026-12-21 · Rebuild every contact summary from CAD

Starting with the six rotor drawings, the [exhaustive check](contact-fields.md#rebuild-from-the-raw-fields-or-cad) evaluated 8,307,000 poses over ten gear pairs. All 585,000 stored values agreed at six decimal places, including the contacts later used for fast estimates. This verifies the reduction from the rigid geometry. The estimates still approximate the forces between sampled angles.

## 2026-12-21 · Freeze the right-angle build

[Build 1858](bevel.md#which-installation-goes-forward) led the other six candidates after 168 validation launches. The original pilot met the limits in both directions on ten installations. Each alternative did so on eleven. Both hosts reproduced the selected build. The test compares 1858 with 1280, 1789 and 1856 on the same 32 installations at both step sizes.

## 2026-12-21 · Carry the chosen build into torque control

With the ideal motor on the nominal launch at 36 ps per tooth and 810 pN nm, build 1858 passed both directions at both 10 and 5 fs. At 5 fs the predicted work fractions were 91.23% and 91.60%. Registered [a separate test](bevel-motor.md#does-the-chosen-mounting-still-help-with-a-smaller-motor) across four designs under bounded torque. The 512 additional launches have a fixed schedule of at most 38,530,000 steps. The test for the paired gain and controller interaction uses synthetic results.

## 2026-12-21 · Select a common layout for both signs

The Mac and Spark agreed on the [bidirectional selection](bidirectional.md#which-layouts-reach-the-test). A parallel build with span 121.25 Å, height 6 Å, half-pitch stagger and a +0.25-pitch parked offset won. Keep the best opposed build and each layout with only its orientation changed. The final comparison uses minimum credited delivery over the two commands at each installation.

## 2026-12-21 · Check the free idler at finer resolution and longer duration

[Layout 6](free-idler.md#which-results-held-up) passed ten of 32 one-turn tests at 1.25 fs. Three cases passed all three resolutions. Repeating to three turns at 2.5 fs left the total pass count at six, with five gains and five losses. Only case 19 passed every check. Both hosts reconstructed the complete graded archive and checked the saved peak contacts.

## 2026-12-21 · Recheck the right-angle support game

Selected design 1858 passed both signs of [all 32 new installations](bevel.md#did-the-selected-machine-improve-on-fresh-installations) at both 5 and 10 fs. Relative to the pilot, the mean paired service gain was 32.42 percentage points with a 90% interval from 22.98 to 42.24. The Mac and Spark recovered the same 608 grades and paired estimates. On the first eight installations the selected build passed 16 of 16 three-turn launches and 15 of 16 cold starts. Refining the single cold failure to 1.25 fs left it over the force limit.

[Compare the builds](../examples/bevel/selected.html) at the exact recorded times of all extrema on the first two installations. The checks covered 18,825 synchronized frames across twelve replayed launches. All three replays worked at both tested widths, including changes of direction, camera and measured quantity.

## 2026-12-21 · Register a matched force comparison

At a single diagnostic peak on the 10,092-site assembly, the static reaction fell from 6.09 to 0.43 nN under AIREBO minimization. The rim angles moved by up to 0.48°. Both systems checked the unrelaxed force against independent atom sums. The [comparison plan](bevel-flex.md) keeps the gear angles fixed across the three builds, accounts for two boundary choices and separates the cold failure from the installation estimates.

## 2026-12-21 · Test sharing one starting structure

A [three-state preview](bevel-flex.md#read-the-contact-pairs) kept one starting pose and both constrained minima. Across 90,828 components the largest force difference from a second LAMMPS build was below 1.71 × 10⁻¹⁰ eV/Å. Only the earlier diagnostic went into this preview. All four tables opened in streaming mode. The tests cover changed coordinates, an excluded installation, two support conditions and a pair spanning two files.

## 2026-12-21 · Lock a whole-tooth rotation

The two builds of the [whole-tooth comparison](tooth-index.md#which-teeth-go-into-the-test) agreed on all three roles after 576 development and 102 validation launches. Register 9 led the training game. Register 3 led validation, passing forward on eight installations and reverse on nine but both on only three. Compare it to 0 and 4 at both time steps without using the later outcomes for selection.

## 2026-12-21 · Replay the bearing game in PettingZoo

[One hidden installation](bevel.md#play-the-bearing-game) now supplies rewards for both players. The alternate mode averages the six possible results. Checked all 31,104 training scores against the archived launches on both hosts. A fresh wheel recovered the average strategies' 0.01616 gap and reproduced the example draw. Both hosts passed the parallel API and seeding tests.

## 2026-12-21 · Register joint motor and shaft design

Registered the [2× motor study](bevel-control.md) before measuring the randomized finite-torque cases. The two learners see the same 5,184 training launches, get four validation slots each and use separate installations for testing. Build 1858 with gain 5 and bias 1.25 is the baseline. The initial tests checked the 96 distinct installations, the game on artificial rewards, duplicate programs and continuation hashes.

## 2026-12-21 · Recompute the locations of peak force

Both hosts verified [129 recorded poses](bevel-flex.md#which-peaks-were-recorded). Of 128 warm launches, 113 reached peak net mesh force in the first 10 ps. The pilot's largest peak was 10.798 nN and the selected build's was 7.892 nN. Started the comparison of two supports at each fixed pose. Added a separate analysis of the four-launch torque experiment and checked the treatment of programs that serve several roles.

## 2026-12-21 · Check the motor game reader

The [PettingZoo interface](bevel-control.md#play-a-training-round) opens only the three training tables. Verified this by removing the other files from a test download. The 13 interface, scoring and reader tests passed on both systems. A fresh wheel replayed the original bearing strategies and ran a motor game with artificial scores. Both systems also rehearsed all five phases of the new export in disposable directories, with synthetic outcomes. No artificial measurements enter the experiment.

## 2026-12-21 · Compare submitted answers before opening full-turn outcomes

Verified 201,600 [short and interpolated submissions](full-turns.md#recover-a-committed-entry) on the large menu and 20,160 on the smaller one. The 210 large-menu columns included 173 distinct answer vectors. The small menu had 60 distinct vectors. Added a check of shared controls across experiments and an exporter for the exact submitted codes. This compares the choices alone.

## 2026-12-21 · Check all validation placements

Verified [all 28,800 displayed positions](full-turns.md#inspect-the-75-possible-mountings) from 115,200 validation grades. The JavaScript work means and pass counts matched the full-precision arrays exactly. Tested all 75 cells on the opening brief, keyboard movement, matching players, switches of method and request, and wraparound in the request order. In a separate fresh checkout of the preceding release, 1,338 tests passed and 92 skipped, including checks that require local data or future results.

## 2026-12-21 · Reproduce the 4:1 games from paired observations

Read [only the 1,746 training pairs](bidirectional.md#play-from-the-paired-launches) in a temporary export after removing every other shard. On each host the two players in each of the three games recovered both stored strategies within 10⁻¹⁰ after 16,384 rounds. Nine rows repeated the reference configuration across studies. The combined training panel had 193 distinct builds. Verified 30 tests of the studies and reader on the first computer, with three final checks waiting for complete measurements. The second computer passed all six available reader tests. The final export requires the test and extended durations.

## 2026-12-21 · Freeze the full-turn fits and controls

Verified 75,897 training motions spanning 4,237,678,189 integration steps. Both hosts recovered identical pass counts, 2.88 million full-turn checks and limits. Trained the [longer-horizon policies](full-turns.md#what-changed-with-full-turn-training), including the 12 remaining GPT-OSS fits. Validation chose `full.league.8029` for deployment. Both machines agreed on every validation and test choice compared between the main, variation, coordinate, stress, contact and interpolation methods. Further tests of the independent numerical readers and the five-call policies precede grading. The reserved scores remain unopened.

## 2026-12-21 · Export the full-turn model and audit numerical ties

The two independently built [PEFT packages](../reports/turn-export.json) matched. The conversion preserved the selected model’s first choice on all 10,944 recorded prompts. The compact CPU reader reproduced all 38,400 choices across 30 individuals and ten ensembles. Running PEFT on both computers independently reproduced the 28,800 individual choices. A fresh wheel without Torch matched all 960 deployment choices, expanded the exact PEFT files and loaded all 20 geometry and contact policies and eight learned testers.

Kept the original submissions for the [two numerical near ties](full-turns.md#when-does-precision-change-a-choice). The full-turn CPU update now uses the working precision of the original projection. Both machines recovered all native probabilities from the stored coordinate networks. In the standalone NumPy comparison, one hidden-state control differed on one proposal. All geometry and contact policies bundled for fresh use reproduced the original moves. Reran the short export checks with unchanged weights and predictions. The updated checks passed 72 tests on the Mac and 67 on the Spark with five skips.

## 2026-12-21 · Seal all Full Turns decisions

Completed 18 [five-proposal fits](five-probes.md) over 2,073,600 searches, including 921,600 training duels. Verified the six sets of weights from the individual checkpoints. The search players made 64,512 adaptive and fixed searches in validation and test, using 11,612,160 short-table lookups. Both computers produced the same uncompressed [32,256 records](../reports/probe-choices.json). They also agreed on all 8,400 submissions generated by the separate [seven-option script](../reports/disjoint-choices.json).

Before grading, both computers verified the [complete roster](../reports/turn-entries.json). On 960 requests there are 599 entries and 512 distinct vectors of moves. On the separate seven-option task there are 145 entries and 141 distinct vectors across 336 requests. Repeated entries include shared controls. Validation fixed `full.league.8029` as the individual GPT-OSS deployment candidate. All 37 checks of the releases, simulator, search and submission reader passed independently on each machine.

## 2026-12-21 · Score Full Turns after publishing the decisions

Published [the fixed entries](https://github.com/NTitterton/atompile/tree/979e5ce4968827a10b7f582ea5446c7cda53b25e) before grading the remaining panel. Verified 43,665 test trajectories and 3,209,556,017 steps. The Mac and Spark produced identical reports in all eight studies. The [primary comparison](full-turns.md#what-did-full-turn-self-play-improve) gained 0.75 percentage points of credited delivery but lost two complete passes on 336 reserved requests. The [seven-option check](disjoint-turns.md#did-the-gain-survive-removing-repeated-trajectories) gained 1.98 points with no repeats of earlier trajectories. The v1 attention adapter remains ahead of the new output-only ensemble on the full menu.

Two independent 34-file [Full Turns builds](../reports/full-turns.json) matched at 132,875,019 bytes. Both hosts [reconstructed](../reports/full-audit.json) all 3,283,200 grades from the exported 147,072 trajectories. Every split opened in the dataset reader. The stationary scan fits verified from that snapshot. Rebuilding the conditional geometry tester from supervision reproduced the designer, tester and every training epoch, with zero changes in 1,344 submitted choices.

Both hosts passed 56 checks of the tournament, tables and score reader. A fresh installation with no Torch reproduced the primary scores and checked every line of both trial exports. On a new S8–S8 request the five-proposal player chose `121` after `001`, `101`, `111`, `011` and `121`. The direct motion model chose `131`. Both passed three of four conditions. The closer, overloaded case exceeded the support limit for each.

## 2026-12-21 · Compare information, opponents and search budgets

On the [336 reserved requests](full-turns.md#did-the-physical-positions-help-on-the-reserved-requests), the GPT-OSS league with physical coordinates trailed the same league with grid indices. [Static contacts](contact-fields.md#did-the-contact-at-the-proposed-position-matter) raised the physical selector's credited delivery from 13.54% to 19.38%. [Approximate motion](fast-turns.md#did-the-approximations-help-the-policy) raised it further to 20.87%. Neither result demonstrates that self-play was necessary. A supervised motion model reached 21.00%.

The [adversarial tester](stress-play.md#did-the-learned-tester-improve-the-final-design) missed the predeclared thresholds for a joint gain. [Adapting the five proposals](five-probes.md#did-adapting-the-experiments-improve-the-result) gave no clear advantage to the joint league over naming all five before testing. Both findings hold within a grid that limited complete passes to 101 of 336 requests.

## 2026-12-21 · Inspect every first proposal

Compared [26 players](../examples/drive/turns.html) side by side. Generated the same comparison independently on the two hosts and from the standalone Full Turns package. The offline reader recovered all 72,000 mean deliveries without rounding error and all 55,485 passes in 288,000 condition records. Exercised the two panels, policy controls, navigation and placement selection in a local DOM test. The initial comparison matches the paired result before rounding.

## 2026-12-21 · Publish the full-turn data and output adapter

Published [Full Turns](https://huggingface.co/datasets/nicktitterton/atompile/tree/full-turns) and [the selected GPT-OSS adapter](https://huggingface.co/nicktitterton/nanollm/tree/full-head) as separate WIP branches. Both cards describe the test results. The adapter branch also includes the 30 compact weight sets. The v1 placement model stays on the main branch.

Recovered the two exact archives with authentication disabled. All 13 follow-up archives now verify at 184 files and 699,727,155 bytes. Tested streaming the first three Full Turns training requests with the datasets library. PEFT loaded all three follow-up configurations and the anonymous weight downloads matched. The 31 release, integrity, tournament package and restore tests passed on both hosts.

## 2026-12-22 · Play the language and motion policies on CPU

Packaged the three [GPT-OSS and motion selectors](fast-turns.md#try-the-language-and-motion-model) and a recorder for one printed observation. All 11,520 choices matched the sealed predictions across seeds and ensembles on both hosts. The installed wheel scored the motion model trained on mean delivery at 19.81%, with 197 complete passes across all 960 test requests. The full-cycle language league scored 14.94% with 124 complete passes. This comparison gives only the first player the approximate motion of every candidate.

Recomputed the 72,000 native placement logits from the frozen states and checked the exact prompts for requests 10 and 14 by running the center trial from the atomic coordinates. On the Spark CPU, applying the checkpoint’s full 201,088-row output matrix to those two saved states also reproduced the other tokens’ maximum and log partition. Export and replay work from a clean wheel. A new CUDA forward pass through the recorder remains untested. The original GPU service is running. Paid compute remains $0.

## 2026-12-22 · Put a finite motor on the right-angle gears

Verified the [506 reference launches](bevel-motor.md#how-often-did-the-reference-drive-meet-the-target) and [512 additional launches](bevel-motor.md#which-builds-worked-under-finite-torque). With a torque cap of three times the load, feedback took build 1280 from zero of 32 to 30 of 32 paired passes against a fixed 1.25× command. Under feedback, 1858 reached 32. The difference of two installations has a 90% paired interval including zero. Two control builds also passed all 32. Fixed bias failed on every build. With a tighter 2× cap on 1280 the paired count fell to five. The separate [joint control study](bevel-control.md) was registered before these results.

Halving the step changed no verdict on either panel. Both main designs held up over three warm turns in all eight installations tried. Each failed on two cold installations, with no overlap in those failures. Prescribed speed and bounded torque have separate installation sets. These are simulations with ideal supports and a viscous load.

Both hosts recovered the same [archive](../reports/bevel-dataset.json) and [audit](../reports/bevel-audit.json). Opening the training game from that archive reproduced the complete 2,592 × 15 payoff matrix. Recovered initial 10,092-site structures from each of the bearings, motors and transfer tables. The datasets library opened every split. Paid compute remains $0.

## 2026-12-22 · Share the right-angle study

Published [Bevel](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel) with its work-in-progress notice and attribution. Restored the original archive with no authentication, opened the bearing game again from those public tables and checked the three kinds of launch geometry. Streaming the first three training records worked. The 14 follow-up archives now contain 224 verified files, totaling 704,178,730 bytes. All 31 restore and release checks passed on each host.

## 2026-12-22 · Register joint mounting and tooth selection

Pooled 48 lists of edit suggestions from the earlier assembly adapter. The two archived v1 files reproduce the [menu](../reports/joint-menu.json). The [new protocol](joint-design.md) uses S8–H16 because only one of its 320 earlier requests had a common passing position for the intact pair. Keep the first-stage placement selector fixed. Compare seven edits plus the intact pair to an equal set of side-matched controls, train on new installation errors and freeze decisions before measuring test returns.

Started stationary contact scans on the Spark CPU. The menu, coordinate, force, file integrity and worker tests passed on both hosts. This is a planned comparison. There are no results on the new operating errors yet.

## 2026-12-22 · Repeat two opposing choices and start the numerical check

An independent installed wheel repeated 32 full-turn trajectories on [requests 10 and 14](fast-turns.md#did-the-two-examples-reproduce). The verdicts matched at 5 and 2.5 fs. The initial cross-platform tolerance of 0.00001 for the mean credited fraction failed on one placement with a difference of 0.000233. A failed trial in the second example changed its peak reaction by 17.16 nN with step refinement.

Launched a [wider check](fast-turns.md#check-the-numerical-sensitivity) on all 112 reserved H16–S16 requests with eight committed policies. It includes request 14. Do not treat this sensitivity check as a fresh generalization study. The published Full Turns grades stay fixed.

## 2026-12-22 · Verify the joint design measurements

Implemented the [forecast and launch checks](joint-design.md#rebuild-the-candidate-lists). Synthetic banks used copies of the intact measurements to exercise the 227,700-row schema, original coordinate lookup, missing values and model inputs. The tests cover the two edit sets, new installation offsets, decision locks, control swaps and regrading. Ten forecast and trial tests passed on each host.

Replayed the known [S8–H16 fixture](synthesis.md#replay-two-installed-machines) through the new wrapper at 5 fs with its original nominal settings. On both processors the intact pair failed clearance and support at 10.79 nN. The most frequently suggested edit passed at 4.54 nN with 62.23% work delivered. That example came from the earlier study. It is excluded from the joint test cohort.

## 2026-12-22 · Check the designer and tester before measuring returns

Added the [two-player policy-gradient trainer](joint-design.md#reproduce-the-chooser-training) and portable NumPy inference. Five tests on both hosts checked action order, opponent history, rewards, held-out selection and weight restoration with synthetic feedback. A longer synthetic exercise ran one seed across all configured update steps. It used the recorded prompt states, replicated the intact motion table and substituted random rewards. No result from that exercise measures mechanical improvement. Real training awaits direct outcomes on the new assemblies.

## 2026-12-22 · Compare two measurements of the intact gears

Checked all 73,382,400 float32 readings on the intact pair against AtomPile v1. The [same 42 differences](joint-design.md#did-the-original-contacts-repeat) and their downstream effects were recovered on both hosts. The policy changed one validation placement, with no changes in estimated passes or credited work. Keep the registered v1 intact inputs and expose every new raw measurement separately.

The edited-field package prototype reconstructed the first 25 arrays byte for byte. A second implementation using atomic neighbor lists agreed on the 75 sampled poses. The [paired comparison code](joint-design.md#compare-the-frozen-decisions) was exercised on synthetic data. Both sets of tests passed on both hosts. The other 14 measurements are still running.

## 2026-12-22 · Qualify five mounting and feedback programs

The Spark completed the [5,184 signed training launches](bevel-control.md#which-designs-qualified) under the twice-load torque cap. Both computers reconstructed the same two shortlists from the archive. All five programs used gain 10, twice the baseline, and qualified at every training installation. The game advanced 59 as its fourth choice and the mean advanced 41. The three other choices were identical. Fixed this selection before comparing them on validation.

## 2026-12-22 · Exercise the joint game interfaces

The [simultaneous game and Gymnasium wrapper](joint-design.md#play-the-joint-design-game) passed on both computers with synthetic feedback. All 34 joint experiment and edited-field tests passed on each. A local fixture with the 160 training prompts, duplicated intact forecasts, dummy labels and all 16 real drawings opened with the Datasets streaming reader. Renamed the reference program's split indicator to `field_split` to distinguish the grouping of stationary measurements from the location of the shared drawing.

Replayed the known edited [S8–H16 example](synthesis.md#replay-two-installed-machines) on the Mac under the four standard stresses without the new installation errors. The first archive conversion caught a mismatch between the original gear name and the longer name that encodes the cut. Preserving the complete name recovered all four launch records after writing and reading Parquet, including the failure lists, elapsed time in ps and energy budget. The records span 522,000 integration steps. This is a format check, separate from the new training and evaluation launches.

## 2026-12-22 · Check the training game outside the checkout

Added the joint edit menu and protocol to the wheel assets. Built the wheel from a clean copy of the public tree with the two new bundle entries. In a new environment with the RL extra, loaded all 16 rotor drawings from the synthetic data fixture, recovered both 160 × 8 × 4 payoff tensors and played both menus through PettingZoo and Gymnasium. The process ran from an empty directory without loading Torch.

## 2026-12-22 · Freeze two different limited-torque programs

All 320 [validation launches](bevel-control.md#which-programs-go-to-the-test) passed. The game selected program 59 and the mean designer selected 14, separated by under 0.006 percentage points in the qualification score. Verified the selections independently from the 5 fs archive before the 64-installation test. The four controls are 40, 58, 41 and 81.

## 2026-12-22 · Register flexible motor launches

Use the [selected programs and controls](bevel-launch.md) for 40 short launches at the CAD starting angle. Both end groups respond to finite torque while the teeth and part of each bearing can move. Freeze the speed comparison before reading the test measurements for the limited-torque study. Nine tests passed on both hosts, including an analytic work check, a synthetic restart and two actual AIREBO steps. A 100-call force benchmark on the 10,092-site assembly took 0.15 s per call on the Spark and 0.18 s on the Mac. The planned 9 ps duration is only a quarter of a tooth pitch.

## 2026-12-22 · Check both end motions independently

Added a [trajectory audit](bevel-launch.md#check-the-energy-and-speed-records) for the flexible motor comparison. It checks position and velocity constraints, every angular impulse, the timing of feedback, all three work quantities and the transitions from heating to motion. The two hosts passed the same 13 integrator and audit tests. A synthetic five-program panel checked sign pairing and the exclusion of the terminal command. No flexible-drive scores have entered model or controller selection.

## 2026-12-22 · Test a whole-tooth change in the 4:1 reducer

Finished the [register comparison](tooth-index.md#what-changed-on-32-fresh-installations) over 1,126 launches and 1,203,840,000 steps. Both computers recovered the grades and the contact audit. Register 3 raised simultaneous forward and reverse passes from 1 to 7 out of 32. Register 4 from the static rule reached 6. Reversing benefited more than forward motion, which lost nine passes. The lower of the two credited deliveries rose by 15.01 percentage points over the original, but on the single common success it fell by 0.50.

All 31 over-limit phase peaks stayed in the same sector. Halving the time step changed no pass decision. In the longer comparison a previously successful installation failed a support check while another recovered in speed. None passed both directions across both durations.

## 2026-12-22 · Test the mobile launch data format

A short synthetic heating and motion pair passed through [the Bevel Launch reader](bevel-launch.md#follow-one-shaft-through-the-frames). The reader recovered Cartesian states, per-step traces and the order of the restart blocks, and rejected altered checksums. A separate test checked the 435 sites at each end, 112 fixed anchors and 9,110 free atoms. The data format tests passed on both machines. The package will require the full force replay.

## 2026-12-22 · Compare information budgets

The [research design](../project-design.md#what-can-the-designer-see-before-committing) now separates a single central trial, a field at every candidate and five direct probes. On the same 336 requests the contact and approximate motion inputs produced larger observed changes than switching from supervision to league play on the motion features. The comparison uses the previously published choices. Also linked the distinct-trajectory check and the [mechanical controls](../project-design.md#which-mechanical-gains-survive-a-change-of-conditions).

## 2026-12-22 · Register a check on all 15 proposals

Added a [screening diagnostic](joint-design.md#check-the-screen-before-trusting-it) for the upcoming S8–H16 tests. Compare the entire estimated grid with the first-stage proposals before opening any measured outcomes. On the final panel include the designs that the learner declines. Check whether a predicted four-condition success belongs to the same assembly as the observed one. Both hosts passed the synthetic sign and membership checks and the lookup test on intact grids.

## 2026-12-22 · Commit the 4,800 proposals

Finished 1,125 [contact arrays](../reports/joint-scans.json) and the [motion estimates](joint-design.md#what-did-the-approximation-predict) for the S8–H16 edits. Both machines reconstructed every first-stage choice and the complete screening table before measuring new installations. Cut 59 on the follower was the only edit with a predicted four-pass solution. Among the 112 reserved requests the screen found seven opportunities, six retained by the mounting selector. These predictions will be compared with direct launches under fresh errors. The menu and comparison rules stay fixed.

## 2026-12-22 · Release Edited Fields

Released [Edited Fields](joint-design.md#read-the-edited-atom-positions) on [Hugging Face](https://huggingface.co/datasets/nicktitterton/atompile/tree/edited-fields). Both hosts checked all 137,592,000 stationary poses. The Mac recovered the 1,125 original arrays, repeated contact sums at 3,375 poses and reproduced the forecasts from those arrays. Of the entire grid, 25.57% lies below the 0.5 Å distance floor used in the interaction. Retain the clearance columns for filtering.

Restored all 15 post-v1 experiments with authentication off and checked the 286 files against the local archives. The first three publicly streamed field rows matched exactly. The 88.5 MB example reproduced one energy by a neighbor search over the published atomic positions and the first suggested edit. The training and validation launches using these edits are under way.

## 2026-12-27 · Freeze the edited gear selections

Recovered [9,600 training](../reports/joint-train.json) and [2,880 validation](../reports/joint-validation.json) launches from the Spark. Trained and repeated six fits including 2,488,320 games on the saved payoffs. Both computers recovered all [1,792 decisions](../reports/joint-lock.json) before the test simulations. For the suggested edits, three methods chose [identical designs](joint-design.md#which-decisions-changed-before-the-test) on all 112 requests. Only 15 differ from always using the first edit. The comparison between menus and the two swaps will help identify which physical changes matter.

## 2026-12-27 · Start in either direction and measure the forces

Reassembled all [3,856 launches](bidirectional.md#could-the-same-drive-start-in-either-direction) for the two-track reducer. The layout chosen on validation passed both directions from rest at 13 of 32 installations versus four for the reference. At three turns each passed only one of eight. With the [smaller bevel motor](bevel-control.md#what-did-the-smaller-motor-deliver), the baseline passed all four starts on 60 of 64 installations. The game, mean selection and new gain alone each passed all 64. The four losses were small overshoots on forward starts from rest.

At matched angles the [static mesh force](bevel-flex.md#did-the-selected-mounting-reduce-the-force-after-relaxation) differed by −0.0041 nN after relaxation, with an interval spanning zero. Preserved eight rejected jobs and the coordinates that triggered rejection. Recalculated all 34,787,124 reported force components on the Spark. The largest difference was below 2.21 × 10⁻¹⁰ eV/Å. Published [Cold Starts](https://huggingface.co/datasets/nicktitterton/atompile/tree/cold-starts), [Bevel Control](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-control) and [Bevel Flex](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-flex). The signed-out restore checked all 368 files in 18 research folders. The 68 release, mechanics and policy interface checks passed on both systems.

## 2026-12-27 · Ask for a tooth edit from a wheel

The [joint command](joint-design.md#ask-for-an-edited-assembly) retrieves up to 19,135,573 bytes once for a wheel installation. The source checkout uses its local files. Recovered all [5,120 policy decisions](../reports/joint-agent.json) on the Mac before and after adding the cache. In a fresh Python 3.11 environment the wheel fetched all three files anonymously, checked them offline, read both menus and ran eight fresh simulations. The edited machine passed one stress and the intact machine passed none on draw 480 of the first training request. The 112 evaluation requests stay separate.

## 2026-12-27 · Check interrupted downloads and native inputs

Fixed the disk reserve check on downloads resumed partway through a block. A test simulates a full disk after 256 more blocks and checks that the next request starts at the saved byte. Synchronized the transfer counter used by parallel workers.

New builds validate site types, coordinates, sizes and poses at the contact entry point. The [numerical kernel](../src/nanollm/gears/contact.c) behind published receipts is unchanged. The [private build test](../tests/test_kernel_bounds.py) reproduced every output for 64 valid poses and rejected invalid inputs. Coincident bearing sites and nonfinite centers now fail explicitly. All 35 focused checks passed on both machines, including a separate Linux run with the LAMMPS path set. The Linux joint policy replay also matched all 5,120 decisions.

## 2026-12-27 · Compare a second force model on a whole bevel assembly

Registered [508 fixed coordinates](bevel-forces.md) and four AIMNet2 members. The ordinary sparse evaluation exceeded the CPU memory budget at 10,092 atoms. Added a [direct neighbor sum](../src/nanollm/neural_contract.c) with both input derivatives and checked it against Torch on two systems. Ten tests passed on each. The cold control missed the limits for total energy under a rigid transformation and the slope under a relative displacement. Retained the [failed check](../reports/bevel-force-checks.json). No warm prediction entered the comparison.

## 2026-12-27 · Stabilize the two charge corrections

On member 2 the charge sum moved when the same atoms were presented in a different order. Applied the original charge updates in double precision and returned the values to float32 for the next layer. The same [seven checks](bevel-forces.md#what-changed-on-the-repeat) now pass, including the energy derivative. The largest slope discrepancy across members fell from 0.160 to 0.014 eV/Å. Eleven regression checks passed on both computers. The sensitivity to damping remains a physical concern.

Started [a separate fragment study](bevel-forces.md#which-pieces-can-be-checked-with-electrons) on the cold control. Retained six sizes around one contact and six around a carbon inside the output gear. The final design comparison excludes the cold control.

## 2026-12-27 · Find a starting point

Added a [reading order](INDEX.md) for AtomPile, the adapters, the games and the mechanics studies. Grouped the detailed results on the front page. The command line now introduces six common tasks before listing the remaining commands by purpose. The help check covers all 37 entries. Existing command names and invocation syntax are unchanged.

## 2026-12-27 · Let the tester vary the installation

Fixed the [live repair study](rivals.md) before the main fits. The designer sees forces, tracking, energy delivery and failures on its current machine. The tester picks from newly sampled disturbances. Keep the rollout budget identical for a local search rule, the supervised proposal, policy gradients with random tests and opposing policy gradients.

All 13 checks passed on both hosts. On a reduced trial with a separate seed, short launches and two lineages, interrupted and resumed all four methods. Recovered the decisions, updates and model weights from 320 direct launches. A change to the training code during an earlier rehearsal invalidated that rehearsal's receipt. Repeated it in a fresh directory.

## 2026-12-27 · Check force directions and orbital basis sharing

Recovered all per-installation AIREBO differences directly from the 508 recorded force fields. The [new analysis](bevel-forces.md#checks-added-after-the-first-fragment-results) records member disagreement and paired force changes separately. Added electronic counterpoise and step-size diagnostics after two initial tooth fragments predicted opposite signs and two slopes elsewhere missed their thresholds. At the original ±0.002 Å, tightening the xTB accuracy setting tenfold changed the force versus slope discrepancy by less than 0.000001 eV/Å. Keep both exclusions. All 23 focused checks passed on the Mac and Spark.

## 2026-12-27 · Test the validation lock

The first two [repair rounds](rivals.md) on the Mac used 240 launches. The Spark CPU reproduced the offered tests, sampled repairs, training updates and promotions from the receipts. It replayed the saved measurements at training time. It did not repeat the integration. All 16 checks passed on both systems. The [validation lock](rivals.md#commit-and-test-one-build-per-run) refuses evaluation under a different selection digest and gives every competing machine the same installation.

## 2026-12-27 · Count the same work and the same starts

Fixed [the analysis for continuous disturbances](rivals.md#check-a-comparison) during training. Report results by seed, a paired comparison over installations and the ratio of total work on common passes. Sample complete installations after averaging the three matched differences. The reduced example tests that three different per-seed scores can have no uncertainty under this installation resampling when their mean difference is constant. Nineteen checks passed on each host.

## 2026-12-27 · Verify each side of a force comparison

Added [standalone force tables](bevel-forces.md#read-the-paired-force-fields) and a reader that checks the original state and all four predictions. A round trip using synthetic arrays crossed a file boundary and recovered every float. The 28 force and fragment tests passed on each host. The actual whole-machine collection and electronic calculations are still running.

## 2026-12-27 · Decide how to test repair with a live model

Fixed the [192-session comparison](repairs.md) before opening any of its sessions. The two language-model arms differ only in access to the current launches and initial atomic contact. Each makes two edits. Each goes up against local search, an earlier supervised network, the fixed 000–059 rule and the original. The only real language-model calls so far used a training prompt to check output constraints. All 26 mechanics, policy and protocol tests passed on both hosts, including one reduced end-to-end session with synthetic model answers. No weights changed in those model calls.

## 2026-12-27 · Test the complete checkpoint in a small memory window

Opened the [six-token GPT-OSS study](repair-training.md) with a memory pilot while the existing inference service stayed up. Reading contiguous 16 MiB chunks reduced elapsed time for the same 36-block check from 380.5 to 60.7 seconds. Both versions matched the original [forward and reversed text losses](../reports/checkpoint-gpt-oss.json) exactly. Torch peaked at 2.63 GB for the check. A gradient exercise on repeated copies of a training example reached 2.92 GB at batch size eight. These are allocator figures for a single process.

On one gear problem, processing the last token separately changed its normalized hidden vector by 12.66% relative to a differently batched complete pass. The two restricted register distributions had total variation 0.0644. They picked the same register. Use the hidden states actually seen during incremental generation for the policy gradient and verify the sampling probabilities. The last six pruned queries alone differed by 0.23% on a fixed prefix. Twelve reduced transformer tests passed on each host and both recovered the same first 12 examples, including environmental jitter. These are engineering checks. The supervised and live policy comparisons are still ahead.

## 2026-12-27 · Measure what the edited follower changed

[Joint design](joint-design.md#what-changed-on-the-112-reserved-requests) completed 8,272 held-out launches and a further 1,180 at half the timestep. The self-play choice improved the paired score by 0.11201 over the intact option, passing 149 instead of 16 launches. Direct reward made the identical decisions, and keeping cut 059 throughout passed 154. On these 112 requests, the edit itself was valuable. Learning which edit to choose did not improve on that simple rule. Restoring the original teeth on the chosen mountings left 15 passing launches. Sixteen pass flags changed in the refinement panel.

Both hosts verified the [game tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/joint-design) and [downstream policies](https://huggingface.co/nicktitterton/nanollm/tree/joint-head). The anonymous download check recovered all 20 follow-up releases, 416 files and 5,108,898,860 bytes. The public reader streamed the training examples and replayed both policy menus. The v1 files remain unchanged.

## 2026-12-27 · Rehearse the autoregressive fit and restart

Ran 12 real decisions through GPT-OSS, a total of 9,929 teacher-forced input positions. The first two rounds produced identical example hashes on the two machines. In an isolated rehearsal the first six examples trained the adapter and the next six exercised validation. The run resumed and the release check rejected its rehearsal flag. No evaluation claim follows from the miniature split. All 15 checks passed on each host, including a deliberately interrupted update on a reduced transformer that recovered identical final factors. The [fitting instructions](repair-training.md#prepare-and-supervise) cover full seeds.

## 2026-12-27 · Close the loop from six numbers to a physical update

Generated 48 six-field programs on training prompts with the isolated rehearsal adapter. Of those, 44 were distinct. Reapplying the final layer to the saved states and computing probabilities on CUDA reproduced every probability exactly. This is the incremental path, separate from the teacher-forced comparison.

Ran one complete [practice round](repair-training.md#run-live-self-play) using that same miniature fit, the registered training seed and the first training installations. This exercised 48 parent launches and 192 launches on the proposed edits. The 48 proposed repairs passed only 17 of their 192 starts, and only one replaced its parent. Peak Torch allocation was 2,930,087,424 bytes, with vLLM still online. The training check, which takes the exponential on the CPU, saw a maximum probability difference of 5.96 × 10⁻⁸. After restart it recovered the six-token draws, challenger state, promotions, designer factors and optimizer moments. The practice weights, updates and receipts are excluded from the full fit. No test sessions were used.

Added [the comparison](repair-training.md#compare-successive-edits) with both deployments locked separately. The two studies repeat the initial machine on each shared installation and must agree on all common measurements. All 38 decoder, comparison and training tests passed on both hosts.

## 2026-12-27 · Check the timestep on the reserved 16-tooth pair

[Completed 3,106 new integrations](fast-turns.md#how-often-does-the-verdict-change) and 629,277,966 steps. The position filter gave 15 requests for the 1.25 fs subset. Corrected the report's initial assumption of 16 and checked the original positions and inputs. Both hosts verified the records. Of 3,584 policy verdicts, 24 changed on a separate build at the same step, and 96 changed when halving that step. Deduplicating repeated decisions left 12 and 71 changes in 2,024 request and motion pairs. The best two motion policies exchanged places on all-four coverage. Most of the separation from the Full Turns league persisted.

The nominal result for request 14 at `101` switched from failure at 2.5 fs to passing at 1.25 and 0.625 fs. Started a separate [exploratory refinement](../scripts/turn_nominal.py) for both nominal designs through 0.0390625 fs. Keep these results separate from the published study and the original sensitivity check.

## 2026-12-27 · Reconstruct a Rivals run with only the release files

Added [portable repair tables, policies and a recovery path](rivals.md#read-and-replay-the-release). The shared geometry contains 88 rotors, 705,616 sites and 1,066,064 bonds. A four-round engineering sample checked 24 distinct decisions, 120 candidate machines and 480 launch poses against the measured setup. Both hosts passed the 22 mechanics, evaluation and release tests, including reconstruction of a small synthetic run without any new simulator calls. The public download registry still lists only completed and checked releases. The full training, validation and reserved panels are in progress.

## 2026-12-27 · Repair a gear pair through a live simulator

Added [two measured edits](repairs.md#make-two-edits-on-a-cpu), a Gymnasium environment, an opposing tester in PettingZoo and a [streaming 120B command](repair-training.md#export-and-load-the-adapter). A new base-only wheel outside the checkout on the Mac measured the opening, stopped and resumed twice. Two hand edits raised the grade from zero to 0.5842 then 0.5925. At 5 fs the retained assembly passed four launches with 0.5921. The four initial poses have 15,792 atoms and 23,880 bonds each. [See all sixteen launches](../reports/repair-example.json). These manual edits exercise the interface separately from the model study.

Both hosts passed 42 repair, loader and integrity tests. PettingZoo reports five advisories about the two different observation and action spaces. On both machines the PEFT loader attached the two practice adapters and reproduced their five compact projections on six FP32 test vectors to within 0.000000001. The final export requires the full run and a sealed deployment. The first full Rivals trajectory generated 288 decisions in 5,760 launches. Its 235 winning commands using a common pair of cuts make the fixed rule a particularly important comparison.

## 2026-12-27 · Keep the rejected repair attempts

Added a [portable record of both steps and the opposing tester](repair-training.md#replay-the-data-without-a-gpu). The exporter recovered 12 decisions, 48 samples, 384 installation offers and 240 launches from the first practice update. A synthetic 24-round round trip on each host reconstructed the league, controls and both paired analyses from the archive. The final data release still requires the measured runs.

The two Mac Rivals leagues have now finished 11,520 launches. They chose driver 000 and follower 059 in 235 and 232 of 288 decisions respectively. These are correlated training choices. Both started from the same six machines. In a separate [PettingZoo test](repairs.md#train-another-policy) on seed 422, opening 0 and offer 17, the two manual edits still passed all four starts. The first edit won with 61.62%, so the game paid the designer +0.6162 and the tester −0.6162.

## 2026-12-27 · Check the torque at the shaft

On a [15,792-site S8–H16 pilot](static-load.md#what-happened-on-the-first-assembly), let all atoms outside two 10 Å cores move. The follower core could turn against a 925 pN nm load. The final reactions were −924.985 pN nm on the core and −924.976 on the entire follower. A separate energy difference gave −924.980. A fresh LAMMPS build reproduced the forces and energies on the Spark. All seven focused tests passed on each machine. The maximum site displacement was 2.67 Å, and counts of extra close neighbors increased.

The [static comparison](../configs/static-load.json) will use the original, direct and league validation winners of Rivals and their intact counterparts. Each gets the same eight installations, both load directions and a separate wider-core check. The pilot set the tolerances. It is outside the scored panel.

## 2026-12-27 · Recover static load trials from tables

The [table reader and replay](static-load.md#inspect-the-forces-without-running-lammps) recovered the 15,792 sites, 31,584 force vectors, topology, optimization history and torque observations of the loaded pilot from a two-split test fixture. All 11 checks passed on the Mac and Spark. The scheduled multi-design panel still depends on the Rivals selection.

## 2026-12-27 · Change the speed measurement, keep the motor

The first 9 ps of unheated flexible motion saturated program 59's command on 33 of 36 readings across both directions. The [longer comparison](bevel-launch.md#can-an-average-speed-reading-help) will test feedback from the angular displacement over each preceding interval. Keep the arm selected by the earlier rigid game, both load signs, the same update times and a full 36 ps per trajectory. Score tracking at the output, which neither controller observes. Both machines passed 24 launch and feedback tests.

## 2026-12-27 · Continue the two nominal launches

In [request 14](fast-turns.md#do-two-agreeing-passes-settle-the-question), `101` passed at 1.25 and 0.625 fs and failed at all four finer steps. The finest maximum was 8.94 nN against a limit of 8. The other mounting stayed above 31 nN at every finer step. Its apparent agreement in maximum force concealed a phase difference of over one tenth of a tooth later in the turn. Keep these as two post-selected diagnostics.

The original run stopped at its five-million-step guard after six measurements. An isolated extension reproduced both original 0.625 fs controls exactly before completing the 7,372,800-step cases. The Spark regraded the Mac measurements and confirmed the stored report. The nine overlap and resolution tests passed on each machine.

## 2026-12-27 · Withhold the launch readings from both adapters

Registered a [96-session test](repair-training.md#do-the-readings-change-the-repair) of access to the simulator's observations while proposing edits. Both trained 120B policies will make the two decisions using only the machine, duty and rules. The ordinary runs retain the feedback. Both have the same external best-of-three selector and the same paired transfer installations. The six-session fixture checked both blind edits before any simulation, rejection of changed commitments, paired test replay and regrading. All five comparison tests passed on each host.

## 2026-12-27 · Check the starting angle independently of the timestep

In [48 launches](fast-turns.md#does-the-last-digit-of-the-starting-angle-matter) the same nominal `101` mounting passed at six of the 24 combinations. All four tighter equilibria failed. At 2.5 fs the peak changed from 33.54 to 5.39 nN within the original seating interval. The other mounting failed all 24. Both hosts regraded the saved trials, recomputed the twelve torque imbalances and passed all twelve related tests. Treat this as a diagnostic on the two selected cases.

## 2026-12-27 · Keep each motor decision causal in the exported data

The [pitch reader](bevel-launch.md#reconstruct-a-motor-command-from-the-public-tables) distinguishes speed measured before the decision from speed delivered over the next 0.5 ps. The unheated coarse pilot went from two overlapping runs to Arrow and back. All six frame records and 5,002 scalar samples agreed exactly, including the first command boundary. Both controllers initially chose zero torque at 0.5 ps in this direction. The moving-atom, pitch and export tests passed 26 of 26 on both machines with the serial LAMMPS library enabled.

## 2026-12-27 · Locate the speed reversal on the moving gear

In two [unheated launches](bevel-launch.md#when-does-the-shaft-end-turn-backward) the end and outer tooth sites moved in opposite directions at 5 of 18 command instants per run. The application at 1 ps was the maximum torque in both directions. The display recovered all 1,120,212 forward coordinate components after rounding to 0.01 Å. Native canvas tests covered both trajectories, narrow and wide layouts, the two shafts, seeking, playback and the terminal sample. All eight reader and export checks passed on each host.

## 2026-12-27 · Match the random heat input across timesteps

Registered a [thermal check](bevel-launch.md#does-a-finer-bath-step-reduce-the-heating-error) for the six preparations. Repeating the first 1,250 steps of the centered warm-a control matched every original sample and all endpoint arrays on the integration host. The study splits each Gaussian kick in two and then in four, retaining the coarser forcing. It includes 210,000 additional integration steps and two short starting tests at each resolution.

The full local suite before the new thermal checks passed 1,667 tests with five PettingZoo advisories about differing observations and actions. Both hosts passed the 18 focused tests, including five new checks on the random increments, energy balance and schedule.

## 2026-12-27 · Read the flexible machines as ASE observations

The [ASE reader](data.md#read-the-right-angle-gears-with-ase) preserves interacting forces at constrained sites and the distinction between labels and geometry alone. All 1,149 measured states in Bevel Flex retained their potential energy and force array exactly. The four unlabeled starts remained unlabeled. Both machines passed 24 reader and packaging checks, including motion through extended XYZ, velocities in ASE units, four separate force predictions and rejection of reordered sites.

## 2026-12-27 · Separate instructions from the extra random shift

Registered the [command replay](repair-training.md#can-the-model-reproduce-the-winning-move) before fitting the six-token adapter. The original winning edit may have benefited from a small additional shift that its six tokens cannot express. The control reuses the parent and the actual winner where possible. Only the original training host can add a launch. No diagnostic outcome enters the training run. Eight replay and selection checks passed on each computer.

## 2026-12-27 · Pair simulator evidence with each training target

Added the paired [target reader and replay](rivals.md#was-the-saved-teacher-action-enough). On the first five direct rounds for seed 121376, all 30 decision records and 120 launch records survived conversion to Arrow. Twenty decisions needed new measurements. Twenty-two winners improved the unshaped score over the parent, and 18 instructions did so when issued exactly as written. This is an export check on a training subset. The registered validation comparison uses 1,152 other decisions. Both machines passed all 12 replay, selection and archive checks.

## 2026-12-27 · Continue a measured reversal under a second potential

Specified the paired [force switch](bevel-launch.md#what-if-a-second-model-takes-over-during-the-reversal) after seeing the 1 ps reversal but before testing the neural continuation. On a forward AIREBO rehearsal, a new calculator on the second host restarted from the saved frame and ran the next 100 steps. It resumed after saving three states. Across all 101 samples the largest difference from the original input rate was 3.82 × 10⁻¹⁷ rad/ps. Maximum potential difference was 5.17 × 10⁻¹⁰ eV. Both hosts passed the 19 integration, reader and force tests.

## 2026-12-27 · Check the switched-force trajectory reader

The [restart reader](bevel-launch.md#how-to-read-the-alternative-forces) recovers both the mean force used to move the gears and the four predictions on those same coordinates. A full-size **synthetic** test exercised all eight branches with mock fields, 1,208 frames and 2,416 individual neural records. It reproduced the signed shaft contrasts from the packaged tables. ASE recovered every force and charge, with a maximum velocity difference of 4.45 × 10⁻¹⁶ Å/ps after conversion. This test checks storage and integration only. The mock files are excluded from the release. All 31 focused tests passed on each computer.

## 2026-12-27 · Check the first 18 language-model deployments under load

Registered the [paired static comparison](static-load.md#can-the-language-models-repair-hold-the-load) during training data collection and before either repair study tested its selected machines. Cross the same six participants with each original starting geometry three times. Use the fresh shaft errors and load, restore standard interaction diameters and count a success only if both load signs pass. Sixteen tests passed on each host, including a forced failure on one sign, shared designs, changed selection hashes, one measured pilot and the archive checks.

## 2026-12-27 · Read permanent and session-specific designs together

The [static load package](static-load.md#read-both-static-panels) now gives one session and method label per participant on each signed measurement in the repair panel. The reader checks both independent deployment commitments and rejects an omitted or unexpected split. A three-split rehearsal on the measured pilot recovered the two shared design labels and all force vectors from the packaged tables. Both hosts passed the 17 tests.

## 2026-12-27 · Replay a complete repair

Reintegrated the [manual example](../examples/assembly/repairs.html) at its recorded time steps. All 16 sets of measurements matched exactly on the original host. The warm forward peak support reaction fell from 21.40 to 5.54 nN in the selected edit, with 5.55 nN in the smaller-step replay. The [exporter](repairs.md#make-two-edits-on-a-cpu) keeps the time of each extreme, capped hydrogens and both rotation angles. Exercised playback, seeking and all three measurement traces at two sizes. Both machines passed the four format and simulation checks.

## 2026-12-27 · Commit two-step repairs before testing

Finished [the 95B comparison](repairs.md#what-was-selected) in 192 sessions. After 6,792 launches during selection, the chosen edits with and without readings differed in only 26 sessions. Both hosts replayed the records and agreed on the [same selections](../reports/repairs-selection.json). No cases from the 5 fs panels entered the selection.

## 2026-12-27 · Load the repair factors through Transformers

The [PEFT interface](repair-training.md#use-an-existing-transformers-model) accepts an existing GPT-OSS-120B model and its tokenizer. The two prompts from the manual example agreed token for token with the training reader at 809 and 821 tokens. With the 36-layer Transformers architecture on the meta device, both export paths recovered all ten factor matrices of a rehearsal checkpoint exactly. The separate test of cached decoding against a full context used a small untrained fixture. Both hosts passed 14 tests covering the two interfaces, export and session replay.

## 2026-12-27 · Compare commands with keeping the machine

Added a [train-only export](rivals.md#train-on-changes-that-worked-as-written) of measured improvements and preferences, separate from the registered teacher labels. A rehearsal on 864 real training decisions from three strategies at seed 121376 gave 828 distinct prompts, 428 improvements and 501 preferences. Keeping the original won 73 of these comparisons. Both machines passed eight tests, including shuffled targets, absent validation shards and refusal to pool distinct installations.

## 2026-12-27 · Finish the twelve continuous installation runs

Ran 69,120 launches in 576 rounds across three seeds and four strategies. Replayed the Spark and Mac results, including sampled moves, geometry, policy updates and selections. The [78 candidates](../reports/rivals-candidates.json) are all distinct. They enter the 24-installation [validation panel](rivals.md#what-counts-as-improvement) before any final comparison. These same decision histories provide 2,304 training and 1,152 validation examples for GPT-OSS.

## 2026-12-27 · Check all forty flexible launches

Completed 2,280,000 integration steps with mobile teeth and bearings and rechecked the [signed summaries](../reports/bevel-launch.csv) and motion archive on the original build. Changing the gain changed only one of 72 unheated commands in the [paired 0.1 fs runs](bevel-launch.md#why-the-gain-hardly-mattered-at-launch). The driven end and rim of program 59 moved in opposite directions at five readings per direction. Heated runs have a larger energy residual. The independent LAMMPS force replay and finer heat-bath comparison are separate checks.

## 2026-12-27 · Complete the second force evaluation

Evaluated four neural force fields and charge assignments on each of 508 complete right-angle assemblies. All 20,506,944 neural force vectors passed the archive checks on both machines. The [matched comparison](bevel-forces.md#does-the-force-difference-survive-a-change-of-model) changes sign when omitting member 0 or 2. The output-side vectors of the ensemble and AIREBO make an obtuse angle in 246 of 254 relaxed cases. A net balance check alone would have missed this disagreement.

## 2026-12-27 · Replay both shaft speeds from the public tables

A second LAMMPS build checked the forces and potential energies at all 1,516 saved states. The [dataset audit](../reports/bevel-launch-audit.json) recovered the six preparations and 40 driven launches on both machines. The [public tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-launch) include 15,238,920 vectors on moving trajectories, including reaction forces at the fixed sites. The [replay](../examples/bevel/shaft.html) shows the unheated forward launch at a 0.1 fs step. It opens at the first reversal in the motor readings.

## 2026-12-27 · Select the six-token repair adapter

Checked 24 cached blocks for 3,456 decisions. The [supervised fit](../reports/repair-supervised.json) completed five epochs and 360 updates on GPT-OSS-120B while the existing inference service stayed up. The lowest validation loss was 1.1688 nats per field in epoch five. All six predictions agreed with the target in 230 of 1,152 cases. The performance plateau motivated a [breakdown by measured command effect](repair-training.md#how-many-exact-matches-actually-change-the-machine). These validation counts do not measure repair performance in deployment. Live designer–tester training started from the selected checkpoint.

## 2026-12-27 · Measure the commands without exploration noise

Replayed the discrete choices from all 3,456 Rivals decisions. Ran 5,836 additional launches on training trajectories and 2,836 on the validation seed. Both hosts reproduced the [paired analysis](../reports/rivals-targets.json). The commanded gear retained 537 of 757 improvements from validation winners. A pass diagnosis with no mechanical change matched 273 full answers. The supervised model matched 230, despite diagnosing more cases correctly. This motivates measuring the effect of [changes that worked as written](rivals.md#train-on-changes-that-worked-as-written).

## 2026-12-27 · Fix the training comparison for measured repairs

Specified [matched supervision and preference replay](repair-credit.md) after checking the error in the winning labels and observing the first round of the original live run. Keep 1,147 mechanical targets in each supervision arm. Match their counts by seed, strategy and diagnosis. Evaluate the difference on the original transfer panel, leaving the original self-play test intact. No transfer scores were used to design this comparison.

## 2026-12-27 · Keep all 36 model layers in memory

Verified two streaming rounds and retained their checkpoint chain. On a free Spark, loaded the full MXFP4 tensors in memory, then [regenerated the first 48 samples](repair-training.md#can-the-whole-model-stay-on-the-gpu) with the original seed. All conditional distributions and saved prompt and token states were bitwise identical. Continued live play from the same second-round checkpoint. Nine related tests passed on the GPU host. The Mac ran seven and skipped the Triton-specific module.

## 2026-12-27 · Match the training decisions

Both hosts recovered [the two lists](repair-credit.md#repeat-the-choice-of-examples) from training measurements. Each retains 1,147 commands. Exactly 621 occur in both. Checked the optimizer weights, validation exclusion and interruption recovery on both machines. The matching does not change the source prompts or labels.

## 2026-12-27 · Check preference learning before fitting

Tested [pair construction](repair-credit.md#reproduce-preference-training), its invariance to table order, the sign and scale of the gradient, frozen reference probabilities and interruption recovery on a small decoder. Both hosts passed the nine tests. The real comparison uses the 120B matches and the measurements from the four starts of each proposal.

## 2026-12-27 · Preserve the deployment comparison

Implemented the [paired test](repair-credit.md#repeat-the-deployment-test) on the same 96 session indices as the first 120B deployment. Both hosts passed tests for policy naming, starting hardware, locked choices and repeated measurements across model families. The three new policies must choose all machines before the 5 fs evaluation begins.

## 2026-12-27 · Check the boundary around a gear tooth

Both hosts verified the [fragment measurements](bevel-forces.md#does-a-larger-fragment-settle-the-force-direction) against the released cold assembly. Across 12 geometries, 464 calculated energies and 25,113 site force vectors, two of 130 main projections failed their numerical derivative check. Using a common orbital basis for each tooth pair, the force favoring opening changed from +0.0733 to −0.0515 eV/Å as the fragment grew from 25 to 108 atoms. The 62-atom case was close to zero. Kept every boundary and both failures.

## 2026-12-27 · Share the forces with the original coordinates

Published [Bevel Forces](https://huggingface.co/datasets/nicktitterton/atompile/tree/305a0a0361fee8263ea2aeb44c823d3e81ec7236). The two local audits matched, including the signed projections, member identities and derivative flags. ASE read all 2,032 member predictions. A public download reproduced the 535,857,512-byte source snapshot. An independent Datasets client opened the public table and matched the first three diagnostic rows.

## 2026-12-27 · Fix the machines before testing

Verified all 7,488 [validation launches](rivals.md#what-survived-validation). All nine runs with a learned designer selected the same pair of cuts. The selected spacings, offsets and registers varied. Locked the original reference, 12 trained or searched builds and 48 stress tests. The next comparison measures these machines without further edits.

## 2026-12-27 · Keep the three alternative training paths separate

Added [separate PEFT exports](repair-credit.md#export-one-adapter-per-policy) for matched supervision and preference replay. Both computers passed 33 tests with generated factors, including loading all three variants into the native GPT-OSS module layout, rejecting a swapped policy and rejecting an incorrect reference for preference learning. Verified that the [280 static equilibria](../reports/static-load-plan.json) for the committed Rivals choices have the same assignments on both hosts.

## 2026-12-27 · Measure the 95B strategies after the installation changes

On [transfer](repairs.md#did-the-readings-help-on-a-new-installation), the difference from adding observations was +0.00267 [−0.00700, +0.01337] in mean score over 192 sessions. The fixed rule passed 600 of 768 launches, compared with 432 for the model with observations. On the 412 launches they both passed, the model delivered a higher mean fraction by 0.00691. Verified the 3,720 evaluation launches and paired analysis on both hosts. The 120B evaluation will match controls to its own 96 sessions.

## 2026-12-27 · Rebuild the labels from the training tables

Repacked only the two training seeds in a temporary dataset, including the original source catalogue and drawing credit. The [standalone export](rivals.md#how-many-examples-survive) recovered 1,108 demonstrations and 1,323 preferences from 2,217 distinct prompts. The [command selection replay](repair-credit.md#replay-the-released-comparisons) reconstructed both 1,147-example masks exactly. The five evaluation strategies passed a six-session test using generated responses, including full archive recovery without the solver. All 15 related tests passed on both hosts.

## 2026-12-27 · Trace the work error in a flexible gear

The first completed 0.1 fs neural continuation produced a peak work discrepancy of 17.83 eV. At the last step member 2 alone had an endpoint force integral differing from its energy drop by about 53 eV. Registered [a separate check of four displacements](bevel-launch.md#how-much-of-the-energy-error-comes-from-the-forces), including the step that ended at the largest error and the final step. This uses intermediate positions along each line and preserves all four force fields. The original restart measurement remains unchanged.

## 2026-12-27 · Complete the 120B repair league

Ran all 5,760 launches from 288 [training decisions](repair-training.md#how-much-did-the-four-replies-differ). Recomputed all 24 updates from the sampled states on the Spark and checked the decisions and outcomes on both computers. All 12 lineages finished with cuts 000 and 059. At 133 decisions the model proposed the same build four times. This left 155 decisions with unequal shaped rewards and 99 with a pair meeting the stricter [preference rule](repair-credit.md#reproduce-preference-training). Fixed the final adapter before evaluating any 120B transfer outcomes. No external compute spend.

## 2026-12-27 · Identify what was learned by imitation

Replayed [3,456 sets of conditional predictions](repair-training.md#how-many-exact-matches-actually-change-the-machine) on the validation trajectory. The supervised policy matched all fields on 227 unchanged builds and three improving edits. The final designer matched 153 and five respectively. Even supplying the measured first failure only raised matches on improvements to four and six. The measured validation commands and the online training decisions are separate from deployment.

## 2026-12-27 · Register a second 120B training condition

After observing the training and imitation results, [fix the comparison on the other 96 requests](repair-training.md#does-returning-to-the-starting-machines-help). Keep the learning process and budget the same and return to the original starting builds every two rounds. The initial two updates are identical by construction. The policies can encounter different challenges after that. The original 120B proposals were still being generated and no 120B transfer panel had been measured.

## 2026-12-27 · Verify the shared starting point

Prepared [a second 120B league](repair-training.md#fork-the-original-checkpoint) through the first two updates. Both computers replayed the original round records with 40 then 35 changes and five then six promotions. Checked that modifying a copied optimizer in a test folder leaves the starting policy untouched.

## 2026-12-27 · Keep the second 120B comparison separate

Tested [selection on sessions 96–191](repair-training.md#test-the-other-96-installations), including rejection of a first-half request and rejection of a wrong policy. Both machines passed 33 tests on the policy readers and export paths. The tests use generated factors and the GPT-OSS module layout. Checking the learned reset adapter still requires the completed comparison.

## 2026-12-27 · Separate new training games from reused trajectories

Added an [archive reader for the two-round condition](repair-training.md#reconstruct-the-two-round-games). Synthetic end-to-end checks on both hosts reconstructed a small deployment panel and 24 rounds of training from the two datasets with model calls, optimization and simulation disabled during reconstruction. The shared prefix has explicit links to its original decisions.

## 2026-12-27 · Choose a permanent build before learning its duty

Planned a [new installation panel](permanent.md) for the twelve physical machines left by 120B self-play. All twelve use the same cuts. Select one build, compare it with the best of the six originals and the existing 059 rule, then test a separate local adjustment around each. The old Rivals validation results were known. The new selection and primary test use independent seeds. The challenge panel reuses the published Rivals choices.

## 2026-12-27 · Trace the energy error through a single step

Evaluated four networks at 60 interior positions on the forward neural restart. [Replaying the saved fields](bevel-launch.md#why-the-final-error-reached-1660-ev) on both hosts separated −22.63 eV in the kinetic update from +6.03 eV in potential change and endpoint force work. Sixteen subdivisions still leave an estimated −1.12 eV in that second term for step 100. One member alone reached a site charge above 22 e. The measured motion uses the mean of all four members.

## 2026-12-27 · Give each fixed design a reusable installation request

Added the [data archive and simulator requests](permanent.md#use-the-machine-in-another-study). Seven checks passed on both computers using all 88 drawings and a synthetic shortened competition. The replay recovered every selection and load comparison with new simulation disabled. The physical selection runs are still in progress.

## 2026-12-27 · Recover atom positions from repair commands

Verified [the ASE pair reader](data.md#recover-the-gears-behind-a-repair) on all 5,760 launches in the 120B training league using a wheel with the ASE extra alone. The first machine had 16,400 sites. Its site IDs and components survived extended XYZ export. Both hosts passed 26 ASE checks, including direct comparison with the simulator coordinates and bonds at all four starts of a modified machine.

## 2026-12-27 · Freeze the first 120B deployment

The Mac and Spark agreed on the [first 96 selections](repair-training.md#which-designs-were-selected). The trained policies changed 33 and 37 starting machines. Every retained change was a switch to the same pair of cuts with the original mounting. Publish the selection before measuring either 5 fs panel or testing the static torque of the chosen repairs.

## 2026-12-27 · Test whether one edit could replace the two proposals

Registered an [informed control](repair-training.md#could-a-single-cut-replace-both-edits) before measuring the first 120B transfer panel. Change only the cuts. Compare immediate installation with making the same change contingent on an improvement in four coarse launches. The separate [static repair panel](../reports/repair-load-plan.json) has 82 distinct starts across six methods and 18 installations.

## 2026-12-27 · Freeze the single-edit control

Both computers reproduced [the one-cut choice](repair-training.md#how-many-choices-does-one-cut-explain) on 192 sessions. Reusing 175 existing groups of four launches left 68 new simulations for selection. The control agreed with 92 of the first 96 self-play deployments. Only four choices can explain a difference in their transfer scores.

## 2026-12-27 · Distinguish missed repairs from rejected ones

[Traced both attempts](repair-training.md#which-edits-did-the-policies-miss) on the original 96 requests. Of 41 coarse improvements available with just one cut, 33 appeared in a supervised proposal and 37 appeared after self-play. For the other four the model left the opening unchanged twice. Added a replay check for the contribution of every differing choice to the final score gap.

## 2026-12-27 · Keep action definitions with partial downloads

The [repair lesson export](rivals.md#train-on-changes-that-worked-as-written) needs to distinguish a new tooth cut from an increment in the shaft position. The partial downloader now keeps the Rivals settings and the command layout alongside selected tables. It checks them against both manifests and leaves test decisions out of a training request.

## 2026-12-27 · Count training overlap and paired requests

Added a [cross-release check](data.md#which-repair-examples-can-be-combined) of shared decisions, exact prompt overlap, distinct installations and repeated second attempts. It uses the public table layouts. The complete measurement requires all four repair datasets.

## 2026-12-27 · Commit the blind deployments

The [two trained models with readings withheld](repair-training.md#which-deployments-changed-with-feedback) produced 384 proposals before the controller simulated the candidates. Comparing the two committed sets, 13 self-play deployments and 19 supervised deployments differed when the proposal generator could see the measurements.

## 2026-12-27 · Finish the matched 120B fits

Both computers verified the two 360-update [masked fits](repair-credit.md#how-did-the-fits-differ) and 72 preference updates. Random reproduced 233 commands on the validation seed and Gain reproduced 117. We kept the final epoch in each run. Added a conditional prediction check to separate actions that leave a machine unchanged from those that help it.

## 2026-12-27 · Measure transfer after two edits

Both computers verified the [first 96 requests](repair-training.md#did-self-play-improve-repairs) on the fresh 5 fs installations. GPT-OSS passed 215 out of 384 launches, supervision 281, self-play 294 and the fixed rule 308. The primary score difference for self-play over supervision was +0.0162 [−0.0039, 0.0377]. On 276 common passes their energy delivery was identical.

## 2026-12-27 · Share the first two repair policies

Published [Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/repairs) with the 1,152 training replies, 88 rotor drawings, 1,248 two-step sessions across policies and 3,598 replay receipts. The [repair model release](https://huggingface.co/nicktitterton/nanollm/tree/repair) includes separate supervised and self-play adapters. Both hosts reconstructed the comparisons, loaded the exported tensors through PEFT and checked all six example prompts. A signed-out client verified both sets of weights and streamed the first three training examples. The [CPU replay](repair-training.md#export-and-load-the-adapter) recovered one passing start out of four.

## 2026-12-27 · Reproduce one decision from the public shards

Fetched three first shards of [Repairs](data.md#follow-the-first-repair-from-prompt-to-launch) without authentication, verified them offline and replayed the first winner using the CPU wheel. Its four starts passed again at 5 fs. All four proposals had predicted clearance trouble on a machine that overloaded its supports.

## 2026-12-27 · Separate atomic contact and motion in the diagnosis

All 96 first prompts in Repairs have a nearest pair. A reader implementing the threshold and tie rules matched all 96 labels using only the displayed motion table. The [four prompt conditions](repair-training.md#does-the-closest-pair-of-atoms-help-diagnose-a-fault) were defined after seeing the original results and before scoring the two partial prompts. The new comparison uses only the first reply position.

## 2026-12-27 · Commit the matched training comparison

Selected three [sets of 96 machines](repair-credit.md#did-the-selected-builds-change) after two attempted commands. Only the model taught on productive commands kept changes to the starting register, on 26 machines. All retained edits still used cuts 000/059. Both computers verified the choice file before the finer simulations.

## 2026-12-27 · Measure the benefit of motion feedback

Both hosts reproduced the [withheld readings comparison](repair-training.md#did-seeing-the-readings-help-on-transfer). After remounting, the self-play adapter passed 294 of 384 launches with feedback and 258 without. The transfer score difference was +0.04948 [0.02776, 0.07381]. The supervised adapter benefited too. The difference between the two improvements is uncertain.

## 2026-12-27 · Test the simple cut against live repairs

The [one-cut diagnostic](repair-training.md#was-it-better-to-install-the-cut-every-time) reproduced from both the local records and the public Repairs dataset with the new trials. Always fitting 000/059 passed 327 of 384 transfer launches. Checking first and switching only after an improvement gave 306. The conditional switch beat self-play on four sessions and tied the other 92. Its gain over the unconditional rule on the original installation reversed on transfer.

## 2026-12-27 · Compare a fixed cut with hand edits

The [manual repair example](repairs.md#make-two-edits-on-a-cpu) now measures cuts 000/059 at the opening mount as a separate option with no influence on selection. All eight additional launch records across 20 and 5 fs agreed exactly with an independent run of the CPU wheel. The fixed control scored 59.05% at 5 fs versus 59.21% after two manual edits.

## 2026-12-27 · Refine heating and the first motor decision

Completed [coupled-noise comparisons](bevel-launch.md#what-changed-when-the-step-was-halved-twice) across three flexible gear mountings and two seeds. Moving from 0.20 to 0.10 to 0.05 fs reduced the median peak energy residual from 0.31919 to 0.07655 to 0.02047 eV. For the second shifted preparation both finer steps called for twice the load torque after 0.5 ps. The coarse step called for 0.960 times the load. Both hosts reproduced the audit.

## 2026-12-27 · Inspect all twelve self-play histories

Reconstructed [288 decisions](data.md#follow-all-24-rounds-of-self-play), 1,152 sampled commands and 5,760 starts from three training tables. Both computers produced the same result. In 38 cases the extra utility term led to a difference in reconstructed reward of at most 1.12 × 10⁻¹⁶ across machines. The check allows one unit of roundoff at 1.0 for that calculation. Action, launch verdict, score and winner checks still use exact values.

## 2026-12-27 · Match the verifier to the three-turn integrator

An exact check rejected the second endurance installation. The older verifier distributed the 0.5-pitch start adjustment differently from the integrator. Their steps differed by one unit in the last place at [seven of 64 endurance installations](rivals.md#verify-three-turns-at-the-exact-step). The new reader verifies the raw step against the actual integration formula and requires equal step counts before reusing the older physical checks. Both hosts passed 41 tests including the affected installation, altered grid values and recovery from the release tables.

## 2026-12-27 · Pick installation errors at fixed load and speed

The [trained testers](rivals.md#stress-a-transmission-at-a-fixed-duty) can now choose from 32 new installations of a requested machine while keeping its load and speed fixed. Both JSON requests work with Gymnasium, manual play and the live language model. On trial 761593 the selected installation passed all four starts after hand edits. The first draw from the same menu passed three. The original machines both passed none.

Replaying the Mac records on Linux revealed a last-bit difference in the displayed mean from adding four credits. The public reader now checks the exact ordinary or compensated sum throughout a session. Both hosts passed 44 focused tests, including rejection of altered grades, winners, step counts and inconsistent sums. Both recovered the two measured episodes. The released study code and raw trajectories retain their original hashes.

## 2026-12-27 · Test three repair adapters on the same 96 requests

Locked the [deployment choices](../reports/repair-credit-selection.json) before both 5 fs panels. The Spark evaluated 1,288 distinct launches across the original and transferred installations. The second host reproduced the [paired analysis](repair-credit.md#did-filtering-help-after-remounting). On transfer Gain scored 0.42679 against Random's 0.43621 and Preference's 0.43308. Neither comparison ruled out zero difference. Two of Gain's three largest losses to Random came from changing the starting register and exceeding the support limit in a cold start.

## 2026-12-27 · Recover the three masked and preference policies

Exported the [three alternatives](repair-credit.md#check-the-three-exports) and verified both the compact factors and PEFT layouts on the Mac and Spark. The CPU wheel replayed the Preference example, including the mistaken pass diagnosis. Separately, a clean wheel without Torch resumed a hand edit from a record with compensated sums and reproduced the recorded 5 fs measurements exactly.

## 2026-12-27 · Check forces and charge at individual sites

The 0.05 fs forward continuation ended with a larger energy residual than the 0.1 fs continuation. Applied the same [work accounting](bevel-launch.md#can-a-neutral-assembly-still-have-extreme-site-charges) to the seven completed continuations, including all four AIREBO controls. In both forward neural runs and the coarse reverse run, member 2 had the largest site charge magnitude at carbon 8811. This diagnostic was added after those three neural observations. Seven tests passed on both hosts. The last reverse continuation is still in progress.

## 2026-12-27 · Separate neural extrapolation from the reference

The Bevel Restart package now carries the signed peak site charges, peak forces, member work discrepancies and an explicit usage label for each trajectory. Training readers can exclude every neural restart using the method field. The [replay](bevel-launch.md#how-to-read-the-alternative-forces) reconstructs these labels and values. Both hosts passed 20 checks. The Mac also passed the optional ASE test.

## 2026-12-27 · Choose one machine before the fresh installations

Locked the [two-stage selection](permanent.md#which-machine-won-validation) after 4,320 launches at 10 fs. Both hosts recovered all nine assignments. The first six and all twelve machines from self-play had the same winner. The original and trained winners both used 000/059. The chosen self-play span fell from 81.50 to 81.27 Å in the separate grid adjustment. Three nominal requests are available for CPU replay. The primary comparison uses the unadjusted winners.

## 2026-12-27 · Run the locked winners outside the training checkout

The CPU wheel ran three [nominal requests](permanent.md#how-much-energy-did-one-installation-deliver) with all four starts at both integration steps. The trained machine delivered 67.88% of the total supply at 5 fs, compared with 59.86% for the original. It used 49.35 eV less and delivered 9.11 eV less. The [offline comparison](../examples/assembly/permanent.html) reproduced all twelve fine trajectories. Both computers passed 31 checks. These requests do not include the reserved installation errors.

## 2026-12-27 · Check the Rivals gears at rest

Of 280 positions in the [flexible static comparison](static-load.md#did-the-cut-help-the-teeth-hold-torque), 221 passed. With 10 Å cores the league builds held both directions on 10/24 installations against 17/24 with intact teeth at the same mounting. Changing support radius reversed the league versus direct ordering on the two repeated installations. Thirty failures across the full panel missed only the force tolerance. An independent LAMMPS build checked all 9,008,000 endpoint force vectors.

## 2026-12-27 · Join the stationary and moving tests by installation

The [two-table comparison](static-load.md#can-the-same-repair-hold-torque-and-complete-a-turn) keeps repeated choices together. The scheduled geometries and signed loads matched all 432 motion records for the first 18 transfers, with 41 distinct installed builds across the 108 choices. The matching check used the plan and existing motion data while static calculations continued. Both hosts passed 19 checks.

## 2026-12-27 · Evaluate the Rivals winners on motion

Verified [four reserved panels](rivals.md#did-learning-the-tester-help) with 30,784 physical launches and 4,489,694,743 integration steps after selection. The learned tester improved mean score over uniform tests by 0.06079, paired 90% interval [0.04391, 0.07766]. The designers used the same cuts. Their different mountings passed 455 versus 386 groups of four starts across 576 comparisons. Fraction of total energy delivered on 1,847 shared successes fell from 69.32% to 68.93%. Two of the three seeds lost their score advantage over three full turns.

## 2026-12-27 · Compare eight force continuations of the same two states

The [10 fs restarts](bevel-launch.md#what-happened-after-the-switch) kept the rim and end turning in opposite directions in all 1,208 frames. At the finer step, the neural mean changed the signed input end rate by +0.06788 forward and +0.05709 in reverse, in units of target speed. Each neural trajectory included a predicted site charge above +21 e and a final absolute energy residual larger than 4,400 times the work delivered. All four remain diagnostics. Both hosts reproduced the recorded continuations and work identities from the export. [ASE](data.md#read-the-right-angle-gears-with-ase) recovered all member predictions.

## 2026-12-27 · Publish the Rivals game, three 120B alternatives and force restarts

Published [five more public WIP branches](../RELEASE.md#download-the-follow-up-experiments). Anonymous readers loaded twelve sets of Rivals weights and checked ten projections for each of Gain, Random and Preference. The two-table download for Rivals used 1,663,781 bytes and reproduced the [1,108 supervised examples and 1,323 preferences](rivals.md#train-on-changes-that-worked-as-written) exactly. The public Edit Credit tables reproduced the three largest losses to the matched control. Anonymous retrieval recovered all 1,193 original follow-up files across 29 branches, 8,542,992,513 bytes. The 31 registry and release checks passed on each computer.

## 2026-12-27 · Replay a live request with the published 120B adapter

Both greedy turns [diagnosed clearance and retained the failed opening](repair-training.md#what-did-the-released-adapter-do-on-a-fresh-request). The two prompts and conditional distributions matched exactly. We reintegrated the recorded launches on the Spark, checked the responses on the Mac and reproduced the failed verdicts with the CPU wheel. The fixed cut outside selection achieved 4/4 at both timesteps. The [offline comparison](../examples/assembly/live-gear.html) includes each measurement.

## 2026-12-27 · Check which labels the three adapters recovered

Scored every field on 1,152 validation prompts. Random, Gain and Preference [recovered 3, 2 and 0 improving commands](repair-credit.md#how-many-useful-edits-did-the-models-reproduce) out of 549. All 222 exact matches for Preference kept the parent machine. Both hosts checked the grouping. A second replay from the public Rivals and Repair Credit releases reproduced the report.

## 2026-12-27 · Check greedy decoding across repeated prompts

The [comparison of identical prompts](repair-training.md#does-a-repeated-prompt-always-get-the-same-answer) found 19 changed greedy codes in 91 repeats. Eight changed the selected machine. Holding answers fixed on repeated prompts reduced transfer passes by 14 for supervised and 13 for self-play. The paired interval on the difference in scores still included zero. Both computers reproduced the result from the public tables and passed 14 checks.

## 2026-12-27 · Separate the closest contact from the motion readings

Recorded [all nine fault probabilities](repair-training.md#does-the-closest-pair-of-atoms-help-diagnose-a-fault) on 384 first prompts with the three 120B policies. After self-play the full prompt got 49 correct versus 41 for the motion table alone. The paired interval for the change in log probability included zero. All 16 support, phase and collision faults went undetected. Both hosts replayed the statistics. The original deployment measurements remain unchanged.

## 2026-12-27 · Plan a second attempt on repeated proposals

The [second-attempt study](repair-training.md#can-a-second-attempt-use-the-mounting-learned-in-self-play) fixes two mounting targets using the earlier validation search. The dry run found 96 distinct second attempts relative to the two preceding builds when aiming for the trained target, up from five. These counts measure novelty only. The primary comparison uses the second 96 requests. No new launch results entered the plan.

## 2026-12-27 · Make the second attempt available in the simulator

Added [an optional mounting target](repairs.md#try-a-different-mounting-on-a-repeat) to manual play, action replay and both 120B inference paths. The record keeps the original proposal. The model receives no credit for a redirected action. From a wheel without Torch, replaying the two recorded holds with a target improved the 5 fs result from 0/4 to 4/4 on the example request. Starting again after the first move gave a byte-identical session. With the released model's example actions the same option raised the count from 1/4 to 4/4. Reintegrated the [six launch groups](../examples/assembly/retry.html), including the one-cut comparison, and checked the controls at two widths.

## 2026-12-27 · Freeze the first 96 second attempts

The [trained mounting target](repair-training.md#which-second-attempts-won-the-first-96-trials) changed 64 deployments. Both hosts agreed on all 96 choices for each method before finer tests. For the optional repair command the documentation and tests now use the original, identical `examples/assembly/trained.json`. Both hosts passed the 48 related checks.

## 2026-12-27 · Separate output travel from speed variation

On the nominal example, [speed variation accounted for 8.77 eV](permanent.md#did-the-load-receive-less-work-because-the-output-slowed-down) of the 9.11 eV difference in brake work. The Mac reproduced the recorded metrics and checked the angular increments on all 12 full traces. Spark reintegration disagreed with the strict check of stored energy by up to 5.85 × 10⁻⁹ eV. It passed the separate angle and admissibility check. Added a comparison on common passes across the four panels while the remaining tests were running. It uses the same installation draws and leaves the primary endpoint unchanged.

## 2026-12-27 · Search the public editions without a download

Indexed 433 table splits in the 27 published dataset editions. The [guide](data.md#find-a-table-before-downloading) checked 5,621 Parquet shards across both release series and found 154 distinct ordered schemas. Verified the fresh transfer sizes for 959 row ranges against the downloader. The page returned matching commands and byte counts in both navigation layouts. A fresh wheel with no Torch installation read the same index and a downloaded repair edit. The 29 CLI, reader and partial download checks passed.

## 2026-12-27 · Test the first 96 second attempts after remounting

After [fixing the choices](repair-training.md#which-second-attempts-won-the-first-96-trials) and running 976 new fine trials, the trained fallback passed 337 of 384 transfer starts, the unmodified league 294 and the rule 340. Aiming at the trained mounting instead of the original target helped in 57 sessions and hurt in eight. Reproduced [the report](repair-training.md#did-the-second-attempt-improve-the-repaired-machine) from the new launches and the released Repairs data. The first group is exploratory.

## 2026-12-27 · Fix the lock in the permanent gear runner

The endurance evaluator already held an exclusive lock on its panel. The launcher tried to take the same lock a second time, stopping the first endurance attempt before it wrote a record. The launcher now defers locking to that evaluator for endurance and keeps its own lock for the other panels. Added concurrent reader and writer checks for all eight combinations of panel and access mode. The selected machines, solver and measurements are unchanged.

## 2026-12-27 · Release AtomPile Static Load and register a fixed gear comparison

Published [Static Load](https://huggingface.co/datasets/nicktitterton/atompile/tree/static-load) with 363 trials including the pilot. Both machines reproduced the force archive checks. [Matching the stationary and motion trials](static-load.md#what-passed-both-tests) gave 12 of 41 distinct installations and builds passing both criteria. Verified this join from two signed-out partial downloads and again offline. The supervised and self-play models chose identical builds on all 18 installations.

The optional fallback on repeated builds changed the Transformers loader file. Repeated both layout checks on the Mac and Spark. The only change in either receipt was the loader digest. Every tokenizer input and weight comparison matched.

Both hosts reproduced the [128-position schedule](permanent.md#can-the-fixed-design-hold-torque-with-flexible-teeth) before the new static measurements. The plan also specifies a [separate relaxation check](static-load.md#does-another-relaxation-resolve-the-borderline-cases) covering the 38 force-only misses in the two published panels.

## 2026-12-27 · Schedule the second relaxation

Both hosts recovered the same [38 starting points](../reports/static-relax-plan.json) from the public trial tables. Signed harmonic tests checked the position of the minimum after translating coordinates and the energy baseline. The original solver, potential, angle limits and acceptance checks remain in the first study. The [second run](static-load.md#continue-a-recorded-equilibrium-search) retains that history and adds at most 200 steps per selected case.

## 2026-12-27 · Measure how much numerical convergence mattered

The [extra force evaluations](static-load.md#how-many-failures-depended-on-stopping-early) resolved 20 of 30 earlier misses in the Rivals comparison and three of eight on the repair panel. Three line searches ended abnormally. The original comparisons remain intact. Recomputed the forces and angular probes on the Spark. Both hosts recovered the same 23 passes. The Mac also reproduced them after converting all 38 records to Parquet and linking them back to the public originals by identifier and array digest.

## 2026-12-27 · Separate designer learning from retaining a good machine

Registered a [matched search comparison](controls.md) before the new searches and panels. Keep the supervised 120B model fixed in one run and allow its challenger to learn. Two further runs test local mutations with and without knowledge of cut 059. Each search gets 5,760 launches. Both hosts reproduced the shared 240-launch first round and its five promotions before any new model calls. The comparison uses a fresh validation set and 192 new installations.

## 2026-12-27 · Keep the losing edits in the control experiment

Added the [archive reader](controls.md#replay-the-matched-searches) for the matched searches. Ten tests passed on each host. Shared-round replay recovered 12 parents, 384 installation offers, 48 candidate edits and 240 launches from the original commitments. The new tables leave diagnosis accuracy empty on both mutation controls because those policies receive the answer.

## 2026-12-27 · Disentangle three mounting changes

Both unadjusted validation winners used the same teeth. Specified the [six mixed builds](mounting-changes.md) before running them or reading the aggregate result of the fixed-machine test. Their 4,608 new launches share the original 192 installations. This explains one contrast and cannot establish the performance of a newly selected design.

## 2026-12-27 · Keep a machine from GPT-OSS self-play

Both hosts recovered the [fixed comparison](permanent.md#which-machine-worked-on-new-installations) from 4,320 validation launches and 9,472 test launches. With neither machine adjusted, the trained choice passed all starts in 149 of 192 installations against 124 for the best original. Its paired score gain was 0.11301 [0.08723, 0.13775]. The same ordering held on finer, longer and challenger panels. Both had the same tooth cuts.

Among 626 shared successes the [trained mounting](permanent.md#does-this-account-for-the-other-installations) delivered 68.90% of supply to the brake against 62.08%. On average the motor supplied 8.196 eV less per shared start. Brake work dropped by 0.912 eV, including 0.853 eV less due to speed variation. An adjustment grid around the fixed rule closed most of the efficiency gap when both machines received that search.

Published [Fixed Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-gears) at `dda6af3c2b73822dfab8406f11c3396f3957c52e`. Independently downloaded the edition without credentials. All public file checks passed. Repeated the work comparison with only the two test tables, a 2,194,855-byte transfer. These are rigid simulations with a prescribed drive. Both the designer control searches and the flexible torque checks continue.

## 2026-12-27 · Run an individual Fixed Gears test

[Inspect any paired result](permanent.md#inspect-one-installation) and save a request for either machine. Recovered all 9,472 launches from two public tables. The Python 3.12 reader initially rejected a Python 3.11 mean due to the order of floating-point additions. Restoring left-to-right addition for the original mean gave byte-identical output on both computers. Both sizes of the comparison showed all 2,664 installation and machine pairs at their recorded scores. The wheel repeated the eight launches of the two primary machines at test 0000 exactly.

## 2026-12-27 · Keep controller inputs separate from future motion

Added a [two-table reader](bevel-launch.md#read-decisions-without-atomic-frames) for the 36 ps bevel study before evaluating the finished runs. Both hosts passed 12 tests on signed control examples, including changing the next output while leaving the command alone. The [check](../scripts/pitch_controls.py) compares sensor choices at the same input history and counts how often they would command opposite torque limits. Only actual trajectories can measure a change in the gear response.

## 2026-12-27 · Measure the speed controller over a full pitch period

The [eight trajectories](../reports/bevel-pitch.json) finished all 36 ps. At 0.1 fs the difference in output tracking error for averaging minus instantaneous control was −0.03607 forward and +0.07961 in reverse. At 0.2 fs it was −0.03640 and +0.01946. The direction of the average effect changed. The [saved records](../reports/bevel-pitch-runs.json.gz) show large differences in reverse torque starting at 24.5 ps. The independent force replay is in progress.

Specified the [fixed torque and sequence exchange](bevel-open-loop.md) before running either. Use both original timesteps and exchange the reverse commands at the observed divergence. Keep the prescribed histories separate from deployable controllers.

## 2026-12-27 · Validate the recorded drive at the torque switch

Verified both [reverse switches](bevel-open-loop.md#reproduce-the-switch) against all 99 frames up to 24.5 ps and both finer constant drives against the first three frames. All four matched the published measurements through the branch after restoring only the next command. The analysis reproduced all 576 motor intervals from the previous eight histories. The new continuations are in progress. Twenty-one tests passed on both machines. The CPU simulations share the Spark with vLLM.

## 2026-12-27 · Publish the 36 ps drive records

Both hosts verified [Bevel Pitch](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-pitch) at `339a53be4188ab32a9e9e44818e5c634ba7574624fcbe7ae61d412487e185f67`. Used the same integer type for the absent thermostat seeds as in Bevel Launch. Verified a signed-out download of all 1,077,014,616 bytes in the snapshot. A separate 760,523-byte selection reproduced the [576 controller decisions](../reports/bevel-pitch-controls.json). The independent force check covered 11,706,720 vectors with a maximum difference of 2.04 × 10⁻¹⁰ eV/Å per component.

The [36 ps replay](../examples/bevel/pitch.html) shows all 145 frames of the forward averaged controller with 0.1 fs steps. Checked both shaft selections at narrow and wide sizes and decoded all 1,463,340 positions to within 0.005 Å per component. The Linux and macOS builds produced identical decoded data. The three compressed streams differ only in their gzip platform tags.

## 2026-12-27 · Check the prescribed torque archive format

Exercised the [new archive reader](bevel-open-loop.md#reconstruct-an-interval) on a three-frame restart and a control that changes the command labels while keeping all original responses. The latter must attribute zero of the timestep difference to the exchanged schedule. Reproduced the interval calculations for all eight Bevel Pitch histories before scoring any new runs. Thirty-six reader and motor tests passed on both hosts. The new trajectories are still running.

## 2026-12-27 · Freeze a test of the selected designs at constant torque

The unadjusted original and trained winners and opening 5 will face the same installation errors as in Fixed Gears. Under [constant torque](fixed-torque.md), the shafts must reach the requested speed on their own. The primary outcome is passing all four starts, with failure to seat counted. Set the comparison after the prescribed-speed results and before these new measurements. No additional design search or paid compute.

## 2026-12-27 · Check the free motion of both shafts

The first twelve scheduled [constant torque launches](fixed-torque.md#run-or-audit-a-panel) retained 823 sampled poses. Repeating the contact calculation on the second computer agreed within 2 × 10⁻¹³ eV/Å per force component and 1 × 10⁻¹¹ eV per radian for either torque. Eighteen tests passed on both machines. Continued on the same two local CPU workers with all three panels. No training data or motor settings changed.

## 2026-12-27 · Replay all 24 rounds of GPT-OSS training with resets

Training finished at 23:34 UTC. The [two-round episodes](repair-training.md#how-did-the-resets-change-training) produced four identical machines in 46 of 288 decisions, down from 133. Of 157 retained changes, 147 improved the unshaped score on their training installation. Reproduced the attention and output updates from the saved activations and replayed the public decision calculations on a second host. The final adapter digest starts with `b21ca5d3e3c715ab`. Started the comparison of three policies on requests 96 through 191 after the gradient replay. The Spark inference service stayed up. No provider charges.

Checked the [torque panels and sample table offsets](fixed-torque.md#pair-the-records) on the first committed installation. Twenty-two tests passed on each computer, including no shared passes and a draw with no common successes. The test, step-size and duration checks are in progress.

## 2026-12-27 · Finish both mutation controls

Reconstructed all [11,520 launches from the two local searches](controls.md#how-far-did-the-searches-move) from the stored measurements on both machines. The unrestricted search ended with twelve different tooth pairs and missed 000/059 in all twelve final designs. With that pair supplied, the mounting search accepted 215 changes. The original self-play run accepted 64. The fair test uses new shared installations after validation and includes GPT-OSS with its supervised weights fixed.

## 2026-12-27 · Download published rows from an installed reader

Moved the [partial downloader](../src/atompile/tables.py) into the package. Added the second manifest digest to the guide and compared the new and old download plans for 1,009 ranges across 455 splits. Both machines passed 35 tests. From a fresh installation outside the source tree with no credentials, Torch or Datasets package, downloaded 840,620 bytes of repair data and credits and 10,324,463 bytes for seven questions across two shards. Repeated the reads offline. Recovered [the primary Fixed Gears pass counts and work fractions](permanent.md#check-the-headline-numbers-in-python) directly from the 2,194,855-byte public subset. No model calls or new simulations.

## 2026-12-28 · Check the velocities behind a motor trace

The [Fixed Torque motion reader](fixed-torque.md#replay-a-launch-as-atoms) joined the first 12 measured launches to the public drawings. The Mac and Spark reconstructed 823 poses with 12,996,816 site positions and velocities. The largest discrepancy between a saved shaft speed and the speed recovered from atomic momenta on the Mac was below 5 × 10⁻¹⁷ rad/ps. A fresh wheel matched those numbers without a model, simulator or network. All 24 endpoints survived an extended XYZ round trip. Thirty-five tests passed on each computer. The full measurement panels are still in progress.

## 2026-12-28 · Separate the effects of shaft spacing, axial shift and starting tooth

The [six new mountings](mounting-changes.md#when-did-each-change-help) took 4,608 launches. Changing one setting at a time from the original lowered the score in all three cases. Changing the span and axial offset together gave 146 complete installations, compared with 124 originally and 149 for the full self-play design. The order-averaged span contribution to score was +0.10257, ranging from −0.05923 to +0.26627 over the four comparisons. The two least reliable mountings had the highest brake fractions on the 227 shared passes. Replayed the saved results and portable data on both hosts.

A clean build of the public code at `b37fdac` passed 1,888 tests with 111 skips. With the local datasets and simulation caches, 1,998 passed on the Mac. The remaining module required Triton. Both tests in that module passed in the Spark environment. The five PettingZoo warnings cover the different action and observation spaces of the two players.

Published [Mounting Changes](https://huggingface.co/datasets/nicktitterton/atompile/tree/mounting-changes) as a public work in progress. An anonymous download recovered the same 20 files totaling 2,697,066 bytes. The additional [paired interaction calculation](mounting-changes.md#check-the-interaction-in-two-small-tables) uses only the two public panel tables. No paid compute.

## 2026-12-28 · Commit to training against steady torque

The main Fixed Torque panel produced 10 complete installations for the winner under prescribed speed and 13 for the original. The longer and finer checks are still running. Locked the [new motor searches and held-out comparisons](motor-league.md) before drawing any new installations. This will test the surviving physical machines and the last language model checkpoints separately, including a search with supervised weights frozen. The Spark inference service stays online. No paid compute planned.

## 2026-12-28 · Check the first steady motor search round

The first [known-cut control](motor-league.md#reproduce-the-steady-motor-search) used 240 launches. All 48 initial launches completed but only 16 passed. Local mounting changes replaced all twelve parents and improved the unshaped score in eight cases. Reconstructed the contacts, speed, work, token lengths and choices on both hosts. Thirty-three tests passed on each machine, including a simulated restart and a check that changing one greedy edit invalidates a deployment. The language model has yet to play this motor game.

## 2026-12-28 · Exercise a steady torque edit without an adapter

Added a [single-edit CPU command](motor-league.md#ask-for-a-repair-under-steady-torque), saved decision replay, a guarded native model path, and PEFT export checks. The hand-written edit `006000059005007000` on the example brief raised the score from 0 to 0.89863 on the Mac. The saved contacts and scores checked on both hosts. This is an illustration with the prior cut pair, separate from the reserved model tests. The CPU replay rejects a manual record presented as a model answer.

## 2026-12-28 · Test the permanent gear designs under stationary load

The [128 measurements](permanent.md#what-held-at-rest-and-turned-under-load) covered the self-play winner, original winner, fixed rule and intact controls. On the same 16 installations, 13 trained machines passed all three rigid motion panels and six held both signs with flexible teeth. Five did both. The original had 11, 13 and nine respectively. Checked all positions with a second AIREBO build and recovered the 11 [eligible force-only restarts](../reports/fixed-relax-plan.json) for a separate sensitivity test. No model selection uses these results.

## 2026-12-28 · Record the motor inputs for 96 direct edits

Completed 384 launches on new installations and checked all saved contacts on a second processor. Both hosts verified the same input records. The [Motor League reader](motor-league.md#read-motor-league) recovered these 96 sets of four measurements and the separate 240 training starts in the first mutation round. All 57 tests passed on both hosts with the recorded data. Model proposals and held-out fine simulations are pending.

## 2026-12-28 · Check all eleven force-only misses in the fixed gears

[Eight additional positions passed](permanent.md#what-changed-after-more-iterations). The original held both signs on 14 installations and self-play on nine after these numerical checks. Seven self-play installations now passed the stationary check and the three moving panels. The original stayed at nine. Both computers recovered the same trials and scores. The largest difference in a force component was 1.12 × 10⁻¹⁰ eV/Å or less. The [restart guide](static-load.md#restart-data-and-verified-lineage) shows how to recover the counts.

Confirmed the Rotor S8 and H16 drawing hashes and notice in the Motor League card. A partial archive of 1,200 search launches and 384 observation launches survived a Parquet round trip with the decisions, offers and conditional reply probabilities unchanged.

## 2026-12-28 · Recheck torque on the permanent designs

The Mac completed [2,976 starts](fixed-torque.md#what-happened-when-the-motor-could-slow-down) in 554,519,928 steps. Both hosts checked 253,518 saved states against a separate contact evaluator and recovered the same comparison. All four starts passed on 10 of 192 installations with the self-play mounting, 13 with the original and nine with the fixed rule. For self-play versus original the 90% interval was −5.21 to +2.08 percentage points. The advantage at prescribed speed did not carry over. On the first 24 installations, 29 of 288 individual pass decisions changed with a smaller step. On the first 32, a threefold increase in duration changed 57 of 384.

Both hosts rebuilt the fixed stationary comparison and two solver sensitivity tests from the portable [Gear Balance records](static-load.md#restart-data-and-verified-lineage). The first export recovered the integer 10 Å core radius as a double. The reader now checks equality and uses the plan's original JSON type for the signed record. The archive contents and the observations stayed identical.

## 2026-12-28 · Publish stationary states and motor trajectories

[Gear Balance](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-balance) and [Fixed Torque](https://huggingface.co/datasets/nicktitterton/atompile/tree/fixed-torque) are public WIP datasets. Both computers verified their tables. A signed-out [download](../RELEASE.md#download-the-follow-up-experiments) checked the new releases against the manifest hashes. The registry now covers 28 additional datasets and seven model releases. The [guide](../examples/data/tables.html) has 470 splits across 33 dataset editions and 1,043 checked download plans.

The [stationary](static-load.md#restart-data-and-verified-lineage), [steady motor](fixed-torque.md#reproduce-the-counts-from-one-table) and [ASE](fixed-torque.md#replay-a-launch-as-atoms) reader examples all ran from a new signed-out download and again offline. On the Mac, the reconstruction from all 253,518 retained poses recovered the angular speeds with maximum error 8.33 × 10⁻¹⁷ rad/ps. These are rigid motions.

## 2026-12-28 · Check an edit under steady torque without the training stack

Added [nanollm steady](motor-league.md#test-a-repair-with-a-constant-motor). The base wheel reproduced all eight 5 fs outcomes from the earlier hand-written command on the Mac. The edit passed all four starts again at 2.5 fs. Warm reverse missed the support and speed tests in the longer drive. Two independent methods found the same [minimum reduced distance](motor-league.md#inspect-the-closest-atom-pair) in each seated launch. Both hosts passed 45 tests of the commands, actions and replay. The Spark also verified the motion of every reconstructed atom from Fixed Torque. On the Mac, all 5,952 Extended XYZ endpoints survived serialization and reloading.

The four constant-command bevel runs and both reverse crossover runs matched the earlier feedback trajectories up to their respective command switches. Full motion measurements are pending.

## 2026-12-28 · Commit the 96 reset repair choices

The Spark decoded 576 greedy replies in about 150 minutes with vLLM still available. Peak Torch allocation was 2.64 GB. Both computers verified [the 96 choices for each of three policies](repair-training.md#what-did-the-three-policies-select-on-requests-96-through-191). Among the twelve differences between reset and uninterrupted, each used the same alternate cut pair. The selection digest is `0f532ce5d16bc85ce9312d4b3da58244c76e4461fceac43c8102f38f4f204f84`. No fine result entered the decision.

Completed [all 5,760 training starts](../reports/motor-known.json) for the known-cut torque control. Of 288 turns, 204 replaced the parent and 149 of those improved the physical score. The twelve final machines all had different mountings. This control receives the diagnosis directly and does not use the language model. It still needs the same selection and test installations as the other searches.

## 2026-12-28 · Inspect the atoms limiting clearance

The [closest contact example](../examples/assembly/contact.html) comes from the base wheel with the hand-written torque edit. It shows the sites and bonds at each machine's measured minimum reduced distance in four starts. The view rotates about the separation vector. Both hosts verified the atom IDs, the distance and a three-bond neighborhood. All 18 steady motor tests passed on each host. The wheel reproduced the same measurements for a typed edit and a recorded manual response.

## 2026-12-28 · Lock the remaining second attempts and expose a training round

[The second 96 choices](repair-training.md#which-second-attempts-won-on-requests-96-through-191) are ready. Both hosts checked all 1,048 additional 20 fs starts. The trained fallback agreed with the rule on 94 deployments. We will compare the two mounting targets after transfer.

Added [a four-proposal Gymnasium task and a PettingZoo opponent](motor-league.md#play-one-training-round) for the motor experiment. Both hosts passed 39 checks including the original two-attempt games. On the Mac, live integration recovered the training prompts, rewards, advantages and retained machines for Known round zero lane zero and round 19 lane seven. One retained a child, the other the parent. A separate clean checkout of the preceding public commit passed 1,929 tests with 116 skips and five warnings.

## 2026-12-28 · Replay the known-cut torque search as environment transitions

The [offline iterator](motor-league.md#build-offline-examples-for-the-same-game) reproduced all 288 training decisions of the Known control from the four training tables. Both processors agreed on the prompts, actions and 204 promotions. Per-reply rewards differed by at most 5.56 × 10⁻¹⁷. The published labels are preserved as measured. Both hosts passed 51 tests including shuffled and corrupted examples, unsupported actions, timing and diagnosis checks. The Motor and Frozen searches still need their checks.

## 2026-12-28 · Shorter games and one known edit

With [two-round episodes](repair-training.md#did-short-episodes-improve-repairs-on-a-changed-installation), GPT-OSS passed 286 of 384 starts on changed installations, up from 249 with continuous self-play. All 12 changed deployments improved and seven more installations passed all four starts. The primary paired score difference was +0.05174 [0.03072, 0.07442]. Both hosts verified the analysis and the [single-cut comparison](repair-training.md#did-the-reset-policy-reproduce-a-single-cut-rule). On all 96 requests the reset model reproduced a rule that installs 000/059 in place when the first test improves. Fitting that cut unconditionally passed 313 starts.

The [Repair Episodes training data](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-episodes) and [reset adapter](https://huggingface.co/nicktitterton/nanollm/tree/repair-reset) are public WIP. Both hosts verified the exports. Ten PEFT tensors and the data reader matched anonymously. The [cross-release check](data.md#how-many-requests-are-distinct) took 7,803,322 bytes without weights and reproduced offline. It found no exact installation overlap for the 192 test requests. All six starting builds were familiar. The offline guide now covers 34 editions, 484 splits and 166 schemas. The existing 470 splits retained their transfer estimates.

The integrity check detected that a new torque setup had changed a helper pinned by Fixed Gears. Restored the published helper, isolated the setup in the steady motor command and added a test for the archived scripts and inputs. The motor and fixed-speed checks pass on both hosts. The fresh base wheel repeated the manual motor case with four passing starts after the edit.

## 2026-12-28 · Build training files across both repair leagues

The [combined export](rivals.md#train-on-both-gpt-oss-leagues) checks the 24 shared decisions and 96 duplicated proposals before excluding them. Fourteen further prompts match exactly across runs. Pooling their proposals and including Rivals gave 2,755 distinct prompts, 1,305 improving repairs and 1,664 preferences at zero minimum margin. The audit keeps each original diagnosis even where the training label uses the observed fault.

The [three JSON Lines digests](../reports/repair-pool.json) matched between the two hosts, a 4,963,187-byte anonymous download and a base wheel with no Torch. Both hosts passed 25 focused checks. The eight original Rivals output files remained byte-identical.

## 2026-12-28 · Keep the Mac available

The last full checkout run on the Mac passed 2,082 tests. Its ten warnings concern differing PettingZoo action and observation spaces for designer and tester. The two tests in the module that needs Triton passed on the Spark with CUDA hidden. Future large checks, exports and simulations will use the Spark by default. The remaining fixed-speed, torque and flexible motor comparisons will report the host used for each replay.

## 2026-12-28 · A second attempt at a better mounting

On [requests 96 through 191](repair-training.md#did-the-trained-mounting-help-on-the-second-group), aiming a repeated proposal at the mounting found in self-play raised transfer passes from 294 to 326 compared with aiming at the best original mounting. The paired gain was 0.09867 [0.06282, 0.13548]. The rule using the same trained target reached 321. Only sessions 96 and 108 distinguish the rule and the trained fallback. The Spark repeated the analysis against the public training and deployment tables after verifying the new measurements.

## 2026-12-28 · Compare designs from the public tables

The [comparison command](data.md#compare-two-machines-without-running-a-simulation) reproduced the fixed-speed score change of +0.11301 and the fixed-torque all-four change of −0.01562. The two downloads came to 3,532,826 bytes. On the Spark, an anonymous download and an offline reader wheel agreed. The tests checked the counts, common work fractions and paired intervals in both reports on all three panels. The reader uses the saved acceptance flags and work measurements. Repeating the original dynamics requires the simulators.

The previous tree passed 2,084 tests with all optional fixtures present on the Spark. A wheel built after compiling the native kernels in a checkout without Git metadata included local shared objects. Explicitly excluded these from the portable wheel. Verified that the rebuilt wheel retained the C sources and ran without Torch or the training environment.

## 2026-12-28 · Select the six fixed-speed machines

The supervised designer with [fixed weights](controls.md#how-far-did-the-searches-move) finished all 24 rounds. Its four replies all repeated the parent on two decisions, compared with 133 for the updating model. The Spark replay verified the shared first round and reconstructed all 17,040 new launches across the controls.

On the [24 validation installations](controls.md#which-machines-won-validation), the known-cut search had the strongest average lane at 0.50510. Updating GPT-OSS supplied the best single machine at 0.64328, ahead of frozen GPT-OSS at 0.61369. Recorded all six selections before running any of the 192 test installations. The primary comparison remains updating minus frozen.

## 2026-12-28 · Did updating GPT-OSS improve the hardware?

The [fixed-speed test](controls.md#did-updating-gpt-oss-improve-the-machine) gave 144 complete installations with updates and 137 without. A simple search using known cuts reached 144. The primary mean difference of +0.02004 [−0.01091, +0.05121] was inconclusive. The finer and longer tests each gave the updating designer one more complete installation than frozen GPT-OSS. The Spark reconstructed the controls, all validation choices and all test results with the [public tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/designer-control).

## 2026-12-28 · Exchange the motor commands

The [six flexible trajectories](bevel-open-loop.md#which-drive-tracked-the-target) added 1,256,250 force steps. Constant torque had an error 0.01070 higher than instantaneous feedback at 0.1 fs and 0.02027 lower at 0.2 fs. In reverse after 24.5 ps, exchanging the commands accounted for −0.18807 of the −0.19218 error difference. The Spark repeated the force calculations with the same build, verified all 870 states with ASE and recovered the comparison from the interval tables. [Bevel Open Loop](https://huggingface.co/datasets/nicktitterton/atompile/tree/bevel-open-loop) shares early frames with Bevel Pitch.

One local read on the Spark aborted during interpreter shutdown after opening all seven tables. The release checker now finishes the first physical shard in bounded Arrow batches on Linux as well as macOS. Two subsequent reads and the public staging checks passed. The supplement index now reads the original Repairs digest from its nested dataset receipt.

## 2026-12-28 · Train with steady torque

[GPT-OSS-120B](motor-league.md#what-changed-during-training) completed 24 further live rounds and 5,760 new starts. The 184 accepted moves included 129 increases in the unshaped physical score. The last six rounds changed 269 of 288 proposals. The Spark rechecked the saved prompts, sampler, contact measurements, tester and retained builds with the GPU hidden. The frozen search uses the same first 240 launches.

The [new public releases](../RELEASE.md#download-the-follow-up-experiments) bring the supplement index to 31 datasets and eight model releases. Verified 1,522 files and 11,416,595,259 bytes anonymously on the Spark. The standalone wheel reproduced all three hardware comparisons. The directory covers 502 splits in 36 dataset editions with 1,109 size checks.

## 2026-12-28 · Test one gear pair under both drives

Applying all 1,024 combinations of the existing carbon rows to each gear produced 187 distinct admissible shapes per rotor. The model had 44 of these. [The comparison plan](two-drives.md) commits to testing all 143 additional shapes on each side, with equally many opportunities to try the original menu or to adjust only the mounting. It uses the last machines from each self-play run. The motor search with frozen weights is still in progress.

The Spark verified all 2,572 files in the preceding public tree. The offline suite passed 2,101 checks. The pending Motor League reader test requires the finished release. Ten PettingZoo warnings concerned differences between players' observation and action spaces.

## 2026-12-28 · Match the original teeth and drives

The [two-drive implementation](two-drives.md#reproduce-the-search) reproduced the atoms, bonds and caps for the original 44 cuts on each of the two gears. All eight results for the first Fixed Torque installation at 20 fs matched the earlier paths. The 284 new draws, including the 192 test installations, were distinct from one another and the prior offers and evaluations checked by the code. The Spark passed 13 focused tests. The two-drive search will use the Spark's CPUs.

## 2026-12-28 · Select four parents and check the atom changes

After 2,304 starts and 78,597,556 integration steps at 20 fs, lanes 1 and 7 from the fixed-speed run and lanes 1 and 4 from the motor run entered the [three searches](two-drives.md#three-searches-with-equal-budgets). The first comparison has 858 proposals and 853 physically distinct machines. One parent uses a driver cut, mask 64. All use follower mask 963.

The earlier full mask catalog on S8–S16 and the new catalog agreed on the mapping from S8 edits to masks. The [compact geometry tables](two-drives.md#recover-the-atom-graph) also reproduced all 187 H16 variants. The two geometry files in a temporary export took 713,261 bytes. The Spark passed 13 archive checks and 27 comparison tests. Two reader tests await the corresponding public releases.

## 2026-12-28 · Replay eight starts on one machine

The [two-drive replay](two-drives.md#run-one-transmission-on-cpu) ran offline in an isolated wheel on the Spark. All eight decisions and their failure reasons agreed with the original Fixed Gears and Fixed Torque tables. The largest brake-work discrepancy was 0.000249 eV. At fixed speed the machine passed all four starts. On the steady motor, only the forward start from rest passed, with second-half speed 90.03% of target.

The wheel reproduced the 187 canonical masks for each rotor. The viewer checks the extremal frames and the closest atom pair against the original integration before export. Both the wide and narrow layouts passed offline rendering checks.

## 2026-12-28 · Separate cuts and mountings in training prompts

The published replay tree passed 2,142 tests on the Spark. Two reader checks await the public tables. The new [training exporter](two-drives.md#turn-the-search-into-training-examples) constructs matched choices from the search schedule. The screening compares tooth cuts at fixed shaft positions. The four adjustment rounds compare shaft positions with both gears fixed. All 34 tests of this and the earlier repair exporters passed, using synthetic scores on the two-drive schedule while the real search runs.

## 2026-12-28 · Compare cuts on matching shafts

The [first screen](two-drives.md#did-cutting-the-teeth-usually-help) finished 27,296 starts at 20 fs. A new cut beat keeping the parent shape in 9 of 286 paired proposals. A cut from the original menu beat keeping the parent shape in 16 of 286. The 24 survivors from each group will now face 12 different installations. Reconstructing the comparison from the table builder agreed with counting the verified simulator records.

The [supervised motor designer with frozen weights](motor-league.md#what-changed-during-training) completed its last 23 rounds on the Spark after sharing the first round with Motor. It improved the unshaped physical score in 111 of 288 decisions. The updating run did so in 129. The first-round records agreed. The Spark verified the frozen policy's stored tokens, tester, proposals, promotions and contact sample checks. Validation and the collection of single edits are in progress.

## 2026-12-28 · Lock six machines before the motor test

After [5,184 validation starts](motor-league.md#which-designs-reached-the-steady-motor-test), Motor chose driver cut 007 and follower cut 059. All other winners kept the intact driver with that follower. Speed and Openings chose exactly the earlier Trained and Original machines, so eight labels refer to six builds. The Spark verified 355,704 sampled states and reproduced the selection. The [published choices](../reports/motor-selection.json) precede the 192-installation test and both repeats. No test result entered the selection.

## 2026-12-28 · Commit the 288 torque edits

On [96 common requests](motor-league.md#what-did-the-three-adapters-propose) the greedy Motor adapter changed 48 mountings. The supervised adapter changed six and Speed changed none. Every Motor diagnosis was a clearance fault, matching only the majority label. The [saved programs](../reports/motor-edits.json) imply 840 fine launches including the openings. The Spark verified the prompts, distributions and choices before any of these fine measurements. The vLLM service still passed its health check after generation.

The CPU [environment replay](motor-league.md#build-offline-examples-for-the-same-game) recovered all 864 training decisions counting both copies of the shared round. Every retained machine and every per-reply advantage agreed. The largest discrepancy from a zero sum of the two players' rewards was below 1.12 × 10⁻¹⁶.

## 2026-12-28 · Specify a separate check of the assignment of edits

Across 96 requests, Motor proposed only two or three physical answers per opening. The [reassignment plan](motor-league.md#does-it-matter-which-installation-gets-each-repair) asks whether the chosen edits go to installations where they work better than random assignment within opening. It also completes the 000 / 059 control. We inspected the committed actions before specifying this check. The fine tests were running and their results had not been inspected. This exploratory analysis does not change the published tests or train a new policy.

## 2026-12-28 · Test reassignment with known answers

The [implementation](motor-league.md#repeat-the-reassignment-check) found the expected 113 missing pairs on 82 of the 96 installations. Synthetic outcomes with a perfect response match scored above every shuffle. With a constant answer all 8,192 shuffles gave the original score. The Spark passed all 35 checks of the assignment, archive, editor and panel interfaces.

## 2026-12-28 · Score hardware and one-shot repairs separately

The [192-installation hardware comparison](motor-league.md#did-training-under-torque-improve-the-machine) found no clear advantage from training under steady torque. The mean score change from Speed to Motor was +0.00304 with a paired 90% interval of −0.02505 to +0.03106. The counts of installations passing all four starts were 14 for Speed, 16 for Motor and 24 for the original opening. Motor passed the clearance check more often and the shaft force check less often than Speed.

On the [96 editor requests](motor-league.md#did-one-motor-repair-help), Motor passed 179 of 384 starts, Supervised 154 and Speed 171. Motor improved the mean score by 0.03925 [0.01509, 0.06429] over Supervised. About 78% of that improvement came from one starting assembly. Motor got all four starts right in seven cases. These estimates use all committed answers.

## 2026-12-28 · Retest the best 24 before refining their mountings

Retesting [72 entries](two-drives.md#how-did-the-top-24-hold-up) on the same twelve new installations changed the top design in each group. New passed all eight starts in 5 of 288 cases, Catalog in 14 and Mount in 9. All eight advancing Catalog machines kept the original H16 follower from their self-play parent. Eight lineages per group continued into the four mounting rounds.

## 2026-12-28 · Reassign the same repairs

The [452 extra starts](motor-league.md#did-the-editor-match-repairs-to-installations) completed the set of measured options. Motor scored 0.24543 versus an expected 0.23638 after reassignment. Of 8,192 shuffles, 873 matched or beat the actual assignment. The fixed cut rule passed 173 starts compared with 179 for Motor. The score difference of +0.01206 [−0.01330, +0.03725] leaves its advantage uncertain. All results use the same 96 requests as the one-repair test.

## 2026-12-28 · Repeat the torque comparison at a smaller step and over a longer run

All six builds kept every all-four verdict at half the step. [Individual starts](motor-league.md#does-the-ranking-depend-on-timestep-or-duration) changed 34 times out of 576. With three times the duration, Motor and Speed each passed 58 of 128 starts and all four on two of 32 installations. Frozen passed 68 starts and all four on seven. The 5,952 hardware measurements, including these repeats, took 1,099,641,696 integration steps on the Spark. The smaller and longer panels repeat the initial test installations.

## 2026-12-28 · Load the released Motor Repair weights and try the example

The [adapter](motor-league.md#get-the-released-motor-adapter) passed the compact, PEFT and Transformers checks. A [fresh response](motor-league.md#try-the-same-edit-on-two-installations) from the full GPT-OSS-120B base and the exported weights made the same edit as the first held-out response. Three of four starts passed on the example brief. None passed on the first test installation. Both had support faults and both were labelled as clearance faults.

The first attempt at the wheel test used a reader environment missing the declared safetensors dependency. A private test environment with all five base dependencies reproduced all 16 verdicts, failure lists and brake work readings on the Spark. Five CPU tests checked the editor and its format, including the recorded response in Git. The verification uses no optional private recordings for those cases.

## 2026-12-28 · Publish Motor Repair and Motor League

The [Motor Repair adapter](https://huggingface.co/nicktitterton/nanollm/tree/8fa062bfebd8b89e005b06ead5908d67b95366ff) and [Motor League dataset](https://huggingface.co/datasets/nicktitterton/atompile/tree/29cc855f9208b613a045a030b3e7b2bc49ebd21d) are public WIP branches. The Spark checked all [41 follow-up archives](../reports/hub-research-check.json) without sign-in against 1,577 local files containing 11,772,968,638 bytes. The streaming sample matched. The original v1 branches are unchanged.

Two replays from the 848 receipts on the Spark agreed on all Motor League tables. A fresh [6.54 MB training download](motor-league.md#build-offline-examples-for-the-same-game) recovered all 852 decisions. The comparisons needed 1.91 MB for hardware, 0.99 MB for repairs and 0.95 MB for reassignment as separate downloads. Using just the small tables, the reader repeated all 8,192 shuffles and reproduced the reported 873 that matched or beat the policy. The wheel built from this checkout reproduced both score differences without Torch. All 51 focused tests passed.

The [table guide](../examples/data/tables.html) now covers 37 dataset editions, 524 splits and 176 schemas. The Spark checked 1,153 download plans and the desktop and mobile layouts agreed on the estimates. The Mac handled authenticated publication and a short single-process check of the offline guide. The Spark handled packaging, the full dataset reads and the simulations.

## 2026-12-28 · Extract repairs from measured work under torque

The [steady motor exporter](motor-league.md#export-measured-repairs-and-preferences) uses only three training tables. A separate check with the four-table game reconstructed all 852 decisions, 3,408 replies, physical scores and survivor choices. The score used in self-play includes a proximity bonus. On 71 decisions the retained score before the bonus fell below the best available physical score. Only one gap exceeded 0.01.

After grouping 26 repeated prompts and keeping one entry per physical machine in each decision, we found [396 supervised improvements and 592 preference pairs](../reports/motor-lessons.json). Seven repeated scores differed by less than 2.5 × 10⁻⁹. With a strict margin of 0.05 the counts fell to 277 and 568. The Spark reproduced both exports with an isolated base wheel and again from just 5,419,665 bytes of inputs including credits. All 62 focused checks passed, including comparison with the saved checksums. These examples did not enter the released weights.

The Spark also finished the Motor League release check on the public tree before this addition. It passed 2,168 tests. The check for the upcoming Two Drives tables skipped pending the data.

## 2026-12-28 · Choose a machine and an installation simultaneously

The [two-drive environment](two-drives.md#play-against-an-installation-tester) now accepts two simultaneous PettingZoo actions. It exposes the menu before each player commits and reveals just the selected pair of pass counts afterwards. Training on the archive uses the same prompt and action order as the choice exporter. The live environment takes new machines and draws fresh installations. Neither environment changes the original search.

For the [live example](two-drives.md#try-your-own-machines), the Spark simulated 64 starts on four fresh installations at up to 20 fs. Keeping the old driver scored higher in the mean but lower at the hardest installation. At 5 fs on that installation the counts were still zero and one out of eight. The environment tests checked visibility, simultaneous actions, padding, random seeds and the saved request. The Spark passed 75 focused tests. Reading the full public choices awaits the two-drive release.

## 2026-12-28 · Fix the two-drive selector comparison

The [new selector plan](drive-selector.md) separates choosing complete machines from creating them. It uses only the training menus to fit the final attention layer of GPT-OSS-120B, then compares two forms of policy training with the same feedback. The 48 four-installation requests will use the six validation winners of the original hardware comparison. This plan precedes selector fitting, two-drive validation and the final panels. The mechanical search and its primary comparison stay unchanged.

## 2026-12-28 · Verify the selector on synthetic rewards

Two small GPU exercises used the full GPT-OSS-120B network with synthetic scores. The first checked gradient updates, memory pressure and a second way to compute the last layer. The second reloaded all adapters, recovered the logged objectives, and used a separate synthetic menu for predictions. The largest absolute logit difference between computation paths on the latter menu was 0.0371. Both paths picked the same machine for all four policies. We will retain both outputs for all 48 requests.

The Spark passed 80 focused CPU tests. Two public-data checks await the final measurements. The simulator on that host is still working on the last round of mounting adjustments. No physical labels from the two-drive study entered the pilot fits.

## 2026-12-28 · Connect the selector to the simulator

A [selector answer](drive-selector.md#try-the-selector) now includes one simulator request for each installation, with a common choice of hardware. The game also exposes the exact normalized inputs to both players before they move. The acceptance tests covered both menu sizes, action ordering, the physical units and rejection of inconsistent coordinates.

The Spark loaded synthetic factors in all four projections of the Transformers GPT-OSS model structure without loading its base weights. The PEFT updates agreed with the training formula on six test vectors per projection. The output vocabulary stayed unchanged. Of 65 focused tests, 61 passed and four await data. These checks precede the fit on the measured menus.

## 2026-12-28 · Finish the four mounting rounds

The last four rounds on the Spark used 36,864 starts. Of 96 [mounting decisions](two-drives.md#did-moving-the-shafts-help), 72 improved the pass score on their own training installations. Two more changed because of the work tie break. Across the seven training stages the simulator completed 73,280 launches, including early stops, with 2,492,705,639 timesteps. Validation started after replaying the training receipts.

The [GPT-OSS inputs](drive-selector.md#which-measurements-train-the-model) recovered 382 distinct menus with 1,429 options and 562,243 prompt tokens before padding. Of the 73,280 launches, 64,160 supply the training scores directly. They use 1,333 physical machines and 36 installations. There was no common best option across all installations on 147 of the 382 menus. The training input file has SHA-256 `d9176a50c365ca77f48bfb66503d71dba505be271d84ea3a629fce0f6882c199`.

## 2026-12-28 · Fit the GPT-OSS selector

The [three-way fit](../reports/drive-selector-fit.json) finished on the Spark before the two-drive hardware selection. GPT-OSS-120B processed 562,243 tokens across 1,429 prompts before padding. The optimizer used 144 supervised steps and then 240 steps per branch. The final block saw 7,309,159 prompt tokens across 13 passes. Each policy branch reused 8,020 measured action pairs five times. No new launch was needed during the gradient updates.

The 40-minute run kept the vLLM service online. The adapter trained 331,776 parameters, retained 3,423,283,200 bytes of input states on the host and peaked at 2,747,249,664 bytes allocated by PyTorch on the GPU. The Spark replayed the epoch objectives from the training logits with maximum mean error below 10⁻⁸. The fit report has SHA-256 `35554e1cf7afd912e6a01ac4e23a6cd86cbcfcb9ecd78f6a06ad5a32699db56a`.

Self-play made a best choice on [296 of 382 training menus](drive-selector.md#what-changed-on-the-training-menus). The uniform tester reached 300, supervision 283 and the original model 147. On inspection, keeping the incoming option would have reached 286. Self-play changed only two incoming tooth choices, while it changed 79 of the 96 mountings. The incoming option was withheld from the model as a label. It remains available as a control in the records. The held-out comparison has no designated incumbent.

## 2026-12-28 · Inspect the loaded teeth at a recorded step

[The pose exporter](two-drives.md#open-one-frame-in-a-molecular-viewer) reads a `nanollm drives` recording. It checks the original cuts, placement, measured geometry and minimum separation, then writes a bonded V3000 file, XYZ coordinates, atom provenance and a reusable request. It accepts failed starts that seated. It rejects unmeasured steps and starts that never seated.

On the Spark, ten focused tests passed. A new CPU wheel repeated the eight example launches and checked five events on each start without a compiler available during export. In reverse from rest under torque, the 8.0395 nN reaction peak at 97.019 ps and the 0.67631 minimum reduced distance at 293.888 ps involve different atom pairs. These times refer to the earlier Fixed Gears machine on Fixed Torque installation zero.

## 2026-12-28 · Check whether the same starts survived both repeats

The [repeat reader](data.md#which-starts-still-pass-after-both-checks) matches the individual starts on the first 24 and 32 installations and takes the intersection over the first 24. On Fixed Gears the self-play and original designs passed all four starts in all three runs on 20 and 17 installations respectively. On Fixed Torque they each retained three installations, with only one in common. The Motor League policies each retained one, at different installation IDs. These are checks on the existing test cases.

The Spark verified the four released studies with an isolated CPU wheel. The comparison tests passed 26 checks with the Two Drives public-table check awaiting results. A synthetic example tests the case where the number of passes stays fixed despite changes to individual launches.

## 2026-12-28 · Commit the nine machines before the two-drive test

The Spark completed 19,968 validation launches and 1,271,789,637 integration steps. A second pass recovered the [selection](../reports/two-drives-selection.json) from the saved measurements. Its SHA-256 is `028ec11aec7de70ff3a1675f816836808b6b4918cf31b9bce3aa9f8247cbfe8a`. The six winners and three controls are distinct.

New selected driver mask 832, Catalog 128. All six winners kept H16 mask 963. The [validation tie](two-drives.md#which-machines-survived-validation) went to Opening on work credit. New, Catalog and Mount each occurred in exactly one training prompt. The remaining three complete machines had no exact match in the selector training menus. No test launch had been run at selection.

## 2026-12-28 · Commit 192 choices before the blind comparison

After [fixing the nine hardware roles](https://github.com/NTitterton/atompile/commit/04a0140cee0c3fb281f156c9ce1b2a4084bd9a87), the Spark prepared 48 groups and scored each of the six validation winners once per group with four GPT-OSS policies. [All decisions and logits](../reports/drive-selector-choices.json) have SHA-256 `21701121811496841ebec9a675505b0604e43ebcc9fa7d947c7b6318c9f564a8`. The run took 645 seconds including pauses for the shared service. No physics outcomes from these installations were available.

Self-play changed 15 of the supervised choices. Both game policies chose intact S8 drivers and H16 mask 963 for every group. Using every query position in the last block changed five of the 192 decisions. We retain all of them as a sensitivity check and keep the original [last-query decisions](drive-selector.md#what-did-each-policy-choose) for scoring.

## 2026-12-28 · Explain changes in the last attention block

The [committed choices](https://github.com/NTitterton/atompile/commit/bb52bae5eb15f00f41d0009a2a06d0ea4afdd1d3) precede the first blind physical test. While the Spark ran those launches, we replayed the selector with the same weights and tokens. We inspected only the model computations. The first diagnostic stopped when an intervention moved a score for another machine in the same batch. The [revised check](../scripts/workshop/check_selector_precision.py) measures that effect and tests that restoring the original expert lists restores the original scores.

The replay recovered the exact scores of both methods. Seventeen corresponding scores used different expert sets. Every substitution exchanged experts 50 and 76. [Matching those sets](drive-selector.md#why-did-five-choices-change) resolved four of five decision changes. The change to the other score in the same batch was 0.0000153 and left every decision intact. Three focused tests passed. The [diagnostic report](../reports/drive-selector-precision.json) has SHA-256 `ae9c313e6d0884f743c46744483471de6680b68f4bda45e4768ad58c8f6faf6f`. No selector answer was replaced.

## 2026-12-28 · Plan paired language policies for a measured installation

[Shims](shims.md) takes three mountings from the two-drive validation selection and permits one correction to a known installation bias. The [plan](../configs/shims.json) fixes six choices, eight starts, two GPT-OSS-120B players, three training seeds and a paired comparison over 256 fresh installations. This is a separate experiment. The two-drive blind launches have completed and the repeat panels are in progress. We have not scored those decisions or used any of their outcomes to pick the options.

The Spark checked the proposed schedule against earlier draws and counted 73,176 distinct training launches across 1,536 installations. Ten tests passed, including recovery from partial receipts using synthetic data. No Shims measurement has started. The protocol has SHA-256 `2f7f87a321a5e917a87ce7e88967a383e695eef37df66ba8ebefff3eebafeb15`.

## 2026-12-28 · Verify the two language players before the fit

For [Shims](shims.md#reproduce-the-two-player-fit), the Spark read 1,536 distinct training prompts through the frozen first 35 blocks of GPT-OSS-120B. It processed 532,028 prompt tokens before padding with a maximum length of 347. Preparing the 3,397,386,240 bytes of BF16 states took 673 seconds and peaked at 2,711,510,016 bytes allocated by PyTorch on the GPU. The temporary training cache in Spark memory passed checksum and shape verification. No simulation outcome enters those prompts.

The [player check](../scripts/workshop/check_shim_players.py) exercised the actual optimizer, attention projections, supervised fork and two competing adapters with random binary rewards on the first 32 training prompts. All four sets of reloaded factors reproduced their saved scores exactly. A separate CPU calculation recovered the average objectives within 4.82 × 10⁻⁸ across 508 training examples including 384 game presentations. Peak PyTorch allocation was 10,049,348,608 bytes. The check discarded its factors. Twenty-one focused CPU tests passed. The full physical training panel is still running.

## 2026-12-28 · Play the first Shims training game

The first four training games cover 192 physical launches and 6,273,564 integration steps. A trial export on the Spark compared every field of those games and measurements and both finished rotors after loading through Hugging Face Datasets. All matched. Nine archive, game and environment tests passed. Two full-dataset checks await the final tables.

For [the first game](shims.md#what-can-an-opponent-exploit), no deterministic choice survives a tester who can anticipate it. A fair coin between D and E earns at least 0.25 against any simultaneous move. The [hindsight solver](../src/atompile/shim_game.py) checks the guarantees of both players. This example was inspected after fixing the training plan. It changes no labels, choices or evaluation rules.

## 2026-12-28 · Check resolution on the first training game

[Replaying all six choices](shims.md#does-the-example-survive-a-smaller-timestep) through the public drive CLI, the Spark recovered all the original installation inputs. At a step limit of 5 fs instead of 20 fs it reproduced 24 of 24 speed verdicts and 16 of 24 torque verdicts. The value against an optimal tester changed from 0.25 to zero. This additional replay uses training installation zero, outside any evaluation. It motivates checking more training labels while leaving the planned fit and decisions unchanged.

The Shims [model exporter](../scripts/workshop/export_shims.py) places the first seed's self-play policy at the root before seeing training or test performance. The remaining eleven adapters have separate directories. An export with artificial factors passed its integrity check and was rejected after modifying the tester weights. The combined package checks for Shims and Drive Selector passed 16 tests with one awaiting the completed archive.

## 2026-12-28 · Commit a check on 128 training labels per mounting

The [resolution plan](shims.md#are-the-training-verdicts-stable-at-5-fs) uses training IDs 0004 through 0131. We fixed the sample and comparisons after observing the first case and before running any refinement on the chosen 128. The [protocol](../configs/shim-resolution.json) has SHA-256 `15f366a7b5f494e04d9483dd991532a973f7f1238138a0ab7eb5ffb3c0c8bad0`. The expected 6,096 new physical launches use the original solver build. Fourteen focused tests passed. Three checks await measured releases.

The two-drive refinement completed and verified 1,728 starts and 462,687,568 integration steps. The longer-duration repeat is underway. No blind outcomes have been scored.

## 2026-12-28 · Correct the cold-start time check before scoring

The verifier stopped on the second 48-pitch installation. One batch of 72 starts had been saved. The second failed verification before a receipt was written. The two [expressions for the duration](two-drives.md#why-two-verifier-versions-appear-in-the-receipts) disagree at the final bit for some cold starts. A scan of the planned inputs found no change to any step count. We decided to keep the first batch outside the study, restart the full repeat and compare the rerun of that batch with its original readings. We have not scored the test, refinement or endurance panels.

The Spark passed 58 focused tests in an isolated checkout, including a fresh 42.4 ps example that rejects a one-increment change to either time field. Three checks await the complete archives. The updated verifier replayed the full prior search and validation, reproducing selection SHA-256 `028ec11aec7de70ff3a1675f816836808b6b4918cf31b9bce3aa9f8247cbfe8a`. The training-only Shims resolution comparison began separately on the original code.

## 2026-12-28 · Check the repeated batch and prepare the prediction replay

The Spark restarted the entire endurance repeat with [the corrected verifier](https://github.com/NTitterton/atompile/commit/3128c94d51a06f209c3964d30845f126d2b00b71). All 72 measurements in the first batch matched the preserved batch exactly. The original and repeated data have the same canonical digest `4cb94f5946f396405e1226d736d35dffc5f1d63f511b5e962c4608e50fe8bf85`. We count this installation once. The comparison checked equality without displaying any outcomes.

For Shims, 18 focused tests passed on the Spark. They include checking the in-memory digest against a saved prefix and detecting changes to each of 13 sets of synthetic scores. The [full adapter replay](shims.md#repeat-every-prediction-from-the-base-model) will use the original numerical stack once the policies have been trained and the bundle exported.

## 2026-12-28 · Reconstruct the comparisons without model dependencies

The new [Shims reader](shims.md#check-the-policy-results-without-a-model) recovered every planned paired score interval from synthetic labels and predictions for 336 games and 5,712 decisions on the Spark. The check covered all 13 contrasts per panel, the three seeds and export of the chosen machine to the CPU simulator. A separate synthetic fixture counted changes with duplicate builds at half the installations. Twenty-one focused tests passed. Three await the published tables. No Shims test outcomes entered this check.

## 2026-12-28 · Trace a changed label to the failing checks

Before completing the 128-site [timestep comparison](shims.md#are-the-training-verdicts-stable-at-5-fs), we added a descriptive [breakdown of changed launches](shims.md#inspect-individual-starts). It pairs distinct physical builds between the two step limits on the training subset and between the main and fine panels for the 32 repeated test sites. It checks the inputs, initial phase, time step and requested number of steps. These summaries cannot affect the choice of either player.

The Spark passed 13 checks of the calculation and the game viewer. One requires the published tables. On synthetic scores, an interaction check exercised 480 selected cells and 54 policy selections, checking all 534 resulting simulator requests. No synthetic example is part of the release.

## 2026-12-28 · How often does a training winner survive at 5 fs?

The Spark completed and verified 6,096 new launches and 813,099,864 integration steps on training installations 4 through 131. The [resolution report](../reports/shim-resolution.json) records 421 changed torque verdicts across 3,072 action and start pairs (13.70%, paired 90% interval 11.98–15.46%). Only five more pairs passed in aggregate. On 19 installations the sets of highest-scoring actions had no overlap. The [analysis](shims.md#what-changed-when-we-reduced-the-step) distinguishes the 416 changes on distinct physical runs from the letter-weighted total. Sixteen focused tests passed on the Spark.

The diagnostic has its own split. The players will see only the original 20 fs training outcomes. The Two Drives endurance repeat and the rest of the Shims training simulations are still in progress.

## 2026-12-28 · Can we trust a 5 fs winner?

The [next comparison](mounting-repeats.md) pairs 128 Shims training installations at 2.5 and 1.25 fs with the existing 20 and 5 fs measurements. At the first 64 sites it also triples the travel at 5 and 1.25 fs. We set the sample and the [primary comparison](../configs/mounting-repeats.json) before measuring these new panels. No held-out choices or results enter this diagnostic. The published Shims protocol stays unchanged.

A pilot on mounting A at the excluded training installation zero completed 32 launches and 20,645,502 steps on the Spark. It exercised all four new settings, including the first force, clearance and phase violations and the two speed windows. The pilot contributes no data. After syncing the required reader to the isolated checkout with the [updated verifier](two-drives.md#why-two-verifier-versions-appear-in-the-receipts), 29 focused checks passed. Synthetic tests include changed joins, tied winners, missing windows, truncation and omitted coarse labels.

## 2026-12-28 · Start the training repeats and test an independent reader

After [publishing the comparison](https://github.com/NTitterton/atompile/commit/e9ab38417641b6087c01a6036fb1c6daa9c6007b), the Spark started the first 6,096 repeats at up to 2.5 fs on six background CPU workers. No additional model is being fit to the repeats.

[The base reader](mounting-repeats.md#check-the-labels-without-a-model) reproduced all seven planned comparisons on synthetic training games and matched the speed-window counts from the simulator's report code. The Spark passed 35 focused checks in the isolated checkout. Those checks cover omitted and duplicated measurements, the six- and four-panel cases, preservation of nulls through Parquet and the boundary between training and evaluation.

## 2026-12-28 · Compare the nine machines and the locked selector

The Spark completed the 32 longer installations with 2,304 starts and 914,478,444 integration steps. The fresh-process verification reproduced the endurance digest `ce5046be3cf638231c2574accada0913fb943d86a9bd499af440c9b41aba0166`. The search, validation, blind panel and two repeats together contain 111,104 starts. We counted the repeated first batch only once.

[New passed all eight starts](two-drives.md#did-the-additional-tooth-choices-help) on 13 of 192 installations and Catalog on 9. The paired difference of +2.08 percentage points has a 90% interval from −1.04 to +5.21. New used more energy for each drive on their shared passes. It delivered a lower fraction at prescribed speed and a slightly higher one under torque. Leaving New's original parent alone passed 17 installations. The direction of the effect of the new tooth cut depended on the shaft placement.

The [self-play selector](drive-selector.md#did-the-opponent-improve-selection) scored 0.35905 and the supervised policy scored 0.36003. Self-play beat supervision on seven groups of four installations, tied on 33, and lost on eight. Their paired difference was −0.00098 with a 90% interval from −0.01302 to +0.01107. The uniform tester during training scored 0.36491. With six groups in common, reducing the step from 5 to 2.5 fs changed the self-play difference from −0.00521 to +0.02344.

The archive replay recovered all 382 training menus and the exact result digest `86c7eaa7e5fea11bbe6f73fdcf49bc4afc0ae6ed1cfe3160a1a8d42382e2ec18`. A fresh GPT-OSS call on the Spark using the exported self-play weights matched all six original scores on request 0 and picked Mount. Starting from the base checkpoint again and loading each exported adapter reproduced the original [precision check](drive-selector.md#why-did-five-choices-change) on all 288 offered options under both attention calculations. The check found zero group discrepancies against either set of saved answers. The two methods still give five different choices. These are repeats on one numerical stack.

## 2026-12-28 · Release Two Drives and Drive Selector

Published [Two Drives](https://huggingface.co/datasets/nicktitterton/atompile/tree/d2c0c794f0ee8b26f4a1c5f747dd48ebffdaca2d) and [Drive Selector](https://huggingface.co/nicktitterton/nanollm/tree/aa9a5a6be02a5d65f20f1db781713ab457acc68c) as public WIP branches. A fresh anonymous check found 33 dataset and ten model supplements with 1,625 files and 11,826,606,406 bytes. A separate reader downloaded the test measurements, panels and training games from the public branch. On the Spark it recovered all 382 menus and the selector comparisons, and replayed the reward for every offered training action and installation. A wheel without Torch read the panels and recorded choices.

The [group comparison](../examples/assembly/choices.html) shows the six choices on all 48 groups. A script exercised 30 combinations of the controls and checked 720 pass counts. The in-app browser was unavailable for visual inspection.

Among the 24 installations with all three runs, New stayed successful on sites 5 and 8, Catalog on 5 and Ancestor on 0, 7 and 11. Self-play and supervision both succeeded on 0 across all three. The Spark reran the [first installation and the first shared repeat success](two-drives.md#inspect-a-passing-and-a-failing-start) with five machine and installation pairs. All 40 verdicts, reasons and brake work values matched the public table. We checked the bond graphs, closest sites, poses and source indices against both rotors. With New in reverse from rest under torque, atoms 1975 and 11744 were closest at the peak reaction on both installations. The reaction reached 9.27 nN on site 0 and 7.73 nN on site 5.

## 2026-12-28 · Trace the measured motion through a change in timestep

The complete Spark suite for [Two Drives and Drive Selector](https://github.com/NTitterton/atompile/commit/7c68117f2b0418fbf6ab197c3f4740c1f44cd8ac) passed 2,404 checks. Four others need the forthcoming Shims release. The work used the existing Spark with vLLM stopped. No new cloud charges.

The [continuous comparison](mounting-repeats.md#do-small-changes-in-the-step-also-change-the-motion) separates a change in pass decision from the change in force, clearance, phase, speed and work. It also compares pitches 8 to 16 on two independent runs at the same requested maximum timestep. That distinguishes a change in the first part of the trajectory from a failure first seen after pitch 16. The additional training panels are in progress. The measurements, derived targets and primary comparison stay as planned.

On the existing [20 vs 5 fs training check](../reports/shim-resolution.json), the reader recovered all 114 fixed-speed and 416 torque reversals out of 3,048 distinct starts per drive. No launch stopped early. Even among the 416 torque reversals the median absolute change in peak reaction was 1.81 nN. A change in speed could also reverse the verdict. The Spark passed 37 focused checks, including a synthetic reconstruction of all 30,432 training measurements across six settings.

## 2026-12-28 · Fit twelve GPT-OSS-120B adapters to the mounting games

The Spark completed [73,176 training launches](../reports/shims-train.json) with 2,461,368,138 integration steps. The training report and a second verification both gave `958eec64ff0f81e27f121b215515caa08e7ecea036dc3b9c41942ccd95532104`. On 339 of 1,536 installations at least one of the six mountings passed all eight starts. At 758, at least one start defeated all of them. These counts describe the training games at 20 fs.

All three [fits](shims.md#what-did-gpt-oss-learn-on-the-training-games) finished. The [checked report](../reports/shims-fit.json) has SHA-256 `2aa11efe6d32775046d7009c4793234fd068b72ff8c300ee963b6faff3117e27`. Each seed had 5,396 supervised presentations and 9,216 games per reward branch. The supervised policy nearly always chose E. Self-play chose A or D on 862 of 4,608 presentations of the training installations at the end of fitting. For every training installation the highest tester score went to reverse from rest under torque. We retained all twelve final adapters. None has been evaluated on test.

After seeing the training outcomes we specified an [energy check](shims.md#measure-energy-on-the-same-starts) on shared successes. This supplements the joint score and work credit. It uses only the original choices and planned launches. On synthetic games and energy measurements 23 checks passed on the Spark. The remaining check needs the published Shims data. The independent 2.5 fs training panel also verified 6,096 launches and 1,626,195,048 time steps. The 1.25 fs training repeat continues separately.

## 2026-12-28 · Commit the mounting and tester decisions

The Spark computed 88,695 prompt tokens for 256 held-out inputs after the [fit report was public](https://github.com/NTitterton/atompile/commit/3897631806251e913ea5912f8158b0a720965f72). Prefix construction took 153 seconds, and scoring all roles with both final-block calculations took 47 seconds. The [decision file](../reports/shims-choices.json) verified at SHA-256 `d1fa6a83e51dc2879bcf77bc44e13cb1e81fddceb7ca991e8009507dc38d6f60`.

Supervision and training against the uniform tester chose E at every installation and seed. The [self-play choices](shims.md#what-did-the-designers-choose-before-simulation) differ from E in 165 of 768 decisions at 96 sites. All three testers chose reverse from rest under torque as the most likely difficult start everywhere. Computing every query position in the last block changed five self-play choices. The original answers remain fixed. No Shims test launch has run yet.

## 2026-12-28 · Start the held-out Shims panels and check the last layer

The [choices](https://github.com/NTitterton/atompile/commit/6ebec764f04e1f30d4a1d56952169ac629a43827) were public before the first test launch on the Spark at 23:13 UTC. The test uses 13 CPU workers. Six others are measuring the separate 1.25 fs training repeat. We keep all three test panels closed until the last is complete.

The [last-block diagnostic](shims.md#why-did-site-31-change-by-so-much) used only stored inputs, weights and the committed choice file. It matched all 13,824 logits in each of the two recorded paths. The two paths used different sets of four experts in 21 of 2,304 calls across nine designers. Substituting the full-query expert sets recovered one of the five changed decisions, on site 31. The other four and a separate set of four changes with a batch of one in the last block all retained the same experts at the final token. Seven focused checks passed. The [report](../reports/shim-precision.json) has digest `d367937952e4daf009f7a045e3367ffb52933283e7dcbcf485a355f2d8bf921c`.

## 2026-12-29 · Compare the committed choices at 256 new installations

The Spark finished [12,264 test launches, 1,536 at the finer step and 2,304 longer runs](../reports/shims.json) before we looked at the outcomes. The three panels required 1,661,097,912, 403,761,684 and 907,061,520 integration steps respectively. The checked report has SHA-256 `9f2320819650e8ffdd062c0130c80f00c39943482117683beb2c34f1dbd0641a`. These are rigid simulations on the original Spark.

The [primary difference](shims.md#did-self-play-improve-the-mounting) was −0.01196 in favor of supervision (paired 90% interval −0.02124 to −0.00326). Supervising on the best letter, training against a uniform tester and applying correction E produced identical choices. E raised the count of installations passing every start from 10 with B to 23. Self-play passed 21, 22 and 20 in the three seeds. The lookup passed 27, with an uncertain score difference relative to E.

We compared the repeated settings on the same sites. The gap on the 32-site refinement subset was already positive. Halving the timestep shifted it by +0.00065. On the 48-site duration subset, tripling the number of pitches shifted the gap by −0.01563. Both shift intervals include zero. On the [2,912 shared successes at prescribed speed](shims.md#did-it-deliver-more-work-per-unit-supplied), self-play increased supply by 2.48% and brake work by 0.33%, losing 1.47 percentage points of delivered fraction. Under torque the change was −0.013 points.

## 2026-12-29 · Publish the mounting games and the twelve players

[Shims](https://huggingface.co/datasets/nicktitterton/atompile/tree/276baccdb3e964aa858c4935f5ada238bf95265b) contains 95,376 measured starts including training, test and repeats. [Shim Players](https://huggingface.co/nicktitterton/nanollm/tree/d14233bb717b7ed3950909cbb9db55599f304182) contains 12 final adapters plus their training and choice records. Both are public WIP branches. All [45 research branches](../reports/hub-research-check.json) passed anonymous checks from the Spark. Both v1 branches stayed fixed. No additional paid services were used.

The Spark reproduced the [23,552 logits and 3,328 actions](../reports/shim-replay.json) under each of the two batch calculations. A second pass verified the report. A new single-prompt call on the first test input reproduced the two selected actions but gave different logits. The CPU audit recovered the recorded results from the public data. The PettingZoo environment matched all 48 first-game rewards and drive requests. A clean wheel with training dependencies excluded recovered 39 paired score intervals, nine machine requests, the original timestep check and the [comparison on common sites](shims.md#what-survives-a-second-run).

The [training-only CLI](shims.md#choose-a-mounting-for-a-new-installation) recovered all four simple rules across 256 sites. A fresh [replay of eight deployments](shims.md#three-installations-you-can-replay) matched 64 pass decisions, failure lists, peak forces and brake work values. We checked the original atom IDs, graph, added hydrogen atoms and closest sites for all six short runs. In a separate demonstration both training rules passed seven starts and failed in different directions. The first self-play designer chose E there and its tester picked the failure.

The [table guide](../examples/data/tables.html) now lists 549 splits. Both mobile and desktop command checks matched 1,203 transfer plans. We fixed the integrity test fixture to create nested seed directories and checked that a same-size change to one nested adapter fails verification. All 95 guide and release checks and 19 policy and lookup tests passed.

The [game viewer](../examples/assembly/shims.html) replays 592 menus. The control test checked 480 cells and 54 policy selections and verified 534 exported requests. The in-app browser was unavailable for a visual check.

## 2026-12-29 · Check deployment one prompt at a time

The complete Spark suite for [the Shims release](https://github.com/NTitterton/atompile/commit/9c0077ce9f7304cfb22eb27530f8f9562515524e) passed 2,442 checks with ten PettingZoo warnings. A same-input, single-prompt run on the first installation gave different scores than its published batch despite agreeing on both choices. The new [batch comparison](shims.md#will-a-single-request-get-the-same-answer-as-a-batch) crosses two batch sizes in the first 35 blocks with two in the last block. We started a fresh prediction run while verifying the original training repeats. A separate 13 checks of synthetic changes and the original data passed on the Spark CPU. All published choices stay fixed.

## 2026-12-29 · Price a second attempt on the training games

We fitted a [two-try control](mounting-repeats.md#is-a-second-try-still-useful-after-a-finer-check) on the 1,408 training sites outside the repeat panel. E, followed by A if E failed, gave 0.45583 with the better score retained. E alone gave 0.40736. On the other 128 training sites a selection made at 20 fs switched 24 installations to A. With that choice held fixed at 5 fs, the gain over E averaged 0.02734. All nine checks passed on the Spark.

The 1.25 fs short panel finished 6,096 starts and 3,252,385,842 steps. The 48-pitch panels continue on the Spark. We have used only the previously published 20 and 5 fs measurements for the retry calculation so far. No changes to the planned comparison, measurements or training outcomes.

## 2026-12-29 · Define the Rebuild test before collecting new games

The [plan](rebuild.md) ties the next training decision to the 1.25 fs check of the two-attempt rule. The opening is Shims E. A single retry can change both the axes and the driver. We will seal the fit, then the proposed moves, then the assemblies to be tested, in three separate steps. A feedback check exchanges the reported failure directions and preserves the pass counts. We will keep the same actual draft when judging that proposal.

The Spark verified 1,408 eligible training sites, 384 fresh installations and the [planned panels](../configs/rebuild.json). The six panels would require 92,352 new starts. All 15 protocol and recovery checks passed. We have run no new Rebuild measurements or training. The long Mounting Repeats panels are in progress.

## 2026-12-29 · Check the information available to both Rebuild players

The [game](rebuild.md#try-an-observation-without-measuring-alternatives) uses only the draft outcomes to construct a prompt. The [training join](../src/nanollm/workshop/rebuild_inputs.py) matched the three original machines to their positions on all 1,408 eligible Shims sites. Swapping direction within the four pairs would change the feedback on 1,041 sites. The original draft prompts took 379 or 380 tokens with the pinned GPT-OSS tokenizer. We used artificial feedback for the input-length check on the new sites.

We tested ties, duplicate actions, the difference between an offered and an installed machine and the refusal to select from evaluation results. All 43 checks passed on Spark CPU, including the 48 PettingZoo action pairs on a synthetic failure and an already complete draft. No training or new physical outcomes entered these tests.

## 2026-12-29 · Compare one request with batched inference

The Spark twice reproduced the four paths in the [batch check](shims.md#what-changed-in-single-request-serving). Processing one request at a time changed 158 of the 768 self-play choices, including 60, 53 and 45 per seed. They touched 101 sites. Processing only the final block one prompt at a time changed four choices. The complete one-prompt route matched the earlier stand-alone example on the first site.

On the same physical measurements the self-play score increased from 0.41089 to 0.41390 in single-request serving. The difference from supervision was still negative at −0.00814 (paired 90% interval −0.01481 to −0.00203). Eight site and seed pairs lost an all-eight success, nine gained one. The [choices](../reports/shim-batches.json) and [score comparisons](../reports/shim-batch-scores.json) leave the primary deployment fixed. No extra simulations, training or cloud charges.

## 2026-12-29 · Separate batch width from padding in the frozen model

The [prefix trace](shims.md#where-do-the-batches-first-differ) tested the first eight Shims prompts on the Spark. Reversing row order left every measured real position identical. Replacing the right padding changed 316 of 2,771 real positions after the first block, with no change in their attention outputs or expert assignments there. Processing them one prompt at a time also changed the first attention output.

A [first-block intervention](../scripts/workshop/shim_dispatch.py) exchanged just the expert assignments at 301 padding positions and reproduced the full padding change on real tokens. Changing just their values and weights with fixed assignments changed none of those outputs. These tests isolate an effect of grouping in this stack. They do not generalize to every cause of numerical drift. Both GPU reports matched second runs on the same Spark, and all 28 focused CPU checks passed.

## 2026-12-29 · Match training prompts to deployment conditions

The [new training path](rebuild.md#prepare-the-players) uses a fixed width of 384 and one input per call through the frozen blocks. The 16-example optimizer batch stays the same as in Shims. We checked every next-token boundary on 1,408 eligible Shims drafts, totaling 534,152 tokens. The same check used synthetic observations at the 384 fresh sites.

All 52 focused tests passed on the Spark CPU, including synthetic optimizer forks, a stopped and resumed fit, damaged files and direction swaps. These are code checks. The numerical comparison on the training repeats will determine whether to use the fit.

## 2026-12-29 · Check Rebuild scoring on artificial outcomes

We tested the [paired analysis](rebuild.md#read-the-comparison) with artificial outcomes on all 384 fresh menus, including 11,520 rows of predictions, control decisions and tester actions. The test covered 384 draft screens, 384 grades, 32 refinements and 48 longer trials. A separate test makes the coarse winner lose on the finer grade. The retained choice stays in place and the measured loss enters the result.

The CPU suite passed all 93 focused checks on the Spark. These include the two matched comparisons of S8 cuts, an exhaustive small permutation check of reassigned proposals, both energy denominators and the number of launches covered by each policy. These tests were in preparation for the conditional experiment. No performance measurement for Rebuild is available yet.

## 2026-12-29 · Recover the installed machine from its graph and trial

The [Rebuild geometry reader](rebuild.md#restore-a-measured-start-as-atoms) can reconstruct the two intact rotors and three variants from five local graphs, including every added hydrogen and the two endpoints of its original bond. The Spark matched 33,624 original Shims starts to the selected training games. The 16,812 pairs had identical seating phases across drives. Both moments of inertia in each torque record agreed with the atomic masses and distances to the axis.

All 104 focused Rebuild checks passed, including the synthetic archive, shifted candidate indices when two actions coincide, cap identities, velocities, optional ASE conversion and rejection of damaged evidence. The comparison on the earlier records covers the draft and the first two actions. The remaining four physical alternatives and new evaluation sites have no measurements yet.

## 2026-12-29 · Prepare a portable repair and an adapter check

The [local session](rebuild.md#try-the-repair-on-another-installation) gives a policy copies of the installation and the first eight verdicts. Only a failed draft can trigger a second simulation. The [table reader](../src/atompile/rebuild_choices.py) applies the same rule and reconstructs the installed machine across the independent grades. The PEFT export includes all twelve adapters and the two sets of prediction scores. A second inference path reads a single draft with no candidate outcomes.

All 144 focused CPU checks passed on the Spark. A new wheel built the private simulator, parsed the seven candidate requests and saved a synthetic two-attempt session in an environment without Torch, Hugging Face or Gymnasium. The adapter archive test used artificial tensors. This preflight used no new Rebuild trajectories or training.

## 2026-12-29 · Test the full archive shape before measurement

The Spark passed all 2,596 tests on the previous revision. A temporary Rebuild fixture then exercised packaging, independent reading, work accounting and the [offline decision viewer](rebuild.md#inspect-a-decision-offline). It used the 33,624 original Shims starts and **synthetic outcomes for all 92,352 new starts**, with artificial player scores. No new Rebuild measurements entered the check.

The viewer recovered 47,296 distinct evaluation starts across 848 games in the fixture. Twenty focused checks passed and the test requiring public Rebuild data awaits release. A separate offline test compared 58 score tables and 104 exported requests with the fixture. All four projections rendered. These checks cover the reader and the atom drawings. A full browser preview was unavailable.

## 2026-12-29 · Count the same simulated start once

A [grouped training export](installation-groups.md) joins the two Shims training panels on the exact installation, physical machine, maximum step and duration. There were 75 redundant labels among 9,984 actions. The 9,909 distinct settings represent 79,272 starts across 1,536 sites. The optional identity check found no shared training site among the 256 Shims test sites.

The Spark recovered the training rows from a clean anonymous download, reopened the Parquet export and checked each of the five folds in a fresh CPU wheel. Each site belongs to just one fold and has total weight one. Tests of future joins used synthetic placeholders, including a deliberately altered work credit that failed verification. The training export has no dependency on those later releases.

## 2026-12-29 · Specify how to compare with the best of four repair rules

Before the Rebuild fit or simulations, we added a [secondary comparison](rebuild.md#compare-with-the-strongest-simple-rule) against the best of four simple methods with the same retry budget. It uses bounds for all four differences on both score and complete success, since we will only know the strongest rule after grading. The original primary comparison to supervision remains separate.

We also fixed the rule for showing individual machines. Take the first held-out disagreement in each direction on reverse from rest under steady torque. Base performance claims on the complete grade. All 39 focused checks passed and the eight mean differences matched the main analysis on synthetic outcomes. The preceding full Spark run passed 2,631 tests and skipped the one that requires a public Rebuild dataset and example.

## 2026-12-29 · Plan a shared site and a model benchmark

Recorded the [site and benchmark roadmap](../project-design.md#a-public-site-for-atompile-and-the-machines). The intended site brings together AtomPile, the GPT-OSS fine-tune, images and replays of optimized machines, and a comparison with current LLMs. Public gallery examples can become practice cases. Use fresh sites for scoring. The current Mounting Repeats and Rebuild protocols remain unchanged.

The [design hypothesis](../project-design.md#would-an-optimized-machine-still-look-like-a-familiar-gear) asks whether relaxing repeated shapes leads to better machines at atomic scale. The [benchmark plan](../project-design.md#what-belongs-in-the-benchmark) now covers sustained output at a mass or size budget, minimum mass and size at a required performance, elastic response, pass prediction, pass/fail design and a repair. These are future events. No benchmark scores or changes to the current simulations follow from this plan.

## 2026-12-29 · Measure how far the current cuts can change size and mass

The [mass and dimension check](shape-budget.md) rebuilt 374 rotors on the Spark. The 34,969 pairs have 438 different masses. The lightest weighs 131,865.376 Da, 6.83% below the two intact parts. Only 91 pairs fit within 94% of the original mass and none fits within 93%. The axial thicknesses never change. These are bounds on the current choices before any performance requirement. The second calculation matched the first and all nine tests passed.

## 2026-12-29 · Put openings in the gear body

A [geometry search](body-cuts.md) proposed 512 sets of round openings and made two independent continuations of 512 proposals each. Both final H16 drawings kept the original Shims contact surfaces and reduced the mass of the whole pair by at least 10%. The equally spaced circular design slightly outscored the varied design on a carbon network. The latter moved the center of mass less. A second search matched the recorded answers, and all 16 geometry and budget tests passed on the Spark.

The search used no language model and no mechanical grades. We recorded both body designs, a twist test and a nominal drive comparison before attempting those measurements. The Mounting Repeats and Rebuild experiments use their original parts and protocols.

## 2026-12-29 · Time selective updates without changing study binaries

Two [private simulator builds](rotation-cost.md) matched every output word across 64 public Shims training starts and repeated the match with fresh builds. On one Spark CPU, selective coordinate updates reduced integration time from 140.94 to 130.29 seconds in the recorded comparison. The 41 focused tests passed. This is a timing diagnostic on two sites. All production measurements continue using unmodified kernels.

## 2026-12-29 · Inspect the three H16 bodies

The [aligned views](../examples/assembly/body.html) use the exact same drawings as the mechanical tests. All 12 checks on the Spark passed, covering geometry, contact counters, angles, pairings, and the displayed sites. An offline rendering check verified all four projections, the new cap marks and export in both color schemes. The [three designs](https://github.com/NTitterton/atompile/commit/ef3f648b09ea431f61393b51572bc47a9441ce76) were public before the mechanical runs began.

## 2026-12-29 · Measure torsional stiffness through the lighter bodies

Five of 15 static relaxations in the [first measurement](../reports/body-twist.json) stopped before the specified force tolerance. The [continuation](body-cuts.md#why-there-are-two-twist-reports) recovered every endpoint and used the force slopes to refine all 15 to a tolerance 20 times stricter. All reached it. Both complete reports matched a new calculation on the Spark.

At ±0.1° the [holding torque measurements](body-cuts.md#what-did-the-lighter-body-cost-in-stiffness) put the regular follower 41% below the original in torsional stiffness and the varied one 55% below. Doubling the angle left the ordering intact. This measures one isolated, clamped rotor. It cannot establish a load limit or survival in motion. The preceding full suite passed 2,680 checks, with the prospective Rebuild viewer skipped. All 21 focused checks passed with the two static reports.

## 2026-12-29 · Release Mounting Repeats and start Rebuild

The Spark verified 18,240 new launches over 10,968,184,254 integration steps. [Mounting Repeats](https://huggingface.co/datasets/nicktitterton/atompile/tree/470e197eb64d9dc194f1e338ba9bbee65dd9dd92) contains all 30,432 launches on the paired training panels, including the earlier 12,192 from Shims. Separate anonymous downloads recovered all seven [paired comparisons](mounting-repeats.md#what-changed-at-a-smaller-step), twelve [retry comparisons](mounting-repeats.md#did-the-benefit-survive-refinement) and the [continuous measurements](mounting-repeats.md#how-often-did-a-pass-change-twice). An independent reader in a fresh wheel recovered the labels without a model. The combined export counts [97,512 distinct starts](installation-groups.md#combine-shims-and-the-four-new-repeat-panels).

The mean loss from choosing a mounting at 5 fs and checking at 1.25 fs was 0.01619 (90% interval 0.01123 to 0.02174). Of 3,048 physical torque starts, 315 changed pass decision. Among the full 128 training installations, E followed by A on failure gave positive gains of 0.03076 and 0.03564 when selected at 20 fs and 5 fs respectively and checked at 1.25 fs. Both met the [criterion for training](rebuild.md#when-is-a-second-try-worth-training-for). The longer results showed less consistent gains.

After two checks of the archived records, we started measuring the remaining four actions on the other 1,408 training sites and computing the frozen GPT-OSS prompt states on the Spark. This starts the [Rebuild experiment](rebuild.md). No opening, repair or final test result was used to make this decision.

## 2026-12-29 · Choose two further bodies using the direction of the links

The full release checks passed on the Spark with 2,681 tests and one conditional skip for the Rebuild viewer. We then [checked a spring model](body-response.md) on the three known shapes. It placed the two previously measured cuts much closer to their relative stiffness than the count of paths or the conductance score had.

Of 2,560 recorded proposals, 1,000 met the original geometry and mass conditions. All 1,000 scored successfully. Both complete searches repeated on the Spark and all 35 focused checks passed. We fixed shapes 2492 and 2020 and the same five-angle protocol before measuring these two designs in LAMMPS. Their predicted stiffness ratios were 60.02% and 66.05%. Neither prediction reaches the 80% target. The Rebuild study uses separate parts.

## 2026-12-29 · Plan cuts without pre-shaped openings

While both new ellipse designs undergo the static checks, we set up a [site-by-site search](body-topology.md). A pilot on the original drawing identified weakly loaded regions. Removing many at once could disrupt neighboring paths. The two searches will compare keeping that initial ranking with recomputing it as the shape changes. Each gets 512 attempts on each of three seeds. Both use the same 90% limit on pair mass and the same mechanical tests on all successful selections. The shortened replay and 18 focused tests passed on the Spark.

## 2026-12-29 · Fix six sets of atom edits before measuring stiffness

All [six searches](body-topology.md#six-designs-selected-for-the-twist-test) repeated exactly on the Spark. Of 3,072 attempts, 465 met the geometry and mass requirements and 767 were intermediate steps. After 9 to 13 edits the selected bodies retained 54.13% to 54.84% of the original spring score with a fixed map and 78.52% to 79.09% with an updated map. These are predictions. All six are below the mass limit and will receive the full five-angle check. All 24 focused tests passed including the original body fixtures.

## 2026-12-29 · Measure the new regular and varied openings

The [full atomistic test](body-response.md#did-the-better-spring-score-predict-the-stiffer-gear) retained 61.53% and 58.07% of the original stiffness for the two new drawings. Both improved on their predecessors. Expecting the varied drawing to beat the regular one was wrong. The regular version was stiffer at both amplitudes. Neither met 80%. Two initial endpoints missed the first force criterion, all ten reached the stricter target after refinement and all records matched a new calculation on the same Spark. The 25 focused checks passed.

## 2026-12-29 · Trace the six original spoke connections

The [six protected sections](body-topology.md#where-did-the-spokes-go) each contain 24 carbon atoms. All 241 unique qualifying shapes from the fixed map retained direct paths from four of these sections to the hub. Of the 205 from the updated maps, 204 retained all six and one retained five. The outside rim kept all shapes connected. The calculation repeated from the six public proposal histories and all nine checks passed. This analysis followed selection and did not change any choice.

## 2026-12-29 · Measure actual brake torque and power

The [brake calculation](brake.md) recovered all 30,432 training launches from three public tables. On the 501 steady-torque starts from rest that passed over 16 pitches at 1.25 fs, the median mean output torque was 90.35% of the setting. Among the 1,386 moving starts that passed with prescribed speed, variations in speed accounted for 16.42% of total brake energy. No pass criteria changed.

The [trajectory check](../reports/brake-trace.json) independently summed brake impulses on 24 starts and repeated all 5,706,940 steps on the Spark. It matched the net-angle calculation to within 0.00000000009 pN nm on average torque. The 21 focused tests passed. The GPT-OSS prefix calculation also completed and verified 534,152 prompt tokens. Training simulations are still in progress.

## 2026-12-29 · Fix the Five Loads practice task

The [lineup and rules](five-loads.md) fix twelve pairs, including ten that keep the Shims teeth while removing at least 10% of total moving mass. At each load a pair must pass all required starts at two integration steps and stay under the input energy limit. Rank by the lowest measured mean brake torque. Keep any empty results. The 7,680 planned measurements include 384 from the existing body test. The plan, signed drive requests and synthetic scoring tests passed all 48 focused checks on the Spark before starting the 7,296 additional launches.

## 2026-12-29 · Drive the original and two lighter bodies

All 384 [body measurements](body-cuts.md#what-changed-under-load) repeated on the Spark. At 1.25 fs the original passed 19 of 32 steady-motor starts, compared with 23 for regular openings and 22 for varied openings. Both cuts gained five reverse starts and lost a prescribed-speed start to clearance. The original delivered more work on the 16 steady-motor starts shared by all three. One of 192 pass decisions changed with step size. No drawing passed all eight conditions on a single tooth. The same records enter the Five Loads practice task. The 28 focused tests passed.

## 2026-12-29 · Define a light compliant gear

In the [new exercise](compliance.md) a follower must move 0.020° to 0.040° in the requested direction under 1,000 pN nm and return to its own unloaded position. We fixed the eleven candidates and the limits before running all nine points. We used prior fixed-angle tests to choose this practice range. A three-point solver pilot met the force and torque tolerances on the reference. All 21 focused checks passed, including a known spring response, derivatives and both prior drive panels.

## 2026-12-29 · Continue cutting below the original mass limit

The [lighter gear search](lighter-gears.md) lets each method continue from the same three bodies that already meet the 90% mass budget. It will use 3,072 attempts and three stiffness ranges for selecting candidates. Only the existing two-cycle test will determine whether a nominated design bends and returns as required. Short prefixes checked the geometry and rejection behavior. All 17 focused checks passed. The full static tests on the original six choices and the first compliance runs are still in progress.

## 2026-12-29 · Compare six shapes atom by atom

We measured five twist angles on each of the [six chosen designs](body-topology.md#did-updating-the-map-help) and repeated all thirty on the Spark. Each updated design retained over 23 percentage points more stiffness than its fixed counterpart. The best retained 72.87%. At twice the angle the torque and energy checks disagreed on that same drawing. The [cut sequences](../examples/assembly/evolution.html) now show the measured results, all intermediate atom edits and the spring field. All 29 focused tests passed. We checked each sequence, view and export in light and dark themes.

## 2026-12-29 · Fix twelve lighter designs for testing

Both full searches repeated on the Spark. Of 3,072 further attempts, 385 changed the design, met the constraints and received a spring score. The [twelve nominations](lighter-gears.md#which-designs-get-the-load-test) reduce total mass by 10.26% to 16.74%. No claim of compliance yet. All nine focused checks passed, including recovery of every parent and choice.

## 2026-12-29 · Apply the original load cycle to the new nominations

The [measurement code](lighter-gears.md#measure-the-nominees) uses the same rim, shaft, solver, nine loads and recovery checks on the twelve new bodies. All 27 focused tests passed on the Spark, including duplicate nominations, a missing candidate, a numerically unresolved result and a group without any qualifying design.

## 2026-12-29 · Fix the Rebuild players

The [Rebuild fit](rebuild.md#what-did-the-designers-learn-on-the-training-games) used 45,056 new launches for 1,408 training sites. Which retry the designer chose mattered for the score on 644 of them. We fitted three seeds on the Spark and verified the objectives and hashes of all twelve adapters on its CPU. Every tester preferred reverse from rest under steady torque. The mean training score was 0.45891 after supervision and 0.46012 after self-play. We fixed the players before measuring any fresh opening draft.

## 2026-12-29 · Resolve the inconsistent wide-angle estimate

On the [one design with a large disagreement](two-twists.md), we followed two of the original solutions through all five angles. Both sequences repeated on the Spark. At imposed 0° the solutions differ by 0.119 eV and one hydrogen differs in position by 0.523 Å. Following each sequence separately brought the force and energy estimates within 0.06%. All seven focused checks passed. The original score and design selection stand.

## 2026-12-29 · Bound the spring score of any permitted H16 cut

For each of five mass budgets the [new bound](body-limit.md) limits how much spring stiffness can remain. Reaching 80% of the reference spring score requires a pair of at least 118,081.240 Da under the original deletion rules. At 90% of the starting mass the upper limit is 88.26% of reference stiffness. These limits apply to the carbon network only. We repeated the search on the Spark and checked the integer evidence separately. All 28 focused tests passed.

## 2026-12-29 · Define a reversible exchange of carbon chains

Choose two paths of the same length and swap material without changing the element counts or number of carbon bonds. The [comparison](material-swaps.md) gives random ordering and a local energy estimate up to 192 full trial solves each on each of three starting gears. The first-round replays and all nine focused tests passed. This follows a small pilot of the edits and their spring response. No new atomistic results entered the plan.

## 2026-12-29 · Keep the atoms and change their arrangement

One [equal-mass design](material-swaps.md#did-either-ordering-reach-80-in-the-spring-model) reached 80.11% of the original spring stiffness at the 90% mass budget. It restored 68 carbon sites, removed 68 others and kept the original hydrogen count of the starting cut gear. All 1,152 trial solves repeated on the Spark. The fifteen focused tests passed. The six distinct finalists are fixed before their atomistic twist tests.

## 2026-12-29 · Fix every Rebuild proposal before the first repair

After 3,072 opening launches the [Rebuild designers](rebuild.md#what-did-the-designers-propose) chose repairs from the observed reports and from reports with directions swapped. Of the 861 changed inputs across three seeds, 265 changed the self-play choice. Every tester picked action 7. The predictions and control choices are fixed before measuring the alternative machines.

## 2026-12-29 · Measure the compliant gear exercise

The [lightest passing pair](compliance.md#which-designs-passed-both-cycles) weighed 122,318.586 Da. Five passed, one was too stiff, four were too flexible and one reached the angle limit. All 99 points repeated. A [separate audit](compliance.md#check-the-torque-from-energies-alone) checked 1,010,187 positions and forces in their original order. The first energy-based torque cross-check missed a 0.1 pN nm threshold at one point. At 40 and 20 µrad the maximum disagreement was 0.0196 pN nm. We retained every step size and the original verdicts. All 33 focused tests passed on the Spark.

## 2026-12-29 · Offer atom exchanges to a language model

The [Sectors game](sectors.md) tests localized stiffness on legal trades of carbon paths at equal mass. We piloted the new response on 25 training drawings and checked the inventory on both sides. From 5,632 earlier proposals the [archive code](../src/nanollm/workshop/body_archive.py) identified 1,446 distinct eligible designs. Removing ten earlier finalists leaves pools of 996 for training and 440 for testing. The nine geometry and menu tests passed on the Spark. All 1,436 menus repeated. The full archive also needs the outstanding drive measurements. No evaluation sector responses have been measured.

## 2026-12-29 · Start the Sectors measurements and check the energy identity

The [first attempt](sectors.md#how-do-we-check-a-highly-flexible-drawing) stopped at the 92nd training parent. One residual correction fixed the work check on that case. We restarted the measurements with the correction on every solution. The 18 focused tests passed on the Spark. We verified the boundaries of all 1,876 prompts, including reordered evaluation menus, before computing the training activations. The questions contain no sector measurements.

## 2026-12-29 · Fix the Sectors learning and scoring code

The [player runner and grader](sectors.md#repeat-the-fitting-and-assessment) now check observations, action order, policy losses, control choices and the relabelled menus. A synthetic case caught an incorrect pairing of six random actions with three training seeds. The control now uses the exact expected value at each parent. All 24 focused player checks and all 14 focused scoring checks passed on the Spark. Some tests are shared. The frozen prefix and training measurements are still running.

## 2026-12-29 · Check whether the angular limit affected recovery

We specified a [separate solver check](compliance.md#would-more-solver-travel-resolve-the-remaining-case) of the unresolved spring-ring result. Widen the absolute limit from 0.5° to 1.5° in both directions. Repeat on the earlier passing ring control and on any new lightweight nominee that reaches the original limit. All sixteen focused tests passed. This diagnostic cannot change any of the original rankings.

## 2026-12-29 · Let two agents try the carbon exchanges

The [training environment](sectors.md#play-one-training-game) and table reader now support a single menu from the Sectors study. On one training example we checked all 48 action pairs and recovered coordinates, bonds and cap assignments for all seven drawings. The focused suite of 26 checks passed on the Spark. The complete data release depends on the fitted choices and later measurements.

## 2026-12-29 · Preserve the meaning of a prediction across a shuffle

The [adapter exporter](sectors.md#what-goes-in-a-checkpoint) records both the letter in the question and the original physical edit. The two studies now use the same PEFT loading and single-request helpers. We checked the common path with 25 focused tests and both exports with 24, including shared tests. They used artificial tensors on the Spark CPU. Replaying actual weights requires the fitted players and the complete evidence from each study.

## 2026-12-29 · Select two opposing arcs on 42 flexible gears

The [local load comparison](sector-flex.md) fixes one parent from each of six related searches and all six exchanges on each parent. We selected on the menu IDs before running the evaluation responses. The geometry checks confirmed identical support and load vectors. We also verified the force solver on an anisotropic quadratic with a known response. All 23 focused tests passed on the Spark. No new evaluation labels went into the selection.

## 2026-12-29 · Repeat all Sectors training measurements

The 996 training menus gave [111,552 repeated load cases](sectors.md#how-hard-are-the-training-menus) on 6,971 distinct structures. Five initial work discrepancies needed a correction and all passed afterwards. The largest estimated net gain scored 0.72214, compared to 0.78903 with hindsight. The first 35 frozen GPT-OSS blocks took 2,324 seconds to encode 338,945 tokens on the Spark. A CPU check matched the saved features before fitting.

## 2026-12-29 · Test a further 3,072 cuts for a lighter compliant gear

The [best of twelve nominees](lighter-gears.md#how-light-was-the-best-passing-pair) weighed 115,154.128 Da including the driver. Seven passed two cycles, two deflected past 40 millidegrees and three reached a solver limit. We repeated all 108 states on the Spark, checked 1,046,205 atom records in local order and compared torque from force and energy. The largest derivative discrepancy was under 0.070 pN nm. Thirteen focused checks of the drawings and results passed, followed by eleven checks of the states, torque probes and rankings. The two suites overlap. The three unresolved designs are in the separate travel check.

## 2026-12-29 · Keep all twelve Sectors adapters

All [three seeds](sectors.md#what-did-the-players-learn-on-the-ellipse-drawings) cleared the training checks on the Spark. The designers averaged 0.53702 after supervision, 0.59233 against a uniform opponent and 0.59095 in self-play. The net estimate and ridge regression both scored higher on the same training cases. We fixed the fit before collecting the 440 evaluation decisions in both letter orders.

## 2026-12-29 · Twist six gears after exchanging carbon chains

Five [equal-mass changes](material-swaps.md#did-the-spring-winner-pass-the-atomistic-test) improved the original torque slope, but the best retained only 73.06% of the reference. The spring winner kept 70.96%. We repeated all 30 force calculations on the Spark and checked the saved results. Four focused tests passed including direct reconstruction of each slope and curvature.

## 2026-12-29 · Fix the Rebuild machines after the coarse checks

We [retained the draft or a strict improvement](rebuild.md#which-machines-stayed-installed) at all 384 installations. The self-play policies changed 88, 86 and 88 machines. Always trying D changed 100. All used 5,896 starts per policy. The Spark evaluated all retry options in 618,655,498 steps. We fixed these choices for the finer and longer panels before grading them.

## 2026-12-29 · Separate the unloaded angle from the gear’s deflection

The [wider travel check](compliance.md#what-changed-at-15) resolved all four blocked cases. Three of those gears needed more than half a degree to relax before loading. Spring-ring crossed the old limit on reverse loading. All four passed this diagnostic. On the control all nine states matched the original, byte for byte. We repeated all 45 states with state and torque audits and ran four focused tests. Both original rankings stand.

## 2026-12-29 · Calibrate the free rim on the unthinned gear

The [reference test](sector-flex.md#how-does-the-reference-respond) initially exhausted the refinement limit at all five loads. Changing the numerical metric brought every residual below the target without loosening it. The unloaded energies differed by 0.242 eV, so we will also check the sensitivity to the initial relaxation. Both calibrations repeated on the Spark. The 38 focused checks included the displacement field, work, retention of failed probes and both comparison denominators. The 42-drawing panel remains conditional on finishing the Sectors evaluation first.

## 2026-12-29 · Compare the shapes under load

The [comparison of three drawings](lighter-gears.md#where-does-the-extra-motion-come-from) shows why testing recovery alone would miss a failure. Proposal 434 recovered after each release but bent past 40 millidegrees under load. The Spark rebuilt the 27 poses twice from 256,806 atom records and ran sixteen focused tests. We checked the nine load settings, both color modes, camera changes and image export separately.

## 2026-12-29 · Count independent routes in each gear

The [bond graph check](bond-routes.md) gives 48, 40 and 37 bond-disjoint paths on the three displayed gears, even though all six spokes still connect to the hub on each. Gears with 48 paths include both kinds of deflection failure. We solved both flow problems twice and checked all 46 certificates against the carbon bonds. Four focused tests passed on the Spark. The descriptor was chosen after the load results.

## 2026-12-29 · Ask for repeated repairs without extra mass

We chose [the two lighter gears that bent too far](regrow.md) for a transfer exercise. Each Sectors designer or engineering rule can try 36 equal-composition edits. The spring calculation decides which drawing to keep. The original load and release test will decide the final result. We tried the menu generator on six starting shapes before fixing the rules. The original Sectors evaluation remains ungraded.

## 2026-12-29 · Fix the Sectors choices and test for letter bias

The [same six physical options](sectors.md#do-the-letters-change-the-design) in two orders led the self-play designers to make the same edit in only 206 of 1,320 comparisons. The base model changed every choice. The Spark recorded 11,440 model decisions across both orders. We preserved all seeds and both orders before using the spring solver for evaluation.

## 2026-12-29 · Measure the effect of two unloaded states

After [finishing the stalled reference](sector-flex.md#can-the-same-gear-settle-into-two-states), both zero-load states met the force target and remained 0.24208 eV apart. At ±1,000 pN nm, the resumed path gave 2.421% higher stiffness on the same arc of the same gear. We repeated the branches on the Spark, audited the states in original atom order and ran four focused tests. The 42-drawing panel retains its original initialization.

## 2026-12-29 · Fix the Regrow openings

We reconstructed both [lighter gear drawings](regrow.md#how-much-can-the-first-move-change) twice, checked all twelve exchanges and their inverses, and recorded the original Sectors coefficients and training exclusions. Twelve focused tests passed on the Spark. We know that many Sectors players are sensitive to lettering. Regrow retains the original order as planned.

## 2026-12-29 · Select twelve arc comparisons for a second relaxation

The [sensitivity check](sector-restarts.md) takes A on every selected menu and measures both the parent and edit along a second path. The main question is how often both paths clear the same threshold on both load magnitudes. The direct comparison remains unchanged. We know the model decisions and reference results. Evaluation scoring has not started.

## 2026-12-29 · Grade all 440 Sectors menus

The [49,280 repeated spring measurements](sectors.md#what-worked-on-the-new-gear-bodies) put self-play 0.01681 above supervision and just 0.00014 above reward training against a uniform tester. Ridge regression chose an all-sector pass on 306 of 440 menus. Self-play reached 40.0% across the three seeds. The engineering controls led across both sector orientations and all three thresholds. This result covers a shared lattice under a harmonic approximation. We will check the fixed subset with flexible AIREBO probes.

## 2026-12-29 · Check decision replay before allowing repeated edits

The [Regrow scheduler and reader](regrow.md#how-can-anyone-replay-a-search) passed 26 focused tests on the Spark. We checked both real first menus with the Sectors tokenizer (675 tokens together), forced a simulated rejection to exercise the next menu, and used synthetic logits to test the resume and replay code. The original Sectors adapters and dataset passed their CPU recovery checks twice. Fresh GPT-OSS replay is still running on the Spark. No Regrow candidate scores entered these checks.

## 2026-12-29 · Check the paired relaxation procedure

We [checked the alternate path](sector-restarts.md#how-to-repeat-the-comparison) on the published unthinned control readings and artificial states. Eleven focused Spark tests passed. They include the reference switch, loss of a load probe, wrong forces, cancellation of a common change and transitions crossing the threshold in just one direction. The procedure preserves each unfinished zero separately and never uses it to calculate a slope.

## 2026-12-29 · Reconstruct both Regrow failures before the search

The [load and audit code](regrow.md#how-does-the-final-test-work) recovered the original judgments on eighteen measurements. Ten focused Spark tests covered the saved audit summaries for 164,799 atom records, continuation from the preceding state, mid-cycle failure, joint outcomes and a shared finalist. An identical submitted gear must repeat its measurements. We still have only the original load cycles and first menus on these starting gears.

## 2026-12-29 · Test a different way to show the options

[Rating edits individually](edit-ranking.md) gives the same sorted queries after any relabelling. We counted 335 candidate parents outside the previous two panels and twelve lighter nominations, inspected the training token lengths and fixed the new comparison before drawing the evaluation menus. Both training runs use fresh GPT-OSS-120B LoRA weights and the same 996 training games. The primary contrast is plain self-play against the original model on the new questions.

## 2026-12-29 · Fix the new equal-mass questions

Both Spark runs produced the same [335 menus](edit-ranking.md#what-was-fixed-before-fitting), covering 2,010 distinct child shapes from 1,244 distinct swaps. All 15 focused checks passed, including the mapping to physical actions under each of 720 permutations per menu. We have no sector verdicts on these children. The next stage uses only the previous training split to fit the players.

## 2026-12-29 · Check paired training and prompt reuse

[The two encodings](edit-ranking.md#how-much-text-does-the-comparison-use) preserve all 47,808 training bits in identical sorted order. We checked each token boundary, found no train-to-test prompt overlap and identified three groups of identical plain questions covering nine distinct designs in the test set. Thirty-one tests passed on the Spark CPU. They include a small linear stand-in for the two role optimizers and a replay of its training losses. No new 120B weights entered this check.

## 2026-12-29 · Check the three prediction formats together

All 48 focused Spark tests passed. A separate rehearsal on the [335 frozen questions](edit-ranking.md#what-must-be-locked-before-measuring-the-edits) used the real tokenizer and synthetic logits and responses. The portable reader handled 239,860 scores, six control policies and all six grading settings. The test never ran the sector solver on the new designs. The first GPU replay of the earlier Sectors adapters reproduced both original and reordered answers. The second replay is in progress.

## 2026-12-29 · Fix the smallest-diameter lineup

All nine H16 tooth profiles that reach the [minimum diameter](small-rim.md) of 10.4155 nm accept all four selected interiors. The first check exposed that the tooth cut changes site indices. Mapping through the intact H16 drawing restored the exact carbon identities and common mass savings. Two fresh inventory runs agreed on 40 finished pairs and 76 mountings. Four Spark tests passed. We knew the four original compliance outcomes and 256 motion trials before specifying this practice comparison. We have yet to test the new teeth with these interiors.

## 2026-12-29 · Check the diameter test fixture

Twenty-five Spark tests passed for [Small Rim and the shared cycle code](small-rim.md#repeat-the-elastic-test). We checked the clamps of all 36 new gears. A previous load sequence with a synthetic diameter tested the state summary and its rejection checks. The new measurements will have to reproduce the minimum diameter at every saved point.

## 2026-12-29 · Check the two mounting conditions

[Small Rim motion](small-rim.md#verify-the-motion-comparisons) uses 1,216 distinct launch groups and two separate passes. The Spark checked the three kernel hashes against the existing 256 control starts. All 53 focused tests passed. They include a changed start, a replay disagreement, a 63-out-of-64 near miss and an unresolved load cycle on the lightest simulated entry. The last two are artificial cases for the scorer.

## 2026-12-29 · Connect the cuts to the individual forces

The [Elastic Gears reader](elastic-gears.md) recovered 108 equilibrium points on the twelve lightweight finalists and eleven calibration states from the two relaxation paths. Each point includes the three positions and three internal force components in the finished drawing order. The search reader restored all 3,072 thinning proposals and 8,543 attempts to exchange material. The 47 focused Spark tests also cover a partial calculation and synthetic actions on the real repair openings. The full release still needs the measured repair and sector comparisons.

## 2026-12-29 · Reproduce the exported Sectors players

[Both full GPU replays](sectors.md#what-survived-export) on the same Spark reproduced every recorded model score and action in both menu orders. The package contains all twelve adapters. The CPU reader reconstructed 10,049 different carbon drawings. With that check complete, we started [Regrow](regrow.md) on the Spark. Each of the 30 paths begins with one of the two known deflection failures.

## 2026-12-29 · Freeze a mixed practice set

We published [384 design and prediction questions](machine-practice.md) across seven events before grading the outstanding physical runs. The Spark reproduced both prompt lists and checked the actual token counts. A separate permutation changes the order of every six-way design question. Five checks passed, including the match between displayed and full-precision deflection verdicts. These questions share sources with earlier experiments. Keep them for practice and reserve unseen drawings for an independent comparison.

## 2026-12-29 · Rehearse a complete practice scorecard

The [practice scorer](machine-practice.md#check-the-scoring-rules) passed 19 Spark checks. They include a new failure after a coarse improvement, a missing answer, a duplicate, a false “none”, a probability-only error and two letters for the same physical choice. All four controls ran on the full set with synthetic labels for the unfinished studies. No new measured launch or test response was read for this rehearsal.

## 2026-12-29 · Check all 28 practice players

Before the model run, we checked the 27 distinct designer weight digests and replayed the mapping of 1,920 earlier decisions onto these questions. The Spark passed 29 practice checks. A synthetic set of six-way scores tested the complete submission, receipt and replay path. The new practice predictions and measurements are still outstanding.

## 2026-12-29 · Fix the paired practice comparison

[The runner](machine-practice.md#compare-on-the-same-problems) reports all seeds and the change on each event separately. The Spark passed 32 focused checks. In a fresh directory with installed Python packages disabled, the actual scripts reproduced a synthetic set of 28 players, 19 paired comparisons, two example files and the four controls. The existing mount and exchange measurements supplied those parts of the rehearsal key. All unfinished study labels and the submitted scores were synthetic.

## 2026-12-29 · Recover an edit from a batch of six

The Spark passed 45 checks of the [Edit Ranking reader](ranking-tables.md), decision mapping and scoring. A rehearsal round-tripped all 25,728 planned rows through Parquet using actual training labels, fixed menus, synthetic model scores and synthetic test reactions. No new test drawing was measured. Each individual request identifies a specific carbon edit, even when a different parent gives the same prompt.

## 2026-12-29 · Fix the ranking export before training

We fixed the root adapter and per-role paths for the [two ranking versions](edit-ranking.md#what-will-a-model-release-contain). The Spark tested the entire 79-file model layout with artificial weight tensors. Eighteen focused tests passed, including reload of both versions, nontrivial ties in canonical order, a tester whose largest raw logit is misleading and a changed logit that leaves the chosen action unchanged. Actual fitting and replay remain outstanding.

## 2026-12-29 · Count equal-mass patterns with independently editable teeth

[Four distinct cuts](mixed-teeth.md) combine on an H16 follower with the lightweight 296 interior. The Spark verified a shared connected graph and counted 4,294,949,677 assignments meeting the balance conditions. We reproduced all four repeated tooth variations against the original builder and restored the pattern with the greatest shift in lateral center of mass. Twelve focused tests passed. No torque or motion result entered this count.

## 2026-12-29 · Fix a complete-ring torque test

The [independent tooth test](mixed-teeth.md#do-independent-teeth-smooth-the-input-torque) fixes the pose grid, objective, allowed repeat periods, step refinements, controls and motion comparison before measuring these new contact surfaces. The pilot used atom positions to check which tooth groups could reach the driver. Between three and four groups were within the geometric bound at each sampled input angle. No new contact forces entered this choice.

## 2026-12-29 · Repeat incomplete free-rim trajectories

Two of 42 first-pass free-rim measurements ended at the invalid-coordinate or displacement guard. Repeating in place required a file for the failed step and stopped before recomputing it. Started a full second measurement in a different, empty folder. The new [comparison](sector-flex.md#repeat-the-measurements) requires identical stops and bytes before accepting a repeat. All 25 focused checks passed, including altered positions, linked state files, partial sequences and changed error records. The original physics, scoring and study plans are unchanged.

## 2026-12-29 · Search across tooth boundaries

The [stationary solver](mixed-teeth.md#how-to-repeat-the-stationary-search) accumulates signed torque errors at each sampled angle, including contacts involving both ends of the code string. Its optimizer keeps all three comparisons exact and handles the balance restriction by splitting the remaining search if necessary. With synthetic torque curves the floating point midpoint initially missed exact zero by a rounding error. We set it explicitly before using the solver. All 35 checks passed on the Spark, including comparison with enumeration on 65,536 assignments and two elimination orders.

## 2026-12-29 · Resolve all local contacts before choosing a tooth pattern

Each of the 256 fixed driver angles depended on two or three of the editable tooth regions. The shared geometry is included throughout. Both independent builds returned identical [integer torque errors](mixed-teeth.md#how-many-local-loads-were-needed) for all 31,232 signed local assignments. This covers the stationary objective only. The choice of teeth, the whole-assembly refinement and the launch tests remain separate. The selection and search tests passed on 25 cases.

## 2026-12-29 · Fix the mixed-tooth submissions

The [winning sixteen instructions](mixed-teeth.md#did-a-repeating-pattern-win) use all four cuts. RMS input torque error fell from 177.685 to 172.199 pN nm on the search grid under the same mass and size limits. Rotation by one tooth or reversal erased the gain. Both elimination orders agreed on the optimum for every allowed period. For each shorter repeat the result also matched enumeration. We reproduced the selection in another process on the Spark and retained all 28 names across 21 distinct drawings for follow-up.

## 2026-12-29 · Check the contact decomposition

The full-grid reader keeps both signed reactions and reports any change at the rounding threshold. On five test angles with 23 lags and a four-tooth repeat we compared all eight contact quantities, including actual regenerated caps, with the sum and minimum of the local contributions. All 22 targeted checks passed. The registered refinement will use the submitted gears and direct torque bisection.

## 2026-12-29 · Cover the complete repeat in motion

Eight initial driver orientations cover only half the indexed follower. The [motion check](mixed-teeth.md#how-to-measure-an-actual-turn) compared both full sets of atomic coordinates against the analytic poses at all sixteen starts. Ten distinct pairs give 2,560 requested launches across both motor types and both integration steps. All 70 focused tests passed on the Spark before measuring that panel.

## 2026-12-29 · Keep partial state records in Elastic Gears

The release audit now reconstructs the ordered record of files from both [free-rim repeats](sector-flex.md#repeat-the-measurements). A partial trial may contain states without energies or no states at all. The [reader](elastic-gears.md#read-one-complete-trial) preserves both possibilities and the failure status. All 48 focused tests passed with the extra comparisons.

## 2026-12-29 · Freeze all 25 Regrow drawings

All 30 searches used 36 attempts each and accepted 285 moves. Gain and net predicted a 4.687% spring improvement on the first body, and ridge found 1.646% on the second. Supervision averaged higher spring gains than self-play on both. The [verification](regrow.md#what-was-repeated) reproduced the searches on CPU and the restricted scores of all 13 players on GPU. The [submissions](../reports/regrow-choices.json) are fixed before any of their new load and release measurements.

## 2026-12-29 · Trace each finished atom to the intact gear

The [Gear Rims reader](gear-rims.md) reproduced all 60 distinct followers from 61 named entries. The extra name is a shared control between the diameter and independent-tooth studies. A cap added during either operation now has the original retained and removed carbon IDs. Rebuilding all five search optima requires only the small local cost table. The Spark tests covered 28 cases, including partial or invalid codes, a rejected lateral imbalance, the shared control and starting coordinates beyond the first eight driver pitches.

## 2026-12-29 · Identify the shared starts in Gear Rims

Checked the earlier reference and ring launches after exporting to Parquet. All 256 results and their original motor requests were recovered. All 36 saved states of the four original-diameter followers still matched their position and force digests. The 45 [reader checks](gear-rims.md#what-is-a-distinct-start) included exact subsampling and signed error calculations, missing seats and deliberate duplicate launches. The final overlap test requires equality on all 128 shared measurements after completing both runs.

## 2026-12-29 · Recheck the four original-diameter controls

Recovered every position and bare force from the 36 control states of [Gear Rims](gear-rims.md#planned-package-and-verification). The 357,516 atom records reproduced signed twist, force balance and the energy change between successive loads. Checked 32 reconstructed poses at the two steps and the brake measurements on all completed earlier launches. The Spark suite passed 65 tests, including a synthetic example where 36 interrupted trials contribute no states and all following offsets must still work.

## 2026-12-29 · Load two flexible gears in contact

The first [Loaded Mesh calibration](loaded-mesh.md#does-the-calibration-agree) left the driver original and used an unthinned follower with mask 963. We adapted the numerical metric to the driver’s 864 three-coordinate tube carbons without changing the physical force model. At one input angle, relaxing the pair together changed the input moment from 521.933 to 341.295 pN nm at a 925 pN nm output load. The two full runs on the Spark agreed exactly. Independent derivatives of energy agreed with the shaft moments within 0.00189 pN nm. The test suite passed 27 checks. We will retain the two selected tooth patterns, their common mass and all 256 angles. A second comparison excludes extra carbon neighbors inside 2 Å because the reference gained six such pairs.

## 2026-12-29 · Hold both sides to the same coverage

The [contact grader](loaded-mesh.md#read-a-score) requires complete coverage for a full result. An input angle where either design fails contributes to neither member of a paired comparison. Cases remain in the coverage counts and retain reasons. All 45 focused tests passed on the Spark, including an intentionally empty set of matched angles, a full synthetic grid with no valid seats and both independent torque checks on the recorded calibration.

## 2026-12-29 · Include a second unadapted checkpoint

Before measuring model answers to the [practice events](machine-practice.md#how-does-a-base-model-do), we checked the original Inkling tokenizer on all 672 prompts. Each possible letter extends the corresponding token sequence by one. The first 28-player protocol remains frozen. In the supplementary comparison we will also use the Inkling base checkpoint from the original two-model trial. The Spark passed 15 scoring and implementation tests with synthetic decisions. No paid provider is involved.

## 2026-12-29 · Read both gears from the same force calculation

The [Loaded Mesh reader](loaded-mesh.md#read-an-atomic-state) recovered both sets of local site numbers, support positions, the nearest contact and the holding moments from the calibration tables on the Spark. Reading the Parquet files and reconstructing the reaction used no force engine. The 60 focused tests include high and low phase indices for all three output drawings, a missing seat, a swapped state label and deliberately altered forces. The calibration drawing is separate from the two designs in the planned comparison.

## 2026-12-29 · How many irregular rims help?

We [counted patterns](mixed-teeth.md#how-common-is-a-better-pattern) at several improvement thresholds after choosing the rigid stationary winner. The two partitions agreed. Of 4,294,949,677 balanced choices, 37,414,164 beat the best repeated cut and 256 lowered RMS error by more than 3%. Those 256 share eight fixed cuts. Each remained ahead of the repeated control in 46 of 48 single-cut substitutions. All 38 focused checks passed on the Spark. This uses the original grid, with no credit for the shape being irregular.

## 2026-12-29 · Try all four cuts at a tooth

The [pattern editor](../examples/assembly/patterns.html) combines the common core with any of four tip groups at each site. The Spark rebuilt it twice and checked positions, bonds, scores and center shifts for the 20 named assignments. The two editor checks and 13 census tests passed. An offline check of the controls in light and dark themes covered switching tooth 8, changing direction, restoring the original pixels, rejecting a malformed string, flagging the largest imbalance and exporting a [comparison image](../examples/assembly/patterns.png). The page computes scores on the original stationary search grid.

## 2026-12-29 · Separate the changed tip from the new seated angle

We fixed [four exploratory windows](mixed-teeth.md#what-changes-when-a-cut-changes) from the original stationary search before running the finer local diagnostics. They isolate two interventions at two load signs. Measure the moment at the shaft from the entire gear and from the twelve affected sites, then compare each cut at each of the four seated lags. All 33 implementation, contact and census checks passed on the Spark.

## 2026-12-29 · Measure how torque redistributes around the rim

The two Spark runs of the [single-cut diagnostic](mixed-teeth.md#the-rest-of-the-rim-can-dominate-the-change) agreed on 144 equilibrium profiles and both holding moments. At the selected positive-load peaks, the unchanged atoms account for most of the change in input moment. The two negative-load peaks show a different split. Off equilibrium, 18 of 72 crossed poses of the two cuts violate a limit. Six local analysis and measurement tests passed. Keep this exploratory comparison separate from held-out designs and motion.

## 2026-12-29 · Freeze the sixteen-tooth design game

Two independent runs produced the same [ledger](../reports/pattern-inputs.json) of 1,024 training and 480 held-out requests. The [Whole Pattern](whole-pattern.md) designer will choose all sixteen cuts in one round. The tester can select a demanding output torque. This requires no candidate patterns from a search at evaluation. The radial bound keeps each angular calculation within four consecutive variable teeth. The balance test recovers 17,619 excluded assignments. All 21 checks passed on the Spark, including the crossed-pose analysis and its synthetic cases. No training or new test torques were needed to fix the request list.

## 2026-12-29 · Calibrate the signed torque sweep

The [Whole Pattern pilot](whole-pattern.md#how-do-we-know-the-torque-tables-agree) matched all 31,232 previously published local responses and all 512 rounded torque errors for an intact gear on the Spark. The checks repeated byte for byte. All 25 tests of the game, inputs, cost evaluation, bracket selection, interpolation and raw payloads passed. The next step is measuring only the training placements.

## 2026-12-29 · Compare spring predictions with measured rim bending

Two Spark runs of the [42-drawing comparison](sector-flex.md#did-the-spring-winners-also-pass-with-a-free-rim) agreed on all 365 stored states, including five points before one stop and no points at a second. Seven of 36 edits improved both arcs at both load magnitudes. The fifteen predicted two-arc successes include only three of those seven. The same ten comparable arc outcomes held through a [second relaxation](sector-restarts.md#what-changed-with-the-initial-state). One of the six edits tested both ways, `updated.240317.0412.A`, cleared the target under both paths on both arcs. These are static AIREBO results on related geometries. All 64 focused checks passed.

## 2026-12-29 · Lock the two GPT-OSS edit scorers

Both [individual rating runs](edit-ranking.md#what-did-the-two-fits-learn-on-their-own-training-examples) finished on the Spark. All 24 parameter hashes are distinct. The joint CPU verification repeated the training checks, including 15,784 examples per view and seed. The two self-play means on the training tasks were 0.76531 and 0.76843. We will publish decisions on the 335 new menus before measuring those edits. No external service or paid compute was used.

## 2026-12-29 · Check the optimal pattern teacher

The [teacher and six fixed policies](whole-pattern.md#how-to-reproduce-the-training-labels) use only the training tables. All 30 focused checks passed on the Spark. They include a rejected unconstrained solution, missing poses, tied cuts, wraparound terms and an aggregate that needs more than a signed 64-bit integer. Training measurements are in progress.

## 2026-12-29 · Test whether local deflection is recoverable

After seeing the earlier energy discrepancies, we [specified a release test](rim-recovery.md) on all signed endpoints from all complete drawings. Two reconstructions agreed on 320 loaded states from the original experiment and 96 from the second path. Preserve the two earlier stops. The new test compares final positions against each path's own original zero. On the Spark all 73 focused checks passed before measuring the new endpoint positions.

## 2026-12-29 · Grade the fixed-mass repairs

All 225 [Regrow measurements](regrow.md#how-close-did-the-repairs-come) repeated on the Spark. All 25 distinct finalists missed only on deflection, with no unresolved cases. Supervision produced the two closest results by worst loaded angle. All thirty paths earned zero passes. The 39 focused tests checked the recovery readings, deflection grades and decision ledger. Any search from these finalists is a new experiment on known failures.

## 2026-12-29 · Replay the Elastic Gears tables

The first check of the [Elastic Gears candidate](elastic-gears.md) detected two simultaneous calibration faults listed in different orders. Sorted JSON had changed the order in which limits were checked. The reader now uses the original protocol order for those limits. Its regression test and 24 related checks passed on the Spark. Repacking produced the same data digest. Two full audits replayed 94 trials, 834 states including the five partial records and 30 repair trajectories. This verifies the candidate ahead of publication.

## 2026-12-29 · Find where to return material

The two closest [Regrow misses](regrow.md#how-close-did-the-repairs-come) start a separate [reinforcement search](reinforce.md). The [rules](../configs/reinforce.json) specify two paths and ten mass allowances for each starting shape. We counted possible swaps and single and paired restorations on the known gears, verified the first feasible change of each kind and checked composition and reversibility. Thirty focused tests passed on the Spark before the new spring search. The force responses from this exercise will have no effect on the original transfer comparison.

## 2026-12-29 · Resolve the torque error between the sampled angles

All 42 rigid scans of 21 [Mixed Teeth](mixed-teeth.md#what-happened-between-the-sampled-angles) drawings repeated on the Spark. The 3.09% win reversed to a 5.24% loss at four times the angular resolution. Refining just the lag at the original angles retained the win. Halfway between those angles the indexed pattern performed 14.07% worse. We kept the original two selections. The [Loaded Mesh plan](loaded-mesh.md#which-starting-poses-were-frozen) fixed 1,024 signed starting poses and matched every field to the corresponding bisection result. Twenty-four checks passed ahead of the coupled flexible measurements.

## 2026-12-29 · Keep large snapshots on separate disks

[Multi-directory verification](data.md#store-experiments-on-more-than-one-drive) accepts complete snapshots across storage roots. No single snapshot can span roots. Tests split a complete fixture across two paths, compare it with a single copy and reject missing or duplicated directories. On the Spark, the 1,718 files of the 46 research packages then registered summed to 11,908,425,233 bytes. Supplying a second, initially empty directory reproduced the current index, public branch checks, table directory and offline page. The anonymous [Hub check](../reports/hub-research-check.json) changed only its program digest. The two focused test runs passed 91 and 44 checks, including overlapping cases.

## 2026-12-29 · Commit all reinforcement nominations

The [reinforcement search](reinforce.md#which-shapes-reached-the-force-test) reproduced every candidate score from both parents. Neither exchange stage gained stiffness among its first 18 feasible candidates. The 40 slots collapsed to 18 drawings, two old controls and 16 new proposals. The 27 procedure checks passed, including a comparison to the saved parent trials. We froze all nominees before measuring their signed deflections and recovery.

## 2026-12-29 · Check every digit of a complete gear

All 108,288 legal continuations of the 1,504 [Whole Pattern prompts](whole-pattern.md#how-do-the-two-players-answer) passed a token check with the pinned GPT-OSS tokenizer on the Spark. We also checked the expected torque cost and imbalance probability against enumeration on a reduced ring of choices and compared gradients against finite differences. Two focused runs passed 20 and 16 checks, with overlap. These checks used no new test contact calculations.

## 2026-12-29 · Rehearse both training branches

A synthetic [Whole Pattern fit](whole-pattern.md#fit-and-verify-the-players) ran all sixteen epochs on the Spark CPU. Both game branches started from the same scores and then diverged. The independent calculation reproduced their reported losses and rejected modified scores, a changed initial tester and a bad token count. All 22 focused checks passed. This test used a small linear fixture to exercise the code. The GPT-OSS run is separate.

## 2026-12-29 · Seal all three sets of edit choices

The [blind comparison](edit-ranking.md#what-did-the-players-propose) gathered 13,065 actions from the three presentations of the same held-out menus. We checked the 239,860 raw scores on CPU. The self-play designers chose option F 636 of 1,005 times when reading all six edits together, 153 times when reading individual edits and 149 times with ordinal counts added. Both individual versions chose every physical slot and passed the permutation checks. We froze the choices before any new sector test.

## 2026-12-29 · Fix the Whole Pattern submission format

The [inference code](whole-pattern.md#what-is-fixed-before-the-test) collects all the active scores and decodes the tester using the unchanged checkpoint at the same query. The portable reader checked 322,560 synthetic scores. The Spark passed 59 tests covering the inputs, training, two losses, readout and commitments. These are preparation checks before the GPT-OSS submissions.

## 2026-12-29 · Prepare matched checks on additional angles

For [eight fixed test requests](whole-pattern.md#how-will-we-check-the-finer-angles), the refined grid has 512 angles, half overlapping the original set. We verified signs and failure codes in an analytic torsion example, and matched bisection with the previous solver at five angles on a known nominal design. Changes to simulated full-drawing readings and invalid controls failed as intended. All 22 focused checks passed on the Spark.

## 2026-12-29 · Freeze the training patterns

The Spark reproduced 38,016,416 signed local measurements at 64 training placements. The two elimination orders found [134 unique targets](whole-pattern.md#what-does-the-training-grid-favor) for 1,024 requests. The per-register compromise never matched a complete target but cost only 1.85% more on average. Every target used an irregular sixteen-tooth period. We checked the action digest, all integer losses and fixed controls against the training inputs. Fifteen focused tests passed. Held-out measurements still await sealed GPT-OSS proposals.

## 2026-12-29 · Freeze the complete gear comparisons

The [Whole Pattern scoring code](whole-pattern.md#score-every-proposal) uses the maximum tested cost for the main comparison, then measures how well a trained opponent identifies that load. Summing the paired integer losses by register, displacement or seed must give the same result. On the Spark, 71 focused tests passed before training or collecting new submissions.

## 2026-12-29 · Plan a new search at finer angles

After the earlier [reversal](mixed-teeth.md#what-happened-between-the-sampled-angles), [Angular resolution](angular-resolution.md) fixes five nested search grids and a separate 4,096-angle comparison on the midpoints of the finest grid. No drawing will be changed after the midpoint run. Reuse the original balance exclusions, signs, mass and envelope. Use a finer lag solver consistently. Compare the two primary winners on both signed loads and test the same gears at two other loads.

## 2026-12-29 · Repeat the Inkling practice submissions

On two fresh runs of Inkling 2 Mini Base on the Spark all 4,032 scores matched exactly. The [reordered prompts](machine-practice.md#did-inkling-follow-an-option-when-it-moved) kept the same displayed letter in 179 of 288 pairs and the same listed option in 53. The last three choice events got A on every trial in both orders. The 96 status predictions were all passes. We saved both sets of scores before checking any against the answer key.

## 2026-12-29 · Compare both interpolation methods

At seven previously studied input angles on the older irregular gear, the two solvers for the [finer angular survey](angular-resolution.md#run-the-search) recovered identical local data. The local table matched a direct simulation at every selected angle for both signs. The new search, its earlier ring solver and the related force checks passed 27 tests on the Spark. These checks did not evaluate the new midpoint grid.

## 2026-12-29 · Fix the full gear checks before selecting drawings

The [full-turn comparison](angular-resolution.md#check-complete-gears-between-search-angles) measures the union of selected drawings and the two earlier references. It checks agreement with the local solver and with previous measurements. On the Spark, 18 analysis tests and nine validation tests passed before choosing any new winner.

## 2026-12-29 · Score all six edits on 335 new bodies

The Spark repeated all 37,520 spring measurements after we published the scores and decisions. [Individual ratings](edit-ranking.md#did-the-gears-improve) improved plain self-play by 0.05833 on the main score. The highest estimated net gain still won among available controls at all six settings. Every new sector tester chose sector 1 on every body. Copying each recorded answer across [identical prompts](edit-ranking.md#did-repeated-questions-affect-the-result) sometimes changed the edit, but left every self-play score unchanged. All 34 focused checks passed.

## 2026-12-29 · Separate the effects of grouping requests in the model

The [batch comparison](ranking-batches.md) holds the token IDs and width constant while changing which questions run together. Work on the three menus with repeated requests and 29 additional menus. The Spark passed four checks on the schedules, original decisions, altered inputs and comparison code. These use synthetic alternatives for the new predictions.

## 2026-12-29 · Reach the minimum catalog diameter in a static compliance test

In [Small Rim](small-rim.md#how-small-could-a-compliant-follower-be) all 36 new followers returned within tolerance, but nine were too stiff and nine were too flexible under load. Both intermediate interiors passed all nine tooth profiles. The lightest qualifying pair under either mass limit had 13,624 atoms. The Spark repeated all 324 states and checked the saved forces and torques in a separate calculation. All 16 focused checks passed. This result covers isolated compliance only.

## 2026-12-29 · Freeze the whole-pattern adapters before proposing test gears

The Spark finished training [three sets of four players](whole-pattern.md#what-did-the-designers-learn-on-the-training-requests). The independent objective check covered all 3,072 optimization steps. Supervision matched more target digits than the original checkpoint but increased the worst-load cost. Direct training and self-play both lowered it. All model variants missed every full training target and trailed the register control. Keep the original protocols and include all three seeds in the test.

## 2026-12-29 · Finish the three independent grades for Rebuild

At 384 new installations [self-play with one retry](rebuild.md#did-a-single-retry-improve-the-installed-gear) gained 0.03120 over the draft. Against supervision it gained 0.00304 with a paired 90% interval of −0.00152 to +0.00803. A neighbor rule scored 0.45703 compared with 0.43793 for self-play. Each tester chose steady torque in reverse from rest throughout. The matched step-size and duration checks both reduced the relative self-play score. The independent Spark grade panels comprised 25,856 launches and 4,938,937,906 integration steps.

## 2026-12-29 · Check matched work and retry disagreements

The [four-control comparison](rebuild.md#how-much-better-was-the-best-rule) gives the nearest-installation rule the best observed result on both measures. Both simultaneous intervals against self-play include zero. On the Spark all 32 launches from the two selected disagreements reproduced exactly. The [energy comparison](rebuild.md#compare-work-at-the-brake) checks 47,296 measured starts across four panels. Cutting the driver from E to F gained 4.03 percentage points of brake work as a fraction of supply on shared prescribed-speed successes. It lost 11.72 points of reliability on steady torque in reverse from rest.

## 2026-12-29 · Lock seven designs for the midpoint test

The [nested search](angular-resolution.md#which-drawings-did-the-search-select) on 500,192 signed measurements agreed in both solution orders. At 64, 128 and 256 input angles per pitch the unrestricted winner was `0011100033101000`. At 256 it reduced RMS torque error by 0.1423% compared with the best uniform design. Seven full drawings cover all primary and secondary comparisons. The direct midpoint results are still unknown.

## 2026-12-29 · Replay the installed and rejected machines

The [Rebuild viewer](../examples/assembly/rebuild.html) includes the screen and three grade panels across 384 installations. A second build on the Spark reproduced the file. An offline DOM check compared 58 tables and 110 selections with the encoded launches and requests. The four views of a measured 15,792-atom start also rendered with light and dark palettes. The drawing reconstructs the start. It does not simulate the motion.

## 2026-12-29 · Test the portable Whole Pattern game on training measurements

The [CPU reader](pattern-tables.md) can score any new sixteen-digit word on a stored panel. In a temporary training-only build, the Spark recovered the 38,016,416 signed readings and all 1,024 labels, including ties and penalties. Reversing the optimizer reproduced the training solutions and reward arrays. The example in the guide ran against two training placements. Full packaging and held-out results remain pending.

## 2026-12-29 · Verify the Whole Pattern training archive before evaluation

On the Spark a temporary [adapter package](pattern-tables.md#check-the-adapters) carried all 12 trained factor sets, real optimizer traces and dummy test readouts. Recovering the rewards from the 64 training placements reproduced the training report, including all 3,072 optimizer steps. All 17 marker positions passed tokenizer checks. The 32 focused tests passed. The deployed model still needs a separate check with its actual proposals.

## 2026-12-29 · Test twelve drawings against five brakes

Both checks repeated the 240 fixed launches exactly. Across all [7,680 starts](five-loads.md#how-much-torque-did-the-lighter-gears-deliver), spring-ring had the highest speed-controlled floor at 1,141.392 pN nm. No shape met the all-start rule with steady torque. All ten under the 90% mass cap passed at the highest setting with prescribed speed. Only one of the ten passed at 925 pN nm. The follow-up traced all nine failures to clearance in reverse from rest on the same starting tooth.

The [Gear Bodies archive](gear-bodies.md) includes those starts and the original elastic study. The two audits on the Spark recovered both grades, 1,010,187 equilibrium atom records, all 2,929 constructed proposals and 960 distinct starting configurations. The guide examples reconstructed a proposal, a loaded follower and a seated pair. The archive has 38 files totaling 51,929,514 bytes before public card and licensing changes.

## 2026-12-29 · Freeze a follow-up at the reverse clearance limit

The [69 prescribed starts](brake-margin.md) vary the brake and substitute the polar moment across three drawings. The original center measurements are public. A one-case check on the Spark reproduced the known 5 fs spring-ring launch and located the two hydrogen atoms at its recorded minimum. Keep the original score and evaluate new settings separately.

## 2026-12-29 · Design a comparison with feedback on one tooth at a time

A check on training data found that the combined cost differed from the sum of individual effects in 808 of 1,024 requests when taking every best single edit. Keeping edited positions four or more teeth apart gave exact sums in all 1,024. Freeze [a new comparison](tooth-combinations.md) at four fresh displacement pairs. Use the same observations for two answer formats and for seven simple rules. The test measures the worst of eight signed load costs over a full turn.

## 2026-12-29 · Compare repeated inference with a change of neighbors

The [six batch arrangements](ranking-batches.md#what-changed-when-we-grouped-the-same-prompts-differently) repeated exactly on the Spark. With the original final block, changing the neighbors of each request during the first 35 blocks changed 18 of 96 self-play decisions in plain form and 34 of 96 with counts. With the original first 35 blocks, issuing the final calls one by one changed no self-play decisions. Keep the original study scores and record the inference layout for future model comparisons.

## 2026-12-29 · Reinforce a light gear that bent too far

Three of 18 [measured reinforcements](reinforce.md#how-much-material-did-the-lightest-pass-need) passed two cycles under the rigid rim. The lightest pair weighed 113,836.780 Da, a 16.50% saving. It came from an engineering search that restored 26 carbon sites to the result of the gain rule. Five drawings failed. Eight reached a numerical angle limit and two stopped after three points. Both passes through the force audit covered 1,380,408 atomic records across 150 states on the Spark. Fix a separate travel check for all ten unresolved drawings and the lightest pass.

## 2026-12-29 · Commit the sixteen-tooth proposals

Before measuring any Whole Pattern test contacts, freeze all [4,800 GPT-OSS drawings](whole-pattern.md#what-did-the-models-submit-before-measurement), 1,440 tester moves and six controls for each request. Two of the 940 distinct model drawings also appeared among the controls. The Spark recovered the actions from the same archived scores a second time. A separate replay from the exported adapters will check generation.

## 2026-12-29 · Transfer interactions from a neighboring gear

When the starting drawing and neighbor both omitted the current displacement, the [corrected rule](tooth-combinations.md#what-did-the-training-controls-find) recovered 300 exact mean-cost winners in the 1,024 training cases. Independent edits recovered 68. The greedy worst-load rule recovered none and had the best worst-load cost. The two repetitions of the control experiment on the Spark matched. Lock the separate two-phase measurement and feedback procedure before recording any new combinations.

## 2026-12-29 · Match eight local load sites on the reinforced gear

Before applying a local force, the [three drawing inventories](rim-arcs.md) matched the load coordinates, hub and force vectors at every sector. Give each candidate both signs at 500 and 1,000 pN nm. Include its release after every signed probe. Use a separate, local compliance criterion based on displacement along the imposed load.

## 2026-12-29 · Find how close a reverse start came to failing

On one prescribed-speed reverse start, [spring-ring passed seven of nine brake settings](brake-margin.md#what-changed-when-we-eased-the-brake) at both timesteps. It missed at 924.075 pN nm after passing at 925. Spring-varied passed five settings and the reference all nine. Every inertia substitution reproduced the donor’s minimum frame and grade. Reversing the order of the 69 launches on the Spark reproduced the measurements. Retain the original Five Loads scores.

## 2026-12-29 · Match both views of the single-edit feedback

Both sets of [1,024 training prompts](tooth-combinations.md#can-the-two-encodings-use-the-same-training-run) fit the context and placed all 17 answer markers at the same positions. Token hashes reproduced on the Spark. The training targets and payoffs matched Whole Pattern. Synthetic tests exercised gradients, tied choices, shuffled batches and all three training branches in physical cut order. Freeze the training procedure before fitting either version.

## 2026-12-29 · Verify a paired comparison before opening responses

The [combination scorer](tooth-combinations.md#compare-all-27-proposals) now checks both answer layouts, saved predictions and repeated inference. Synthetic table tests include a seam interaction, tied optima, a rejected optimum and failed angles. Both elimination orders produced identical solutions. Thirty-four tests passed on the Spark. Three checks of the real tables, submissions and grades await those stages.

## 2026-12-29 · Connect the reinforcement decisions to the atoms

The [Rim Responses reader](rim-responses.md) reproduced 606 scored proposals in 56 menus, all 18 selected drawings and their original grades. With the Spark’s raw files it also reconstructed positions, forces and ASE snapshots for all 150 saved whole-rim points. Synthetic tests exercise the separate starts of signed loads and the link from each release to its immediate predecessor. The release of the full archive awaits the remaining measurements.

## 2026-12-29 · Isolate five additions to the hollow gear

Rebuilt all [32 subsets of the winning repair](five-chains.md) on the Spark. Only E alone and ABCD exceed the lateral balance allowance. The remaining 30 include four previous controls. The twice-built inventory and the rules for comparing each insertion are fixed before the new measurements. Twenty-four focused tests passed, with the final grade check pending.

## 2026-12-29 · Trace the winning repair to individual sites

Drew the [five chains](five-chains.md) from the H16 stock lattice. The full repair removed 26 hydrogen caps and added 26 carbons and 36 hydrogens. Shared atoms, cut bonds and restored atoms reproduce the 30 accepted graphs exactly. Three Spark tests checked the subset drawings, positions and cap counts. Also exercised all 32 selections in the offline preview. The figure shows the previously measured full repair.

## 2026-12-29 · Divide the finer Small Rim measurements

Extended the [range helper](small-rim.md) to measure disjoint parts of the 1.25 fs grid. The full inventory, original control launches and independent repeat are still required. Seven tests passed on the Spark, including an out-of-order measurement, an early repeat and the final complete passes.

## 2026-12-29 · Separate feedback from combined-edit payoffs

The [Tooth Combinations reader](combination-tables.md) reconstructed the 49 observations for each of 1,024 training games. All 38,016,416 underlying training readings and their original targets checked on the Spark. Synthetic tests covered the two interleaved phases, cut ranking, interaction costs across the tooth seam and population rewards. Forty-two checks passed. The real test tables, submissions, grades and archive await measurement.

## 2026-12-29 · Recover the Rebuild games and exported designers

Two fresh GPU passes reproduced 70,656 readouts and 9,984 choices on the same Spark. The [archive checks](rebuild.md#how-to-run-the-trained-player) covered all 12 adapters, both directions of feedback, the individual request path and 125,976 training and test starts. The 11 Rebuild test files gave 156 passes. The live public-table test will follow the upload.

## 2026-12-29 · Package the two ways to answer a gear question

The [export and replay tools](tooth-combinations.md#export-the-two-adapter-sets) keep the physical and cost-ranked layouts separate through the last layer. Both reconstructed inputs matched all 1,024 original training games on the Spark, including 33,554,432 integer costs and the per-tooth column order. Fifty-three tests passed. Six wait on the new measurements, trained players and complete packages.

## 2026-12-29 · Bind both tooth experiments to the original component sources

Added the source catalog, object list and original Diamond Machine Parts license to both pending archives. The [publication checks](../src/atompile/pattern_releases.py) compare the inventory, source hashes, optimizer traces, proposed drawings and replay results. The Spark passed 28 archive and player checks. Five that require complete releases or submissions remain pending.

## 2026-12-29 · Publish repair decisions, carbon edits and elastic measurements

The Spark verified the [public versions](../RELEASE.md#download-the-follow-up-experiments) of Rebuild, Gear Bodies, Sectors, Elastic Gears and both sets of twelve GPT-OSS adapters. Fresh anonymous downloads recovered all 125,976 Rebuild starts, 7,680 Gear Bodies launches, 1,436 sector menus and 834 elastic states. All 157 Rebuild tests passed. The offline table guide and the command line agreed on 1,321 transfer estimates across 605 splits.

The [three training sets with common installations](installation-groups.md#add-the-second-attempt) give 17,821 distinct settings and 142,568 starts at 1,536 sites. The test panels have no exact site in common with training or each other. A [single elastic trial](elastic-gears.md#read-one-complete-trial) also passed a fresh selective download and grade.

## 2026-12-29 · Set up a short thermal load test

Three [warm-rim controls](warm-rim.md#how-big-is-the-signal) have identical hub and rim sites in the drawings. The largest error in the finite-difference holding torque was 0.086 pN nm or less. Both initial checks matched on the Spark. For the reinforced design an ideal spring gives an equilibrium width of 97 millidegrees at 300 K versus 39.65 under the static load. Fourteen checks passed, including velocity reversal, bath coupling and restart tests. The short-time thermal response remains to be measured.

## 2026-12-29 · Check thermal decisions before measuring them

The [thermal scorer](warm-rim.md#check-the-readings) keeps a stopped attempt in the denominator, separates a single reading from a comparison with an unloaded twin and tests the work imbalance in each branch. The Spark passed 29 tests, including synthetic restarts and an audit of 42 small endpoints. The recorded-trace test awaits integration.

## 2026-12-29 · Let the designer combine source and destination

The [Open Exchange plan](open-exchange.md) gives a designer all legal chain trades on each body. The three training pilots passed construction on 807, 647 and 134 trades before historical checks. The solver agreed with full spring calculations on 39 comparisons. Fourteen checks passed on the Spark, including a cross spring requiring a removed site. The full inventory, fits and evaluation are pending.

## 2026-12-29 · Distinguish the unloaded angle from the load response

[Eight reinforced drawings](reinforce.md#what-did-a-wider-travel-limit-change) passed with more numerical travel. All eight were heavier than the lightest pass. Two lighter drawings stopped both times. Both integrations and force checks matched across 87 endpoints and 803,364 atom records. The offline check initially compared sorted JSON keys with ascending mass. Restoring the planned order fixed it. All twelve tests passed with the original measurement bytes.

## 2026-12-29 · Record the 28 GPT-OSS submissions

Two independent processes on the same Spark produced identical [predictions](machine-practice.md#did-gpt-oss-follow-the-same-option) for all 112,896 letter scores on the 672 prompts. The ordering test showed large changes. For example, Sectors self-play followed the same listed exchange just 10 times out of 144. All 36 checks passed. The physics results for these decisions remain separate.

## 2026-12-29 · Track each candidate trade

The [geometry screen](open-exchange.md#build-the-chain-inventory) reproduces both endpoints, exact exclusions, membership in the earlier six and inverse trades on a training example. Thirty focused checks passed on the Spark. The last test requires both complete inventories.

## 2026-12-29 · Recheck force balance on very soft bodies

On one previously measured [training gear](open-exchange.md#check-the-numerical-error-where-it-matters-most) the original fast solve changed two rounded trades. A correction to the inverse columns recovered all 96 readings from the six earlier choices. Two fresh processes also reproduced 2,144 readings on the 134 trades of another pilot. The Spark passed 31 focused checks. One test awaits both complete panels.

## 2026-12-29 · Read a chain before combining it with another

The [new prompts](open-exchange.md#what-does-the-model-see) fit 191 signed locations and the tester in 1,276 tokens. On the first 89 completed training inventories, both orders gave the same query positions for 81,895 possible trades. Of those, 536 duplicated another trade’s pair of rounded descriptions on the same drawing. These inventories were processed in descending order of candidate count. Twenty-nine tests passed. The test of the full token receipt remains pending.

## 2026-12-29 · Verify the masked game before training

On a [synthetic exercise](../tests/test_exchange_audit.py) with a short final batch, the replay covered all 32 updates and 340 examples. Mean losses agreed within 10⁻¹¹ per epoch. In a separate [test with two and three legal choices](../tests/test_exchange_reward.py), both gradients agreed with finite differences. On the Spark 36 checks passed. Two await complete inventories and fitted players.

## 2026-12-29 · Check both ways of presenting an exchange

The [submission and grading tests](open-exchange.md#submit-first-measure-second) recover exact choices and attacks, check the physical tie rule and catch altered scores. In a synthetic example the mean matched advantage was 1/6 with equal weight per active drawing, zero with equal weight per search history and 1/8 across all parents. Sixty checks passed on the Spark. Six await the full run.

## 2026-12-29 · Play an exchange from a saved response table

Three training drawings offered 296, 725 and 2,415 legal exchanges. The [Parquet round trip](exchange-tables.md) preserved all 54,976 new spring readings on the Spark. The reconstructed gears and rewards matched at the first, middle and last legal moves in both orientations. Sixty tests passed, including a skipped drawing with no available move and attempts to change the original scores. Three tests await the complete export and evaluation.

## 2026-12-29 · Preserve each role in the exchange game

The [export tests](open-exchange.md#export-and-verify) cover the twelve adapter paths, both orders and the independent request interface. On an existing training drawing, the checkpoint tokenizer and the training encoder agreed at all 43 query positions and on all candidate continuation tokens. The Spark passed 73 checks. Seven remain pending on the complete inputs, fits, choices, measurements and exports.

## 2026-12-29 · Match each exchange submission to the data inventory

The [release checks](../src/atompile/exchange_release.py) compare the geometry sources, prompt positions, force rows, skipped drawings, raw role scores, grade and replay. Tests caught substitutions in both training and evaluation counts. Eighteen checks passed on the Spark. Three await exported weights or tables.

## 2026-12-29 · Check both edits against the starting drawing

The [smaller rim and five-chain repair](balanced-rim.md) together shift the lateral mass center by 0.06176 Å despite staying within 0.05 Å in each step. The new combined rule admits 28 of 32 subsets on profile 975. A geometry pilot found 32 removable paths, 60 openings and 488 candidate exchanges on the complete repair. The next comparison fixes both the selection rule and the mass target before evaluating new candidates under load.

The first loader check stopped on a locale warning mixed into the source list. Removed the six stray entries and verified all twelve original file digests before running selection. The study rules and real inputs are unchanged.

## 2026-12-29 · Change the force model on seven drawings

The [comparison](force-choices.md) fixes two primary force models and three diagnostic settings. The original load cycles are known. Every setting starts from the drawing. The Spark build lists AIREBO, AIREBO-M and REBO. The parameter files from the matching LAMMPS distribution have the same digests before and after transfer to private temporary storage. No new relaxation entered the plan.

## 2026-12-29 · Choose cuts by stiffness and by balance

Two separate geometric and spring screens on the Spark gave the [same 68 nominations and controls](balanced-rim.md#how-many-drawings-reach-the-load-test). All 1,284 eligible edits had a resolved spring score. In 20 of 24 compositions the selection rules chose different designs. Fifty-seven entrants fit the pair mass budget and 36 of those also meet the shaft offset limit. The Spark passed 21 focused tests. Two checks await the complete load cycles in the two studies.

## 2026-12-29 · Check the force comparison before running it

Both [lineup checks](force-choices.md#reproduce-the-comparison) recovered the seven known AIREBO results, four passes and three failures. A one-molecule test left three settings indistinguishable. A two-molecule test exercises both the interatomic term and torsions. All five energies differed, the resultant force norms were below 10⁻⁸ eV/Å and the numerical energy differences matched the forces along the selected direction. Seven tests passed on the Spark. The eighth needs the new measurements.

## 2026-12-29 · Compare 9,120 whole-gear submissions

The [paired comparison](whole-pattern.md#did-self-play-improve-the-complete-gear) covers 480 requests across four new offset pairs. After averaging seeds, self-play had lower worst-load cost than supervision on 401 requests. It lost all 480 to training against uniform loads. In hindsight all 480 mean optima used a full sixteen-tooth period. Their mean error cost was 2.60% lower than the best repeated tooth. All 65,536 matched readings of 32 directly measured assemblies agreed exactly with the local calculation. The Spark verified the optimizer in both directions and passed 100 focused tests.

## 2026-12-29 · Reserve the angles between measurements

The 480 hindsight winners at period sixteen beat both shorter-repeat optima strictly in mean cost on their search grids. Against the best single repeated cut, 427 also won on worst-load cost and 53 lost. The [follow-up](angle-transfer.md) keeps all those choices fixed for the primary test. A second comparison lets the optimizer see denser angular samples and scores it on a common set of intermediate positions.

## 2026-12-29 · Bound the reach of an edit at 2,048 angles

The [geometric calculation](angle-transfer.md#how-many-teeth-can-affect-an-angle) preserves the earlier bound of four consecutive variable groups. The closest possible approach permits at most three groups at 948 angles and four at 1,100. The restored original sample and the seven additions partition the new drawing positions exactly. Eleven focused tests passed. One waits for both complete measurement passes.

## 2026-12-29 · Recover the whole-gear scores before changing the angle spacing

The [new reader and grader](angle-transfer.md#how-to-read-the-comparison) recover all 480 published assignments and summaries under a synthetic copy of the original grid. Both directions of optimization on the first original test mounting also recovered all 15 answers. On the Spark 23 tests passed and two await complete files. The primary comparison excludes every original angle.

## 2026-12-29 · Test the flexible rim one sector at a time

On [three bodies](rim-arcs.md#what-changed-when-we-released-the-rim) the first measurement and reverse-order repeat agreed on all 195 saved states. All 96 releases recovered. None of the 24 sectors met the deflection range. The five added chains increased stiffness against the parent in every sector. The reinforced follower still reached 118.02–165.23 millidegrees under the local force test. The benchmark plan now separates deflection and recovery. On the Spark 26 tests passed, with two additional checks waiting on a different recovery panel.

## 2026-12-29 · Match the same carbon edits across different rims

The [portable comparison](balanced-gears.md) reconstructed all 5,741 candidate deletion sets on the Spark. It traced 133 planned assignments back to 103 distinct H16 geometries and recovered all 63 archived AIREBO readings for the seven force controls. The 28 paired interiors each save 1,249.824 Da on changing the teeth. No new load measurements entered these checks. Twenty-five tests passed. Four await complete measurements.

## 2026-12-29 · Separate the effect of spreading force from a rigid constraint

[Shared Load](shared-load.md) keeps the free outer rim and the same support as the one-sector measurements. Before solving the simultaneous loads, use the archived half-load displacements at all eight sectors to predict a distribution. Freeze both fixed and optimized allocations. Equal sharing on the reinforced gear is the primary check. The previously observed single-sector stiffness ratios informed the plan.

## 2026-12-29 · Optimize an eight-sector force distribution

Two passes from the 195 original states produced the same projections. Eighteen tests passed. The [optimizer](shared-load.md#which-sectors-did-the-calculation-pick) chose the same four locations on all three drawings even with eight allowed. It predicted 97.80 millidegrees for the reinforced gear under the selected layout, versus 108.05 for equal sharing and a 40 millidegree limit. All 15 assignments and predictions are fixed before the first simultaneous-load simulation.

## 2026-12-29 · Check the measurement before the combined pushes

The [simultaneous-load code](shared-load.md#test-a-selected-layout) reproduced the displacement, recovery and energy comparisons in all 96 archived load and release pairs, including both torque magnitudes. This checks the one-sector limit of the new calculation. On the Spark 21 tests passed. One more requires new combined-load results.

## 2026-12-29 · Publish Edit Ranking and Whole Pattern

The two [public data branches](data.md#what-came-after-v1) and the 36 new GPT-OSS-120B adapters are available as work in progress. The exported [ranking models](ranking-tables.md) and [pattern models](pattern-tables.md) reproduced 19,305 decisions and 562,420 raw scores in two independent passes on the same Spark. The ranking comparison includes the original Sectors presentation. The public practice answers stay separate from a prospective benchmark.

Anonymous downloads recovered all 335 ranking comparisons and all 480 pattern comparisons on CPU. The torque audit checked the 38,016,416 training and 17,967,168 test readings in the downloaded tables and used them to recompute the training targets and test scores. The new snapshot checks leave v1 unchanged. The Spark verified 2,324 files across 41 additional datasets and 15 model releases. The guide now covers 625 splits from 46 data editions. All 1,363 transfer estimates agreed in the command line and both page layouts. The two-volume restoration and release suite passed 108 tests. A separate set of 66 model, data and integrity tests passed.

The [benchmark plan](../project-design.md#what-belongs-in-the-benchmark) adds a smoothness task with a conventional repeating tooth and held-out angles. A simple repeated tooth beat the trained policies on the original grid.

## 2026-12-29 · Keep measurement conditions separate on identical gears

[Rim Signals](rim-signals.md) links four drawings under six sets of starting conditions. Two drawings share identical atoms, coordinates and bonds across experiments. Changing the supports gives them different relaxed zeros. On the Spark we reconstructed all six reference states through Parquet. The reader kept Cartesian velocities and force hashes across all 126 endpoints of a synthetic test and rejected changes to the clock, branch and state fields. The combined test group passed 74 checks. Five await physical repeats or the final public package. The angle observer receives only timestamps and displacements.

## 2026-12-29 · Turn the contacts around the same gear

[Opposed Loads](opposed-loads.md) will compare four existing Five Loads bodies at a fixed set of supports. The carbon spring calculation on the Spark suggested that the most resistant of the light designs depends on the load distribution. The repeated openings just led the free cuts on their least resistant pair of sectors. All eight sectors loaded together slightly favored the free cuts. These development observations inform the comparison. The all-atom checks have yet to run. The independent scorer keeps both torque signs for all four pairs, including any numerical stops. Its focused tests and related checks passed 31 cases, with three waiting for measurements or the plan.

The [Opposed Loads receipt](../reports/opposed-loads-plan.json) reproduced twice on the Spark. The nearest contest among the three light gears is between the repeated openings and the free cuts. The latter has a spring stiffness of 182.74 at sectors 0 and 4 and 206.12 at sectors 2 and 6, in Å² with unit direct spring stiffness. We will test every signed case with the same free-rim relaxation and release checks.

## 2026-12-29 · Shape the interior around four load directions

[Load Paths](load-paths.md) sets the same 1,152-attempt budget per method. Keep the best designs at five mass limits. The free search can grow back earlier deletions. Its new guide considers the loss of a spring when the sole bridging site disappears. The Spark checks counted 36 second-neighbor pairs with two possible bridges in the original drawing, all outside the editable region. A perturbation test checked the derivative. Short prefixes reached 19 and eight distinct measured bodies for free cuts and circular openings respectively. The focused checks passed 21 tests, with two more waiting for results. The Opposed Loads calibration on earlier designs remains in progress.

[The Load Paths scorer](../src/atompile/path_results.py) counts one test per distinct body, preserves empty slots, and keeps the uniform-load diagnostic separate from the four paired axes. On the Spark 26 tests passed, with four waiting for completed histories or atomistic observations. Both searches began on the Spark with two CPU workers.

## 2026-12-29 · Check whether another split of the load could succeed

[Exact arithmetic on the fitted response](shared-load.md#can-any-distribution-satisfy-the-brief) rules out reaching the 20–40 millidegree band at 1,000 pN nm by redistributing nonnegative shares, even allowing a lateral force. Both response matrices give predicted balanced upper limits of 388, 409 and 458 pN nm on the parent, reinforced and earlier lightweight gears. The same four sectors were active in all twelve calculations. The Spark reproduced the fractions twice. There were 26 passing checks and one pending combined-load result. This motivates testing the boundary at actual loads.

## 2026-12-29 · Test the predicted limit to one pN nm

[Rim Thresholds](rim-thresholds.md) fixes four consecutive loads per body in both directions. Both signs must pass at the predicted load. At the next setting we need at least one overshoot with both directions numerically resolved and fully recovered. All 30 available tests passed on the Spark including independent support, work, torque and recovery calculations. Two result checks await the measurements.

## 2026-12-29 · Look at the same rim with different loads

[The three-way illustration](../examples/assembly/sharing.png) uses the original 9,170 sites of the reinforced gear. It shows projected readings at 1,000 pN nm. The drawing checks on the Spark included every site and unit load, together with the measurements behind the 48 individual-sector comparisons. The preview controls reproduced all 48 settings, including both signs. There were 33 passing tests. Three checks are waiting for the combined pushes and the integer boundary trials.

## 2026-12-30 · Compare trained policies with an option-order shortcut

Two new GPT-OSS-120B runs on the Spark produced 24 adapters. Each layout used three seeds, 1,024 training examples, four supervised epochs, six epochs against a uniform opponent and six in self-play. CPU replay covered all 6,144 optimizer steps. [Every ranked designer](tooth-combinations.md#did-the-designer-learn-a-combination-or-a-shortcut) took the best individual edit at each tooth. They matched Independent in all 147,456 training decisions without a single tied first score. Physical numbering gave different drawings in all 9,216 cases. This is a training observation. The planned test and primary comparison stay unchanged. All 37 available tests passed, with three pending measurements, submissions and grades.

## 2026-12-30 · Compare two ways to place the same carbon budget

[Ten Load Paths nominations](load-paths.md#which-shapes-reached-the-atomistic-test) came from 2,304 proposals. Both passes agreed on all six histories. Free cuts led the spring comparison at four limits, including after rotating the contacts one tooth. At 92% of reference mass the free winner was 26.38% stiffer than the best design with regular openings. We also tried limiting the free design to the mass of that specific competitor. The advantage then fell to 18.41%. At the tightest limit the regular openings won. The extra comparison leaves the atomistic nominations unchanged. Spark checks passed 28 tests. Two wait for the physical results.

## 2026-12-30 · Release a local torque and compare each atom with its own starting position

[The gear failed to return](rim-recovery.md#which-gears-returned) in 12 of 320 direct releases and five of 96 after a two-stage relaxation. Every miss followed a positive applied torque in a pair with an earlier energy discrepancy above 10%. In each case the unloaded energy dropped, though the contact and bond checks passed. These observations do not show whether another push can restore the earlier shape. The two original incomplete drawings remain in the record. On the Spark the two new passes agreed on all 416 endpoints and 106 focused checks passed.

## 2026-12-30 · Apply the opposite torque from the changed state

[The reversal test](rim-reversal.md) fixes seventeen histories and up to 231 new relaxed states. First check whether a matching negative pulse restores the earlier shape. Separately require two alternating cycles and control trials that leave the new shape unchanged. The Spark verified all 34 input references, including reused initial states. Tests passed 110 checks, with the final state comparison pending. The reports preserve the distinction between an unavailable observation and a measured third state.

## 2026-12-30 · Find a lighter repair by removing three chains together

[The two-chain repair](five-chains.md#how-many-chains-were-necessary) cut the mass of the previous passing pair by 174.202 Da. Of 32 subsets the two passes were CD and ABCDE. All nine admissible lighter candidates missed. All three unresolved cases were heavier. The Spark reproduced 255 states and four prior controls. All 28 focused tests passed. The [drawing](../examples/assembly/chains.html) checked every subset and reproduced the earlier five-chain illustration exactly. A margin of just 0.087 millidegrees makes CD a candidate for a separate comparison of force models.

## 2026-12-30 · Publish the unloaded gear states

[Rim Responses](rim-responses.md) is a [public AtomPile practice release](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-responses). Both full passes and the anonymous download on the Spark reproduced 1,316 states with 12,846,445 atom records, 512 local releases and 606 repair proposals. At three endpoints of one drawing the new zeros agreed to within 0.00000061 Å at every site. The downloaded tables recovered all projected responses in Shared Load. The [table guide](../examples/data/tables.html) now covers 646 splits from 47 editions. The Spark checked all 1,410 transfer estimates and 96 focused tests. The public v1 branches are unchanged.

## 2026-12-30 · Count the regions where the design removed carbon

The [ten load-path drawings](load-paths.md#did-a-repeating-shape-emerge-on-its-own) contained 71 connected regions of removed carbon. Every region touched both sides by the original hydrogen termination test. The free search went from twelve nearly evenly spaced cuts at 94% mass to nine less regular cuts at 92%. The [comparison](../examples/assembly/paths.html) retains every atom and bond for each drawing. The Spark passed 30 checks with two tests awaiting full physics results. All ten XYZ exports preserved the coordinates and site order.

## 2026-12-30 · Compare six repairs with identical mass and composition

[Paired Chains](paired-chains.md) keeps all six earlier trials of the 113,662.578 Da designs. The AIREBO control on CD passed by 0.087 millidegrees. Check every control, then compare the change to AIREBO-M and three diagnostic interaction settings. The setup and checks of the force gradient passed 34 tests on the Spark. Two tests await both panels of measurements.

## 2026-12-30 · Measure simultaneous pushes

[Shared Load](shared-load.md#how-well-did-the-predictions-travel) confirmed the predicted failure of the uniform eight-sector split. The peak reading fell from 108.14 to 97.79 millidegrees on selecting the four force-balanced pushes. The limit is 40. All 30 pushes and returns reproduced on the Spark. The largest absolute error in the frozen estimates was 0.231 millidegrees. The Spark passed 34 focused checks with two awaiting the boundary trial and final viewer.

## 2026-12-30 · Give the model one tooth to change

[One Tooth](one-tooth.md) narrows the action to keeping the combined gear or revising one position. The 1,024 training cases motivated the experiment. Adding individual effects won 883 times, tied three times and lost 138 times against keeping the gear. The best single repair in hindsight won 1,018 times. All 50,176 drawings matched the signed angular readings on the Spark twice. The trainer passed 26 checks. Two await model training. Keep the joint test observations sealed through both new fits and commit both sets of submissions before grading.

## 2026-12-30 · Lock the one-tooth decision and scorer

The [paired submission and scoring checks](one-tooth.md#submit-before-scoring) passed 42 tests on the Spark, including signed errors across the tooth-15 seam, positions shared with the original probes and missed or clipped angles. Six checks await the fits, commitments and results. The ranked observations are common to both studies. The scorer requires the decisions from both before grading a repair.

## 2026-12-30 · Find a case where rounding changes the answer

[The boundary trial](rim-thresholds.md#which-signs-actually-passed) confirmed two of the three integer predictions. The reinforced gear gave 40.00143 millidegrees under positive 409 pN nm and 39.99931 under negative 409. Both signs passed at 408. All 24 releases recovered. Both passes agreed on the Spark and all 36 focused tests passed. The [offline comparison](../examples/assembly/sharing.html) includes 72 pairs of signed trials. Each load control reproduced its recorded assignment in both color modes. The generated comparison image matched the original illustration byte for byte.

## 2026-12-30 · Check the effect of stopping the relaxation

[The precision check](torque-precision.md) follows the missed prediction at 409. Tighten the force target by factors of 100 and 1,000 on the existing loaded and unloaded coordinates. Also solve both signs at 409 from the new unloaded geometry. The original scores remain fixed. The Spark passed 42 checks with one pending the new measurements.

## 2026-12-30 · Recover the split decision from a fresh start

[Torque Precision](torque-precision.md#does-the-split-survive) reached all 16 force targets on both passes. Every loaded comparison preserved the original result. At 409 pN nm the positive push gave 40.001375 millidegrees and the negative one 39.999249 at a force norm below 10⁻⁹ eV/Å. Starting again from the refined unloaded gear changed each result by less than six billionths of a millidegree. Both signs passed at 408. The Spark passed all 43 focused tests.

## 2026-12-30 · Put every single revision in reach of a CPU reader

The [One Tooth table contract](repair-tables.md) separates the measured probes from the 49 possible answers and the two model submissions. On training game 333 the estimate and the best answer altered the same tooth. The predicted cut raised worst cost by 11.86%, while a different cut reduced it by 1.10%. This is the largest training loss from following the estimate. The Spark passed 52 tests and skipped seven pending predictions, scores and archives. Both player layouts and the receipt checks are ready for verification after submission.

## 2026-12-30 · Check who benefited from guided self-play

[Both GPT-OSS-120B fits](one-tooth.md#how-often-did-training-help) completed on the Spark with the same ranked prefix and frozen base readouts. All 6,144 optimizer steps matched the CPU objective check. Guided self-play lowered worst-load cost by 54.22 (pN nm)² on average against the additive rule in training. It won 174 requests, tied 331 and lost 519 after averaging the three seed costs per request. Omitting the most favorable installation reduces the gain to 3.14. The [diagnostic](../reports/repair-effects.json) keeps every question. The Spark passed 47 focused tests. Four await the joint submissions and grades. Both test input sets remain sealed.

## 2026-12-30 · Specify three service torques before reading the new load results

[Service Loads](service-loads.md) uses two older shapes to choose a low, middle and high torque and predict the deflections of the ten Load Paths nominees. Each drawing must pass all eight signed pushes and releases at every setting. At each mass limit report the highest setting passed and whether that gear also passed at every lower setting. The Spark checked the twelve original bodies and fixtures and passed 59 tests. Three await completed physical observations. The Opposed Loads calibration runs and the separate Load Paths trials are in progress.

## 2026-12-30 · Connect a mass budget to the individual force measurements

The [Rim Limits reader](rim-limits.md) reconstructs the ten search nominees and scores a specified mass saving over one or more torque levels. The Spark verified the 18 drawings and replayed the selection from all 2,304 proposals. Of these, 1,118 yielded spring scores. The prototype recovered the deflections of all 51 boundary states and 16 precision states from their coordinates and internal forces. There were 93 passing checks and six pending measurements or archives. The service trials and package verification remain open.

## 2026-12-30 · Keep all installations in view

[One Tooth](one-tooth.md#does-a-gain-transfer-across-installations) now pairs the costs on each of 32 installations and measures the change after omitting any one of them. It also separates requests by the overlap between the two sets of 49 drawings and compares the trained testers with two constant loads. The Spark passed 49 focused tests. Five await measured predictions or grades. Both passes over 64 private equilibrium tables have finished with matching hashes. Only the planned observations enter the next step.

## 2026-12-30 · Recover six equal-mass repairs alongside the original search

The [Balanced Gears reader](balanced-gears.md#compare-the-same-mass-under-two-interactions) keeps the six equal-mass repairs separate from the seven earlier force controls. The two force panels, original chain search and compact drawings contain 163 assignments to 103 distinct followers. The Spark reconstructed the six original histories with all 54 readings and checked their fingerprints. There were 53 passing tests. Five await the new measurements. The force models are still under comparison.

## 2026-12-30 · Count the exchanges before measuring the new gears

[Open Exchange](open-exchange.md#how-many-exchanges-survived) screened 993,355 pairs in both orders on the Spark. All 996 training drawings and 440 evaluation drawings have legal moves. The new sets contain 541,980 and 114,207 trades respectively. They yield 541,732 and 113,676 distinct child drawings. All 32 inventory checks passed. Only the training measurements and token checks may proceed at this stage. Keep evaluation responses sealed until both sets of proposals are recorded.

## 2026-12-30 · Compare two ways to change shape

[Shape Change](shape-change.md) retains the same seventeen pairs of unloaded shapes as Rim Reversal. They share eight distinct starting states. For each pair, sample a straight interpolation and a path through seven constrained relaxations. Compare the peak energy at 65 positions on each path. Also subtract the work done by a forward or reverse push at each position. These peaks describe the chosen paths. The Spark reproduced the starting coordinates and force fields from the previous experiments, recovered the analytic answer on an asymmetric quadratic test and passed 115 checks. Two await the new measurements.

## 2026-12-30 · Count the choices hidden by rounded descriptions

The [Open Exchange prompts](open-exchange.md#can-the-designer-tell-the-chains-apart) fit within 1,280 tokens. The Spark checked 629,796 training tokens and 287,294 tokens in each test order, including every allowed continuation. Of the 114,207 legal evaluation trades, 2,727 share their pair of descriptions with a different legal trade in the same drawing. They occur on 124 of 440 starting geometries. All physical choices retain their own entries. The original and reversed orders have identical counts. There were 36 passing checks and one pending submission.

## 2026-12-30 · Publish only the allowed draft observations before prediction

The [observation phase](tooth-combinations.md#which-drawings-were-available-before-the-test) passed both orders of measurement on 32 installations with two angular grids each. The independent whole-gear check on the first one matched all 73,728 signed values. All seven sets of control choices are frozen. Every independent drawing differs from the draft in five to twelve positions, so none of the 49 candidate single repairs is among the 49 measured probes for that request. The public report includes both fitted model digests. Keep all other measurements private until the paired GPU submissions are complete.

## 2026-12-30 · A distributed load concealed eight failures

The [Opposed Loads comparison](opposed-loads.md#which-designs-passed-on-all-four-axes) gave a single pass, the solid reference. Repeated openings met both eight-sector checks at 1,000 pN nm but exceeded 40 millidegrees on all eight opposing pushes. The free-cut control had an unresolved zero. The stiffness comparison between free and repeated openings is inconclusive. Both traversals on the Spark gave the same 84 atomic states. All 34 focused tests passed. The reference and repeated openings will set the Service Loads grid.

## 2026-12-30 · Set the service torques from the two controls

The published [calibration formula](service-loads.md#frozen-operating-points) yielded 875, 1,070 and 1,265 pN nm. The first plan attempt stopped because I had mistakenly required three levels below 1,000. Kept the config and shared functions pinned. Corrected the service runner and reader before writing the first plan or measuring any service loads. Tested both signs at all three torques and the reference, including rejection of unscheduled loads. The Spark passed 95 checks with five awaiting data. Two builds gave identical forecasts without access to any Load Paths scores. The predicted lightest designs across all three settings differ by 1,417.638 Da in favor of the free search.

## 2026-12-30 · Map the far side of a released gear

Rebuilt [the eight poses under load and eight after release](rim-recovery.md#one-large-shift) from the full public Rim Responses download on the Spark. At +1,000 pN nm in sector 0 on `fixed.240317.0420.D`, the opposite sector retained 71.1% of the total squared motion from the initial zero. The figure uses fixed length and displacement scales and keeps the sites in drawing order. Two builds agreed. All 39 focused tests passed. Checked both sectors and all torques in the offline viewer, including a close view without hydrogen.

## 2026-12-30 · Give two gears the same preparation

Following the unresolved free-cut zero, registered a [matched comparison](conditioned-rim.md) on two existing gears. Use the release following the first negative opposing pair on each. Keep the same shafts and fields, all ten loads and the same recovery requirements. The experiment asks if the stiffer design changes between a pair of contacts and a distributed load. On the Spark, checked both initial releases against new force evaluations before taking any new measurements. Passed 37 focused checks, with two waiting for results.

## 2026-12-30 · Keep the preparation history with the original trial

Added a sixth panel to the [Rim Limits reader](rim-limits.md#which-way-does-the-rim-move). The two new starting states have to match the exact releases from the earlier trials. This adds 20 signed tests and up to 42 state records, including both repeated zeros. After updating the original five-panel count test, 98 checks passed on the Spark and eight skipped. The separate run with the load library and prior releases supplied already exercised the initial force check.

## 2026-12-30 · Recheck the largest exchange menus first

The [per-drawing replay](open-exchange.md#check-the-numerical-error-where-it-matters-most) can start while the main solver measures later drawings. All ranges use the same digests and worker. The second pass still compares the bytes of every drawing. Checked incomplete, reordered, altered and unsealed inputs on the Spark. 24 tests passed with the final inventory check pending.

## 2026-12-30 · One design passed both primary force models

Repeated [35 matched calculations](force-choices.md#which-designs-passed-both-models) on the Spark. All seven AIREBO controls reproduced their original measurements. The regular ring passed under both AIREBO and AIREBO-M. The two step 296 variants bent too far in the latter. Two of its other trials reached the 0.5° guard at the initial zero, including the five-chain repair. Across all five settings there were 315 states. All 963 additional close C–C observations joined sites with a common neighbor. Recorded the distinction between numerical stops and measured failures in the benchmark design. Nine checks passed, including all five interactions. No cloud compute.

## 2026-12-30 · Match the two follow-ups to the original coordinates

Added a [reader and archive builder](rim-histories.md) for the 17 changes. The starting data contain six distinct carbon drawings and eight original zeros. Matched all 51 preparation arrays to the public Rim Responses tables on the Spark. A fresh calculation at both ends of every path differed by at most 3.79 × 10⁻¹⁰ eV and 1.15 × 10⁻¹⁴ eV/Å. A separate dry run with synthetic stops recovered the original 511,224 site records from Parquet. Passed 29 tests, with three waiting for complete follow-up results.

## 2026-12-30 · Test the earlier passing interiors under both force models

The [Two Rims protocol](two-rims.md) crosses all twelve earlier AIREBO passes with profiles 963 and 975. In a geometry pilot on the Spark, one transfer failed the balance requirement. That leaves 46 force calculations and 17 known controls. Exclude both previously tested bodies from the new forecast evaluation on either profile. The predictor chooses proposal 506 for both sizes. Passed 26 focused checks. Two further checks await measurements. No new force result entered this selection.

## 2026-12-30 · Freeze the 46 combinations of geometry and interaction

Reconstructed the [lineup and forecasts](two-rims.md#reproduce-the-comparison) twice on the Spark. Proposals 506 and 279 satisfy both extra balance checks at each diameter. Kept every other geometrically eligible drawing on the primary list. The [plan](../reports/two-rims-plan.json) pins each known control and retains the rejected transfer separately.

## 2026-12-30 · Commit both sets of gear decisions together

Before grading either experiment, two reads on the Spark agreed on all 1,290,240 output scores across [Tooth Combinations](tooth-combinations.md#what-did-the-designers-submit) and [One Tooth](one-tooth.md#which-repairs-did-the-designers-choose). The ranked shortcut extended to all 69,120 held-out tooth decisions from nine trained policies. The guided self-play repairs agreed with the additive choice on 54, 64 and 62 of 480 requests. All six repair testers picked the strongest negative load every time. Twelve submission checks passed.

## 2026-12-30 · Add the diameter transfers to Balanced Gears

The [fifth split](balanced-gears.md#which-smaller-gears-still-meet-the-limits) now takes the inventory to 209 assignments on 123 distinct follower drawings. Checked the atom mapping to the intact rotor, center shifts, all 17 control histories and recovery of the forecast before entering any new results. The Spark suite passed 62 checks. Five checks await complete mechanical trials.

## 2026-12-30 · Compare whole gears with individual repairs on the same requests

The primary [whole-gear](tooth-combinations.md#did-the-120b-designer-use-combinations) comparison tied Independent on all 480 requests at all three seeds. The post hoc leader on average worst-load cost was unadapted GPT-OSS-120B in physical order. One of the three uniform-opponent seeds did better. [Guided self-play repairs](one-tooth.md#did-the-training-gain-survive) lost to the additive rule on 352 requests, tied on 39 and won on 89. The loss persisted after removing any one of the 32 installations. Both studies use the same measured test conditions.

Checked both score reports twice and replayed the whole-gear results offline. Corrected a release test that had requested a zero disk reserve, below the enforced minimum. The Spark suite passed 117 checks. Five checks await the archives.

## 2026-12-30 · Align both torque grids in the combination archive

The first export stopped before writing a release because only the test grid had a phase column. The [reader and writer](combination-tables.md) now use the same field on both splits and check the distinct number of loads. The single training grid has phase zero. Added a round trip and two checks against using a test grid as training data. The original study and Whole Pattern archives are unchanged. On the Spark 23 checks passed and three awaited release records.

## 2026-12-30 · Exercise the last two-phase installation

The first full archive audit caught a second issue before release. An Arrow batch length overwrote the number of phases between reading the first and second grids. That left site zero intact but broke the offset for later sites. A new test reads site 31 in multiple batches and checks every angular sample and each reconstructed observation. It passed with 23 other checks on the Spark. Three release checks were pending. We retained the initial draft separately to compare the rebuilt manifest.

## 2026-12-30 · Separate the value of measurements from a preference for one cut

The unadapted designer favored cut 0 on 85.9% of teeth. Pinned the [fixed designs and matched swaps](probe-swaps.md) before scoring them. This diagnostic uses the same cases that motivated it. Synthetic checks exercise all 1,440 ordered pairs and a rule that reads only the measurements. The original submissions and their costs agree with the input files. Seven checks passed and one awaits the fixed controls.

## 2026-12-30 · Require an exact original forward pass before interpreting any swaps

The [crossed input check](probe-swaps.md#recompute-the-crossed-choices) preserves the position of every output marker, checks the original hidden states and compares all raw scores. Eleven checks passed on the Spark including a synthetic sign-bit difference that an equality test on decoded words would miss. Three checks await records.

## 2026-12-30 · Seal the four prompt sets

[Every swap](probe-swaps.md#did-the-input-lengths-change) changed the token inputs and preserved all 17 answer positions. The original sequence remained intact on all 480 controls. Two builds agreed. The Spark passed 12 checks with two awaiting the fixed and model comparisons.

## 2026-12-30 · Require one rim to work across the full tolerance range

Pinned [five levels of symmetry](fixed-rim.md), the new grid and a worst-condition comparison before fitting. The search accounts for every 16-tooth word and checks the smallest tied design in either direction. Synthetic tests cover the seam, balance exclusions, tied costs and a challenger that forces a compromise. The Spark passed 18 checks. One awaits the training comparison.

## 2026-12-30 · Commit one rim before testing new displacements

The best [fixed drawing](fixed-rim.md#what-did-the-training-search-choose) changed five teeth within six consecutive positions. The worst training cost fell 2.40% below the best shorter repeat. Eight real settings already suffice to prove the optimum on all 2,432. Both search directions agreed and all 19 checks passed. Keep the 45 entries including identical drawings before launching the fresh comparison.

## 2026-12-30 · Check the simplest repeated tooth against every submitted policy

The [fixed drawing comparison](probe-swaps.md#what-happened-with-one-fixed-drawing) reversed the ranking once a simpler control entered. Repeating cut 0 beat the best average method on 348 requests and lost on 103 with 29 ties. Both traversals of the signed table agreed for all 27,148 request and drawing combinations, including the original choices. This is a post hoc result.

## 2026-12-30 · Check the five changed teeth in isolation and together

Added every [subset of the five edits](fixed-rim.md#which-of-the-five-teeth-matter) as a diagnostic without changing the primary comparison. All 32 subsets met the balance limit. Compared shared contacts with direct assembly under the old nominal mounting and all 38 training torques. The Spark passed 24 checks, with one waiting for the roster. The new test conditions remain unmeasured.

## 2026-12-30 · Recover both sets of training outcomes from the shared grid

The adapter audit and repair exporter each encountered a reader that still expected the older four-column training grid. The repair table now reads the phase-aware panels directly. The adapter audit checks for phase zero before passing the four original columns to the frozen Whole Pattern reader. Added separate tests for each path. The combination weights rebuilt with the identical 88-file manifest. Repeated the swap token audit and compared the receipts. Only the adapter package source digest changed. The Spark passed 33 checks with one waiting for both forward passes.

## 2026-12-30 · Seal 49 physical drawings and both scoring paths

The [new angular grid](fixed-rim.md#run-the-new-grid) has 2,192 distinct site and drawing pairs, including 280 in the primary and register-specific lineups. Reproduced the roster and checked selection of worst settings, directions, recovery of both endpoints and calibration against complete assemblies on prior training angles. Of 30 Spark checks, 29 passed and one awaits measurements.

## 2026-12-30 · Repeat the opposing pushes after matching the preparation

Both gears returned to the [prepared state](conditioned-rim.md#what-changed-after-preparation) in all ten trials each. They stayed in the target band only under spread loading. The repeated design bent less in the worst case under both distributions of load. The predicted reversal failed. The free cut's original unresolved zero stays on record. Reverse execution matched all states on the same Spark. Of 106 related checks, 101 passed and five await the remaining trials and archives.

## 2026-12-30 · Why the five changes work together on the training grid

Every [single edit](fixed-rim.md#could-a-designer-find-the-five-edits-one-at-a-time) increased the worst cost on its own. There is a strictly improving path if teeth 11 and 15 change together first. Adding effects at each fixed setting before taking the maximum still predicted the wrong direction. Pair corrections picked the right gear, and three-way terms recovered every cost. This is a follow-up on the fitted design. Apply the same calculations to the fresh grid without changing any submissions.

Added an [offline comparison](../examples/assembly/five-teeth.html) and a [drawing](../examples/assembly/five-teeth.png) from the measured geometries. Reconstructed all 32 bonded graphs and checked every switch against the corresponding pair of outcomes. The Spark passed 47 checks with two waiting for the fresh grid.

## 2026-12-30 · Rebuild every fixed gear from tables

Added the [Fixed Rim reader and export procedure](fixed-tables.md). A temporary training archive on the Spark recovered 19,922,944 signed observations, the same best pair of edits, all 49 committed geometries and the full training interaction analysis. The test measurements are still running. The Spark passed 55 checks with three waiting for results and the final archive.

## 2026-12-30 · A two-tooth move without an answer key

[Checking the entire rim](distant-teeth.md) confirmed that no single change helped at the start. The only useful pair among 1,080 possibilities changed teeth 11 and 15 together. Their contact windows never overlap. Adding effects at each setting before maximizing therefore worked exactly. The rule using measured singles and inferred distant pairs reached the known optimum in four moves with 229 distinct drawings queried. The unrestricted pair search used 4,126. This comparison followed the full search and used only training measurements.

The Spark checked the angular readings separately from the window calculation at each of five visited drawings and all 1,128 neighbors. Reduced the initial repair to a [five-setting question](../examples/assembly/tooth-puzzle.md) with one correct answer. Of 45 checks, 43 passed and two await the fresh angular grid.

## 2026-12-30 · Test the margin on six repairs of equal mass

[CD passed under AIREBO](paired-chains.md#did-the-lightest-repair-survive-the-second-test) again. Under AIREBO-M every pair stopped at the angle limit before loading. We could neither confirm the pass nor rank the six pairs across models. Without explicit torsion, all six bent too far.

Repeated all 30 trials on the Spark, reproduced the prior controls and audited 270 states. Corrected the saved-cycle test's reference to the compressed reader and checked that unresolved responses stay out of the comparison. All 37 checks passed.

## 2026-12-30 · Limit the designer to one trial of an interacting pair

Added [Pair Trial](pair-trial.md). With 49 observations we know the costs of 697 drawings exactly. A 50th query lets the designer try one nearby pair. On training requests the best nearby pair beat the incumbent 501 times in 1,024. Taking an interaction estimate from the nearest other installation gained 64.69 of a possible 77.08 (pN nm)², compared with 56.46 from adding individual effects.

The Spark verified every training cost by two routes in both orders and passed 30 checks. The comparison uses previously studied requests. Keep the new test grades out of the design and submission steps.

## 2026-12-30 · Give each nearby pair its own model score

Committed the [one-trial training and evaluation procedure](pair-trial.md#train-and-replay), including the tester, fallback and all three seeds. Each of the 661,760 legal continuations added exactly one token with the original GPT-OSS tokenizer. The untouched decoder made the same 1,024 decisions as Additive.

A temporary Arrow export on the Spark preserved all 442,368 training trials. The [reader example](pair-tables.md) compares the same request as One Tooth. The best trial looks 187.18 worse than the incumbent before simulation and turns out 111.37 better. The Spark passed 61 checks. Four more await training, play, grading and the final archive.

## 2026-12-30 · Make the one-trial designer portable

Added [single-request inference, release checks and replay](pair-tables.md#run-a-designer) for Pair Trial. On the Spark, all twelve adapter paths and the 35-token vocabulary match the expected layout. The single-request prompts agreed with their batch versions. The release checks passed 34 tests with three more waiting for submissions and the archive. Model export requires the final grades.

## 2026-12-30 · Compare two designs across a letter swap

Verified [25,056 pairwise preferences](practice-pairs.md) from the 29 practice players on the Spark. Unmodified GPT-OSS reversed every preference on Repair and Exchange. For the exchange event the supervised Sectors players kept 191 of 432 preferences and the self-play players kept 120.

The combined comparison cancels an additive position preference shared across both prompts. It uses two presentations. The original six-way score remains separate. Published the decisions and grading rules before using the answer key. All 33 available checks passed. The last requires the physical grades.

## 2026-12-30 · Bring the machine drawings together

The [gallery](../examples/assembly/README.md) follows the changes in the spokes, holes, repairs, mounting and teeth. It links the drawings to their measurements, downloadable atoms, offline controls and known failures. The comparison at 92% of the starting mass distinguishes the spring search under a common allowance from the result under the smaller mass actually used by the regular design.

## 2026-12-30 · Reload the designers for both repair tasks

The [Combination Players](../reports/combination-players-replay.json) and [Tooth Repairers](../reports/tooth-repairers-replay.json) reproduced **24,960 decisions and 1,290,240 scores** after reloading all 48 adapters on the Spark. Each package replayed twice. The two experiments share 480 test requests. The first allows a complete drawing and the second allows at most one change.

Rechecked the 32,768 contact panels and all 73,696 alternative repairs in the CPU archives. Verified the four export receipts, read the same example with both procedures and passed 138 focused checks. Two further checks need the public archives or the new probe submissions. The recorded designer can repair the gear on request 16. Its success on this example coexists with an average loss against the additive rule.

## 2026-12-30 · Select three compact pairs for motion

The [Compact Drive](compact-drive.md) challenge combines the static cycles and rigid motor requirements on the same drawings. Of the 36 finalists within both the mass and alignment budgets, 17 use new interiors. Select the lightest and the one with the largest spring coefficient, plus the two-chain repair CD. The load results have no role in these choices.

On the Spark, the exterior coordinates matched exactly beyond 3.2 nm and the two mounting geometries met the envelope and clearance checks for internal edits. All 21 available tests passed, including a case where each motor works only on a different mounting. Three more need the plan or measured results.

The Spark rebuilt the [three nominees](../reports/compact-drive-plan.json) twice. Their follower moments of inertia span 690,233 to 691,015 Da nm². The plan and geometry checks bring the total to 22 passing checks. The two result checks wait for the launches and the elastic cycles.

## 2026-12-30 · Try a question from each event

The [offline form](../examples/benchmark/README.md#try-it-yourself) starts with seven public examples and offers the remaining questions in both orders. Rebuilt it from just the two question files, their receipt and the template using the command in the entry guide. The scoring rules and original prompts are unchanged.

The Spark passed 42 focused checks. The paired grade check still needs the answer key. A separate browser DOM test exercised all seven event formats, the percentage field, invalid inputs and both end screens. Tested all 672 decisions with synthetic answers and nine saved positions. The Python submission reader accepted both exported files without errors. These checks contain no evidence about player performance.

## 2026-12-30 · Try both published tooth games from a clean download

Released [Tooth Combinations](combination-tables.md) and [One Tooth](repair-tables.md) as public practice tables with their 48 GPT-OSS-120B adapters. On the Spark, downloaded all four packages without credentials. Started with one selected shard from each dataset and reproduced the full comparisons from the published tables. The downloaded players matched the model receipts and training checks. The [worked example](training.md#replay-one-choice-before-loading-weights) now uses the same request to show the difference between selecting every tooth and reconsidering one. It reproduced the three worst costs of 27,607.90, 27,578.12 and 27,288.33 (pN nm)².

The [post-v1 index](data.md#what-came-after-v1) covers 44 datasets and 17 experimental model releases. Verified 2,841 files and all 13,584,354,670 bytes in the combined local collection on the Spark. The rebuilt table guide retains all 646 previous splits and now includes 670. Both mobile and desktop layouts matched 1,462 transfer estimates. All 96 release checks passed. The v1 files are unchanged.

## 2026-12-30 · Separate the practice questions from the answers

The [new AtomPile reader](practice-tables.md) can recover the original and reordered prompt files without any predictions. The Spark also reconstructed the 29 submissions from 60 Parquet files of questions and decisions. Both question files matched their original bytes. Each player has a separate file per order. The check reproduced 19,488 choices and all 116,928 letter scores from the recorded runs.

Used synthetic outcomes and synthetic decisions to test all four tables together. All 11 available checks passed in an isolated Spark directory. One check requires the finished release. No physical scores entered this rehearsal. The complete benchmark archive will follow the pending launch checks.

## 2026-12-30 · Check the practice review before seeing outcomes

Prepared a [separate review](../examples/benchmark/README.md#review-after-an-attempt) using the same progress reader as the blind practice form. The builder checks every outcome mapping against the two prompt orders. It will reproduce the published model scores before displaying them.

In an independent Spark directory, the two synthetic checks passed. A third will run once the review contains the measured answers. Verified all 13 event and order combinations in a browser DOM test with made-up scores. Checked six saved attempts ranging from one to 672 answers against the standard Python scorer. Every primary score matched, including forfeited repairs.

## 2026-12-30 · Compare self-play with the same number of designer updates

Checked the [ten comparisons](training.md#does-training-the-tester-help) from seven published games. Both branches matched on updates, examples and token counts at every epoch in all 30 runs. Self-play beat its uniform branch eight times, tied four times and trailed 18 times. The only sweep for self-play was Edit Ranking with plain inputs. Whole Pattern improved from 35,734.17 after supervision to 34,510.53 under self-play, while the uniform branch reached 33,890.71. Lower costs are better.

The Spark reproduced the summary twice and passed six checks, including changes to one branch’s training order, token, update or example count. This is a retrospective comparison across related experiments. There is no pooled score across physical objectives.

## 2026-12-30 · Freeze the feedback substitutions

Two runs of [Probe Swaps](probe-swaps.md#did-the-answers-change) agreed on 1,290,240 scores. All 480 original records matched with the feedback unchanged. At fixed printed displacements, the untouched checkpoint changed 1,343 drawings when given feedback from the other three displacements. Committed all ten designers’ decisions and three testers’ choices before evaluating the costs.

## 2026-12-30 · Score the crossed readings

Checked 53,788 drawing and target pairs in both directions. Matching [the readings to the physical setup](probe-swaps.md#did-the-right-feedback-improve-the-drawing) helped the unchanged GPT-OSS model on 632 comparisons, tied on 97 and hurt on 711. Supplying the other readings lowered average worst cost by 6.07 (pN nm)², about 0.019%. Correct feedback helped the three self-play seeds by 29.08 on average, Greedy by 347.27 and Independent by 206.70.

The Spark passed 139 focused checks. One integration test expects locally installed copies of the two repair releases. Their public downloads were verified separately. The benchmark design now calls for measuring the change in decision and the improvement over a fixed part separately.

## 2026-12-30 · Verify the working collection across two stores

The complete Spark suite on the published Tooth Combinations and One Tooth checkout finished with 4,168 passes, 36 skips and ten PettingZoo warnings about the two agents’ spaces and observations. The repository’s experimental releases were split between disk and temporary memory. The shared archive test found them all. One additional check expected both repair folders in the default directory and skipped. The other 35 skips needed outstanding measurements, training or releases at the time they ran.

Checked the reason for that skip. The selective Hub download correctly failed the complete-archive check. It has extra public card files and omits some provenance. The full pair passed. Connected the One Tooth and Pair Trial tests to the [same optional roots](data.md#store-experiments-on-more-than-one-drive) as the offline restoration test. Tested a missing, split and duplicated pair. The Spark passed 24 checks including complete local restoration. The one skip needs the forthcoming Pair Trial data and designers. An additional 72 practice and training checks passed with three pending the practice grades and release.

## 2026-12-30 · Put one fixed rim through 2,304 fresh settings

The [five-tooth pattern](fixed-rim.md#did-the-five-teeth-transfer) raised worst squared torque error by 10.85% on the new grid after lowering it by 2.40% during selection. The reference gear won each of eight displacement groups. None of the 31 edited subsets beat it on the full grid. Accounting for pair interactions recovered the right winner on each grid. The result concerns rigid stationary contacts.

The two Spark passes agreed on 40,402,944 readings. Every one of the 149,472 direct checks matched exactly. The [updated comparison](../examples/assembly/five-teeth.html) opens on the fresh result and retains the training costs for both endpoints and the other 30 subsets. Checked all 64 combinations of subset and grid against the scores and bonded graphs. The Spark passed 57 focused checks, with one waiting for the portable dataset.

## 2026-12-30 · Package all 32 tooth combinations on both grids

The Spark rebuilt [the Fixed Rim comparison](fixed-tables.md) from a 38,580,255-byte collection of 155 files, including both signed grids, every selection and the geometry edits. Both replay passes recovered the costs for all 49 drawings, including the 17 additional controls. The 60,325,888 signed readings preserve the distinction between sampling angles and varying physical setups. All 58 focused checks passed. The archive transferred intact.

## 2026-12-30 · Separate placement, loads and angle sampling

Committed the [crossed comparison](fixed-rim.md#which-change-reversed-the-result) for the two original gears. It measures all combinations of old and new test settings, then checks each of four angular phases independently. The two endpoint results are already known. No additional design can enter this diagnostic. The Spark passed 66 checks including signed reading comparisons, changing the location of the maximum, a three-factor example and an integer overflow case. One check needs the new measurements.

## 2026-12-30 · Train on the value of a last simulation

Trained the [three Pair Trial runs](pair-trial.md#how-did-the-designers-spend-the-trial-during-training) on the Spark. The frozen GPT-OSS-120B prefix took 1,069 seconds. Training the 331,776-parameter adapters took another 1,198 seconds. The two CPU checks reproduced the objectives for 3,072 steps to within 4.45 × 10⁻¹⁶. The starting policy chose exactly the same 1,024 draws as Additive.

Across the training set, uniform loads and a learned tester gained 61.55 and 61.62 (pN nm)² per request. Both improved on Additive at 56.46. Nearest gained 64.69. We froze all twelve adapters before running them on test prompts.

## 2026-12-30 · Verify the public Fixed Rim archive

Downloaded the [two cost tables and their installation records](fixed-tables.md#make-a-two-tooth-move) without credentials. They reproduced both endpoint comparisons on the Spark with 2,127,984 bytes. The first strict improvement on the training grid uses two teeth, 11 and 15. Reading all 13 splits then recovered every signed reaction and the 49 geometry checks.

The post-v1 release contains 45 datasets and 17 groups of adapters. All 2,996 files matched. Verified 1,490 transfer requests in each layout of the offline table guide and retained every earlier split. All 96 release checks passed.

## 2026-12-30 · Reconstruct the first design from a single angular phase

Prepared the [Rim Angles tables](angle-transfer.md#try-a-different-set-of-angles) for the two ongoing angle studies. The first original band reproduced 23,600.18 (pN nm)² using one repeated cut and 23,388.89 with independent cuts. Practiced storing 13,440 submissions by using the original measurements at every phase. The Spark read back the original optimal patterns at permitted periods 1, 4 and 16. This only checks the reader. It provides no new measurements.

Passed 97 checks including loss aggregation across phases and the signed and clipped torque records. Four checks await the complete grids, scores and export.

## 2026-12-30 · Match three compact designs to their brake tests

The [Balanced Gears reader](balanced-gears.md#does-a-gear-that-bends-also-turn) can recover both endpoints of the new comparison. Rebuilt all three selected followers from their carbon lists. Each matched the recorded atom order, mass and moment of inertia. Read back a 768-row launch table using copies of an earlier stock control, checked both time grids and rejected altered labels and missing starts. This was a format check. The repeated compact motion and static trials are still running.

The Spark passed 97 checks. Seven are waiting for the new simulations or the release.

## 2026-12-30 · Freeze the extra simulations

Committed [6,720 choices by 14 rules and designers](../reports/pair-trial-choices.json) on the 480 Pair Trial requests before grading. Two GPT-OSS-120B passes on the Spark returned identical scores. The training decoder and the separate NumPy reader agreed on every designer action. Saved the [floating point scores](../reports/pair-trial-logits.json.gz) and each tester’s load choice. The nearest and median rules both use the original training installations.

## 2026-12-30 · Count gains as well as successful changes

On the [Pair Trial test](pair-trial.md#did-the-extra-trial-beat-the-simple-sum), Additive made fewer useful changes than self-play but recovered 80.8% of the improvement available, against 77.4%. All three seeds lost to Additive. The lookup that led in training fell to 65.7%. Verified a second traversal and graded again from the compressed outcomes with no signed source panels attached. The Spark passed 64 checks. One needs the full archive.

Every learned tester put its highest probability on load 7 throughout the test. We tried using the previous gear’s worst load on the same proposals. That would have made 680 correct calls on the 795 accepted changes across seeds, compared with 362. The prompt withholds that load index. This diagnostic helps design the next comparison without changing any grades.

## 2026-12-30 · Ask which machines fit a budget

The [machine catalog](machine-catalog.md) now answers torque, power, mass, diameter and pass questions from the original 7,680 rigid launches. It can require a separate elastic pass. Under a 122,701.6512 Da budget five compliant designs transmitted at least 1,100 pN nm at prescribed speed. Spring-varied was lightest. Ring ranked first for power. The differences in power and torque were small.

Checked every published number in the new example on the Spark. Passed 43 tests including conflicting shared controls, unmeasured and unresolved states, mixing placements, rounding at a size limit and a case with 31 of 32 starts. Three tests await the smaller gears’ new launch results or their matched grades.

## 2026-12-30 · Look inside a qualifying machine

The [gear comparison](../examples/assembly/limits.html) opens with the lightest compliant design in the 90% example. Select a follower to inspect the assembly, check each measured brake or see which condition knocked it out. A cut through the middle of the gears reveals the open areas behind the surface atoms.

Built the file twice on the Spark and matched the displayed sites against the original coordinates. Verified all 12 pairs in the page. Separately reconstructed the nominal geometry for all 53 planned pairs, including the two overlapping controls, without reading any additional outcomes. Checked the viewer in light and dark modes, an infeasible limit, the 925 pN nm failure and the change of leader for power. Passed 44 tests with three still waiting for measurements.

## 2026-12-30 · Rebuild Pair Trial from its release

Packed 1,504 games with 649,728 possible trials. The data reader needs no base model. The model archive has twelve GPT-OSS-120B adapters for three seeds plus the frozen and adapted scores, prompts and training records.

Verified each training trajectory and every saved decision on the Spark. Loading only the exported adapters and the original base checkpoint, two new GPU runs reproduced all 2,088,960 scores on 480 requests and recovered the 6,240 model responses. All 102 release checks passed. The [model reader](pair-tables.md#run-a-designer) can also recover a saved trial on CPU.

## 2026-12-30 · Commit a new load feedback comparison

The [plan](load-feedback.md) adds one line to the previous prompt and keeps the same training cases and simulator budget. The primary outcome is a change in the designer’s performance on 960 new requests. Score both testers on a fixed set of Additive proposals as a separate diagnostic.

Verified 19,584 signed readings at a previously published Fixed Rim placement against the new angular reader. All matched exactly. Rebuilt the eight starting drawings from the training cases alone. Nineteen checks passed with synthetic grids, tie and rounding cases, reserved disk space and invalid placements. Two checks await the larger runs. No outcomes from the new placements entered this decision.

## 2026-12-30 · Set the two radii of the new grid

Reproduced the [Load Feedback schedule](../reports/load-feedback-plan.json) twice on the Spark. It assigns eight registrations at each of four directions and two radii, with separate jobs for the two angular phases. All 64 mountings fit inside the angular coverage proof. The minimum lower bound on core separation is 15.45 Å compared with a 10.2 Å cutoff. No measurements of the 432 candidate trials were needed to build the schedule.

## 2026-12-30 · Pair Trial data and adapters

Published the [trial tables](pair-tables.md) and [twelve GPT-OSS-120B adapters](training.md) as the public Hugging Face branches `pair-trial` and `pair-designers`. Replayed 2,088,960 stored scores, verified both downloads and recovered the same policy choices and training measurements. Across the follow-up branches the [file audit](../reports/hub-research-check.json) now covers 3,121 files and 13,889,892,532 bytes. The [table guide](../examples/data/tables.html) passed the mobile and desktop checks on all 695 splits. The original release is unchanged.

## 2026-12-30 · Keep the last query in view

The extra line in [Load Feedback](load-feedback.md) puts 269 of 1,024 training prompts over the old 384-token limit. Verified all 450,560 legal continuations on Spark with a 400-token input. The longest actual prompt takes 386 positions. The new test will use the same width for both formats. The answer vocabulary and causal markers match Pair Trial. No text was shortened or removed.

## 2026-12-30 · Check that the only intervention is feedback

On the Spark CPU, regenerated all 3,538,944 training costs, the 1,024 best actions, the 442,368 prior scores and the incumbent costs from the original [trial](pair-trial.md). Confirmed the same digests before fitting the [informed policies](load-feedback.md). The 1,024 prompts now total 392,975 tokens including all markers. The training code uses the existing optimizer and adds position checks for the longer context.

## 2026-12-30 · Keep hidden pair costs out of the prompts

The [input builder](load-feedback.md#what-reaches-the-players) reads only the starting gear and single substitutions into the observation archive. Tested a synthetic case at the seam between teeth 15 and 0. Changing the response requiring both edits left every public measurement unchanged. The same response changed the observations when it belonged to the draft instead. On Spark, 26 checks passed and three await the full training and measurement runs.

## 2026-12-30 · Compare the two sets of weights on both prompts

Committed the [inference runner](load-feedback.md#submit-the-trials) and decision checks. The runner reads no pair measurements on the 64 held-out installations. For each prompt it shares one base readout among six testers and 18 designers. Compare the resulting 41 methods, including both uncorrected base results and three engineering rules. Exercise the 480-row boundary, timing-independent agreement between repeats, altered or missing scores, changed controls and swapped proposals. Passed 34 checks on the Spark with four awaiting the runs.

## 2026-12-30 · Fix the load and designer comparisons

The [Load Feedback scorer](load-feedback.md#score-a-locked-submission) pools seeds before aggregating the eight displacements. Dropping one direction always drops both radii. Count testers on a common set of proposals and separately on their own accepted trials. Validate all four combinations of prompt and adapters against the published Pair Trial cost and fallback checks. The Spark passed 42 checks with five waiting for live measurements, weights or decisions. This stage used fabricated outcomes to check the paired scores.

## 2026-12-30 · Every internal peak fell between the relaxed positions

Two independent traversals on the Spark reproduced 2,210 AIREBO samples along [paths between unloaded shapes](shape-change.md#did-bending-lower-the-peak). Bending lowered all 15 resolved internal peaks. With a positive load that held only for three histories of one drawing. Two more histories failed the same projected force check and stay unresolved. On the largest displacement, the highest interior knot was 1.98 meV above the start. A point between knots reached 5.48 meV. Passed 116 checks with one waiting for the separate pulse study.

## 2026-12-30 · Require a stiffer wheel and eight returns

The [Flexible Exchange comparison](flexible-exchange.md) fixes six starting wheels with 185 to 372 legal moves each. Give each of six methods one choice per gear. For each trained strategy vote among three proposals. Compare stiffness and return under AIREBO with no tuning on revised drawings. Rebuilt the six original wheels on the Spark and tested the first legal trade in each for composition, support, load vectors and inverse. No evaluation forces entered the selection. Passed 34 checks with two waiting for the actual submissions.

## 2026-12-30 · Rebuild the original six wheels

Twice reproduced the [Flexible Exchange inputs](../reports/flexible-exchange-parents.json) on the Spark before model submissions. Matched all six original parents including the previous failure to recover. Across those cases there are 1,603 allowed carbon exchanges. The selection file contains no child response.

## 2026-12-30 · Validate the flexible exchange fixture before nominations

The new reader reproduced the force, contact and return checks on all 102 saved states of the six original flexible gears on the Spark. Using each original as its own control gave zero gain in all 24 stiffness comparisons and five complete recoveries. We used temporary copies of those states. We have yet to measure the new nominees. The focused checks passed 57 tests and skipped three that require later records.

## 2026-12-30 · Naming the current worst load left the training choice constant

All three new GPT-OSS testers chose load 7 for every training request. Mean self-play gain on the 1,024 training cases was 61.08 with the cue and 61.62 without. Replaying the objectives for 3,072 steps on the Spark gave a largest mean discrepancy of 4.44 × 10⁻¹⁶. The test grids are still running. Retain both prompts, all adapters and the planned crossings.

## 2026-12-30 · Check both prompts without opening a test trial

The [Load Feedback reader](feedback-tables.md) keeps the same training cases as Pair Trial. It separates the new prompts from each set of 432 extra trials and reconstructs both test phases. Verified the prompt, action and angle round trips on controls on the Spark. Focused checks passed 56 tests with five waiting for new records. The public dataset is pending the full experiment.

## 2026-12-30 · Repeat the spring responses on the full training inventory

The two Spark traversals agreed on 996 parents, 541,980 moves and 8,671,680 response entries. Of these moves 10,456 had a direct reconstruction. All eight solver stops involved opening.0476. Keep them as failures. We paused only the launcher between traversals until the last independent range had finished, then resumed it and checked the complete inventory.

## 2026-12-30 · Prepare to verify the feedback experiment with public weights

Added an adapter reader, two-prompt exporter and independent archive checks. The CPU reader can recover an action without reading a trial. The planned GPU repeat uses the earlier public adapters as controls. The Spark passed 84 focused tests and skipped seven pending the test measurements, choices and releases. A test caught the new placement of the vocabulary field. The exporter now checks the original marker positions and codes against both records.

## 2026-12-30 · When does load 7 make sense?

On the 1,024 training requests no proposal could improve the incumbent in 523 cases. In the 501 other cases, load 7 minimized the designer’s expected bonus 351 times against the original self-play runs. The incumbent’s hardest load did so 415 times. The learned distribution beat the best constant distribution in each of six runs. Within a register and load band, reassigning the tester’s probabilities across mountings made every run worse. This [training diagnostic](load-incentives.md) leaves both designers and their payoffs unchanged. Both Spark passes agreed. Focused checks passed 29 tests. One awaits the test data.

## 2026-12-30 · Nine uneven openings passed all eight static loads

The Spark reproduced all 208 saved states and the one stop in [Load Paths](load-paths.md#which-gear-was-lightest-after-the-load-test). Each search placed two designs in range with recovery on all eight trials. The lightest free pair weighed 125,077.509 Da, 2.11% below the lightest passing regular pair. Only the regular nominee passed at 94% and only the free nominee passed at 92%. The fixed hub and single nominal torque limit the claim. Verified all ten coordinate exports and updated the gallery with the scores. The combined load and angle suite passed 45 checks. Used the Spark and existing resources.

## 2026-12-30 · The finer search transferred to new angles in aggregate

[Angular resolution](angular-resolution.md#did-the-finer-grid-help) checked seven complete gears at six signed loads and 8,192 angles. All 344,064 readings repeated on the Spark. The finest search chose `0011100033101000`. Against a repeated zero at ±925 pN nm, midpoint RMS fell by 0.1424%. The negative side improved 1.0206%, while the positive side worsened 0.7753%. Weighting positive torque above 57.91% of the trials favors the uniform gear. The same tradeoff held at the two transfer loads. The 16-sample winner increased the midpoint RMS by 5.23%. These are stationary rigid tests at one mounting.

## 2026-12-30 · Freeze the reversible tooth selection

Use the original 4,096 fine angles for [Reversible Teeth](reversible-teeth.md). Before separating signs, 27,850 patterns beat the uniform sum before centering exclusions. Enumerate every competitor including ties with two arc splits. Fix three ranges of positive load frequency and a fresh set of angles, with tests at 8.150 nm and two shifted spacings. The Spark checks passed 23 tests with the future receipt test skipped.

## 2026-12-30 · Only one challenger beat the reference across the balanced mix

Both partitions produced identical candidate lists for [Reversible Teeth](reversible-teeth.md#which-teeth-survived-the-two-directions). Among 27,850 lower sums, 11,466 reduced positive-load error and 16,384 reduced negative-load error. None improved both signs separately. Only the edit to tooth 10 beat the reference throughout a 40–60% mix. Its smallest RMS margin was 0.000125%. The three nominees and new grid protocol are fixed before simulation. The verification test now requests the required disk reserve. All 30 checks passed on the Spark.

## 2026-12-30 · Connect model decisions to flexible measurements

Added [Exchange Loads](flexible-exchange.md#read-a-gear-before-and-after-an-edit) readers and a packer for six motionless pairs before and after the submitted edits. They retain the original and reversed scores, carbon changes, loaded and unloaded atom states and partial runs. On the Spark we recovered all 102 previous parent arrays, both sector stiffnesses and all six original recovery labels. Of 88 checks, 84 passed and four await new decisions or measurements. The data will follow the measurements.

## 2026-12-30 · Ask whether a better tester teaches a better move

Set the [Best Reply](best-reply.md) comparison after the tester incentives on training examples. Start both branches at each of six matched supervised GPT-OSS-120B checkpoints. One trains against the exact regularized response to the current distribution. The other keeps just the guaranteed improvement. Compare the first against the learned opponent on the original prompts. The plan calls for freezing all choices before either evaluation of the 960 Load Feedback cases. No additional paid compute.

## 2026-12-30 · Check the two objectives before training

The [Best Reply](best-reply.md#check-the-training-calculation) code verified all six starting weights, both caches and the training arrays on the Spark. A rehearsal with the first seed’s earlier uniform-opponent traces matched the independent CPU calculation within 1.2 × 10⁻¹⁶ across both prompts. The training checks passed 20 tests with two skipped. No placement test outcomes used.

## 2026-12-30 · Separate predictions from trial outcomes

[Best Reply decisions](best-reply.md#choose-a-drawing-blind) check each matched base and supervised output against the Load Feedback submissions. A second decoder checks every trial index. On the Spark 30 checks passed, four await measured runs. Both studies need their decisions recorded before either one is scored.

## 2026-12-30 · All three Open Exchange runs completed

Both independent CPU checks on the Spark recovered all 3,024 optimizer steps of [Open Exchange](open-exchange.md#what-did-the-players-learn-on-the-training-drawings). On the 996 training drawings across three seeds, 57.60% passed after supervision, 66.13% after training with a uniform sector and 66.63% after self-play. Each of 12 GPT-OSS-120B adapters has 331,776 trainable parameters. All three runs stay in the evaluation.

## 2026-12-30 · Check the paired score before the decisions

[Best Reply scoring](best-reply.md#score-the-same-choice-in-the-same-installation) shares the Load Feedback measurements and checks the digest for all 1,129 drawings on each of 960 requests. Artificial panels tested identity, fallback, direction grouping, matched gains and totals beyond the range of a signed 64-bit integer. Spark checks passed 37 tests with six pending measured inputs.

## 2026-12-30 · Try smaller cuts on the nine-opening gear

[Edge Trimming](edge-trimming.md) fixes two ways to trade stiffness for mass. At each step try every eligible exposed chain of two to ten carbon sites on the current rotor. Separately allow the older free search only the actual mass of each regular winner. Before deciding the protocol, count moves on ten drawings and check geometric reachability with eight short walks. No proposed child received a spring or atomistic score in that check.

## 2026-12-30 · Verify the chain inventory and score

The [Edge Trimming search](edge-trimming.md#follow-a-chain) recovered 24 removable paths on the starting gear and the four earlier free drawings within the regular winners’ actual masses. A direct check on the first proposed cut agreed with the second stiffness solver. The Spark passed 27 checks with one waiting for the completed paths. Each path will repeat with reversed candidate order before any new flexible load test.

## 2026-12-30 · Lock the additional load and release tests

[Edge Trimming](edge-trimming.md#measure-a-nominated-gear) will count the lightest passing pair across the two paths. A separate table compares prior regular controls with free cuts within the actual masses. The synthetic case includes a failed path even when all four controls pass. Of 43 checks on the Spark, 41 passed and two await the packed measurements.

## 2026-12-30 · The speed motor hid a loss under steady torque

[Mixed Teeth](mixed-teeth.md#did-the-irregular-teeth-help-the-gears-turn) finished two matching passes over 2,560 starts, 866,880,000 integration steps apiece. The indexed design passed 103 of 128 paired conditions to the repeated cut’s 111. It gained two and lost ten. All ten losses fell below 90% speed in the second half at the finer step. None of the ten drawings earned a combined torque guarantee. The Spark passed 70 mixed-tooth checks and nine checks covering the reconstructed launches and comparison code.

## 2026-12-30 · Test a way to screen moving gears

[Indexed Motion](indexed-motion.md) uses the nine earlier mixed-tooth drawings for development. Decompose each pose into the common atoms and the alternatives at each active tooth. On the Spark the largest scaled error at four input angles in the grid check was below 1.7 × 10⁻¹² across 701 lags per angle. Of 23 tests, 22 passed and one needs the full grid. Calibration and search selections will precede new launch measurements.

## 2026-12-30 · Verify the motion estimate on a spring

The [new screen](indexed-motion.md#let-the-input-shaft-accelerate) passed the powered spring, energy derivatives, periodic seam and reversed launch checks on the Spark. The prescribed-speed motor and the steady torque motor both returned 925 pN nm within 0.004 pN nm on the warm spring check. Of 27 tests, 26 passed and one needs the complete contact grid. No design was selected by that check.

## 2026-12-30 · Trimming reaches the last mass limit

Reversed both candidate lists and reproduced 139 cuts. Recorded all 2,604 attempted moves and fixed the twelve drawings before the first AIREBO cycle. At the 90% limit both new minimum spring scores exceed 235 Å². At 89% the two paths give equal masses with distinct shapes.

## 2026-12-30 · Compare motion estimates at four resolutions

Locked the pilot before running the estimator. Verified all 1,152 paired outcomes against the released direct runs. The torque motor accounts for 181 of 188 failed starts among the nine indexed drawings. Report both kinds of error and keep any stops in the denominator.

## 2026-12-30 · A lighter interior holds up on two rims

Proposal 506 passes both static force models on both diameters. At 117,508.624 Da on 975 it saves 3.14% against the regular ring on that rim. Six outcomes remain unresolved. Verified all 414 states twice, reproduced 17 control cycles and checked the original report bytes after restoring field order on replay. All 29 related tests pass.

## 2026-12-30 · How often does the best tooth pattern change?

Recorded every exact transition as the share of positive loads varies, using all eligible assignments and two orders of tooth elimination. The uniform family switches once and individual teeth switch the winning pattern sixteen times. Verified 500,192 signed local measurements and recovered the 405,504 available full-gear readings through the portable tables. The separate shifted checks are still running. The related tests passed 53 checks with one release check pending.

## 2026-12-30 · The reverse pulse did not reset the gear

Reproduced 231 states in 17 histories. In 14 first reversals the displacement projected past the original shape while loaded. All 124 unloaded states matched the altered shape, including all controls and stronger pulses. No stops or unresolved cases. The 111 related tests passed.

## 2026-12-30 · A benchmark with a provably costly intermediate edit

At the one transition that changes three cuts, optimized the other thirteen teeth under each of the 64 local choices in both orders. Actual paths match the lower bounds for every edit limit. The minimum increase above 172.770127 pN nm is 0.769889, 0.005849 or zero. Added a standalone route checker. The 23 related checks passed, with one archive test pending.

## 2026-12-30 · A fresh grid for twenty-five complete drawings

Hold the paths and all directional winners fixed. Measure the 4,096 angles at three quarters of each original interval. Check both torque signs and repeat with smaller batches. Compare the one-edit penalty with allowing two changes among the eight combinations. Thirty-four checks passed before measurement, with two waiting for data.

## 2026-12-30 · Portable checks for the next twelve designers

The [Best Reply replay](best-reply.md#try-a-best-reply-designer) checks both prompts at the common evaluation width and requires agreement with all six supervised controls. The portable format reuses the Load Feedback tables. Its two objectives have separate inference paths and share the proposal decoder. Of the related checks, 113 passed and thirteen await measurements, choices or releases.

## 2026-12-30 · A smoother gear or a favorable set of angles?

In [Angle Transfer](angle-transfer.md#did-the-advantage-survive) the original unrestricted winners lost to the corresponding repeated cuts on 462 of 480 between-angle comparisons. Increasing the design grid from 16 to 64 points per pitch produced 480 wins on a common test with an average advantage of just 0.0706%. The maximum over eight loads improved in 152. Reproduced all 224 blocks, checked both search directions and passed 25 tests on the Spark.

## 2026-12-30 · Archive the unloading histories

The [Rim Histories reader](rim-histories.md) covers 17 shifts in six gear bodies, with 231 states from reversing the applied load. Verified 2,492 coordinate sets containing 24,979,840 atom records on the Spark. Full and selective reads use the same atom indices and same simulation outcomes.

## 2026-12-30 · Check each field against the complete gear

Reversed the contact table and recovered 6,413,690 variable contributions. The largest scaled difference on 44,864 direct comparisons was 1.36 × 10⁻¹¹ or less. Rebuilt six gears to check screening for center shift and inertia. The Spark passed 32 checks before the final grid and pilot. Updated the benchmark plan to isolate angular overfitting and cold reverse starts.

## 2026-12-30 · Calibrate the moving gear screen

The [four resolutions](indexed-motion.md#did-the-screen-catch-a-bad-start) all agreed with all 576 speed-controlled reference starts. At 5 fs the estimate caught 166 of 181 torque failures and rejected three torque passes. All 4,608 predictions repeated in reverse order. Checked the separate paired scoring implementation on the original 2,560 starts including the earlier control. The 45 related checks passed.

## 2026-12-30 · Use two step sizes when screening candidates

The [matched interpolator](indexed-motion.md#match-both-step-limits) missed 11 failures and rejected five good starts among 1,152 development cases. Locked the population search, primary comparison and four selection criteria before running the search. All six new direct checks will include all 128 openings and both step sizes. The Spark passed 28 checks with one waiting for the proposed designs.

## 2026-12-30 · What reversed the ranking of the two gears?

Across four combinations of loads and shaft placements, the [five edits](fixed-rim.md#the-ranking-follows-the-angle-samples) won on the original phase and lost on every other phase. The crossed comparison assigns 98.4% of the change in the gap to angular sampling. Both orders gave identical results for 19,398,656 readings each. All 75,776 full-assembly checks agreed. Passed 67 related tests.

## 2026-12-30 · Public gear histories

Verified anonymous access to [Rim Histories](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-histories), including all 2,492 structures and a selective read. Rebuilt the public index of 47 additional datasets and 18 experimental model releases. The table guide agreed with the reader on 1,540 requests on desktop and on mobile.

## 2026-12-30 · Check the new load and angle combinations

The [Load Feedback grid](../reports/load-feedback-grid.json) holds 72,013,824 signed readings from 64 shaft settings at two phases. Reversing angles and loads gave identical results on the Spark. All 18,432 full-gear comparisons were exact. This record covers the measurements before choosing or scoring the new repairs.

## 2026-12-30 · Fix the comparison for new launch designs

The [direct motion test](indexed-motion.md#test-the-six-drawings-in-motion) compares the first new selection to 111 paired starts for the uniform design. Keep gains and losses by opening, direction, drive and initial speed. Only a strict gain counts for the primary comparison. The other five are diagnostics. Passed 31 tests on the Spark, with three awaiting proposals and new records.

## 2026-12-30 · Archive the measurements between design angles

[Rim Angles](angle-transfer.md) combines the 480 requests and 13,440 scored choices with a separate test of two fixed gears. The Spark checked the 299-file archive against the signed measurements under both protocols. Passed 101 related tests.

## 2026-12-30 · Try both mounts and both drives

[Compact Drive](compact-drive.md#what-happened-on-the-brake) measured 768 starts twice. Moving the shafts closer raised the best count from zero to 21 of 64 on both steps. The torque motor passed just once across three gears. In a test of deliberately corrupted data, crossing motor types hit the missing speed schedule before the label check. The tests now cover each rejection separately. Passed 23 checks with one joint result pending.

## 2026-12-30 · Find the missed return

At [875 pN nm](service-loads.md#which-design-worked-across-loads) the repeated openings won on mass. At 1,070 the free design saved 2.11% against the best repeated pattern. None of the nominees qualified at 1,265. One free design passed 23 of 24 signed cycles and missed only the release after a negative push on sectors 0 and 4. Counted every failure and verified both traversals. The Spark passed 103 related tests, with three archive checks awaiting their data.

## 2026-12-30 · Let both gears deform at the contact

[Loaded Mesh](loaded-mesh.md#did-independent-tooth-cuts-still-help) repeated 1,024 requests on the Spark. The indexed gear offered 315 usable states versus 281. Only 275 settings worked on both. On these the indexed gear had 19.83% higher RMS input torque error. Neither had a complete score. Retained the missing cases and checked all 1,017 endpoints. All 60 related tests passed.

## 2026-12-30 · Keep torque coverage and recovery in the scorecard

The [benchmark plan](../project-design.md#what-belongs-in-the-benchmark) now distinguishes the number of usable poses from torque error on the common subset, and requires a stated preparation before a return test. [Rim Limits](rim-limits.md) combines six studies, 2,304 design attempts and 1,005 saved states. Checked 10,556,203 atom records in the archive. Passed 104 tests with two thermal checks still waiting.

## 2026-12-30 · Release the flexible contact data

[Loaded Mesh](loaded-mesh.md#read-an-atomic-state) includes 1,017 scored and unscored endpoint structures, the 15,792-atom calibration state and all seven early stops. Recovered the signed moments and compared every atom array on the Spark. All 60 tests passed. The 83-file archive contains 14,131,752 atom records.

## 2026-12-30 · Preserve the new zero separately

After the missed return, 952 atoms lay over 0.01 Å from their original positions, including 553 carbons. [Prepared Gears](prepared-gears.md) uses that released state as a common zero for a new full panel. Freeze one pulse for all four drawings. Both sets of original coordinates and forces passed the Spark check. Passed 38 tests with two skips, including the pending comparison.

## 2026-12-30 · Public torque samples

The [Rim Angles archive](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-angles) is available for reuse. Checked anonymous downloads, regraded the original questions from the tables and reproduced the measured ranking reversal. The updated table guide agrees with the reader on 1,564 transfer requests at both display sizes.

## 2026-12-30 · One trade for the failed cycle

[Return Exchange](return-exchange.md) fixes the policy comparison and an additional search with direct feedback. A geometry pilot found 88 mass-neutral trades after balance and training exclusions. Freeze the original choices before the first push and the extra choices before the other 23. Passed 21 tests with two awaiting published records.

## 2026-12-30 · Test the effect of reordering the available repairs

All 795,140 GPT-OSS scores [reproduced exactly](open-exchange.md#does-the-order-of-choices-matter) for matching prompts. With the list reversed the learned-opponent designers chose the same move 181 times across 1,320 comparisons. Committed both presentations and all controls before the grade. The Spark passed 122 checks with four waiting for results or exports.

## 2026-12-30 · Measure shared nominations once per pass

The [Flexible Exchange vote](flexible-exchange.md#six-starting-gears-and-thirty-edits) produced 30 distinct drawings in 36 submissions. On one gear all trained designer families voted for the same move. Verified both reconstructions and passed 59 tests. One check awaits flexible measurements.

## 2026-12-30 · Keep the trained players fixed

The [new transfer prompt](return-exchange.md#recreate-the-nominations) uses the same weights, answer vocabulary and fitted linear predictor. Checked the inventory, exact scoring and vote reconstruction on the Spark. Passed 38 checks with the GPU decision record pending.

## 2026-12-30 · Preserve both parts of every return test

The [single-cycle grader](return-exchange.md#repeat-the-force-tests) reproduced all 12 prior high-load decisions. The complete grader separately counts repaired and newly lost cycles and checks that the first push and recovery match. The Spark passed 58 tests. Four more need new answers or simulation records.

## 2026-12-30 · Rebuild the public load results

Verified every atomic record from [Rim Limits](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-limits) and [Loaded Mesh](https://huggingface.co/datasets/nicktitterton/atompile/tree/loaded-mesh) after anonymous downloads. The isolated wheel initially lacked the optional ASE extra. The base wheel reproduced the grade, and the environment with ASE 3.30.0 also recovered forces on all 15,792 calibration sites. The updated guide agreed on 1,625 transfers at each display size. The supplemental index now lists 50 data releases and 18 model releases.

## 2026-12-30 · Separate bending from driving a load

All 9,728 [Small Rim integrations](small-rim.md#did-the-smaller-gears-work-in-motion) agreed across passes. With smaller teeth no start worked at both steps on the original mounting. Moving the axes 0.218 nm closer recovered 676 of 1,152 speed-controlled starts and seven under steady torque. No minimum-diameter gear met both requirements. Passed all 71 related checks on the Spark.

## 2026-12-30 · Check the stronger training opponents

All 4,608 new optimizer steps are covered in the [Best Reply training record](best-reply.md#did-a-best-reply-change-the-training-result). The best reply gave a slightly larger mean training gain than the learned opponent for both prompts. The Spark passed 38 checks with five waiting for evaluation.

## 2026-12-30 · Freeze the return repairs

The [vote](return-exchange.md#which-edits-did-the-models-choose) produced one shared proposal from the three trained methods and three more from the controls. No force measurements of these edits have entered the choice. Reproduced all 624 scores and passed 39 related checks.

## 2026-12-30 · Compare 29 players on seven events

[Machine Practice](machine-practice.md#what-did-the-models-get-right) now includes the answer key, grades, sample files and offline review. Sectors self-play scored 0.488 on Exchange versus 0.333 for GPT-OSS base and 0.780 for the engineering rule. Inkling missed every failed start while GPT-OSS missed every successful one. Checked the command-line examples and matched the review against the Python scorer for six saved attempts. Passed 75 checks with the table export pending.

## 2026-12-30 · Choose an irregular sixteen-tooth pattern

[Searching the launch estimates](indexed-motion.md#what-did-the-search-predict) nominated a pattern estimated to pass 119 of 128 starts. Repeated 980,992 estimated starts in the other order. All six choices are frozen before the direct motion tests. Passed 33 checks with one pending measurement.

## 2026-12-30 · Small and indexed teeth in one archive

[Gear Rims](gear-rims.md) connects editable geometry, 53,760 stationary measurements, all 360 elastic states and two launch grids with 128 shared starts. The Spark checked 3,571,704 atomic records and the 12,160 distinct launch cases. Passed 71 related tests.

## 2026-12-30 · Keep questions and measured answers separate

The [practice archive](practice-tables.md) holds 672 prompts, 2,304 measured options and 19,488 submissions. Verified both scoring passes and the transferred files. The Spark passed 75 checks in the checkout and the additional archive test on the staged volume.

## 2026-12-30 · Combine both orders before choosing an edit

After seeing changes in the submitted choices we added a [separate two-request test](two-orders.md). It keeps the original one-request result and compares the pooled decision with a coin toss between presentations. The physical evaluation is still running. The Spark passed 32 checks with three records pending.

## 2026-12-30 · Give each designer identical test settings

Both versions of the [960 questions](../reports/load-feedback-tokens.json) have the same action vocabulary, placement and request order. The Spark verified all token boundaries in two passes. The trained branches and their comparison rules were already committed.

## 2026-12-30 · Check the reversible designs between previous angles

The [single change](reversible-teeth.md#did-a-single-tooth-still-help-on-new-angles) improved the entire 40–60% mixture on all three shaft spacings. Its smallest advantage at the initial spacing was just 0.000216 pN nm. Neither challenger won on both pure directions. All 73,728 readings repeated. Passed 53 tests with the data archive pending.

## 2026-12-30 · Find edits that win only after reading both orders

The [pooled designer](two-orders.md#when-did-combining-scores-change-the-proposal) proposed a third trade in 399 of 1,320 self-play cases. No combined maximum was tied. Checked both original submissions and the two-view combinations. Passed 33 tests with two waiting for grades.

## 2026-12-30 · Choose a rim for the direction of the load

Built the [Tooth Directions tables](../cards/tooth-directions.md) and replayed the optimization. The two Spark audits checked 25 choices, 500,192 local readings and 479,232 signed readings across four grids. The 53 files occupy 5,747,419 bytes. All 54 focused tests passed. The quarters between earlier samples remain a check on static torque and say nothing about motion during a reversal.

## 2026-12-30 · What to carry into the scored benchmark

Connected the public questions, event scores, reordered choices and reader to the [project overview](../README.md#what-worked). Recorded why the [prospective evaluation](../project-design.md#how-to-compare-current-llms) needs a separate failure measure, paired presentation checks and a joint pass whenever the brief requires both compliant and moving gears.

## 2026-12-30 · Public gear trials and seven practice events

Published [Gear Rims](gear-rims.md) and [Machine Practice](practice-tables.md) as separate CC BY 4.0 WIP editions on Hugging Face. Rechecked 3,982 files and 16,661,223,397 bytes across all 70 supplements on the Spark. A fresh wheel recovered both gear panels with 12,288 launches combined. Reconstructed the 19,488 model decisions from the downloaded tables and tested separate access to just the questions or one player. The table browser matched all 1,668 tested download plans at both widths. No change to the v1 snapshots.

## 2026-12-30 · Reconstruct the nine openings after any cut

The [Trimmed Gears reader](trimmed-gears.md) follows both 68 and 71 accepted edits on the starting gear. It also recovers the exact comparison budgets from the earlier free search, including the missing candidate at 90%. Of 76 focused tests on the Spark, 73 passed and three await the force measurements and release. The selection check reproduced all eight new and four mass-matched drawings. No atomistic outcome enters their choice.

## 2026-12-30 · Remove presentation order from endpoint scoring

[Single Chains](single-chains.md) maps 83,386 listed training chains to 36,803 marker strings and 38,349 test entries to 4,109. Compare centered GPT-OSS against a fixed physical score and a learned correction, with the same supervision, uniform and self-play games. Fit on the 996 training gears. Spring evaluation on the 440 familiar test parents is under way. Only the inventories and earlier nominations have been used in this decision. All 31 initial checks passed on the Spark.

## 2026-12-30 · Follow the winners as the direction changes

The public CC BY 4.0 [Tooth Directions edition](reversible-teeth.md#choose-your-own-mix) includes the 27,851 candidates, the single- and sixteen-tooth ranges and the direct off-grid measurements. Repeated the optimization from the public tables, checked 979,424 readings, recovered all 25 choices and checked every transfer estimate on two screen sizes. This brings the supplemental index to 53 datasets and 18 sets of adapters. All 4,035 files verified on the Spark.

## 2026-12-30 · Test the independent attention computation

Both [input passes](single-chains.md#reproduce-the-inputs) gave identical token receipts for 40,912 distinct descriptions counted separately by split. Only 358 codes occurred in both. The shared instruction reduces the training prefill from 5,005,208 to 331,354 positions before numerical checks. All 39 checks passed, including comparisons of synthetic input and parameter gradients against full attention. No model scores have been measured for the new method.

## 2026-12-30 · A starting score for isolated chains

Connected all 996 training drawings to the saved rewards and checked [four controls](single-chains.md#how-strong-is-the-starting-rule). Using the fixed guide alone met the eight-sector target 660 times, compared with 648 using the decoded differences without the nonlinear transformation. The two training branches each call for 3,024 optimizer steps over three seeds. On the Spark 47 tests passed, including complete synthetic schedules with independent objective checks. One test awaits the fit record.

## 2026-12-30 · Full numerical comparison for Single Chains

[Single Chains](single-chains.md#check-every-test-prompt-two-ways) will score each of the 4,109 distinct descriptions two ways using the same weights. Recompute every position in every prompt for the unshared control. Track both physical choices and raw logits, including changes to selected attack directions, and require exact repeats within each method. Spark CPU checks passed 66 tests. The training receipt test awaits the optimizer. No evaluation response was used.

## 2026-12-30 · How sensitive is a chain comparison to one history?

The three search seeds contribute 103, 162 and 175 drawings. Keep both branches together when resampling a history. The [comparison](single-chains.md#count-a-drawing-once) crosses all 27 draws of histories with all 27 draws of model seeds. It also reports omissions, shifted loads, ties and unresolved responses. Tests on fabricated grades include a change of winner after rotation. The Spark passed 82 checks with three awaiting measurements. No held-out grades were opened.

## 2026-12-30 · One reader for the two recovery tests

The [Gear Recovery reader](gear-recovery.md) keeps the 96 earlier service cycles, the deliberate preparation and the fresh edits separate. The Spark rebuilt all 93 drawings and recovered 204 original measured states on the four controls. Each edited gear has 12,828 carbon–carbon and 3,584 carbon–hydrogen bonds. An initial export check had used the total bond count for the first field. The reader suite passed 116 checks and skipped five pending forces or the optional integration fixture. The combined release still needs both complete studies.

## 2026-12-30 · Carry each release into the next push

The [sequence experiment](load-sequences.md) will use the original missed return, the extra preparation and the shared GPT-OSS choice of edit 63. Track departures from the previous zero and from the first one. Keep all 48 cycles in the score, even if a failure stops a path early. The prepared and edited comparison panels are still under way. Their grades did not inform this plan.

## 2026-12-30 · The cue changes designs but leaves every top load at seven

Both passes on the Spark agreed on 15,866,880 [Load Feedback](load-feedback.md#which-choices-changed-before-scoring) outputs. In the matched self-play runs the proposed trial changed in 1,057 of 2,880 comparisons. The tester named the same load in all four crossings. There were 46 passing tests and one awaiting scores. Freeze Best Reply decisions on the same requests before using the trial data.

## 2026-12-30 · Check local recovery and accumulated drift separately

[Load Sequences](load-sequences.md#keep-two-references) uses the six previously fixed entries. The Spark rebuilt the five distinct geometries and replayed the known missed return as a test. The same coordinates begin the prepared path and follow the first descending push of the untreated original. Both cases retain their own initial reference. The suite passed 50 tests, with two awaiting the long paths or an optional integration setup.

## 2026-12-30 · One extra cycle recovered the missed return

The 96% free design passed [all 24 independent service cases](prepared-gears.md#what-changed-after-preparation) after accepting the original shift as its starting position. The repeated 96% cut and the 92% free gear each passed 18. The solid reference passed 24. All 96 prepared attempts repeated exactly. The reader replayed 204 earlier states and 204 prepared states and the Spark suite passed 50 checks with two skips. The primary gear saves 4.11% of the moving mass versus the solid body with the same trimmed teeth. Preparation was retrospective and leaves only 0.232 millidegrees of margin on the hardest case.

## 2026-12-30 · Track the two starts of the same push

[Compare the measured releases](../examples/assembly/settling.png) or [switch the reference](../examples/assembly/settling.html). The original gear left 952 sites more than 0.01 Å away, including 553 carbons. Sectors 3 and 4 account for 98.00% of the squared shift. Both releases preserve it. The Spark built the same page twice and passed 21 checks with one awaiting the repair sweep. Checked all eight control combinations at two widths and in both themes. A second reconstruction from the archived tables awaits the combined edition.

## 2026-12-30 · Can a repair start in the settled shape?

All 88 new drawings preserve the original 952 displaced sites. The [local comparison](rim-patch.md) uses 406 pair distances within the 29 atoms that moved most. Test an initial shape prediction against both constant guesses. This check uses the original failure and the new drawings. The screen was running and one separate sequence appeared short. We had not looked at the repaired coordinates or the score table.

## 2026-12-30 · Record the patch before scoring its movement

Two runs on the Spark mapped all 952 sites on every edited drawing. The 406 distances within the most displaced set changed by 0.071159 Å RMS in the parent. Published [the assignments](rim-patch.md#reproduce-the-site-map) and verified the scorer on missing, ambiguous and conflicting observations. The suite passed 34 checks with two awaiting results.

## 2026-12-30 · Use the curve of a single thermal trace

While the final refined trial repeats, [specify a second observer](torque-reading.md) that fits the sine and offset cosine terms of an ideal spring to one relative angle history. Use the same 4 ps period for all gears. Compare the final sign decisions on each paired start and keep the original late displacement as the initial test. The two ideal period bounds come from earlier static measurements.

## 2026-12-30 · Measure one angle history at a time

The new [observer and scorer](torque-reading.md#run-one-observer) accept only 151 relative angle measurements and their times. A stored copy of each rule must match its stateless evaluation through the portable reader. Checked the fits against independent least squares and exact synthetic spring responses. The Spark passed 92 tests. Four checks await complete samples or export.

## 2026-12-30 · Keep both control identities in the launch report

While assembling the reader I found two fields named `reference` that would collide in the direct report. The [correction](indexed-motion.md#which-version-produced-the-launch-records) keeps both values and both software digests. Tested it in a separate Spark directory with 1,536 earlier launches in place of the six proposals. The suite passed 35 checks. One awaits the new direct results. The running driver, original control panel and published predictions were left intact.

## 2026-12-30 · Recover each motion estimate and matched launch

The [Tooth Launches reader](tooth-launches.md) regenerated the choice of 6,656 patterns, their promotions and the six submitted gears. It recovered all 2,560 older direct evaluations from Parquet and confirmed 111 of 128 for the repeated reference. The first export check caught an undersized step column for runs beyond 32,767 steps. An isolated Spark test passed 40 checks. Two await the new launch results or full archive. Neither direct code nor scores changed.

## 2026-12-30 · The rim can keep moving against the push

After 1,764,000 total integration steps on the Spark, the [late observation](warm-rim.md#could-the-rim-tell-which-way-it-was-pushed) separated both signs on 2 of 24 starts. Drift exceeded or equaled half the response in 22. The endpoint checks and repeats agreed. There were 41 energy warnings in 48 primary loaded trials. Keep every case. The Spark suite passed 78 tests with one awaiting release.

## 2026-12-30 · Identical totals on different preparations

The [4 ps fit](torque-reading.md#did-fitting-the-curve-help) gained two of the 24 heated pairs and lost both previous successes. A secondary rule using 4.52 ps separated six pairs. Retain that result as an exploratory comparison. The seven observers matched the stateless reader on the Spark. Its suite passed 95 tests, with one awaiting the archive.

## 2026-12-30 · Keep the thermal start fixed on each gear

The first energy check changed both preparation and drive step. To separate them, [reuse the same saved positions and velocities](same-temperature.md) for the three first-seed tests. Add 0.125 and 0.0625 fs drives with independent repeats. Use the same seven observers and retain both energy and motion differences.

## 2026-12-30 · Recover both observers from the archive

The Spark compared 19,026 sampled records, 126 dynamic endpoints and 60 static states in [Rim Signals](rim-signals.md). Reading the Parquet data produced exactly the original predictions of all seven observers. The 47 files total 117,317,852 bytes. All 96 focused tests passed. Publication still requires an independent read from the public branch.

## 2026-12-30 · Recover the same atoms, velocities and internal forces

The [restart check](same-temperature.md#reproduce-the-drive-comparison) recovered the exact generalized and Cartesian starting states on all three heated gears. It agreed on the initial energy, projected moment and velocities as well. The Spark passed 100 tests, including a stopped synthetic branch and the earlier step comparison in place of a new measurement. One test awaits both passes of the shorter drives.

## 2026-12-30 · A stronger training opponent changes about one edit in ten

The [twelve new policies](best-reply.md#which-proposals-changed) chose 95 distinct gear patterns over the 960 requests. Best reply changed 580 of 5,760 proposals relative to self-play, pooling both prompts. Store all choices before grading. The two traversals agreed exactly on the Spark. There were 40 passing tests and three waiting for grades.

## 2026-12-30 · Try a hidden torque on the public measurements

The [Rim Signals branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/rim-signals) and the [offline exercise](../examples/benchmark/README.md#guess-a-torque-direction) are public. Both archived states and anonymous downloads reproduced all observer scores on the Spark. The public guide now lists 789 splits, with 1,726 transfer checks. All 96 directory tests and 98 exercise checks passed. Tested all 48 directions, all 24 reveals and the review controls at phone and wider sizes. The three source paths generated the same 138,924 bytes.

## 2026-12-30 · The extra load information hurt the final drawing on average

The [Load Feedback comparison](load-feedback.md#did-the-load-cue-improve-the-installed-gear) found a cost increase of 4.829 (pN nm)² on 960 requests, averaged over three seeds. Each seed and each direction omission retained the sign. For the fixed trial the tester hit 582 times, versus 734 by reusing the original hardest load. The Spark replayed all 4,439,408,640 angle and load readings and passed 47 checks.

## 2026-12-30 · Gains against a learned opponent changed sign with displacement

The [best-reply designer](best-reply.md#did-a-stronger-opponent-help-on-new-installations) gained 0.463 (pN nm)² over the learned opponent and lost 0.878 to uniform training. The advantage over self-play reversed at the full radius. Adopting every Best Reply proposal would have made the final gear worse. The Spark checked both full traversals and the smaller record. The suite passed 42 tests and skipped one pending tester distributions.

## 2026-12-30 · The solid control already has trimmed teeth

The mass comparison in [Prepared Gears](prepared-gears.md) uses the solid Shims body with profile 963. Both followers have the same teeth. The [original plans](../reports/five-loads-plan.json) give 136,335.168 Da for that pair and 141,525.280 Da with untouched teeth. Clarified the 4.11% saving, the log entry and the wording of the [archived card](rim-limits.md). Kept the published bytes and all measurements unchanged.

## 2026-12-30 · A drawing must bend, return and move under load

Freeze [the next comparison](service-motion.md) on all ten interior shapes and both controls before launching. Use the original static results at 1,070 pN nm and a separate viscous brake at that nominal setting. Each drawing gets all 128 starting conditions at two integration steps. The primary pair is the lightest irregular and the lightest repeated drawing passing the eight static cases.

## 2026-12-30 · The advantage of a question-specific distribution reversed

With the same frozen designers, the [learned distribution](load-incentives.md#did-the-testers-advantage-carry-over) lost to the best constant on all twelve comparisons. The constant uses the new answers. Reassigning the displacement at a fixed register and load band also helped the average. The Spark checked the 310,117,717 byte data export and replayed all training and evaluation diagnostics. All 30 tests passed. Public model release still awaits the live replay.

## 2026-12-30 · Same outer teeth at every mass

Rebuilt all twelve [service drawings](service-motion.md#reproduce-the-drive-check) on the Spark. All 4,768 atoms beyond 32 Å match, with at least 15.55 Å clearance for the editable interior. Recovered all earlier static scores and verified all 16 indexing positions. The drive checks passed 35 tests, with one waiting for the archive.

## 2026-12-30 · Can a table replace the learned tester?

The [first comparison](load-incentives.md#can-we-choose-the-probabilities-from-training-alone) gave the best constant access to answers. Next fit one constant and one response per incumbent load on the original training set alone. Hold the learned designer fixed on each seed. This is a retrospective test on the same installations.

## 2026-12-30 · Two entries suffice on these training installations

Only loads 6 and 7 were hardest on any incumbent in the original 1,024 games. Save the [two learned rows](load-incentives.md#reproduce-the-training-only-testers), with a shared fallback for the other six, before running either control on the new requests. Checked all six designer snapshots twice. The Spark passed 34 tests, with one waiting for the outcome.

## 2026-12-30 · A two-row table beat the learned tester on average

On the matched prompt with an incumbent cue, the [training-only table](load-incentives.md#which-tester-transferred) lowered the tester objective by 2.526 (pN nm)². It won fewer requests on all three seeds. All four direction omissions favored the table, though one direction by itself favored the learned tester. This leaves the actual installed gear untouched. All 35 checks passed.

## 2026-12-30 · New patterns, one tooth and one trial

Specify [Launch Repair](launch-repair.md) before generating the training set. Compare a supervised designer and two reinforcement learning branches on 128 fresh drafts. Reject overlaps between whole one-edit neighborhoods, including rotations. The principal result uses estimated launches and a training-only baseline. Keep the finer estimates and two direct checks separate.

## 2026-12-30 · Reject neighbors before training

The Spark reproduced the [Launch Repair split](launch-repair.md#which-drawings-were-accepted), rejecting 18 of 658 draws on cyclic distance. Each original digit at each tooth occurs 107–157 times in training. Verify the first new test drawing and repeated zero separately with direct contacts after choices. Passed 19 tests with one pending the training records.

## 2026-12-30 · Seven repairs to compare at all loads

Screened 88 equal-mass edits twice. Of 70 resolved runs, 49 recovered and 21 missed the return. Kept 18 unresolved cases in the denominator. Option 63, chosen by all three trained methods, stopped during the push. Kept it alongside the base and two controls and froze three additional candidates selected using the measurements. See [Return Exchange](return-exchange.md).

## 2026-12-30 · Two unloaded shapes explain many missed returns

The [rim patch](rim-patch.md) of 29 sites predicted the first return outcome on 66 of 88 edits. Every resolved miss switched from A to B. Four repairs stayed near A and passed. Retained every stopped and unresolved trial. This comparison is specific to a single starting gear and one load direction.

## 2026-12-30 · Training and replay for launch repairs

Added exact two-player updates over all 384 legal edit and tester pairs per question. A shuffled two-batch test caught a missing anchor permutation in the independent replay. Corrected it before fitting the actual adapters. The toy game now reproduces every epoch through both branches. See [Launch Repair](launch-repair.md).

## 2026-12-30 · Keep the original local shape

Fixed a separate exploratory test of edits 16, 19, 20 and 87. The [four exceptions](steady-patch.md) passed the known cycle and looked like A both before the push and after release. Use 92 new cases and four checks. No change to the original shortlist. Pilot reproduced both reference shapes and all four geometries.

## 2026-12-30 · A compact static pass

[Balanced Rim](balanced-rim.md) completed both traversals and independent checks for 68 drawings. Four passed. Only CD passed within both the 82.5% mass cap and 0.05 Å shaft limit. It weighs 112,412.754 Da as a pair, with a 39.91450 millidegree peak. Six trials remained unresolved.

## 2026-12-30 · A static pass can still miss most starts

The [joint grade](compact-drive.md) pairs the same CAD drawings at each spacing with the completed compliance tests. CD, the sole bending pass of these three, passed 21 of 64 starts at its better spacing. None qualified for guaranteed output.

## 2026-12-30 · Compare 53 measured shapes

[Which gear fits?](machine-catalog.md) now covers 92 mountings, 140 operating points and 17,920 starts including repeats at the smaller timestep. Two shared controls agreed exactly. The browser and Python rankings agreed for 320 sets of constraints. Verified every rendered atom and both angle and face views. The lightest static pass misses most of the drive tests.

## 2026-12-30 · Balanced Gears release checks

Built [Balanced Gears](balanced-gears.md) with 1,842 saved states and 17,155,476 atom records. The package keeps incomplete paths and all 768 compact launches. The Spark rebuilt all five sets of static grades, including 28 matched interiors. The local copy passed the same 256 file digests.

## 2026-12-30 · Check repairs at shorter steps

The [launch repair comparison](launch-repair.md) now has a second test. Count a start only if it passes with both 5 and 1.25 fs steps. Rebuild the moments of inertia from the atoms. Keep all failed edits and report any gains that disappear. The original primary measure stays fixed.

## 2026-12-30 · Direct contact test for one edit

The [two direct cases](launch-repair.md#does-the-change-hold-up-with-direct-contact-forces) come from the original rules. Count starts at both steps, list every gain and loss and compare torque on common successes. A replay of the earlier uniform gear recovered 111 of 128 paired starts. The new edits remain unmeasured until the players commit.

## 2026-12-30 · Download and replay Balanced Gears

[Balanced Gears](balanced-gears.md#which-files-do-i-need) is public on AtomPile. An anonymous download of nine tables took 1,915,445 bytes. All 22 splits reproduced 1,842 states, 17,155,476 atom records and the earlier compact drive comparison. Checked 1,775 transfer requests across 811 splits in both browser layouts. The follow-up index now covers 55 datasets and 18 model packages. Reverified the 4,338 indexed files on the Spark.

## 2026-12-30 · Reuse the same rating on another gear

[The reader](single-chains.md#choose-two-chains-on-a-cpu) keeps site identities and repeated markers separate. It loaded all 440 inventories without importing Torch. The Spark checked the first completed guided adapter through PEFT on all four projections. The 4,109 distinct test descriptions reproduced the original token receipt. Final comparisons still require all 24 adapters and the blind proposals.

## 2026-12-30 · Practice one repair without a GPU

[Start Repairs](start-repairs.md) separates the questions from their grades. Supply a cut, a whole revised drawing or an action number. The CPU reader returns the same-start gains and losses and can reconstruct the full 48 by 8 game. A synthetic Spark check recovered 32,144 trial rows, 96,768 logits and all individual scores. Real measurements are in progress.

## 2026-12-30 · Guided transfer policies trained

The [independent chain players](single-chains.md#what-did-the-players-learn-in-training) completed all six runs on the Spark. Guided self-play passed 768, 760 and 757 of the 996 training drawings against 660 for the fixed rule. The uniform opponent was close. One raw base sector vote changed in a numerical check. The 440 test drawings still require both scoring paths and sealed proposals.

## 2026-12-30 · Try one edit from the observed starts

The [launch policy reader](launch-repair.md#choose-one-tooth-with-a-trained-player) reads the original 128 flags and computes a single legal replacement. It can replay a decision from two tables or use the GPT-OSS checkpoint on a new draft. A synthetic run on the Spark verified all 512 training games and the 17 query markers with both tokenizers. The new adapter files still require the actual training, tests and export checks.

## 2026-12-30 · Can the tooth pattern travel?

Fixed a [six-drawing crossover](crossed-gears.md) for 1,070 pN nm. The patterns are the same cut repeated sixteen times and the predicted winner of the 925 pN nm search. Compare them separately on two service interiors. Keep the original search interior as a control. Geometry and fixture checks on the Spark recovered the old designs and found identical exteriors of 4,832 atoms across interiors within each pattern. New tooth cuts change which sites carry loads. No static grades transfer to the new drawings. The selection used earlier predictions and parent static grades, ahead of the launch results on the parents or 925 pN nm nominees.

## 2026-12-30 · Six crossed drawings reconstructed

The repeated Spark build produced identical fixture records for each word across the three interiors. The initial test counted four fields and omitted the distributed calibration field. After checking the names of all five fields, 35 tests passed. Only the four opposite pairs enter the signed trials. At the 1,000 pN nm calibration point the spring estimate extrapolates on all sixteen directions of the original search gear and neither new interior.

## 2026-12-30 · Separate compliance from driving

Added [signed load and motion drivers](crossed-gears.md#repeat-the-two-experiments) for the locked drawings. Reuse each measured fixture within its tooth program. Evaluate the torque and speed drives separately and require gains on both of the new interiors. The Spark passed 41 checks. Two archive tests await the measurements.

## 2026-12-30 · Score torque floors under absolute mass limits

Published the [joint scorer](crossed-gears.md#what-can-win-a-mass-budget) during the first integrations. The Spark recovered 111 passing starts on the old repeated gear. The tests also exercised a single lost start, a missing static pass, ties, empty budgets and a strict torque minimum taken across both step sizes. The focused suite passed 21 tests, with three more awaiting the new data.

## 2026-12-30 · Join gear service tests at the drawing level

Prepared the [Gear Service reader and builder](gear-service.md) while the new tests run. Recovered all 19 original and crossed rotor geometries, 193,262 atoms. The Spark verified all 96 earlier service loads and replayed the repeated tooth at 111 of 128 starts through Parquet. The I/O test uses a second existing uniform gear as a stand-in so no pending trial enters it. After correcting the test selection, 42 checks passed. Four wait for results or the release. The eventual tables keep 925 and 1,070 pN nm apart.

## 2026-12-30 · Grow uneven openings past the 90% target

The two repeated [Edge Trimming tests](edge-trimming.md#did-growing-the-openings-work) produced three passes among eight trims. At 1,000 pN nm the lightest passing pair was 122,612.813 Da. The mean-stiffness path passed four signed trials at 90% and missed all four positive releases. The matched 92% free gear passed all eight with less mass than the regular gear, which passed none. The matched 94% regular gear did better. All 43 checks passed on the Spark. These are separate static calculations.

## 2026-12-30 · Trimmed Gears release candidate

The Spark recovered the two complete boundary walks, all their offered moves and the original measurements. Two loads of the release candidate agreed on 231 states and 2,364,159 atom rows. The 49 files total 110,794,140 bytes. All 76 focused checks passed. Keep the spring trajectories and the subsequent static force checks together when splitting. The candidate has not yet been checked from an anonymous download.

## 2026-12-30 · Can the 90% trim take 1,070 pN nm?

Pick the window after the Edge Trimming results at 1,000, before any new load measurements. Protect the earlier winner as the primary test. Track all ten neighboring steps per path, seven shared, under the original independent signed protocol. Keep the mean-path miss as a mandatory drive alongside the primary and any additional lightest static winner. Distinguish the 90% cap from the actual regular gear mass and 122,000 Da. On the Spark all 13 shapes shared the same 4,768 outer atoms. All 83 available focused checks passed, with one waiting on Service Motion.

## 2026-12-30 · The predicted mass boundary

Recreated the thirteen follower geometries, moments, exterior and opposed loads on the Spark. Step 33 predicts a maximum response of 39.994 millidegrees. Step 34 is the first trim lighter than the 90% regular drawing but predicts 40.502. Record these forecasts before the independent flexible test.

## 2026-12-30 · Static trim sweep

Publish the load driver and negative checks before either traversal. Require the same state identities, grades and release audits after reversing the measurement order. All 23 applicable tests passed on the Spark. The last check awaits the actual archive.

## 2026-12-30 · Repeated Loads reader

Use independent reset controls and two 24-step trajectories per role. Retain the unattempted steps after a stop and keep the four separately selected patch checks outside the model results. The Spark rebuilt all 10 drawings (102,437 atoms), then checked three earlier endpoint arrays for each of the two main starting conditions. A test missed the shared load_tables dependency in the expected count. The corrected inventory covers all 38 distinct modules. The focused suite passed 140 checks with seven skipped for measurements, packaging or fixture availability. The reader still needs the full result audit.

## 2026-12-30 · Public Trimmed Gears

The public WIP branch at df85514c66a8fe268c6c3b8d20ca84cec1e3c51c reproduced both searches, the three passing trims, 231 saved states and 2,364,159 atom rows. The Spark anonymously checked the examples and fetched all eight splits (110,413,108 bytes including the manifest). The release catalog now lists 56 supplemental datasets and 18 model packages with all 4,387 files and 17,573,008,095 bytes verified. All earlier entries stayed fixed. The release and table checks passed 96 tests. Both browser layouts reproduced 1,792 transfer requests across 819 splits.

## 2026-12-30 · Commit the trim launch order

Require a fresh replay of the higher-load results and exact agreement on the drive list. Swap the order of the integration groups on the repeat. Use the same 1,070 pN nm setting and the same 16 starting positions as Service Motion. Seventeen checks passed on the Spark. Two archive checks wait for measurements.

## 2026-12-30 · Compare the same drawings under both tests

Keep the primary and all measured trims, even when their static test fails. Score speed, torque and both independently. Record which starts change against the two 963 controls. A synthetic check independently lost one speed start and gained one torque start. The Spark passed 33 checks with four waiting for physical reports.

## 2026-12-30 · Two mass-neutral transfer tests

The Spark counted 389 candidate swaps on step 34 and 357 on step 39. Exclude 129 per parent that appeared as possible trades during training. No training body has either pair mass. Compare guided self-play, a uniform opponent, the fixed prior and a net estimate with a separate spring sweep. Freeze the criteria before seeing new outcomes on either trial.

## 2026-12-30 · Fixed mass on new wheels

Locked the reconstruction and exclusion rules before measuring these exchanges. The Spark passed 25 focused tests with one check waiting for the two completed inventories. Each proposed swap has to rebuild a connected, balanced wheel at the original atom count. The spring calculation ranks proposals and leaves actual return compliance to the signed loads.

## 2026-12-30 · One marker at a time

Before grading, froze 772,492 logits and all choices. Every physical choice survives changing the presentation order. With the shared prefix versus full independent input, guided league designers change 819 of 1,320 choices. Both paths repeat exactly. The Spark passed 83 tests with two outcome checks deferred.

## 2026-12-30 · Irregular teeth on the original mounting

The designated challenger passed 118 of 128 starts versus 111 with identical teeth, improving reverse starts from rest under torque from 5 to 11 of 16. The average delivered torque on the shared passes fell by 0.38%. Same body, mass and nominal brake. Both direct passes agree on all 1,536 new launches across six designs. The Spark passed 36 focused checks. This is a population search result on rigid bodies.

## 2026-12-30 · Transfer to new chain pairs

The original Open Exchange self-play designer lost 0.04860 in average weakest-direction score against supervision, with losses for every seed. Self-play reached all eight targets on 5% of decisions, versus 16.06% supervised and 73.41% for the net estimate. Measurements for all 114,207 trades repeated exactly, with no unresolved cases. The Spark passed 124 tests and deferred two archive checks.

## 2026-12-30 · Direct launches for reuse

Prepared the portable Tooth Launches tables for all 16 followers and their driver. The Spark rebuilt 154,246 atom positions, 980,992 estimated starts, 4,096 direct simulations and 2,048 paired grades. All 42 archive and simulation checks passed. The 26 files passed a second manifest check after transfer.

## 2026-12-30 · Two small gears

After excluding training pairs and failed balance checks, the 122,294.479 Da design has 167 legal transfers. The 121,972.113 Da design has 80. All four stiffnesses resolved for each candidate in both traversals. Three edits on the first wheel and none on the second have a nonnegative forecast margin. The learned policies get only their usual 84 chain descriptions.

## 2026-12-30 · Averaging both lists

The original self-play model met the threshold on 49 of 1,320 decisions after combining its scores over two presentations, down from 63 expected with one randomly chosen ordering. The mean weakest-sector score fell by 0.00482. Each control showed a drop too. All 35 focused checks passed on the Spark.

## 2026-12-30 · Reserve the transfer prompts

Encoded 84 distinct chains as independent contexts of 136 tokens. The 11,424 input token IDs matched the expected digest in a separate process. The Spark passed 28 focused tests with the live nomination check deferred. Each learned method receives no information from the full spring solves.

## 2026-12-30 · A strong physical prior survives the split

Single Chains guided self-play passed 38 of 1,320 test decisions with a shared prompt and 26 with full contexts. The physical prior alone passed 318 of 440 drawings. All 729 resamplings favored the prior on weakest-sector reward. The independent calculation and ledger matched and 85 checks passed on the Spark.

## 2026-12-30 · Lock the physical transfer test

Reconstructed four example children from the two compact inventories and checked the mounting against the parent experiment. The same solver and load magnitudes apply. Overlaps count once per drawing, and the report keeps every method. The Spark passed 34 checks with three more awaiting nominations and measurements.

## 2026-12-30 · Tooth Launches is public

The WIP tooth-launches branch at 0a6d8b170b8545b5c417c1723c1b365a91a8a7b3 is public under CC BY 4.0 with source credits. Reading the tables anonymously reproduced the paired gain of seven. The Spark checked all 4,413 supplementary files and passed 96 registry and reader tests. Both layouts exercised 827 splits and 1,808 transfer estimates. V1 is unchanged.

## 2026-12-30 · Probe the location shortcut

The first guided self-play player chose eight-carbon moves on 439 of 440 test drawings. Its median estimated fill gain fell from 26,397.5 ppm in training to 244 on evaluation. Locked a diagnostic that varies just the strength field at 157 observed positions before running the new prompts. This is an exploratory follow-up to the published grades.

## 2026-12-30 · Hold the other 135 tokens fixed

The tokenizer changed exactly one token within each set of eight prompts. Checked the variance calculation on additive, constant, pure interaction and decreasing examples. The synthetic archive test initially supplied an invalid zero reserve. Corrected the fixture to the minimum 1 GB and verified round-trip and tamper checks. The Spark passed 30 tests with two later checks deferred.

## 2026-12-30 · Independent inputs on each site

Repeated all 170,816 input tokens in a fresh process. Each site has eight levels with only one token changed. All 157 positions were in the evaluation split but only 27 entire codes occurred in it. The Spark passed 30 tests with two still waiting for scores.

## 2026-12-30 · How much freedom should GPT-OSS have?

The earlier guided models can override even a very strong physical preference. Fixed a new experiment with the same data and optimizer but a bounded correction during learning. Compare that with the earlier players and an inference-only limit. Pilot geometry checks on 48 seeds per family found 6 spiral, 5 vault and 7 fork drawings that cleared the existing build checks. The prospective test uses different seeds and no previous pair masses.

## 2026-12-30 · Freeze the three new generators

On the Spark, sixteen checks passed, including a pilot drawing reconstructed in both move orders and the removal of a candidate when its inverse was possible on another gear. The check that reads the final menus waits for their creation. No new loads have been measured.

## 2026-12-30 · Separate simulation from proposal

The new measurement job enumerates the complete menu in both runs regardless of how the policies vote. Reading the comparison requires a digest of the nomination report for the same gear inventory. On the Spark 29 checks passed. Two checks await the new inventory and loads.

## 2026-12-30 · A vaulted wheel stopped the first comparison

The temperature-free linear spring solver failed its existing pivot check during the parent estimate. No child scores or nominations were available. Revision two keeps all 192 candidates in order and records rejection of inadmissible parent solves before selection. It changes no load threshold or optimizer setting. Unresolved edits still count against the designer.

## 2026-12-30 · Before repeating the inventory

Ten tests passed, including forced numerical refusals in both solvers and propagation of any unknown error. Two checks depend on forthcoming outputs. The implementation also checks the original trial counts, 83,292 surviving swap occurrences and 17,835 planned rebuilds.

## 2026-12-30 · Replay the same training games with a bounded designer

Twenty-one checks passed on the Spark, with the published fit still to come. The CPU fixture walked all three schedules, differentiated the correction at zero, replayed each objective and refused altered traces. A separate read matched 36,803 frozen prompt states and all 541,980 training actions on 996 wheels to Single Chains. Require exact base logits before the first update.

## 2026-12-30 · All four repairs returned across the service range

Each passed 23 new cases and one repeated check. The 29-atom patch stayed within 3.46% of the original-to-displaced shape distance in all 204 observations. Edit 19 left 0.2085 millidegrees of twist margin. These four exploratory repairs were selected by screening and do not count as model successes. The Spark repeated the measurements and passed 21 checks. One related test waits on the separate model comparison.

## 2026-12-30 · Preserve unusually large vault estimates

The second attempt stopped at an input guard after completing 72 of 192 candidates. Nine unedited vaults had potential endpoints above the old limit. Freeze the range extension before any child loads, retain the old binning and report the impact separately. The selection and main comparison stay unchanged.

## 2026-12-30 · Large estimates stay in the sample

The new validator sends an estimate-free copy of each inventory to the solver and verifies unchanged swap locations. The model receives the original bins including 999 for saturation. On the Spark 15 checks passed with four pending reports, including agreement over the original range and a large-value regression test.

## 2026-12-30 · Hold the repaired shape through successive releases

Carry both the atom positions and a running reference through the same two paths as Load Sequences. Track the local patch as well as the full shape, energy, forces and twist. Match every first response to Steady Patch. The Spark verified the four inventories and passed thirteen tests, with two waiting on sequence reports.

## 2026-12-30 · Three decoders on the same questions

Prepare the original guided players and the bounded replacements on identical inputs. Keep raw scores for all 26 readouts. Apply the same bound to existing guided scores as a separate control. The CPU fixture verifies both sets of 12 adapter routes and a decision where the unrestricted correction overrules a strong prior. On the Spark 31 checks passed with five waiting for the corresponding outputs.

## 2026-12-30 · Restore the inventory writer

The third pass reached all 192 screenings, but my import cleanup removed a helper used by other modules at the report writing boundary. No inventory was saved. Restore that reference and test matching and conflicting copies on the Spark before repeating both passes. No sampling or measurement rule changed.

## 2026-12-30 · Freeze the transfer score

The primary difference uses one mean per wheel and keeps ties exact. The secondary results identify changes caused by applying the limit and those due to training with it. A test label was corrected to include the opponent name on both sides. The synthetic 96-wheel panel and related checks passed on the Spark, 34 passed and six waiting on new artifacts.

## 2026-12-30 · Feedback designer replay

On the Spark, the exported designers reproduced all 48,000 decisions and 15,866,880 logits in two independent checks. Ninety tests passed. One test awaits the two hosted repositories. This verifies the export and does not change the feedback experiment's score.

## 2026-12-30 · Compact wheel nominations

Both guided training methods picked 123 on step 34 and 60 on step 39. Two native passes agreed on all 84 contexts. Five methods proposed seven distinct drawings in total. The [frozen votes](trim-exchange.md#what-each-method-chose) precede the first atomistic tests of the seven proposals. Thirty-five tests passed and two await the measurements.

## 2026-12-30 · Fresh gear inventory

Two passes on the same 192 candidates produced identical menus. Of 185 eligible wheels, 32 from each of the spiral, vaulted and branching families enter the [test](bounded-chains.md#which-gears-reached-the-test). Six menus include unusually large estimates. The protocol keeps them and also asks for their separate scores. Thirty-five tests passed and five await later stages.

## 2026-12-30 · Familiar endpoints on new interiors

Verified all 2,508 distinct input strings in two passes. There are 424 matches to training and 52 matches to the earlier test. These counts concern individual chain descriptions. The [inventory](bounded-chains.md#how-much-of-each-prompt-is-new) still excludes every earlier whole exchange. Sixteen tests passed.

## 2026-12-30 · Where eight carbons go

The [gallery](../examples/assembly/README.md#can-a-repair-keep-the-original-shape) now includes every attempted swap. The first push is the same for all 88. Its verdict stays separate from the four later series. Eighteen tests passed on the Spark. Two JavaScript checks verified all 88 bond counts plus the controls and reported results for 15 representative selections at two widths and color schemes.

## 2026-12-30 · Why the exchange scores reversed

A [retrospective cross-check](site-preference.md#did-the-model-choose-the-wrong-cut-or-the-wrong-fill) of all three seeds attributes 804 of 916 lost passes to the fill scores when both substitution orders have equal weight. On training drawings those same scores account for 293 of the 305 additional passes. Replaying the two staged snapshots reproduced the complete report twice. Forty tests passed and one awaits the controlled GPU comparison.

## 2026-12-30 · Change only the gain

[The strength field explained more variation than location](site-preference.md#did-the-model-put-too-much-weight-on-position). At a fixed site the guided self-play players preferred 255 ppm to 8,191 ppm in 432 of 471 comparisons. They preferred 32,767 to zero in every comparison. The two repeats matched on all 118,064 readouts. Forty-one tests passed.

## 2026-12-30 · Load feedback on the Hub

Recovered a timed-out upload by confirming that the new branch still had its starting revision and committing smaller groups. Published `load-feedback` and `feedback-designers`. An anonymous Spark reader retrieved a single trial and then all the released tables. It reproduced the measurements and player results, and a separate check verified all twelve published adapters and 48,000 archived choices. The three training traces matched to a maximum mean discrepancy of 4.45 × 10⁻¹⁶ or less. The directory now covers 63 dataset editions with 303 tables and 840 splits. Both browser sizes checked 1,838 transfer selections. The five core datasets and seven core adapters retain their original data and weight revisions.

## 2026-12-30 · First AtomBench 1.0 candidate

Kept GPT-OSS-120B as the main model. Added a standard-library scorer and model interface for the seven public events, plus a standalone Python application. The original scoring implementation and question files stayed fixed. Two isolated builds agreed at 1,081,268 bytes. Checks reproduced 19,488 decisions from 29 archived players and four controls. The interface records timing and digests separately from grades. It sends only prompts to an adapter, and the operator supplies the model identity and cost.

An existing CPU environment lacked a required dependency. Installed the wheel in a fresh environment on the Spark from eleven hash-checked runtime wheels, with no training dependencies. The first attempt there found that the joint policy still required an extra download. Added both licensed selectors and their motion table to the wheel and checked all three commands, including both joint libraries, the CPU simulator, AtomPile discovery and rescoring from a separate directory. The protocol and replay suite passed 66 tests. The version in the package is the release target. A tag and release archives still need a fresh public checkout check.

## 2026-12-30 · Move carbon on six flexible gears

Finished both traversals of the 30 distinct nominations on the Spark. Seven passed both the four stiffness requirements and eight releases. Self-play found two in six attempts and Estimate one. The unmodified model, supervised designer and linear rule each found two. One loaded state failed the convergence checks and remains in the denominator. The parent of `0-0213` had failed to return. This self-play edit returned and improved stiffness by at least 2.41% in the two sectors. Only two of the eight edits that cleared the two-sector spring screen passed the flexible test. Static constraints and six familiar drawings limit what this comparison tells us. Sixty tests passed.

## 2026-12-30 · All 24 loads after one carbon exchange

The frozen self-play submission on the 96% rim missed the target. Supervision and both reinforcement treatments chose move 63, which passed 22 of 24. The calculation stopped on the original missed push at 1,265 pN nm and was unresolved at 1,070 pN nm in the same direction. The original model chose 6, Estimate 51 and Linear 55. All three passed 24 of 24 from a fresh zero. Three choices after seeing the screen also passed 24 of 24. The repeated Spark measurements cover seven motions of material on one parent. Recovery of a single part under quasistatic loads leaves endurance and motion open. Sixty-two checks passed.

## 2026-12-30 · Freeze the portable transfer prompts

The two transfer designs retain their original research protocols. Added a portable numbered menu and a separate standard-library implementation of the Interiors reward before retrieving any new designer votes or reading any child stiffness results. Checked every printed feature against the frozen encodings by reconstructing all 2,611 markers. The 96 prompts contain only the rounded descriptions and move numbers. Thirteen checks passed, with one waiting for the actual results. The transfer work is separate from the seven public practice events.

## 2026-12-30 · Exchange Loads archive

Rebuilt and audited all 612 states for six starting drawings and the 30 distinct edits. Each includes a relaxed reference, eight loaded states and eight releases. The Spark reproduced the selections and state hashes, including failures. The 62 files contain 6,139,567 atom records. A second check after transfer matched the full 249,551,087 bytes. Eighty-eight tests passed.

## 2026-12-30 · Load history changes the return score

Verified two traversals on the Spark of the 288 scheduled steps. One preparation cycle per path let the 96% irregular design pass 48/48. The untreated drawing passed 46 when compared to the last unloaded state and 23 when compared to both the last state and the initial reference. Its first descending push left a shift of 0.22262 Å that persisted throughout that sequence. The solid interior with trimmed teeth also passed 48/48. A solver stop or unresolved calculation ends a path. All remaining steps then count as misses. The focused suite passed 51 checks and skipped one optional engine replay.

## 2026-12-30 · Gear Recovery archive

Rebuilt 987 states with 10,739,424 atom records into 156 files (491,613,077 bytes). Two independent builds matched. The reader recovered the original state page digests and the site IDs for all 88 edits. The unchanged gear is a separate control. The combined suite passed 120 checks. The one integration check also passed on its own against the pinned force engine. The archive distinguishes original nominations from additional edits chosen after screening. The latter are retrospective.

## 2026-12-30 · Archive the load sequences

Built and checked 125 files on the Spark (359,195,566 bytes). Recovered 726 states and 7,896,598 atom records, all six path totals, the 96 independent measurements for the additional edits, and each missing step. Rechecked the transferred package digest. The suite passed 146 checks and the separate engine replay passed too. Clarified in the preceding entry that all 88 moves are real edits. The untreated control is outside the menu.

## 2026-12-30 · Change the teeth and keep the interior

The Spark repeated 48 signed static pushes at 1,070 pN nm. Both tooth patterns on Free 92 and Ring 94 passed all eight tests per drawing. Search 296 recovered in every case but always twisted too far, with a minimum of 96.30 mdeg against the upper limit of 40. Free 92 is 2,696.087 Da lighter than Ring 94 for each pattern. This test isolates static compliance. The motion jobs are still running. The suite passed 42 checks with one waiting for the separate motion archive.

## 2026-12-30 · Portable Launch scorer

Reimplemented the tooth menu, pass masks, fallback, accepted losses and tie handling in the standard library. Each of the 128 possible single-bit patterns reproduced the original prompt body. Synthetic outcomes also reproduced the reference counters and kept the 16 examples separate. The Spark passed 23 tests with one awaiting the full experiment. The experiment still uses its original evaluator.

## 2026-12-30 · Bound each change to the prior

The Spark trained three sets of four adapters on the original 996 drawings. Each audit reproduced 1,008 optimizer updates. Training passes with the learned tester were 669, 684 and 688. All three testers ranked sector index 1 highest on every training drawing. The protocol keeps the complete distributions during learning. The focused suite passed 23 tests. Held-out responses remain sealed pending the choices.

## 2026-12-30 · First run from a clean interpreter

Separated the [command guide](../GUIDE.md) and [results by question](../RESULTS.md) from the [quickstart](../README.md). Fixed the reader, ASE and RL wheel names for 1.0.0. Checked 609 local links in the entry pages. The Spark ran the standard-library examples with installed packages disabled. The placement duel gave 13 versus 9 passes at one attempt and 14 versus 15 at five attempts. The first portable AtomBench build recovered 19,488 decisions.

## 2026-12-30 · Download the recovery experiments

Published Exchange Loads, Gear Recovery and Repeated Loads as separate public branches. Verified all 5,052 files (19,260,274,472 bytes) across 61 additional datasets and 19 adapter packages. Reopened the three new branches without credentials, read the examples, downloaded selected slices and regraded the full tables and atom records on the Spark. All 96 release tests passed. The reader now lists 878 splits from 313 configurations in 66 editions. Checked 1,922 transfers at each of two screen widths.

## 2026-12-30 · Replaying bounded decisions

Added a CPU reader for the bounded chain proposals, a live GPT-OSS path and a package verifier for all three training seeds, two controls per seed and the paired testers. The release reader checks a move against the actual sites and legal pairs. The audit covers source digests, model weights and the full choice table. The focused Spark check passed 146 tests and skipped five awaiting experiment outputs. The GPU ballot is still in progress. The separate child response files remain sealed.

## 2026-12-30 · Choices on the new interiors

Both GPT-OSS paths repeated the full 471,504 readouts on the Spark. For the three runs with a learned opponent, switching the prefix calculation changed 90 of 288 proposals with unrestricted updates and 18 of 288 with the limit during training. Independent contexts remain primary. The decision report SHA-256 is `9c417da4c8bf57cd775dbf428d38244b51ccf01f710df80234769a696eee9cdb`. The CPU check verified this receipt and the focused tests passed 36 checks with the unopened response table skipped. This checkpoint precedes any reading of the outcomes for the 1,920 possible edits.

## 2026-12-30 · Limited learning on new geometries

After publishing the two ballots at `83f18f6856fc7fd7fc2fc859bfae0db95a032326`, opened both passes over 1,920 edits. The bounded self-play designer scored 0.26941 on independent contexts against the fixed prior’s 0.27180. Across 96 wheels it improved 14, tied 61 and lost 21. Thirty-six menus contained no pass. The main result kept all 96 and scored the single unresolved edit as −1. A check after reading the results found that one fork explained the positive average in that family. Corrected a label in the ballot notes. Counts of 48, 42 and 43 differences refer to the unbinned estimate. Each seed differed from the prior on 25 drawings. Both original comparisons were in the frozen choices and the scorer used the right prior. The Spark passed 150 checks and skipped one awaiting model packaging.

## 2026-12-30 · One exchange per wheel in AtomBench

The portable scorer now includes all 96 Interiors problems and 1,920 edits. It checks 5,952 decisions across both inference paths and the two physical grids. A fresh installation with no training packages reproduced 44 of 96 passes and a 0.27180 score for the engineering prior. The first self-play seed passed 43 of 96. The export and decision recorder read only the original input data. Two isolated Spark builds of the 1,719,953-byte Python program matched exactly. The 87 focused tests passed. Retained the original CAD license and included the notices at the root of the archive.

## 2026-12-30 · Inspect the drawings used in the experiments

The gallery opens locally and links the data, model, environment and AtomBench examples. Kept every atom and edge in the 21 downloadable reference poses. The 42 load panels account for all 336 signed comparisons, including 29 invalid ones. The Spark passed 23 focused checks with two pending the full motion records. In offline Chromium both renderers passed camera, navigation and width checks. The browser loaded all 17 pages and recovered every coordinate, bond and grade from the downloads or controls. Home restored the exact camera. Two screenshots of that view differed by 0.00005 channel levels on average, compared with over 19 levels after one arrow key. Fixed the replay protocol for two launches per measured gear pair before joining any motion scores.

## 2026-12-30 · Keep the alternatives beside the seven repairs

The five methods cast ten votes across two mass limits. Three of those votes repeat a physical drawing. Reconstructed all 247 legal moves and every nominated exchange directly from the frozen source IDs. The thirteen trims, seven children and one common driver account for 206,974 atoms. The reader preserves the full option table and assigns a measured child only to the seven chosen moves. The packager will attach the static grades and matched launches after the simulations finish. Reused the Gear Service launch reader and added a trailing-record check. The Spark passed 183 tests and skipped nine awaiting complete records.

## 2026-12-30 · How often could one tooth fix a start?

Repeated 3,229,696 launch estimates per pass in reverse traversal. For the 512 training drafts, 10,479 of 24,576 edits improve the pass count. With fallback, a random change would buy 1.278 more passes and a best change 5.709 on average. All 192 entries in the comparison table have observations. The 128 new drawings and 16 familiar examples supply only their starting masks. Alternative outcomes stay unmeasured until after the ballots are public.

## 2026-12-30 · Publish the exact AtomBench launch inputs

Regenerated all 128 prompts from the training archive and the observed starts of the new drafts, with no test actions or alternate measurements available. Of 16,384 initial starts, 13,472 passed the 20 fs screen. The 107,136 bytes of ordered JSON Lines have SHA-256 `9e971311db6f73af353668d46aad9e20264c197402efef89528109020ca292f9`. The test checks both content and order.

## 2026-12-30 · Run the tests from the public tree alone

From commit f6be76f, matched all 4,649 regular files against the Git blob IDs, rebuilt the native libraries and ran the suite in private temporary storage on the Spark. There were 4,674 passes, 186 skips, ten PettingZoo warnings about asymmetric roles and one failure. A 480-byte fixture had inherited the production 12 GB free space check. Simulated capacity just below and exactly at the cutoff in that one test. All five joint scan tests passed afterward. The scan implementation and storage requirement are unchanged.

## 2026-12-30 · Verify each input to the tooth policies

Encoded all 656 original requests on the Spark and independently regenerated the tokenizer record. Each has 357 tokens before padding. Checked the 17 causal query markers against the same legal token vocabulary, after the full set of starting observations. No alternative outcome enters a withheld prompt. Thirty-two tests passed. The remaining one needs fitted weights.

## 2026-12-30 · Return after every successive push

All four eight-carbon exchanges passed both 24-step paths in the repeated AIREBO experiment without preparation. The 29-site patch stayed within 0.53% of the distance between the two control shapes at every start and release. Edit 19 left 0.2085 millidegrees of twist margin. These were four screening discoveries. The trained choice remains at 15 of 48 steps and its untreated parent at 23. Fifteen tests passed on the Spark. The [ordered observations](repair-sequences.md#which-repairs-returned-on-every-step) include the first-step comparisons with the independent pushes.

## 2026-12-30 · Read the repairs one state at a time

The [Repair Cycles reader](repair-cycles.md) reconstructs the compact grades from the released records and checks all 29 patch positions against the full states. The exporter rebuilds the carbon changes and pair masses for all four followers. It also verifies the predecessor of each load and the signs and order of the measurements. On the Spark 156 checks passed. The new package receipt and a separate solver test were skipped.

## 2026-12-30 · Different directions in the transfer comparison

The [crossed launches](crossed-gears.md#did-the-launch-advantage-transfer) repeated all 520,128,000 integration steps on the Spark. The indexed pattern added one pass on Ring 94 and cost three on Free 92. The test required gains on both. Every pattern passed all 64 speed-controlled starts on every body. At positions 3, 14 and 15 each body gained the reverse start from rest and lost the corresponding forward start with the torque drive. One pass at 5 fs failed at 1.25 fs and received no credit. The suite passed 43 checks.

## 2026-12-30 · Check every rim excerpt against the follower

The Spark reconstructed 4,270,448 atom records in 392 saved states, including 388 distinct state hashes. It recovered all 192 passes using only the compact tables and checked every patch against the full coordinates. Two audits agreed. The focused tests passed 157 checks and skipped one that needs the original conditioned gear directory. Fixed the small examples in both sequence guides to use the default table directory. Ran the Repeated Loads command in a fresh directory and recovered 24 releases from one Parquet file.

## 2026-12-30 · The same 112 launches

Free 92 retains its 2.11% mass saving over Ring 94 and passes [the same 112 launches](service-motion.md#which-designs-started) at both steps. Both pass every prescribed-speed launch. Neither passes the 16 remaining torque starts from rest. Each miss exceeds the support limit. On the shared passes, Free 92 delivered 1.31 pN nm less mean torque using the lower reading for each launch. At 1.25 fs it drew 0.48 eV less supply per start. All twelve drawings repeated exactly across 3,072 integrations and 1,040,256,000 steps per traversal on the Spark. Thirty-six tests passed.

## 2026-12-30 · What an extra 417 Da buys at prescribed speed

[Free 92](crossed-gears.md#what-fits-and-what-turns) with 963 teeth costs 125,077.509 Da. Switching to uniform 451 adds 416.608 Da. At prescribed speed its lowest mean output torque rises from 1,015.41 to 1,016.60 pN nm and its 64 successes stay the same. The paired mass search found no drawing that cleared the full torque-drive panel. The Spark repeated the ranking, and 47 tests passed. A separate step check afterwards found the same speed winner at each resolution.

## 2026-12-30 · Replay the same loads from the public tables

Published [Repair Cycles](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-cycles) at `6248b947d941af58143bafd4fb469465a9259470`. From a clean directory on the Spark, the 731,316-byte table selection reproduced all 24 descending steps for edit 19. Six splits totaling 1,507,121 bytes reproduced the compact scores. The full check reopened nine splits without credentials and verified 388 distinct states across 392 observations. Aligned the staging check’s manifest location with the guide builder. The release tests passed 96 checks. The directory covers 887 splits and 1,942 verified transfers per layout.

## 2026-12-30 · Verify the service tables

Recovered all 2,560 pairs of integration steps, twelve parent drawings, six crossings, one shared driver and the 144 static tests. The 102 additional states contain 1,037,238 atom records. The two earlier 925 pN nm controls use the same drawings as the two Search 296 entries. The package keeps their launch counts separate. The Spark passed 88 checks and read back every table.

## 2026-12-30 · One cut passed all eight higher loads

The earlier winner lost one return at 1,070 pN nm. Both cut paths meet at [step 33](trim-service.md#which-cuts-passed-at-1070-pn-nm). It passed all eight loads and releases at 122,416.605 Da, saving 2.13% over Free 92. No candidate within the actual mass of Ring 90 passed. Both signs on sectors 2 and 6 failed for every drawing within that limit. The Spark repeated all 104 trials, and 88 focused tests passed. The two prespecified probes and the shared winner advance to the drive test.

## 2026-12-30 · Play the actual launch

Reproduced all 14 recorded quantities over each step of 36 rigid launches for the [offline gallery](../site/README.md#read-a-launch) on the Spark. The 18,468 displayed samples keep the timing, signed angles and work from the finer step. Thirty-four launches passed on both steps. A moving Ring 94 with uniform teeth missed the speed limit twice. Free 98 from rest missed only on the coarser step. The offline browser checks covered both renderers, every sampled launch and all 336 static grades. Reopened all 21 downloads and checked each atom and bond. All 25 focused tests passed.

## 2026-12-30 · A six-carbon exchange beat the mass target

At 122,294.479 Da, [exchange 42](trim-exchange.md#can-the-trained-designers-repair-either-trim) raised step 34 from five successful signs to eight. It saved 33.677 Da against Ring 90 at the same envelope. The fixed prior and the net estimate both proposed it. Both GPT-OSS training methods instead picked 123, with six passes. They lost one pass on step 39. None of the four tested step 39 changes repaired that drawing. The Spark repeated all 56 signed trials on seven selected shapes. A loaded state on move 163 did not resolve and counts as a failure. All 37 focused checks passed.

## 2026-12-30 · Rebuild the gear rankings from the public tables

Published [Gear Service](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-service) at `557523cfb1a96a213d648c7470a1579e486ae4e6`. The Spark reconstructed the motion scores from 11 splits and 2,056,220 bytes. The anonymous check of all 13 splits verified each of the 102 added static states and recovered the paired launch changes. Across the 63 supplementary datasets and 19 model editions the manifest covers 5,167 files and 19,507,746,889 bytes. All 96 release tests passed. In offline Chromium the table guide reproduced 1,969 transfer selections over 900 splits at both phone and desktop widths.

## 2026-12-30 · Replay the exchange adapters twice

Loaded the complete Open Exchange export on the Spark. The public-format weights reproduced all 795,140 scores for 11,440 predictions across two orders of 440 drawings. A fresh process repeated the comparison. The initial test suite found a fixture that assumed the archive was on the primary drive. Adapted the exchange and practice checks to use either user-supplied root. Duplicate or missing registered copies during an explicit multi-drive check are errors. All 155 tests passed with the optional releases. Without the secondary drive, 38 passed and three large-file checks skipped.

## 2026-12-30 · Test the drive after moving six carbons

Chose [the unchanged trim and all three nominated changes](exchange-drive.md) because the static study on cut 34 found a repair. The new question is whether move 42 clears every prescribed-speed start. The registration also requires the full steady torque comparison and paired results against Free 92 and Ring 90. Verified the original signed grades, frozen drawings, kernels and controls on the Spark. Before launching, 133 checks passed and three require future motion reports.

## 2026-12-30 · Clean checkout and optional data checks

A second isolated build from public commit 6f31e20 verified 4,652 Git blobs, compiled the native kernels, passed 4,678 tests, skipped 184 and emitted ten warnings about the different PettingZoo roles. With additional simulation, training and data fixtures, the Spark exercised the 116 affected modules at 94725d0. Of those 744 tests, 693 passed and 51 skipped. These counts overlap. Changed the original edit test to write its scratch tables in a test directory so a shared dataset can stay read-only. Both edit checks passed with the original measurements.

## 2026-12-30 · Where did the six carbons come from?

Reconstructed the [three trim probes and four equal-mass drawings](gallery-motion.md#the-trimmed-gears) on the Spark. Mapped all removed and restored sites to the correct parent and child coordinates. The public plan uses the original two launch conditions on all seven drawings, including failures. Passed 28 tests and deferred the assembled replay until both official motion reports are available.

## 2026-12-30 · The learned tester and the uniform tester

Fitted all twelve launch adapters on the Spark. The [training-only reward](launch-repair.md#what-the-players-learned-on-the-training-drawings) was 0.599 for self-play and 0.601 for the uniform opponent. The first CPU auditor verified all 1,536 designer steps, then could not write its own source digest because a local result dictionary hid the imported checker. Renamed that local variable and reran the independent CPU audit twice on the same saved scores and weights. No change to training, objectives or selection. All 33 tests passed. Alternatives for the 144 evaluation and example drafts remain unmeasured.

## 2026-12-30 · Play both sides of a trade

The [tables](exchange-tables.md) and [twelve adapters](open-exchange.md#try-an-exchange-player) are public. The Spark recovered all 114,207 legal trades from an anonymous download, then checked the public weights against the stored scores for 11,440 choices including the base model. Both presentation orders refer to the same 440 evaluation drawings. The [training guide](training.md) compares the players with the stronger engineering estimate. The download guide checks 1,983 selections across 907 splits.

## 2026-12-30 · Choose the launch repairs

Two independent passes through GPT-OSS-120B reproduced all 96,768 readouts on 128 new drafts and 16 separate examples. The three self-play designers agreed on 72 new drawings. Their ensemble and the training-only table chose the same alternative on 31. The [choices](launch-repair.md#how-often-did-the-designers-agree) and training digests fix the edits for the shorter time steps and direct-contact checks. The new repairs still need to be measured.

## 2026-12-30 · Separate tooth preference from feedback

After seeing the [committed edits](launch-repair.md#how-often-did-the-designers-agree), we set up [three input checks and three controls](launch-feedback.md). The alternatives are in simulation. No outcomes have been read. This secondary analysis leaves the initial comparison and scoring rule unchanged.

## 2026-12-30 · Check the intervention inputs

The best constant action on 512 training drafts matches the most frequent evaluation choice, index 31. Both controls will give the same number. The Spark tokenized each [altered report](launch-feedback.md#check-the-inputs) and checked the 16 familiar examples remained unchanged. The CPU comparison agrees with an exhaustive permutation test on a small fixture. An initial test applied the half-turn to the untouched examples as well. Restricting that assertion to the 128 intended rows restored the check. No altered model submissions have run yet.

## 2026-12-30 · Place a gear pair from the installed package

[Replay the first placement](training.md#try-the-placement-model) or propose one by hand. The Spark matched 19 scalar fields on all 11,700 settings against both AtomPile and Machines. The five-proposal design and 15,824 coordinates matched the existing workflow byte for byte. Code 302 passed 15/36. The best of five, 301, passed 16 and ranked fourth by utility. The 75-way comparison happens after selection. The best possible count on this brief was 18. A clean wheel ran the CPU replay, the manual choice and the comparison without Torch. Live inference remains a separate check.

## 2026-12-30 · Measure the gain from one tooth change

The Spark repeated all 884,736 estimates in reverse order. On 128 new drawings the [training table](launch-repair.md#did-self-play-beat-the-table) recovered 425 passing starts with one proposal apiece. Self-play recovered 952 over three seeds, an average of 2.479 per drawing against the table’s 3.320. The paired difference remained negative after omitting any one draft. Supervised GPT-OSS gained 2.135, the fixed tester mix 2.500 and the original model 1.391. Even winning changes frequently caused new failures.

## 2026-12-30 · Compare both shorter launch steps

On 128 new drawings the training table gained 424 starts under the [two-step rule](launch-repair.md#which-wins-survived-both-steps) and the self-play ensemble 291. The latter kept 52 of its 74 earlier wins. Fifteen reversed, seven tied and 18 others became wins. The Spark matched 91,136 runs in reverse. The two integration steps disagreed on 997 of 45,568 labels including the separate uniform example. The direct force comparison remains separate.

## 2026-12-30 · Remeasure the edit paths on a new angular grid

The Spark repeated 204,800 full-gear readings with no missed equilibrium. The [one-tooth path](tooth-path.md#did-the-two-edit-shortcut-transfer) rose 0.769849 pN nm above the worse endpoint. Two changes together reduced the peak increase to 0.005862. Across 101 load mixtures the old choices still minimized error within the measured panel. Independent cuts improved on the uniform recommendation at 60 mixtures and matched it on the others.

## 2026-12-30 · Put the launch repairs in AtomBench

The public [Launch track](atombench-transfer.md#try-one-repair-offline) reconstructs 6,144 alternatives from the simulation records and checks 1,536 submitted choices on 128 new drawings. The questions matched the earlier frozen file. Separate runs on the Spark made byte-identical 3,754,231-byte standalone programs. The wheel and the standard-library program both graded the training table and replayed the original studies. Keep improvements in passing starts separate from the Interiors reward.

## 2026-12-30 · Keep the AtomBench answer key separate

Package the same 896 cases that the offline judge serves, with a standalone question file and separate scoring records. Of those cases, 288 change the order of the options on an existing practice problem. Count the 608 distinct questions once when comparing models. The reader, packer and offline judge passed 122 tests on the Spark. One optional test needs a copy of Machine Practice.

## 2026-12-30 · Recover all 896 prompts

Rebuilt four ordered JSON Lines files from the questions alone. Each digest matches the offline AtomBench export. The AtomPile package uses 810,763 bytes for four Parquet splits and their metadata, manifest and credits. Model submissions and scores stay in the separate studies.

## 2026-12-30 · Replay every independent chain rating

Reloaded 24 GPT-OSS-120B adapters from the export and recovered all 22,880 predictions on 440 drawings twice on the Spark. The comparison includes 4,109 chain descriptions with and without sharing the common instruction prefix. Each method matched its own saved predictions. The guided self-play policy still performed worse than its engineering prior. The export, CPU scoring path, and training and evaluation checks passed 108 tests.

## 2026-12-30 · Check the three trims on the brake

The 1,070 pN nm trim at step 33 passed 112 of 128 launch conditions. It passed all starts under speed control. From rest with steady torque, each of the 16 positions passed in just one direction. The two earlier probes each lost one more start. All three drawings gave identical decisions at 5 and 1.25 fs, and all 768 records repeated on the Spark. The drive and selection checks passed 93 tests.

## 2026-12-30 · Give a model the questions alone

Published [AtomBench](https://huggingface.co/datasets/nicktitterton/atompile/tree/c2706ba5dae6e1b12c10f04c33237a12439435a9) on the AtomPile Hub. The Spark verified an anonymous download and recovered the four exact packets from the public Parquet tables. The download guide now covers 911 splits and 1,991 choices across 70 datasets. All earlier estimates matched. Ran 96 release and reader tests and checked the guide at both screen widths.

## 2026-12-30 · Keep a speed guarantee within 90% of the original mass

Across twelve controls and three trims, step 33 was the only drawing within 90% of the solid reference mass to pass all eight static signs and all 64 speed starts. Its measured torque floor was 1,015.43 pN nm. It saved 4.19% against the lightest qualifying regular drawing. Nobody qualified on steady torque. Kept the lower step measurements, paired energy comparison, losses and empty budgets. All 101 checks passed.

## 2026-12-30 · Test the starting angle

At step 33 the cold starts passed in one direction at each position. Fix a comparison of five ways to position the stationary follower before applying torque. Keep 1,280 attempts including controls, count preparation work, and separate methods that need advance knowledge of the drive direction. Include move 42 on the basis of its static result while its original drive trials are still in progress.

## 2026-12-30 · Trace each selected transfer

Rebuilt the drawings for 13 surface trims and seven selected exchanges. The release carries 340 atomic states with 3,441,752 atom records, 160 signed trials and 768 drive integrations on three trims. The two review passes recovered the same decision and ordering. All 192 tests passed with the package supplied. Keep the later exchange drive follow-up separate from these measured launches.

## 2026-12-30 · Record the altered proposals before scoring

Repeated three changes to the launch report with the same GPT-OSS-120B weights. The ensemble chose a different edit on 35 of 128 drafts with a neighbor’s report, 32 with shifted openings and 42 with an all-pass report. The training table stayed fixed on every drawing. Both runs matched on the Spark and all 51 checks passed. The original labels are already public. These are follow-up diagnostics.

## 2026-12-30 · Measure the effect of the real report

The ensemble gained 321 starts with accurate feedback, 281 with a neighboring report, 300 with shifted openings and 272 when every flag was set. Action 31 alone gained 249. The training table still led with 425. These are 20 fs comparisons on the same drafts, with fallback. Both calculations agreed. The new replay test initially passed a zero disk reserve, which the budget guard rejects. It now uses the minimum supported test reserve and checks that the recorded result stays unchanged. All 51 tests passed.

## 2026-12-30 · Measure the initial angular gap

All 64 scans reproduced and all 320 static angle searches resolved. The unloaded angle is within 0.15° of one driven equilibrium at each position. On step 33 the closer side predicts all 32 measured directional outcomes. Before inspecting the drive report for step 34, exchange 42, predict reverse only at positions 2, 5, 10, 11 and 13 and forward only elsewhere. Freeze the setup and scoring code and charge positive potential increases. The angle tests passed 13 checks with the new launch record still pending.

## 2026-12-30 · Release the 1.0.0 model and dataset snapshots

Tagged [AtomPile](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0), [AtomBench](https://huggingface.co/datasets/nicktitterton/atompile/tree/v1.0.0-atombench), the [placement model](https://huggingface.co/nicktitterton/nanollm/tree/v1.0.0) and ten smaller editions. Compared all 5,491 file identities to the original payloads and verified the public revisions, manifests, cards and licenses. A stalled anonymous request was retried with timeouts. Two preflight audits and the tagged audit agree.

Installed a wheel in a clean directory on the Spark. Restored nine editions from their exact commits without login, 1,211,818,853 bytes. Verified all seven adapter configurations, the four question files and 13 offline replays, including the design coordinates. A second clean installation after tagging verified just the prompts and placement model in 64,212,650 bytes. All 79 release and CLI checks passed. The [download guide](release-1.0.md) distinguishes the tagged snapshots, old v1 manifests and separate research branches. The GitHub downloads still require their own final build and checks.

## 2026-12-30 · Exchange Drive and the cold-start prediction

[Move 42](exchange-drive.md#did-the-six-carbon-repair-pass) passed 8/8 static checks and 64/64 prescribed-speed starts at 122,294.479 Da. Every 122,294.479 Da drawing passed the same 48/64 constant-torque starts. The tiny mean torque change on shared successes switched sign at the finer step. The two traversals of 1,024 integrations gave identical records on the Spark. The [angle prediction](start-angle.md#did-the-nearer-side-predict-the-outcome) matched all 32 cold torque decisions on this new core with the same contact surface. The intervention on the starting angle is running separately. All 136 focused tests passed.

## 2026-12-30 · Trace each trade to its carbon sites in the gallery

The [offline gallery](../site/README.md) now has 28 pairs. Added seven measured drawings, 56 static trials and 14 motion replays. The [new samples](gallery-motion.md#the-trimmed-gears) repeated on the Spark and matched the full records. Moves 42 and 163 fill the same six sites. The enlarged chains show which six were removed.

The browser recovered all atoms and bonds from all 28 downloads, checked 392 signed grades and matched all 50 launches in both graphics modes. We checked the new comparison down to 320 pixels wide. One packaging test first reported that the isolated copy lacked the existing trim study page. It passed with that page present. All 29 gallery and motion tests passed.

## 2026-12-30 · Release Chain Players for independent use

Published [Chain Players](https://huggingface.co/nicktitterton/nanollm/tree/chain-players) as a research edition. Verified the complete anonymous download, all 24 adapters and the score lookup. The [paired results](single-chains.md) preserve a strong negative finding. The fixed estimate reached the required stiffness increase on 318 of 440 test drawings. Guided self-play reached it on 38 of 1,320 attempts. All 96 release checks passed and the browser reproduced the same 911 table splits at both screen widths.

## 2026-12-31 · Compare start gains on the two direct checks

[The table proposal](launch-repair.md#which-repairs-held-up-under-direct-forces) passed 108 starts against 107 on the first test drawing. Each step considered alone gave a tie. The ensemble lost one before fallback. Neither edit improved the familiar example. The two-step interpolation gave nine false passes and three false rejections over the six drawings. The Spark repeated 1,280 new trials in reverse order and reused 256 from the uniform control. All 81 checks passed.

## 2026-12-31 · Compare the two repair objectives

The [results guide](../RESULTS.md#two-ways-to-improve-a-gear) now distinguishes the equal-mass cut, its static test and the two drives. It also follows the launch repairs from a single estimate through both finer steps to the two direct checks. Neither the count of net gains nor the static margin guarantees that an installation keeps working.

## 2026-12-31 · Recover Start Repairs without the model

Built the [game tables](start-repairs.md) for 512 training drafts, 128 new drafts and 16 familiar examples. The 32,144 trial rows each preserve a complete start mask. The separate follow-ups keep 712 rows at finer steps and 1,536 individual direct measurements. The public reader recovered the paired difference between self-play and the table, −0.841 starts after fallback. The audit verified 60,690 atom records. The Spark passed all 96 checks with the package supplied.

## 2026-12-31 · Release Trim Repairs for independent use

Published [Trim Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/trim-repairs) as a research edition. Restored the published tables and checked all 3,441,752 atom records on the Spark. The small download of selected decisions recovered all ten nominations. Replayed the [examples](trim-repairs.md) and confirmed 96 checks. The guide has 71 dataset editions, 323 table descriptions and 925 splits. Its 2,021 tested selections agreed with the download plans and the offline browser at both widths.

## 2026-12-31 · Give each gallery section a stable download

Linked the placement adapter, AtomPile and 896 question prompts to their 1.0.0 tags. Listed the grader separately because it includes the public answers. The gallery builder now pins repository tree links as well as file links. Repeated all coordinate checks, 392 static grades and 50 launches offline in the browser, tested both renderers and passed all 29 gallery checks.

## 2026-12-31 · Release Start Repairs for independent use

Published [Start Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/start-repairs) as a research edition. A fresh anonymous download on the Spark reproduced the scores from 32,144 trials, 60,690 atom records and 1,536 direct launches. The table guide now opens all 938 splits in 72 editions. Checked 2,047 selections at each of two widths, including all presets. The 512 training prompts, 128 tests and 16 worked examples have separate paths.

## 2026-12-31 · Learn the reference repair from scratch

The [new example](../examples/benchmark/learn_launch.py) uses only PyArrow and Python to learn 192 edit scores. On the Spark a fresh anonymous reader downloaded the 1,686,119-byte training table from Start Repairs with a 3 MB limit. In a separate directory with just the learner, that table and the ungraded questions, it reproduced all 128 answers byte for byte. The strict grader saw 88 improvements, 15 ties and 25 losses. Accepting only improvements gained 680 starts and lost 255. See [the worked example](atombench-transfer.md#learn-a-repair-rule-from-one-training-file) for the first move and its direct contact check. Ran 34 targeted tests.

## 2026-12-31 · Repeat each push from an identical heated state

[Stock’s 7.215 millidegree change](same-temperature.md#how-much-came-from-the-drive) splits into 3.282 from the drive and 3.933 from the preparation on the first seed. A further halving with preparation fixed shifted it back by 0.851. None of seven observers changed a sign on any of the three gears. Even at 0.0625 fs, four of six loaded branches triggered the energy warning. These are selected states. The Spark completed 18 new drives and repeated their 324,000 steps in reverse order per gear. Samples and endpoints agreed exactly. Recomputed endpoint forces and energies, rescored the published samples and passed 101 checks.

## 2026-12-31 · Repeat Reply Designers from the exported adapters

The Spark [replayed](../reports/reply-designers-replay.json) the [export](../reports/reply-designers-export.json) with GPT-OSS-120B. Two full runs with the exported weights reproduced 11,520 choices and 8,309,760 logits on 960 requests. Both prompts used their original controls, weights, encodings and prior. Rechecked the two training branches on 1,024 training requests. Passed 126 targeted tests. The 61 files total 331,218,739 bytes before the Hub manifest.

## 2026-12-31 · Set a motor command before testing the repaired gear

Use [Rise 42 against Step](torque-rise.md) on move 42 as the primary comparison. Also compare with a 21 ps wait at the same total impulse. Keep the unloaded starting position, 672 ps deadline, 535 pN nm motor limit, brake and 80 eV supply limit. Two unit commands in the existing governor reproduced all 134,401 forward and 537,601 reverse trajectory rows from the constant motor on the Spark. We tested variable commands on separate small fixtures and checked 110 tests. Two require the pending study results. The runs on the four selected drawings have yet to start.

## 2026-12-31 · Release Reply Designers for independent use

Published [Reply Designers](https://huggingface.co/nicktitterton/nanollm/tree/reply-designers) as a research edition. The Spark recovered the archive of twelve adapters from its public revision and checked both sets of proposals against the training and evaluation records. Across six pairs of training traces it reconstructed all 4,608 updates. [Changing the opponent](best-reply.md) did not beat uniform testing on the original prompt. Checked 96 registry and reader tests and repeated the table guide checks at both widths.

## 2026-12-31 · Start the same gear in either direction

From the [middle angle](start-angle.md#did-one-angle-work-in-both-directions), step 33 and move 42 passed all 32 cold torque starts plus 96 unchanged launches. Move 42 delivered at least 960.33 pN nm of mean braking torque across both step sizes. Free 92 and Ring 94 each missed one start. Setting the wrong side at full holding torque passed just three to five starts per drawing. Over 1,280 attempts and 430,080,000 steps the Spark reproduced both traversals and all 256 original controls. Passed 36 checks. The angle depends on tooth position. These simulations omit the cost of the positioning device.

## 2026-12-31 · Repeat Bounded Players from the exported adapters

The Spark [replayed](../reports/bounded-players-replay.json) the [export](../reports/bounded-players-export.json) with GPT-OSS-120B. The audit matched all 996 training items. The two inference paths covered 2,508 distinct chain descriptions on 96 transfer questions. A repeat on the same host reproduced 6,720 predictions and 471,504 logit entries. All 151 focused checks passed. The 53 files total 100,593,773 bytes before the Hub manifest.

## 2026-12-31 · Test the tagged adapter on two live placement requests

The Spark downloaded and verified the public 1.0.0 placement adapter twice. [Loading experts by layer](training.md#make-a-fresh-prediction) reproduced the recorded five proposals, the 180 condition records and the exact 15,824-atom drawing. The probabilities differed slightly. Changing only the load sign gave a new order with a worse first choice. Both lists selected the same gear when comparing five proposals at that load. The [live commands](../reports/placement-stream.json) took 59.1 and 60.5 seconds with 9.57 GiB of peak Torch CUDA allocations, excluding system and other GPU memory. All 38 focused checks passed.

## 2026-12-31 · Repeat Start Players from the exported adapters

The Spark [replayed](../reports/start-players-replay.json) the [export](../reports/start-players-export.json) with GPT-OSS-120B. On 512 training drawings, the CPU audit replayed 512 updates per seed. The largest difference in epoch means was below 4.45 × 10⁻¹⁶. With the original prompt batches, two passes from the base checkpoint and exported adapters reproduced all 96,768 logit entries and 1,872 predictions on the 128 new drafts and 16 earlier examples. All 127 focused checks passed. The 47 files total 28,340,545 bytes before the Hub manifest.

## 2026-12-31 · Release Bounded Players for independent use

Published [Bounded Players](https://huggingface.co/nicktitterton/nanollm/tree/bounded-players) as a research edition. The Spark restored the public files anonymously and matched the 12 adapters and 6,720 predictions against the reference. The maximum difference in the replayed epoch means was below 1.78 × 10⁻¹⁵. All 96 release checks passed. The table guide retained 938 splits and 2,047 checked selections at both browser widths.

## 2026-12-31 · Release Start Players for independent use

Published [Start Players](https://huggingface.co/nicktitterton/nanollm/tree/start-players) as a research edition. The Spark downloaded all 12 adapters anonymously. The audit reproduced 1,872 decisions and checked all 512 training updates for each of three seeds against [Start Repairs](launch-repair.md#choose-one-tooth-with-a-trained-player). The largest difference in epoch means was below 4.45 × 10⁻¹⁶. The research index now verifies 5,597 files from 91 editions. All 96 checks passed. The browser tests exercised 938 splits and 2,047 selections at both widths.

## 2026-12-31 · Compare a rising torque with a delayed step at equal impulse

The [five commands](torque-rise.md#did-the-ramp-prevent-any-failures) gave the same 16 of 32 cold starts across all four drawings and both time steps. On move 42, increasing torque over 42 ps lowered mean delivery by 30.26 pN nm on successes relative to an immediate start and 3.01 relative to a 21 ps delay. Every failure still exceeded the shaft limit. Two Spark traversals reproduced all 1,280 attempts and 430,080,000 integration steps each. All 112 focused checks passed.

## 2026-12-31 · Make the placement and recovery tests self-contained

The public checkout passed 4,809 tests, skipped 169 optional cases and exposed three fixture problems. The forward and reverse [placement check](../tests/test_stream_result.py) now builds its two CAD rows from the bundled drawings as the command does. Two synthetic recovery tests reserve 1 GB on their temporary volume. Production storage limits, scores and placements are unchanged. The Spark rebuilt the public tree with these three test files replaced and passed all 28 tests in the affected modules without external data.

## 2026-12-31 · Publish version 1.0.0

Released [nanoLLM, AtomPile and AtomBench](https://github.com/NTitterton/atompile/releases/tag/v1.0.0) at `ac46e9a78f80c92058af3eb4b41279c9f3621cbe`. From the clean public code the Spark passed 4,812 tests and skipped 169. With the optional data, original runs and LAMMPS it passed all 4,981. Both runs reported ten PettingZoo warnings about the different player interfaces. The wheel, offline gallery and grader each rebuilt byte for byte. The grader replayed 26,976 choices across three tracks. Installed the wheel in a fresh environment with the Spark’s CUDA libraries and downloaded the public adapter. Forward and reverse runs took 56.93 and 55.83 seconds. Both reproduced the selected coordinates and pass counts for all five candidates. Downloaded all four [release files](../reports/downloads-1.0.0.json) without credentials and checked every digest, the three archives and all benchmark tracks. No new cloud compute charges.

## 2026-12-31 · Test a half degree of error over three intervals

Freeze 896 runs from rest on the six-carbon repair and Ring 94. At each of 16 positions, compare the unloaded state, the middle of two loaded angles and a single nominal phase. Offset the last two by ±0.5° in the same direction for either motor sign. Use the same launch criteria at 5 and 1.25 fs in three consecutive 672 ps windows, with one setup charge and no reset. Require the same start to pass at both time steps, all three tested angles and all three durations. Keep the neutral and exact Middle results for the original interval as controls. Check interval boundaries, force and speed peaks, closest contacts, signed travel, stored energy and the full trace digests in a reversed repeat. No new outcome was used to select a setting.

## 2026-12-31 · Test a local prior and a bounded GPT correction

On the previous 512 training drawings, eight folds suggested an advantage for a rule that compares nearby teeth. The two-neighbor fit gained 1,833 starts after fallback versus 1,509 for the earlier table. We explored other terms and penalties on those folds. Treat all these scores as development. The training program also verified the public Parquet file. Freeze the new draw and exclusions, three seeds, supervised and self-play training, uniform opponents, swapped-feedback comparison, score functions, fallback and two refinements together before sampling new problems. Each training drawing gets estimates from a fit excluding its fold. Hold all 24,576 new alternatives until publication of every decision. Compare the changes from table to neighbors and from neighbors to corrected self-play by resampling whole drawings. Use the first four new drafts for the direct check regardless of the screening results. This study follows the 1.0.0 release and leaves its 608 questions unchanged.

## 2026-12-31 · Draw the new repair questions

Drew 522 candidates in the sequence specified by the [registered study](../configs/neighbor-repairs.json). Rejected 0 for balance and 10 for proximity to any rotation of the 7,296 earlier drawings or another accepted draft. Reconstructed all [512 accepted gears](../reports/neighbor-drawings.json) in the same order on the Spark. The first four determine the direct check. Only the original 512 from Launch Repair supply labels for fitting the estimates and training the players.

## 2026-12-31 · Measure the 512 new gears before repair

[Recorded the unedited gears](../reports/neighbor-initial.json) twice at 20 fs on the Spark. The contact estimate passed 53,807 of 65,536 starts (82.10%). Reversing traversal order reproduced the masks exactly. Each of the two prompt sets has 512 entries. The shifted set gives each gear the following gear’s start report and wraps around. Neither set includes an edited result. The training data remain the 512 earlier drawings.

## 2026-12-31 · Fit three corrections using the original 512 training gears

[Trained twelve last-block adapters](../reports/neighbor-fit.json) on the Spark. Each seed saw four supervised epochs and two six-epoch branches. Self-play changed 1, 36 and 22 of the local rule’s 512 training choices, respectively. Supervision alone changed 109, 89 and 119. The CPU audit reproduced all 1,536 batches within 10⁻¹⁵ absolute error for the checked averages. Each role has distinct weights. Keep all three seeds. These training numbers do not establish a gain on new drawings.

## 2026-12-31 · Check 64 starting poses for the gallery

The [alignment replay](gallery-alignment.md) will include the lighter repair and Ring 94 at all 16 positions in both directions with all seven settings. Checked the atomic coordinates, masses, element labels, bonds and starting orientations against the two original drawings. The example traces test end stops, peak capture and signed rotations. The viewer will use the fine trajectory and grade both time steps. New trajectories must reproduce the full fine-step digests before their samples can enter the gallery.

## 2026-12-31 · Cross two flexible gears at the same rigid peak angles

The earlier energy stopping rule left a mobile residual of 0.000698 eV/Å on an unthinned calibration pair. The [projected solver](../src/nanollm/workshop/peak_contacts.py) brought the residual below 0.000001 eV/Å at zero rotation of either hub. The reaction on that calibration changed from 0.217817 to 0.145919 nN. Repeated the calculation and compared independent contact sums, energy derivatives, fresh forces and final state digests. For the new [fixed-hub study](peak-contacts.md) use all 128 first-interval peaks for the unloaded and midpoint starts. Place both the repaired and regular gear at every peak. Freeze these comparisons before measuring any of their flexible reactions. A stationary relaxation cannot regrade a moving start.

## 2026-12-31 · Freeze the submitted repairs and the shifted feedback control

Collected [all choices](../reports/neighbor-choices.json) twice on the Spark, reversing the order of the prompt sets. Both passes reproduced the saved logits. The nearest-pair rule differed from the table on 388 of 512 drawings. With observed starts the new self-play ensemble changed 20 of the rule’s edits. Shifting the reports changed 18 of the ensemble’s proposals. Publish both sets before measuring any alternative or refining the three shortlisted policies.

## 2026-12-31 · Run a custom repair through the released players

The [source example](launch-repair.md#choose-one-tooth-with-a-trained-player) failed before inference because the JSON field `draft` did not match the Python parameter name `word`. Reproduced the failure in a test, then passed the two fields explicitly. Kept the exact input schema and checked hexadecimal and Boolean inputs, missing fields and excess fields. Ten tests passed. Ran the synthetic request on the Spark with GPT-OSS-120B and the anonymously downloaded Start Players. All 48 scores were finite and the unique maximum was action 31. The [release guide](release-1.0.md#sending-a-new-gear-to-start-players) includes the one-line correction for the tagged source.

## 2026-12-31 · Prepare a CPU reader and an independent model check

Append new question IDs after the 656 original drawings. Keep their unedited starts separate from answers. Save the tooth indices and contrast coordinates of all 336 local terms and test that they sum to the fitted estimate. Use separate splits for observed and shifted feedback. On synthetic data the table reader recovered all 25,088 original and alternative rows and 49,152 designer and tester decisions. The model reader matched the batched decoder and every tested single edit. The real tables and adapters still need a complete replay.

## 2026-12-31 · Extend a one-tooth estimate to complete rings

[Register the three searches](cut-order.md) before drawing any candidates. Verified exact ordering, including all ties, against exhaustive search for four to six positions. Checked the cyclic terms against the 16-tooth fit. Exercised both levels of launch screening with synthetic inputs. Recovered 118 of 128 passes and 111 of 128 for the two earlier controls from their raw direct starts. Only the local rule’s finalist can improve the primary result. Give each method 2,048 full screens, 64 finer tests and a direct nomination. Take the first eligible local guess to direct simulation as a separate control.

## 2026-12-31 · Freeze all 6,144 complete gears

The [6,144 proposals](../reports/cut-candidates.json) belong to separate rotation classes across all three methods. Checked against 63,670 earlier words including every one-tooth change in both repair panels. Three high-scoring local proposals were removed by the exclusion list. The best eligible local guess is `3322111133101233`. It goes to direct evaluation regardless of the screen. The primary comparison is still the local finalist selected after the two fine estimates.

## 2026-12-31 · Set the service test before selecting the finalists

Require the same [starts to pass across five brake settings](cut-loads.md). Keep 925 pN nm as the selection setting. Check matched work and supply separately at both step sizes. The new reader recovered all 512 launch records and both earlier paired counts from the original control files. A test with six different failures reproduced the case in which the worst individual setting overstates reliability over all loads.

## 2026-12-31 · Center the same logits before applying the correction limit

The first self-play seed placed 21,636 of 24,576 residuals within one percent of their limit. We saw this in the [submitted scores](../reports/neighbor-choices.json) while alternative simulations were running. Centering 48 logits at a time cut this to 1,000. Registered the [exploratory choices](../reports/repair-centering-choices.json) before inspecting any alternative results. The new ensemble differs from the original on 69 drawings. Keep the published comparison, proposals and refinement list fixed.

## 2026-12-31 · Give each designer three applications of the one-step policy

[Register the new panel and its primary comparison](three-repairs.md) before inspecting the Neighbor Repairs grades. Reuse the earlier 512 training groups. Apply the same subtraction of the within-drawing mean during supervision, the reference calculation and self-play. The optimizer and seed loops match the published run. Checked the vanishing shared gradient and the single-start correction bound with paired synthetic logits. Keep each new draft at least seven substitutions from any rotation of another, so three edits on each side cannot meet.

## 2026-12-31 · More changes after centering the training signal

The three GPT-OSS-120B self-play policies changed 123, 132 and 106 choices on the 512 training drawings. Original self-play had changed 1, 36 and 22. Centered game training recovered the starts lost after supervision in both continuations. [The training comparison](three-repairs.md#did-the-new-training-rule-change-the-repairs) distinguishes fitting from performance on new gears. The Spark needed 393.59 seconds of cached-prefix training. CPU replay checked all 1,536 optimizer steps. Twenty checks passed with the separate diagnostic awaiting results. No cloud cost.

## 2026-12-31 · Fix which repairs count before drawing any test gears

The [three-try environment](three-repairs.md#reproduce-the-panel-and-measurements) tracks each policy separately and replays the installed drawing from measured launch masks. It rejects substitutions in earlier rotation classes, refuses to try a word twice along one path and shares only the cost of identical measurements. Forty checks passed on the Spark including a synthetic nine-policy game, action tampering and independent score decoding. Five checks await the panel and launch records.

## 2026-12-31 · Draw 128 previously unseen repair paths

Two passes on the Spark agreed on all [128 initial words](../reports/three-repairs-plan.json), with 1,086 rejections for distance and two more for eligibility. A separate string comparison confirmed every pair differs in at least seven cuts in every cyclic alignment. Forty-one checks passed, four await measured launches. The first draw 1300302023201233 fixes which paths get direct contact replays.

## 2026-12-31 · Hold the model inputs and inference order fixed

Publish the inference procedure before measuring the new gears. [Each input](three-repairs.md#submit-pending-repairs) uses 864 raw scores from GPT-OSS-120B and its adapters. Reuse an unchanged input across attempts, apply the policy's own mask independently and require both passes to agree on the activations and every real score. On the Spark, 46 checks passed and seven wait for measured rounds and choices.

## 2026-12-31 · Check how a stricter screen would reverse a decision

[The path grader](three-repairs.md#score-the-installed-drawings) counts both newly passing and newly failing starts. A synthetic three-edit path improves on the first screen but ends two starts worse after regrading. The check requires a worse accepted move, a rejected improvement and a tie, with all three original decisions preserved. The Spark passed 55 focused checks, with four waiting for submissions or grades.

## 2026-12-31 · Measure the new starting gears

The Spark measured each of [128 new drafts](../reports/three-repairs-starts-0.json) twice, reversing both the drawing order and the start order on the second pass. All 16,384 launches matched. The starting gears passed 13,485 starts, ranging from 93 to 115 of 128. Forty-two checks passed and three await proposals and measurements.

## 2026-12-31 · Nearby teeth accounted for most of the improvement

Two passes through [24,576 proposed edits](neighbor-repairs.md#did-nearby-teeth-improve-the-repair) agreed on the 3,145,728 launches. Among 512 drafts, the pair estimate gained 1,919 starts compared with 1,606 from the table. The corrected GPT-OSS-120B self-play ensemble gained 1,922. Its three-start edge over the pair estimate spans zero in the paired comparison. The reference ceiling was 3,087 starts. Twenty-eight measurement checks and 34 result checks passed on the Spark. The finer steps and direct contacts are separate tests.

## 2026-12-31 · Add an answer-free supplement for the new gear panel

The [512-question supplement](neighbor-repairs.md#play-the-512-follow-up-questions) uses the original Launch rules. The 429,568-byte export matched when graded from source, the archived 1.0.0 wheel and the standalone zipapp. All three reproduced 86 score rows and counted 511 missing answers in the partial submission check. Ten focused tests passed and one needs a separate original training table. The frozen 1.0.0 assets remain unchanged.

## 2026-12-31 · A wider range of corrections did not improve the score

The first audit stopped because the diagnostic picked the first fallback maximum, while the main grader broke ties on signed gain, worst condition and reserve. [The corrected diagnostic](neighbor-repairs.md#did-removing-the-common-offset-help) records both. Different hindsight endpoints on 120 drawings left the ceiling at 3,087, with every submitted score unchanged. Centering only at inference shifted 69 self-play choices and reduced retained gains by 22. The paired interval included zero. Seventeen checks passed on the Spark.

## 2026-12-31 · Register the first 1152 proposed repairs

The original self-play designer departed from nearby pairs twice, the inference-only recentering did so 21 times and centered training 28 times. The two centered game ensembles picked the same moves on all 128 drafts. [All nine first attempts per draft](../reports/three-repairs-choices-1.json) use 393 distinct new words. Two Spark GPU passes agreed on all 110,592 raw scores, followed by a CPU replay. Forty-eight checks passed and five await later stages. No new proposal has a measured grade yet.

## 2026-12-31 · Keep the same three attempts on both finer tests

[The recheck](three-repairs.md#repeat-the-exact-proposals) intersects successful starts on the two grids before counting them. It keeps all losing attempts and all installed words. Direct forces apply only to the first draft and three preselected designers. Twenty-one focused checks passed on the Spark, six await the measurements. The synthetic check has two four-pass endings with no successful start in common.

## 2026-12-31 · Install the improvements from the first attempt

The [first round](../reports/three-repairs-starts-1.json) needed 393 new drawings for 1,152 proposals. Both simulator traversals matched across all 50,304 starts. Each of the nine policies kept only its own strict improvements. The initial and first-round ledgers now cover 521 distinct words. Forty-three checks passed on the Spark, with two future rounds pending.

## 2026-12-31 · Design a larger test of repair without regression

Only 26 of the 423 accepted self-play changes on the previous 512 drafts kept every earlier passing launch. The [new protocol](protected-starts.md) counts a win only if a gear recovers a start and loses none. It fixes 2,048 new groups, two shorter timesteps and a tester that challenges specific losses. Exploratory model and smoothing choices used the original training groups. No new test drawings have been generated.

## 2026-12-31 · Fix the second repair before measuring any new proposals

Revising the geometric ranking changed 39 of the 128 decisions relative to keeping the initial ranking. The two centered game policies now proposed different drawings four times. Two GPU passes agreed on all 114,048 scores on 132 new inputs. Padding to 144 requests contributed no scores. [The second round](../reports/three-repairs-choices-2.json) needs 461 new simulated drawings. Fifty checks passed on the Spark, with three awaiting later stages.

## 2026-12-31 · The nearby pair advantage survived both smaller timesteps

The two shorter timesteps disagreed on 3,992 starts across 1,430 drawings despite just four passes separating their totals. [Requiring success on both](neighbor-repairs.md#which-repairs-worked-at-both-shorter-steps) put the nearby-pair estimate 340 starts ahead of the table. Self-play trailed the estimate by 18. Both traversals agreed, 366,080 launches each. Thirteen checks passed on the Spark.

## 2026-12-31 · The second turn brought the search to 982 drawings

Both traversals agreed on all 59,008 starts for the 461 [second repairs](../reports/three-repairs-starts-2.json). Each player will see only the installed drawing and its observed outcomes when choosing a third edit. Forty-four checks passed with the last turn pending.

## 2026-12-31 · One shared alignment worked on the lighter gear

One nominal phase gave 32 of 32 starts on [move 42](angle-tolerance.md#did-one-nominal-alignment-work) through three intervals. A half-degree error on either side left 26 common starts. Individual midpoints kept 30. The two traversals agreed for 896 integrations each on the Spark. All 47 checks passed.

## 2026-12-31 · All 128 rigid peaks matched at fixed angles

Two independent reconstructions gave the same [angles of peak support load](../reports/peak-contact-plan.json). A separate contact search agreed with the original rigid forces at all poses for both drawings. Of 25 checks, 24 passed and the last awaits the two sets of stationary relaxations.

## 2026-12-31 · Verified the protected reward on matched launches

The [protection scorer](protected-starts.md#make-one-promise) compares all 128 starts individually. The game penalizes breaking any start in the challenged condition. Grouped folds withhold all 48 edits of a drawing. The check for reversing an edit initially counted one eligible failure where two qualified. Fixing the test expectation gave 36 passes and one pending archive check. A separate Spark run reproduced all 591 winning training edits.

## 2026-12-31 · Protecting more drawings recovered fewer starts per success

The [combined rule](protected-starts.md#what-could-we-recover-in-training) won on 59 training groups in eight folds, up from 36 for nearby pairs alone. Those successes recovered 154 starts compared with 198. Only 267 of the 512 groups offered a strict win. All 37 checks passed on the Spark.

## 2026-12-31 · Two passes agreed on the final 113,184 scores

Teams started the final turn with 131 distinct unscored inputs. All 1,152 [attempts](../reports/three-repairs-choices-3.json) are committed before simulating the 552 new drawings. The centered and original self-play players chose different targets on 69 of 128 drafts. The Spark recorded 52 passes and one pending check.

## 2026-12-31 · Reserved a new 2,048-gear test

The [new panel](protected-starts.md#make-one-promise) excludes all earlier drawings even under rotation. A radius-four check also excludes any gear reachable in three edits from the previous panel, including its last attempted drawings. Nineteen checks passed and four await new measurements or draws.

## 2026-12-31 · Verified 100,352 new drawings under rotation

The [new drafts](../reports/protected-drawings.json) and all 48 alternatives on each have 100,352 distinct rotation classes. We rejected 168 proposals near the earlier three-turn study, ten near accepted parents and fourteen for other exclusions. Two draws agreed exactly. Twenty checks passed and three await results.

## 2026-12-31 · Tested the new loss before fitting the designers

The [protected game](protected-starts.md#give-self-play-a-different-incentive) uses the original frozen GPT-OSS prompts. The designer and tester both train on changed targets. The tests check gradient directions on a two-edit example, compare training inputs and require the new recipe. Twenty-two checks passed with the real fit still pending.

## 2026-12-31 · All nine designers completed three attempts

Both traversals agreed on 70,656 starts for [552 new drawings](../reports/three-repairs-starts-3.json). The experiment covered 1,534 distinct drawings including the 128 drafts. All 45 checks passed on the Spark.

## 2026-12-31 · Split the model and rule feedback controls

The [two prediction passes](protected-starts.md#give-self-play-a-different-incentive) will read the same 2,048 observations and their cyclic shift in opposite order. The scorer can change just the estimated risk, just the prompt or both. We tested exact float32 recovery, ties and independent ensemble calculations. Thirty-six checks passed with three waiting on the run.

## 2026-12-31 · Recomputing local scores gained 124 additional starts

On the [three-turn panel](three-repairs.md#did-recomputing-the-repair-help) the corrected model gained 867 starts and the earlier self-play model gained 881. Their paired difference of −0.109 starts per gear had a 95% interval from −0.336 to 0.117. Recomputing the local scores after each installation gained 0.969 over the fixed order. All 59 checks passed.

## 2026-12-31 · The tester favored one starting condition on every training gear

Across three seeds, [self-play](protected-starts.md#what-happened-during-training) won on 65–66 of 512 training drafts. Uniform testing gave 63–66 wins. Every learned tester favored the reverse moving start under torque. The Spark fit took 386.73 seconds with the original cached prompts. All 23 checks passed.

## 2026-12-31 · Checked the protected launch grader on synthetic failures

Each [strict repair](protected-starts.md#make-one-promise) starts from an exact mask. The scorer reports all changes and gives no credit for a gain with a loss. A test checks that resampling complete gears in batches matches direct resampling. Fifty-six checks passed on the Spark with four waiting on future reports.

## 2026-12-31 · Fixed a simpler control before any new repair outcomes

For the [one-challenge experiment](one-challenge.md) we chose the one condition favored on every protected training example. We will train one continuation against that challenge, after replaying the uniform arm. The same 2,048 gears support this secondary comparison.

## 2026-12-31 · Checked the gradient for a one-condition opponent

Two independent computations of the [fixed challenge](one-challenge.md#train-against-one-challenge) gave the same loss and gradient. The control must reproduce every earlier batch of logits and the final trained weights under the uniform tester. Forty-three checks passed, with two waiting on training or predictions.

## 2026-12-31 · Confirmed the one-challenge inputs before loading the model

The first command looked for the token digest in the secondary specification and stopped before any updates. The [original protocol](protected-starts.md#give-self-play-a-different-incentive) already fixes that digest. We now read it there and test it against the actual receipt. Neither the protocol nor the objective changed.

## 2026-12-31 · Checked the challenger comparison before showing it any new grades

The [paired check](one-challenge.md#compare-the-same-proposals) holds the designer’s edits fixed and changes only the challenge distribution. A separate comparison scores the designer trained against each challenger. Forty-seven checks passed on the Spark, with five still waiting on evidence.

## 2026-12-31 · Distinguished common new starts from successes on an intersection

A [synthetic example](protected-starts.md#repeat-both-finer-checks) passed a repair on the intersection even though it broke a start at one timestep. The replay checks each loss at both steps and asks for at least one shared gain. Twenty checks passed with seven waiting on simulations.

## 2026-12-31 · Every uniform replay matched the original weights

We reran 576 uniform-opponent updates and checked every score batch. Training against [only reverse moving torque](one-challenge.md#did-we-reproduce-the-original-training) for the same budget repaired 67, 64 and 63 of the 512 training drafts. Forty-five checks passed with only the protected submissions pending.

## 2026-12-31 · Every protected draft has room to improve

Recorded the original 2,048 gears twice in opposite orders on the Spark. All 262,144 launch results agreed, including 216,224 passes. Before any repair, reverse torque from rest passed 11,431 times in 32,768 attempts. The moving reverse torque start preferred by the learned testers passed 25,885. Both orders of input reports are now pinned before submitting proposals.

## 2026-12-31 · Replay the rejected proposals too

An offline reader reconstructs 3,456 proposals, including rejected edits, on 128 drafts. A Parquet round trip on the Spark recovered every choice, launch mask and installation decision using 391 model inputs and 337,824 scores. The original 16-bit row index overflowed at rotation 32,768 in the new 69,239-class exclusion set. Storing it in 32 bits fixed the export and the test now checks its width. The publication archive still needs the finer steps and direct contact panels.

## 2026-12-31 · Ask for an edit before seeing a proposal

A new set of 1,920 observations separates the input to each of five model policies on three turns for 128 drafts from the proposed edit. A drawing seen twice keeps one model evaluation, even if earlier rejected moves have changed the available actions. The Spark replay recovered all paths and all three proposals in the worked example, including the first reused score. The comparison still uses the original submissions.

## 2026-12-31 · Reapply the mask after centering each correction

The individual reader reproduced all 384 choices from the centered self-play ensemble on the Spark CPU. The second turn of draft 1174 chose 32 after a tie in total passing starts ruled out its highest ranked action, 31. A separate test denied the reader access to any results. Added an adapter exporter and replay with the original batch boundaries and padding for the two partial groups. Public packages still require complete measurements, weight checks and GPU replay.

## 2026-12-31 · Change the instruction without moving the observations

Registered a paired follow-up before any protected replacements. Checked the entire 2,048-drawing panel on the Spark CPU. The explicit instruction changes exactly ten of 357 tokens on every prompt. All 17 marker positions and all 128 observed starts remain aligned. The protected self-play ensemble is the primary wording comparison. The original experiment retains its existing prompt and planned comparisons.

## 2026-12-31 · Open the Preserve questions ahead of the labels

The AtomBench follow-up asks for one equal-mass tooth edit that gains a start and loses none. Exported all 2,048 questions independently on the Spark with the current source, the 1.0.0 zipapp and the 1.0.0 wheel. Each export read only the original panel and matched all 1,789,952 bytes. Twelve tests passed, including exchanged starts, illegal moves and the denominator for incomplete answer files.

## 2026-12-31 · Switch off feedback before measuring new starts

The new [comparison](startup-feedback.md) fixes a controller before any new test start. We tried three Cut 33 launches at 5 fs. Brief relative-speed feedback rescued two failures and kept a pass. Replaying the same command from position 0 lost one gain. Exclude Cut 33 from scoring. Compare Move 42 first and use both step sizes.

## 2026-12-31 · Check the command before the next half picosecond

The [startup runner](startup-feedback.md#repeat-the-startup-test) verifies every state in the active period against an exact replay, then holds peak torque. The archived readings permit a second reconstruction of the command and the motor charge. The focused tests passed 41 checks before calibration, with two awaiting measured records.

## 2026-12-31 · Record the commands on Cut 33

The [fixed signal](startup-feedback.md#what-the-calibration-signal-does) contains 168 readings. The three signal controls will deliver 96.792% of the nominal angular impulse over a full start. Both passes over the development starts gave the same records, including all nine trace digests.

## 2026-12-31 · Inspect a half degree of error

Added an offline view of all 448 launches in the alignment study. Repeating 722,534,400 integration steps on the Spark recovered the earlier fine-step measurements. The 259,838 samples include the maximum force in each interval. The page shows the 5 fs comparison, the setup energy and which condition failed. The viewer passed the Spark browser checks with both renderers, including downloads and the first and last launch on each drawing. The offline archive now has 18 pages on the main branch. All 27 focused tests passed. The original 1.0.0 ZIP is unchanged.

## 2026-12-31 · Download and replay the latest gallery

Published the separate gallery-20261231 preview from 3e62e47c40ef517032b363c55b2df6c59d341eb4. Matched the inputs to public Git objects and rebuilt the 17,898,350 byte archive twice. Both browser paths passed on the Spark. Downloaded it without credentials and compared the bytes to a fresh build. The SHA-256 digest is 032038ac3be4ce661273525f085fe506136a2f592e11d521489522284cb3d5e6. The latest stable release is still 1.0.0, with all four original checksums.

## 2026-12-31 · Keep the observations separate from the answers

The Preserve Repairs reader and package tests on the Spark recovered the 512 training neighborhoods, 196,608 game payoffs, deployment estimates and all 2,048 benchmark prompts. The independent Parquet path produced the same 1,789,952 bytes as the answer-free AtomBench export. There were 38 passes and four checks waiting for model outputs and grades. The final datasets and scores still need the locked submissions and measurements.

## 2026-12-31 · Restore all fifteen protected players

The Spark recreated the original directories in RAM, loaded the 12 primary and three fixed-challenge adapters into PEFT and checked the attention projections. Auditing the 2,112 training updates from the archived traces gave a maximum mean error below 8.89 × 10⁻¹⁶. Small synthetic inputs produced identical one-at-a-time and batch decisions. The reader suite had 34 passes and three checks pending submissions or release. Predictions on the 2,048 actual drawings must still match in full before the model archive is ready.

## 2026-12-31 · Keep the atoms behind every hold

Added a [fixed-hub reader](peak-contacts.md#inspect-a-held-contact), builder and force check for AtomPile. On the Spark, an independent LAMMPS pass recovered the initial force measurements for all 256 attempted holds. All 251 available starting energies and contact summaries matched. The other five had stopped with an excessive displacement or invalid coordinates. The reader passed 49 checks with three pending results. A separate rebuild check confirmed that a mismatch leaves the original receipt intact. The reverse traversal is still running.

## 2026-12-31 · Add an isolated reference for each held gear

Registered the [separated-gear comparison](contact-bending.md) before looking at the paired force results. It uses the maximum displacement of a follower carbon relative to the same gear relaxed in isolation. Changing the separation checks the reference. Removing contact while preserving the measured shape separates the internal energy change from the energy between the teeth.

## 2026-12-31 · Check carbon shifts and the energy balance

Added the [reference solver and checks](contact-bending.md#repeat-the-comparison). Six focused tests covered the axes, signed differences, the effect of a missing pair and energy and force checks. Two full-record tests await the measurements. The protocol and inputs stay fixed. The new calculations use the Peak Contacts tables after their independent force audit.

## 2026-12-31 · Recheck every peak with flexible teeth

For [Move 42](peak-contacts.md#did-the-alignment-advantage-survive-relaxation) the mean rigid advantage of the middle alignment became a small disadvantage after relaxation at the measured angles. Only 26 of 32 comparisons survived. The six missing pairs all had large rigid peaks. Across both interiors and all attempts, the Spark repeated 251 endpoints byte for byte. Five optimizations stopped and 24 other poses failed the initial spacing check. All 25 focused tests passed. We left the moving launch scores unchanged.

## 2026-12-31 · The pass counts matched but individual outcomes differed

Recomputed the first four repair comparisons from atom pairs at every step. Two Spark passes matched for 2,816 integrations per pass. Estimated and direct counts both came to 1,169 passes out of 1,408 across 11 drawings. The estimates added 22 and missed 22. Two table decisions changed. The table gained 12 starts after fallback, the rule and corrected self-play both gained 29 with identical edits. Only one of these four repairs retained every working start. The small panel cannot separate the learned correction from the rule.

## 2026-12-31 · Package the complete one tooth repair panel

Built and independently decoded the Neighbor Repairs research edition on the Spark. Its 31 files cover 512 questions, all 25,088 unedited and edited trials, 49,152 recorded decisions and 2,816 direct integrations. Recovering the measurements and geometry from these files reproduced the three policy scores, 336 fitted coefficients and the paired checks. All 26 focused tests passed. The manifest identifies 12,343,245 bytes before publication.

## 2026-12-31 · Replay the forces on every recorded hold

Packaged 256 starting poses and 251 endpoints on the Spark. An independent LAMMPS evaluation reproduced the stored energy and force records for 507 states covering 7,543,672 atoms. We retained the starting coordinates of all five solver stops and kept the flagged endpoints separate from the 227 usable comparisons. The 78 files contain 318,385,292 bytes. All 53 focused checks passed.

## 2026-12-31 · Freeze the first Preserve predictions

Two Spark passes with the report conditions reversed gave the same 3,538,944 logits. The protected self-play ensemble departed from the conditional estimate on 837 of 2,048 new drawings and differed from training against a uniform tester on 178. Moving only the model input to the next report changed 317 edits. The four refinements and their parents require 7,396 different drawings. No alternative outcomes entered these choices.

## 2026-12-31 · Compare equal screening budgets for whole gears

Repeated 835,584 estimated launches on the Spark. The fitted local pairs supplied 321 of 2,048 candidates with at least 118 passes at 20 fs. Single teeth supplied eight and random patterns none. Across all 192 refinements only 3322010133222233 held 119 at both steps. Its rank before exclusions was 1,728. Kept all three finalists and the first eligible local choice for direct measurement. The direct record stands at 118. The screening and selection checks passed with the direct test pending.

## 2026-12-31 · Separate both wheels before attributing shifts to contact

The isolated Move 42 and Ring 94 follower carbons moved as much as 2.651 and 2.891 Å from their drawings. On the same Spark, the double pass over four separated pairs at 150 and 200 Å matched. No site differed by more than 0.000000797 Å when we changed the spacing. All reference criteria passed. Of 23 checks, 22 passed and one requires the paired measurements.

## 2026-12-31 · Follow the submitted paths without changing earlier decisions

Two Spark traversals matched on 392,704 finer estimates. Using the intersection of 5 and 1.25 fs passes gave 834 extra starts for local pairs and 713 for fixed order. Original and centered self-play gained 828 and 792. Centered self-play minus original averaged −0.281 per draft with 95% paired interval −0.609 to 0.016. Twenty of 242 earlier accepted edits became net losses. Twenty-six tests passed. Direct integration remains separate.

## 2026-12-31 · Release Neighbor Repairs for independent use

Published [Neighbor Repairs](https://huggingface.co/datasets/nicktitterton/atompile/tree/neighbor-repairs) as a research edition. Rebuilt the old manifests from checked public file lists in the Spark workspace. Read the question stream without credentials, verified all 12 splits, and reconstructed the 512 decisions per designer and grades from the anonymous downloads. The guide covers 950 splits with 2,071 tested selections. The 96 reader and registry tests passed. The browser test covered phone and desktop widths. Existing 1.0.0 inputs are unchanged.

## 2026-12-31 · Test an alternative starting shape at fixed angles

We know the static force changes and the shift from the drawing when each gear settles alone. Before measuring forces on the prepared shapes, fixed a comparison at all 256 poses with the same axes, contact and energy checks. On the 64 cases with Move 42 as both source and installed pair, also compare two ways to start a fixed-hub minimization. Retain all failures on either path and compare coordinates in the same frame.

## 2026-12-31 · Starting shape control

Added a fixed-coordinate check of prepared gears and a second route into the same clamped minimization. Both preserve atom identities and the original checks. The simulator records the two traversals separately and requires identical coordinates when both produce a state.

## 2026-12-31 · Carbon displacement after allowing the gears to settle

Recovered 227 held pairs at both large separations and repeated the calculation in reverse order. Move 42 had a smaller maximum carbon shift in 63 of 111 matched poses. Sixteen holds retained negative energy differences relative to the isolated shapes. Keep the signs because the starting minimum may matter.

## 2026-12-31 · Release Peak Contacts for independent use

Published [Peak Contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/peak-contacts) as a research edition. Read all 507 records back without credentials on the Spark and checked 7,543,672 sites, including every force and the atom order. The guide now offers the five parts of this edition. Excluded holds retain their flags and the public reader refuses to score them as successful.

## 2026-12-31 · Prepared contacts before allowing the atoms to yield

Verified 238 independent force calculations and 211 complete triples. The initial shape comparison already accounts for 98.1% of the mean drop on 28 Middle poses of Move 42 and 95.7% on 27 Unloaded poses. The 18 excluded preparations include 13 below the reactive cutoff. The alternate minimization starts from eligible cases only.

## 2026-12-31 · Follow a carbon at the same shaft angles

The [new contact view](gallery-deflection.md) compares 227 usable holds, flags 29 missing ones and marks the 18 isolated placements too close for a force reading. The Spark checked all 3,377,412 displacement vectors in WebGL and the software renderer and verified two complete atom exports. All 19 pages loaded offline. Replaying a contact takes the reader to the first peak in the original launch. The 46 focused checks passed.

## 2026-12-31 · Downloadable contact views

Published [the full contact gallery](https://github.com/NTitterton/atompile/releases/download/gallery-contact-20261231/gallery.zip) as a separate prerelease from 8267512c3e28b58549afd160921c0472a5fdaa3e. The Spark matched all inputs to the public tree, built the archive twice, then compared both public downloads without credentials with another rebuild. The 27,857,466 bytes of the ZIP matched exactly. The four stable assets and both files of the previous preview kept their published checksums.

## 2026-12-31 · Test the nominal alignment after both parts settle

Revisit the 32 starts on Move 42 using the shapes that settled far from contact and their new inertias. Keep the same axes and motor. Compare a common setting, a fresh calibration, the older calibration and the new neutral seat. Register both time steps, three intervals and the exact setup rules before measuring these launches. The experiment uses rigid motion after preparation.

## 2026-12-31 · Run the original motor with prepared shapes

The prepared launch runner builds both rigid rotors from isolated positions, checks all eligible frozen poses, then recalculates inertias and starting equilibria. It preserves the original viscous brake and grades every direction, offset and interval at both integration steps. Tests cover initial collisions, missing settings and paired statistics. On the Spark 26 passed, with one waiting for the launches.

## 2026-12-31 · The new seats move in both directions

All 238 eligible rigid controls reproduced the frozen support loads within 2.30 × 10⁻¹³ nN. Two opposite traversals on the Spark agreed on all 256 mounting paths. Every seat was available. Middle shifted by more than 0.5° on 8 of the 16 Move 42 positions and 10 of the 16 Ring 94 positions. The maximum support load on a sampled path was 0.374 nN. Motion remains unmeasured.

## 2026-12-31 · A fixed tester changed 132 of the proposed repairs

Two Spark traversals recovered identical scores for the three fixed-opponent branches, including the same base scores and observations as Protected Starts. The ensemble changed 132 choices relative to the learned tester, 208 relative to the uniform tester and 860 relative to the prior on the 2,048 reserved drawings. The published choices precede the replacement runs. 51 tests passed and one awaits the primary grades.

## 2026-12-31 · Prepare a second contact edition for AtomPile

The public reader and writer retain four separated configurations, all 256 comparisons, the frozen forces and any measured second endpoints. On the Spark an independent force calculation reproduced all four controls and the 238 usable B states through the table schema, covering 3,540,383 B site records. The other 18 poses lack a force measurement on B. 85 tests passed. Three checks await the completed second path or the package receipts.

## 2026-12-31 · Give each answer a turn at every letter

On the original public questions the model predicted failure on every launch. We will test whether six cyclic presentations, with scores aligned to the physical choices, let the base model recognize passes and failures. Before evaluating any new scores we checked the layouts of all 2,304 text prompts. A half turn reproduces every old reordered prompt. The Spark also verified the original tokenizer, source versions and 27 adapter fingerprints.

## 2026-12-31 · Two ties changed different starts

The Spark ran 433,440,000 direct integration steps per traversal. Both orders reproduced all 1,280 outcomes. On 640 starts requiring both steps, 18 classifications differed from the grid. All nine attempted edits on the first draft were still rejected. The two different third proposals traded five for five and six for six. 27 checks passed.

## 2026-12-31 · Audit both successful and rejected repairs

The Repair Paths candidate contains 128 test prompts and 3,456 proposals. The Spark audit reconstructed all nine policies, including the eligibility masks on later attempts. It also checked 1,534 distinct drawings and all 1,280 direct trials. A single background checksum pass verified the transferred 5,569,794 bytes before upload. All 57 focused tests passed.

## 2026-12-31 · Fit 2304 prompts to the original AtomBench players

The Spark recovered the original 27 adapter fingerprints and base tokenizer. All three groups of 768 prompts fit the existing 384-token width. Each group has exactly 241,980 input tokens. Two CPU traversals generated identical token receipts. The new reader aligns each physical choice, preserves all 112,896 earlier logits as checks and counts ties. 18 checks passed with two waiting for predictions and grades.

## 2026-12-31 · One more start at the same mass and brake

All four patterns finished both direct integrations twice. The local pair finalist kept the 119 passes identified in screening, five forward gains and four reverse losses against the earlier 118. Mean brake torque rose 1.74 pN nm on their 114 common passes at 1.25 fs. The single tooth and random methods reached 118 and 116. The best fitted score alone gave 116. Both passes used 346,752,000 steps. All 57 checks passed on the Spark. Compare the five loads separately with the same frozen proposals.

## 2026-12-31 · Export unanswered presentations and pool scores offline

The standard library example wrote all 2,304 presentations to a 1,817,610 byte file. A separate run supplied six scores per ID and pooled them back to 384 decisions. The released wheel and standalone 1.0 grader accepted the output. Eight example tests passed. The exporter never calls a provider. A response must cover each ID exactly once and supply a score for every displayed letter.

## 2026-12-31 · All three gears started in both directions with feedback

At 1,070 pN nm Move 42 passed all 32 cold torque starts with 84 ps of speed feedback, up from 16 on Step. Free 92 and Ring 94 gave the same gain. Replaying the Cut 33 development commands gave 27, 26 and 30 respectively. At 1.25 fs Move 42 gave up 13.52 pN nm over the 16 starts already working. Its highest load on a shaft fell from 10.78 to 4.76 nN. All 960 runs repeated exactly over 322,560,000 integration steps in each traversal on the Spark. The 43 checks passed. Instantaneous readings are idealized.

## 2026-12-31 · Reading shaft speeds less often

Set a primary target of 32 cold torque starts on Move 42 using a correction every 12 ps. This gives six pairs of nontrivial readings. Test seven other periods and compare a one-period delay, a single input sensor and a clock using the averaged Cut 33 schedule. The same follow-up includes the two heavier gears, both integration steps and a reverse traversal. The existing fast and constant results are already known.

## 2026-12-31 · Release Repair Paths for independent use

Published [Repair Paths](https://huggingface.co/datasets/nicktitterton/atompile/tree/repair-paths) as a research edition. Rebuilt the results of 3,456 proposed edits over 128 drafts including every rejected edit. Downloaded all 17 new table splits on the Spark. Recovered the 1,534 measured drawings, both finer screens and 1,280 direct launches. The repeated local estimate added 886 passing starts, the original neural correction 881 and the centered league 867. The public guide now supports 972 splits and 2,117 selections. All 96 command and release checks passed. Both mobile and desktop widths showed the new tables.

## 2026-12-31 · Check the six readings on a development gear

Four controllers completed the Cut 33 development start with seven commands each. The delayed command only sees a reading from a previous interval. The single-sensor and clocked motors never require the follower speed. The Spark passed 60 checks including the original launch suite. One check awaits the measured archive. The full test uses the three other gears.

## 2026-12-31 · Choose several cuts on the same interior

Move 42 offers 20 paths. Before rebuilding or scoring any new wheel we counted 222 non-touching ways to remove 24 carbons in four pieces. This would bring the pair below 122,000 Da. Removing the same number of carbons in three pieces leaves two more hydrogens. Freeze the four mass comparisons, seven methods and the primary target of eight signed loads and releases for the four-cut GPT-OSS self-play nomination. Test the designers trained to move material by using their removal scores alone.

## 2026-12-31 · Twenty removal markers give 453 proposals

The parent rebuild and the count of non-touching sets matched the plan. All 20 markers are distinct. The 18 paths with a possible fill partner reproduced the earlier loss calculation. The other two use the same energy calculation without requiring a fill. The Spark passed 16 checks with the planned spring replay pending. Preserve every rejected geometry in the inventory.

## 2026-12-31 · Fewer than half of the trimmed wheels stay balanced

Of 453 candidate sets, 207 passed geometry checks and all 207 had resolved spring calculations. Reversing the enumeration reproduced the full list. The best predicted peak for four cuts is 41.238 millidegrees, beyond the limit of 40. This estimate cannot eliminate a nomination. The actual measurements remain separate. All 17 tests passed on the Spark.

## 2026-12-31 · Verify the endpoints and the nine designers

All 20 codes produced distinct 136-token inputs from the same tokenizer and base revision used to train the published bounded policies. Verified the downloaded adapter manifest on the Spark and checked the pair of letter logits required for each marker. Twenty tests passed and the saved ballot test awaits the GPU. The ensemble uses the mean of the three scores for each marker, without access to the other cuts in the set.

## 2026-12-31 · Some atomic positions depend on preparation

The Spark finished both passes over Move 42 and reproduced the available fixed-angle measurements. Three of 64 poses missed the prepared clearance threshold. Of 61 valid prepared endpoints, 55 had a usable earlier result. All sites agreed within 0.001 Å on 42 pairs. The greatest difference was 0.427 Å, while no absolute force difference exceeded 0.01871 nN. The 36 checks passed.

## 2026-12-31 · Ten changed tokens moved 364 self-play choices

Replayed the four groups of 512 on the Spark in reverse order and recovered all 1,769,472 raw scores. Compared with their original choices the base changed 1,362, earlier league 257, supervised 111, uniform 387 and protected self-play 364. The simulation ran concurrently and finished during the pause. These actions were fixed before reviewing any alternative grades. Fifteen checks passed and two await grades.

## 2026-12-31 · Every trained designer retained the prior choices

On the Spark, both input and adapter orders reproduced the hidden state digest and all 400 logits. Each of the nine trained designers picked the same chain sets as the fixed prior at all four masses. All seven policies included path 15 in every choice. The 28 nominations map to 11 distinct wheels. The 21 selection and geometry tests passed. The nominations are fixed for all 88 signed tests.

## 2026-12-31 · All 98,304 one-tooth variants measured twice

Finished both traversal orders on the Spark. All 12,582,912 launch decisions at the 20 fs screen matched. These cover 48 replacements on each of 2,048 drawings. The second pass confirms reproducibility on the same machine. The original, fixed-challenge and reworded proposals have been published separately. All 23 screening and inventory checks passed.

## 2026-12-31 · Changing the starting shape erased every launch pass

At 81.5 Å and the original nominal setting, Move 42 went from 32 starts to none. All 1,024 integrations of the prepared shapes exceeded the 0.30 pitch limit during the first 672 ps. There were 246 early stops due to slip in that interval. The other 778 reached the interval boundary. No pose failed setup. Both passes reproduced the same records across 753,805,925 steps each and all 27 checks passed on the Spark. The comparison keeps the rotors rigid once motion begins.

## 2026-12-31 · The simple protected estimate beat the self-play correction

A strict repair had to gain a pass and keep all previous ones. Of 2,048 fresh gears the protected self-play ensemble repaired 152, the combined estimate 185. The 95% paired interval for the difference was negative, from −2.59 to −0.63 percentage points. On 970 drawings no single edit qualified. All 27 scoring checks passed on the Spark. The next measurements keep the original choices and compare the same starts at two smaller timesteps.

## 2026-12-31 · The repeating pattern kept the most starts

The local pair winner reached 71 robust starts compared with 69 for the earlier irregular pattern, but the repeating gear reached 81. At 1.25 fs the finalist supplied 0.323 eV more output per common start while spending 1.687 eV more input. The work fraction fell by 1.28 percentage points at both step sizes. Both traversals reproduced all 6,144 new runs outside the middle setting. All 24 checks passed on the Spark.

## 2026-12-31 · Check the force calculation before testing the lighter wheels

The Spark reproduced all seventeen earlier Move 42 states under the pinned LAMMPS build. The eleven distinct drawings on the sealed ballot passed the input checks. Each still needs the full set of signed loads and releases in both traversal orders.

## 2026-12-31 · A fixed challenge caught more damage

A single reverse moving torque challenge caught broken starts on 1,290 of 2,048 learned proposals. The learned tester predicted it first on every draft. Training against this distribution yielded 152 strict repairs against 150 from the fixed challenge. The paired interval covers zero.

## 2026-12-31 · Rewording the objective changed which repairs worked

A direct instruction to keep every pass changed 364 protected self-play proposals on 2,048 drafts. The league gained 21 wins and lost 21. Both instructions produced 152 strict repairs on the same published screen. The paired interval spans −0.63 to +0.63 percentage points.

## 2026-12-31 · Check all prepared contact records before release

Packaged 4,493,246 atom records for 238 rigid poses, 61 relaxed endpoints and four isolated controls. The CPU audit reproduced the complete archive, compared corresponding peak contacts and validated the 198,445,773 byte edition. All 88 focused tests passed on the Spark.

## 2026-12-31 · Grade 2,048 new AtomBench repair questions

The Spark replayed 50 recorded combinations of player and observation and recovered an exhaustive maximum of 1,078 successes from 98,304 alternatives. The current example gave the same scores and question digest with the checkout, 1.0.0 wheel and 1.0.0 zipapp. One supplied answer left all 2,047 missing decisions in the denominator. Preserve is a separate follow-up.

## 2026-12-31 · Separate changes in shape from changes in inertia

Registered six controls at the original separation and a 15-distance search with two angle rules on eight even positions of prepared Move 42. The primary test uses both directions on the eight odd positions with a single selected setting at both integration steps. A spacing change can only count as a repair under the original motion, support and energy limits.

## 2026-12-31 · Release Prepared Contacts for independent use

Published [Prepared Contacts](https://huggingface.co/datasets/nicktitterton/atompile/tree/prepared-contacts) as a research edition. The Spark downloaded all six public splits, rejoined the comparison with Peak Contacts, and rechecked 303 states containing 4,493,246 atom records. Streaming the examples and using the file reader both worked without credentials. The guide now covers 978 splits across 76 datasets. These results concern static contact forces and held positions.

## 2026-12-31 · Match the original driver moment after registration

A control at position 2 changed in the last bits when the new code computed inertia before rotating the driver. The historical code used the indexed coordinates. Restoring that order for every moment including both numerical controls reproduced all 32 reference histories on the Spark. The 54 focused tests passed. Two report checks await the measurements.

## 2026-12-31 · Replay every saved Neighbor Players decision

The Spark loaded the 12 released GPT-OSS-120B adapters and original model for both the observed and shifted reports. Two complete passes agreed with the saved 13,312 predictions and 688,128 raw scores. The model archive contains 50 files and 34,946,758 bytes. All 58 focused tests passed.

## 2026-12-31 · Fix the Neighbor Players cross-check before publication

The first index build mistakenly treated the model card as a dataset source because the filenames shared a prefix. The reader now compares all nine shared sources by role and continues to verify each card against its own package. Integration tests resolve an archive on either configured volume. The Spark passed 64 checks including the full staged Neighbor Players release. Three await later exports.

## 2026-12-31 · Use the proposed change to choose a revealing start

In a retrospective comparison of 98,304 edits, expected random detection was 4.41%. A substitution table identified 47,876 losses and a tuned margin-aware correction found 51,178. We used the 512 earlier training cases to fit and the public Preserve outcomes for development. Both calculations reproduced the same report. The Spark passed all 33 focused checks.

## 2026-12-31 · Plan a single inspection after each proposed repair

The 512 Launch training drafts and 2,048 public Preserve drawings will train the next players. Their evaluation excludes the earlier panels under rotation. The main comparison on 2,048 fresh drafts asks whether a self-play tester can find a broken launch in one check more often than the margin-aware ridge rule. The original 1.0.0 release stays fixed.

## 2026-12-31 · Freeze the 2,048 new inspection gears

The new parents and their 98,304 edits cover 100,352 distinct rotation classes, disjoint from the earlier Preserve set. Recreating the panel gave the same digest. The Spark passed 47 focused tests. Two archive checks await the new measurements. Only the original drawings can be evaluated at this stage.

## 2026-12-31 · Release Neighbor Players for independent use

Published [Neighbor Players](https://huggingface.co/nicktitterton/nanollm/tree/neighbor-players) as a research edition. The Spark downloaded all 12 adapters anonymously and checked every byte against the export receipt. The 25,600 recorded predictions across all policies match. The three training histories also reproduce. Two evaluations in opposite orders from the private originals reproduced the decisions and digit scores. The public catalogue passes on desktop and mobile widths.

## 2026-12-31 · Reconstruct the Centered Players archive

Rebuilt the training and repeated repair decisions for the three-attempt study. Both orders reproduced the stored 5,083 predictions and 262,752 action logits on the Spark. All 38 selected tests passed. Also corrected the Neighbor Players description above. The count of 25,600 includes held-out predictions from additional controls.

## 2026-12-31 · Hold out entire neighborhoods for the training estimates

Grouped 122,880 proposals by draft across eight folds. Two separate constructions reproduced the estimates used to train each player. Strict wins exist on 1,345 gears. Another 849 support the fallback target. The remaining 366 give no supervised designer loss. On the Spark 52 tests passed and two await new measurements.

## 2026-12-31 · Release Centered Players for independent use

Published [Centered Players](https://huggingface.co/nicktitterton/nanollm/tree/centered-players) as a research edition. The Spark fetched the public archive without credentials, matched the 56 manifest entries and reconstructed the optimizer traces, the aggregate results and the archived predictions. The guide checks passed for all 978 splits at desktop and phone widths. We keep this edition for comparison because the centered correction trailed the earlier method.

## 2026-12-31 · Fix the GPT-OSS inputs for every historical gear

Validated 40,960 query locations and 327,680 possible continuations in both group orders. All 2,560 training cases fit in 377 tokens before padding. An earlier separator merged across markers, so we replaced it before training.

## 2026-12-31 · Test the derivatives before training on the historical panels

The CPU preflight rebuilt the five prompt groups from the historical trials. In 67 passing tests we checked losses, stopped gradients, a matched control branch and a CPU reconstruction that rejects altered derivatives. Three checks await measurements or training. The new training run has no access to proposed repair outcomes from the fresh panel.

## 2026-12-31 · Test the full submission format on historical drawings

Used synthetic readouts and 2,048 historical drafts to rehearse the submission format and legality checks. All 3,342,336 nominations and 65,536 edits round-tripped. The Spark passed 74 tests with four deferred. The evaluation panel's alternative outcomes remain unmeasured.

## 2026-12-31 · Check the grader against published outcomes before the new repairs

With synthetic predictions the entire submission process recovered 95,775 damaging edits and 455,293 lost starts on the old Preserve panel. The separate recount reproduced the paired contrast, whole-gear bootstrap and cross-play matrix. The Spark passed 77 tests. Five require upcoming results.

## 2026-12-31 · Check the single-launch integrator against complete groups

At both timesteps and two openings, all 32 direct force trajectories agreed with earlier groups of eight starts. The two paths have a common digest a610fc2c8a4239632234a878b93ccecb5171c288c5d86252012c52f8c02f69a3. New direct checks must use exactly the nominated launches on the first two gears.

## 2026-12-31 · Fix the controller before reading the calibration results

The prepared-wheel trial keeps the spacing selected under a constant motor. To pass, the six-reading controller must sustain every one of the sixteen odd-position starts for three uninterrupted intervals at both steps. Register the clock, faster readings, angular errors and second wheel as separate diagnostics.

## 2026-12-31 · Check the controller across three intervals

The [prepared-drive controls](prepared-feedback.md#how-do-we-check-the-motor-handoff) on the Spark matched six constant-motor histories and four startup histories exactly. The first comparison includes three separate slips, one in each interval. The second includes Cut 33 with a 12 ps control period at 5 and 1.25 fs. The ten checks have digest `1f316539fc25a4d4be22b1579bfcfcbaff8c4decdff7150a6b5e5572be718169`. The focused checks passed 89 tests with four report-dependent skips. The choice of spacing and the two controller studies are still in progress. No test result on the selected assembly entered this implementation.

## 2026-12-31 · Rebuild the launch from its starting conditions

The [startup reader](sparse-feedback.md#follow-a-command-from-speed-to-work) separates real-time inputs, the applied command and later travel. On the Spark, converting models of the five rotors to tables recovered all 192 practice starts. The reader recovered all 960 prior command histories and reproduced their grades. The simulator recovered each complete trace for nine Cut 33 controls and three further starts, one per practice wheel. The reader and controller suite passed 76 tests with two pending results. Publication waits for both traversals of the sparse controllers.

## 2026-12-31 · Find out what the first choice missed

While the original nominations were repeating, set the question for the full 207-wheel set. Keep the 11 nominated drawings in their original comparison and reuse their checked measurements once. Freeze the complete path rankings from the same GPT-OSS-120B and spring scores before measuring the other 196 wheels. Compare the best signed count of four proposals to the prior and use exact sampling without replacement for a random reference.

## 2026-12-31 · A changed ranking with the same shortlist

All 64 first choices matched and the remaining 196 geometries and spring problems passed the input check. The Spark passed 55 tests with three still waiting for completed runs. In the group of 83 four-cut wheels, self-play moved 64 ranks relative to its prior. The first change came at 13. The two methods must tie on the best of four. Keep that comparison and the registered wider budgets unchanged.

## 2026-12-31 · No four-cut nomination passed all loads

All 185 saved states repeated in reverse order on the Spark. The 11 nominated wheels earned 62 of 88 signed passes and 81 credited returns. The 121,998.151 Da self-play choice passed six and returned eight times. Positive and negative 2–6 loads exceeded the twist limit. Keep one stopped job and one unresolved load in the count. The grade test fixture now supplies the registered load level and rejects a wrong level. The solver and scoring rule are unchanged. The combined tests passed 57 with just the expanded force panel pending.

## 2026-12-31 · An unresolved twist after one cut

Use the observed failure to motivate a separate loading path study. Keep the registered Four Cuts result fixed. The 122,196.375 Da drawing has seven signed passes and one unresolved force solve. Test all eight signs with two and five steps, together with Move 42, the self-play choice and the base wheel that stopped. Use the original unloaded state for every twist and displacement comparison.

## 2026-12-31 · Compare the proposed cuts in the wheel

The offline gallery reconstructs 207 candidate drawings and identifies the 11 named in the original comparison. Both browser paths verified the 453 viewer choices, load outcomes including the two incomplete solves, keyboard controls and downloadable records. The previous alignment, contact and pose replays still pass. The page makes no claim that a wheel ran under continuous load.

## 2026-12-31 · Start each inspection from a measured draft

The 2,048 new drawings have 215,818 working starts out of 262,144. Reversing the traversal reproduced their launch readings. All testers and designers will receive the same originals. The grading archive of edited gears remains separate.

## 2026-12-31 · Check the start and end points of each load path

The four single-step controls matched their published records including the failed solves. The new calculation always measures final twist relative to the original unloaded drawing. Intermediate steps cannot count as passing the full load.

## 2026-12-31 · Reproduce the reference wheel for All Cuts

All 17 records matched in a new calculation on the original four-cut self-play nomination. We will compare the other 196 balanced wheels against that fixed reference and keep their measured results separate from the original selection.

## 2026-12-31 · Open the cutting experiment offline

The [cutting gallery](https://github.com/NTitterton/atompile/releases/download/gallery-cuts-20261231/gallery.zip) includes all 453 combinations, the 11 original force tests with eight loads each and 207 exportable drawings. Downloading the ZIP and its checksum without credentials on the Spark matched both local builds from 69df5c0ca736e17e3ddff3d4fa3f40dcf9c78af4. The release remains a preview and the stable release still points to 1.0.0.

## 2026-12-31 · Ask one question about each proposed repair

The new AtomBench transfer questions cover 2,048 drafts and 98,304 possible edits. The project checkout and the two downloadable 1.0.0 Python archives reproduced both exports with the same digests in isolated runs on the Spark. The questions contain only the original readings.

## 2026-12-31 · Separate predicting a load from ranking a wheel

Eight Signs will use 704 archived signs at 88 combinations of wheel and torque, train a GPT-OSS-120B forecaster and inspector, and predict 1,568 tests on 196 new wheels. The primary comparison is probability error against fitted logistic regression. No outcomes from these 196 wheels have been collected yet.

## 2026-12-31 · Identify the force measurements available for training

The sign archive has 491 passes and 213 failures on the historical tests. Every one of the 196 test rows has estimates only. The Spark verified all original nominations and compared the logistic coefficients under a reversed training order. No new force files enter this stage.

## 2026-12-31 · Keep the eight forecasts independent of earlier answers

The 1,136 signed contexts are distinct. The Spark used the pinned GPT-OSS-120B tokenizer to check every 0 and 1 continuation and reversed the groups to reproduce the same receipt. The later queries see the estimates and earlier questions without any intervening decisions.

## 2026-12-31 · Check the adversarial probabilities before fitting

The 88 historical inputs and tokenizer revision passed the Spark preflight. Across supervision and both game branches, separate CPU calculations checked the two losses and score derivatives against the training implementation. The forecaster and inspector use independent adapters.

## 2026-12-31 · Recover sign probabilities in physical order

The Eight Signs reader puts probabilities back on the actual diameters before combining the four presentations. Synthetic tests recover the expected spring prior for a zero correction, put an inspector bias on the same physical sign in all views, and reject changed readouts or membership. The Spark has begun the first of two physical traversals.

## 2026-12-31 · Compare six readings with a clock and finer control

The six samples gave 28 of 32 starts on Move 42. A timed replay of a different gear gave 29. Both 2 and 3 ps updates passed all 96 paired launches. At 1 ps a reverse start missed the second-half travel threshold at both integration steps. The Spark reproduced all 2,112 additional trajectories and passed 61 focused tests.

## 2026-12-31 · Exercise the Eight Signs grader with synthetic labels

Before opening the new measurements we exercised the grade computation, calibration bins, sign alignment and one or four drawing budgets on synthetic outcomes. The frozen comparison covers every sign including failed solves. All 45 available checks passed, with three waiting for new artifacts.

## 2026-12-31 · Recover motor commands from 3,081 histories

The 25-file Startup Readings candidate includes 45,801 atoms, 3,072 measured launches and nine calibration runs. The data reader reconstructed all 519,168 practice intervals and checked every motor decision. The transferred copy has the same digest as the Spark build. The 78 related tests passed.

## 2026-12-31 · Compare work per unit mass on four gear pairs

Pinned [Common Drive](common-drive.md) before its placement search. Matched both intact atom and bond signatures to the original S8 and H16 drawings on the Spark. Give all four designs 39 placements and the same motor. Reserve odd positions from that search. Require all 16 of those launches at both time steps and higher work per kDa for a primary win. The 96-start spacing check and the fixed motor control are separate comparisons. The earlier motor results were available when choosing this test.

## 2026-12-31 · Release Startup Readings for independent use

Published [Startup Readings](https://huggingface.co/datasets/nicktitterton/atompile/tree/startup-readings) as a research edition. The Spark retrieved all nine splits without credentials and checked 3,072 practice attempts and nine controls. The 2,428 passes and 644 misses include 68,160 controller decisions. Reintegrating starts 0, 124 and 190 from downloaded atom coordinates recovered the complete records exactly, including the delayed feedback case. The release directory covers 72 research datasets and 26 model editions. All 96 release and table tests passed. The offline guide matched 2,149 estimates across 987 splits at both viewport widths.

## 2026-12-31 · Check the Common Drive solver

The two-picosecond and steady motor paths on the Spark reproduced the first windows of four signed reference starts, including two continued drives. Each result carries a digest of all steps in the controlled interval. Added separate accounting for simulation and command generation and a comparison using the uniform component of brake work to diagnose any gain from uneven speed. After adding the time step to a missing-seat test fixture, 100 tests passed and five await the new measurements.

## 2026-12-31 · Export questions for forecasting and inspection

[Eight Signs](eight-signs.md#try-eight-signs) offers 88 historical examples and four presentations of each of the 196 prospective test wheels. Missing answers cost the whole wheel. The source, released wheel and standalone grader produced identical exports for both roles on the Spark. Fourteen checks passed and one awaits the published grades. No new force measurements were used in the export or tests.

## 2026-12-31 · Reconstruct inspection drawings from two stock rotors

The Spark built the [tooth recipe](tooth-recipe.md) twice. A 28,401 byte index plus a 2,019,467 byte anonymous Gear Bodies download recovered exact element, Cartesian and bond records for all 133 references and 16 additional designs. The first reader assumed every carbon in both parts had four neighbors. The intact S8 lists 864 with three. Its exact stock hash now gates that exception. The sample file round trip matched, 31 tests passed and one awaits submitted decisions.

## 2026-12-31 · Separate the effects of coordinates and inertia

At 81.5 Å changing the moments preserved all 16 starts. Preparing just the follower lost every start. No prepared combination passed three intervals in the [spacing search](shaft-spacing.md#what-changed-when-the-parts-settled). The rule selected 79.5 Å and the nominal angle with five first-interval successes. The Spark repeated all 560 attempts, including controls. The 55 available tests passed and one awaits confirmation.

## 2026-12-31 · Recover the questions before the inspections

[Gear Inspections](one-inspection.md#inspect-a-gear-from-tables) reproduced both files of 2,048 prompts and all 2,560 training examples using just the inputs. The Spark checked that 125,440 historical drawings and 100,352 evaluation drawings shared no rotational class. The two stock parts and the cut table also reproduced the 32 historical probe outcomes. Thirty-four tests passed and six await new evidence.

## 2026-12-31 · Try both roles before scoring an inspection

The [inspection reader](one-inspection.md#try-the-inspection-players) separates the draft and starting report from the measured edits. Artificial scores reproduced the registered votes over all three phases and seeds, including when only one start was eligible. On the Spark the two tokenizers agreed on 128 continuations and fourteen grouped requests used the expected reports. The historical counts and 336 geometry coefficients survived serialization. Ninety-five tests passed. Nine await further evidence, including a complete model export.

## 2026-12-31 · Rotate all the options before grading

Two Spark traversals of the [six orders](six-orders.md) agreed on 387,072 scores. The 112,896 earlier scores were identical, including all 288 previously rotated prompts for each player. Sealed 28 files of 384 decisions by digest. The six views remain one question when grading.

## 2026-12-31 · Every forecast changed and the failure detector still missed a class

[Pooling all six orders](six-orders.md#did-the-model-recognize-both-outcomes) changed all 28 players from predicting failure on all 96 launches to predicting success on all 96. Balanced accuracy stayed at 50%. Sectors self-play scored 0.5690 on Exchange versus 0.5634 for supervision and 0.1745 for the base. All 28 tests passed on the Spark. The source, release wheel and standalone grader agreed on all 28 submissions. A separate check matched all 92 entries in the three tables to the report.

## 2026-12-31 · Inspect one forecast or download every call

The [offline score comparison](six-orders.md#follow-one-option-through-all-six-calls) shows the six letter assignments, logits, selected options and outcome for any of 384 questions. The first failed launch went from 3.6% assigned to passing to 96.1% after pooling. The Spark browser test checked all 196 player and event combinations, 13 screen widths and six exact prompt texts. The 28 downloads reproduced every sealed submission digest. No network calls were made by the page. Thirty-six Python checks passed.

## 2026-12-31 · Verify each balanced wheel before scoring it

The [24,178 byte recipe](all-cuts.md#rebuild-a-balanced-drawing) matched all 207 eligible followers using a public Gear Bodies download. The checks cover 2,090,413 atom records, bond order in the arrays and every original list of removed carbons. The Spark reproduced the recipe twice and read the NumPy example back without pickle. Seventeen tests passed. The new force outcomes remain sealed.

## 2026-12-31 · Build the Balanced Cuts reader before grading

The new [budget exercise](all-cuts.md#play-a-search-budget) keeps the 246 balance rejections separate from the 207 eligible drawings. The Spark round-tripped the input and historical Parquet tables, including all 3,312 ranking entries, 88 training examples and 185 recorded states of the 11 earlier wheels. All 1,568 model prompts matched the independent exporter. The reader recovered 238,336 synthetic binary32 readouts exactly. The new force labels remain closed. There were 64 passes and two pending tests. A Hub edition needs the final measurements and the signed prediction audit.

## 2026-12-31 · Check a single wheel against both Eight Signs blocks

The [Sign Players reader](eight-signs.md#try-the-sign-players) takes three physical inputs and reports eight probabilities, the expected number of passes and the inspector’s first choice. On the Spark all 196 individual encodings matched the two full token blocks. Three synthetic requests also encoded correctly. All 64 marker and digit checks agreed with a second tokenizer. Synthetic raw scores reproduced the batch grader exactly at both block boundaries. Closed-form checks allow rounding when averaging identical probabilities or exponentiating a log weight. There were 101 passes and five pending checks. This verifies the interface. Training, forecast accuracy and the Hub release are separate steps.

## 2026-12-31 · Verify the live action mask

Queried the downloaded Centered Players on the Spark with actions 9 and 11 available. Action 4 had the highest unrestricted score. The ensemble selected 9 after applying the mask. The [example](three-repairs.md#a-two-option-live-request) includes the request and input digest. These launch readings are synthetic. We did not count the decision as a successful repair.

## 2026-12-31 · Measure improvement in three exchanges

[Cut Walk](cut-walk.md) starts from each of the 196 new wheels and allows three one-path substitutions at exactly the same mass. The 79 lightest drawings form three connected groups. Only two of 249,466 paths run out of moves before the third swap. All 16 strategies gave identical paths and scores on synthetic labels when repeated in reverse order. The source, 1.0.0 wheel and zipapp matched on the clean export, observation and synthetic grader. The Spark passed 46 checks with one waiting for outcomes. The main test compares feedback with the same fixed self-play forecasts. Publish those inputs before opening any new force records.

## 2027-01-01 · Play Cut Walk from any of the 196 starts

[Practice](cut-walk.md#play-on-one-wheel) on the actual gallery coordinates with spring estimates alone. A player can reach six in-band estimates from zero in one swap, or in three. The Spark checked the 1,979,304 displayed atoms and ran 61 tests with one pending. Its offline browser checked 19 screen widths, 588 previews and 784 states against the host. All 196 exports formed a valid submission, and a separate download reproduced one of the two short walks. No new measured outcomes were used.

## 2027-01-01 · Test all 23 pages without a network

The [AtomBench section](../site/README.md#try-an-atombench-exercise) now links to Cut Walk, Guess the Torque and Six Orders. All 23 pages loaded from a fresh ZIP in the Spark browser. We followed each new link and made a choice. Both renderers replayed all 50 launch recordings. The default also checked the 28 coordinate downloads and 392 static grades. Sixty tests passed, including an exact check on the embedded observations and model scores after packaging. Earlier release downloads are unchanged.

## 2027-01-01 · Lock a comparison of the teeth beside a repair

The [development sweep](tooth-context.md#choose-a-setting-on-published-gears) improved the count from 51,178 to 53,291 detected regressions on 98,304 old proposals. Two independent counts on the Spark matched through all 30 combinations of offsets, smoothing and corrections. We chose adjacent teeth with a weight of eight. Freeze the rule, controls and paired analysis now. They will use the One Inspection panel. Twenty-four tests passed. Four await nominations and measurements.

## 2027-01-01 · Smaller increments left all 64 grades unchanged

Move 42 kept eight passes, chain 15 still lacked a resolved positive 3–7 load and the self-play selection missed the 2–6 limits. Stepping the positive 2–6 load on the base selection reached 48.602 millidegrees. Its release left a 0.1686 Å maximum displacement. The Spark reproduced 290 states in reverse trial order. The original one-jump results stand.

## 2027-01-01 · Only thirteen protected wins survived with a common gain

The Spark repeated 1,893,376 launches at 5 and 1.25 fs. Of the 152 self-play wins at 20 fs, thirteen kept all passes and recovered a common start at both finer steps. Another 39 edits qualified. The combined estimate scored 57 against 52. A second recount with sets agreed on all four methods. The two-draft direct comparison comes next.

## 2027-01-01 · Check the inspector and designer before testing new edits

The Spark trained three pairs per seed with supervision, fixed opponents and self-play. It spent 4,623 seconds in the training run. Two CPU passes reconstructed the objectives and score gradients over 122,880 training examples and 7,680 paired updates. The largest absolute discrepancies were below 7.2 × 10⁻¹⁵ and 7 × 10⁻¹⁸. Sixty-five tests passed. Seven await choices and new measurements.

## 2027-01-01 · Direct contacts reversed one apparent win

The first two drafts and seven edits gave 2,304 launches, each repeated on the Spark. No designer won at either direct timestep. At 5 fs the earlier centered league appeared to gain seven starts at no cost on the second draft. Direct integration lost starts 29 and 70. Launch 70 failed after the edit at 1.25 fs as well. The two-draft check cannot rank the players. All 46 focused tests passed.

## 2027-01-01 · Specify what counts as the same released wheel

Three positive loads on the same four-cut wheel left similar peak displacements and energies. Compare all 10,095 positions across the three released states, checking two opposite loads against the original zero. Keep the initial, full-load and released coordinates and forces for replay. The original state digests, drawing and library matched during preflight. Eighteen tests passed and one awaits recovery.

## 2027-01-01 · Rebuild the Preserve comparisons from the tables

The 37,446,753-byte research archive covers the 512 training gears, 2,048 new drafts, all 98,304 edits, 5,849,088 output scores and two finer checks. CPU replay on the Spark recovered the original wins, the instruction and challenger comparisons, the common gains and the 2,304 direct launches. The local copy matched all 50 files. Sixty-eight tests passed.

## 2027-01-01 · Download Preserve Repairs without a login

The [public research branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/preserve-repairs) now has an immutable copy and a CC BY 4.0 card retaining the CAD notice. The Spark checked both revisions, fetched the questions alone in 779,680 bytes and replayed all 23 splits from a fresh anonymous download without Torch. All three documented CPU commands worked. The combined index verifies 99 research archives, including 73 datasets. The offline guide covers 1,010 configuration and split combinations. All 97 checks passed.

## 2027-01-01 · Test the three solver changes separately

The estimate and self-play designer made 229 distinct winning edits on 219 drafts. Of those, 49 still won at 5 fs and 48 at 1.25 fs. The [comparison](repair-sensitivity.md) fixes eight combinations for all 448 drawings and requires the two historical endpoints to match. Compare losses, reversals and each setting’s average contribution over the six possible orders of changes. Seventeen tests passed and one needs both sweeps.

## 2027-01-01 · Eighty-two shifted sites form one bonded group

All five trajectories matched the stored state digests. The [three missed returns](load-steps.md#what-did-the-atom-positions-show) finished within 0.000000296 Å at each atom. Both controls returned to the initial state within 0.000000399 Å. A separate scalar and graph calculation found the same 86 displaced sites at 0.05 Å, 82 in one group. The public archive holds all 11 endpoint arrays and 14,931 drawing bonds. The Spark passed all 19 tests and ran the reader example.

## 2027-01-01 · What moved after the push?

The [offline gallery](../site/README.md#follow-one-tooth-after-release) loads eleven recorded states of the four-cut wheel. The ring marks the region with 86 shifts of at least 0.05 Å after all three positive loads. A fixed patch of 169 sites makes the opposite pushes comparable. Select an atom to find its neighbors and read bond lengths. Hydrogen 6046, the site with the largest displacement, attaches to carbon 3465 on the bond that lengthened most. This observation does not identify a cause.

Both browser renderers reproduced the original state bytes from CSV on the Spark. Tests covered 45 combinations of path, view and state, 21 widths, the wheel editor link and both controls. All 24 pages opened offline. The ZIP test initially lacked one study document in the isolated checkout and passed after adding that source file. Existing release downloads stay fixed.

## 2027-01-01 · Replay the second load from two known shapes

We registered [two starting arrays](second-rest.md) for the wheel missing chains 4, 7, 14 and 15. Recheck both without load and repeat every signed two-step trial from each. The first eight paths must match the earlier static study throughout. The main question is whether the shifted wheel returns to its own shape after every load. We will also compare the two ordinary pass counts.

Before any new solve, the scorer matched the four earlier two-step releases against their starting and shifted shapes on the Spark. The initial tests passed 29 checks. The test requiring the new result remains pending.

## 2027-01-01 · How much of the collection can I download?

The new [size report](../RELEASE.md#how-much-space-do-i-need) distinguishes the 2,404 source objects from the 36,028,913 selected frames, the 42.85 GB main edition, seven tagged adapters and later branches. The optional live check matched all 111 registered branches and 13 tags on the Spark through two anonymous requests. It checks references only. The sizes and saved receipts of all 2,404 local inputs matched the selected 2,268,438,651,571 bytes. We did not rehash those payloads this time. Of the original files, 2,357 have upstream Hugging Face links. The other sources account for 47 files.

The Spark passed 25 tests. The optional experiment download test needs all editions under the selected local roots and was skipped in this checkout.

## 2027-01-01 · Closer shafts recovered alignment on seven starts

At 79.5 Å seven of the 16 held-out Move 42 starts satisfied the phase limit at both resolutions. None passed the entire 2.016 ns run at either resolution. Each missed late speed and exceeded 8 nN at least once over the pair of runs. Two Spark traversals agreed on 384 launches apiece. The standard-library example reproduces the four motion fault counts from all 1,152 intervals, including faults after an earlier failure. The full comparison and example passed 60 tests.

## 2027-01-01 · Slide one gear along its shaft

The earlier 79.5 Å choice restored no complete start. The new test keeps the motor, brake, alignment and limit checks fixed. Search 153 combinations of separation and axial shift on the even positions of prepared Move 42. Publish the choice before testing the odd positions and Ring 94. The Spark repeated both directions at the old setting exactly in a control. The suite passed 72 checks with two waiting for new results. A small reference fixture also checks the sign of the shift at its own contact distance.

## 2027-01-01 · Only two repairs recovered a common start across nine settings

On the Spark both traversals agreed on 458,752 observations apiece. Among 229 accepted edits, changing only the grid overturned 169 wins and changing only the timestep overturned 181. Recomputing inertia changed 660 trace hashes and zero pass or reserve masks. Eight edits remained wins in the full factorial test. Only two held a common gain without losing a pass when the 1.25 fs check was included. Both designers had proposed them. A separate set-based tally recovered the grades and all three attributions. All 18 checks passed.

## 2027-01-01 · The shifted shape survived all eight releases

The wheel missing paths 4, 7, 14 and 15 improved from four to six static passes when started in the shifted shape. The two remaining failures returned accurately but exceeded 40 millidegrees. The original wheel shifted twice. Both idle controls stayed in their own shapes. Reversed traversal on the Spark matched 50 positions and force arrays, with 30 tests passing. Independent scalar calculations recovered the matched endpoints, twists and free force norms. The static comparison leaves thermal lifetime and behavior in motion open.

## 2027-01-01 · Check whether both designers recovered a specific launch

Drafts 244 and 1,739 each recovered start 3 without a loss under all nine estimates. Check that exact gain and every original start under both direct steps. Include all six other proposals that survived the eight controlled settings. The Spark reconstructed 16 drawings and all 512 launch groups from the sealed selection. The grader ran with previously recorded groups assigned for testing only. Fifty checks passed and one awaits new measurements.

## 2027-01-01 · A nearly stalled wheel exposed a difference in summation order

The [axial search](axial-search.md#rechecking-a-nearly-motionless-interval) halted on a reverse start that missed throughput. After checking the recorded energy calculation and the independently grouped sum, a repeat reproduced all six intervals and both failed starts exactly. Stored grades, thresholds, integration and the grid stay fixed. Restart calibration from the beginning. On the Spark 74 tests passed, including the 384 prior shaft-spacing cases, a one-bit change and a borderline disagreement. Two await the new archives.

## 2027-01-01 · Build a reader for the shaft comparison

Tested the [Shaft Trials reader](common-drive.md#reuse-the-matched-starts) on five parts and 256 original requests. An initial Arrow conversion rejected 134,400 steps. Both step counts now use 32 bits. The Spark reproduced the original Move 42 and Ring 94 startup records from the geometry and settings columns. All 60 available tests passed. Three checks await the new reports or archive. The reader ships first so the two stages of the comparison can be audited from the resulting tables.

## 2027-01-01 · What changed when we switched the readings?

The two Spark traversals matched all 7,208,960 raw scores. Switching only the neural observations changed 19,414 of 98,304 self-play checks and 452 of 2,048 edits. All 66 complete submissions matched across three ways to run AtomBench. The inspection suite passed 66 tests and skipped six pending later measurements or the archive. [Inspect the choices](one-inspection.md#do-the-readings-change-the-recommendations).

## 2027-01-01 · Do neighboring teeth change the inspection?

Both historical counting procedures reproduced the three reference policies and all eight sets of nominations. The nearest neighbors changed 41,981 checks for the ridge estimator and 39,703 for the self-play ensemble. These are disagreements only. All eight submissions matched with each of the three readers. The Spark passed 27 checks, with three awaiting measurements. [Read the comparison](tooth-context.md#how-much-does-the-choice-of-teeth-matter).

## 2027-01-01 · Trained a forecaster and inspector for eight loads

The Spark saved all 18 GPT-OSS-120B adapters. Independent CPU replay agreed within 1.8 × 10⁻¹⁵ on the metrics. With 88 historical outcomes the final training batches gave nearly equal Brier scores for self-play and fixed opponents. The 196 new wheels remain for evaluation. The suite passed 60 checks with three waiting for later stages. [See the training record](eight-signs.md#did-the-players-learn-the-historical-cases).

## 2027-01-01 · Fixed four placements for the longer drive trials

Reversed the 2,496 calibration attempts on the Spark. A separate reader and the Shaft Trials tables reproduced all 637 passes. The original H16 had one pass. At the same 81.5 Å setting the other three passed all 16. Move 42 passed every short start at five settings. The comparison suite passed 70 checks with two awaiting longer trials. [Try any of the 39 placements](common-drive.md#which-placements-survived-the-short-test).

## 2027-01-01 · Four gears and one brake in the gallery

Change the follower on the same shafts or inspect any of 2,496 simulated launches. The new [walkthrough](../site/README.md#compare-four-gears-on-the-same-shafts) gives examples where extra brake work earns zero credit. A separate check matched all 1,248 starting contact fields and all placed atoms to within 4 × 10⁻¹⁴ Å. Both renderers matched the CSV and four XYZ downloads across 20 viewports. All 25 pages loaded offline. The Spark passed 28 tests and skipped one awaiting longer drives. The existing downloadable ZIP is unchanged.

## 2027-01-01 · How much static torque at equal mass?

Four original nominations have the same 121,998.151 Da mass. [Compare](tested-torque.md) their highest tested levels with eight passes. One second resting state stays separate. The new reader matched 24 earlier graded paths. Fresh integrations reproduced both positive 2–6 controls at 1,070 pN nm. The Spark passed 29 tests with one waiting for the longer sweep. The lower torque trials will follow the published forecasts.

## 2027-01-01 · Forecasts for the 196 remaining balanced gears

The reverse traversal matched 238,336 raw scores. All 29 submissions round-tripped on the checkout, wheel and standalone AtomBench. The self-play and logistic forecasts cross 50% on opposite sides in 239 cases. The learned inspector puts its highest weight on 3–7 positive for 195 gears. These observations predate examination of any new force outcomes. The Spark passed 61 checks with two awaiting outcomes. [See the predictions](eight-signs.md#what-do-the-players-expect).

## 2027-01-01 · When could a measurement change the first move?

Published six probability tables and three rankings before reading the new force measurements. On 26 of the lightest 79 starting wheels, changing the hypothetical first report could change the first exchange. The other 53 take a fixed first step across all 256 reports. All 16 exercise and policy tests passed. [Try two examples](cut-walk.md#can-the-first-report-change-the-first-move).

## 2027-01-01 · How much attention varies across gears?

The self-play inspector puts an average 35.19% of its weight on the positive 3–7 load. A [secondary check](eight-signs.md#does-each-wheel-need-a-different-inspector) will compare with always picking that sign, averaging weights within mass and pairing every wheel with every inspector of that mass. Only earlier predictions enter the plan. The Spark passed 14 checks with two awaiting later outcomes.

## 2027-01-01 · How much torque would the forecaster promise?

[Torque Bids](torque-bids.md) holds back seven loads on four drawings seen at 1,070 pN nm. We fixed 224 signed forecasts to make, the bid rule and the comparison to logistic regression. The Spark reproduced all 16 historical contexts and checked all 112 new contexts with both next digits at each marker. Both question packets agreed across the source, wheel and AtomBench archive. The focused suite passed 128 tests with five awaiting results. Neither the training nor the new question record includes outcomes at these settings. Publish all bids before running new force paths. No chargeable compute.

## 2027-01-01 · Can we use the saved carbon more effectively?

[Restored Paths](restored-paths.md) keeps the Four Cuts mass and tests a new way to distribute material. We found 34,319 distinct proposals and recovered the 43 overlapping estimates for restoring carbon chains. Two Spark traversals of a 20-drawing preflight matched, with 11 rejected for imbalance and nine eligible. The tests passed 36 checks with one awaiting the complete inventory. We fixed the nomination budgets, signed load rules and baseline comparisons before the full geometry scan. No new load results informed this plan.

## 2027-01-01 · What will the restored path players see?

[The GPT-OSS runner](restored-paths.md#score-the-restored-paths) verified 97 prompt encodings of 136 tokens each and reproduced the original 20 token sequences on the Spark CPU. We checked the public Bounded Players files. The scorer requires exact historical logits for each removal before using new restoration scores. All ten control cases rejected changes of one float32 increment. Tests passed 72 checks with two awaiting the scan and nominations. The model predictions remain pending.

## 2027-01-01 · The same repairs on different bodies

[Paired Supports](paired-supports.md) assigns 710 layouts to the training pool and all 192 with removal 15 to a separate pool. Geometry and a hash rule determine which pairs have enough repairs in common. We fixed a three-seed supervised and self-play comparison, controls, a within-pair decision swap and a later 16-wheel force check. Synthetic pairing on the full unfiltered set and 25 tests passed. Two tests await the real inventory. Neither forecasts nor test margins are available yet.

## 2027-01-01 · Can the tokenizer read every support choice?

[Paired Supports](paired-supports.md#what-does-gpt-oss-read) uses a newline at the design marker after an equals sign merged with the response letter in preflight. All 16,000 legal continuations on 800 synthetic contexts matched, with the same token and position digests in reversed group order. The Spark tests passed 32 checks and skipped three awaiting real inputs.

## 2027-01-01 · Check the test on a known wheel

The restored gear runner recovered all 185 available states in the Four Cuts reference and repeated 17 of them from geometry through release on the Spark. All 17 matched. The simulator, audit and selection tests passed with 93 checks and three skips. The new load measurements wait for public choices.

## 2027-01-01 · Differentiate the two decisions independently

The CPU calculation agreed with Torch for supervision, fixed opponents and self-play on synthetic menus. We checked how a change of opponent changes each gradient and included missing solutions. The Spark ran 40 tests with three skips for pending data.

## 2027-01-01 · Test both training branches before opening the menus

A synthetic run on the Spark verified saving, reloading, restarting and rejecting damaged phase files. The optimizer and audit suite passed 53 tests with four pending data checks. The GPT-OSS tokenizer verified 56,320 legal continuations at the full design size with synthetic missing labels. The actual menus still depend on the geometry checks.

## 2027-01-01 · Reverse the order and restore the physical options

For a full-size synthetic test the Spark wrote and reread 291,840 simulated scores. Independent scalar arithmetic matched all 12,480 repair and load decisions made from the mock scores. The regression baseline also matched a dual calculation on a small example. The suite passed 64 checks with five skips pending the actual trials.

## 2027-01-01 · Check the denominator and swap calculation

One synthetic case needed a different repair on each drawing. Another had no solved repairs. In the full-size rehearsal the grader kept all 768 missing estimates and all 192 layouts. The suite passed 77 tests on the Spark with six skips for results still to come.

## 2027-01-01 · Specify the small force comparison before training

The nominal force panel shares the Restored Paths implementation. Every method sees the same two complete pairs, four restorations and eight signs. Synthetic tests caught changed masses, jobs, force status, option order and returns. The combined Spark suite passed 167 checks with nine pending data tests.

## 2027-01-01 · Check the ceiling on adapting to each drawing

Added the best common repair comparison from the research design before opening the held-out responses. The fast calculation matched an exhaustive search over the 16 possible pairs on synthetic examples. The Spark passed 78 checks with six pending results. The primary comparison remains unchanged.

## 2027-01-01 · Count two-bridge programs from the carbon graph

Two independent enumerations gave 2,424,022 combinations over the three mass budgets, including 1,772,033 at 121,998.151 Da before balance and clearance. In the individual-path pilot, 80 of 97 edits met full geometry checks and all 80 matched the bare carbon calculation. Keep the other 17 isolated responses only as analytical terms. The Spark passed 18 tests with one pending measurement. No eight-path stiffness or force results have been used.

## 2027-01-01 · Freeze the transfer game before reading training responses

The Two Bridges designer will combine contributions from 27 pairs of edits per test drawing. A full rehearsal on 34,319 programs used simulated labels. A direct derivative agreed with the gradient through all combinations to within 5.2e-11. Of the 1,686 prompts, at most 1,649 can appear on the training side. All three training stages and grouping checks passed on the Spark, 48 tests with two pending real inputs.

## 2027-01-01 · Verify shared model prompts

All 10,176 allowed continuations matched their token boundaries with synthetic responses in the input fields. Reversing the five context groups recovered the same receipts. The Spark passed 50 checks with three pending inputs.

## 2027-01-01 · Rehearse both branches of the bridge game

A synthetic rehearsal used all 34,319 candidate slots with a small projection, 20 supervised steps, 20 fixed and 20 league. Reloaded checkpoints reproduced the final scores. The largest absolute discrepancy in an output derivative was below 4.3 × 10⁻¹¹. These are checks of the implementation, with no GPT-OSS run or completed eight-edit drawing measured in this test.

## 2027-01-01 · Check both orders before ranking the new drawings

The archive retains 193,344 scores for the checkpoint and the 18 adapters, including unused outputs. The verifier checks the live passes against each other and the joined scores against the fit. A synthetic traversal exercised the complete file protocol and restart checks on the Spark. It produces no eight-path responses.

## 2027-01-01 · Reserve an independent set of 3,072 wheels

A full-size rehearsal on the Spark used synthetic interactions, model scores and outcomes. Both ranking chunk sizes gave identical results over all 2,424,022 programs. The first pass examined 14,000 distinct geometries. The second used the recorded geometry decisions. This checks the search and accounting only. No complete eight-path wheel has been solved.

## 2027-01-01 · Separate first proposals from eight-solve refinement

Registered the bridge spring screen, replay checks, independent set of 768 four-way questions and handoff to the signed force tests. Missing results and failed proposals retain a place. All measurement code was tested on synthetic scores and simulated files. Eight-path responses stay sealed pending public shortlists.

## 2027-01-01 · Keep first proposals separate from refined ones

The new runner checks fixture identity and assigns shared drawings to all nominating methods. A rehearsal compared both vacancy orders and fixture compatibility on six capped geometries spanning the three mass budgets, substituting the known parent stiffness for every eight-path response. Neither a new stiffness nor an AIREBO response was requested.

## 2027-01-01 · Package geometry separately from spring outcomes

The Support Repairs reader reconstructs eligible wheels from the two reference parts and records rejection reasons for other proposals. One rehearsal checked all 34,319 slots with synthetic verdicts and model scores through Parquet. A separate test matched the 97 registered edit paths to the base gear. The actual test labels remain sealed until the paired repair proposals are public.

## 2027-01-01 · Fix the matched repair questions

Two scans in opposite order on the Spark produced the sealed inventory. The question builder retained 380 training wheels and 160 test wheels. Independent checks found no repeated layouts, unequal menus or test labels in the training file. All 1,520 training options missed the spring target. Seventy-five pairs need different sites to maximize both margins. Keep the threshold and the registered ranking metric. No held-out outcomes were read.

## 2027-01-01 · Make the repair and challenge tasks portable

The checkout, the 1.0 wheel and the single-file AtomBench build produced identical question packets and mock scores on the Spark after locking 160 drawings. Each track offers 640 presentations. The public example needs no model runtime or spring labels. The focused tests passed 57 cases with three grades pending.

## 2027-01-01 · Record all support prompt boundaries

The Spark encoded 758,160 unpadded GPT-OSS tokens across both splits and reproduced all six groups in reverse order. Every answer extended its prompt by exactly one token. Thirty-five focused checks passed. Keep these counts separate from optimization steps and model decisions.

## 2027-01-01 · Try one wheel without revealing the test answers

Both indexed and standalone calls reproduced all 80 token boundaries for the first wheel on the Spark, with exact input checks across a block boundary. An isolated synthetic package of 18 adapters reproduced all 10,400 repair and diameter decisions across 160 wheels and 13 model policies. This verifies the reader, with no claim about trained scores. Focused tests passed 87 cases with three future artifacts pending.

## 2027-01-01 · Use one adapter for nine separate scores

Fixed question digests cover 9,024 calls. The checkout, published 1.0 wheel and zipapp produced identical saved answers and the same available grade using fixed demonstration actions. The bid driver passed a four-request pipe test. The Spark passed 90 focused tests and skipped four grades awaiting measurements. The adapter can save answers now and grade later. No external model call was made.

## 2027-01-01 · Count the starts that survive the handoff

On the 16 reserved Move 42 starts neither six speed readings nor constant torque qualified. The only first-interval pass changed from position 3 forward to position 11 reverse. Faster control gave one three-interval pass at 1.25 fs that missed the speed limit at 5 fs. Both traversals on the Spark matched across 768 attempts. The independent count confirmed the first and final grades for all arms. All 61 focused tests passed.

## 2027-01-01 · Read both speed histories with standard Python

The independent reader matches the initial states and recovers the five observed motion limits across 1,536 intervals. It reproduces the four summary rows and keeps the missed second interval visible after speed recovers. Eleven focused tests passed. The isolated CPU export matched the 1,536 expected records.

## 2027-01-01 · Rebuild the nine event packets from Parquet

An allowlist test rebuilt and audited the prompt tables on the Spark using ten input reports. All nine split hashes match the runner. The 15-file archive occupies 1,457,891 bytes and recreates 8,810,988 bytes of JSON Lines. All 34 targeted checks passed. The release contains no player selections, test labels or training targets.

## 2027-01-01 · Separate the questions from the graders

Event Prompts is a public work in progress. We downloaded all 15 files anonymously on the Spark and replayed 9,024 presentations across nine tasks. The documented torque example also worked with just one split and its provenance, 702,922 bytes. Its four prompts matched the event runner byte for byte. Another 63 tests passed. The research index now covers 74 supplemental datasets and 26 experimental model releases. All 5,995 indexed archive files total 21,077,651,791 bytes. These counts exclude the original 1.0 snapshots and upstream scientific source files.

## 2027-01-01 · Two cuts can soften the gear more than their sum

On the Spark, two traversals agreed for all 97 singles and 4,612 compatible edit pairs. Of those pairs, 202 changed the additive twist estimate by at least 0.1 percentage point on a diameter. A separate rational calculation recovered all 18,836 coefficients exactly. The two-cut case with the largest discrepancy failed balance. We have no simultaneous eight-path measurements at this stage. Nineteen tests passed.

## 2027-01-01 · Catch a rounding discrepancy on nearly stalled wheels

The first confirmation run stopped on the intact follower. The two evaluation orders differed by less than one floating-point spacing of the contact energy. A separate check now verifies the saved residual and both ratios exactly before auditing the equivalent expression used by the independent grader. A changed pass decision still stops the run. The 15 finished groups will be rerun from scratch under the new runner. Calibration, motion, limits and the measurement script used for the original archive stay fixed. Both affected 5 fs starts passed the new consistency checks. The Spark passed 78 tests and skipped two that require later publications.

## 2027-01-01 · Separate the tokenizer check from the search

The Spark verified all 1,696 encoded rows, including ten repeats at zero training weight. Both traversals tested every letter and digit continuation on its own prefix. All 1,686 distinct prompts describe pairs and avoid the full eight-edit responses. The test run passed 52 checks and skipped one that needs the earlier inventory.

## 2027-01-01 · Keep the full program inventory next to measured examples

The three lists of path indices took 1,064,425 compressed Parquet bytes in a Spark memory test. All 2,424,022 programs survived the round trip in order. An index supplies a possible drawing, and a separate table records geometry verdicts. The public study still needs its choices and measurements. The tests passed 69 checks with two deferred, then four archive checks with one deferred after adding the shared schema dependency.

## 2027-01-01 · Replay Preserve Players from the packaged weights

Both GPU traversals recovered 4,669,440 scores for 88,064 predictions using the frozen GPT-OSS-120B model and fifteen adapters on the Spark. The table audit covered 106,496 predictions when including the older centered comparisons. The model archive has 83 files and 66,367,788 bytes. The Spark passed 81 tests. One snapshot test awaits the public download.

## 2027-01-01 · The torque bids tie before measurement

Two GPT-OSS traversals gave identical raw scores. The self-play ensemble and logistic regression both bid 1,000 pN nm on Loss, Shared and Spring, abstaining on Original. The primary difference is necessarily zero. Forecasts still disagree on all 224 individual probabilities. The three AtomBench builds reproduced 44 submission files. The Spark passed 129 tests and skipped four awaiting independent measurements.

## 2027-01-01 · Verify a fresh download of all fifteen Preserve adapters

[Preserve Players](https://huggingface.co/nicktitterton/nanollm/tree/preserve-players) is public as a research branch. An anonymous download on the Spark verified every file of the 66,367,788-byte replay archive. The release and study tests passed 111 checks using a distinct search directory for the supplemental files. The original 1.0 downloads are unchanged.

## 2027-01-01 · A menu for comparing bridge designs

A new reader can compare up to 128 eight-path programs in one mass group using the stored readouts or the GPT-OSS checkpoint. On the Spark, 125 tests passed and nine await further results. A temporary 18-adapter archive recovered all 193,344 synthetic values. All five prompt groups reproduced their tokenizer digests. Mock subset inference agreed with complete tables and refused a changed value. Measured training, eight-edit ranking and physical results are still pending.

## 2027-01-01 · Nine prompt sets for the same checkpoints

Both pinned tokenizers reproduced 9,024 complete input strings and 6,308 representative single-token answer continuations per model on the Spark. Each code has a legal boundary, including four bid letters that merged after an equals sign in the draft. The comparison will measure how many strict wins a self-play vote gains or loses on Inspect Design. All nine response formats accepted synthetic submissions during normalization. Four test suites still awaited the outcomes needed for grading. The tests gave 109 passes and four waits for outcomes.

## 2027-01-01 · Archive each decision on the common prompts

The Spark reconstructed all 126,336 synthetic response rows in both block orders, including the three-seed votes. It validated all 24 layer layouts for the optional Inkling comparison and identified 28 earlier questions for its numerical check. The test suite gave 131 passes with nine checks deferred until the weights, predictions and outcomes are available. No new model score is claimed. Clarified that the earlier format test used response normalization.

## 2027-01-01 · Preserve exact submissions across math libraries

The direct model reader stores float64 vote probabilities alongside all their original logits. A test changed the local exponential result by one representable step and recovered identical submission bytes. A larger change failed. The comparison tool uses the original graders and independently checks strict wins as set inclusions on 128 launch states. Both synthetic traversals recovered 126,336 answers. The Spark gave 146 passes and ten skips pending training, predictions and locked results.

## 2027-01-01 · Eighteen players for the repair game

Fitted the two roles with supervision and both game branches for each of three GPT-OSS-120B seeds on the Spark. The readout audit covered 54,720 training presentations. All 57 targeted checks passed. The test answers remain sealed until we post the decisions.

## 2027-01-01 · All three ensembles chose the local repair

Self-play, supervision and fixed opponents made the same selections as the local gain rule on 160 wheels. The challengers disagreed on 35 of 640 directions. Checked all 243,200 GPU scores twice, recovered 10,400 votes independently, ran 69 tests and reproduced all 31 submissions in the source, wheel and portable benchmark. Test margins and independent force outcomes remain closed.

## 2027-01-01 · The spring estimate misses the target on every balanced restoration

The 10,859 balanced wheels all solved. The best predicted margin was −1.00223883 millidegrees. A separate calculation matched each score. The two published file hashes matched the pair recorded before the support game. All 37 focused tests passed. Keep the atomic force test separate.

## 2027-01-01 · A training set for the second bridge

The two builds matched on 10,859 single-restoration drawings, split into groups of four. Of 1,686 candidate interactions, 172 are absent from these drawings. Verified the inputs and the per-seed schedules with 53 checks before fitting or opening any eight-path answers.

## 2027-01-01 · Twelve wheels for the force test

Repeated all 1,940 GPT-OSS scores, checked the 16 full rankings independently and ran 74 tests. Self-play and the fixed opponent selected the same first wheel. Spring refinement of 32 self-play candidates selected the local rule’s first wheel. No force results on these new nominations entered the selection.

## 2027-01-01 · When the cuts change the best repair

The largest possible improvement from matching the repair to each wheel over the best common site was 0.01533 millidegrees per wheel on average. Ridge beat self-play by 0.02437 on mean margin with equal best-choice counts. Recalculated all 2,560 direction labels, all player outcomes and the paired interval independently. All 84 targeted tests passed.

## 2027-01-01 · Grade repair and challenge submissions

Bound the standalone grader to the questions, votes and verified targets. The three installations reproduced all 31 submissions and grades. The focused examples passed 58 tests, with sign forecasting and torque checks still awaiting independent outcomes.

## 2027-01-01 · A bit-exact compact Inkling reader

An eager allocator warmup and a signed-zero mismatch stopped two preliminary runs on the Spark. The revised path matched all 24,461,180,928 expert values and 168 earlier control logits twice. All 43 standard checks passed with the interpreter case reserved for a second test run. All seven interpreter checks then passed. The standard convolution fallback affects runtime.

## 2027-01-01 · Place eight carbons on paired wheels

The [repair gallery](../site/README.md) presents all 80 test pairs on their 10,095-atom drawings. Pick one of four sites on each side before revealing the signed stiffness limits. The comparison includes seven players. Pair 61 illustrates the largest observed benefit of different choices. This is public practice using spring estimates. The new force-field checks on selected drawings are separate.

On the Spark, 69 tests passed. An offline browser exported every one of the 640 drawings as XYZ and JSON and checked them against the geometry builder. The WebGL and fallback views also passed controls at 25 window sizes. The full gallery checks passed in the same environment.

## 2027-01-01 · An answer table separate from the question bank

The [Event Results reader](direct-events.md#compare-single-answers) compares two designers on exactly the same drafts. Its score table retains each task’s original units. The answer table includes the exact JSON replies, the launch masks for the chosen repairs and the failed starts caught by the inspector. A three-way vote can be reconstructed from the individual seeds.

On the Spark, 76 tests passed and one awaits both published submissions. A separate exercise filled all 126,336 response slots with synthetic answers, audited 126 score rows and checked 27,072 votes. The exercise used the real public prompts and synthetic outcomes. It measures no model’s performance.

## 2027-01-01 · One reconstruction routine for single and double repairs

The [offline gallery](../site/README.md) now uses the same site indexing, cap placement and bond order for one or two restorations. The show-edits control hides the two marker layers immediately on click. All 640 original drawings exported with their original atom and bond digests in the browser. The gallery passed 69 targeted tests and opened offline with both WebGL and the canvas fallback. Work on the two-restoration comparison continues separately.

## 2027-01-01 · Count the tests needed for a decision

[First Miss](first-miss.md) fixes a comparison of the existing self-play vote and the weakest spring margin. Count each signed attempt until a zero or a complete pass. Retain a second replay that pays for invalid attempts and continues. The primary panel has 196 drawings. Keep selected restoration cases separate. The Spark passed 80 checks, including the historical order search against all 40,320 permutations of a synthetic panel. Three checks await new measurements.

## 2027-01-01 · Seal the test order on every fresh wheel

The [plans](../reports/miss-orders.json) cover all 35 policies. Self-play and the margin rule choose the same first load on 193 of 196 wheels and the same complete order on 96. Two Spark traversals reproduced the schedule file. The combined tests passed 80 checks with three awaiting the forces.

## 2027-01-01 · Verify the same forecast reader on repaired wheels

The CPU extension reproduces the 45,472 original prediction and inspector values. A tokenizer check on 28 distinct six-path wheels and 36 public controls gave 256 contexts and 65,280 active tokens. The Spark verified all 18 adapter files. The combined tests passed 129 checks, with nine requiring additional reports. Keep the new force results sealed until the repair orders are public.

## 2027-01-01 · Open the First Miss challenge

The [portable example](first-miss.md#try-your-own-test-order) exports the 196 competition prompts and 88 historical examples separately. The source reader, the published 1.0 wheel and the ZIP application agreed on digests for both files and all 35 submissions. All 83 available checks passed, including both stopping rules on synthetic data. Four checks await the signed measurements.

## 2027-01-01 · Look for improvements outside the original paths

[Evolving Paths](evolving-paths.md) starts from the four original 121,998.151 Da nominations. A candidate must change a carbon outside all 525 sites in the original menu. Freeze two search methods, give them up to 32 full spring trials in each of 12 rounds, then let the forecasters pick from both histories. We chose the ten-bond mobile neighborhood after comparing ten local approximations on 36 historical exchanges. Its spring margin error averaged 0.656 millidegrees. All 59 available tests passed on the Spark. Three await additional records.

## 2027-01-01 · Freeze 256 proposals before evaluating their children

The [first round](evolving-paths.md#which-exchanges-can-the-first-round-use) has 280 geometrically valid exchanges on four starting wheels. Balance rejected 111 others. Of 128 field selections, 56 coincide with the shuffled policy from the same start. Two Spark processes reproduced the menus, calibration and proposed edits. The tests passed 61 checks, leaving the full ledger check pending.

## 2027-01-01 · Check model nominations on past queries

[The reader](evolving-paths.md#reproduce-the-nominations) can accept up to 56 distinct finalists. In a dry run with older inputs, the Spark checked the tokenizer over 65,280 active tokens, eighteen weight files and 9,728 control scores. The 42 available checks passed. Eight further checks require future measurements or proposals. The new candidates have yet to enter these tests.

## 2027-01-01 · Keep the failed load in the denominator

The [force grader](evolving-paths.md#repeat-the-service-test) reconstructed all 32 earlier signed results on the four starting wheels with the eligibility restriction disabled only in the historical test fixture. A test first expected 67 saved states. The stopped 26+ measurement supplied neither the loaded state nor a release. The corrected test checks both missing records, the total of 66 and all 32 decisions. The Spark passed 51 checks with six awaiting new reports.

## 2027-01-01 · Carbon Lineages reader

The Spark independently reconstructed all 256 published first-round visits. Every element, position, bond, cap count and center shift agreed with the search builder across 199 distinct structures. Practice tables used invented stiffness values to test empty menus, failed solves and shared contexts. A first fixture used unquantized inputs and was rejected. After applying the registered precision to that fixture, 109 tests passed and 14 awaited outstanding runs. The signed replay used earlier Four Cuts records only. The new archive awaits the actual search and force studies.

## 2027-01-01 · One stock wheel for successive exchanges

The shared reader accepts exact absent carbon indices and a last move while preserving the complete four-cut mass and termination checks in the builder. The Spark verified every browser geometry digest on 520 visits in a private practice gallery. The procedure disabled the spring solver and used synthetic scores. Regression checks covered 640 previous pairs of exports, the two-restoration controls in both rendering modes and 69 tests. The new lineage page awaits the real force tests.

## 2027-01-01 · Training on complete single-restoration drawings

The Spark finished the 18 adapters in 105 minutes. Across 180 paired updates on 488,520 groups, the CPU checked every reported objective and gradient. The largest gradient difference was `5.889e-11`. No eight-path response entered training or the audit.

## 2027-01-01 · Keep the load history with every bid

The Torque Levels reader checked all 24 prior paths on the Spark. The same wheel passed four trials from Original and six from Shifted at 1,070 pN nm. The starting coordinates differ by more than 0.01 Å at 1,228 of 10,095 atoms. A Parquet replay kept all 34,048 saved scores and the 32 public tasks byte for byte. It exercised the missing trials with deliberate stops only in memory. The Spark passed 137 tests and skipped five awaiting results. The new load levels have no outcomes in this checkpoint.

## 2027-01-01 · Which test would you run first?

The offline First Miss exercise includes all 196 verified drawings and 6,860 frozen orders without the new outcomes. Only three first choices differ between spring margin and the self-play ensemble. Chromium reproduced the 35 canonical submissions, saved and reloaded an edited order and checked all eight views, 23 viewport widths and 12 touch sizes. A separate in-memory fixture checked the stopping rule. The Spark passed 91 tests and skipped five pending results.

## 2027-01-01 · A second check on the Ring 94 launch

The drive comparison paused at position 0. We reproduced all 64 short starts twice on the Spark and evaluated both work calculations on each trajectory. Seventeen signed work values differed by at most 7.11 × 10⁻¹⁵ eV. All trajectories, acceptance decisions and credits agreed. The confirmation now checks the exact per-command record against a pinned short run. The 354 saved groups keep their original simulation identity and must pass both traversals. Calibration and scoring are unchanged.

## 2027-01-01 · From a raw archive to a smaller rebuild

An offline file picker now links the 2,404 originals to their retained frame counts, credits and byte totals. A user can export a selection for AtomPile and save the associated checksums and citations. The Spark rebuilt the page from the v1 inventory. All ten browser exports agreed with the CLI, including both incomplete sources and the exact 2,268,438,651,571-byte list. We tested 16 widths in light and dark mode with networking disabled and ran 34 focused tests. No upstream payload was mirrored.

## 2027-01-01 · Nineteen players agree with their own replay

The native GPT-OSS-120B scores and the 18 adapter readouts matched exactly on 1,696 contexts, including padding. The reverse run used the same Spark and rebuilt the frozen activations. The independent check and 69 focused tests passed. No complete eight-path response entered the ranking.

## 2027-01-01 · Plan a local dataset from the gallery

The offline gallery now reaches the original-file guide from the AtomPile section. The Spark checked 27 local pages and saved the four input names from the installed ZIP without fetching any raw data. All 12 relevant tests passed. The link check pins project URLs and preserves upstream attribution URLs. The existing tagged archives remain unchanged.

## 2027-01-01 · Two Bridges freezes its 3,164 drawings

All 17 rankings replayed across the 2,424,022 candidate programs. An independent enumeration checked the three catalog hashes, paths and choices on the selected wheels. Geometry checks rejected 11,646 imbalanced proposals and 369 with converging caps. At the lightest mass the three trained ensembles agree on their first valid choice. The pair estimate chose a different wheel from the same shortlist. All 75 tests passed before the first simultaneous spring measurement.

## 2027-01-01 · Two Bridges opens its independent sample

The 768 equal-mass design questions and 3,072 single-wheel challenge questions use the same set of geometries. Neither prompt file includes the simultaneous response. The exports, saved player choices and tests on synthetic responses matched under the checkout, the released wheel and the AtomBench archive. The focused suite passed 60 cases with four outcome checks pending.

## 2027-01-01 · Light Drive specifies when a wheel can qualify

Five searches can supply one 121,998.151 Da design each. Freeze each choice after its static comparison but before running it on the brake. A qualifying drawing must pass all eight signed loads and all 32 matching starts at both steps. We rebuilt four earlier drawings, replayed four historical start traces, regraded all 1,248 calibration groups and checked 64 physical inputs on one known wheel. The Spark passed 181 tests with seven outcome checks pending. The new static panels were still running when we registered this rule.

## 2027-01-01 · One Inspection compares the full launch masks

On 2,048 new drafts, all 98,304 one-tooth edits agreed across two traversals of 12,582,912 launches per pass on the Spark. The independent mask count found 2,333 strict improvements, 2,298 pure losses, 93,407 edits with gains and losses and 266 unchanged sets of working starts. All 67 available tests passed and five await later results. The players and neighbor controls were already public before measurement.

## 2027-01-01 · Two Bridges compares 768 equal-mass decisions

All 3,164 complete wheels resolved twice. On the independent sample self-play and the fixed-opponent control made the same choices and picked 728 winners. Ridge picked 736. Native scores consistently selected diameter 04, which was never the weakest on the sample. An independent check reproduced all 99 method and mass comparisons. The Spark passed 82 tests. The force study has 13 distinct drawings, including five at the lightest mass.

## 2027-01-01 · AtomBench replays the Two Bridges answers

Pin the spring answers for both roles and verify all 99 comparisons. The same exports and replays passed against source, wheel and zipapp in isolated Python sessions on the Spark. The focused suite passed 62 tests with two unrelated tasks still awaiting measurements.

## 2027-01-01 · First Miss fixes the repair questions

The three nomination lists have no overlap by carbon identity and do not duplicate any of the primary 196. Tokenization reproduced 256 contexts including the replay controls. The Spark passed 130 tests with eight pending. All 35 schedules must be recorded before opening any of the transfer force trials.

## 2027-01-01 · The trained tester trails the ridge baseline

Across all 98,304 edits self-play caught 48,935 regressions against 52,781 for the margin-aware ridge rule. Its deficit was 3.91 percentage points with a paired 95% interval of 3.63 to 4.19. The self-play designer made 193 strict repairs. A separate check on the Spark reproduced the counts for 66 submissions, 544 pairings and both bootstrap endpoints. All 68 available tests passed and four await later steps.

## 2027-01-01 · Immediate neighbors help on a fresh panel

Neighbor counts plus ridge found 55,308 regressions against 52,781 without the neighbor counts. The paired 95% interval for the gain spans 2.32 to 2.82 percentage points. The frozen self-play readout also improved with the new table. The original 66 submissions and all eight neighbor checks matched on source, wheel and zipapp. The two focused suites passed 5 and 28 tests with two short-step checks pending.

## 2027-01-01 · When the neighboring prompts change

The First Miss transfer pilot agreed across passes, then failed its historical comparison on 4,015 of 27,968 binary32 scores. All 575 first decisions agreed. Eight full orders changed. We kept the blind pilot and registered a second pass over the original 96-wheel block before opening any repair results. Both First Miss and Evolving Paths must preserve all new scores and reproduce the historical group exactly. The controls never vote. The Spark verified the pilot and all 23 shared prompt sets. The focused suite passed 149 checks with 14 awaiting later records.

## 2027-01-01 · Three starting wheels find one carbon pattern

All 3,072 spring solves reproduced on the reverse traversal. Strain-guided edits beat the shuffled margins at all four starts. Three branches reached the same wheel, the only one of 2,447 distinct drawings inside all eight estimated ranges. Its tightest margin is 0.0134 millidegrees. A separate replay recovered all carbon hashes and finalist lists. The Spark passed 62 search checks. Nomination and physical testing are separate.

## 2027-01-01 · Forty inputs for 43 evolving wheels

The Eight Signs representation merges one group of three and one pair of the Evolving Paths finalists. Keep every wheel eligible, run one forecast per distinct input and include the first 24 archived controls. The Spark independently reproduced the prompts, with 46 tests passing and four waiting for later records.

## 2027-01-01 · Cold Ring compares two whole-wheel searches

Reuse 225,792 earlier patterns after their tests are public. Seven recovered 24 starts from rest under torque, one more than the 119-start champion. None kept all the other starts. Fit the two counts separately, exclude 271,477 historical rotation classes and give both searches 4,096 new trials, 64 refinements and one direct candidate. The synthetic replay and supporting tests passed 81 checks, with three awaiting new receipts.

## 2027-01-01 · Weighting cold starts helped them at a cost

Fourfold cold weight shifted the best 1,024 development patterns from 18.97 to 19.52 mean cold starts. The other mean fell from 94.03 to 92.94. We locked the two fitted tables and a donor for the adaptive search before the new launch screens. A separate calculation rebuilt each development total and every final coefficient. The focused suite passed 82 tests with two awaiting later files.

## 2027-01-01 · Two independent lists share 1,524 drawings

Recreated every fitted score and rank-order tie in the first 2,048 candidates per arm. The rankings have 524 drawings each that the other list missed. The top pattern is the same. Three of the 512 possible donor hybrids are already present in the Cold list. The Spark passed 83 checks with one waiting for the two launch passes.

## 2027-01-01 · An independent check on the Cold Ring finalists

Rebuilt the 119 and 111 control runs and passed older measured trajectories through the new scorer. A shared winner keeps both tickets and must have the same forecasts on every start. The Spark passed 33 tests in the first check and 19 in a focused rerun. Only the forthcoming finalists and their new measurements remain to be checked.

## 2027-01-01 · First Miss · 41 repair drawings

Both GPT-OSS-120B player orders reproduced 116,736 historical scores in their original group and all 49,856 scores on new wheels from the pilot. Every full order passed independent permutation and probability checks. The self-play ensemble and the margin rule differ on the first test on two Two Bridges wheels and on the full order on 26 drawings. These predictions precede inspection of the signed repair trials. The [control report](../reports/sign-controls-miss.json) retains the mixed pilot discrepancies.

## 2027-01-01 · Five Brake Design · 23,040 control launches

The [two-tooth protocol](five-brake-design.md) requires efficient motion on the same start at all five brake settings. Across six prior drawings the coarse fields disagreed with direct calculations on 64 of 768 starts and the fine fields on 41. The fine estimate counted 431 passes against 430 direct. Opposite orders reproduced all binary64 measurements on the same Spark. These controls precede any new design panels. All 35 checks passed.

## 2027-01-01 · Five Brake Design · batch and response checks

On the Spark, three and six workers each reproduced the six control wheels in both directions. Every pass matched the reference digest for all 3,840 launches. The [batch runner](five-brake-design.md#make-the-three-panels) requires both evaluation ballots before starting either evaluation panel. There were 44 passing checks and two pending the Cold Ring results or new drawings.

## 2027-01-01 · Five Brake Design · two-player protocol

The [training design](brake-players.md) fixes three seeds, two branches from each supervised checkpoint and a paired test against the supervised ensemble. The opening inspector earns avoidable loss. The Spark checked all 16 markers against the pinned GPT-OSS tokenizer on synthetic questions. All 56 available checks passed, including independent gradients for the two roles and all training stages. Three checks await the drawings, tokens or training table. No new training or evaluation labels were used.

## 2027-01-01 · Evolving Paths · nominations before force tests

Seven methods on four starting wheels select [ten distinct drawings](evolving-paths.md#which-shapes-did-each-player-nominate). The fixed-opponent ensemble follows the spring margin while the self-play ensemble chooses alternatives on all four starts. All 72 rankings were independently recovered from the recorded probabilities and margins. The two runs agreed exactly, including the aligned historical controls. There were 156 passing checks and seven awaiting downstream results.

## 2027-01-01 · Five Brake Design · training and audit software

A CPU run on synthetic rewards exercised the [two-player training loop](brake-players.md#train-the-two-roles), saved all three phases, resumed them and verified the losses and gradients. Altering a digit score or a recorded derivative failed verification. The Spark passed 70 checks with four awaiting data. The registered model run will follow the new training measurements.

## 2027-01-01 · Five Brake Design · precommitment

The [response reader](brake-players.md#commit-the-proposed-machines-before-testing) requires a full replay of training-group logits and two opposite traversals of the test questions. Synthetic scores exercised all 2,520 prompts, both policies and the nomination tie breaks. The Spark reproduced the original single-tensor file digests from the raw scores. There were 77 passing checks and five awaiting published records. No new design outcomes or choices entered this check.

## 2027-01-01 · Five Brake Design · test arithmetic

The [evaluation procedure](brake-players.md#read-the-test-result) counts tied best actions, matches the four examples within each site pair in every resample and checks which openings reveal avoidable loss. Synthetic fixtures covered both a known ranking and a complete draw. There were 82 passing checks and six pending measurements or fitted players.

## 2027-01-01 · Five Brake Design · engineering selection

The [two-resolution check](five-brake-design.md#separate-a-learned-choice-from-a-search) accepts only 24 double changes for the search entry. It preserves the learned proposal even if it abstains or another drawing scores better. Tests included a different winner on intersecting starts and a shared winner needing only one direct run. The Spark passed 87 checks and skipped seven awaiting later records.

## 2027-01-01 · Five Brake Design · direct comparison

The [direct grader](five-brake-design.md#test-motion-directly) checked all 1,280 stored reference launches and compared the previous five candidates. An initial diagnostic passed single-resolution starts to a routine that requires success at both resolutions. We isolated that calculation, added a regression and repeated the check. The 119-start wheel trailed the repeating wheel on shared uniform delivery by 1.91 percentage points. The Spark passed 109 checks and skipped ten pending new runs.

## 2027-01-01 · Fourteen wheels clear 120 starts on the two fine grids

Both traversals of 1,081,344 launches agreed. Among the 64 finalists per search, Cold had 14 paired estimates of 120 while Equal peaked at 119. The replay recovered both full shortlists from the archived masks. Fix `3222010133011131` and `3300101033222033` for direct testing at the original 925 pN nm. The 84 checks passed on the Spark.

## 2027-01-01 · Separate new designs from the repeating-wheel transfer test

The 1,920 training and 480 random test drawings have no completion in common with one another or the earlier 278,078 rotation classes. Repeating designs cover 73 classes, including 54 already in the motion records. A second enumeration confirmed all 120 site pairs and all three inventories. The Spark passed 46 checks.

## 2027-01-01 · Try 600 two-cut questions with standard Python

The standalone example reads just the drawing receipt to export four question files. In a bare Python environment the Spark validated all 1,200 example responses. A synthetic panel reproduced 17 designer and 36 head-to-head scores. Of 37 focused checks 33 passed and four await measurements or choices.

## 2027-01-01 · Check all marker positions on the actual 2,520 drawings

The forward and reverse tokenizer passes produced identical groups. At every marker, appending a 0 or a 1 preserved the entire token prefix. Verified all eight group digests against the published drawing order. The Spark passed 58 tests with the training matrix still pending.

## 2027-01-01 · Reconstruct the reference gear and the two-cut payoff tables

The CPU reader rebuilt the reference driver and follower with the same atom and bond digests as Cut Loads. Recovered all 1,280 original contact records through Parquet. The 1,082 passing launches leave 81 starts that passed at all five loads on both grids. The Spark passed 141 checks. Ten depend on further experiments. The data release awaits the new measurements and model submissions.

## 2027-01-01 · Every restored wheel failed in both directions across sectors 2 and 6

The two traversals agreed on all 204 states. AIREBO resolved all 96 loads. Of those, 67 passed, 28 twisted too far but returned and one also failed to return. Self-play achieved six of eight, tying the local rule. Of the eight wheels with six passes, the supervised choice had the smallest maximum twist. All 96 focused tests passed on the Spark.

## 2027-01-01 · Register the Restored Paths entry before the drive test

Among 12 candidates at 121,998.151 Da, `restore-09-10-15-17-19-44` led the signed test ranking with 6 of eight directions passing. It returned on release in all eight cases. Two twists exceeded the upper limit. It remains in the motion comparison but cannot earn a joint pass.

## 2027-01-01 · Check the brake-player packaging and single-drawing inference

In temporary memory on the Spark, assembled 18 synthetic adapters and recovered all 1,532,160 synthetic logits through the archive layout. The real tokenizer agreed on 1,280 digit continuations across all three final batches. The custom drawing test also ran through tokenization. The focused suite passed 64 tests with eight pending. These are software checks. Training, release and fresh GPU inference with the new weights remain separate.

## 2027-01-01 · Check every Two Cuts geometry in the browser

The two ungraded panels contain 9,600 answer slots across 8,809 distinct wheels. Each tip retains one of four carbon pairs. The 788,914-byte [geometry table](../reports/gallery-two-cuts.json) includes the original coordinates, both cut stages and the exact hydrogen cap positions. The Spark [browser check](../reports/gallery-two-cuts-check.json) visited every distinct wheel twice. All element, position and bond signatures matched the CPU builder. All 42 focused tests passed. Nominal openings precede seating under load. This check consumes no new motion outcomes.

## 2027-01-01 · Offer the Two Cuts questions in the offline gallery

Complete the tips of two teeth or challenge an unknown design at one opening. The [editor](../site/README.md#two-cuts-five-brakes) keeps four answer sheets separate, supports draft recovery and exports full JSONL submissions. On the Spark both WebGL and the fallback renderer matched the command-line validator on all 1,200 answers and the atom builder for three exported assemblies. The tests checked 11 widths down to 320 pixels, plus 51 focused tests and the full 28-page offline gallery. The gallery has no access to held-out grades.

## 2027-01-01 · Connect static tests to launch settings

[Light Machines](light-drive.md#rebuild-all-126-gears) will retain 126 equal-mass candidates, 1,008 static directions and 224 paired starts including two controls. The Spark dry run checked 12 Restored Paths drawings, 96 signed results and all 192 nominal requests for the selected pair and controls through Parquet. Across those 96 checks, 67 passed, 28 twisted too far and one missed recovery. The focused suite passed 200 tests with seven awaiting later data. A complete archive requires all launch and force panels.

## 2027-01-01 · Slide the prepared follower along its shaft

At 80.25 Å with a −5 Å axial offset, six of the 16 even starts passed every interval. All six went forward. Only 35 of 153 placements had any sustained passes. The [calibration](axial-search.md#which-placement-did-the-even-positions-select) reproduced 144 earlier controls. Both Spark traversals matched across 905,973,612 integration steps each. Regrading the three archives gave the same 153 ranks. The focused tests passed 75 checks with one awaiting confirmation.

## 2027-01-01 · Check placement sensitivity without a solver

The [reader](../examples/assembly/README.md#do-the-same-starts-work-nearby) checks 153 placements from the calibration report. Of 119 groups with center distance varied by ±0.25 Å, only three shared even one passing start. None of 96 complete rectangles shared one. The Spark reproduced the map, a single placement and all 2,448 rows with site packages disabled. The focused tests passed 86 checks with one awaiting the confirmation data.

## 2027-01-01 · Compare the spring and force-field results on 16 repairs

Of 128 signed tests, 60 passed. That includes all 25 inside the estimated band and 35 outside. [No gear passed more than four](paired-supports.md#did-any-repaired-wheel-pass-the-eight-force-tests). All 16 design policies scored 14 of 32 signed choices. The Spark reproduced 268 states in reverse order and passed all 177 checks. A separate grader matched the signed tests and both roles for all 31 policies.

## 2027-01-01 · Register the Paired Supports entry before the drive test

Among 16 candidates at 121,998.151 Da, `restore-00-03-04-10-15-41` led the signed test ranking with 4 of eight directions passing. This was the only candidate to recover safely on all eight tests. Four twists exceeded 40 millidegrees. The drive test still counts every start and this gear cannot earn a joint pass.

## 2027-01-01 · Reconstruct the Support Repairs dataset before release

The Spark rebuilt 34,319 programs, including 10,859 eligible wheels. It checked 1,280 rotated questions, 243,200 model readouts, 4,960 decisions and 224 signed force tests on 28 distinct wheels. Both archive audits matched. The 42 files occupy 5,970,988 bytes. The focused tests passed 178 checks with one awaiting the model replay.

## 2027-01-01 · Release Support Repairs and replay the public tables

The [research branch](https://huggingface.co/datasets/nicktitterton/atompile/tree/support-repairs) includes 21 table splits. The Spark retrieved questions and geometry separately without a token, checked all 1,280 prompts, then reloaded the full set and reproduced the summary. The updated index verifies 6,120 files. All 207 available checks passed with one awaiting the adapter replay. The pinned release and earlier experiments are unchanged.

## 2027-01-01 · Run the Restored Paths nominee under feedback

The [selected Restored Paths wheel](../reports/light-drive-restored.json) passed 6 of eight static tests. Of 32 signed cold starts, 32 passed the first interval and 32 passed all three on both integration grids. The grids disagreed on 0 starts. Mean credited brake work was 38.166 eV per 672 ps interval. The original integrator independently reproduced the 403,200-step forward run from position zero at 5 fs. Excess twist on two static loads still rules this gear out.

## 2027-01-01 · Compare the two-bridge force tests at three masses

[None of the 13 distinct wheels](two-bridges.md#did-any-of-the-two-bridge-wheels-qualify) passed all eight directions. The primary self-play wheel passed five, with two missed returns. The two eight-solve searches chose a wheel that returned every time but passed four. The Spark repeated 219 states and passed 99 tests. Recomputing all 30 nominations gave the same signed scores.

## 2027-01-01 · Register the Two Bridges entry before the drive test

Among 5 candidates at 121,998.151 Da, `b24-1395407` led the signed test ranking with 5 of eight directions passing. The strain energy rule picked this program. Its seven safe returns broke a tie with the trained designers’ first proposal, which had six. One load was unresolved and two exceeded the twist limit.

## 2027-01-01 · Package all two-bridge programs and measured subsets

Both Spark audits reconstructed 2,424,022 programs, 4,709 individual and paired estimates, 193,344 learned scores, 3,164 full spring solves and 104 signed force tests. All 36 files occupy 8,276,907 bytes. A short program entry records the paths. The archive includes the original reference parts for rebuilding the geometries. The 106 available tests passed with one awaiting the adapter release.

## 2027-01-01 · Inspect the two paths that act together

The [gallery](../site/README.md#six-cuts-two-bridges) compares all 30 nominations, 13 distinct drawings and eight directions per nomination. The browser reproduced all 240 views, checked the downloadable coordinates and bonds for every drawing, and opened all 29 pages offline. At 121,998.151 Da the league's choice cleared five tests. Another wheel cleared four, twisted less under its worst load and returned every time. Neither qualified.

## 2027-01-01 · Check the paired comparisons before scoring the players

The [reader](../scripts/workshop/model_board.py) replays the nine event scores for each submission and matches choices by the same starting drawing. On the two design tasks it records how often each player alone found a passing launch. A browser rehearsal used test values, checked 392 paired comparisons at 12 widths, and read the exports back. No experimental scores appear in this rehearsal.

## 2027-01-01 · Check the evolved supports on all eight signed loads

Both traversals reproduced 168 stored states and an independent calculation recovered all 28 ticket scores. [Every nominee](evolving-paths.md#did-the-evolving-wheels-pass-the-force-test) missed both signs on diameter 2–6. Self-play passed 21/32 tests versus 24/32 for the spring rule. Three starts shared the same two drawings and the same lost check. The wheel with the smallest miss reached 40.452 millidegrees.

## 2027-01-01 · Rebuild a two-bridge wheel from Hugging Face

[Bridge Search](https://huggingface.co/datasets/nicktitterton/atompile/tree/bridge-search) includes all 2,424,022 edit programs. An anonymous check recovered the two public snapshots, reconstructed sample gears and reproduced the table audit for all 13 force nominees. With these tables the research index now covers 76 datasets and 27 model releases.

## 2027-01-01 · Register the Evolving Paths entry before the drive test

Among 10 candidates at 121,998.151 Da, `grown-032` led the signed test ranking with 6 of eight directions passing. Four wheels tied on passes and returns. The smallest miss was 0.45207 millidegrees on 26+. It remains a failure on the static criterion even if this gear completes every launch.

## 2027-01-01 · Reconstruct a wheel from its carbon exchanges

[Carbon Lineages](evolving-paths.md#retrace-an-exchange) includes every visit by both searches. The Spark replayed the beam and ticket choices and recovered the force test grades twice. Both checks found 2,447 distinct descendants, 43 finalists and 10 wheels with force tests.

## 2027-01-01 · Replay the 63 adapters and frozen model on public questions

[Both traversals](direct-events.md#which-gpt-oss-decisions-changed) matched 380 full score digests, including all 128 launch logits for each proposed inspection. The response files retain the three relevant scores per inspection. All 13 submissions made identical direct torque bids. Their simulated grades follow separately.

## 2027-01-01 · Follow a carbon chain through the search

[A wheel evolves](../site/README.md#a-wheel-evolves) links every proposal to the drawing it came from. Inspect the last exchange, follow a different branch and compare the signed tests with the spring forecasts. The browser recovered all 3,072 visits on both renderers, checked all 28 nominations and opened the 30 pages of the portable gallery offline.

## 2027-01-01 · Replay a wheel from the public edition

The anonymous [Carbon Lineages](https://huggingface.co/datasets/nicktitterton/atompile/tree/carbon-lineages) download reconstructed a descendant from each of the eight searches. We replayed the full public table set, checked the exact archive and updated the index to 77 datasets and 27 model editions, 6,197 files in total.

## 2027-01-01 · Measure the value of a nearby calibration

The [Split Paths plan](split-paths.md) starts with all four evolved wheels that passed six loads. We found 1,880 geometrically admissible moves across three lower mass levels. Give the nearest measurement and the original calibration access to the same solved wheels. Compare both final choices with an early stop. No new spring or load outcome entered the design.

## 2027-01-01 · Count repeated shapes across the split menus

The [1,880 admitted edits](split-paths.md#where-does-the-extra-bond-come-from) represent 1,700 distinct drawings. Both menu orders agreed. An independent reconstruction verified all deleted-site hashes. One rejected edit violated both the balance and new-site rules and counts only once.

## 2027-01-01 · Check the signed force protocol on known wheels

The [Split Paths grader](split-paths.md#recheck-the-signed-loads) reproduced all 80 historical reference forecasts. The tests cover missing and repeated nominations, solver stops, failed recovery and the tie breaks that choose a single wheel for the motion trial.

## 2027-01-01 · Replay the support decisions from exported weights

The Spark loaded the [Support Players](paired-supports.md#try-the-support-players) from the model package and reproduced all 243,200 archived logits on two GPU runs. The 640 queries use the public held-out wheels with four presentation orders. The model and data have separate manifests.

## 2027-01-01 · Keep the 120th start under direct contact

[Cold Ring](cold-ring.md#does-the-120th-start-survive-direct-contacts) passed 120 at both time steps and gained 1.94 pN nm over 118 common passes with the earlier winner. The second finalist passed 118. The Spark repeated all 512 new trajectories and an independent check recovered every paired gain and loss.

## 2027-01-01 · Exercise the model archive even on split storage

Three adapter tests used only the default experiment directory. They now use the same secondary storage lookup as the bridge and brake players. The Spark replayed the saved Support Players example with the snapshot on a separate volume. The sign and inspection GPU receipts are still pending.

## 2027-01-01 · Recover all eighteen support policies without credentials

The [support-players branch](https://huggingface.co/nicktitterton/nanollm/tree/support-players) includes separate GPT-OSS-120B designers and challengers. A fresh anonymous download verified the model manifest. The research index now covers 28 model editions and 77 additional datasets. The archived package is 25,276,445 bytes.

## 2027-01-01 · Follow the 120 starts across five brakes

Compare Cold to the earlier 119-start wheel on all five settings. The middle brake and the controls are known. The reader reproduced the 71 and 81 complete starts of the control wheels before we ran the four additional settings. Report both gained and lost launches, then compare work on the same starts.

## 2027-01-01 · Run the Paired Supports nominee under feedback

The [selected Paired Supports wheel](../reports/light-drive-paired.json) passed 4 of eight static tests. Of 32 signed cold starts, 32 passed the first interval and 32 passed all three on both integration grids. The grids disagreed on 0 starts. All loads returned on release. Both signs on diameters 2–6 and 3–7 exceeded 40 millidegrees, with a maximum of 41.16608. The two orders agreed on all 64 trajectories. The archive reader also reproduced all 192 intervals and the native solver matched a saved forward start from opening 0.

## 2027-01-01 · Keep the original controls for Split Drive

The [Split Paths follow-up](split-paths.md#does-the-split-wheel-still-turn-under-feedback) uses the published static selection rule. Include each parent that nominated the finalist and reuse the existing Light Drive run for grown-032. The Spark reproduced all four native controls. The four starting structures share the same swept dimensions. The split search was still running when we fixed this test.

## 2027-01-01 · Run the Two Bridges nominee under feedback

The [selected Two Bridges wheel](../reports/light-drive-bridges.json) passed 5 of eight static tests. Of 32 signed cold starts, 32 passed the first interval and 32 passed all three on both integration grids. The grids disagreed on 0 starts. Both twists along 2–6 exceeded 41 millidegrees. One 3–7 measurement was unresolved and counted as a miss. Replaying the 192 intervals from the stored trials and integrating the first forward trajectory again gave the original results.

## 2027-01-01 · One test rejected all 41 repair drawings

The history-only schedule starts with the positive load across sectors 2 and 6. We independently recovered all 328 force labels and checked the costs of 35 schedules with and without stopping on invalid loads. Self-play tied the spring margin on every drawing. Logistic regression had the best Brier score on all three panels.

## 2027-01-01 · Run the Evolving Paths nominee under feedback

The [selected Evolving Paths wheel](../reports/light-drive-evolved.json) passed 6 of eight static tests. Of 32 signed cold starts, 32 passed the first interval and 31 passed all three on both integration grids. The grids disagreed on 0 starts. Both static misses came on diameter 2–6. In forward motion from opening 1, the follower slowed below the 90% minimum in the last half of the third interval. The two time steps gave 89.9185% and 89.9190%. A single interval would have missed this failure.

## 2027-01-01 · Reproduce the Two Bridges players from the package

The Spark rebuilt the five shared prefixes for [Two Bridges](two-bridges.md) twice from the pinned GPT-OSS-120B checkpoint. Each traversal reproduced 193,344 scores across 1,696 inputs and 19 players. The archive includes eighteen adapters, the frozen model reference and the example inputs.

## 2027-01-01 · Share all eighteen Two Bridges adapters

The Spark downloaded all 53 files of [Bridge Players](https://huggingface.co/nicktitterton/nanollm/tree/bridge-players) without credentials and verified the package digest. The 25,940,285 bytes include the decision example and raw scores. All 136 archive and release checks passed.

## 2027-01-01 · Find the only complete pass among 207 balanced cuts

Self-play and the prior both chose the closest four-cut gear first. It passed six signed loads. All 201 wheels with at least two cuts missed both loads across sectors 2 and 6. The [only full pass](all-cuts.md#which-cuts-worked) weighed 196.375 Da too much. The two Spark traversals matched all 3,332 fresh state records.

## 2027-01-01 · Register the All Cuts entry before the drive test

Among 83 candidates at 121,998.151 Da, `four-09-10-15-19` led the signed test ranking with 6 of eight directions passing. It returned after all eight loads. The two twists outside the band were 40.30639 and 40.29562 millidegrees on diameter 2–6. With no static qualifiers across the five panels, the motion tests can still tell us whether a static miss predicts a difficult start.

## 2027-01-01 · Find the gap between predicting loads and choosing a wheel

The [signed load results](eight-signs.md#which-predictions-held-up) favor logistic regression on 178 of the 196 wheels. Self-play improved over the original GPT-OSS model but lost to fixed opponents in every seed. A separate calculation recovered the scores, load and mass breakdowns, paired differences and inspector rewards from the earlier published probabilities and force records.

## 2027-01-01 · Score the public Eight Signs submissions

The [practice grader](eight-signs.md#try-eight-signs) now pins the forecasts, signed loads and results. All 29 submissions gave identical scores with the checkout, released wheel and AtomBench archive. All 15 example tests passed.

## 2027-01-01 · Check whether the inspector needs the drawing

[Sharing the inspection weights](eight-signs.md#did-adapting-the-inspection-help) over wheels at the same mass raised the error found from 0.232005 to 0.233481. The fixed positive twist on diameter 3–7 found more error than the self-play favorite. The Spark replayed all pairings at equal mass.

## 2027-01-01 · Measure the value of feedback during three swaps

The [three-swap results](cut-walk.md#did-feedback-help) give the self-play forecaster a net gain of one signed pass over 79 light starts when it uses the available readings. An independent enumeration from the cut sets recovered the 1,027 exchanges, 249,466 paths and exact random expectations. The geometry prior had the highest submitted total in the lightest group.

## 2027-01-01 · Make all 207 measured cut drawings reproducible

The [Balanced Cuts archive](all-cuts.md#play-a-search-budget) recovers 2,090,413 follower atom sites across 207 drawings, 3,517 measured states and 3,312 ranks. Both Spark reads reproduced the 1,656 load decisions and the 29 signed prediction and inspection submissions.

## 2027-01-01 · Find a fixed first test that reaches the lower bound

The [First Miss study](first-miss.md#how-many-tests-did-we-save) ties at 209 attempts for self-play and the spring margin. Starting with the positive twist on 2–6 reaches the minimum with or without counting invalid stops. A separate replay checked all 6,860 schedules and all four budgets against the original tests.

## 2027-01-01 · Compare the same route under two scoring rules

The [offline exercise](cut-walk.md#replay-the-same-route-with-measured-tests) uses the same geometry as spring practice. We recovered every player and score with both released packages and the checkout. Browser checks covered 196 starts, 588 swap previews, keyboard and camera controls, saved routes and 19 widths. The focused Spark suite passed all 63 checks.

## 2027-01-01 · Open the First Miss score sheet

The [portable grader](first-miss.md#try-your-own-test-order) reproduces the same 35 comparisons with the checkout, wheel and AtomBench archive. Input validation can still run independently of the answers. All 87 focused tests passed.

## 2027-01-01 · Open the 207 balanced drawings and their load records

An anonymous read of [Balanced Cuts](https://huggingface.co/datasets/nicktitterton/atompile/tree/balanced-cuts) recovered all drawings before opening the measurements. The 40-file package is 7,562,624 bytes. The source tables and signed choices replayed on the Spark. The separate GPU replay of the sign adapter archive is pending.

## 2027-01-01 · Compare the two screening rules on every wheel

The [measured First Miss exercise](first-miss.md#check-a-test-order-against-the-actual-runs) now includes every signed result. The Spark browser reproduced exports for all 35 schedules, checked both stopping rules across all 196 drawings for four policies and covered 23 widths. The focused suite passed 96 tests.

## 2027-01-01 · Two calibrations choose the same eight finalists

Replayed 4,760 spring solves on the Spark in both orders. Reconstructed 3,864 unique layouts and all 36 nominations separately. Parent and Reference agreed on the winner of every menu while assigning different safety margins. Locked the 17 distinct wheels including Initial before measuring signed forces. No cloud spend.

## 2027-01-01 · Every balanced wheel now has eight tests in the gallery

Added the 196 fresh wheels as a separate measurement file. Check any of 1,656 signed loads, compare four orders at each mass, and take the full table home as CSV. Spark browser checks covered the 453 combinations, all exports, every rank and both renderers. All 30 pages opened offline. The December 31 ZIP retains the original eleven nominations.

## 2027-01-01 · A five unit change above and below the nominal torque

Selected the three Split Paths winners descended from 032 using the registered spring results while force trials were running, before reading their measurements. Included the shared parent and the single-cut pass. Recovered 16 signed tests from the controls and verified all five geometries. The two new magnitudes add 80 attempts in each order on the Spark.

## 2027-01-01 · Both tooth 9 edits recovered the reverse start

Two direct traversals on the Spark agreed on 4,096 starts each. Both primary edits recovered start 3 by clearing the 0.68 threshold with about 0.00046 to spare. Six of eight recovered some start without losing a pass on either grid. Recomputed pass sets and paired torque changes from the raw launches. The focused suite passed all 51 tests.

## 2027-01-01 · Every split wheel matches the original atom builder

Compared 38,994,972 follower atoms, 57,680,760 bonds, cap counts and center shifts on the Spark in two orders. Reconstructed 4,760 visits after a Parquet round trip, regraded the 40 historical signed attempts and recovered 64 parent launch records. One fresh native integration exactly matched its stored trajectory. The focused suite passed 55 tests with two pending complete reports.

## 2027-01-01 · Run the All Cuts nominee under feedback

The [selected All Cuts wheel](../reports/light-drive-cuts.json) passed 6 of eight static tests. Of 32 signed cold starts, 32 passed the first interval and 32 passed all three on both integration grids. The grids disagreed on 0 starts. The 2–6 diameter returned to its starting position but twisted 40.30639 and 40.29562 millidegrees under opposite loads, just beyond the 40 limit. All 192 intervals were reconstructed. One fresh forward trajectory reproduced all 403,200 steps on the Spark.

## 2027-01-01 · Ask whether the preferred edit follows the starting register

[Opposite Teeth](opposite-teeth.md) fixes 64 new pairs of edit sites after excluding 316,497 earlier rotation classes. The 1,024 possible completions are disjoint, including the twelve unused options per background. Two independent draws were identical. The recorder initially wrote the brake rating as an integer. Restoring the original floating-point representation reproduced all 16 old controls exactly. The main test requires a reversal between openings on both grids at 925 pN nm. No new launches were used to select the sample.

## 2027-01-01 · Freeze complete move and inspection orders

[Repair Budget](repair-budget.md) asks how often 128 launches can prove that one edit adds a pass and loses none. Six designer rankings and seven inspection rankings reproduced in reverse order, including all earlier first votes. The published One Inspection outcomes make this a retrospective test. No later answers enter the order. A separate caller, cost calculation and transcript reader agreed on synthetic examples, including success on the final paid call.

## 2027-01-01 · One split wheel cleared the weak diameter and every return

Both Spark traversals agreed on 289 states for 17 wheels. A separate calculation from the raw trials recovered all 101 passes out of 136 and the sole complete success, `split-e5fe5d9e31f1` at 121,984.124 Da. The selections improved from 69 to 71 signed passes across twelve searches, with gains and losses in four each. The next tests ask how a small change in load affects that margin and how the wheel launches under feedback.

## 2027-01-01 · The same number of detections hid different starts

For the first 32 drafts of One Inspection, both traversals of 401,408 launches agreed. A separate bit count over the fine masks recovered every score. Self-play caught 664 regressions at each fine step and 616 in common. Margin-aware ridge caught 654 at both steps. Of 733 original detections for self-play, 568 survived both finer checks.

## 2027-01-01 · A second chance improved repairs at the same simulation cost

A retrospective replay of 2,048 drafts gave self-play 488 verified repairs, up from 193 with one proposal. Ridge verified 526, and the self-play designer paired with ridge reached 518. All 2,734,624 requests across eleven teams agreed with the original masks. Draft 421 shows how an edit can qualify on the last call.

## 2027-01-01 · The lighter split design kept all eight passes at each tested torque

One of five wheels passed every trial at nominal loads of 1,065, 1,070 and 1,075 pN nm. The 121,984.124 Da pair reached a peak twist of 39.934 millidegrees. Its lighter neighbor went from eight passes to six. Two Spark traversals agreed on the 170 new states, and an independent count reproduced all added scores.

## 2027-01-01 · Ridge found 31 regressions each way and shared 28

Measured all 199 requested drawing and launch pairs at two steps on the Spark. The repeat reproduced 398 trajectories. A separate count verified every direct and grid detection. The difference between the contact methods changed eight pass flags at 5 fs and 13 at 1.25 fs. Keep this two-draft comparison separate from the original rankings.

## 2027-01-01 · Move 42 won the mass comparison and missed the spacing target

The Spark reproduced 1,024 continuous trajectories across two traversals. An independent calculation recovered each miss and mean brake work in all 28 groups. At the selected mount Move 42 delivered 0.31246 eV per kDa on the 16 reserved starts, 4.42% above Ring 94. Across three spacings their pass counts were 92 and 95 of 96 respectively. Three of the four misses for Move 42 split on timestep.

## 2027-01-01 · Nearby teeth improved both inspection rules

Reused 401,408 launches from the first 32 drafts. Counting a regression only when it held at both shorter steps, ridge went from 654 to 689 detections with adjacent teeth and self-play from 616 to 692. Across all three settings their scores were 645 and 644 respectively.

## 2027-01-01 · Moving one shaft recovered three reserved starts

Move 42 passed three of 16 odd starts after calibration, all forward. Only three of the original six even successes held at both steps. No opening passed at every alignment. On the Spark, both confirmation traversals reproduced all 384 trajectories including the 16 earlier calibration controls.

## 2027-01-01 · Two of thirteen repairs retained the original demonstration

Both orders and an independent calculation from the shorter-step masks agreed on draft 1 at start 93 and draft 24 at start 125. Draft 2 improved at each step while gaining a different start. A follow-up will also count available improvements among all 1,536 proposed edits and test direct contact.

## 2027-01-01 · The inspection tables reconstructed every score

Two independent readings of 12,845,056 original and alternative launch flags on the Spark reproduced all 3,342,336 inspections and the paired scores. The 33-file dataset includes 398 direct integrations and a separate first-32-draft table at shorter steps.

## 2027-01-01 · Six distinct edits gained working starts in all three field settings

The registered follow-up takes all six strict improvements, including two that gained different starts. The shortlist uses previously published masks for 1,536 edits. It matches a separate recount and the reversed traversal. Next, repeat 2,816 direct integrations and check overlapping launches against the first two drafts in One Inspection.

## 2027-01-01 · Four perfect motion tests and no joint winner

At 121,998.151 Da, none of 126 entries passed every signed static test. Four nominees cleared all 32 motion starts and gained 0.126 to 0.157 percent in work per kDa over Move 42 at the same placement. The fifth failed one launch. The final comparison replayed all five studies and the intact and Move 42 controls on the Spark.

## 2027-01-01 · One Inspection now has a downloadable release

Published [Gear Inspections](https://huggingface.co/datasets/nicktitterton/atompile/tree/gear-inspections) as a supplemental revision. An anonymous download on the Spark replayed all twelve tables. The index now covers 79 supplemental datasets and 29 adapter releases. One test awaits the separate adapter replay.

## 2027-01-01 · The shaft tables reproduce both a passing and a failed drive

Verified 48,397 atoms and 3,520 trajectories. On the Spark, two fresh integrations from just the exported parts and settings reproduced a successful Ring 94 trial and a reverse Move 42 trial that missed the speed limit. The latter used 1,612,800 integration steps.

## 2027-01-01 · Shaft Trials is available for replay

Published [Shaft Trials](https://huggingface.co/datasets/nicktitterton/atompile/tree/shaft-trials) and checked the public copy anonymously. The first upload attempt timed out and the guarded retry succeeded. Regrading all trajectories from the public tables recovered the four placement choices and both conclusions.

## 2027-01-01 · The Light Machines tables recover the late miss

Audited 126 candidates, 1,008 signed load outcomes and 224 starts shared across both grids. Reintegrating the first forward miss on grown-032 and one reverse success on the two-bridge nominee matched the exported measurements on the Spark.

## 2027-01-01 · Shared clears a higher static torque at fixed mass

Two traversals of [Tested Torque](tested-torque.md#which-wheel-carried-the-largest-tested-load) agreed. Shared cleared eight signs at 1,060 pN nm. Spring and Loss reached 1,050. Original missed at every tested torque, but its second resting state passed at 1,045. The independent count recovered 267 passes, 52 completed misses and one stopped path.

## 2027-01-01 · Light Machines is available for download

The [public tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/light-machines) passed an anonymous download and replay on the Spark. Our first readback script looked in the geometry module for the scorer. Using the separate light_replay module reproduced all ten audited results without changes to the data. The public research index now covers 81 datasets and 29 model supplements.

## 2027-01-01 · The two primary bidders tied at 750 pN nm

The [four-gear bidding test](torque-bids.md#who-earned-the-most-torque) earned 750 pN nm apiece for self-play and logistic regression. Their squared errors were 0.15077 and 0.13050. Using earlier measurements, the physical control predicted all 191 passes and 33 failures. Three software entry points reproduced the grades. The Spark passed 133 related tests.

## 2027-01-01 · The nine AtomBench events now have measured answer keys

The current exercises grade all 9,024 prompts using the checkout, 1.0 wheel or released standalone archive. The same controlled answers produced the same scores through all three paths, with 94 tests passing. The [Torque Levels export](tested-torque.md#compare-the-torque-levels) separately reproduced 958 measured states, 34,048 readouts and the tie across four gears. Its 101 tests passed.

## 2027-01-01 · Torque Levels is available for replay

The anonymous [Torque Levels download](https://huggingface.co/datasets/nicktitterton/atompile/tree/torque-levels) reproduced all eleven audit fields on the Spark. It also reconstructed the two starting shapes and the original exercise prompts through selective table downloads. The archive suite passed 130 tests.

## 2027-01-01 · The lighter split wheel started in both directions at all 16 positions

The [split wheel](split-paths.md#the-repaired-start) passed all 32 starts. At position 1 forward on the finer step, its third interval cleared the late speed threshold at 92.62% of target. Parent 032 had reached 89.92%. The weight-normalized score rose 3.28%. Crediting the recovered start accounts for 99.07% of the added work. Both Spark runs and a separate count from 384 recorded intervals agreed.

## 2027-01-01 · A repair game and 2,734,624 replayed calls

Added [One more start](../site/README.md#one-more-start) to fresh builds of the offline gallery. Both Chromium rendering paths on the Spark recovered every saved tape by digest. They checked manual play, losses, a gain confirmed on call 113, shorter steps on three other drafts and exported images and atoms. The portable build opened all 31 pages offline. The first link check needed copies of three study pages in the isolated test checkout.

## 2027-01-01 · Fix the shafts and controls for the split wheel follow-up

Registered [Split Mount](split-mount.md) after seeing the gain on a single nominal start. Both wheels keep their original geometry. Count the same positions and signs across three spacings on both grids. A full-torque start is a separate control. This study has 384 new integrations per traversal. Nominal data and control replays checked before measurement.

## 2027-01-01 · The exported atoms reproduced the recovered start

The [Split Gears tables](split-paths.md#rebuild-a-split-wheel) trace 4,760 visits and 384 motion intervals. On the Spark, we rebuilt the pair from the export and integrated opening 1 forward at both steps. Both records matched exactly, including all 1,612,800 steps in the finer run. The associated 93 tests passed.

## 2027-01-01 · Cold cleared the earlier five-load count while Uniform stayed ahead

[Cold Loads](cold-loads.md#which-starts-survived-all-five-loads) found 78 complete starts for Cold, 77 for Equal, 71 for Previous and 81 for Uniform. Cold tied Previous on the finer grid. Neither nominal reverse gain worked throughout. The original SSH connection dropped during the experiment. Both complete traversals were intact on the Spark and matched. We verified all 5,120 launch decisions, including the earlier controls.

## 2027-01-01 · Split Gears is available for reuse

Verified [Split Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-gears) from a fresh public download. The first registration check caught a misplaced geometry helper. We corrected the index before publication. The 21 table splits recovered all 12 audited fields. The Spark passed 126 tests with one deferred until the new spacing trials finish.

## 2027-01-01 · Trace the split wheel from the parent to a measured start

[Two cuts, one bridge](../site/README.md#two-cuts-one-bridge) links 4,760 proposals to 3,864 different carbon layouts. The offline viewer reconstructs the exact atoms, bonds and cap positions from each branch. It displays the spring estimates separately from the 232 signed loads and the measured cold starts. The browser checks cover all visits, each nominee and all 384 late speed values in both rendering modes. Two [image exports](../examples/assembly/split-e5fe5d9e31f1.png) at the initial view matched byte for byte.

## 2027-01-01 · See how the choice of wheel changes with the load

[Under load](../site/README.md#under-load) follows the same 128 starts under five brakes on four wheels. The new page pairs each view of the teeth with the 5 and 1.25 fs measurements at that opening. You can inspect a missed start, save the nominal geometry and export all 5,120 readings. The offline browser checks read back the values and exports with and without WebGL.

## 2027-01-01 · Give a repair agent one paid launch at a time

The [Python judge](../examples/benchmark/README.md#one-more-start) accepts a callback, a line of JSON per turn or an exported browser log. It rebuilt every recorded team’s result and the hashes of all 2,734,624 calls. The offline browser exported matching full, partial and manual records in both rendering modes. On the Spark, 77 tests passed and one awaits the Shared Gains measurements.

## 2027-01-01 · Connect the designer and tester to the same repair game

[First Check](first-check.md) asks whether one nominated test per edit saves enough calls to verify another repair. The plan fixes both traversal orders and the main paired comparison before combining the public answers. This is retrospective. The unassisted callback has already repaired 88 drafts in 260,998 calls.

## 2027-01-01 · A public player can enter with just two answer files

The [First Check evaluator](../examples/benchmark/README.md#first-check) reads Inspect Design and Inspect Test submissions. A separate audit counts to the decisive bit using complete masks. Both methods agreed in four controls covering 8,192 matches. The Spark passed 71 tests. Two tests need the combined nine-task results.

## 2027-01-01 · Match 10,240 direct launches by wheel, start, brake and time step

[Brake Tolerance](cold-loads.md#replay-all-eight-wheels) joins eight wheels from two studies without duplicating the controls. The Arrow round trip preserved the raw records and both scores. The direct simulations all ran to completion. Only 8,559 passed all checks. The two time steps disagreed for 195 matched trials. The Spark passed 39 tests with two waiting for the separate Two Cuts game.

## 2027-01-01 · Eight wheels now share a matched archive

[Brake Tolerance](cold-loads.md#replay-all-eight-wheels) contains 10,240 direct launch measurements and 1,024 rows summarizing all five settings. The Spark rechecked every reused and new record, all 3,467,520,000 integration steps as counts, and both time-step masks. The archive contains 22 files and 4,687,969 bytes.

## 2027-01-01 · Brake Tolerance is available for reuse

[Brake Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/brake-tolerance) offers 1,024 grouped starts and every underlying launch. The coverage download needed 700,847 bytes. An anonymous readback on the Spark reconstructed all eight wheels and both recorded comparisons. The registry now has 84 additional datasets and 29 model editions. The original 1.0.0 editions remain unchanged.

## 2027-01-01 · Test whether the three-start lead survives a shorter time step

[Brake Steps](brake-steps.md) registers 795 finer trials on the two leading wheels and 390 on the individual disputes. Before the new measurements, the Spark reproduced four historical records exactly. The launch selection and table checks passed 44 tests. Three await data. The control recovered the Cold torque failure at 5 fs and pass at 1.25 fs on start 5 under the lightest brake.

## 2027-01-01 · Inkling repeated every block of the direct comparison

The [frozen Inkling run](direct-events.md#inkling-on-the-same-questions) matched all 35 score hashes for 9,024 prompts. Each pass scored 12,811,616 entries. The original pass mask changed 4,526 first inspection choices. The standalone CPU reader reconstructed all nine files from the stored evidence.

## 2027-01-01 · Two frozen models and three kinds of training on the same questions

After both archives were fixed, both scoring passes reproduced the same [nine-event report](../reports/direct-events.json). On 2,048 public Inspect Design drafts, the self-play vote gained four wins and lost eight against frozen GPT-OSS, with 63 in common. Inkling earned 50. Across 98,304 proposed edits, supervision caught 7,083 failures compared with 1,015 for self-play. The [comparison](direct-events.md#what-did-the-public-questions-measure) uses each event’s own units. The Spark checks passed 157 tests with one optional interpreter check skipped. All seven compact model checks passed separately with the interpreter enabled.

## 2027-01-01 · Compare any two model submissions offline

The [offline comparison](../examples/benchmark/README.md#compare-two-players-offline) contains 126 measured scores and all 4,096 design decisions per player. Two independent renders produced the same 1,090,758 bytes. With networking disabled, the Spark browser checked 392 ordered comparisons across two design tasks, both draft exports, score downloads and 12 layout widths. The public files passed 72 targeted tests.

## 2027-01-01 · Archive the constrained decisions

The public questions are separate from this [answer archive](direct-events.md#compare-single-answers). The Spark produced matching summaries across two audits of 126,336 replies, 27,072 of them ensemble responses. Each of the 126 submissions reproduced its recorded SHA-256. The 29 files total 13,808,443 bytes. The reader and event checks passed 77 tests.

## 2027-01-01 · When a first test uses up the repair budget

The [First Check comparison](first-check.md#did-the-first-check-help) replayed 176,128 matches with 22,423,683 paid calls and verified every result against a second calculation. An independent recount from the compressed games found 9,315 completed proofs. Holding the self-play designer fixed, adding its tester lost five wins in the first order and nine in the second, with no gains. The 73 focused tests passed.

## 2027-01-01 · Replay all 126 submissions by question

The public [event-results tables](https://huggingface.co/datasets/nicktitterton/atompile/tree/event-results) passed signed-out verification on the Spark. We retrieved the paired Inspect Design tables first, then rebuilt all 126 packets from the 18 published tables. The research index now covers 85 datasets and 29 model supplements. The delivery and reader checks passed 106 tests.

## 2027-01-01 · Ship the complete offline practice set

The [gallery builder](../scripts/build_gallery.py) now includes all 37 pages. It adds the model comparison, both First Miss versions and the measured Cut Walk to the previous package. The Spark passed 49 targeted tests. Its offline browser loaded every page, followed the benchmark links, reconstructed 28 molecular downloads, checked 392 static grades and replayed the 50 stored launches in both renderers. The new menu fit at six widths from 320 to 1,360 pixels.

## 2027-01-01 · A single download opens 37 local pages

[Machines under load](https://github.com/NTitterton/atompile/releases/download/gallery-machines-20270101/gallery.zip) bundles the galleries, measured replays and model comparisons. The two builds of [the public source](https://github.com/NTitterton/atompile/tree/b681cc0e7393511316bb44123f050bcb664b9875) matched. The anonymous ZIP and checksum downloads matched locally. ZIP SHA-256 `d7dbf7b3834527a9763ce5938ed16fb7d8ff2cdf2b38d2a776a011e520c05907`. The stable release remains 1.0.0.

## 2027-01-01 · Separate the model correction from the historical estimate

The [edit comparison](edit-readout.md) uses the public scores and the original One Inspection runs. The endpoints of 67 and 193 repairs and the 203 wins for history alone are already known. Fix all five rules, three training stages and 2,047 wrong assignments per case before computing the intermediate results. The Spark passed 50 tests. The archive test awaits the measured file.

## 2027-01-01 · Which part of the model system helps the gear?

[Five ways of choosing edits](edit-readout.md#what-accounts-for-the-extra-wins) reproduced both published endpoints. The historical term raised repairs from 25 to 199 on the public self-play scores and from 48 to 193 on the specialized inputs. It made 203 alone. The Spark reproduced the 33 sets of decisions and six series of 2,048 shifts in reverse order. An independent recount matched all 67,584 actions against the launch masks. All 51 tests passed.

## 2027-01-01 · Reload the sign predictors and inspectors

Two fresh replays on the Spark restored every adapter on GPT-OSS-120B and reproduced both feature and score hashes. The [Sign Players](eight-signs.md#try-the-sign-players) bundle contains 18 adapters for two roles, three training conditions and three seeds. The check covers 784 inputs, 119,168 predictions and 238,336 token scores.

## 2027-01-01 · Forecast a load failure with the released adapters

[Sign Players](https://huggingface.co/nicktitterton/nanollm/tree/sign-players) is public with the original saved forecasts, inspectors, prompts and signed grades in the linked data. The Spark reconstructed the full 47-file bundle of 25,642,054 bytes without authentication. Model and delivery checks passed 126 tests. The additional research index now includes 30 model snapshots.

## 2027-01-01 · Recover an assembly and rerun its commanded start

The [Split Tolerance reader](split-mount.md#replay-a-drive-at-three-spacings) and archive builder recovered the signed grades of all 128 nominal launches. On the Spark we reassembled both wheels and the S8 driver, then independently integrated six starts from the archived inputs. Both step sizes reproduced the split wheel’s recovered opening and the parent’s two failures exactly. Tests passed 39 checks. Two wait for the new motion data and archive receipt.

## 2027-01-01 · Separate the choice of tooth positions from the choice of cuts

The [matched comparison](matched-cuts.md) will swap a player’s answers among the four drawings with the same two missing teeth. It uses all 480 random test questions, keeping duplicate answers and ties. The main Five Brake Design comparison and measurements are unchanged. The new protocol was fixed while the training simulation was running, before fitting either role.

## 2027-01-01 · Verify that switching two answers changes the intended draft

The [standard Python exercise](matched-cuts.md#check-your-own-submission) and NumPy check agreed on a fabricated reward table with 480 fixed test drawings and all 20,000 randomized assignments. The assignment checks also cover all 256 ways of choosing among four toy actions. On the Spark, 37 tests passed and four await the original training and evaluation records. We did not evaluate the actual gears.

## 2027-01-01 · Keep camera geometry separate from measured scores

Moved the geometry preview and exports into a shared module with no score input. The blind page still loads only the drawing and geometry files. Six build and editor tests passed on the Spark. In isolated WebGL and 2D browsers we checked 1,200 answers per renderer and reviewed the exports for three assemblies.

## 2027-01-01 · Freeze a second way to score the chosen cuts

Before fitting the Five Brake players we registered [Fine Cuts](fine-cuts.md) on all 480 test questions. Keep the original actions and require all five brakes at both 5 and 1.25 fs. A timing check recovered every stored result for the six existing control wheels, 7,680 launch records. The coarse screen and the repeating-wheel search keep their original roles.

## 2027-01-01 · Check whether the same starts still count

The [paired reader and simulation runner](fine-cuts.md#repeat-the-comparison) reproduce the coarse resampling and keep every score coupled when they resample finer results. Tests checked reversed winners, exact ties, disjoint groups of successful starts, interrupt recovery, the six earlier wheels and a full archive round trip. The Spark returned 55 passes and five skips for entries still awaiting measured inputs.

## 2027-01-01 · Check an atom pair from the saved coordinates

Added the [Contact Checks reader](contact-checks.md) and archive writer for Opposite Teeth, Shared Gains and Brake Steps. On the Spark the reader rebuilt 279 wheel geometries, recovered 1,980 selected references and round-tripped the first 5,200, 2,816 and four motor records from those studies. The independent coordinate check agreed on all 5,200 saved closest-contact records. It uses one frame per seated launch. The original solver still establishes the minimum over time. Focused tests passed 47 with five awaiting the three finished repeats. No results are inferred from the partial checks.

## 2027-01-01 · The split wheel keeps two more starts with feedback

[Split Mount](split-mount.md#two-additional-starts-across-all-three-spacings) repeated 384 new launches in reverse order and reused 128 nominal records. On all three spacings and both grids the split wheel passed 30 of 32 starts, the parent 28. It passed the primary comparison and missed the stricter one. Mean credited work per kDa rose 3.32%. At 5 fs alone the two wheels tied. With immediate torque both passed the same 16 starts. An independent recount from 1,536 intervals agreed on successes, work and late speeds. All 53 focused tests passed on the Spark.

## 2027-01-01 · Rebuild startup decisions from 1,536 measured intervals

The Split Tolerance archive passed two full checks from the original records and public tables on the Spark. The reader recovered 96 starting poses, 512 launches and 217 passes across 256 pairs of grids, including three grid disagreements. It matched the registered 30 and 28 starts. Corrected the draft card’s table placeholder before the build. All 41 focused tests passed.

## 2027-01-01 · Follow the split wheel to 0.625 fs

[Finer Mount](finer-mount.md) keeps every feedback start from Split Tolerance and adds one grid at half the shorter step. The primary measure is the lead in signed starts over all nine step and spacing combinations. The new scorer recovered all 384 earlier grades and credits. On the Spark the runner matched four old motor records exactly, including the reverse opening that changed grade. Focused checks passed 37 with one awaiting the new run. These controls used the earlier 5 and 1.25 fs steps.

## 2027-01-01 · Replay both drawings at all three placements

Published [Split Tolerance](https://huggingface.co/datasets/nicktitterton/atompile/tree/split-tolerance) with 17 verified archive files and 5,307,671 bytes. Anonymous reads recovered the start counts, reconstructed 512 signed starts from the atom tables and reproduced the scores on the complete copy. The Spark verified all 6,630 files in 116 supplemental releases and passed all 70 focused checks.

## 2027-01-01 · Five load settings rule out a million more starts than the middle alone

The 240 [training batches](five-brake-design.md#what-the-training-wheels-survived) reproduced all 19,660,800 trajectories on the second traversal. An independent integer recount on the Spark recovered all 2,206,168 starts that passed every load, the two best scores and the five load counts. Both endpoints together would accept 286,709 failures in the interior. Expanded the local checker’s byte allowance only for this 43,593,089-byte payload with its compressed and expanded digests pinned. All 46 checks passed. Evaluation outcomes remain unopened.

## 2027-01-01 · All 1,920 training questions have a single best choice

The [training games](brake-players.md#how-much-room-was-there-to-learn) give a mean of 0.333569 for random answers and 0.368659 for the best answer on each question. A second calculation reproduced all 491,520 opening payoffs from the five pass masks and energy columns. The two motors had 97.96% and 14.25% coverage. The rules, fitted training baselines and training matrix were regenerated identically. All 59 focused tests passed.

## 2027-01-01 · Fit a rule for either player offline

The [example](../examples/benchmark/README.md#fit-your-own-rule) wrote all 1,920 labeled practice drawings in a bare Python process on the Spark. The four blind question files kept their original bytes. All 34 available checks passed, with three waiting on future results.

## 2027-01-01 · Where a change of cut can matter

The [drive breakdown](drive-modes.md) found 76,516 drawing and start pairs where two answers disagree on passing all five brakes in training. Torque accounts for 74,315. The Spark reproduced the totals twice and passed all 40 available focused checks. Four wait on held-out decisions and results. The same breakdown will use the original decisions at both resolutions.

## 2027-01-01 · Play 983,040 rounds against the complete practice table

The [parallel environment](../examples/benchmark/README.md#play-two-cuts-in-pettingzoo) runs both roles from the training file or the training table in Five Brakes. On the Spark all 491,520 simultaneous moves in each reward mode agreed with the training equations within 2 × 10⁻¹⁶. A bare interpreter exported the practice file. The documented game reproduced the wheel and rewards. All 93 focused tests passed.

## 2027-01-01 · Reproduce 7,208,960 scores from the inspection players

The Spark loaded all 18 [Inspection Players](one-inspection.md#try-the-inspection-players) adapters from the export. It replayed 77,824 predictions on the original drawings and the altered prompts, matching the full scores on two passes. Verification covered 57 files and 60,054,283 bytes. All 90 available checks passed with one waiting for the public copy.

## 2027-01-01 · Open the trained inspection players

Published [Inspection Players](https://huggingface.co/nicktitterton/nanollm/tree/inspection-players). Anonymous readback verified all 57 archive files. Before upload the Spark rebuilt the historical statistics byte for byte from the public training data. All 32 scanner matches in that file came from the text encoding of two arrays of counts. Both the binary arrays and the numbers written as decimal text scanned cleanly. All 120 focused checks passed with the public edition available. The Spark verified 6,687 files in 117 supplemental releases.

## 2027-01-01 · Move the shafts inward by 0.25 angstrom

Selected an 80.25 Å center for the [new tolerance test](mount-window.md) from the first two grids. Keep both edges, add the midpoints and compare the same 160 signed offset cases per wheel. The primary decision requires all 32 starts, an increase in the count and higher mean credited work at the proposed setting. Finer Mount is running. No new spacing has been measured for this study.

## 2027-01-01 · Replay the original motor tests at four controls

The [Mount Window runner](mount-window.md#replay-the-drive) reproduced 384 earlier grades, four entire control trajectories and the two-start lead. It checked settings for the 768 new trials. Corrected a test to distinguish an absent repeat directory from an incomplete one. All 46 available checks passed with three awaiting the new measurements.

## 2027-01-01 · Commit the whole-rim comparison before testing the players

[Eight Moves](eight-moves.md) gives the designer eight ordered decisions with no intermediate simulation. Compare the self-play and local choices at both finer grids on 120 new rims. Also keep the previous seven turns and compare the same self-play policies acting independently on the original wheel. The two engineering nominees use measurements after the blind comparison. The five-brake training run is in progress.

## 2027-01-01 · Eight Moves starting wheels

Drew 134 wheels to retain 120. Fourteen families revisited earlier designs. Two enumerations agree on 14,520 distinct starting and one-pair rotation classes with no overlap against 317,521 historical classes. The [schedule](eight-moves.md#starting-wheels) covers every unordered pair in each turn. All 60 focused tests passed on the Spark.

## 2027-01-01 · Eight Moves replay

Added [sequential design](eight-moves.md#reproduce-decisions) and independent order checks. The real tokenizer and synthetic scores produced 7,680 edits in 36 groups. The Spark ran 103 focused tests with two waiting for Two Cuts artifacts. No outcomes from these drawings entered the code checks.

## 2027-01-01 · Eight Moves simulation and paired scores

Verified all 11,520 historical control launches in each order across the three step sizes. Pinned the [joint score and simulation procedure](eight-moves.md#reproduce-the-blind-simulation-test) before any model paths or new outcomes. The Spark passed 57 tests with one older test awaiting fine-screen nominations.

## 2027-01-01 · Eight Moves engineering comparison

Published the [direct procedure](eight-moves.md#reproduce-the-search-after-the-blind-test) before new trajectories. Verified the scorer on 2,560 archived launches for Uniform and an irregular wheel. The Spark passed 46 focused checks. One older check awaits the Two Cuts direct results.

## 2027-01-01 · Eight Moves public questions

Added a [single-wheel and batch example](../examples/benchmark/README.md#eight-moves) for external policies. The Spark passed 33 tests and completed eight rounds for 120 drawings with site packages disabled. Only the starting report is required.

## 2027-01-01 · Two Cuts training complete

Trained both roles for 5,040 updates on the Spark. All 18 adapters reloaded and matched their practice logits. CPU checks covered 80,640 presentations with maximum derivative discrepancy below 1.8 × 10⁻¹⁵. All 74 focused tests passed. The [practice scores](brake-players.md#what-training-changed) differ by 0.000130 between the two continuation methods. No evaluation motion was used.

## 2027-01-01 · Shared wheel snapshots

The offline camera accepts the exercise name when exporting PNG files. Both renderers reproduced the blind editor checks on the Spark, including 1,200 answers and three exports. A separate synthetic test walked 8,640 frames in each renderer for the planned Eight Moves replay. The synthetic data stay out of the distribution.

## 2027-01-01 · A reader for whole-rim trajectories

[Rim Replays](rim-replays.md) keeps prompts, edits, measurements and the blind problems in separate tables. On the Spark a synthetic exercise went through all 7,680 decisions and round-tripped the tables through Parquet. The reader recovered the original 1,280 reference launches exactly. Of 83 focused checks, 82 passed and one awaits the separate Two Cuts finalists. Eight Moves has no measured test scores yet.

## 2027-01-01 · A third grid before evaluating the designs

[Third Grid](third-grid.md) will retain all engineering nominations from the two five-brake exercises. Check all 128 starts, use existing direct trials once and fill the entire 1 fs panel. The primary comparison is the single learned proposal against Uniform. The acceptance rule requires work and coverage gains on top of the original direct test. The rule is fixed before the held-out responses have been simulated.

## 2027-01-02 · Check the control before considering any new finalist

[Third Grid](third-grid.md#reproduce-the-comparison) recovered the 1,280 Uniform records under the original protocol. Two additional Spark integrations reproduced both drive types exactly. Of 41 focused tests, 39 passed and two still need earlier studies to finish. The final 1 fs plan must wait for the direct nominations.

## 2027-01-02 · Two Cuts predictions locked

Both Spark traversals agreed on 364,800 held-out scores. A separate calculation recovered every model decision and training-only control. The [proposals](brake-players.md#which-answers-changed) from self-play and supervised GPT-OSS differ on 234 of 480 random drawings. Compared with fixed opponents the difference is 51. The learned entry on the repeating wheel changes teeth 0 and 11. There are no new motion results for these choices yet.

## 2027-01-02 · A common fine grid for the four teams

[The complete schedule](fine-cuts.md#which-submissions-overlap) preserves all 1,920 submissions. The teams proposed 1,092 distinct wheels. On 52 of 480 drawings they all submitted the same pair. The two traversals will each measure 1,399,040 launches including the control. No test outcomes were used to select the designs.

## 2027-01-02 · One repair preserved every pass at five settings

Of 1,536 edits on the 32 measured drafts, one preserved all working starts and gained at least one everywhere. No edit recovered a common start with this guarantee. Both traversals of the 2,816 direct integrations on the Spark agreed, including 23 prior controls at each step. A separate count from the raw evidence gave the same answer. The 61 focused tests passed.

## 2027-01-02 · A flexibility test for the model proposal

Specified two angles per pitch and both load signs before relaxing any newly nominated drawing. Check retention of the historical Uniform cases and the RMS input torque error after relaxation. Reproduced the known positive-load Uniform solution at index 0 including positions and forces with the original LAMMPS setup. A separate control at index 2 reproduced the recorded solver stop. This is independent of the five-brake motion score.

## 2027-01-02 · Checked the new force and scoring paths against Loaded Mesh

Both orders reproduced every field in all 128 signed reference seats. The solver and audit recovered the known Uniform endpoint including the state hash, and also reproduced the failed solve at index 2. The Spark passed 106 focused tests including LAMMPS dynamics and a synthetic archive round trip. Two tests await the new selection and measurements. A test originally treated an absent optional nomination as invalid. It now checks a required role instead.

## 2027-01-02 · An eight-start gain and a nine-start loss

The model proposal retained 78 of the 128 starts across five loads at 20 fs against 79 for Uniform. The strongest screened drawing retained 91. Both traversals of 722,560 trajectories agreed on the Spark. Independently reconstructed all pass counts and credits from the masks and energy sums. All 46 focused tests passed.

## 2027-01-02 · The shortlist boundary was a tie on start count

Positions 24 and 25 kept 86 starts each. The score broke the tie. The model proposal ranked 508th out of 1,080 double changes and remains an independent entry. A separate calculation recovered all 24 promoted drawings, the boundary and the complete ranking digest. The Spark passed 92 focused tests, with two awaiting later results.

## 2027-01-02 · Held Shapes links each reference to its original atoms

The reader reconstructs paired torque scores from small records and resolves atom arrays through a separate table. The 128 reference requests link to the existing Loaded Mesh archive. In a Spark trial using two historical endpoints, both arrays restored all 13,880 sites, reaction torques, energies and forces through ASE. The 95 focused tests passed and two await the new finalists.

## 2027-01-02 · The first screen changed the order of the gears

At both finer field resolutions the search entry retained 82 starts, Uniform 78 and the model proposal 73. The first 20 fs drawing fell to 74 and the 18th became the search entry. Replayed all 33,280 launches and independently checked the ranking and both nominations on the Spark. The 93 focused tests passed, one awaits the remaining random drawings.

## 2027-01-02 · Check the cost of selecting just 24 double changes

The first and eighteenth coarse drawings changed order under the finer tests. Survey the 1,103 remaining orientations with an exact Uniform replay. File the full double-change leader and a second selection that requires better delivery on shared starts. This retrospective optimization gets a separate budget and can never replace the original model choice or search comparison.

## 2027-01-02 · Three controls for the two-resolution survey

Rebuilt all 3,840 control launches in both orders on the Spark. The earlier search entry improved coverage but the matched delivery change had opposite signs at 5 and 1.25 fs in the field estimates. Neither earlier nomination clears the new matched-work rule on those estimates. The 65 focused tests passed, three await motion results.

## 2027-01-02 · Registered all missing double changes and all 48 single changes

A second calculation on the Spark recovered both coarse orders, all 73 rotation classes, the 26 archived drawings and all 1,104 fine field requests including the one repeated control. The extra simulations have a separate selection and scoring rule.

## 2027-01-02 · Keep shared nominations tied to the same physical measurements

Filed the direct comparison for the two survey routes. It includes empty nominations, exact reuse of earlier responses and distinct new entries. On the Spark 92 tests passed, including a replay with previously measured bands. Four checks still require new measurements.

## 2027-01-02 · The split wheel kept its advantage across nine settings

The new grid at 0.625 fs leaves the joint score at 30 to 28. On its own it gives 31 to 30. Two reverse starts on the parent changed grade twice. The Spark reproduced 192 new feedback launches in reverse order. An independent calculation from all 576 traces matched the work and the coverage sets. All 38 checks passed.

## 2027-01-02 · The extra 1 fs launches removed two starts per wheel

Uniform kept 79 starts and Cold 76. The lightest brake accounted for all four new misses. Reconstructed the selection from 10,240 earlier launches, repeated all 1,185 new launches on the Spark, and independently recovered every score and grade change. The focused checks gave 45 passes and two skips for separate releases.

## 2027-01-02 · Vary the simulation reward while holding the players and schedule fixed

Select 240 practice games and remeasure all 3,840 answers at both finer settings. Compare four matched training branches on 480 fresh questions. The preregistered comparison uses the same joint score for both self-play branches and seals their answers before starting test simulations.

## 2027-01-02 · Compare both wheels and export every interval

The new view in Split Paths covers 704 launches and 2,112 intervals. Checked every measurement in WebGL and Canvas on the Spark. Both paths also replayed all 4,760 visits and the offline gallery passed its browser checks. All 36 focused tests passed.

## 2027-01-02 · Verified both steps on six reference gears before rescoring practice

Reproduced all 7,680 reference launches in each direction of traversal on the Spark. Checked exact integer credit on intersecting starts, disjoint practice drawings and partial recovery with reversed order. The 45 checks passed, four await new tables.

## 2027-01-02 · Matched every opening reward to the original launch masks

An independent reconstruction on the Spark selected the same 240 games, counted 275,545 successful starts and recovered all 61,440 coarse rewards in integer units. The 46 focused checks passed and three await further measurements.

## 2027-01-02 · Checked the teaching signal down to half a unit of credit

Verified the original training recipe, 18 adapter files, 1,920 tokenized questions and the 240 selected practice rows on the Spark. The synthetic controls reproduced both role gradients, all four branches and saved model reloads. The 44 focused tests passed and three await the measurements. No new fit results yet.

## 2027-01-02 · The predicted switch failed on all 64 drawings

Editing tooth 9 worked on 14 new drawings at opening 0. Every variant passed at opening 8. The Spark replayed all 5,200 direct launches and matched the 16 historical controls. A second calculation checked clearance and individual grades. All 59 tests passed. Three neighboring cuts accounted for every new grade after seeing the outcomes.

## 2027-01-02 · Vary every neighboring cut while the rest of the drawing stays fixed

Registered all 32 variants of sites 8, 9 and 10 for each of 16 fresh backgrounds. The prediction covers three brakes at each of two time steps. Any wrong grade in the 3,072 measurements rejects the proposed rule. Historical controls are separate.

## 2027-01-02 · Checked 11181 direct launches on 279 distinct drawings

Contact Checks contains 9,201 new measurements and 1,980 earlier references. Audited 4,998 matched cases and every contact record on the Spark. The verified package contains 37 files and 5,614,576 bytes. The 52 focused checks passed.

## 2027-01-02 · Published paired contacts and the times at which the gears came closest

[Contact Checks](https://huggingface.co/datasets/nicktitterton/atompile/tree/contact-checks) is public. Verified access without credentials at both revisions and reconstructed the complete table of 11,181 launches, including 1,980 references to earlier measurements. The 81 integration checks passed on the Spark.

## 2027-01-02 · Test the original model and nine frozen designers before new interventions

Use eight historical triples and keep the other 24 for the main pass or fail comparison. Swap digit labels and reverse option order. The declared secondary comparison gives the same models the proposed local rule. All scores will be frozen before the direct launches on the new panels.

## 2027-01-02 · Verify the meaning of every digit when response labels change places

Checked the historical examples and exercised all 24,576 response boundaries twice on synthetic questions with the pinned tokenizer. Both orders reproduced 230,272 input tokens. The Spark passed 37 tests covering label swaps, reversal, checkpoint identities and replay. Three checks await the new drawings and readouts.

## 2027-01-02 · Checked joint pass criteria on all 1536 forecast cases

The evaluator keeps 384 example cases and 1,152 unseen combinations separate. It reports gains and losses on the same backgrounds and checks both fixed answers. All 49 focused tests passed on the Spark. Four checks await real predictions or direct motion.

## 2027-01-02 · Reproduced all 96 earlier control launches before choosing new backgrounds

All 44 passes and 52 failures in the control replay matched the earlier contact records. Verified individual step failures, ordered predictions and selection exclusions on the Spark. The focused tests passed 70 checks and skipped four awaiting new drawings or trajectories.

## 2027-01-02 · One answer per designer before any new launch

The readout checks both evaluation orders and keeps all 291,840 scores from the base model and 18 designers. A control recovered the two original prompt groups byte for byte and a replay recovered all original designer probabilities. The new 480 questions remain pending.

## 2027-01-02 · Set the joint scoring rule before collecting the test fields

The paired replay can account for every credit on all 61,440 starts per method. An independent test reproduced the integer sums for 20,000 resamples and both interval ranks. The Spark ran 82 checks successfully. Seven checks await measurements or model outputs.

## 2027-01-02 · When the option moves, does the designer move with it?

We registered a secondary test during the second traversal of the original random wheels. It keeps the two halves of the prompt marker movable independently. The self-play designer gets credit for retaining the physical choice when only the cuts reverse and loses credit for staying at the same marker. Original labels and endpoints stay fixed.

## 2027-01-02 · All four presentations use the same questions and token positions

The Spark checked the eight groups on the CPU. Only three token fields moved with the cuts and two moved with the opening. The archive control reproduced the original random choices for all designers and trained inspectors. The reordered decisions are pending.

## 2027-01-02 · Matching positions for 30,720 markers

The Spark checked each answer digit on every marker twice. The two unchanged groups have the original token hashes. In each of the six altered groups, the input IDs matched the corresponding permutation of those original tokens.

## 2027-01-02 · Measure what a change of order would cost

The scoring code separates the marker chosen, the underlying physical alternative and its simulated performance. It also checks each inspector against the same uniform mixture of designs. A separate resampling test recovered both ranks over 20,000 draws.

## 2027-01-02 · From a completed drawing to a score for a new policy

Two trial entries reconstructed all 960 decisions each from public prompts without reading the held-out scores. The scorer checks eligible terminal wheels against the public roster and reuses only exact orientations. It still needs the official fine measurements to grade an entry. The Spark passed 53 checks, with two downstream results pending.

## 2027-01-02 · All 480 questions have a unique best completion

The two Spark runs agreed over 4,915,200 launches each. The test archive has 552,146 robust starts among 983,040 possibilities. On 114,829 starts the lightest brake was the only failure. All model decisions were already public.

## 2027-01-02 · A gain over supervision and a near tie between opponents

At 20 fs the 120B self-play ensemble gains 0.001662 over supervision, with a paired range +0.000360 to +0.002995. The fixed-opponent control trails by just 0.000011. Local triples lead the submitted ensembles. A separate Spark calculation recovered each score, inspector matchup and all 20,000 resamples. All 88 checks passed.

## 2027-01-02 · The Two Cuts scorer can read a new answer sheet

The Spark replayed the published designer and inspector matchups and scored example answers on both panels with site packages disabled. All 37 related tests passed. The blind exporter and validator still run without the outcomes.

## 2027-01-02 · Two policies varied on 118 site pairs and used that context differently

On the 480 random drawings the self-play assignment gained 0.001414 over the other three assignments and stayed within the middle 95% of shuffles. Local triples gained 0.003258. A separate calculation confirmed all 88,320 matrix entries and the 20,000 shuffled totals. The Spark passed 41 checks.

## 2027-01-02 · Play first and then inspect the scores

[Which cuts hold up?](../site/README.md#compare-your-cuts) accepts both kinds of completed answer files. Pick two players and one inspector. See the 16 cut pairs, the eight ways to start at each opening and the five brakes per start. The two offline browser paths checked the 1,127,552 distinct starts against the public archives, matched all 432 pairings with the Python scorer and recovered the geometry and scores from downloads. These results use 20 fs field estimates.

## 2027-01-02 · Can the players use all three affected triples?

[Outer Pairs](outer-pairs.md) compares the same GPT-OSS training with two extra neighbors per cut displayed or masked. The comparison proceeds only if the earlier self-play gain remains positive and shifts by less than its size at finer steps. This is a proposal. No new fit or test verdict has been used to define it.

## 2027-01-02 · Matched views pass a tokenizer check on 120 hole pairs

For each possible site pair on one calibration rim, the pinned tokenizer changed exactly 32 input positions between [views](outer-pairs.md#recreate-the-prompts). They follow the same pattern in all cases. The Spark passed 148 CPU checks with four pending study results. The full input audit still needs the new drawings.

## 2027-01-02 · Check the training condition before loading GPT-OSS

The [trainer](outer-pairs.md#how-to-train-and-audit-both-teams) compares integer sums from the original coarse and joint fine tests before opening any checkpoint. The CPU tests passed 160 cases with five skips for pending inputs or measurements. Neither variant has been trained.

## 2027-01-02 · Recover the original votes before changing what players see

A control through the [two-view decoder](outer-pairs.md#freeze-the-designers-answers) recovered every saved probability for all three original ensembles on the earlier 480 drawings. The Spark passed 170 checks with ten skipped for pending work. The new questions remain unscored.

## 2027-01-02 · Share the same physical trials when two players agree

The [trial selector](outer-pairs.md#measure-shared-gears-once) unions the two sets of submissions and measures only the additional wheels plus a separate control. Tests include agreement of the repeated control, mismatched wheels and a full synthetic replay. The Spark passed 157 checks with eight pending.

## 2027-01-02 · Eight Moves produced 716 distinct final wheels

The [paths and scores](eight-moves.md#what-did-the-players-build) fix all 7,680 decisions. Two GPU passes agreed on 1,382,400 digit scores, and a separate calculation recovered all the edits. The Spark passed 105 checks. The sequential and simultaneous self-play procedures disagreed on all 120 final wheels. Motion grading comes next.

## 2027-01-02 · A fresh test panel for two training comparisons

The [new questions](reward-steps.md#which-drawings-are-new) exclude 337,446 prior rotation classes. Nine candidates collided with earlier wheels. A second calculation verified all 7,680 completions and the balance exclusions. The Spark passed 47 checks with two awaiting measurements. We have not simulated these test choices.

## 2027-01-02 · A prediction for every launch before measuring the neighboring teeth

We [registered 512 new gears](three-neighbors.md#the-proposed-pass-pattern) and 1,696 predicted passes across 3,072 launches per traversal. An independent draw reproduced all 16 backgrounds. The Spark passed 72 tests with two pending measurements. The ten language model forecasts still need to be recorded.

## 2027-01-02 · The new two-cut input groups are fixed

The [paired test](reward-steps.md#which-drawings-are-new) uses 180,480 input tokens and 7,680 query positions for each player. An independent encoding of all 480 complete prompts reproduced both batches. The Spark passed 34 checks with three awaiting further runs.

## 2027-01-02 · Lock the 768 pass or fail prompts

The [neighborhood inputs](tooth-grades.md#which-questions-went-to-the-model) contain 12,288 query positions per model. Both token traversals agreed and a separate calculation checked their mapping to the 512 wheels and three brakes. The Spark passed 38 checks with two pending forecast or launch results.

## 2027-01-02 · An offline forecast exercise with and without the proposed rule

The [standard-library example](../examples/benchmark/README.md#three-neighbors) exports a separate answer template for each condition. The Spark constructed both packets with Python site packages disabled and passed 52 checks with four waiting on the forecasts or simulations.

## 2027-01-02 · The two presentations differ only at the outer pairs

The Spark prepared both views in both orders. Another implementation recovered all 4,800 [text and token digests](outer-pairs.md#did-the-prompts-match) and the same 32 changed positions for every pair. The Spark passed 150 checks with two awaiting measurements. The training decision still depends on the original numerical check.

## 2027-01-02 · Replay 61,440 practice payoffs after a Parquet round trip

The [Reward Pairs reader](reward-steps.md#play-the-same-question-with-two-rewards) preserves half units in the fine reward and retrieves question rows independently of answers. A boundary test caught a 32-bit field that was too small for probabilities in trillionths. The corrected schema uses 64 bits. The Spark passed 59 checks with six pending exports or measurements. We recovered all 61,440 actual coarse payoffs and their regrets, supplying the same coarse records in both slots as a control. The fine practice trajectories are still in progress.

## 2027-01-02 · Verify the reward player reader before fitting

A Spark rehearsal used the six parent designers, test doubles for the 24 planned continuations and the actual GPT-OSS tokenizer. The reader recovered all 291,840 synthetic digit scores, checked 512 prompt boundaries and built a batch for a fresh drawing. The package suite passed 98 tests with ten deferred until the real checkpoints or outcomes exist. These checks establish the release format. The two teams still need their training rewards, fits and blind test.

## 2027-01-02 · Lock the forecasts and check both label mappings

The Spark reproduced 245,760 GPT-OSS digit scores in reverse order. A separate calculation checked 122,880 pairs of scores, all 12,288 pooled decisions and the changes under label and order reversal. With historical examples the self-play team forecast 1,493 passes if digit 0 meant pass and 28 if digit 1 meant pass. The registered four-presentation vote predicted 793 passes out of 1,536. The direct test can now begin.

## 2027-01-02 · Link each type of forecast to the launch evidence

The [Triple Starts reader](three-neighbors.md#read-the-forecast-tables) recovered the full set of 245,760 filed scores from Parquet and replayed every forecast on the Spark. We also reconstructed the 512 proposed wheels and tested the launch columns on 1,560 prior controls. The reader and related tests passed 108 checks before filing, then 58 on the smaller set after filing. Three checks await direct outcomes.

## 2027-01-02 · Fix an adjustment using the examples from earlier gears

We have seen the pooled model scores and their response to changing the digits. The new direct runs are in progress and we have not read their outcomes. A secondary analysis will compare the fixed zero threshold with a threshold estimated from the four same-center examples in each prompt. The original forecast metric remains unchanged.

## 2027-01-02 · Use only the familiar triples when setting each threshold

The Spark passed 25 checks including rational midpoint comparisons, ties, unequal class sizes and isolation across panels. Five checks await forecast or launch records. The threshold calculation takes the four earlier example labels and the already published scores. It cannot read the new measurements.

## 2027-01-02 · Check the threshold command with the filed protocol

The first command could not find the configuration in its isolated checkout. After copying it there the report reader rejected the indented JSON. The runner now verifies the same configuration digest and reads the human-readable file. A new command test covers the original predictions. Neither failed attempt wrote any adjusted answers.

## 2027-01-02 · Recalculate the thresholds from earlier measurements

The Spark recovered every adjusted prediction independently with exact fractions. Among the 1,152 held questions the examples-only self-play vote changed 394 answers, including 298 changes from pass to fail. All 768 example groups gave a larger mean score for the disclosed passes. The two threshold rules agree on every case. Direct outcomes remain pending.

## 2027-01-02 · Take a working wheel back into the design search

A geometry-only check on the Spark found 2,243 reversible changes to the internal carbon paths at three lower masses. The other 1,321 exceeded the balance limit. These counts informed [Second Split](second-split.md). We fixed how to refine and nominate designs before computing stiffness or observing any new loads. The same wheel has to deflect, recover and turn under feedback to meet both requirements.

## 2027-01-02 · Reconstruct the parent before changing the supports

The Spark reproduced all four spring stiffnesses and the eight signed reference angles of the registered parent. The second search preserves the first-round source of every descendant. The focused suite passed 76 tests. The two pending checks require a published menu and completed search.

## 2027-01-02 · Keep the starting carbon identities before elastic ranking

Both enumeration orders on the Spark agreed. An independent reconstruction checked every carbon identity and reversal. All 940 designs at 121,813.954 Da remove two eight-carbon chains and fill one two-carbon gap. The menus are public before the search for the strongest individual layout.

## 2027-01-02 · Exercise the sign ballot on prior gears

On the Spark we used 48 familiar queries and 16 historical controls to rehearse all three mass groups. The test checked 65,280 unpadded tokens with the GPT-OSS tokenizer, 18 weight identities, 77,824 stored digit scores and the complete 96-input control group. These are earlier wheels with artificial group assignments. The new finalists are still being sought. The focused suite passed 169 tests and deferred four.

## 2027-01-02 · Separate a self-play pass from a success by a different method

The Second Split grader follows the public spring choices and frozen sign forecasts into the same force field. It counts reused drawings separately for each method and holds invalid loads and failed recoveries against the score. The motion selector uses all nominations. The Spark passed 206 checks and skipped five awaiting measurements or earlier reports.

## 2027-01-02 · Freeze the single follow-up to Second Split

The original split gear reproduced its 32 successful starts from both archived step sizes. Its replacement will have to pass the same motion test and all eight static checks. The Spark passed 54 tests and skipped six awaiting results. Keep the winner rule fixed if no wheel passes the static tests.

## 2027-01-02 · Read the proposals without reading their grades

The Second Gears reader applied all 2,243 first moves without opening the new force panel. Six sampled wheels matched the original builder. Its score calculation recovered published Evolving Paths predictions for all 43 proposals from 19 player readouts and four prompt orders. A Parquet test covers angles wider than a signed 16-bit field and eleven-place probabilities. The Spark passed 112 tests with ten checks pending new reports.

## 2027-01-02 · Check the shared viewer before adding the lighter gears

Both offline renderers verified all 4,760 Split Paths visits, 3,072 Evolving Paths visits and 704 shaft launches after the change. A separate layout test exercised 48 real first-round shapes with synthetic scores, 18 nominations, mobile widths and downloads. The lighter wheels will join the gallery after their measurements are complete.

## 2027-01-02 · When the answer moves

[All 1,167,360 values](marker-order.md#the-predictions) repeated exactly on the Spark. Reversing just the cuts on the 480 previous drawings, the self-play designer kept 3 physical answers and returned to its old marker 152 times. The remaining 325 answers changed both. These are new prompts about the same machines.

## 2027-01-02 · Did the same cuts still win?

[The self-play designer](marker-order.md#does-it-follow-the-cut) scored 0.332441 with the cuts reversed. It lost 403 successful starts relative to the original list, larger than its original advantage of 103 over supervision. The paired interval for keeping the cuts minus keeping the marker was −0.3479 to −0.2750. Independently reconstructed all 40 sets of decisions and 20,000 resamples. All 39 focused tests passed on the Spark.

## 2027-01-02 · Can we train away a list effect?

[Shuffled Cuts](shuffled-cuts.md) will compare a fresh set of adapters trained on independently shuffled cut and opening lists with the original ones. Each group sees the same number of games. Set aside a new set of 480 drawings, beyond all the rotations through Three Neighbors. Use mean credit on its shuffled prompts as the primary comparison.

## 2027-01-02 · Where a second split helped the spring estimate

[The elastic calculation](second-split.md#which-springs-looked-promising) put all 16 finalists in the seven-carbon group inside the angular band. Both lighter groups remained above the ceiling. All 3,395 proposals and spring solves repeated on the Spark. Independently rebuilt the carbon sets, ancestry, rankings and margins. All 78 focused tests passed. The atomic force calculations have yet to run.

## 2027-01-02 · The 48 finalists stay distinct

[The 48 finalist inputs](second-split.md#check-the-model-choices) remained distinct after rounding to integer microdegrees. Reconstructed each input from the four stiffness ratios. The mixed batch contains 16 historical inputs as well, giving 256 contexts in four orders. The focused tests passed 172 cases with one waiting for model output.

## 2027-01-02 · Read back 3,395 wheels

The first full geometry check called a loader missing from the motion module. Switched to the locked spring report reader and added a regression test at all three masses. [Both traversals](second-split.md#recover-a-second-split) matched all 34,218,668 follower atoms and 50,603,401 bonds. Verified the totals separately from the carbon and hydrogen counts. The reader tests passed 17 cases with four waiting for later measurements.

## 2027-01-02 · Move both axes of the training game

The [prompt builder](shuffled-cuts.md#recover-the-questions-and-tokens) moves each label with its neighbors. Check that each payoff returns to the right physical cut and opening. All 43 available focused checks passed on the Spark. Four require input or motion reports.

## 2027-01-02 · Seven old rotations rejected

[Shuffled Cuts](shuffled-cuts.md#recover-the-questions-and-tokens) keeps 7,680 new wheel completions after screening against 345,638 earlier rotations. An independent check rebuilt the history, population and all 4,800 practice and test permutations. All 44 available checks passed on the Spark.

## 2027-01-02 · Same work for each physical cut and opening

The Spark reproduced [1,263,360 tokens](shuffled-cuts.md#recover-the-questions-and-tokens) including all three test views. Independently checked 491,520 rewards in the shuffled practice games. Although most displayed cells now point at a different score, the physical tables were unchanged. All 45 available checks passed.

## 2027-01-02 · Two ways to check each optimizer step

[The shuffled trainer](shuffled-cuts.md#run-the-shuffled-training) reproduced the original training plan and checked all 1,920 new lists on the Spark. For each of the three objectives, CPU tests matched PyTorch gradients both before and after undoing the permutations. Swapping the roles’ permutations failed the check as expected. The suite passed 177 tests with five then pending.

## 2027-01-02 · Keep the evaluation batches paired

[The readout check](shuffled-cuts.md#compare-both-sets-of-adapters) used the actual token receipts and synthetic scores in memory. Independently recovered 20,160 answers after applying each role’s mapping. No evaluation scores were generated with the model. The Spark suite passed 39 tests and skipped two pending training or predictions.

## 2027-01-02 · Replay the scoring rule on earlier data

[The new scorer](shuffled-cuts.md#measure-and-score-the-test-drawings) reproduced the earlier 7,680 wheels’ total of 552,146 successful starts. Independently recovered the scores, inspector regrets, retention and paired draws from test choices on that old panel. Six controls repeated 3,840 launches in both orders. The focused suite passed 47 cases with three waiting on predictions and simulations.

## 2027-01-02 · Thirteen wheels for eight signed tests

[Self-play and fixed opponents chose the same drawing](second-split.md#what-did-the-model-choose) at every mass. They selected the spring leader at one of three masses. The 77,824 mixed scores and 116,736 historical scores repeated on the Spark. None of the 19,456 shared control values changed. Independently recovered all 15 complete rankings. All 173 focused checks passed.

## 2027-01-02 · Watch all eight changes on each wheel

[Self-play improved 114 of 120 wheels](eight-moves.md#did-the-changes-help-along-the-way) in the screen. Choosing in sequence gained 124 starts over choosing on the original drawing. Always writing `00` beat self-play by 20 starts. The two traversals matched on 3,985,280 launches each. Independently recovered the masks and credits from the compressed work records. All 52 checks passed.

## 2027-01-02 · Most of the original advantage disappeared on the same answers

The [joint test](fine-cuts.md#does-the-advantage-survive) found a difference of nine successful starts and +0.000255 in work credit. Of 234 different answers, 107 switched winners. Both 1,399,040-launch traversals matched. Independently verified scores, start changes and all 20,000 draws for each comparison. All 60 tests passed.

## 2027-01-02 · Check the original advantage before any new training

The original mean advantage over supervision was 0.001661985. With the same answers at both finer settings it was 0.000255084. This meets the predeclared condition for training both views. The absolute change in the numerator was 172,880,035 against an allowance strictly below 204,224,726 on a common denominator.

## 2027-01-02 · Separate forward and reverse motion

For the [same 480 drawings](drive-modes.md#which-drive-accounted-for-the-change), self-play gained 96 torque starts at 20 fs and two under the joint test. The prescribed-speed lead held at seven. Rebuilt all 22 groups of matched starts and their work contributions from the underlying masks. All 44 tests passed.

## 2027-01-02 · The search lead reversed with direct contact

[Neither finalist beat Uniform](five-brake-design.md#did-either-finalist-beat-uniform). Both direct traversals matched across 2,560 launches and 866,880,000 integration steps each. The original 1,280 reference launches were reused. A separate reconstruction checked all 128 starts and the unrounded work ratios in both comparisons. The Spark passed 119 tests.

## 2027-01-02 · Keep the two halves of every option separate

The [Cut Permutations reader](shuffled-cuts.md#play-a-shuffled-game) recovered all 983,040 practice payoffs across both presentations after an Arrow round trip. Checked the full test path in memory with dummy model scores and prior practice measurements. The Spark passed 53 checks with five waiting for model choices, physics or exports. No new test measurements enter the practice tables.

## 2027-01-02 · Rebuild Five Brakes from portable rows

The 64,476,169 byte archive [covers 2,520 drawings](five-brake-design.md#try-a-two-cut-game), 39,529 completed wheels, 25,298,560 launches at 20 fs and both direct finalists. The CPU replay verified all 1,532,160 digit scores and 17,400 decisions. PettingZoo recovered the 1,920 practice games. The Spark passed 173 tests with one waiting for the separate model bundle.

## 2027-01-02 · Play Five Brakes from the public tables

Published [Five Brakes](https://huggingface.co/datasets/nicktitterton/atompile/tree/five-brakes) as a separate work in progress. An anonymous download verified the prompt-only sample, full tables and CPU replay. The practice games alone used 2,519,069 bytes with metadata. PettingZoo reproduced the first and last games. The updated table guide covers 1,236 tables. The Spark passed 202 checks, with one waiting for the adapters.

## 2027-01-02 · Test the marker maps before reading new model choices

The [Shuffled Players reader](shuffled-cuts.md#try-the-shuffled-players) checks both roles. A temporary fixture with 18 original projections and 18 test doubles verified all six tokenizer groups and 1,536 digit boundaries. The synthetic weights and scores stayed in Spark memory. The focused suite passed 103 cases with seven waiting for results or model releases.

## 2027-01-02 · The 395th wheel led the finer survey

The Spark completed 1,413,120 launches twice, including the unchanged gear. Four omitted double changes beat the prior best of 82 joint passes. Only two of the first 24 stayed in that group. The winners on coverage and matched work differ. A separate grading pass confirmed both nominations before direct contact testing. The first report writer collided on a metadata key. The fix retained both original traversals and validated the archived measurements against every record. All 68 focused tests passed. No paid compute.

## 2027-01-02 · Replay the 107 changes of winner

The offline results viewer compares four teams on 480 random drawings, isolates speed and torque and follows each of 128 starts down to five individual brake outcomes. The Spark checked both renderers against 279,552 fine test records, nine CSV comparisons and all earlier two cut results. All 36 focused tests passed. Only the results page loads the new data. The blind game stays separate.

## 2027-01-02 · Independent shuffles for designer and inspector

The second set of 18 GPT-OSS-120B adapters completed 5,040 paired steps in 53.3 minutes on the Spark. Reordering each player's gradients to physical moves reproduced every epoch. A separate pass verified the weights and the scores on the 1,920 practice drawings. The 480 test cases are still ungraded. 180 tests passed with two later fits pending. No paid compute.

## 2027-01-02 · Check the whole schedule before the new fits

The portable replay rehearsal found that the schedule builder tried to name both its source digest and its answer table choices. The digest now lives under votes. The test constructs and checks the complete schedule, then changes an answer to verify rejection. Selection, scoring, inputs and budgets stay fixed. The Spark passed 160 tests, with six waiting for real trials.

## 2027-01-02 · One physical game for both descriptions

The Spark recovered all 491,520 practice payoffs and both descriptions of all 2,400 drawings from Parquet. A separate in-memory rehearsal used artificial logits and previous launches to test complete scoring before observing the new answers. It round-tripped 307,200 scores and 4,320 decisions. It contributes no measurements. The focused suite passed 208 tests with eight awaiting outputs. The archive will require both real training and test records.

## 2027-01-02 · Keep the masked and visible projections separate

The CPU reader, live CUDA path and package checks cover all 36 per-role projection folders and both views of the test set. Before the fits, an isolated rehearsal on the Spark used synthetic weights and scores with the actual GPT-OSS tokenizer. The four test groups and 1,024 digit boundaries matched. The focused tests passed 285 with 15 awaiting results. Model release requires the real predictions and a separate GPU replay.

## 2027-01-02 · What falls outside the first 24 gears?

The [Two Cuts review](../site/README.md#how-far-down-the-shortlist) now plots every orientation with two edits against its 20 fs rank. Explore the shortlist size, jump to a candidate, inspect starts at both finer settings and export the matched work sums for all 1,129 wheels. Only two designs appear in both top 24 lists. All comparisons here use fields. On the Spark, 45 focused tests passed. In the offline ZIP, both the WebGL and canvas views reproduced every budget, the CSV and 289,024 fine start records. The earlier 1,092-wheel fine checks and 432 player matchups also passed in each renderer.

## 2027-01-02 · Check the same starts at three field settings

The [Fine Brakes reader](fine-cuts.md#compare-an-individual-start) joins all 1,920 random choices to 1,092 measured wheels and ranks all 1,128 edits of Uniform. The Spark replayed the 2,221 orientations through Parquet, including 20,000 paired draws, the two drive modes and 64-bit shared energy sums. A 32-bit trial export stopped before publication at the first large sum. The corrected reader recovered the exact integer values. The first 3,840 direct launches replayed. The learned wheel passed 73 starts under each method with just 69 in common. The focused suite passed 117 tests and skipped two pending final contact and release files.

## 2027-01-02 · Does the first position have an advantage?

[Separate Cuts](separate-cuts.md) will repeat the shuffled self-play fit with one change. Each marker can read the question and its own tokens, at the same positions as the first marker. The primary comparison uses the same 480 shuffled questions. Reversing intact options provides a second check. The original shuffled fit has finished. No test readouts or launches on these 480 drawings have been collected.

## 2027-01-02 · All lighter nominees missed the same two angles

[Second Split](second-split.md#what-stopped-the-lighter-gears) repeated all 221 LAMMPS states in reverse order on the Spark. An independent pass recovered 74 successful signs, 25 misses for excessive angle and five missed returns. Across contacts 2 and 6 every lighter wheel exceeded 40 millidegrees under each sign. All methods missed the eight-load target. The rule sends `second-09572b9533b3` to the motor for a diagnostic of motion alone.

## 2027-01-02 · Thirty-one ways to fill a gap

The closest [Second Split](second-split.md#what-stopped-the-lighter-gears) failure can gain 26.038 Da and remain under the mass target. The [repair study](two-atoms.md) will test all 31 two-carbon restorations and nominees from three groups of uneven exchanges. We know the geometry counts, balance and mass. The original diagnostic drive is in progress. No new stiffness or signed test was used to choose a repair.

## 2027-01-02 · Two Atoms search

Added the reversible geometry and matched spring runners. The first 87 checks passed on the Spark. The release tests for geometry and measured results await their ledgers.

## 2027-01-02 · Two Atoms drawings

Independent reconstruction confirmed 31 direct restorations, 212 reversible exchanges and three overlaps with previously screened drawings. The two traversals of all 318 proposals agreed exactly.

## 2027-01-02 · Two Atoms estimates

All 243 spring solutions matched under reverse traversal. Independent recovery found two predicted passes, both exchanges with net two carbons added. All 31 direct restorations remain in the registered test.

## 2027-01-02 · Two Atoms model inputs

Added the original control comparison and the five nominations per mass. The rehearsal with existing scores passed, including ties on the worst predicted sign and the total.

## 2027-01-02 · Two Atoms prompt resolution

Twelve restoration drawings give seven prompts at the registered resolution. All 36 exchanges have distinct inputs. Confirmed the 65,280 tokens, control indices, finalist assignments and exact rounded estimates before scoring.

## 2027-01-02 · Two Atoms signed test

The grader counts all 31 restorations exactly once, including the 19 outside the ballot. Synthetic cases cover a winner outside the nominations, an exchange-only success, a failed release, unresolved loads and a panel with no eligible motion test.

## 2027-01-02 · Conditional transmission trial

The new comparison recovers the original Split Drive control, uses the same spacing and accepts only a static success. A restoration without a nomination can still win. Checked the control and 77 tests on the Spark before any repair ballots or loads.

## 2027-01-02 · Brake Players release checks

Loaded 18 adapters and the original frozen GPT-OSS-120B on the Spark. Replayed all 47,880 readouts and 1,532,160 digit scores twice from the model bundle. All eight groups of hidden states and scores matched. Checked 173 tests ahead of the public download.

## 2027-01-02 · Brake Players on Hugging Face

Published [Brake Players](https://huggingface.co/nicktitterton/nanollm/tree/brake-players) as work in progress. Verified the public revision, read back the complete 35,863,536 byte reproducibility snapshot without credentials and ran 203 tests. The live supervised example reproduced both roles for `00000000000000XY`. A new drawing `X00Y002311200000` returned `1001002311200000` and opening 11. We did not score that example as a physics result.

## 2027-01-02 · Test the attention change on separate sequences

Matched hidden states, selected readouts and gradients to independent sequences with native GPT-OSS attention on CPU. The first 55 checks passed. Kept the shuffles, all 1,920 training examples and the original payoffs unchanged.

## 2027-01-02 · A worked example for the live reader

The published custom prompt returned cuts 11 and opening 11. Bound the exact drawing, both probability vectors and the model manifest before evaluating the 16 options with the indexed contact fields.

## 2027-01-02 · Separate Cuts contexts

Both traversals reproduced the first eleven groups and the 1,920 unchanged practice payoffs. Each of the 61,440 options forms an independent continuation of its own question in the same tokenizer. The two new groups move both halves of each option together.

## 2027-01-02 · Connect live decisions to physical scores

Added a CPU command for model responses and hand-entered designs. It checks the Uniform control, repeats all launches and recomputes options, ties and opening gains from saved masks and energy sums. The first 173 tests passed.

## 2027-01-02 · Separate Cuts training checks

Rebuilt the same 491,520 shuffled payoffs from the original games. Checked both branch resets, the three seeds, unchanged training examples and physical ordering in a suite with 194 passes. The full-model probe is still required before training.

## 2027-01-02 · Separate Cuts decision checks

Recovered 15,360 decisions from a synthetic four-view ledger in memory. Tests distinguish exact rounded ties, genuine score changes and signed zero. The full-model predictions are still ahead.

## 2027-01-02 · Separate Cuts paired scoring

Checked a constant game, a known gain, both reversal types and the resampling interval. The CPU suite passed 59 checks, with seven pending model or simulation results.

## 2027-01-02 · Replay the live example under load

The [worked example](brake-players.md#how-the-two-players-did) has one winner at both settings, pair 00. The designer chose 11, tenth at 20 fs and third across 5 fs and 1.25 fs. The inspector identified the largest opportunity on the first screen. It moved from opening 11 to 9 when we required both finer steps. The Spark repeated all 30,720 launches and a separate reconstruction from the energy and pass records agreed on every opening. This is a demonstration outside the two evaluation panels. The targeted suite passed 174 tests and skipped one optional local snapshot check.

## 2027-01-02 · A lighter gear kept the starts but lost static margin

The [closest Second Split miss](second-split.md#did-it-keep-the-32-starts) kept all 32 starts on both grids, with a minimum late speed of 90.5121% of target. It passed six of eight static checks. A 122.126 Da saving left work per unit mass down 0.0066%. The Spark reran 64,512,000 steps and the independent calculation agreed with all 384 intervals across the two wheels. All 60 targeted tests passed. The separate [two-carbon study](two-atoms.md) keeps its original acceptance rule.

## 2027-01-02 · Replay two full drives from AtomPile tables

[Second Gears](second-split.md#recover-a-second-split) packs 3,395 reversible edits, 1,536 model forecasts, 18 nominations, 104 individual load tests and 384 drive intervals. We checked the rebuilt geometries in both orders. On the Spark, eight complete motor reruns from the tables matched the pose and trace records. They cover both gears, step sizes and directions from the first position. The local package checks passed 104 tests.

## 2027-01-02 · Inspect all alternatives to a live prediction

[Which cut wins?](../site/README.md#which-cut-wins) compares a complete GPT-OSS example and reads custom records from the Python simulator. The browser reconstructed the work grades from pass flags and five-load energy sums. Both renderers checked 6,144 exported measurements across the two grading rules, the two gear exports, an image and a file with only the coarse simulation. Invalid inputs left the previous example available.

## 2027-01-02 · Open both split gears from Hugging Face

[Second Gears](https://huggingface.co/datasets/nicktitterton/atompile/tree/second-gears) is public as a work in progress. We downloaded the tables anonymously, checked both public revisions and replayed the nominations, load tests and drive grades. The Spark suite passed 133 checks. The [table guide](../examples/data/tables.html) and the experiment index now include 89 datasets and 32 experimental model releases.
