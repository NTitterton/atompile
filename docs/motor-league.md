# Design the gears with a steady motor

[Motor Repair adapter](https://huggingface.co/nicktitterton/nanollm/tree/motor-repair) · [Motor League data](https://huggingface.co/datasets/nicktitterton/atompile/tree/motor-league) · [Hardware test](#did-training-under-torque-improve-the-machine) · [First repair](#did-one-motor-repair-help) · [Check the numbers](#compare-the-released-machines-and-editors) · [Run a machine](#test-a-repair-with-a-constant-motor) · [Play a round](#play-one-training-round) · [Get training pairs](#export-measured-repairs-and-preferences)

Five settings specify a machine in this experiment. Two choose which surface atoms to remove from the S8 and H16 gears, two set the distance and offset of their axes, and one sets the initial tooth register. Both rotors are rigid. Each cut includes the hydrogens needed to cap the exposed carbon sites.

The [winner under a speed controller](permanent.md#which-machine-worked-on-new-installations) passed all four starts on 149 of 192 installations. With a [constant input torque](fixed-torque.md) the same mounting managed 10, compared with 13 for the original. That result prompted a new trial. What if the designer gets to observe both shafts speeding up and slowing down while it learns?

## Three searches and a reference

The [plan](../configs/motor-league.json) commits to the earlier [training budget](repair-training.md), training seed, mounting tolerances and 12 starting machines. We start two copies of each opening. Each round the tester chooses one installation per machine from 32 possibilities. They vary in starting tooth, shaft alignment, target speed, load and contact diameter. The designer sees the current machine and four measured launches. It makes four proposals. For each parent and its children we keep the same installation and run both directions from rest and from motion. The best of five survives. The opponent learns to push down the mean reward of the proposals.

| Search | Designer | Motor during search |
| --- | --- | --- |
| Motor | GPT-OSS-120B, starting at the supervised repair checkpoint and updating after every round | Steady torque |
| Frozen | The same GPT-OSS-120B, keeping its supervised weights throughout | Steady torque |
| Known | Local mounting changes with a known good pair of cuts, 000 and 059 | Steady torque |
| Speed | The [completed language model league](../reports/repair-league.json) | Prescribed input speed |

The four searches each have 24 rounds, 288 decisions and 5,760 launches. The three new ones need 17,040 launches between them. The first round of Motor and Frozen is shared since their checkpoints, offers and draws still coincide. We do not start Motor from the result of Speed.

## How to score a design

Use the [Fixed Torque acceptance checks](fixed-torque.md#hold-the-torque-and-let-the-shafts-move) with a nominal 16 pitches at a maximum timestep of 20 fs during training. In particular, stalling cannot earn credit even if the brake heats up. For a pass, divide the work that reaches the brake by the work it would absorb at full target speed. Cap that ratio at one. Give failures zero. Average the four credits and take the midpoint between their average and their minimum. This is the score used for selection and the final comparison.

During training alone, add a bonus of up to 0.05 to distinguish close calls. A completed, energy-balanced launch gets a value of one if all checks pass. Reduce it by a factor of $e^{-d}$ for each violation of size $d$ in the [listed units](../configs/motor-league.json). For example, a closest distance of 0.65 in contact diameters misses the limit of 0.68 by 0.03. With a unit of 0.06 its factor is $e^{-0.5}$. Missing speed, failed work accounting and early terminations get zero. Multiply the mean of these values by 0.05.

The six fields in an answer carry a diagnosis, both cut IDs and three mounting changes. The first field now groups ratio and speed problems together. The prompt reports both overall and late speed. The diagnosis term is supervised even in the league. The physical result depends only on the other five fields.

## Two ways to test what changed

**Take one machine to a new installation.** Select among each search's 12 final designs at 10 fs on the same 24 new installations with steady torque. Include the strongest of the six openings by the same test and carry all three machines from Fixed Torque without adjustment. Publish the choices before running the fine simulations. Changing the selection test alone could identify a better Speed design.

The primary result is the **Motor winner's mean score minus the Speed winner's** on 192 further installations at 5 fs. Comparing Motor with Frozen asks how much weight updates helped. Known tests a simple competitor that already has a promising pair of cuts. Count successes, failures, shaft travel and work on shared passes. Repeat the first 24 at 2.5 fs and the first 32 over 48 nominal pitches. Keep each installation together in 8,192 paired bootstrap draws, reporting the middle 90%.

**Ask for a single repair.** The last adapter can behave differently from the machine that survived a search. On another 96 installations ask the supervised, last Speed and last Motor adapters for one greedy edit each. All three get the same measured 20 fs motor prompt. Each starting machine appears 16 times. Commit all answers before measuring at 5 fs. Score every resulting design and every opening including failures, without a retry. Report Motor minus supervised as a separate diagnostic with the same interval, resampling within opening.

These comparisons cover the sampled installations at fixed checkpoints. One seed does not tell us how stable a learning algorithm is across retraining. Giving the designer another motor changes its inputs, rewards and eventually the installations chosen by its opponent. The search test covers that whole intervention. No result establishes long-term stability, manufacturability or efficiency under material losses.

## What changed during training?

**The [updating motor designer](../reports/motor-online.json) kept proposing different machines.** At each of its 288 decisions, at least two of the four replies produced different builds. Across the last six rounds it changed the current machine on 269 of 288 proposals. GPT-OSS trained with a fixed drive speed changed just [24 of the last 288](controls.md#how-far-did-the-searches-move). The motor, measurements and resulting histories differ across runs.

The updating designer ended with twelve distinct machines. All used cut 059 for the follower. Nine kept the driver intact and the other three used cuts 007, 008 and 010. The Spark ran the 24 rounds in 167 minutes alongside the inference service. Its measured peak tensor allocation was 2.95 GB. This implementation streams layers of the frozen base through memory, with repeated reads during decoding and gradient calculation.

| Steady motor search | Physical changes / 1,152 proposals | Accepted / 288 | Raised the physical score | Passing starts before / after retention |
| --- | ---: | ---: | ---: | ---: |
| [Updating GPT-OSS](../reports/motor-online.json) | 1,021 | 184 | 129 | 317 / 464 |
| [Frozen GPT-OSS](../reports/motor-frozen.json) | 1,006 | 167 | 111 | 321 / 439 |
| [Known cuts](../reports/motor-known.json) | 1,080 | 204 | 149 | 351 / 511 |

Each side of the last column has 1,152 starts. The accepted proposal maximizes the score **including** the proximity bonus. Only the fourth column counts how often the unmodified score improved. Each opponent learned to choose difficult installations for its own population. Compare the winners on the same installations to evaluate generalization.

**The frozen designer also proposed a variety of repairs.** It changed 244 of its last 288 proposals. Eight of its twelve final machines used the intact driver. The other four used cuts 007, 008, 040 and 055. Every follower again used cut 059. The shared first round contributed 240 of the 5,760 starts in each arm. Completing the frozen run on the Spark took 159 minutes. The Spark verified the recorded inputs, tokens, choices and contact measurements on CPU.

The diagnosis matched the simulator on 537 of 1,152 sampled answers during Motor and 407 during Frozen. This field receives a separate supervised signal. It cannot move a gear. After the first round, the two populations no longer necessarily face the same failures. The [single-repair comparison](#compare-the-editors) uses identical inputs to test the final policies.

## Which designs reached the steady motor test?

The Spark evaluated 54 physically distinct machines on 24 validation installations at a maximum timestep of 10 fs. The 5,184 starts took 350,662,408 integration steps. The table gives the selected positions in Å before installation errors. The lane index starts at zero. The first five groups were selected independently. The last three machines came from [Fixed Torque](fixed-torque.md) without further selection.

| Source | Lane | Driver / follower cut | Span | Axial | Register | Group mean score | Selected score |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Motor | 1 | 007 / 059 | 82.1 | 1 | 8 | 0.19372 | 0.26724 |
| Speed | 4 | 000 / 059 | 81.5 | −5.75 | 5 | 0.19162 | 0.29844 |
| Frozen | 0 | 000 / 059 | 81.6 | −2.5 | 8 | 0.16200 | 0.28220 |
| Known | 11 | 000 / 059 | 81.975 | −1 | 1 | 0.19847 | 0.26079 |
| Openings | 1 | 000 / 059 | 82.1 | −2 | 0 | 0.13040 | 0.27066 |
| Trained | — | 000 / 059 | 81.5 | −5.75 | 5 | — | 0.29844 |
| Original | — | 000 / 059 | 82.1 | −2 | 0 | — | 0.27066 |
| Rule | — | 000 / 059 | 81.6 | −4 | 0 | — | 0.18994 |

**Motor alone cuts the driver.** It removes the `upper-` carbon row on each S8 tooth, mask 64 in the [expanded menu](two-drives.md#how-much-can-the-teeth-change). Every winner uses the same H16 follower. Switching the selection test to torque picked the same Speed and Openings machines as the previous fixed-speed comparison. They duplicate Trained and Original. The eight roles therefore require six physical simulations per start.

The [selection file](../reports/motor-selection.json), [published before testing](https://github.com/NTitterton/atompile/commit/68c99109514bd34909b73cfdc68463750c0632f7), fixes the machines before any fine tests. Its SHA-256 is `ab1b32eb0c11c8d817c9b9e8407651a6282aee18bda27b69afe561c408fa24ca`. Selection favors machines that fit these 24 installations. The primary test uses another 192 and keeps the chosen machines fixed.

## What did the three adapters propose?

The [answers](../reports/motor-edits.json) fix all 288 edits. We [published them](https://github.com/NTitterton/atompile/commit/5b1d166db3dc0023cc7aad41aac6e5213668366a) before their 5 fs tests. All three adapters saw the same 96 measured openings, with 16 installations for each of the six starting machines. Each proposed exactly one change, which could leave the design unchanged. The commitment SHA-256 is `d80a3253aa4ad982deb14bef6320030ce8e63f8479753c3b00625218ed2efaac`.

| Greedy editor | Changed the machine | Moved a shaft | Chose cuts 000 / 059 | Different final machines | Matched the diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised | 50 | 6 | 80 | 11 | 58 |
| Speed | 62 | 0 | 93 | 9 | 62 |
| Motor | 67 | 48 | 95 | 16 | 62 |

**Motor often moved a shaft and almost always chose the same cuts.** Its most frequent adjustment shifted the axial position by −0.25 Å and left the spacing alone, on 37 requests. Eight more applied the same shift and widened the spacing by 0.125 Å. No editor changed the register. All three produced the same physical machine on 38 requests. Including the unchanged openings and sharing duplicate measurements within each request leaves 210 machine and installation pairs for the four starts.

The fault label is a separate prediction. Motor answered 005, insufficient clearance, on **all 96 requests**. The measured label was 005 on 62, excess support force on 21, speed or ratio on ten and no fault on three. An editor can therefore get 62 diagnoses right without distinguishing any cases. This behavior limits the value of its explanation even if a proposed machine works.

The Spark produced the proposals in 75 minutes alongside vLLM. A CPU pass checked the stored probabilities and the greedy choice of each of 1,728 fields, retokenized the prompts and reconstructed every edited machine. This check uses the saved distributions.

## Does it matter which installation gets each repair?

For the intact opening at 82.35 Å, Motor used the same physical edit 15 times out of 16. The answer without a diagnosis is one of just two choices for that opening. A policy could look useful by recognizing a familiar pair of gears even if the installation measurements did nothing.

The [reassignment check](../configs/motor-reassignment.json) is exploratory. We designed it after seeing all committed actions, while the fine tests were running and before inspecting their results. It leaves the original comparisons unchanged.

For each of the six openings, keep Motor's 16 answers with repetitions. Try every distinct one on all 16 installations of that opening. Compare the policy's actual mean score with the mean over all assignments, weighting a common edit by how often it was used. A positive difference means the policy placed its answers better than a random assignment of those same answers. This cannot tell us whether the decisive input was a specific sensor reading or some other part of the prompt.

Shuffle the 16 answers within each opening in 8,192 draws, preserving the four starts in every trial. The middle 90% of the shuffled means describes the effect of random reassignment. It is not a confidence interval for performance after retraining.

Also try 000 / 059 at the original mounting on all 96 requests. This reference changes no shafts and needs no measurements. The committed proposals and openings already supply this result on 95 requests. The combined diagnostic needs 272 machine and installation pairs. The existing test covers 159, leaving 113 additional combinations or 452 starts.

## Did training under torque improve the machine?

**There was no clear gain.** In the [comparison on 192 unseen installations](../reports/motor-comparison.json), Motor's score was higher 82 times, lower 82 times and tied 28 times. The mean difference from Speed was **+0.00304**, with a paired 90% interval of **−0.02505 to +0.03106**. The strongest result came from the original opening with an intact driver, follower cut 059 and 82.1 Å between the shafts.

| Machine | Mean score | Mean work credit | Passing starts out of 768 | Passed all four out of 192 |
| --- | ---: | ---: | ---: | ---: |
| Motor | 0.26719 | 0.46114 | 385 | 16 |
| Speed / Trained | 0.26414 | 0.46299 | 386 | 14 |
| Frozen | 0.24442 | 0.43500 | 367 | 12 |
| Known | 0.26033 | 0.44747 | 375 | 16 |
| Openings / Original | 0.29489 | 0.47917 | 399 | 24 |
| Rule | 0.20170 | 0.38034 | 317 | 5 |

Despite similar pass counts, **only two installations passed all four starts with both Motor and Speed**. Fourteen passed all four with Motor alone, twelve with Speed alone and 164 with neither. For the all-four success rate the paired difference was +1.04 percentage points [−3.13, +5.21].

The 4,608 starts took 624,964,032 integration steps. These installations are independent of the [earlier torque test](fixed-torque.md#what-happened-when-the-motor-could-slow-down), which used some of the same machines. Mean work credit counts failures as zero. The score puts half the weight on the worst of the four credits for each installation.

Updating the weights gave Motor an advantage of +0.02277 over Frozen with an interval of −0.00186 to +0.04694. The difference from Known was +0.00686 [−0.02113, +0.03426] and from Original was −0.02770 [−0.05006, −0.00553]. These are secondary comparisons for one training seed, without adjustments for testing multiple alternatives.

### Which starts changed?

Motor and Speed differ in the driver and in all three mounting settings. Comparing them measures the consequences of selecting these two machines together with their mountings. It cannot identify the effect of that cut alone.

| Machine | Moving forward | Moving reverse | Rest forward | Rest reverse | Clearance misses | Support overloads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Motor | 130 | 109 | 115 | 31 | 180 | 358 |
| Speed | 128 | 118 | 94 | 46 | 304 | 295 |

Each start column counts passes out of 192. The two failure columns count starts out of 768. Motor improved clearance, but overloaded the shaft more often. It missed the second-half speed target 198 times versus 171. Starting from rest, it gained 21 passes in one direction and lost 15 in the other. A start can miss several limits.

On the **280 starts both machines passed**, Motor delivered 9,877.42 eV to the brake from 9,941.38 eV of supply. Speed delivered 9,921.79 eV from 9,979.95 eV. The delivered fractions were 99.36% and 99.42%. The difference was −0.061 percentage points [−0.100, −0.021]. These high fractions describe rigid rotation with no internal losses. Measured against brake work at the target speed, the same starts delivered 92.68% and 93.09%. Motor transmitted slightly less work by both measures.

### Does the ranking depend on timestep or duration?

The repeats use the first 24 or 32 installations in the 192-installation test. They give no new independent cases. The two changes are separate. The smaller step keeps the original duration. The longer run keeps the original step.

| Machine | Half step, passes / 96 | All four / 24 | Triple duration, passes / 128 | All four / 32 |
| --- | ---: | ---: | ---: | ---: |
| Motor | 52 | 1 | 58 | 2 |
| Speed | 52 | 1 | 58 | 2 |
| Frozen | 56 | 4 | 68 | 7 |
| Known | 55 | 2 | 69 | 3 |
| Original | 58 | 2 | 69 | 4 |
| Rule | 45 | 0 | 58 | 1 |

Halving the maximum timestep to 2.5 fs changed 34 of 576 individual verdicts across the six distinct machines. **Every all-four verdict stayed the same.** Motor gained two starts and lost three. Speed gained four and lost one. The Motor minus Speed score difference was +0.00098 [−0.06434, +0.06710].

At 48 nominal pitches both machines fell from 67 to 58 passing starts on the same 32 installations. Motor gained two and lost eleven. Speed gained one and lost ten. The Motor minus Speed score difference was −0.00099 [−0.04823, +0.04522].

**Frozen led on the longer subset.** It had already passed 72 individual starts on these installations at the original duration. Its score over 48 pitches was 0.34513, compared with 0.24018 for Motor. The difference for Motor minus Frozen was −0.10496 [−0.17840, −0.03704]. Only three reverse starts from rest succeeded with Motor compared with 13 for Frozen. This is a secondary comparison on a small subset. It does not isolate the effect of duration from the choice of installations when comparing with the full test.

The [report](../reports/motor-comparison.json) includes 5,952 hardware starts across the three panels, with 1,099,641,696 integration steps. The Spark verified the checks at 507,226 sampled states.

## Did one motor repair help?

**Yes, compared with the supervised editor on these requests.** The Motor adapter raised the mean score by 0.03925 [0.01509, 0.06429]. It beat the supervised score 28 times, tied it 50 times and lost 18 times. All three policies saw the same coarse measurements from 96 new installations. The [fine outcomes](../reports/motor-repairs.json) include the 45 identical proposals from Motor and Supervised.

| One decision per installation | Mean score | Mean work credit | Passing starts out of 384 | Passed all four out of 96 |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 0.11839 | 0.20058 | 84 | 4 |
| Supervised | 0.20617 | 0.36730 | 154 | 5 |
| Speed | 0.23083 | 0.40755 | 171 | 6 |
| Motor | 0.24543 | 0.42677 | 179 | 7 |

Compared with supervision, Motor gained 41 starts and lost 16 for a net gain of 25. All four starts passed on three more installations but one previously complete installation lost its all-four pass. The all-four difference was +2.08 percentage points [−1.04, +5.21]. Compared with the editor trained at fixed speed, the mean score difference was +0.01460 [−0.01143, +0.03993]. The intervals use paired resampling within each opening, holding the six opening frequencies fixed.

On the 138 starts where Motor and Supervised both passed, brake work was nearly identical, 4,805.94 eV against 4,806.10 eV. Motor needed 4,847.03 eV in supply and Supervised 4,848.68 eV. The difference in delivered fraction was +0.030 percentage points [+0.003, +0.061]. More starts succeeded, with little change in work on shared successes.

### Was the improvement spread over the six openings?

Each row covers 16 installations. These are the **starting machines**. An editor can change the teeth, span, offset and register.

| Driver / follower | Span in Å | Axial in Å | Register | Unchanged | Supervised | Speed | Motor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 000 / 000 | 82.35 | 0 | 0 | 0.00000 | 0.20783 | 0.23717 | 0.20914 |
| 000 / 059 | 82.1 | −2 | 0 | 0.33750 | 0.33750 | 0.33750 | 0.35854 |
| 000 / 060 | 81.1 | −5 | 0 | 0.03474 | 0.19317 | 0.24098 | 0.37623 |
| 028 / 059 | 79.75 | 6 | 0 | 0.11392 | 0.15991 | 0.15991 | 0.10567 |
| 005 / 059 | 80.5 | −6 | 3 | 0.04394 | 0.15838 | 0.22914 | 0.23603 |
| 000 / 059 | 81.6 | −4 | 0 | 0.18027 | 0.18027 | 0.18027 | 0.18696 |

The 000 / 060 opening accounts for 77.7% of Motor's net score gain over Supervised. On 13 of its 16 installations, Motor replaced the follower with cut 059 and moved it by −0.25 Å. Across the other five openings the mean gain was only 0.01049. On 028 / 059, Motor's mean fell below even the unchanged score. These are descriptive comparisons. They do not show transfer to unfamiliar gears.

The underlying prompt measurements used 384 starts at 20 fs on the Mac. The Spark produced the model answers, ran all 840 distinct fine starts and verified 57,735 sampled states. Each opening or edit is measured once per installation, even if several policies propose it.

### Did the editor match repairs to installations?

**The chosen assignment did a little better than average, but the evidence is weak.** Motor scored 0.24543. The same 96 proposals randomly reassigned within opening would average 0.23638. The difference was +0.00905. In 8,192 shuffles, 873 (10.7%) matched or beat Motor. The middle 90% of shuffled scores ran from 0.22392 to 0.24865.

| Assignment | Mean score | Starts passed out of 384 | All four out of 96 |
| --- | ---: | ---: | ---: |
| Chosen by Motor | 0.24543 | 179 | 7 |
| Expected with random assignment | 0.23638 | 173.5 | 6.5 |
| Cuts 000 / 059, unchanged mounting | 0.23337 | 173 | 6 |

The fractional counts are exact averages over possible assignments. The [exploratory check](#does-it-matter-which-installation-gets-each-repair) used 452 extra starts and 60,261,664 integration steps. The Spark checked 31,053 sampled states. Read the [measurements and estimates](../reports/motor-reassignment.json) alongside the editor results.

**A fixed rule came close.** Choosing 000 / 059 and leaving the shafts alone beat supervision by 19 starts. The model gained six more starts relative to the rule, with a score difference of +0.01206 and a paired 90% interval of −0.01330 to +0.03725. On the 155 starts that both passed, Motor delivered 5,344.71 eV and the rule delivered 5,344.04 eV.

For the 000 / 060 opening, the rule passed 32 starts, Motor passed 41 and random assignment of Motor's proposals would average 37.625. For 028 / 059, the rule passed 19, Motor passed 15 and random assignment would average 18.125. Favoring a particular edit on a familiar machine and choosing the best edit for each installation are different abilities. These results leave the second uncertain.

## Play one training round

[MotorDuel and MotorRound](../src/nanollm/workshop/motor_env.py) run one lane of the 120B training game on a CPU in a source checkout. Install the `rl` and `train` extras, [build the native kernels](../AGENTS.md#checks) and run from the project root. The environment uses the training code for observations and rewards. It does not open a checkpoint or train the players.

**MotorDuel** is a [PettingZoo game](https://pettingzoo.farama.org/api/aec/). The tester sees the parent and 32 candidate installations. It chooses one. The designer sees the four starts and commits four six-field commands together. Each applies to the same parent. The simulator measures all four proposals. The designer receives their mean training reward and the tester its negative. The highest training score among the parent and the proposals determines the retained hardware. Ties favor the earliest option, starting with the parent.

These are the actual first four commands from lane zero of the [Known search](../reports/motor-known.json). Known supplies the diagnosis and fixes the cuts. The tester chose offer six. Round, lane and offer numbers start at zero.

```python
from nanollm.rival.duel import DESIGNER, TESTER
from nanollm.workshop.motor_env import MotorDuel

moves = ["006000059000002000", "006000059007000000",
         "006000059000004001", "006000059004005015"]
game = MotorDuel(workers=2, render_mode="ansi")
try:
    game.reset(options={"round": 0, "lane": 0})
    assert game.agent_selection == TESTER
    game.step(6)
    assert game.agent_selection == DESIGNER
    print(game.render())
    game.step(game.bench.encode(moves))
    reply = game.infos[DESIGNER]
    print(reply["rewards"], reply["advantage"], reply["choice"])
    print(reply["retained"], game.rewards)
    assert game.rewards[TESTER] == -game.rewards[DESIGNER]
finally:
    game.close()
```

On the training host, command three won with `[0, 59, 82.35, 0.75, 1]`. The mean reply reward was 0.66059. Choice zero would retain the parent. For a new game use `game.reset(seed=721)`. To continue from a retained design with fresh offers, pass `options={"parent": reply["retained"]}`. To replay a later round, also specify `round` and `lane` with the appropriate parent from the prior round. A training round uses its recorded offer schedule regardless of the random seed supplied to reset.

**MotorRound** is the [Gymnasium](https://gymnasium.farama.org/api/env/) version with the installation already chosen. A reset returns a 42-value design vector and four 24-value launch rows. Each row extends the [22 repair features](../src/nanollm/rival/features.py) with the overall and late speed deviations divided by their respective tolerances of 0.2 and 0.1. Both are clipped to ±3, with −3 for unavailable speed. Raw values and the training prompt are available in the accompanying information. The two-player game flattens this state to 138 entries for the designer. The tester receives 266 entries.

```python
from nanollm.workshop.motor_env import MotorRound

with MotorRound() as env:
    state, info = env.reset(seed=721)
    print(info["prompt"])
    actions = env.action_space.sample()
    print(env.decode(actions))
    retained, reward, done, truncated, result = env.step(actions)
    print(result["summary"], result["choice"], result["payoff"])
```

Use `options={"request": request}` for a physical [request](../examples/briefs/repair.json). One episode ends at the promotion decision. The action has four rows of six legal **indices**. Use `encode` for code strings because the cut IDs skip some integers. The result includes the five physical grades, four shaped rewards and per-action advantages. Each advantage subtracts the mean payoff of the other three replies. The diagnosis does not affect motion. The live experiment also updates a tester across twelve lanes and teaches the diagnosis separately. These two environment interfaces leave those updates to the caller.

## Reproduce the steady motor search

Use the [repair training environment](repair-training.md), [compiled kernels](../AGENTS.md#which-native-code-do-i-need) and pinned tokenizer. Start from the original supervised and self-play training directories. The [three search arms](../scripts/workshop/motor_play.py) have independent locks. The Frozen replay reads the first Motor round, so finish Motor first. Known can run on a CPU in parallel. It uses the tokenizer to record comparable prompt lengths.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/motor_play.py known --workers 4
python scripts/workshop/motor_play.py motor --workers 4
python scripts/workshop/motor_play.py frozen --workers 4
for arm in known motor frozen
do
    python scripts/workshop/motor_play.py "$arm" --verify --contacts --tokens
done
```

Use `--rounds 1` to check the first round. Repeating the original command checks all committed rounds and proceeds with the next. On a shared Spark, add `--guard-service` to both language model runs to yield to pending inference requests on the local vLLM metrics endpoint. The streamed 120B runner caps the Torch allocator at 3.75 GiB and checks a 6 GB host memory reserve. `--reserve-gb` separately protects disk space.

Each message gives the exact cut names and site counts, inertia, alignment and probe readings including an atom pair near contact. Readings at the threshold retain extra digits to avoid rounding onto a passing value. The designer sees the four launches of its parent. It has no access to results of its proposed changes before committing all four.

The [trainer](../src/nanollm/workshop/motor_play.py) saves conditional probabilities, actions and hashes of the activations. For each update it runs the optimizer twice from the same prior weights, moments and behavior states. It requires exact agreement on all adapter and optimizer tensors before committing. It then releases the temporary hidden states. To repeat the gradient calculation later requires a model run. The CPU check recovers the choices, tester updates and resulting machines from the recorded data. Add `--portable` to `--verify` to do those checks without private weight or optimizer files.

## Compare the selected machines

The [panel runner](../scripts/workshop/motor_panels.py) integrates identical builds once per installation, even when multiple searches produce the same result. It preserves the multiplicity of lanes when computing the validation averages.

```sh
python scripts/workshop/motor_panels.py validation --workers 4
python scripts/workshop/motor_panels.py select
python scripts/workshop/motor_panels.py select --verify
```

Publish `reports/motor-selection.json` before testing. Set `CHOICES` to its printed SHA-256 digest. The runner reconstructs the selection from the full validation measurements before accepting that file.

```sh
for panel in test refine endurance
do
    python scripts/workshop/motor_panels.py "$panel" --workers 4 --sha256 "$CHOICES"
    python scripts/workshop/motor_panels.py "$panel" --verify --contacts --sha256 "$CHOICES"
done
python scripts/workshop/motor_panels.py measure --sha256 "$CHOICES"
```

## Compare the editors

[The editor test](../scripts/workshop/motor_live.py) measures each opening under steady torque. Only `predict` requires the 120B model. Use the same inference guard as above when sharing a GPU. The verification path checks all 1,728 greedy fields against the stored distributions and retokenizes the questions with `--tokens`.

```sh
python scripts/workshop/motor_live.py readings --workers 4
python scripts/workshop/motor_live.py readings --verify --contacts
python scripts/workshop/motor_live.py predict
python scripts/workshop/motor_live.py predict --verify --tokens
python scripts/workshop/motor_live.py commit
```

Publish `reports/motor-edits.json` and use its digest as `EDITS`. An unchanged design counts as a response. All policies that propose the same machine on the same request get the same measurement.

```sh
python scripts/workshop/motor_live.py test --workers 4 --sha256 "$EDITS"
python scripts/workshop/motor_live.py test --verify --contacts --sha256 "$EDITS"
python scripts/workshop/motor_live.py measure --sha256 "$EDITS"
```

### Repeat the reassignment check

After completing and verifying the editor test, run both commands in the training checkout. The first uses the published [edits](../reports/motor-edits.json) and their original receipts. It measures only previously unseen combinations. The second checks the saved results and recomputes contact forces at the sampled angles for those additional starts.

```sh
python scripts/workshop/reassign_motor.py --workers 2
python scripts/workshop/reassign_motor.py --verify --contacts
```

For opening `k`, form a 16 × 16 matrix. Row `i` uses the installation of request `k + 6*i`. Column `j` uses the machine that Motor proposed for request `k + 6*j`. The actual score is the mean of all diagonals. The expected score after random reassignment is the mean of all cells in the six matrices. This counts distinct assignments of repeated answers correctly.

The archive's `assignment` split preserves this multiplicity in `members`. Each of the 96 IDs has one `motor` and one `rule` entry, plus 16 `assigned` entries indexed by column. Join to `panels` and `measurements` by ID and candidate. The 1,088 starts in this split include 636 already recorded in `editor`. Do not count them twice. Withhold both complete splits from training.

## Test a repair with a constant motor

The `nanollm steady` command measures the two freely accelerating shafts on a CPU. Use the [base installation](repairs.md#make-two-edits-on-a-cpu) with a C11 compiler. It builds temporary kernels and can run offline from a wheel. It needs no training packages, model weights or existing run folders. Run these commands once in fresh destinations.

```sh
nanollm steady runs/steady --edit 006000059005007000
nanollm steady runs/fine --request runs/steady/proposed.json --panel refine
nanollm steady runs/long --request runs/steady/proposed.json --panel endurance
```

With no input request, the first command uses [the example brief](../examples/briefs/repair.json) and the [hand-written edit](#ask-for-a-repair-under-steady-torque). Use `--request` to supply your own starting machine, installation and operating conditions. Omit `--edit` to test it unchanged. The main run uses 5 fs and 16 nominal pitches. `refine` halves the maximum timestep and `endurance` triples the target duration. Optionally set `--workers` to an integer from one through four. The default is two.

| Machine on the example brief | Passes | Score |
| --- | ---: | ---: |
| Opening | 0/4 | 0 |
| Edited | 4/4 | 0.89863 |
| Edited, smaller step | 4/4 | 0.89496 |
| Edited, longer run | 3/4 | 0.34858 |

On the Mac, the longer warm reverse drive exceeded the 8 nN support limit at 1,288.49 ps, after the 672 ps short test had ended. Its peak was 9.03 nN and the mean speed in the final half was 88.93% of target, below the required 90%. The score gives equal weight to average and worst credit. One failure brings the worst credit to zero. Use the trial as a worked example. An individual contact trajectory can depend on the computer and integration settings.

Use `nanollm steady runs/from-answer --example example.json` with the Motor Repair example or a single response saved by the editor below. The command reads only the opening, installation, chosen move and proposed machine. It checks the six greedy choices if given probabilities. It runs the action from scratch and ignores saved scores. To check the original prompt and measurements use the editor's `--replay` option. A repeat of the opening uses one set of measurements with `unchanged` set to true. Neither a repeated edit nor an omitted edit produces a `proposed.json`.

### Inspect the closest atom pair

Open `runs/steady/contact.html` or the [included comparison](../examples/assembly/contact.html) in a browser. Choose one of the four starts. The ring marks the contact in an axial view of both gears. The two enlarged views use the same scale and center each machine on its own limiting atom pair. Rotate the view about the line joining those two atoms to inspect up to three bonds on either side. Each side shows a single instant. The two minima can occur at different times. The separately reported peak load can also occur at a different time.

The gear simulator uses the minimum of $r/\sigma$, where $r$ is the center distance in Å and $\sigma$ depends on both element types and the installation. The [reader](../src/nanollm/rival/steady.py) independently finds the limiting pair from the two sets of site coordinates, accounting for the three different contact diameters. Site numbers are zero-based in the full assembly. The follower starts at `driver_count`. The two geometry files can have different site counts and indexing.

In the cold forward launch above, the closest pair on the original assembly was H2132 and H13638 at 403.765 ps. The distance was 1.782 Å, 0.6703 times the contact diameter. On the edit it was H2348 and H11446 at 286.880 ps, 1.908 Å or 0.7180. The cutoff is 0.68. The moments of closest approach and greatest bearing force can differ.

```python
import json
from pathlib import Path
import numpy as np

root = Path("runs/steady")
report = json.loads((root / "result.json").read_text())
case = "cold_forward"
for design in ("opening", "proposed"):
    run = report[design]["cases"][case]
    m = run["result"]
    if run["inspection"] is None:
        print(design, m["reason"])
        continue
    hit = run["inspection"]
    with np.load(root / design / "rotors.npz", allow_pickle=False) as parts:
        xyz = parts["local_angstrom"]
        split = parts["driver_count"].item()
    with np.load(root / design / (case + ".npz"), allow_pickle=False) as data:
        index = np.where(data["steps"] == hit["closest_step"])[0].item()
        frame = dict(zip(report["columns"], data["motion"][index], strict=True))

    def rotate(pos, angle):
        c, s = np.cos(angle), np.sin(angle)
        return pos @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])

    xyz[:split] = rotate(xyz[:split], frame["driver_rad"])
    xyz[split:] = rotate(xyz[split:], frame["follower_rad"])
    xyz[split:] += [m["span_angstrom"], 0, m["axial_angstrom"]]
    pair = hit["pair"]
    delta = xyz[pair["follower_index"]] - xyz[pair["driver_index"]]
    np.testing.assert_allclose(delta, pair["delta_angstrom"], atol=1e-10, rtol=0)
    print(design, frame["time_ps"], np.linalg.norm(delta), pair["r_over_sigma"])
```

Each `rotors.npz` contains local coordinates, atomic numbers, the split index and a bond list. The starting tooth is already incorporated. Each seated launch has a separate motion archive with 64 samples per nominal pitch and additional samples for extrema, middle and end. Use the step numbers or `time_ps` for timing. The four directions and initial conditions use the same names as [Fixed Torque](fixed-torque.md). The full integration produced the summary fields. A gear pair that cannot seat has no motion file. All output directories include the original drawing license.

## Ask for a repair under steady torque

You can pose the question, try a change yourself or ask the 120B model. Use the [source checkout](../AGENTS.md#checks) with the training dependencies. The CPU path uses the same physics and code grammar with no GPU, checkpoint or remote API. Edit a copy of [the example brief](../examples/briefs/repair.json) to change gear cuts, alignment errors, tooth indexing, pitch time, brake load or contact diameter.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/workshop/motor_editor.py --observe --request examples/briefs/repair.json
python scripts/workshop/motor_editor.py --edit 006000059005007000 --output runs/manual-motor.json
python scripts/workshop/motor_editor.py --replay runs/manual-motor.json
```

The **manual** answer splits into `006 000 059 005 007 000`. It diagnoses a support overload, keeps the driver intact, cuts the follower, reduces the axis spacing by 0.5 Å, shifts the follower by −3 Å and keeps the register. For this example the four fine launches went from zero passes to four, raising the score from 0 to 0.89863. The example is outside the held-out study. Changing only the diagnosis has no effect on the motion. The editor reads four 20 fs trials and tests both the proposed and original mountings at 5 fs. It saves the actual failures, including several simultaneous failures in one start. A replay checks the original observations, applies the edit again and recomputes the scores and contacts from the saved samples.

### Get the released motor adapter

Use the [Hub extra](data.md#install-just-the-reader) in the source checkout. The following retrieves the **59 MB adapter** and its first test response. It does not download GPT-OSS. Run the second command with a C11 compiler and a new destination. It measures the action again, with no language model or GPU.

```sh
python scripts/download_experiments.py motor-repair
nanollm steady runs/first-motor --example artifacts/experiments/motor-repair/example.json
```

**This example fails.** On request zero the model read 874 tokens and answered `005 000 059 000 001 000`. It reported insufficient clearance. The simulation's diagnosis was excessive support force. The model changed the follower to cut 059 and shifted it along its shaft by −0.25 Å. At 5 fs the maximum force over all four starts fell from 14.48 to 11.19 nN. Each start still exceeded 8 nN, and all four now missed the second-half speed check. The original and the proposed machine both scored zero.

For the checked loader, use the exact experiment folder that the download command restores. The public branch includes an additional license and an expanded model card, so its manifest differs. The [export receipt](../reports/motor-repair-export.json) pins the original. The [PEFT check](../reports/motor-repair-peft.json) found zero error on the projection probes and 201,027 unchanged output rows. The [Transformers check](../reports/motor-repair-transformers.json) checked the actual tokenizer and adapter layout. Neither probe measures how well the model repairs a machine.

```sh
MODEL=4b196b05bf859cfaa1cba8ab366b2967b35d6ae2cbaa13bfea6ff3374f8d6f9e
```

### Get a fresh answer

Use the [pinned base checkpoint](comparison.md) with Motor Repair. A new answer requires a CUDA machine with the model files and streaming environment. Add `--guard-service` when sharing the Spark with vLLM. To reproduce a recorded answer on CPU, use the last command alone with the downloaded `example.json` in place of `runs/my-motor.json`.

```sh
python scripts/workshop/motor_editor.py --request examples/briefs/repair.json \
    --model-sha256 "$MODEL" --output runs/my-motor.json
python scripts/workshop/motor_editor.py --replay runs/my-motor.json
```

If the complete base model and its tokenizer are already loaded into Transformers, [MotorPolicy](../src/nanollm/workshop/motor_editor.py) attaches the PEFT weights and constrains each next token. Use a fresh base with no other adapters. In the example below, `model`, `tokenizer` and `manifest_sha256` are supplied by the caller.

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from nanollm.rival import bench, command
from nanollm.workshop.motor_editor import MotorPolicy

folder = Path("artifacts/experiments/motor-repair")
agent = MotorPolicy(model, tokenizer, folder, sha256=manifest_sha256)
build, stress = bench.request(command.read(Path("examples/briefs/repair.json")))
with ThreadPoolExecutor(2) as pool:
    trace, results = agent.repair(pool, build, stress)
print(trace["prediction"]["code"], results)
```

Quantization and arithmetic can change the greedy choice. The held-out experiment uses the streamed native checkpoint throughout.

### Try the same edit on two installations

We ran the exported adapter with the full GPT-OSS-120B base on the [example brief](../examples/briefs/repair.json), outside the editor test. The Spark took 5 minutes 33 seconds to simulate the observations, decode the six fields and test the reply while sharing the device with vLLM. The [recorded answer](../reports/motor-example.json) includes the 874-token prompt, six conditional distributions and all twelve measured trajectories.

**The two examples have the same opening and the same edit.** Both start with 16,400 atoms and end with 15,792. The answer `005 000 059 000 001 000` changes the follower teeth, shifts it by −0.25 Å and leaves the shaft spacing at 82.35 Å. The simulator reports support overload as the main fault on both openings. On the example brief the model gave clearance 56.61% and support 34.97%. Those are probabilities of the first token. More than one limit can fail.

| Four starts at 5 fs | First held-out request | Example brief |
| --- | ---: | ---: |
| Opening passes | 0 | 0 |
| Edited passes | 0 | 3 |
| Peak support, opening | 14.48 nN | 15.04 nN |
| Peak support, edited | 11.19 nN | 7.66 nN |
| Edited score | 0 | 0.34686 |

On the brief, only the reverse start from rest failed after the edit. Its late speed reached 88.10% of target, below the required 90%. The earlier [hand-written edit](#ask-for-a-repair-under-steady-torque) makes larger changes and passed all four. These examples illustrate the sensitivity to the installation. Use [the complete test](#did-one-motor-repair-help) to compare methods.

Run the command below from the repository to replay the fresh edit with the CPU simulator. Open `contact.html` in its output directory. Use the [first example command](#get-the-released-motor-adapter) for the other installation. The Spark replayed both cases with the base wheel and no Torch. All 16 individual pass decisions, failure lists and brake work readings matched the saved outcomes exactly on that host.

```sh
nanollm steady runs/brief-motor --example reports/motor-example.json
```

## Read Motor League

[The table guide](../cards/motor-league.md) separates decisions during development from two kinds of held-out measurements. For each of the 852 distinct parent decisions the training records preserve the four 18-digit answers, probability of each allowed number given the preceding fields, assignment of credit and survival of each child. The 384 opening measurements for the separate first-edit test live in the `editor` split. Its `assignment` companion reuses the same installations with other proposed repairs. Withhold both splits from training. The item called `installation` in a structured row uses normalized errors. Use the physical quantities in `measurements` when comparing the actual applied torques.

For a training prompt `motor.000.00`, read its four initial launches in `measurements` at candidate 0 and compare them with the sixteen child launches at candidates 1 through 4. The same ID and candidate numbers join them to `decisions` and `replies`. A candidate with better early speed can still lose for approaching too closely late in a run. Frozen begins from the same physical choices and uses this first round only once.

### Build offline examples for the same game

The [training iterator](../src/nanollm/workshop/motor_examples.py) reads only `decisions`, `offers`, `replies` and `measurements`. It replays the two environment turns using the recorded actions and measurement tables. It uses no fresh integration and cannot score hypothetical actions. Use the live game above to try different answers. In a checkout with the `rl`, `train` and `hub` extras, use the following once the Motor League edition is installed in the [table guide](../RELEASE.md#download-selected-tables).

```python
from collections import Counter
from pathlib import Path
from atompile import tables
from atompile.snapshot import Snapshot
from nanollm.workshop.motor_examples import TABLES, rounds

name = "motor-league"
picks = [(k, "train") for k in TABLES]
info = tables.obtain(name, tables=picks, limit_mb=64)
db = Snapshot(Path("artifacts/tables") / name, sha256=info["manifest"])
totals = Counter()
for sample in rounds(db):
    totals[sample["arm"]] += 1
    if sample["id"] == "known.000.00":
        print(sample["menu"].shape, sample["offer"], sample["action"].shape)
        print(sample["rewards"], sample["choice"], sample["retained"])
print(totals)
```

Each example has the tester's `menu` and chosen `offer`, the designer's `observation` and prompt, a 4 × 6 integer `action`, a 4 × 6 × 61 table of conditional field probabilities and four per-reply advantages. Use the six raw numbers in each entry of `codes` to index the probabilities. The action indices refer to positions in each field's allowed list. They can differ from the literal code numbers. The mean training payoff is `reward`. `physical` contains the five scores without shaping, beginning with the parent. `next_observation` is the retained machine under the current installation, at the end of the game. A new round changes the installation.

The four training tables and their metadata take **6,541,462 bytes**. Expect 288 Motor decisions, 276 Frozen and 288 Known. The first twelve decisions are shared between Motor and Frozen. The Known control uses the measured diagnosis as its first field. Exclude it from estimates of learned diagnostic accuracy. The iterator rebuilds the offers, proposals, rewards, training prompts and survival decisions. It keeps the original floating-point labels after checking consistency. The Spark checked the 288 decisions in each run, including both copies of the first twelve. The per-proposal rewards agreed exactly for Motor and Frozen. For Known, which originally ran on the Mac, the maximum discrepancy was 5.56 × 10⁻¹⁷. Every retained machine, prompt, chosen offer and vector of four advantages agreed. The tester and designer payoffs summed to zero within 1.12 × 10⁻¹⁶.

### Export measured repairs and preferences

To teach a new editor, [install the reader with Hub support](data.md#install-just-the-reader) and download three training tables. They take **5,419,665 bytes** including the manifests, definitions and credits. The second command works offline on CPU without Torch or a simulator. Use an empty path that does not exist yet.

```sh
atompile download motor-league --table decisions train --table replies train \
    --table measurements train --limit-mb 6
atompile repair-set artifacts/tables/motor-league runs/motor-lessons --torque
```

The [exporter](../src/atompile/motor_set.py) compares the parent with four proposals using the [physical work score](#how-to-score-a-design) at 20 fs. It leaves out the training bonus. The released Motor adapter predates these labels. All 17,040 starts here belong to training. The held-out comparisons above use separate installations.

| Required gain, strictly greater than | Supervised repairs | Preference pairs | Pairs choosing no change | Pairs rejecting no change |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 396 | 592 | 196 | 173 |
| 0.05 | 277 | 568 | 190 | 172 |

Pass `--min-gain 0.05` and a new output path for the second row. Compare `selection.json` from the default run with the [counts and checksums](../reports/motor-lessons.json). Use each `id`, the SHA-256 of the original prompt, to join these files.

- `supervised.jsonl` pairs the `prompt` with a `completion` that beats holding the parent fixed.
- `preferences.jsonl` compares the best and worst observed machines in `chosen` and `rejected`. Keeping the machine as it stands can be a good answer.
- `measurements.jsonl` records all requests, including ties. Its `observations` list preserves the original decision, candidate, proposed `code`, resulting machine, four pass flags, grade and retention. Candidate zero is the parent. Its `code` is null because the exporter constructs a hold command.

**The diagnosis in an answer comes from the parent measurements.** An editor can name the wrong fault and still improve the machine. Each `command` keeps the physical edit and uses the measured diagnosis. This changes the first field of 1,323 of 3,408 proposals. Use `code` for the original predictions and exclude Known, which copies the measured fault. Code 007 includes speed and ratio faults under torque. Keep these examples separate from [prescribed-speed repairs](rivals.md#train-on-both-gpt-oss-leagues).

The 852 decisions contain **826 distinct prompts**. The 26 repeats share the full machine, installation and diagnosis. Count a build once per decision even if different edits clip to the same limits. The `representative` command for equivalent edits favors holding the machine, then the first in lexical order. In all, the data contain 3,847 distinct prompt and build combinations. All options tied in 234 prompts.

Rank each build by its mean grade across occurrences, breaking ties the same way. Seven builds had a nonzero spread in repeated grades, all below 2.5 × 10⁻⁹. The exporter records `score_ranges` and tests the minimum grade of the best build against the maximum of the comparison build. Never split the two types of examples for one prompt across training and evaluation.

#### How often did the training bonus change the choice?

Across the original 852 decisions, 410 offered a physical improvement over the parent. The league kept an improvement 383 times. On **71 decisions** the retained design scored below the physical best, including **19 below the parent**. Only one gap exceeded 0.01. In `motor.014.01` the league kept the fourth proposal with grade 0.10152 when the first reached 0.11677. These counts describe choices among proposals already made. Removing the bonus during training could also change which proposals the model makes.

```python
import json
from pathlib import Path

out = Path("runs/motor-lessons")
by_decision = {}
with (out / "measurements.jsonl").open() as rows:
    for line in rows:
        for obs in json.loads(line)["observations"]:
            by_decision.setdefault(obs["id"], []).append(obs)

below_best = below_parent = large_gap = 0
for key, choices in by_decision.items():
    assert [r["candidate"] for r in choices] == list(range(5))
    kept, = [r["grade"] for r in choices if r["retained"]]
    gap = max(r["grade"] for r in choices) - kept
    below_best += gap > 0
    below_parent += kept < choices[0]["grade"]
    large_gap += gap > 0.01
print(len(by_decision), below_best, below_parent, large_gap)
```

### Compare the released machines and editors

The [AtomPile reader](data.md#install-just-the-reader) can recompute the results from three tables per split. The commands below use the **Motor League** edition of the [table guide](../RELEASE.md#download-selected-tables). They do not run a training job or a simulator.

```sh
atompile compare motor-league --download
atompile compare motor-league --right frozen
atompile compare motor-league --panel refine
atompile compare motor-league --panel endurance
atompile compare motor-league --panel live --download
atompile compare motor-league --panel live --right speed --json
```

The first command compares Motor with Speed on the hardware test. Its download takes 1,909,160 bytes, including the metadata. Expect **16** versus **14** complete installations. The `live` panel compares editors and takes 986,177 bytes as a separate download. By default it uses Motor and Supervised. Expect **179** versus **154** passing starts. It keeps the six opening frequencies fixed during resampling. Use `--right opening` to compare with the unchanged machine. Omit `--download` when repeating the comparisons offline.

For the [separate assignment analysis](#does-it-matter-which-installation-gets-each-repair), use three tables from `assignment` (954,295 bytes including metadata). The [reader](../src/atompile/reassignment.py) verifies that each repeated answer identifies the same machine on all 16 installations, then reconstructs the scores and the 8,192 shuffles.

```python
from pathlib import Path
from atompile import tables
from atompile.snapshot import Snapshot
from atompile.reassignment import TABLES, summarize

name = "motor-league"
picks = [(key, "assignment") for key in TABLES]
info = tables.obtain(name, tables=picks, limit_mb=2)
db = Snapshot(Path("artifacts/tables") / name, sha256=info["manifest"])
results = summarize(db)
print(results["score"], results["permutation"])
print(results["rule"]["estimates"]["score"])
```

### Compare a hardware result

To check a hardware result, join `members` to `panels` on **both ID and candidate**. The former maps each method to the exact machine the simulator evaluated. This also works when two methods find the same machine. Use the 192 IDs beginning with `test.` for the primary comparison. The remaining two prefixes correspond to repeats of test installations.

For a full local copy, use `python scripts/download_experiments.py motor-league` from the checkout with the Hub extra. This restores 297,443,137 bytes with manifest digest `ffa1eefc8fa698320ec8e4f05ad3986ed5600708b2a5233c98b3e22d880dbb11`. The [archive check](../reports/motor-league-audit.json) recovered all 22 splits from the 848 receipts. Of the 30,488 measurement rows, 636 refer to previously measured starts in `editor`, leaving **29,852 simulations**. The read-only audit below works with that download. It needs neither the private run directory nor the 120B model.

With both commitments published, the [builder](../scripts/workshop/pack_motor.py) takes the two selection digests above. The second command reconstructs the measurements, model responses, tester updates, promotions, validation decision and fine scores in a new temporary directory. It reads the deposited model responses in place of loading a checkpoint. Use the manifest digest printed by the builder as `LEAGUE`.

```sh
python scripts/workshop/pack_motor.py build --selection-sha256 "$CHOICES" --edits-sha256 "$EDITS"
python scripts/workshop/pack_motor.py audit --sha256 "$LEAGUE"
python scripts/workshop/pack_motor.py audit --sha256 "$LEAGUE" --verify
```

Export the final policy using the commitment to first edits. Set `MODEL` to the SHA-256 from the first command. The projection and tokenizer checks use local files.

```sh
python scripts/workshop/export_motor.py build --selection-sha256 "$EDITS"
python scripts/workshop/export_motor.py audit --model-sha256 "$MODEL"
python scripts/workshop/export_motor.py transformers --model-sha256 "$MODEL"
```
