# Design the gears with a steady motor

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
