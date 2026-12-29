# Can a designer use one failed draft to improve the next build?

In [Shims](shims.md#did-self-play-improve-the-mounting) a simple correction for two measured errors worked at least as well as the trained designers on the main score. In [Rebuild](../configs/rebuild.json) every player starts with that same correction. If the machine fails, it gets one chance to try a different mounting, possibly with different teeth. Does learning against an opponent make that chance more useful?

**This is a prospective test.** We wrote the plan after seeing Shims, the initial [two-attempt control](mounting-repeats.md#is-a-second-try-still-useful-after-a-finer-check) and the first single-prompt replay. At the time of writing we had no 1.25 fs result for that control. The input to the language model is a description of an installation and a short menu. The six options use existing designs from [Two Drives](two-drives.md). The study tests selection among physical edits. It cannot establish that a model can invent an arbitrary new geometry.

## When is a second try worth training for?

For the simple rule, try Shims E first and then A on failure. On the **same 128 training sites** and over the same 16 pitches, record the gain over E twice. First score the choice at the step used to choose it. Then score the same choice at 1.25 fs. Do this separately for choices made at 20 and at 5 fs.

Before fitting, check that the mean gain stays positive and moves by less than the original gain in each comparison. If either check fails, investigate the numerical sensitivity before continuing. Show the intervals and the longer-run result separately. A positive result would establish a reason to try a second mounting in this experiment. It would still leave individual rankings and simulation fidelity in question.

## What can change?

Each move describes a whole assembly. The follower has mask 963 throughout. All distances below are in Å. The register counts follower teeth. A corrected mounting subtracts the observed spacing and axial errors, rounded to increments of 0.05 and 0.2 Å respectively. The simulator still adds the full errors when installing the pair.

| Move | S8 mask | Spacing before correction | Axial offset | Register | Corrected |
| --- | ---: | ---: | ---: | ---: | --- |
| Draft | 0 | 81.5 | −5.75 | 5 | Yes |
| A | 0 | 82.1 | −2 | 0 | No |
| B | 0 | 82.1 | −2 | 0 | Yes |
| C | 0 | 81.122067 | −5.63795 | 0 | Yes |
| D | 128 | 81.122067 | −5.63795 | 0 | Yes |
| E | 0 | 82.208954 | −0.353894 | 0 | Yes |
| F | 832 | 82.208954 | −0.353894 | 0 | Yes |

C and D share their axes. E and F do too. Within each pair the only edit removes carbon atoms from each driver tooth and caps exposed bonds. Measure those effects separately from the value of choosing to retry. **Rebuild letters name new actions.** The draft, A and B correspond to Shims E, A and D respectively.

1. Run the draft for eight starts at 20 fs. Use both prescribed speed and steady torque. In each drive start forward and backward, in motion and at rest. The score is half the fraction passed plus half a point if all eight pass.
2. Stop if all eight pass. Otherwise give the designer and tester the installation, the eight verdicts and the possible edits. They simultaneously pick one letter and one start respectively. Test all eight starts of the proposed assembly, including the one the tester picked.
3. Install the proposal only if it **strictly improves** the draft score. Keep the draft in a tie. At most 16 starts per installation inform this choice. The retained machine faces the entire independent test. There is no opportunity to switch back.

The physical measurements cover every action so each policy can be judged on exactly the same data. Simulations of unused proposals cost real compute. We count these separately from the launches required by a single policy.

## How are choices locked?

The [runner](../src/nanollm/workshop/rebuild.py) draws 384 new installations. It checks for overlap with Shims, Two Drives and the earlier sites excluded there. The first 32 and first 48 of the same 384 supply the smaller-step and longer tests. The training group excludes the 128 Mounting Repeats sites.

| Stage | Sites | Pitches | Maximum step, fs | New starts | Required before it starts |
| --- | ---: | ---: | ---: | ---: | --- |
| Train, C to F | 1,408 | 16 | 20 | 45,056 | Original Shims training tables for the other three machines |
| Opening draft | 384 | 16 | 20 | 3,072 | Publish training results and adapter digests |
| Screen, A to F | 384 | 16 | 20 | 18,368 | Publish the proposed repairs and tester choices |
| Test, all | 384 | 16 | 5 | 21,440 | Publish the retained machines |
| Refine, all | 32 | 16 | 1.25 | 1,760 | Use the same retained machines |
| Endurance, all | 48 | 48 | 5 | 2,656 | Use the same retained machines |

This plan calls for **92,352 new launches**. When A and B are the same physical mounting, run it once per site and panel. Record both letters and keep the shared result. Use `python scripts/workshop/rebuild.py plan` to check the counts and input hashes before running anything.

## How will we tell whether learning helped?

Start each of three seeds from GPT-OSS-120B. Use the [same optimizer, frozen layers and four supervised plus six reward passes as Shims](../configs/shims.json). For each proposed action the training game uses the outcomes of the assembly that would actually be installed. The designer gets half a point for passing everything and half a point for passing the tester’s chosen start. The tester gets the negative. With a uniform tester the expected reward equals the deployment score. Compare supervision, reward learning with a uniform tester and self-play. Use a batch of one throughout the model for each new request.

**The primary comparison** is the mean score of self-play minus supervision at 5 fs over 384 new installations. Average the three paired seed differences within each installation before resampling. Draw 8,192 bootstrap samples of whole installations with replacement. Report the 5th and 95th percentiles. This measures uncertainty from installation sampling conditional on the fitted players.

Also check all-eight successes, unchanged designs, reversals on second measurement, starts passed under each drive and work on shared successes. Compare against the draft alone, always trying A, the best fixed retry on training sites, two rules using the 32 closest training sites, uniform random retry, the base model and the best result in hindsight. One neighbor rule adds a unit of distance for each differing draft verdict. Keep the operating conditions and call budget equal for all retry methods.

### Does the designer use the reported failures?

- On a second inference pass, swap the two directions within each drive and speed pair in the reported draft. This preserves all four pair counts. Keep the real measurements for the decision to install. Report changes in proposals, tester actions, final machines and score. The diagnostic tests sensitivity to incorrect feedback. It cannot tell us how a separate policy trained without feedback would perform.
- Compare with reassigning the same mix of proposals among installations that need a retry. Compute the exact expected score with the destination site's own mounting and real draft. This checks how much the match between proposal and installation matters.
- For the learned tester, compare its probability of finding a failed start to equal weights and always choosing reverse from rest under steady torque. Count failures on the assembly actually installed.

All measurements use the same rigid-rotor simulator. Refining the step and tripling the time are separate checks. Neither validates the force law or demonstrates that the machine could be manufactured.

## Try an observation without measuring alternatives

The [game code](../src/atompile/rebuild_game.py) can build an input from the exact installation and eight draft bits. Positions use the error coordinates in [Rivals](../configs/rivals.json), each in the range −1 to 1. Use a zero-based starting tooth. Here the reported draft is an illustration.

```python
from atompile import rebuild_game as game

site = dict(start=2, span=0.5, axial=-0.25, load=0.0, pitch=0.1, diameter=0.0)
bits = [1, 1, 1, 1, 1, 1, 0, 1]
print(game.prompt(site, bits))
print(game.swap(bits))
print(game.request(site, "D"))
```

The prompt shows the cuts, coordinates and register of every permitted machine. It discloses only the draft results. The last line produces an input for [`nanollm drives`](two-drives.md#change-the-teeth-or-mounting). The example chooses D manually.

### Three different indices

- A designer proposal from 0 through 5 means A through F. A tester action from 0 through 7 means a start. These are also the actions in the [PettingZoo environment](../src/nanollm/workshop/rebuild_env.py).
- An installed index of 0 means keep the draft. Indices 1 through 6 mean install A through F. For example, when A ties the draft the designer action is 0 and the installed index is also 0.
- The `candidate` field numbers physically distinct machines from zero in order of first occurrence. When A and B coincide, both have physical index 1. Then C has physical index 2 and installed index 3.

A game row stores seven sets of eight measurements. For a screening or training row, `game.matrix(row)` gives the 6 by 8 table of **rewards after selection**. It rejects all three evaluation panels. The draft can have a different verdict at 5 fs. Its original feedback remains in the prompt even then.
