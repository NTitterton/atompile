# Do two copies of the same gear need to line up?

In the [starting study](starting-speed.md), most reverse failures missed the tracking bound. Looking at the available development traces, I noticed that the output shaft often reached its worst error between 11 and 12 tooth pitches of absolute rotation, modulo 32. This sector was identified after seeing the failures. Successive starts can hit the same contact at very different times. A shaft angle alone cannot tell us which part caused it.

The two driven wheels on this shaft use identical atom coordinates. An ideal 32-fold gear would look identical after rotating it by a whole pitch. An atomistic rotor need not have that symmetry. Can we avoid a poor contact on both tracks at once by changing which teeth engage on the upper track?

## Where on the output did the phase slip?

**All 26 reverse phase failures first crossed the limit in one of the 32 pitch intervals.** This finding comes from the [earlier development panel](starting-speed.md#when-did-the-drives-cross-the-limit). The first crossing could happen after just 62 ps or near the end of the 4,800 ps run. Measuring the output's position in pitches from its CAD orientation puts those crossings between 11.132 and 11.680 pitches, modulo 32. All 26 maximum errors also fell within the same sector. The [angular record](../reports/phase-sector.json) keeps the nearest 1 ps reading and checks both sides of each event. Both bracketing readings agreed on the sector in every case, at both time steps.

At 5 fs, the failing launches spent only 5,366 of 124,800 recorded intervals in the sector, measured at the start of each 1 ps interval. A visit by itself was insufficient for failure. Of 36 reverse launches, 33 visited and five of those passed. Of 36 positive launches, 26 visited and 22 of those passed. None of the positive launches failed the phase check.

We noticed the location while looking at the trajectories. The launches reuse nine installations, and both shafts' orientations change together. Either shaft, or a particular combination of teeth and motion, could explain the pattern. Treat the angle as an observation that suggested a hardware change. It cannot establish which contact is responsible.

```sh
python scripts/phase_sector.py artifacts/experiments/governor --sha256 "$GOVERNOR_SHA" --verify
```

The [download instructions](starting-speed.md#read-one-control-trajectory) set `GOVERNOR_SHA`. The [offline view](../examples/large/governor.html) shows both contacts at the recorded readings.

## Change just the upper output gear

Keep the two tracks upright, with input planes 100 Å apart and a half-tooth stagger. The upper driver turns through an extra half pitch. The upper follower turns through `k − 0.5` pitches relative to the lower one, for a fixed integer `k` in 0 through 31. Both driver copies, both axes, the passive flywheel, tooth cuts, total atom count, load and controller stay fixed. There is no adjustment between directions. The [orientation experiment](bidirectional.md) changes different parameters and uses separate tests.

Use the existing program 15 and its 198,230 sites, 121.55 Å spacing, axial offsets +3.5 and −3.5 Å, 100 N/m spring and 0.3 damping ratio. The target is ±1,620 pN nm at 150 ps per pitch, driven from rest with the same [speed feedback](feedback.md) every 1 ps, bias gain 1.4, speed coefficient 25, relative-speed coefficient zero and cap 1.5. A zero-torque seat and zero spring displacement must match for both launches. Apply all the [existing limits](radial.md#release-both-constraints) including 0.30 tooth maximum phase error and 8 nN maximum support reaction.

## Two ways to pick a tooth

The [protocol](../configs/tooth-index.json) locks two selection methods before simulating the new layouts.

1. **Static torque.** Evaluate both tracks at the two tracking limits, ±0.30 tooth. Hold the axes fixed at the nominal spacing, offsets and interaction diameter. Sample 32 equally spaced driver angles per pitch over 32 pitches. Multiply output contact torque by the negative sign of the error so that positive torque tends to restore the ideal position. Use the fifth percentile across the repeat for each error. Maximize the smaller of these values, then their mean, then prefer the smaller `k`. This screen omits acceleration, support travel, work and clearance gates.
2. **Self-play.** Run all 32 layouts on the same nine development installations at 10 fs. Reserve `k = 0` as a control. For each other layout and installation, calculate charged delivery in each direction with failures scored zero. Give 75% weight to the lower value and 25% to the mean. A player chooses the layout while an opponent chooses three difficult installations. The payoff gives equal weight to the mean on all nine and the mean on those three. Use the [same 16,384 rounds](feedback.md#lock-the-comparison) as the controller game. Check the resulting bounds against a linear program. Keep the best pure decision and the two other layouts with highest average play probability.

Evaluate these three finalists at 5 fs on one nominal installation and two new draws per input tooth. Use equal weight on the overall mean and the mean of the six worst scores. Break ties by larger mean then smaller index. Freeze the selected gear before either test.

## What would count as improvement?

Reserve four new installations at each of the eight starting teeth. Independently vary spacing within ±0.25 Å, axial position within ±0.9 Å and interaction diameter within ±1%, uniformly. Measure the original, the self-play selection and the static choice at 5 and 2.5 fs. Merge identical designs. Each launch lasts 32 commanded pitches or 4.8 ns, unless it stops early.

The primary outcome is the change from the original to the self-play selection in **lower credited delivery across both directions**, paired over installations at 5 fs. Bootstrap installations within the starting tooth in pairs, 8,192 times. Report the 5th and 95th percentiles. Report pass counts in each direction, the static comparison, phase failure locations and the finer repeat separately.

For the first installation of each starting tooth, extend the original and self-play selection to 96 pitches without resetting. Compare the first 32 pitches with the one-turn measurement before interpreting a change in durability. These measurements reuse the installations. The entire study uses the same rigid bodies and contact model. An improvement would apply to this specific design and range of installations.

## How far does a whole tooth move the atoms?

Of 7,021 sites within the outer 11 Å of the edited S32 rotor, 7,002 are more than 0.1 Å from the nearest original site of the same element after a rotation of one pitch. The median separation is 0.408 Å. For a rotation of four pitches the median is 0.939 Å. These are nearest-site distances after placing a rigid copy. They measure an absence of exact rotational symmetry. They do not measure elastic strain.

The [fixed-shaft rule](../reports/tooth-static.json) chose **four pitches**, or 45°. It has a serious limitation. At the negative phase boundary the chosen design had a gap below 0.62 contact diameters on **1,012 of 1,024** poses. At the positive boundary it did so on 1,010. The interaction law generates enormous repulsive torques when atoms overlap like this. Applying the rule still selects the least unfavorable lower tail, but the torque magnitudes in this range have no useful physical interpretation. We added clearance counts after noticing the large numbers. Every torque quantile and the entire ranking stayed unchanged.

Simulated motion allows the shafts to move apart against the spring. The controller can also change speed before reaching a bad contact. The actual clearance and phase histories determine pass or failure. Both computers recovered the same ranking, collision counts and closest-site distances. The torque check allows a relative difference of `1e-8` between processors.

## Which teeth go into the test?

**Turn the upper output wheel forward by three pitches** (33.75° from its starting orientation) and keep it there for both drive directions. The [decision record](../reports/tooth-index-choice.json) fixes register 3 from validation, register 4 from the static rule and register 0 as the original control. All three retain the half-pitch stagger.

On nine development installations the original layout passed seven forward launches and no reverse launches. Register 9 led the pure strategies, passing five forward, six reverse and three in both directions. It received 85.69% of the designer's average probability. The game value from the linear program was 20.98%. After 16,384 rounds the best responses bracketed it from 20.97% to 21.00%. The three finalists then faced 17 new installations.

| Upper register | Forward | Reverse | Both | Mean paired score | Worst six mean | Selection score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 8/17 | 9/17 | 3/17 | 20.91% | 4.99% | **12.95%** |
| 9 | 5/17 | 8/17 | 2/17 | 15.01% | 0.00% | 7.51% |
| 11 | 5/17 | 6/17 | 2/17 | 13.93% | 0.00% | 6.97% |

The validation rule gives a little credit for passing only one direction. The primary test pays zero whenever either direction fails. Register 3 passed at least once in 14 installations but met that stricter requirement on just three. The 32 test installations and longer repeats remain separate from this selection.

## What changed on 32 fresh installations?

**Six installations gained a two-way pass and none lost one.** Moving the upper output gear forward by three teeth improved the mean lower credit by **15.01 percentage points** over register 0. The paired 90% interval was +9.96 to +20.09 points. The change helped in reverse, where 18 launches passed instead of three. Forward passes fell from 25 to 16. Both directions must work at the same installation.

| Register | Forward | Reverse | Both directions | Mean lower credit | Mean across directions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 · Original | 25/32 | 3/32 | 1/32 | 2.49% | 35.11% |
| 3 · Game and qualification | 16/32 | 18/32 | 7/32 | 17.50% | 43.34% |
| 4 · Static torque | 18/32 | 14/32 | 6/32 | 15.05% | 40.74% |

Credit counts delivery only after all checks pass. The lower value in the two directions is zero in **25 of 32** installations even after the adjustment. At the only installation where both register 0 and register 3 passed in both directions, the lower delivery fell from 79.70% to 79.20%. This study provides little evidence about changes in efficiency among successful drives.

The static rule also gained 12.56 points over the original, despite the unphysical contacts in its screening calculation. Registers 3 and 4 shared just two of their two-way successes. The game led by 2.45 points, with an interval from −5.18 to +10.07. The test supports changing the register. It leaves the choice between these two selection methods open.

### Where did the failures go?

The [angular record](../reports/tooth-index.json) shows that **all 31 phase failures** still reached their worst error in the same pitch interval, 11 to 12, as measured on the lower output. Register 0 had 12 such failures, all in reverse. Register 3 had nine in reverse and four forward. Register 4 had six, all in reverse. Changing the index of the other track left this sector exposed.

The speed and support checks matter too. Each of the 16 failed forward launches at register 3 missed the second-half speed range. Of 14 reverse failures, ten exceeded the 8 nN support limit. Tests can fail more than one condition.

### Did either machine keep working?

Extend the same first eight installations from 32 to 96 requested pitches. Register 0 passed in both directions on **0 of 8**. Register 3 passed on **1 of 8** at each duration, but the successful installation changed. No installation passed both signs at both durations for either design.

| Register 3, zero-based installation | One requested turn | Three requested turns |
| --- | --- | --- |
| 2, forward | Late speed 89.66% of target, below the 90% minimum | 90.15%, passed |
| 4, reverse | Support peak 6.939 nN, passed | Reverse peak 8.012 nN, failed |

The speed check averages over the second half of the chosen duration. A longer run can recover. The peak reaction includes the entire trajectory, so a later spike can spoil a previous pass. All 64 continuations reproduced their original prefixes, covering 92,160,000 integration steps. Halving the time step changed no individual pass decision in the short or long tests. This checks numerical sensitivity within the same model.

The [row table](../reports/tooth-index.csv) and [complete run archive](../reports/tooth-index-runs.json.gz) include the development, qualification and both test panels. Use `stage`, `index`, `register` and `dt_ps` to group each signed pair. One requested turn means the 4.8 ns command interval. See `actual_output_turns` for measured travel.

## Reproduce

Use the [rotor tables](../RELEASE.md#download-selected-tables) and [compiled kernels](../AGENTS.md#checks). The first command checks all 65,536 stationary poses. Each simulation stage saves individual launches, can be restarted and needs a separate verification step to close it. Finish each stage on one numerical build.

```sh
python scripts/tooth_static.py --snapshot artifacts/tables/atompile --verify
for stage in development shortlist validation selection test duration
do
  python scripts/tooth_game.py "$stage" --workers 2 --snapshot artifacts/tables/atompile
  case "$stage" in
    shortlist|selection) ;;
    *) python scripts/tooth_game.py "$stage" --verify ;;
  esac
done
python scripts/tooth_results.py --contacts --snapshot artifacts/tables/atompile
```

In the longer trials, hash the first 4.8 ns of shaft positions, velocities, forces, work and commands, including the final state and excluding the next command. Compare with the trajectory computed for 4.8 ns alone. The [result checker](../scripts/tooth_results.py) also repeats the self-play choice and both-direction grades and checks the assembled contacts against the two individual tracks at each recorded reaction maximum.

## Resume on another computer

Use [the handoff script](../scripts/drive_handoff.py) after the selection step to keep one decision across CPU builds. It repeats the game calculation, checks the discrete choices and records hashes of all four earlier records, the paired row table and the study implementation. The verifier allows roundoff up to 10⁻¹⁰ in the recomputed game values. The saved probabilities and choices stay byte for byte the same.

On the first computer, run `python scripts/drive_handoff.py tooth-index freeze`. Transfer `reports/tooth-index-choice.json` and the four files `development.json`, `shortlist.json`, `validation.json` and `selection.json` under `runs/tooth-index/` to a second checkout of the same code with the same inputs. Use a clean measurement directory. Run both test stages on the second computer.

```sh
python scripts/drive_handoff.py tooth-index check
for stage in test duration
do
  python scripts/drive_handoff.py tooth-index "$stage" --workers 2 --snapshot artifacts/tables/atompile
  python scripts/drive_handoff.py tooth-index "$stage" --verify
done
python scripts/tooth_results.py --contacts --snapshot artifacts/tables/atompile
```

To check an existing archive without a working folder, use `--from-archive reports/tooth-index-runs.json.gz` with `check`. Only the first four records enter the decision. Later runs carry their own binary hashes. The one-turn and three-turn checks require an identical shared prefix, so keep them together.
