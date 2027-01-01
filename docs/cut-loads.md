# How wide is the useful load range?

The [search over complete patterns](cut-order.md) chooses the individual teeth at one nominal load. Keep the same patterns and mounting. Which starts still work with lighter and heavier brakes? The [protocol](../configs/cut-loads.json) uses the five nominal settings from [Five Loads](five-loads.md). We register the comparison after publishing the candidate lists and before motion screening.

## Keep the starts matched

Compare the finalist chosen by the local rule with the previous irregular winner `2121011122020131`. Also report the repeated cut `0000000000000000`, the finalists from the single-teeth rule and random sampling and the first eligible local proposal. Count each identical gear just once. All pairs weigh 115,570.736 Da. Use the same span of 81.5 Å and axial offset of −5.75 Å. Keep the tooth sequence, starting pairs and test durations fixed.

Run the same 128 combinations of opening, motor, direction and initial speed at nominal opposing torques of **650, 787.5, 925, 1,062.5 and 1,200 pN nm**. The brake is viscous. Its nominal torque specifies the drag at the target angular speed. The actual torque depends on speed. In steady-torque mode set the input torque to half the nominal setting with the requested sign. The other motor prescribes speed.

- Directly integrate both step limits of 5 fs and 1.25 fs. Require each start to pass all the existing [motion and energy limits](indexed-motion.md#test-the-six-drawings-in-motion). A failed start stays in the denominator. Use the existing 925 pN nm trajectories and repeat counts without charging them as new launches.
- For a robust start, require **all ten results** for the same opening, motor, direction and initial speed. Score a win only if the primary finalist has more robust starts than the earlier irregular winner. The lowest pass count across loads can overstate this score when different starts fail at different loads.
- Report every start gained or lost. Identify the starts that passed at the middle and both higher settings but failed at one or both lower settings. Do not interpolate between measurements. The brake setting alone does not order the observed results.

## What does the output cost?

For the starts that are robust on **both** machines, take equal-weight means of motor supply, brake work, work at uniform speed, power and mean torque. Report the two step sizes separately. Take the ratio of summed brake work to summed charged supply. Also use just the [work at uniform speed](brake.md) in the numerator to distinguish smooth travel from work due to speed fluctuations. Charge positive motor work plus any net release of stored energy, with the original 80 eV budget per launch. Give no energy comparison for an empty set.

Summarize each load over that same intersection of robust starts and the five settings together. Report the drive modes separately as well. Per-load comparisons over *all* shared successes have larger, potentially different sets of starts. The masks in the report use [the original opening order](indexed-motion.md#choose-for-motion-first). Lists of failed load indices begin at zero.

## Which gear kept working at every load?

**The repeating tooth kept the most starts.** Its 81 include 63 with commanded speed and 18 with the steady torque motor. The finalist chosen at 925 pN nm kept **71**, two more than the older irregular gear but ten fewer than the repeating one.

Each load column counts successes out of 128 at both steps. The last column keeps only starts that worked under all five brakes at both steps.

| Pattern | 650 | 787.5 | 925 | 1,062.5 | 1,200 | All five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeating | **88** | **111** | 111 | 111 | 112 | **81** |
| Earlier irregular | 77 | 92 | 118 | 111 | 112 | 69 |
| Local pairs | 81 | 104 | **119** | 111 | 111 | 71 |
| Single teeth | 74 | 103 | 118 | 109 | 110 | 70 |
| Random | 82 | 98 | 116 | 111 | **113** | 67 |
| First eligible local proposal | 77 | 101 | 116 | **113** | 110 | 72 |

Against the earlier irregular gear the primary finalist gained six starts and lost four, all under torque control. For this finalist, **38 starts passed at the middle and both higher settings yet failed at a lower one**. Even the minimum of 81 across its load columns overstates the coverage of the same starts by ten. The [scores](../reports/cut-loads.json) list each affected start and the settings where it failed. These five measurements do not test every intermediate load.

## What did the extra starts cost?

On 65 shared robust starts there were 325 measurements at each step size per design. Only one of these 65 starts used torque control. Means in this comparison mainly describe the speed motor.

| At 1.25 fs | Earlier irregular | Local pairs |
| --- | ---: | ---: |
| Charged supply, eV | 63.452 | 65.139 |
| Brake work, eV | 43.472 | 43.796 |
| Output power, nW | 10.211 | 10.287 |
| Mean torque, pN nm | 906.572 | 906.760 |
| Brake work / charged supply | 68.51% | 67.23% |
| Uniform-speed work / charged supply | 55.75% | 54.33% |

The finalist delivered slightly more output and required more input. The work fraction fell by **1.28 percentage points** at both 1.25 fs and 5 fs. Counting only uniform-speed work, it fell by 1.42 and 1.43 points respectively.

The [new trajectories](../reports/cut-loads.json.gz) cover 6,144 starts outside the middle setting, with 2,080,512,000 steps per traversal. Reversing the order reproduced them all on the Spark. We reused 1,536 integrations from the [original comparison](cut-order.md#did-the-extra-start-survive). These are rigid assemblies from the original drawings. [Preparing the rotors](prepared-launch.md#did-the-launches-survive) made large differences on a separate pair.

## Check the experiment

The [new reader](../src/atompile/cut_loads.py) recovered all **512** nominal observations for the two references on the Spark. It matched the earlier grades and measured values. The regular pattern passed 111 starts at both steps and the irregular pattern passed 118. The [simulation driver](../src/nanollm/workshop/cut_loads.py) uses the same contact kernels and checks the drive mode, brake, inertia, shaft positions and elapsed time for the new observations.

Use the [native build](../AGENTS.md#checks) and the published [complete-gear records](cut-order.md#reproduce-the-search). Give `RUNS` a new directory. The control check requires just the earlier reference records. Verify the Git revision before trusting a local digest.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sweep=scripts/workshop/cut_loads.py
python "$sweep" control
nominal=$(python -c 'from pathlib import Path; from atompile.fetch import digest; print(digest(Path("reports/cut-finals.json")))')
for phase in measure repeat verify check
do
    python "$sweep" "$phase" --nominal "$nominal" --root "$RUNS" --workers 4
done
```

Use `record` before `verify` to create new outputs, or just `check` with the published launch summaries. The second traversal reverses group order. Both runs use the same Spark. The experiment concerns initial performance of rigid gears. It does not test deformation in motion or survival over many cycles.

[Five Brake Design](five-brake-design.md) uses these six direct results as controls and gives the designer all five brake settings during training. Its repeating-wheel challenge asks whether changing at most two teeth can improve both coverage and work.

## Compare the two later additions

The [eight-wheel replay](cold-loads.md#replay-all-eight-wheels) includes the original six and both Cold Ring finalists. The two shared controls appear only once.
