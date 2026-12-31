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
