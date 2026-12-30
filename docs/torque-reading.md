# Can a bend in the trace reveal the direction of a push?

A heated gear can already be moving when the load arrives. The [initial test](warm-rim.md) uses just the sign of its mean displacement late in the trial. Here the observer can use the entire 1.5 ps trace, with one measurement every 10 fs. It gets no other information.

## Remove the part that looks like initial velocity

For an ideal undamped torsional spring, the displacement from the angle at time zero is

$$
y(t) = a\sin(\omega t) + b(1-\cos(\omega t)).
$$

The initial angular velocity contributes to $a$. The applied torque and the spring’s initial angle both affect $b$. Even in this ideal case, $b$ cannot identify torque unambiguously unless the starting angle is known.

Fit both coefficients by least squares to each trace independently, including time zero and using no intercept. Guess the sign of $b$. Use the same **4 ps period** everywhere, between the original ideal estimates of 3.11 ps and 4.52 ps. Also report both endpoints and a quadratic approximation with $t$ and $t^2$ as the two columns. Give the latter the sign of its quadratic coefficient. All methods abstain on an exact zero.

## Compare on the same short trajectories

Use the [locked procedure](../configs/torque-reading.json) with one list of times and one list of angles measured **relative to the start of this particular trace**. No label, temperature history, absolute start angle, velocity, gear identity, neighboring run or unloaded comparison enters the guess. A stopped trial earns no credit.

Compare the 4 ps fit with the original rule on how many starts get **both directions right** out of 24. Also report the number of individual correct signs out of 48. Pair the two methods on each start. Keep fixed guesses and the other periods as comparisons. Show how much the difference changes when one thermal seed index is omitted across all three gears. Keep the cold and timestep controls separate.

This is a secondary question on the same simulated preparations. The comparison was specified while the last fine step repeat was running, before grading the complete thermal traces. The earlier static observations and ideal spring estimates were already available. The [original score](warm-rim.md#what-would-count-as-a-correct-reading) remains the primary result of that experiment.

## Run one observer

The [detector](../src/atompile/torque_reading.py) gets one observation at a time from [Rim Signals](rim-signals.md). It removes the sine component from the second column of the fit, then projects the observations on that residual. Check the fixed linear weights with `basis(4000)`. They give zero on a pure sine and one on the second column to numerical precision.

```python
from atompile import rim_signals, rim_traces, torque_reading

db = rim_signals.evidence(folder, sha256=manifest)
records = rim_signals.motions(db)
print(rim_traces.assess(records, torque_reading.predict))
```

For the local comparison use the [thermal report and complete samples](warm-rim.md#check-the-readings). The inventory check reads only the original configuration and the known starting conditions. Use `record` in place of `verify` once to write a fresh report.

```sh
job=scripts/workshop/torque_reading.py
python "$job" inventory
grade=$(sha256sum reports/warm-rim.json | cut -d' ' -f1)
python "$job" verify --original "$grade"
python "$job" table --original "$grade" --tables "$TABLES" --manifest "$MANIFEST"
```

The last line requires the published tables. Every call to the detector uses a fresh observation of relative angles. A fixed positive or negative guess still gets zero on interrupted trials. Each omitted-seed comparison has 21 starts. These overlaps make the eight reduced results sensitivity checks on the same small experiment.
