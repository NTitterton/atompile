# Does a preparatory push change the comparison?

On the [first trial](opposed-loads.md#why-does-one-row-have-no-angles) of a gear carved site by site, the initial relaxation failed to converge. Each negative push led to a resolved release. We can still ask whether that shape supports a load when **both** contestants receive the same preparation.

Select the gear with repeated openings (`spring-ring`) and the free cut (`updated-240318`). Each fits 90% of the reference pair mass. The repeated design is 24.848 Da lighter. Its original zero converged and it returned to that zero after all ten pushes. Repeating it provides a check on how much the preparation changes a gear that already recovers.

## What would count as a reversal?

The [carbon spring calculation](opposed-loads.md#what-does-the-simpler-model-predict) makes two predictions. At a fixed torque of 1,000 pN nm the smaller maximum deflection indicates greater stiffness on that test.

1. Among **eight opposed pushes**, the repeated design should have a smaller maximum deflection.
2. Among **two pushes with torque spread over the whole rim**, the free design should have a smaller maximum deflection.

Take the free maximum minus the repeated maximum in millidegrees. The predicted reversal requires a gap above +0.01 for the first comparison and below −0.01 for the second. Treat the interval between those bounds as a tie. This tolerance is a reporting convention. It has no role in the pass criteria. Skip the stiffness ranking of a group if any member lacks a valid positive deflection in the loading direction or fails to return. Also rank the two directions of each opposing pair together.

Keep the original pass requirement of 20 to 40 millidegrees and recovery to within 0.01 Å for every atom and 0.00001 eV in total energy. This diagnostic uses the outcome of an earlier test to select the starting history. The original misses remain in the record. Neither of these gears can enter the [Service Loads](service-loads.md) mass comparison with a prepared state.

## Where does the new zero come from?

Use the [published instructions](../configs/conditioned-rim.json). On each gear take the recorded release from the **negative 1,000 pN nm push on sectors 0 and 4**, the first opposing pair by index. There is no search over the five available preparations. Verify the exact coordinates and internal forces, check the equilibrium, and use the same array for every subsequent push. The initial geometry for the support, force vectors and solver metric stays fixed. Only the origin of the relative displacement changes.

Test all five layouts in both directions. Remove the load from each endpoint and let the gear relax again. Repeat in reverse order from the independently reproduced starting releases. Require byte agreement on all states. This is a static test with an assumed preparation history. It cannot establish how likely that preparation is at a given temperature.

## Repeat the test

Use the [Opposed Loads procedure](opposed-loads.md#reproduce-the-test) first. Set `STARTS` to the output of that trial and `STATES` to a fresh directory. Keep the same `LIBRARY` and potential. Use `--record` once before `--verify` in a checkout without the new reports.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
script=scripts/workshop/conditioned_rim.py
set -- --starts "$STARTS" --root "$STATES" --library "$LIBRARY" --workers 2
python "$script" measure "$@"
python "$script" repeat "$@"
python "$script" pack "$@" --verify
python "$script" check
```

The last command alone checks the published measurements and scores on a CPU.

## What changed after preparation?

**Both gears recovered on all ten pushes. Both still bent too far on every opposing pair.** The free cut could now be measured from its prepared zero. Both designs stayed in the 20–40 millidegree band under spread loading only. Neither qualifies across the eight opposed tests.

| Load location | Repeated openings | Free cut | Free minus repeated |
| --- | ---: | ---: | ---: |
| 0 and 4 | 41.230 | 44.067 | +2.837 |
| 1 and 5 | 41.669 | 41.597 | −0.072 |
| 2 and 6 | 43.671 | 43.346 | −0.325 |
| 3 and 7 | 41.247 | 44.711 | +3.464 |
| Worst opposed | **43.671** | **44.711** | **+1.040** |
| Spread over the rim | **37.696** | **38.988** | **+1.292** |

Entries are maximum deflections along the load in millidegrees across the two directions. The free cut was stiffer on two of the four opposing pairs. The repeated design had the lower maximum under both ways of distributing torque. The predicted reversal failed. Preparation changed the repeated gear's original measurements by less than 0.000121 millidegrees on every test.

The [results](../reports/conditioned-rim.json) and [state records](../reports/conditioned-rim.json.gz) include all 20 tests and releases. Independent processes on the same Spark reproduced the states in reverse order. The free design still lacks a converged original zero and remains outside the original ranking.
