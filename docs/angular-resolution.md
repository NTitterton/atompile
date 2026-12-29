# Will irregular teeth help if we sample the full turn more closely?

In [Mixed Teeth](mixed-teeth.md#what-happened-between-the-sampled-angles), we let the sixteen teeth of a gear differ at fixed mass and size. We could search all the combinations. The winner had 3.09% less torque error than the best uniform gear at 16 input angles per pitch. On a grid four times as fine, it had 5.24% more error. The problem was where we measured.

This follow-up gives regular and irregular designs a finer grid to optimize. **Can uneven teeth earn an advantage that survives between samples?** A single narrow spike in torque can make a large contribution to the total squared error. We need to check the chosen designs at angles that played no part in choosing them.

## What can change?

Keep the S8 driver, hollow H16 follower, 115,570.736 Da moving mass and axle mounting from the [original comparison](mixed-teeth.md#what-is-allowed-to-change). The load is ±925 pN nm and the target input torque is half that amount. Four choices of which surface row to keep give 4,294,967,296 assignments around the wheel. Reject the same 17,619 assignments that move the center too far. Keep the same static contact and equilibrium tests.

Use a single [plan](../configs/angular-resolution.json) for five searches. Take evenly spaced samples starting at zero across 16 driver pitches. The search grids include earlier angles we have already studied. At every angle, check all the local combinations at 1,401 possible lags between −0.35 and +0.35 tooth pitch. Interpolate to the zero of net torque at the output. We use this same lag solver for all five searches so that only the number of angles changes.

| Samples per pitch | Angles over one output turn | Load readings per drawing |
| ---: | ---: | ---: |
| 16 | 256 | 512 |
| 32 | 512 | 1,024 |
| 64 | 1,024 | 2,048 |
| 128 | 2,048 | 4,096 |
| 256 | 4,096 | 8,192 |

Minimize the number of failed positions first, then the sum of squared torque errors in units of 0.001 pN nm. Use the smallest base-four pattern to resolve a tie. Solve for allowed periods of 1, 2, 4, 8 and 16 teeth. A shorter period can win any family that allows it. Repeating one cut around the rim remains a legal choice even in the unrestricted search.

## Which result counts?

Commit the winners from all five searches before the check. For the main result, take the best uniform and the best unrestricted design chosen at 256 samples per pitch. Move the grid by half a sample. This gives 4,096 unseen angles. Build both complete atom lists, solve for both load signs at every new angle and refine each torque zero with 32 bisections. Report how often the gears failed to hold the load. Compare RMS torque error on the full turn only when there are no misses.

Also measure the two earlier Mixed Teeth winners, both extremes of each coarser search, and each allowed period at the highest resolution. Keep a single measurement for a drawing selected more than once. Check all original grid positions with interpolation and with bisection. For transfer, keep the drawings and use ±750 and ±1,100 pN nm. An improvement would describe a fixed mounting in a static rigid model. Operating power, friction, flexible response and durability require their own tests.
