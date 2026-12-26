# How often do nearby objects move during successful basket placements?

**LIBERO-Object · SmolVLA · Study protocol v1 · 26 December 2026 UTC**

This protocol fixes the design before the new evaluation begins.
We will measure how often [SmolVLA](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)
meets LIBERO's basket goal while at least one of five other objects moves
more than **10 mm** or rotates more than **0.2 rad** from its settled pose.

| Decision | Fixed before evaluation |
| --- | --- |
| Scope | All 10 LIBERO-Object tasks, 50 saved starts each, one rollout per start |
| Primary run | 500 closed-loop episodes on MuJoCo 3.3.7 |
| Measurement window | Settled start through the first native success, at most 280 controls |
| Primary rate | Successful episodes with a disturbance divided by successful episodes with conclusive motion evidence |
| Sampling comparison | Score the same trajectories at the final frame, at 20 Hz and at 500 Hz |
| Secondary analyses | Human demonstration replays, a one-second follow-up, tilt, alternative thresholds and a paired run on MuJoCo 3.3.0 |

[Study settings](design.json) · [Object lists and task hashes](tasks.json) · [500 assigned starts](starts.csv) · [Checksums](SHA256SUMS)

## Cases and prior work

Use [HF LIBERO](https://github.com/huggingface/LIBERO/tree/4b893521a57820af3b7aff524bd257db4eee6694)
with suite `libero_object` and task order 0. Index tasks and resets from zero.
The targets in order are alphabet soup, cream cheese, salad dressing, BBQ
sauce, ketchup, tomato sauce, butter, milk, chocolate pudding and orange juice.
They share the basket-placement goal and use two target regions. Treat the
results as a description of these cases for this checkpoint in simulation.

The [SmolVLA pilot](../../../docs/smolvla.md) and [camera experiment](../../../docs/camera-rotation.md)
used task 0, reset 0. The [ACT study](../../../docs/libero.md) used other
starts of task 0 and established the motion limits. Its two policies were
trained locally. Generate every SmolVLA trajectory afresh, including reset 0.
Report the complete suite and repeat the analysis **excluding all of task 0**
(450 starts). Keep prior trajectories out of every denominator.

## One episode

1. Verify the checkpoint, processor, scene assets, task definition and
   initial-state hashes. Load the checkpoint strictly, in evaluation mode.
   Use `seed = 1000 + 50 × task_id + reset_index`
   for Python, NumPy, PyTorch and the environment. Create a fresh environment
   with a hard reset. Clear policy and processor state, including queued
   actions. Reseed PyTorch immediately before the first prediction.
2. Apply the selected initial state and exactly ten settling controls of
   `[0, 0, 0, 0, 0, 0, -1]`, with no additional wrapper wait. For the last
   25 physics steps the target and all five protected objects must have speed
   below 0.001 m/s and angular speed below 0.01 rad/s. Record the resulting
   poses as step zero. Verify them by computing forward kinematics on a
   separate copy of the state. A mismatch, an early end during settling
   or failure to settle makes the case inconclusive.
3. Use [LeRobot's canonical observations](https://github.com/huggingface/lerobot/blob/059f344f98de95cbe221819b7d62683f9a4a43c6/src/lerobot/sim/integrations/libero.py)
   with the task's exact instruction, scene then wrist images (256 × 256 RGB
   with the standard 180° rotation), and eight robot-state values. Use
   the pinned processors, CPU float32 inference, relative arm control and
   the checkpoint's gripper command. Execute the first ten actions of each
   50-action prediction unless the episode ends sooner. Log the seven
   submitted values per action.
4. At each of the 25 completed 2 ms integrations per control, record the
   seven free-body poses in world coordinates. Read integrated positions
   and scalar-first unit quaternions without advancing or refreshing the live
   simulator. Require a continuous clock and `1 + 25 × controls` samples.
5. Check native `is_success` at each completed 20 Hz control. Stop at the
   first true value, including at control 280. Otherwise a valid 280-control
   history is a task failure. An unexplained early end is inconclusive.
   The native predicate checks placement at that instant. A stable
   release requires separate evidence.

## What counts as a disturbance?

Read the target from the task's `In` goal. Protect every other loose
object except the receiving basket. Check the five names against
[the task manifest](tasks.json) and require distinct world-parented free bodies.
Track `basket_1` separately, since normal placement can move it. Its
motion never contributes to the primary rate.

Compare every sample with step zero. Use 3D Euclidean distance and the
shortest rotation angle between normalized quaternions, treating `q` and
`−q` as equivalent. Apply the [existing motion calculations](../../../src/faultline_robotics/scoring.py)
in float64. A **strict** exceedance of either limit at any one step counts.
Equality passes. No smoothing, rounding or minimum duration. Count each
episode once regardless of the number of objects or crossings. Retain the
first step, object, metric, peak and terminal values for each affected object.

For each disturbed success, apply these rules in order to the same trace.

| Category | Test |
| --- | --- |
| Still outside at success | Any protected object exceeds either limit in the last sample. |
| Recovered, detected at 20 Hz | All are within limits at success, but a boundary at steps 0, 25, 50, … crossed a limit. |
| Detected only at 500 Hz | No boundary crossed a limit. An intervening physics sample did. |

These categories are exclusive at the episode level. Only the third
measures additional episodes detected at the physics rate. Separately
count each continuous interval above a limit for each object and metric.
Report how many intervals intersect a control boundary. Missing samples
break an interval and leave its duration and recovery uncertain. This
comparison uses simulator poses. It makes no assumption about what the
policy sees in its images.

## Reporting and missing evidence

Account for each planned case exactly once. Publish one row per task,
the pooled counts and the pooled counts without task 0. Show the total
number assigned, attempted and completed, with reasons for every missing
or inconclusive case. Keep the following counts disjoint.

| Symbol | Episode status |
| --- | --- |
| `D` | Verified success with a disturbance |
| `C` | Verified success within both limits for all five objects |
| `K` | Verified success with unresolved motion evidence |
| `F` | Verified task failure |
| `U` | Unresolved task outcome, including any unrun case |

Require `D + C + K + F + U` to equal the number assigned. Report the
verified successes `D + C + K` out of all assigned cases.
The **primary rate** is `D / (D + C)`. Pool by summing counts
before dividing. Report each sampling category over `D + C` and reconcile
the counts, including any unclassified disturbances, with `D`. Show `N/A`
for a zero denominator.

Bound the impact of missing evidence with `M = D + C + K + U`. Report
`D / M` to `(D + K + U) / M`. These conservative extremes allow every
unresolved case to be a clean or disturbed success respectively.
Known task failures stay outside both bounds. If `M = 0`, report no
estimable rate. These bounds describe missing evidence. They do not
quantify sampling uncertainty. The starts are fixed and related. Avoid
a population margin of error or claims about other task families.

An invalid start, simulator warning, corrupted action history, missing
native outcome or clock error invalidates the task evidence. If the
native history is intact, classify gaps in protected poses, nonfinite
values or quaternion norm errors above `1e-5` as missing motion evidence.
An observed valid exceedance still establishes disturbance if its own
baseline, timing and samples are trustworthy. A clean verdict requires
complete coverage. If a gap prevents a sampling classification, show
that case as unclassified alongside the three categories and include
it when reconciling `D`. Missing secondary evidence never changes a
valid primary result.

## Secondary analyses

- **Basket and tilt.** Report peak and final basket translation and
  rotation and how often either motion limit is exceeded. Report counts
  over successful episodes with valid basket evidence.
  For each protected object, take the direction that was vertical at the
  settled baseline. Measure its angle to world up as the body moves.
  With body-to-world rotations `R` and vertical unit vector `z`, this is
  `acos(clamp(zᵀ R(t) R(0)ᵀ z, −1, 1))`. Report peak tilt, terminal
  tilt and the share of successes in which any protected object tilts
  more than 0.2 rad. Require valid tilt evidence and report its coverage.
  A pure spin about vertical can exceed the primary rotation limit with
  zero tilt.
- **After success.** Preserve the primary trace first. Continue the
  underlying simulator from success for 20 more controls (one second),
  without resetting or invoking the policy. Command zero arm deltas and
  repeat the final gripper command. Use the original baseline. Report
  new disturbances among previously clean successes with complete
  follow-up, basket movement, and whether the placement predicate still
  holds at the end. Give coverage and any failures to continue. This
  measures a specified hold intervention.
- **Thresholds.** Rescore the primary traces at all nine combinations
  of 5, 10 and 20 mm with 0.1, 0.2 and 0.4 rad. Keep 10 mm and 0.2 rad
  as the primary pair regardless of the results.
- **Simulator version.** Repeat all 500 cases in closed loop on MuJoCo
  3.3.0. Keep the other pinned dependencies and inputs fixed. Verify
  initial hashes and record any changes in settled poses. Report the two
  tables separately, the number of pairs with known task outcomes, changes
  in success, and changes in disturbance among pairs with conclusive
  successes on both builds. Show unmatched cases. If the secondary stack
  cannot run, document that limitation. The earlier 3.17.0 experiment
  needed compatibility edits and lies outside the [supported range](https://github.com/huggingface/LIBERO/blob/4b893521a57820af3b7aff524bd257db4eee6694/pyproject.toml).

## Human demonstration reference

Use every stored demonstration in the ten [LIBERO-Object HDF5 files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_object).
Verify the file hashes first. Identify demonstrations by task and HDF5
group. The [collection code](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/scripts/collect_demonstration.py)
continues after success. The [exporter](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/scripts/create_dataset.py)
skips five initial commands and assigns the final reward. Compute
the first success time directly from LIBERO's native predicate.

1. Reconstruct each saved scene on 3.3.7 and start from the first
   retained pre-action state. Require the correct body mapping, a
   non-successful start and finite poses. Use that state as the baseline.
   Do not insert settling commands, interpolate poses or snap back to
   reference states. Flag initial speeds outside the policy quiet limits.
2. Replay the saved commands in order using the same physics recorder,
   five objects, limits and first-success endpoint, capped at 280 controls.
   Require a reference state for every evaluated action through the
   endpoint. Compare each integrated boundary with the next saved state.
   Require flattened-state L2 error at most 0.01 and, for each of the seven
   bodies, position error at most 1 mm and rotation error at most 0.01 rad.
   These are prespecified replay tolerances. Agreement at control
   boundaries cannot verify the original motion between observations.
3. Check that native success agrees at the same boundaries using an
   independent copy of the saved state. Reject a mismatch, missing
   reference, warning, early cutoff or excess drift. Report each reason,
   the number attempted, the number reproduced and the number of
   conclusive successes. If none qualify, withhold the reference rate.
   Report unavailable files separately. Never count excluded or missing
   demonstrations as clean.
4. Report the same disturbance counts for eligible replays by task and
   pooled, with and without task 0. Show a sensitivity analysis excluding
   flagged initial speeds. Do not infer a shared start from matching row
   numbers. The demonstrations are selected examples with a different
   start procedure. Their 500 Hz motion is reconstructed. A comparison
   provides context and cannot establish a general human success rate.

## Audit trail and publication

The first commit containing this protocol fixes the design. Record its
full Git SHA, the execution commit, actual package versions and file hashes.
The [settings](design.json) identify the primary runtime and model snapshots.
The earlier [single-task runner](../run.py) documents the pilot setup only.
Verify the four files locally from this directory with
`shasum -a 256 -c SHA256SUMS`. Each reset hash covers one row of 110
little-endian float64 values in the task's `.pruned_init` file. The combined
task-file hash covers the concatenated binary SHA-256 digests of the 20
BDDL and reset files, sorted by relative path. Snapshot hashes follow
[the existing verifier](../artifacts.py).

For each version, store one record per case ID. Retain initial and settled
state identities, seeds, actions, per-control native outcomes, per-step
poses, warnings and termination reasons. Keep an append-only attempt log.
Resume unstarted cases. A crash before the first policy action may be
retried once with identical inputs and the reason logged. Never replace
a started episode because of its outcome. Record deviations in a dated
amendment and keep affected analyses separate.

Publish counts even if no disturbances occur. Disclose any unfinished
secondary analysis. For an illustration, choose the lowest primary case ID
from the first nonempty category in this order — 500 Hz only, recovered
but detected at 20 Hz, still outside at success. Label the selection.
Report disturbance and tilt without inferring damage or hardware safety.
Share numerical evidence subject to the [source and asset terms](../../../THIRD_PARTY.md).
