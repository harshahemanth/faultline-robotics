# Trace contracts

Use [Task recordings](tasks.md) for a named success signal and separate
motion limits on multiple bodies. Use `Scenario` for the classic goal and
release check. All formats use the same load, save, inspect and compare
commands. Different formats are inconclusive when paired.

## Choosing a format

The reader uses only the `schema` label in `manifest.json`. It checks the
manifest fields, scenario and Parquet schema against that contract. A
missing, duplicate or unsupported label, incompatible fields or a mismatched
table raises an error. There is no fallback to another version. A valid
recording with gaps or missing measurements still goes through scoring.

| Recording | Schema | Readable by 0.1.0a6 |
| --- | --- | --- |
| [Placement and release](#placement-format-v1) | `faultline.trace/1` | Yes |
| [Fixed-length task](#task-format-v2) | `faultline.trace/2` | Yes |
| [Native terminal signal](#terminal-tasks-v3) | `faultline.trace/3` | Yes |
| [Live stop at first success](#first-success-tasks-v4) | `faultline.trace/4` | Yes |
| [Tasks with built-in measurements or custom checks](#custom-rules-v5) | `faultline.trace/5` | No |

The first four formats keep their released fields and scoring behavior.
The [a6 recordings and expected results](../tests/fixtures/a6/) exercise
all four. The a6 reader raises `Unsupported trace schema` for v5. Its
`rescore --json` command exits 2 with an error on stderr and no verdict.

## Custom rules v5

Every [Task with custom rules](rules.md) writes `faultline.trace/5`.
Start with the [v2 task fields](#task-format-v2). The `protected` list
may be empty. Add `rules`, a nonempty list of definitions with unique
names, and both stopping fields below. Writers sort rules by name.
The manifest always includes `end`, even when its value is null.

| End of measurement | `scenario.stop_on_success` | `scenario.early_success_key` | `end` |
| --- | --- | --- | --- |
| Fixed budget | `false` | `null` | `null` |
| [Native termination](#terminal-tasks-v3) | `false` | Configured key | Transition evidence or `null` |
| [First successful control](#first-success-tasks-v4) | `true` | `null` | `null` |

Each mode retains its completion and hold-window rules. Include one
nullable column named `<name>.reading` for each rule in `states.parquet`,
alongside `step`, `completed` and any pose columns.

| Definition fields | Column | Violation |
| --- | --- | --- |
| `name` and `version` strings, `max_value` and `unit` null | boolean | False |
| `name`, `version` and `unit` strings, finite `max_value` | float64 | Reading greater than `max_value` |

Definitions contain data only. The recorder stores the result of each
predicate or the measured value of each numeric rule. The scorer computes
the verdict from the recorded column at every step including zero. Missing
and nonfinite values block a pass. Known violations survive gaps. On a tie
the original motion checks come first, then custom rules in name order.
Incompatible definitions prevent pairing.

The [MuJoCo measurement helpers](rules.md#joint-speed-and-position) use
ordinary v5 numeric rules. No new columns or schema version are needed.
The `version` field starts with `faultline.mj/1:` and includes the
measurement kind, body or joint names and where applicable, aggregation
or bounds. Keep that prefix for the built-in helpers. The live recorder
checks the complete definition against its model. An offline reader
treats the version as an opaque string. Changing the aggregation, units,
selector, bounds or limit prevents pairing.

Force readings are sums or maxima of matching normal forces in newtons
at one physics step. Speed is absolute. The position reading is the
nonnegative distance outside the inclusive range with a limit of zero.
Rescoring uses the saved scalar. It cannot recover individual contacts
from a sum or add new measurements to a pose-only recording.

### Recordings from the experimental custom v4 writer

An unreleased prototype wrote `scenario.rules` under `faultline.trace/4`.
That combination is invalid. The reader rejects it without changing any
files. Keep the originals and [record again](rules.md#run-the-example) in
a fresh directory. For irreplaceable runs, use a separate converter that
validates the prototype contract, writes a new v5 bundle and checks its
readings and outcomes against the prototype. Changing the label alone
leaves required fields missing. No automatic conversion runs on load.

## First-success tasks v4

Use `Task(stop_on_success=True, ...)` for a caller-owned live simulator
where reaching a goal ends the main measurement. With no custom rules,
this writes the original `faultline.trace/4` from 0.1.0a6. The manifest
retains the maximum `steps` and contains `stop_on_success: true` in the
scenario. Omit `rules`, `early_success_key` and `end` entirely.
The v2 columns and physics clock stay the same.

The first qualifying control boundary ends the primary trace. The scorer
recomputes this boundary from the samples. At each positive multiple of
`control_interval`, consider the final `hold_steps` physics readings
through that boundary. Skip windows that would include step zero. Every
reading in a qualifying window must be true. A missing value in a
required window prevents a pass. Completion values outside the checked
windows may be null. With `hold_steps=1`, the completion predicate can
therefore be sampled at the control rate. Record **all protected poses
at every physics step**, including the baseline.

End exactly at first success or record the entire planned budget. A
short recording without success, an overrun after success, a gap or
invalid clock cannot pass. A complete timeout fails the task. An
environment that terminates on success needs the [v3 contract](#terminal-tasks-v3)
instead. The Gymnasium and robosuite wrappers reject v4.

## Follow-up evidence

An optional `follow-up.json` holds `faultline.follow-up/1`. Its `primary`
field contains SHA-256 hashes of the original manifest, physics table and
context file when present. `procedure` identifies the command routine and
`seconds` specifies the duration. `samples` contains absolute physics step
and completion pairs, starting one control interval after the observed
primary endpoint. The final pair must land on the requested duration.
This file never supplies a cached verdict. Replacing primary files invalidates
the association. Checksums cannot authenticate the recorder.

At most 100,000 controls, 86,400 seconds and 4 MiB are accepted per
follow-up. Missing or inconsistent observations cannot pass. Use the
[follow-up guide](follow-up.md) to collect and compare the evidence.

## Terminal tasks v3

[Explicit early success](integrations.md#when-success-ends-an-episode) opts
a `Task` without custom rules into `faultline.trace/3`. Fixed-length
tasks without custom rules keep v2.
The table columns stay the same. The manifest preserves the original
maximum `steps`, adds `early_success_key` to `scenario` and stores `end`
separately. Earlier readers reject this format.

```json
{
  "step": 10,
  "terminated": true,
  "truncated": false,
  "success": true
}
```

This is the `end` object for the shorter run in the buttons example.
Use `end: null` when there was no terminal transition. The observed
terminal step must be a positive control boundary matching the last
sample. The maximum step is `steps - 1`. At the full budget, the
fixed-length rules apply.

The Gymnasium and robosuite adapters read only the `info` key named by
`early_success_key`. They accept Python or NumPy booleans and convert
exact floating scalars `1.0` and `0.0` to `true` and `false`. A missing
key, integer, array, string or any other value becomes `success: null`.
Termination and truncation flags still require booleans.

Only an explicit, successful termination without truncation can move the
final hold window earlier. The baseline does not count toward the hold.
Every sample through the terminal step is required for a pass. A false
completion reading in that window fails the task. Missing data cannot
erase an observed motion violation or establish a fix.

Records pair on the same planned budget and same success key. Their actual
lengths and observed endings may differ. The CLI and comparison JSON include
the native flags and planned sample count. No later poses are generated.
The environment supplies the terminal evidence. Offline scoring can
check its consistency but cannot reconstruct how the environment produced it.

If you own the loop, supply a real `EpisodeEnd(step, terminated, truncated, success)`
to `TaskRecorder.finish(end=...)` or `MujocoRecorder.save(output, end=...)`.
Pass `success` as a Python boolean or `None` after applying the same
conversion to the configured terminal info field. Never infer it from the reward.

## Task format v2

The manifest schema is `faultline.trace/2`. Its `scenario` contains
`steps`, `dt`, `control_interval`, `hold_steps`, a versioned
`completion_id` supplied by the producer, and `protected`. Each entry has
a unique `body`, `max_displacement` in metres and `max_rotation` in radians.
Limits are positive. Rotation limits cannot exceed π.

In `states.parquet`, `step` is int64 and `completed` is a nullable boolean.
For each protected body, store seven float64 columns with that body's name
as prefix, for example `glass.x`, `glass.y`, `glass.z`, `glass.qw`, `glass.qx`,
`glass.qy`, `glass.qz`. Use world coordinates and unit quaternions. Columns
are matched by name. Keep every declared column, using nulls for missing
measurements. The v2 reader accepts required fields for complete data.
It rejects duplicate, omitted, unexpected or mistyped columns.

The clock starts with a settled reference at zero. The completion signal
must be true for all of the planned final `hold_steps`. A false sample
there proves failure. A missing signal anywhere prevents a pass. Each
motion check uses every physics step. A gap blocks a pass, and existing
observed violations survive interruption. The first event follows physics
step order, then sorted body names, then displacement before orientation.

For [upright rescoring](tasks.md#allow-spin-and-catch-tilt), the unit
`wxyz` quaternion maps the signed local up axis into world coordinates.
Tilt is the angle of that vector to world +Z, from 0 to π radians. A
step-zero failure has `control: null` because no action has run. The
limit is inclusive. Tilt comparisons allow eight float64 machine epsilons
of absolute roundoff in radians when rotating the axis. No samples are
averaged. Invalid orientations block a pass, but a later valid orientation
can still prove that a body tilted too far.

Rescoring leaves the saved manifest unchanged. The comparison includes the
`tilt_rad` rule, normalized `local_up` vector and limit. These rules
contribute to the scene identity along with the original task. A
different original task still blocks pairing. This option requires
Task recordings with each named body present.

## Placement format v1

Each episode lives in a new directory. The Python reference implementation is in
[`trace.py`](../src/faultline_robotics/trace.py) and [`scoring.py`](../src/faultline_robotics/scoring.py).
For comparisons across policy versions, also save the
[execution context](integrations.md#keep-an-existing-simulator-loop).

## Record your own episode

After the [base install](../README.md#install-from-source),
try [`examples/record_episode.py`](../examples/record_episode.py). Run from
the checkout root and choose a new output directory each time.

```sh
python examples/record_episode.py runs/placement
faultline-robotics inspect runs/placement
```

The example writes `manifest.json` and `states.parquet`. The can reaches
the goal. At step 42 the bottle moves 12 mm, exceeding its 10 mm limit.
The final position alone would hide the failure.

For a [paired comparison](integrations.md#keep-an-existing-simulator-loop),
run `python examples/record_episode.py --pair runs/pair`. Each side also
gets a `context.json` file from `Context.save` so Faultline can match the
two starts. The single-episode command above remains useful for inspection.

To adapt the example to your own policy, keep your simulator's control
loop and change the following inputs.

1. Set the body names, goal and limits in `Scenario`. The example uses
   100 integrations, so `steps=101` includes the reference sample.
   Set this count before recording. Shortening it after a crash can hide
   a truncated run.
2. Replace `synthetic_readings()` with your stream of
   `(step, target_xyz, released, neighbor_xyz, neighbor_wxyz)`. Use one
   world frame, metres and unit quaternions in `(w, x, y, z)` order.
   Report actual release state. A gripper command alone cannot establish
   release.
3. Pass your own `source` label and the measured settling result to
   `record_transfer`. Capture step 0 before the first action, then every
   integration. If an action spans 20 steps, record all 20 poses. Use
   `None` for missing values and preserve gaps in the physics clock.
4. Call `save(trace, new_directory)` for inspection or
   `context.save(trace, new_directory)` for comparisons. Point
   `faultline-robotics inspect` at the directory. Use
   `faultline-robotics rescore new_directory --json` for a CI job.

For NumPy inputs, use Python numbers for the scenario and physics step.
For example, pass `goal=tuple(map(float, goal_xyz))` and `step=int(i)`.
The pose inputs to `capture` accept arrays and are copied immediately.

With MuJoCo installed, `from faultline_robotics.sim import capture_pose` gives you
a [helper](../src/faultline_robotics/sim.py) that refreshes and copies world poses
by body name. Use `capture_pose(model, data, recorder, step, released=released)`
at the baseline and after each `mj_step`. Your simulator supplies the
release signal.

### Assert a result in Python

Install pytest with `python -m pip install -e '.[dev]'`. Save the following
as `runs/test_placement.py` and run
`python -m pytest -q runs/test_placement.py` from the checkout root. The test
**intentionally fails** for the example above. Use the path to a new
candidate recording when testing a changed policy.

```python
from faultline_robotics import Outcome, load, score


def test_placement():
    report = score(load("runs/placement"))
    assert report.verdict == Outcome.PASS, report
```

In a live test you can pass `recorder.finish()` directly to `score`.
Re-evaluating a saved recording checks that episode only. To test a fix,
reset your simulator and collect fresh actions and poses. Automatic
[test export](regression.md) is limited to the built-in tabletop.

## Manifest

`manifest.json` contains a `schema` of `faultline.trace/1`, a source label, a boolean
`settled` supplied by the recorder, and a `scenario` with all fields below.
Lengths are metres in a single world frame. Time is seconds and angles are radians.

| Field | Meaning |
| --- | --- |
| steps | Planned number of samples including the settled reference at step 0 |
| goal, goal_radius | Target centre [x, y, z] and inclusive distance tolerance |
| dt, control_interval | Physics timestep and number of physics steps per action |
| hold_steps | Number of final samples that require a released target inside the goal |
| target, neighbor | Distinct names of bodies bound to the two roles |
| max_displacement, max_rotation | Maximum permitted distance and shortest orientation change from the reference pose |

## Step table

`states.parquet` uses this column order. Coordinates are float64. The v1
reader requires nullable Arrow fields even when every value is present.

| Columns | Type or convention |
| --- | --- |
| step | int64, strictly increasing from 0 through steps − 1 |
| released | bool indicating that the gripper has released the target |
| target_x, target_y, target_z | World position of the target |
| neighbor_x, neighbor_y, neighbor_z | World position of the protected body |
| neighbor_qw, neighbor_qx, neighbor_qy, neighbor_qz | Unit quaternion in scalar-first order |

The recorder copies mutable inputs immediately. Supply nulls for missing measurements.
Never renumber a trace to conceal gaps. The producer must verify settling, units,
body bindings, clock alignment and sample rate. These cannot be inferred from the
positions alone. With MuJoCo, synchronize derived body poses with the integrated
state before capture. See [MuJoCo's computation notes](https://mujoco.readthedocs.io/en/stable/computation/).

## Verdict policy

- Completion requires release and goal occupancy during the entire planned final
  window, from step `steps - hold_steps` through step `steps - 1`. Missing
  samples never move this window earlier. A recorded unreleased target or a
  valid out-of-goal position in this window proves failure even when the other
  signal is missing. This checks persistence, without inferring velocity or contact force.
- The neighbor constraint fails on any observed displacement or rotation above its
  limit. There is no implicit smoothing. Displacement wins a tie at the same step.
- A missing baseline or invalid clock makes the recording inconclusive. Gaps,
  nonfinite values, missing signals or invalid quaternions prevent the affected
  check from passing. A confirmed violation remains a failure even if a later
  sample is absent. The first observed violation may follow an unobserved one.
- Any failed check gives FAIL. Otherwise an inconclusive check gives
  INSUFFICIENT_DATA. Only two passing checks yield PASS.
- With `rescore --json`, exit 2 with an `INSUFFICIENT_DATA` report on stdout
  means the episode was scored but is inconclusive. Exit 2 with empty stdout
  and a diagnostic on stderr means the input or command could not be processed.

The trace supports offline evaluation. For the built-in tabletop, the
[regression workflow](regression.md) saves a separate `start.json` with
scene identity, simulator settings, full initial integration state and
controller metadata. Offline readers ignore this optional file.
A passing trace applies only to the specified rules and recorded episode.

## Experimental LIBERO evidence

The [LIBERO reader](../src/faultline_robotics/libero.py) uses a separate manifest
`libero.json` with schema `faultline.libero/1`. Its fixed task, five protected
bodies, native termination predicate and dynamic episode length differ from
the tabletop. A directory containing both manifests is rejected by the CLI.

- `poses.parquet` holds step zero plus one row per 2 ms integration.
  The six free bodies have world positions in metres and wxyz quaternions.
- `actions.parquet` records zero-based control indices, the seven controls
  and the observed LIBERO success bit. The first control covers steps 1–25.
  A breach at step `k` belongs to interval `(k - 1) // 25`. This indicates
  when it happened. Earlier actions may also contribute.
- Completion uses the native success bit or the full 280-control horizon.
  A gap, failed settle, simulator warning or partial negative blocks a pass.
  A confirmed neighbor violation survives later interruption when the
  baseline and clock remain valid.
- `max_displacement` reports the largest observed translation among the five
  protected bodies, its step and the last reading of that same body. A missing
  last reading is null. The body with the largest translation can differ from
  the first one to exceed either its translation or rotation limit.
- `task_motion` reports the largest rise in target height above baseline in
  metres, the number of positive Panda gripper commands and the first such
  zero-based control, or null when none occurred. An inconclusive task has
  no motion summary. These measurements do not change the native predicate.
  The CLI prints positive translations below one micrometre as `<0.001 mm`.
  JSON retains the measured values in metres.

See the [fixed rules and environment](../experiments/libero/README.md#fixed-protocol)
and the [recorded cases](../examples/libero/). The same offline CLI and exit
codes apply to both formats.
