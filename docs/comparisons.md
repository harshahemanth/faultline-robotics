# Compare policies or simulator versions

Pass the baseline first and the proposed candidate second. Faultline loads
the original samples and evaluates both policies against the same rules.
It never uses a cached verdict to decide whether a change passes.

## One command, four views

From the [installed checkout](../README.md#install-from-source),
run the following in Bash or zsh. Choose an unused output directory.

```sh
faultline-robotics compare examples/libero/3.3.7/A examples/libero/3.3.7/B \
  --min-pairs 2 --out runs/first-report \
  --clip docs/measurements/libero-reset-03-337.mp4
```

The two directories contain **two selected starts**, resets 3 and 20,
from a [20-start experiment](libero.md). Both policies place the soup.
A disturbs the bottle on both selected starts and B disturbs it on neither.
Expect `PASS` and two improved cases. Reverse the arguments to see two
regressions and exit 1. The clip covers reset 3, with A and B identified in
the video. Changing argument order does not edit the attached clip.

| File in `runs/first-report/` | Use |
| --- | --- |
| `index.html` | Open locally. Filter cases, select a row, inspect a plot, play the optional video or export the comparison. |
| `comparison.json` | Read the versioned `faultline.comparison/1` result in a program. |
| `summary.md` | Add a short, failure-first table to a review. It shows up to 20 rows. |
| `junit.xml` | Import gate failures and errors into a test dashboard. |

The standalone HTML includes its own scripts and styles. Its offline content
policy disables network connections. The optional MP4 must have a file type
box and be at most 25 MiB. Playback depends on local codec support. The clip
is supplied by the user and has no effect on the verdict. Review report
contents and media before sharing them.

## Compare simulator versions

Keep the checkpoint, scene, start assignments, configuration and platform
fixed. Run the policy in closed loop on each build. By default, a change
in simulator version blocks the comparison with `INSUFFICIENT_DATA`.
Select `--mode simulator` when that change is the experiment.

From a checkout, try these recorded ACT runs. The order is deliberate.
Treat 3.17.0 as the baseline and 3.3.7 as the candidate.

```sh
faultline-robotics compare examples/libero/3.17.0/A examples/libero/3.3.7/A \
  --mode simulator --gate regressions --min-pairs 2 --out runs/build-check
```

Both builds completed both selected tasks. On reset 20 the bottle
crossed 10 mm only on the candidate, at physics step 3,236. Expect
exit 1. Reset 03 was already failing. Open `runs/build-check/index.html`.
These two starts illustrate a regression. They cannot rank simulator builds.

`transitions.completion` in `comparison.json` counts `lost` (baseline only),
`gained` (candidate only), `both_passed` and `both_failed` on matched cases.
The `changed` count adds losses and gains. One gain can offset a loss in the
total while both starts still changed. `transitions.constraint` covers motion
on every matched case. `constraint_on_shared_successes` restricts that
calculation to pairs where both tasks completed. The gate always considers
motion on all matched cases, including timeouts.

### Record your own inputs

Existing recordings with matching task, scene, initial samples, state and
seed can be compared directly if the other recorded settings agree.
Simulator builds may compile the same source model differently or produce
different poses while settling. For that case capture the *inputs* to
each run before settling. Pass the same source fingerprints to each
recorder along with the actual model, data, seed and policy ID.

```python
from faultline_robotics import SimulationInputs, MujocoRecorder

inputs = SimulationInputs.from_bytes(
    scene=scene_bundle_bytes,      # source scene and every referenced asset
    start=assigned_state_bytes,    # complete state before settling
    configuration=settings_bytes,  # controller, preprocessing, other packages
)
recorder = MujocoRecorder(
    model, data, task, completed=is_placed, settled=settled,
    policy_id=weights_sha256, checkpoint_revision=revision, seed=seed, inputs=inputs,
)
```

Use deterministic serializations. Include the instruction, sampling settings,
controller gains, randomization and sensor transforms. Keep the simulator
version outside the settings digest. The recorder captures that separately.
The [slider example](follow-up.md) shows a complete asset-free scene.
The optional `inputs` and `checkpoint_revision` keywords also work with
`Context`, `evaluate_mujoco`, `GymnasiumRecorder` and `RobosuiteRecorder`.

- Simulator mode requires two known, different versions of the same
  engine. A checkpoint, platform, seed, task, configuration or rule
  mismatch blocks the pair. Unknown builds cannot establish a match.
- With `SimulationInputs` on both sides, the match uses the source scene
  and assigned state hashes plus the task and seed. The built-in LIBERO
  recordings already include the source scene and pre-settle reset identity.
  `matched_on` shows `assigned` for those cases. The report retains both
  observed identities and flags differences in `changes.recorded_start_changed`.
- Without those source identities, both recorded starts and scene identifiers
  must match exactly. A missing optional revision leaves the policy ID as
  the producer's checkpoint identifier. Faultline can compare only the
  settings present in the recordings. Do not reuse a label for different
  weights or substitute a reset number for the actual state.
- The default `policy` mode always compares the recorded starts and both
  builds. When using both modes in CI, make separate comparisons for a
  checkpoint change and an engine change.

## What counts as a match

A recording directory contains `manifest.json` or `libero.json` with its
raw tables. A suite contains immediate subdirectories named by case. Use
the same names on both sides. Every visible case directory counts, even
one that is empty or only appears on one side. Keep unrelated folders outside
the suite. One-to-one comparisons can have different directory names.

```text
runs/
  accepted/
    bin-014/manifest.json  states.parquet  context.json
    bin-015/manifest.json  states.parquet  context.json
  proposed/
    bin-014/manifest.json  states.parquet  context.json
    bin-015/manifest.json  states.parquet  context.json
```

The [integration guide](integrations.md) covers `context.json` and SDK calls.
Built-in tabletop runs carry a checked `start.json`. The LIBERO protocol
carries its own run metadata. Synthetic examples are for evaluator checks.
An ordinary v1 recording without execution context can still be inspected
and rescored on its own.

- In policy mode a pair needs compatible formats, simulator runtimes, platform, task,
  thresholds, clock, initial state and, when present, seed. Faultline
  compares the sampled step-zero poses as well as the recorded identifiers.
  A shorter LIBERO run can be valid if the native task ended successfully.
- Across a suite, the policy on each side and runtime must stay consistent.
  Copied starts do not count as additional trials. A repeated start,
  unsupported combination or incomplete recording makes the gate inconclusive.
- The tool relies on the producer for accurate state, policy and seed
  identifiers. This is a compatibility check. It cannot authenticate the
  recorder, prove that a policy ran, or establish that a fix will transfer
  to hardware.

## How a release is gated

Task completion and motion are evaluated separately. Optionally require
[continued success](follow-up.md) after a Task completes. For [Task](tasks.md)
and LIBERO recordings, each body has two checks, displacement and rotation.
If a policy fixes one violation but introduces another, the case is
`regressed` and lists both changes. Other rows are
`improved`, `still_failing`, `unchanged` or `inconclusive`.

| Option | Behavior |
| --- | --- |
| `--gate all` | Default. Block any matched candidate failure. |
| `--gate regressions` | Block any check that changes from PASS to FAIL. **A larger movement can pass if the same check already failed.** |
| `--min-pairs N` | Require at least N compatible cases. The default is 1. Missing or inconclusive cases always block a pass. |
| `--workers N` | Use 1 to 16 CPU workers to score up to 10,000 named pairs. The default is 1. |
| `--json` | Print the entire report instead of a Markdown summary. |

For example, suppose both policies complete the task and the movement
limit is 10 mm. Each row describes a separate pair of complete recordings.

| Baseline → candidate | Candidate motion | `all` (default) | `regressions` |
| --- | --- | --- | --- |
| Bottle moves 0 mm → 12 mm | FAIL | FAIL | FAIL |
| Bottle moves 12 mm → 40 mm | FAIL | FAIL | PASS |
| Milk moves 12 mm → butter moves 12 mm | FAIL | FAIL | FAIL |

The last row assumes both objects were monitored in both runs. The milk
improved, but the butter newly failed. A new rotation failure on an object
that already moved too far also blocks the gate. The JSON case lists these
transitions in `motion_changes`. When a motion check regresses,
`first_new_motion` identifies the first new violation, even if a known
failure happened earlier. Each side retains its own `first_observed` and
`checks` with limits, outcomes, peaks and first crossings.
The headline counts classify whole
cases, so one case with a fix and a regression counts once as regressed.

For [v5 recordings](trace.md#custom-rules-v5) the corresponding fields
are `constraint_changes` and `first_new_constraint`. They include motion
checks and [custom rules](rules.md) in one comparison. Custom checks use
`name` and `version`. Each includes `failed_samples` and the first failed
reading. A measured maximum also includes a peak and unit. A predicate
has no numeric limit. The gate checks each rule independently. Changing
a rule version, limit or unit makes the pair inconclusive.

**Version note.** Version `0.1.0a1` combines all LIBERO motion into one
check and passes the last row under `--gate regressions`. Starting in
`0.1.0a2`, Faultline compares individual LIBERO rules. Classic `faultline.trace/1`
recordings still use one combined motion check on a single neighbor.
**Use `--gate all` for release decisions.**

Exit 0 means the chosen gate passed. Exit 1 means the candidate was
blocked by that gate. Exit 2 means insufficient evidence or an input error.
With `--json` a structured `INSUFFICIENT_DATA` result distinguishes an
inconclusive comparison from a command error. For an individual incomplete
episode, `inspect` may still show a confirmed violation. The comparison
keeps the quality issue and refuses to count it as a complete pair.

Select a protected body's displacement or rotation to graph the same rule
in both runs. Classic placements plot displacement relative to step zero.
When a complete LIBERO recording misses the task
without a movement violation, the graph shows positive target lift above
its initial height. The table also reports elapsed time and gripper-close
commands. A command does not prove the robot grasped the object.

Each graph uses the original physics clock.
It preserves extrema in time intervals and the first violation. The scorer
checks every physics step, including rotation in radians.
Reports for more than 1,000 pairs omit
curves to bound file size. Compare one pair for a detailed plot.

## Python and fresh runs

```python
from faultline_robotics import compare

report = compare("examples/libero/3.3.7/B", "examples/libero/3.3.7/A", min_pairs=2)
for case in report["cases"]:
    if case["regressions"]:
        print(case["case"], case["regressions"], case["candidate"]["first_observed"])
assert report["verdict"] == "FAIL"
```

Comparing existing traces answers what happened in those traces. To verify
a controller change, run it again with the same starts. Use the
[paired tabletop sweep](integrations.md#run-a-batch-of-fresh-tabletop-trials)
or the [learned-policy runners](../experiments/libero/README.md).
Choose evaluation cases, seeds and acceptance criteria before testing.
Counts here describe observed cases. They cannot establish future
reliability. The [frozen ACT analysis](libero.md) reports paired uncertainty
for that particular experiment.
