# Does the placement last?

A task can report success while the object is still moving. Save the
primary result, then run a specified continuation and check the *same*
completion predicate at every control boundary. The report shows the
first observed loss and whether the task was complete at the end.

## Run a local example

From an empty directory with Python 3.11 or newer, run the following.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a8'
faultline-robotics init --example follow-up
python mujoco_follow_up.py runs/follow-up
```

Both controllers move a slider into the 100–118 mm goal. At the first
successful 20 Hz control boundary the motor switches off. The fast
slider coasts out of range at physics step 175, **0.10 seconds after
success**. The slower one stays inside. Expect exit 1 and open
`runs/follow-up/report/index.html`.

Rescore the same evidence with and without the extra requirement.

```sh
faultline-robotics compare runs/follow-up/baseline runs/follow-up/candidate
faultline-robotics compare runs/follow-up/baseline runs/follow-up/candidate --follow-up-seconds 1
```

The first command passes. The second fails. No simulator runs during
rescoring. `inspect` displays an available follow-up as information.
Use `rescore RECORDING --follow-up-seconds 1` to gate a single recording.

## Add it to a live loop

Only continue an environment that explicitly allows further simulation.
Never step after termination, truncation or an automatic reset. For
Gymnasium or robosuite episodes that end on success, use
[terminal evidence](integrations.md#when-success-ends-an-episode).
Their wrappers do not implement first-success continuation.

[The editable example](../src/faultline_robotics/mujoco_follow_up.py)
uses `Task(stop_on_success=True, ...)`. Capture step zero and every
physics step, then stop recording at `recorder.success_step` or the
planned budget. Keep the simulator state intact while saving. This is
the handoff for a `MujocoRecorder` in a caller-owned loop.

```python
primary = recorder.save(output)
if primary.completion == "PASS":
    def motor_off():
        data.ctrl[:] = 0
        mj.mj_step(model, data, nstep=task.control_interval)

    follow = recorder.follow_up(motor_off, procedure="motor-off/v1", seconds=1)
    print(follow.outcome, follow.first_loss_s, follow.at_end)
```

Choose the continuation **before** collecting the comparison. For this
force motor zero means off. A position controller may instead move to
a zero target. Use an appropriate, versioned procedure for your scene,
and execute the same one for every successful run on both sides.
The callback advances exactly one control interval. Faultline checks the
simulator clock, warnings and live state, then reads the original
completion callback. An interrupted continuation cannot pass.

For another simulator, save the primary Task with `Context.save` first.
Then record absolute physics steps and booleans from the live loop.

```python
from faultline_robotics import FollowUpRecorder

tail = FollowUpRecorder(output, procedure="hold-gripper/v1", seconds=1)
for expected in tail.steps:
    advance_one_control()
    actual = physics_steps_since_baseline()
    if actual != expected:
        break
    tail.capture(actual, completed=is_placed())
result = tail.save()
```

Use a Python or NumPy boolean, or `None` for absent evidence. Keep the
original clock across the handoff. The recorder never simulates missing
observations. It checks the declared indices and cannot authenticate
your command, clock or success signal.

## Read a comparison

```python
from faultline_robotics import compare

report = compare("runs/follow-up/baseline", "runs/follow-up/candidate",
                 follow_up_seconds=1)
trial = report["cases"][0]["candidate"]
print(trial["completion"], trial["follow_up"]["outcome"])  # PASS FAIL
print(trial["follow_up"]["first_loss_s"])                  # 0.1
```

- `hold_steps` still applies to the primary physics window. With
  [first-success tasks](trace.md#first-success-tasks-v4), that window
  ends at the first qualifying control boundary. With a fixed-length
  Task, the follow-up begins at the planned end.
- Every subsequent control check must be true for the follow-up to
  pass. A single false reading fails even when `at_end` is true.
  A loss and recovery entirely between controls can go unobserved.
  Protected-body motion is evaluated during the primary episode only.
- A primary failure needs no follow-up. A successful Task with missing,
  short or incompatible follow-up evidence makes the required comparison
  inconclusive. A terminal episode cannot supply a live continuation.
- The default gate blocks any candidate failure. `--gate regressions`
  checks a new persistence failure only when *both* primary tasks
  succeeded. A newly successful candidate can still lose completion
  without blocking that weaker gate. Use `--gate all` for release checks.
- The side's `verdict` remains the original primary result.
  `gate_verdict` includes the requested follow-up. The two counts for
  lost completion and loss at the endpoint use each side's own number
  of successful tasks. `transitions.follow_up` compares only paired successes.

The optional [follow-up file](trace.md#follow-up-evidence) contains
control readings and hashes of its primary files. Keep them together.
