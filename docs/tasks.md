# Check your own task

Use `Task` when your simulator knows whether the task succeeded. Supply
a boolean reading and a pose for each protected body at every physics
step. You can use a drawer joint, a switch or your environment's own
success predicate. Use [Scenario](integrations.md) if you want Faultline
to check a target's position and release state for you.

The development checkout also supports [custom Python checks](rules.md).
You can record conditions and numeric limits alongside motion checks or
use them alone on a task with no protected object.

If your environment stops immediately on success, configure
[verified early termination](integrations.md#when-success-ends-an-episode).
Otherwise, record the entire planned horizon, including every integration
inside each control action.

For [Meta-World Reach v3](../tests/test_metaworld_native.py), set
`terminate_on_success=True` when creating the environment and
`early_success_key="success"` in your `Task`. On a terminal step the
recorder treats the floating-point value `1.0` in `info["success"]`
as true. Breaking the loop yourself at that value leaves a short
recording inconclusive. Keep your separate `completed(data)` check boolean.

## Try the drawer

Use an empty directory and a Python 3.11+ virtual environment. The
`sim` extra includes MuJoCo.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a6'
faultline-robotics demo drawer
```

The [example](../src/faultline_robotics/mujoco_drawer.py) uses a sliding
tool that pulls a raised handle by contact. Its tip can bump the milk or
the glass below. Three scripted routes start from the same settled scene.
They run on CPU and need no display, policy weights or downloaded assets.

| Route | Drawer open for the final 50 ms | Milk within limits | Glass within limits |
| --- | --- | --- | --- |
| Left | Pass | Fail | Pass |
| Right | Pass | Pass | Fail |
| Center | Pass | Pass | Pass |

1. Open **`faultline-drawer/index.html`**. Moving right fixes
   the milk violation and introduces a new glass violation. Select a rule
   to see both routes on the same plot.
2. Choose **Center route**. The center route
   opens the drawer without disturbing either object beyond its limit.

This single HTML file contains both comparisons and works offline.
The `regression/` and `report/` folders contain separate reports in HTML,
JSON, Markdown and JUnit XML for the right and center routes respectively.

The demo returns the center comparison's exit status when there is
enough evidence. To make the new failure on the right block a CI job,
run this comparison directly. Expect exit 1.

```sh
faultline-robotics compare faultline-drawer/left faultline-drawer/right --gate regressions
```

The default `--gate all` blocks any candidate failure. A check that failed
in both runs can get worse without blocking `--gate regressions`.

## Adapt the MuJoCo loop

```sh
faultline-robotics init --example drawer
python mujoco_drawer.py runs/my-drawer
```

Choose a new output directory each time. Edit the copied file in four places.

1. Update `TITLE` and `DESCRIPTION` for your report. Load your model in
   `run`. Set `steps` to one baseline plus the planned
   number of integrations. Set `dt` to the physics timestep and
   `control_interval` to the number of physics steps per action.
2. Replace the two `MotionLimit` names with MuJoCo **body names**. Set
   translation in metres and rotation in radians relative to the settled
   start. Add one entry per body.
3. Replace `completed(data)` with a read-only boolean check. In this
   example the opening must reach 0.15 m and remain there for the final
   25 samples at 2 ms each. Change `completion_id` whenever the meaning
   of success changes. Faultline saves the signal for offline rescoring.
4. Replace the scripted commands in `record` with your policy and provide
   your reset, seed and settle check. Keep the same starting state and
   step zero for both policies. Call `capture` after every `mj_step`.
   Stop on `False` and save the partial run.

The recorder refreshes body poses before calling `completed`. Read joint
positions or world body poses. If you use derived sensors, synchronize them
in your simulator. Never call `mj_step` inside the callback.

## Record from another simulator

This short, synthetic example needs only the base package
(`python -m pip install faultline-robotics==0.1.0a6`). Replace the loop
with real physics readings in your application.

```python
from faultline_robotics import Context, MotionLimit, Task, TaskRecorder, score

task = Task(
    steps=101,
    dt=0.002,
    control_interval=10,
    completion_id="drawer-open-150mm-v1",
    hold_steps=10,
    protected=(MotionLimit("milk"), MotionLimit("glass", max_displacement=0.005)),
)
recorder = TaskRecorder(task, settled=True, source="example")
for step in range(task.steps):
    opening = min(step * 0.002, 0.18)
    shift = 0.008 if step == 42 else 0.0
    recorder.capture(
        step,
        completed=opening >= 0.15,
        poses={
            "milk": ((0.20, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
            "glass": ((shift, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
        },
    )

trace = recorder.finish()
result = score(trace)
print(result.completion, result.constraint)  # PASS FAIL
context = Context(
    engine="example", version="1", platform="cpu", scene="drawer",
    start="reset-01", seed=0, policy="left",
)
context.save(trace, "runs/left")
```

Run `faultline-robotics inspect runs/left`. The glass crosses its 5 mm
limit at step 42 and returns before the next action. A final pose or an
observation every ten steps would miss that violation.

Use the [context fields](integrations.md#keep-an-existing-simulator-loop)
from the actual simulator when pairing runs. Use `None` for an unavailable
reading. A missing named body becomes null for that step. An extra name
is rejected to catch typos. Gaps, changed rules or a changed starting
state block the comparison. See the [v2 format](trace.md#task-format-v2)
for details.

## Allow spin and catch tilt

Suppose a controller must turn a bottle by 90° without tipping it.
The default rotation limit counts the turn itself. Use `stays_upright`
to measure how far the bottle leans from vertical. The displacement
limit still applies.

The [MuJoCo example](../examples/upright.py) lives in the repository.
Run it from the repository root with the `sim` extra installed.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a6'
python examples/upright.py runs/bottle
```

**Expect FAIL and exit 1.** Open `runs/bottle/report/index.html`.
Both controllers turn the fixture a quarter turn and end with the bottle
upright. Only `tip` leans past the 0.2 radian limit (about 11.5°) during
the turn. Select **bottle tilt** to see when it happened.

Rescore the same v2 Task recordings offline with the base package.
You can also use this check on [terminal tasks](trace.md#terminal-tasks-v3)
and [live tasks that stop at first success](trace.md#first-success-tasks-v4).
The following comparison blocks the change with exit 1.

```sh
faultline-robotics compare runs/bottle/spin runs/bottle/tip --upright bottle 0.2
```

Use `--upright BODY MAX_TILT_RAD` on `inspect`, `rescore` or `compare`.
Repeat it for multiple protected bodies. The CLI uses each body's local
+Z axis. In Python, set `local_up` to the signed direction that points up
in the body's own coordinates. Use `(0, 1, 0)` for a bottle modeled along
local +Y, for example.

```python
from faultline_robotics import compare, load, score, stays_upright

bottle = stays_upright("bottle", max_tilt=0.2, local_up=(0, 0, 1))
print(score(load("runs/bottle/spin"), upright=bottle).verdict)  # PASS
change = compare("runs/bottle/spin", "runs/bottle/tip", upright=bottle)
print(change["verdict"], change["cases"][0]["first_new_motion"]["rule"])  # FAIL tilt_rad
```

The rule replaces the selected body's full rotation limit for this
evaluation on both sides. It leaves the recordings and other rules
unchanged. Pass a list of rules for multiple bodies. Keep the default
rotation check if twisting also matters. Choose the rule and limit
before comparing policies. See the [orientation convention](trace.md#task-format-v2).
