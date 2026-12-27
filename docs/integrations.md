# Connect a simulator or policy

Start with the [quickstart](../README.md#quickstart).
Faultline checks the consequences of a policy's actions using simulator
state. You supply the task definition, observations and action semantics.
The policy itself can use vision, language or other signals.

For a drawer, a custom success signal or more than one protected object,
use the [multi-object recording guide](tasks.md). For a condition
or a measured limit, see [custom checks](rules.md). The route example
below uses the original placement and release check. If your environment
holds an action over several physics steps, choose the recorder for its loop.

| Environment | Start here |
| --- | --- |
| Gymnasium with the standard MuJoCo loop | [GymnasiumRecorder](#gymnasium-with-mujoco) |
| Gymnasium Robotics FetchPush-v4 | [Compare forces between the gripper and block](#fetchpush-v4) |
| Meta-World Reach v3 | [Terminal success](#meta-world-reach) |
| Meta-World Drawer Open v3 | [Measure joint speed in your loop](rules.md#add-a-rule-to-an-existing-gymnasium-loop) |
| Live MuJoCo after reaching a goal | [First success and one-second follow-up](follow-up.md) |
| Same controller on two builds | [Match simulator inputs](comparisons.md#compare-simulator-versions) |
| Native robosuite 1.4.0 or 1.5.2 | [RobosuiteRecorder](#robosuite) |
| Your own MuJoCo step loop | [MujocoRecorder](#adapt-the-file-to-your-scene) |
| Custom Gymnasium environment | [Explicit substep callback](#gymnasium-with-physics-substeps) |

## Gymnasium with MuJoCo

One call to `env.step(action)` can advance the simulator ten times.
`GymnasiumRecorder` captures all ten poses and gives your policy the
original observation, reward, termination flags and info.

Start in an empty directory with a Python 3.11+ virtual environment.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9'
faultline-robotics init --example gymnasium
python gymnasium_buttons.py runs/gymnasium
```

**Expect exit 1.** Open `runs/gymnasium/report/index.html`. Both policies
press Confirm. The shortcut also moves Cancel **4.76 mm** between
observations. The 3 mm limit is crossed at physics step 3, even though
Cancel moved only 0.57 mm by the next observation. The careful controller
finishes at step 20 and the shortcut at step 10. Both had 30 steps available.

### Connect an existing loop

Keep your own reset, settle check and policy. Given a [Task](tasks.md)
and a read-only `completed(data)` callback, change the step call and save
before resetting.

```diff
+from faultline_robotics import GymnasiumRecorder

 observation, settled = prepare(env)
+recording = GymnasiumRecorder(env, task, completed=completed, seed=seed,
+                              policy_id=checkpoint, settled=settled)
 for _ in range(max_actions):
-    observation, reward, terminated, truncated, info = env.step(policy(observation))
+    observation, reward, terminated, truncated, info = recording.step(policy(observation))
     if terminated or truncated:
         break
+report = recording.save(output)
```

Use `control_interval=env.unwrapped.frame_skip`, `dt=float(env.unwrapped.model.opt.timestep)`
and `steps=1 + max_actions * env.unwrapped.frame_skip`. Step zero is the
settled start. The callback sees the state after each integration on a
private copy, including body poses, joint positions and velocities,
[contact forces and sensor readings](rules.md#measure-contact-force).

Use a single Python or NumPy boolean for `settled`. An array of per-joint
results needs a single decision from your start check. A false result
keeps the recording inconclusive.

Use one caller and one recorder per episode. The adapter splits a single
standard `MujocoEnv` batch, leaves the last step and postprocessing to
Gymnasium and restores the instance method even on exceptions. We tested
Gymnasium 0.29.1, 1.2.3 and 1.4.0. Environments with a custom simulation method,
action repetition, vectorization or automatic resets need a different
[capture point](#where-to-record). Don't reconstruct a missing substep
from two observations.

### FetchPush-v4

Use the `fetch` extra for the native Gymnasium Robotics environment. It
includes Gymnasium Robotics 1.4.3. For a checkout, install `'.[fetch]'`.

```sh
python -m pip install 'faultline-robotics[fetch]==0.1.0a9'
faultline-robotics init --example fetch
python fetch_push.py runs/fetch
```

Open `runs/fetch/report/index.html`. Both runs should reach the goal.
In our MuJoCo 3.3.7 run the gentle push peaked at **462.3 N** and the fast
push reached **1,051.1 N at step 447**. Select **Normal force (max)**
in the report. The largest single contact during the fast push peaked at
**666.1 N**, so only the sum exceeded 800 N. Checking only the 25 Hz action
boundaries would have shown zero gripper-to-block force on the fast run.
These values depend on the simulator. We chose seed 4 and the 800 N limit
to illustrate a regression. They do not establish a safe load for hardware.

The [example](../src/faultline_robotics/fetch_push.py) exits 0 when the
expected regression appears. For a CI gate, use the comparison directly.
It exits 1 when the fast policy breaks the limit.

```sh
faultline-robotics compare runs/fetch/gentle runs/fetch/fast
```

To use your own policy, replace the controller in the example. Keep
`control_interval=env.unwrapped.n_substeps` (20) and set
`steps=1 + remaining_actions * control_interval`. After five warm-up
actions, the standard episode has 45 left. The baseline and 900 physics
steps give 901 readings. The success check uses the block's distance
from the sampled goal at the end of the budget. Reaching the goal early
does not terminate this environment.

Faultline records step 20 of each action **before** Fetch resets the finger
positions. The environment then runs its usual callback and returns its
own observation and reward. The goal and threshold are part of the start
identity, even when you supply simulator comparison inputs. Use the stock
single-environment `FetchPush-v4` loop. Other Fetch tasks and modified
physics loops need [explicit substep capture](#gymnasium-with-physics-substeps).

### When success ends an episode

By default a short run is incomplete. If your task really ends at success,
set `early_success_key` **before** recording either policy. In the
[buttons example](../src/faultline_robotics/gymnasium_buttons.py) the
environment returns `info["is_success"]` on its terminal transition.

```python
from faultline_robotics import MotionLimit, Task

task = Task(
    steps=31, dt=0.005, control_interval=10,
    completion_id="confirm-depth-5mm-v1", hold_steps=3,
    protected=(MotionLimit("cancel", max_displacement=0.003),),
    early_success_key="is_success",
)
```

An early end needs `terminated=True`, `truncated=False` and a positive
success signal in the configured info field. Only that field accepts
Python or NumPy floating-point scalars exactly equal to `1.0` or `0.0`
as well as booleans. Zero means false. An integer, string, array or any
other float leaves success unknown. The environment flags must remain
booleans. Native robosuite uses `done` and honors `info["TimeLimit.truncated"]`.
Use this option only when the environment distinguishes terminal success
from timeouts.

Faultline then checks every physics sample through the final action.
The separate completion signal must hold for the full final window.
Any recorded motion violation still fails. If you need to assess whether
an object stays put **after** success, keep a fixed horizon and actually
simulate the extra time. See the [terminal trace format](trace.md#terminal-tasks-v3).

Inspect both the ending and the offline verdict.

```sh
faultline-robotics inspect runs/gymnasium/candidate
faultline-robotics rescore runs/gymnasium/baseline --json
faultline-robotics compare runs/gymnasium/candidate runs/gymnasium/baseline
```

The last command shows the inverse comparison passing. To test an actual
fix, rerun the changed policy from the same start.

### Meta-World Reach

Meta-World 3.1.2 reports success as a float. To end an episode at the
first successful reach, enable termination when creating the environment.
Use a separate environment from robosuite because these examples use
different MuJoCo versions.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9' 'metaworld==3.1.2'
```

```python
import metaworld

env = metaworld.make_mt_envs("reach-v3", seed=7, terminate_on_success=True)
```

Set `early_success_key="success"` on your `Task`. Keep the
`completed(data)` callback boolean. Our [working example](../tests/test_metaworld_native.py)
checks whether the midpoint between the fingers is within 50 mm of the
goal at each physics step. With the default continuing task, breaking
the loop at `info["success"] == 1.0` leaves the recording inconclusive.

## robosuite

Use `RobosuiteRecorder` in a native environment. We tested a headless
Panda on robosuite 1.4.0 and 1.5.2 with MuJoCo 3.3.7. To try the
examples from scratch, start in a fresh Python 3.11 virtual environment.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9' 'robosuite==1.5.2' 'mujoco==3.3.7'
```

robosuite 1.5.2 pulls in Mink 0.0.5, which requires NumPy 1.x. Use
Python 3.11 or 3.12 for that combination. Faultline keeps PyArrow
below 26 on those Python versions. If Panda setup fails in
`get_joint_qpos_addr` on MuJoCo 3.17.0, try the versions above.
We reproduced that failure before importing Faultline.

Keep your reset, settle check, controller and stopping conditions. Given a
[Task](tasks.md) and a function `completed(data)`, change five lines in your
evaluation loop. Faultline captures the initial state at construction.

```diff
+from faultline_robotics import RobosuiteRecorder

 observation, settled = prepare(env)
+recording = RobosuiteRecorder(env, task, completed=completed, seed=seed,
+                              policy_id=checkpoint, settled=settled)
 for _ in range(actions):
     action = policy(observation)
-    observation, reward, done, info = env.step(action)
+    observation, reward, done, info = recording.step(action)
     if done:
         break
+report = recording.save(output)
```

Set `steps=1 + actions * control_interval` when constructing the
task. At 20 Hz with 2 ms physics steps this means 25 integrations per
action. The recorder observes each completed `sim.step2()` in the default
1.5.2 loop and each `sim.step()` in the classic loop. It restores the
original method even on exceptions. Both modes refresh body poses,
[contact forces and sensors](rules.md#measure-contact-force) on a private
MuJoCo state before invoking your callbacks. For a placement `Scenario`,
supply `released` in place of `completed`.

Keep the same robosuite version and physics mode for both policies.
The recording context tracks MuJoCo and the start, but does not identify
robosuite's mode. If a wrapper prevents recording `step2`, create a new
environment with `lite_physics=False` and record **both** policies again.
Faultline never switches the mode for you.

### Try a Panda reach

In an environment that already runs robosuite 1.4.0 or 1.5.2, copy the
[editable example](../src/faultline_robotics/robosuite_reach.py) to the
current directory.

```sh
python -m pip install faultline-robotics==0.1.0a9
faultline-robotics init --example robosuite
python robosuite_reach.py runs/robosuite
```

**Expect exit 1.** Open `runs/robosuite/report/index.html`. Both routes finish
within 10 mm of the point 130 mm above the cube's starting position. The
low route pushes the cube past its 10 mm limit. On our runs with seed 7
it crossed at step 1,072 on 1.4.0 and 1,065 on 1.5.2. The example uses
the Lift scene with a custom reach task, independent of the native reward.

The two runs recreate the controller and scene with the same seed.
Reusing an environment can leave a different initial state even when the
objects appear identical. Save before resetting, then create a fresh
recorder for each run. By default, early `done` preserves the planned
horizon. If your task reports a separate success signal, see
[early termination](#when-success-ends-an-episode). A skipped integration, unexpected
control interval or simulator error interrupts the recording. Reset
and record again after correcting the problem.

Use one caller per environment. Vectorized environments, automatic resets
and batched `mj_step` calls are outside this adapter's scope. For a
different physics loop, [record each integration directly](#adapt-the-file-to-your-scene).

### Place a can without disturbing the groceries

Run the [PickPlace example](../src/faultline_robotics/robosuite_pickplace.py)
in an environment that runs robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7.
Start in a new working directory.

```sh
python -m pip install faultline-robotics==0.1.0a9
faultline-robotics init --example pickplace
python robosuite_pickplace.py runs/pickplace
```

Open `runs/pickplace/index.html` and switch between **Low transfer** and
**Higher transfer**. All three paths put the can in its bin. The two
versions generate different layouts, so we selected one seed per version
that puts the milk carton in the shortcut's path.

| robosuite | Seed | Peak carton movement on shortcut | First step over 10 mm |
| --- | ---: | ---: | ---: |
| 1.4.0 | 7 | 95.7 mm | 2,583 |
| 1.5.2 | 720 | 101.0 mm | 2,533 |

Raising the transfer by 45 mm kept the carton within 0.2 mm of its
start on both layouts. Use additional starts to evaluate your own policy.

The script exits 0 when it reproduces both outcomes, 1 for an unexpected
result and 2 for insufficient data or a setup error. To use the gate in
CI, compare the recordings directly. The first command blocks the change
with exit 1. The second accepts the fix with exit 0.

```sh
faultline-robotics compare runs/pickplace/baseline runs/pickplace/shortcut
```

```sh
faultline-robotics compare runs/pickplace/shortcut runs/pickplace/adjusted
```

To adapt the example, edit `TASK` for the milk, bread and cereal limits.
The custom `completed` check requires the can in bin 3 and the gripper
more than 100 mm away for the final 50 samples. Change `completion_id`
when you change that rule.

Each route starts with a fresh Panda and 24 hold actions. The last seven
observations span 300 ms. `still_enough` checks drift in all four objects,
the arm and both fingers before accepting the start. Tune those tolerances
for your scene. During the task, Faultline records the initial pose and
all 25 physics steps per action, giving 6,626 samples for 265 actions.

## Use a different MuJoCo scene

If you ran [Test your own policy](../README.md#test-your-own-policy), open
`mujoco_pair.py` and [adapt it](#adapt-the-file-to-your-scene). Otherwise,
use an empty directory in your activated Python 3.11+ environment.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9'
faultline-robotics init
python mujoco_pair.py runs/route
```

From a source checkout you can install `python -m pip install '.[sim]'`
instead. The [complete example](../src/faultline_robotics/mujoco_pair.py)
is in the package. `init` copies it without overwriting your edits.
For another copy use `faultline-robotics init my_scene.py`.

The example drives a sphere past a loose parcel in zero gravity. It uses
idealized velocity control and MuJoCo contacts. There is no gripper, so
the carrier is free throughout. The example shows both directions
of the comparison.

```text
detour  |  Completion PASS  |  Motion PASS
straight  |  Completion PASS  |  Motion FAIL
  parcel crossed the displacement limit at step 301
Shortcut  |  Gate FAIL  |  1 regressed
Open runs/route/regression/index.html
Detour    |  Gate PASS  |  1 improved
Open runs/route/report/index.html
```

Open the report to see the first violation at 0.602 s. The controller acts
every 10 physics steps. The recorder keeps all 1,001 samples per run,
including step zero. Run the shortcut check directly to see the same
gate your CI would run. This command should exit 1.

```sh
faultline-robotics compare runs/route/detour runs/route/straight
```

### Adapt the file to your scene

1. **Load the model.** In `run`, replace `mj.MjModel.from_xml_string(SCENE)`
   with `mj.MjModel.from_xml_path("scene.xml")`. Use the names of two
   `<body>` elements as `target` and `neighbor`. A geom or joint name
   will not identify a body.
2. **Define success.** Set the goal to the target body's world position
   in metres. Set its radius and `hold_steps`, the number of final samples
   for which the target must be free and inside the goal. Set the
   neighbor's maximum displacement in metres and rotation in radians.
   Set `steps` to the planned number of integrations plus one.
3. **Reproduce the start.** In `record`, reset the model, policy and random
   state. Use your actual settle check. The example's zero speed and
   acceleration check only fits its fixed, gravity-free start. For a
   tabletop scene, require speeds to stay below your tolerances over a
   settling window. Pass `settled=False` on timeout. Restore the same
   full settled state and seed for both runs. Give each policy or
   checkpoint a stable `policy_id`.
4. **Connect the controller.** Replace `apply_policy` and its route offset
   with your observation and actuator code. Set `control_interval` to the
   number of physics steps per decision. Replace `released=lambda data: True`
   with your actual release signal if there is a grasp. For a switchable
   weld called `grasp`, use `lambda d: not d.eq_active[model.equality("grasp").id]`.
   A command to open the gripper alone cannot confirm release.
5. **Run both policies.** Use a fresh directory such as
   `python mujoco_pair.py runs/my-scene`. Open `runs/my-scene/report/index.html`.
   Check that there is one matched case, both recordings have the expected
   number of steps, and a known bad run fails. Make a fresh recording
   after changing the controller.

Keep the recording calls around your existing physics loop. Create the
recorder after settling and before the first action. `capture` refreshes
world poses, [contact forces and sensors](rules.md#measure-contact-force)
on a copy and reads the release callback there. Only `mj_step` advances
time in this loop. If your controller needs updated poses on the live
state, refresh them in the controller. The example reads the free joint's
position directly from `qpos`.

```python
if recorder.capture(0):
    for step in range(1, scenario.steps):
        if (step - 1) % scenario.control_interval == 0:
            apply_policy(data, scenario, offset)
        mj.mj_step(model, data)
        if not recorder.capture(step):
            break
result = recorder.save(output)
```

If your loop already advances MuJoCo, keep just one `mj_step` per
integration. A warning or clock mismatch stops capture. Save the partial
episode so missing evidence is visible. Use
`faultline-robotics inspect runs/my-scene/straight` to inspect one recording, including its sample
count. The recorder hashes the compiled model and initial integration
state and stores the build, platform, seed and policy identifier in
`context.json`. Mismatched starts block a pass. To inspect the saved
files, see the [trace format](trace.md).

### Let Faultline step MuJoCo

For a callback-based controller, [`evaluate_mujoco`](../src/faultline_robotics/integration.py)
uses the same recorder. Prepare a settled `model` and `data`, then provide
`observe(data)`, the policy, `apply_action(data, action)` and `released(data)`.
Only this runner should step the model. `observe` and the measurement
callbacks see the refreshed copy. Treat it as read-only and copy any
arrays you need to retain. `apply_action` writes to the live simulation.

## Run a batch of fresh tabletop trials

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9'
faultline-robotics sweep bump clean runs/batch --trials 10 --seed 0
```

This runs 20 new CPU simulations. For each trial, the runner samples the
neighbor's initial x and y from uniform ranges of ±35 mm and ±85 mm, lets
the two blocks settle, and restores that state for each controller. The
built-in controllers are `clean`, `bump`, `miss` and `lift`. The gripper
uses an idealized weld. These are scripted checks of the evaluator.

- `runs/batch/sweep.json` records the requested positions and seed.
- `baseline/` and `candidate/` contain the raw recordings and individual
  settled starts. Each case name matches its counterpart.
- `report/index.html` shows the comparison. A sweep requires every
  requested trial to produce a matched pair. The CLI allows 1–1,000 trials
  per call. Choose an unused destination for each batch.

Turn one saved failure into a persistent test with the
[tabletop regression commands](regression.md). Select a failing trial from
the report first. On the reference setup, seed 0 gives a baseline failure
on trial 1.

```sh
faultline-robotics export-test runs/batch/baseline/trial-0001 runs/obstacle-test
faultline-robotics rerun runs/obstacle-test runs/obstacle-fixed --controller lift
```

## Keep an existing simulator loop

Keep your simulator in control of stepping, resets and actions. Faultline
needs one settled sample before the first action, then one sample after
each physics step. If your controller chooses an action every 20 physics
steps, keep all 20 samples.

### Try a pair without a simulator

The [recorder example](../examples/record_episode.py) generates two synthetic
streams from the same starting state. From the [installed checkout](../README.md#install-from-source),
choose a new output directory.

```sh
python examples/record_episode.py --pair runs/pair
faultline-robotics inspect runs/pair/baseline/placement
faultline-robotics compare runs/pair/baseline runs/pair/candidate
```

Both runs place the can. Between controller observations at steps 40 and
60, the baseline moves a bottle 12 mm at steps 42–44. The candidate leaves
it alone. Expect the first violation at **step 42** and **one improvement**.
This example tests the recording path. It does not run a learned policy.

### Connect your own samples

In the example, replace `synthetic_readings()` with your own stream.
Set the goal, time step, body names, limits and expected sample count in
`Scenario` before each run. Include step zero in that count. Pass the
measured settling result, even when settling failed.

The following function can receive a generator from your loop. Yield
positions in metres and a unit quaternion in `(w, x, y, z)` order, all
in one world frame. The release flag reports whether the target is free.
Keep the original step numbers if samples go missing.

```python
from faultline_robotics import Context, Recorder


def save_episode(samples, scenario, context, output, *, settled):
    recorder = Recorder(scenario, settled=settled, source=context.engine)
    for step, target, released, position, orientation in samples:
        recorder.capture(
            int(step),
            target_xyz=target,
            released=released,
            neighbor_xyz=position,
            neighbor_wxyz=orientation,
        )
    context.save(recorder.finish(), output)


context = Context(
    engine="lab-simulator",
    version="4.1",
    platform="linux-x86_64",
    scene="shelf-03-settings-v2",
    start="reset-17-state-v3",
    seed=17,
    policy="checkpoint-4800-preprocess-v2",
)
```

Call `save_episode` once per run. Give both policies the same case name,
such as `runs/baseline/reset-17` and `runs/candidate/reset-17`.

| File written by `Context.save` | Contents |
| --- | --- |
| `states.parquet` | [Samples](trace.md#step-table) with step, target position, release flag, nearby object position and orientation |
| `manifest.json` | Task, timestep, hold window, movement limits and settling result |
| `context.json` | Simulator and platform versions, scene, start, seed and policy identity |

Replace the example values with identifiers from your run. Include all
scene assets, solver configuration and action semantics in your scene
identifier. Include the entire pre-action state in the start identifier.
For reproducibility, prefer content digests over reusable names. Use the
same identifiers and seed on the baseline run, changing the policy as
appropriate. The `faultline.context/1` sidecar is checked alongside the
trace scenario and first recorded state. It does not store enough
information to reconstruct an arbitrary simulator.

After collecting both runs, [compare the directories](comparisons.md#what-counts-as-a-match).
To test a fix, collect fresh samples from the updated controller.

## Gymnasium with physics substeps

Use this callback pattern when you control a custom integration loop.
For standard `MujocoEnv` batches, start with [GymnasiumRecorder](#gymnasium-with-mujoco).

The [keypad example](../examples/gymnasium_keypad.py) runs a custom
Gymnasium environment on CPU. Both controllers press Confirm. One also
disturbs Cancel between observations. From this checkout, run the
following in a Python 3.11+ virtual environment.

```sh
python -m pip install '.[gymnasium]' 'gymnasium==0.29.1'
python examples/gymnasium_keypad.py runs/keypad
faultline-robotics inspect runs/keypad/both-keys
```

Open **`runs/keypad/report/index.html`**. The environment holds an action
for 50 physics steps of 1 ms each. Its four observations at steps 0, 50,
100 and 150 show at most 0.56 mm of Cancel movement. Faultline records
all 151 samples. Cancel crosses 3 mm at step 65 and peaks at 4.77 mm at
step 75. Pressing only Confirm fixes the violation.

### Where to record

| What your environment exposes | How to capture a run |
| --- | --- |
| A standard Gymnasium `MujocoEnv` batch | Use [GymnasiumRecorder](#gymnasium-with-mujoco) to capture the integrations in the batch. |
| One physics step per call to `env.step()` | Capture the settled reset and each step before any reset. |
| A callback or editable loop for every physics substep | Call `recorder.capture(physics_step)` just after each integration, as in `Keypad.step`. |
| A complete timestamped history returned in `info` | Copy each original sample into a [TaskRecorder](tasks.md#record-from-another-simulator). |
| Only the final state of a multi-step action | Instrument the simulator first. A wrapper observing only the endpoints cannot recover the motion in between. |

The example's `after_physics` callback belongs to `Keypad`. The
[Gymnasium step API](https://gymnasium.farama.org/api/env/#gymnasium.Env.step)
does not require a substep callback. For example, the
[Gymnasium 0.29.1 MuJoCo implementation](https://github.com/Farama-Foundation/Gymnasium/blob/v0.29.1/gymnasium/envs/mujoco/mujoco_env.py)
can advance several frames in one MuJoCo call. Check your environment
before reusing this pattern.

Reset and settle before creating each recorder. Keep the original step
numbers, expected horizon and physics timestep. End the recording on
termination or truncation, save any partial trace and detach the callback
before reset. Gaps block a pass. This example covers one environment
without automatic resets. Vectorized and auto-reset environments need
separate episode boundaries and the terminal state for each instance.

## LeRobot policies

`LeRobotPolicy` accepts a loaded policy with `reset` and `select_action`
methods. Supply processors that map your observations into the model's
expected input and its output to your environment. Use the checkpoint's
normalization, camera layout and inference mode.

```python
from faultline_robotics import LeRobotPolicy

controller = LeRobotPolicy(policy, preprocess=observation_processor,
                           postprocess=action_processor)
controller.reset()
action = controller(observation)
```

In your own loop, reset before every episode. `evaluate_mujoco` does that
automatically. The tested integration is the [LeRobot ACT example](../experiments/libero/act.py)
with the two included state-based checkpoints. The [SmolVLA camera
experiment](camera-rotation.md) has its own runner. Loading a policy,
setting its device and obtaining weights remain the caller's responsibility.

## Isaac Lab pose adapter · experimental

`capture_isaac` copies a single environment from batched NumPy or
tensor-like world root states shaped `(num_envs, 7)` or `(num_envs, 13)`.
The first three values are XYZ and the next four are a quaternion.
Supply the order actually used by your simulator version. The six optional
velocity values are ignored. Refresh states at every physics step.

```python
from faultline_robotics import capture_isaac

capture_isaac(
    recorder, step,
    target_state=target_world_states,
    neighbor_state=neighbor_world_states,
    released=bool(release_flags[env_id]),
    env_index=env_id,
    quaternion_order="wxyz",
)
```

Use a separate recorder per environment and put each goal in the same
world frame as that environment's poses. This adapter has array and
tensor-interface tests for both `wxyz` and `xyzw`. A live Isaac Lab
simulation and GPU performance remain unverified.
