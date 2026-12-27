# Record your own checks

A controller presses Confirm successfully. A fast press can still push
down Cancel between observations. Two rules check what happened during
the press.

- Did the controller ever depress **both** buttons by 3 mm or more?
- Did Confirm ever move faster than **0.25 m/s**?

These thresholds are examples for one simulated mechanism.

Already have a Gymnasium loop? [Add a rule to your own policy](#add-a-rule-to-an-existing-gymnasium-loop).

## Run the example

Use Python 3.11+ and an empty directory. Install the `gymnasium` extra
in your virtual environment. If you're testing a source checkout, run
`python -m pip install '.[gymnasium]'` at its root instead of the first
command below.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a7'
faultline-robotics init --example rules
python custom_rules.py runs/rules
```

Open **`runs/rules/index.html`**. Select **Confirm speed** or
**Button interlock**. On the tested simulator the shortcut reaches
0.293 m/s at step 2. Both buttons are down together at steps 3–7.
By the next policy observation at step 10 both violations have ended.
Select **Adjusted press** to see a fresh run from the same start.
The walkthrough exits 0 when it reproduces both failures and the fix.

Run the gate directly in CI. The first comparison blocks with exit 1.
Run the second separately to verify the fix with exit 0.

```sh
faultline-robotics compare runs/rules/baseline runs/rules/shortcut
```

```sh
faultline-robotics compare runs/rules/shortcut runs/rules/adjusted
```

## Add a rule to an existing Gymnasium loop

Use Faultline 0.1.0a7 or later with the `gymnasium` extra. Keep your reset, settle
check and policy. In [Meta-World Drawer Open](../tests/test_metaworld_native.py),
all three controllers open the drawer. The faster controller exceeds
our example limit of 0.65 m/s. The adjusted pull stays within it.

After settling, `opened(data)` checks that the handle is within 3 cm of
the goal. The environment uses `terminate_on_success=True` and reports
`info["success"]`. Keep the same seed, action budget, rule and goal for
each run. Change `policy_id` and use a fresh `output` directory.

```diff
+from faultline_robotics import GymnasiumRecorder, Rule, Task

 sim = env.unwrapped
+speed = Rule("Drawer speed", "1", max_value=0.65, unit="m/s")
+task = Task(steps=1 + max_actions * sim.frame_skip, dt=float(sim.model.opt.timestep),
+            control_interval=sim.frame_skip, completion_id="open-within-3cm-v1",
+            early_success_key="success", rules=(speed,))
+recording = GymnasiumRecorder(env, task, completed=opened, settled=settled,
+    seed=seed, policy_id=policy_id,
+    readings={speed.name: lambda data: abs(data.joint("goal_slidey").qvel[0])})
 for _ in range(max_actions):
     action = policy.get_action(obs)
-    obs, reward, terminated, truncated, info = env.step(action)
+    obs, reward, terminated, truncated, info = recording.step(action)
     if terminated or truncated:
         break
+result = recording.save(output)
```

For your own task, replace the joint name, limit, units, success check
and `completion_id`. Set `settled` from a single Python or NumPy boolean.
A false start check leads to `INSUFFICIENT_DATA`. For a fixed-length task,
omit `early_success_key` and run the full budget. See [early termination](integrations.md#when-success-ends-an-episode)
for other ways an episode can end.

If your output directories are `accepted`, `faster` and `corrected`, run
`faultline-robotics compare accepted faster` to catch the regression
(exit 1), then `faultline-robotics compare faster corrected` to verify
the fix (exit 0).

## Use your simulator

Declare each rule before recording. A condition must return a boolean
at every physics step, including the baseline. `True` means the condition
held. For a numeric maximum, supply a unit and return a number in that
unit. Equality passes. Use `None` when a reading is unavailable.
Numeric limits and readings use float64. The recorder rejects integers
that would lose precision, so rescale large counters before recording.

This short example uses only the base package.
Replace the illustrative readings with values from your simulator.

```python
from faultline_robotics import Rule, Task, TaskRecorder, score

task = Task(
    steps=4, dt=0.005, control_interval=3, completion_id="pressed-v1",
    rules=(
        Rule("Interlock", version="1"),
        Rule("Confirm speed", version="1", max_value=0.25, unit="m/s"),
    ),
)
recorder = TaskRecorder(task, settled=True, source="example")
for step, speed in enumerate([0.0, 0.15, 0.29, 0.02]):
    recorder.capture(step, completed=step == 3,
                     readings={"Interlock": True, "Confirm speed": speed})
result = score(recorder.finish())
print(result.completion, result.constraint, result.first_observed.step)  # PASS FAIL 2
```

Use [Context](integrations.md#connect-your-own-samples) to pair external
recordings. You can combine rules with [protected object limits](tasks.md).

## Connect Python callbacks

`GymnasiumRecorder`, `RobosuiteRecorder`, `MujocoRecorder` and
`evaluate_mujoco` accept a `readings` mapping with one callable per
declared name. For example, the [editable script](../src/faultline_robotics/custom_rules.py)
uses these two joint readings.

```python
def interlock(data):
    confirm = data.joint("confirm").qpos[0]
    cancel = data.joint("cancel").qpos[0]
    return not (confirm >= 0.003 and cancel >= 0.003)

def speed(data):
    return abs(data.joint("confirm").qvel[0])
```

Pass `readings={"Interlock": interlock, "Confirm speed": speed}` with
the task above. Use the timestep, control interval and total sample budget
of your actual environment. Keep the separate `completed` callback.
For verified early success [configure the terminal signal](integrations.md#when-success-ends-an-episode).

Read the state without modifying it. Use joint positions, velocities or
current body poses. The Gymnasium and robosuite scratch states do not
refresh sensors or contact forces. Do not use their contact arrays for
force limits. If you own the simulation loop you can supply independently
measured values directly to `TaskRecorder.capture`.

## Interpret and share the result

Give each rule a stable name and change its version whenever the reading
logic changes. The two sides must agree on name, version, units and limit.
Faultline cannot detect a callback change if the producer reuses its
version. The [v5 trace](trace.md#custom-rules-v5) contains the readings.
Use Faultline 0.1.0a7 or later to read these files, including in CI.
Version 0.1.0a6 reports `Unsupported trace schema`.
Opening or rescoring it never imports a callback. A saved predicate can
show when it was false. To evaluate a different predicate, record again.

A failed-step count measures the number of physics samples in violation.
For example, the interlock fails at five consecutive steps during one press.
A missing reading prevents a pass. A recorded violation still fails its
check. Incomplete comparisons cannot establish a fix. Keep the default
`--gate all` when any remaining violation should block the change.
