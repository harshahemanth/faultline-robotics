# Record your own checks

A controller presses Confirm successfully. A fast press can still push
down Cancel between observations. Two rules check what happened during
the press.

- Did the controller ever depress **both** buttons by 3 mm or more?
- Did Confirm ever move faster than **0.25 m/s**?

These thresholds are examples for one simulated mechanism.

Already have a Gymnasium loop? [Add a rule to your own policy](#add-a-rule-to-an-existing-gymnasium-loop).
For MuJoCo, you can measure [contact force](#measure-contact-force)
or [joint speed and position](#joint-speed-and-position) without writing
a measurement callback.

## Run the example

Use Python 3.11+ and an empty directory. Install the `gymnasium` extra
in your virtual environment. If you're testing a source checkout, run
`python -m pip install '.[gymnasium]'` at its root instead of the first
command below.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9'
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

Use Faultline 0.1.0a9 or later with the `gymnasium` extra. Keep your reset, settle
check and policy. In [Meta-World Drawer Open](../tests/test_metaworld_native.py),
all three controllers open the drawer. The faster controller exceeds
our example limit of 0.65 m/s. The adjusted pull stays within it.

After settling, `opened(data)` checks that the handle is within 3 cm of
the goal. The environment uses `terminate_on_success=True` and reports
`info["success"]`. Keep the same seed, action budget, rule and goal for
each run. Change `policy_id` and use a fresh `output` directory.

```diff
+from faultline_robotics import GymnasiumRecorder, Task, max_joint_speed

 sim = env.unwrapped
+speed = max_joint_speed("goal_slidey", m_s=0.65)
+task = Task(steps=1 + max_actions * sim.frame_skip, dt=float(sim.model.opt.timestep),
+            control_interval=sim.frame_skip, completion_id="open-within-3cm-v1",
+            early_success_key="success", rules=(speed,))
+recording = GymnasiumRecorder(env, task, completed=opened, settled=settled,
+    seed=seed, policy_id=policy_id)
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

## Joint speed and position

Add the relevant rules to `Task(rules=...)`. Use the joint names in your
MuJoCo model. These examples limit an elbow hinge and a sliding drawer.

```python
from faultline_robotics import joint_position_limit, max_joint_speed

rules = (
    max_joint_speed("elbow", rad_s=2.0),
    joint_position_limit("elbow", radians=(-1.2, 0.8)),
    max_joint_speed("drawer", m_s=0.65),
    joint_position_limit("drawer", meters=(0.0, 0.3)),
)
```

Speed is the absolute joint velocity, so the limit applies in both
directions. Positions at either bound pass. The recorded position
measurement is the **distance outside the range** at each step. For
the drawer above, 0.31 m reads 0.01 m over the limit. A position inside
the range reads zero. Hinge angles use the unwrapped joint coordinate.

Choose one unit per rule. MuJoCo hinge joints take radians and slides
take metres. The recorder rejects an unknown joint or a mismatched unit.
For multi-axis ball or free joints, define the component or norm with a
[custom callback](#connect-python-callbacks). To change a range, record
again. The distance alone cannot recover the original position.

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
custom `Rule`. Leave the built-in measurements out of `readings`. The
adapters supply them from the model. If you use the lower-level
`TaskRecorder` directly, you must supply all values yourself.
For example, the [editable script](../src/faultline_robotics/custom_rules.py)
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

Read from the callback argument. Closing over `env.unwrapped.data` bypasses
the refresh. Treat the supplied state and its model as read-only. Copy any
arrays you need to keep because the recorder reuses the state.

## Measure contact force

**If you used 0.1.0a7**, a check that read contacts, forces or sensors
could pass during an impact. The Gymnasium and robosuite copies could
report zero. Standalone MuJoCo could report a value from an earlier pose.
Keep the originals and record both policies again with 0.1.0a8 or later.
Give the corrected rule a new version so it cannot be paired with the old
measurement. Rescoring an old trace reads the same saved numbers.

Use two named bodies to check what the gripper applied to a bottle.
Add either or both of these rules to your task. The [FetchPush-v4
example](integrations.md#fetchpush-v4) runs a complete comparison.

```python
from faultline_robotics import max_contact_force

total = max_contact_force("gripper", "bottle", newtons=50)
single = max_contact_force("gripper", "bottle", newtons=50, aggregation="max")
```

If two fingertips press with 30 N and 25 N at the same step, the
default `aggregation="sum"` reads **55 N** and fails. The `"max"` rule
reads **30 N** and passes. Each step starts from zero. Opposing normal
forces add even if their directions cancel. The calculation excludes
friction, torque and impulses. It measures simulated contact load.

- A body includes its descendants, so a gripper can include its fingers.
  `"world"` includes only geoms attached directly to the world.
- With two names, only contacts across those two groups count. Reversing
  the names gives the same rule. Overlapping groups are invalid.
- Omit the second name for contacts with everything outside the first
  group, including the floor. Contacts within the group never count.
- No matching contact reads zero. Unknown bodies, empty groups, disabled
  contacts or constraints and models with flexible elements raise an
  error. Be sure your model allows the intended bodies to collide.

### Read a custom force or sensor

For a different measurement, write a callback. This one limits the largest
normal force at **any contact in the entire scene**, including the ground,
to 5 N. Choose the relevant contacts and limit for your task.

```python
import mujoco as mj
import numpy as np
from faultline_robotics import Rule

force = Rule("Peak normal force", "2", max_value=5.0, unit="N")

def peak_normal(data):
    wrench = np.empty(6)
    peak = 0.0
    for index in range(data.ncon):
        mj.mj_contactForce(data.model, data, index, wrench)
        peak = max(peak, float(wrench[0]))
    return peak
```

Set `rules=(force,)` on the `Task` and pass `readings={force.name: peak_normal}`
to the recorder. For a named touch sensor, read `data.sensor("load").data[0]`
instead and give that measurement its own rule. A body can have several
contacts, so its net external force can differ from the peak above.

All three MuJoCo recorders copy the integration state at the baseline and
after every physics step. Faultline runs `mj_forward` and `mj_rnePostConstraint`
on that copy before invoking callbacks. This costs an additional dynamics
calculation per sample. It leaves the live state untouched. The force refers
to the recorded pose and velocity with the controls present at that instant.
It does not measure an impulse accumulated over the previous step.

Recording stops with an error if a sensor is disabled or unwritten, if
refreshing would call a global MuJoCo callback again, or if MuJoCo sleep
mode could change the contact set on the copy. In those cases, supply
independently verified measurements to `TaskRecorder.capture` in your own
physics loop. Use `None` when a reading is unavailable.

## Interpret and share the result

Give each rule a stable name and change its version whenever the reading
logic changes. The two sides must agree on name, version, units and limit.
Faultline cannot detect a callback change if the producer reuses its
version. The [v5 trace](trace.md#custom-rules-v5) contains the readings.
Use Faultline 0.1.0a8 or later to read these files, including in CI.
Version 0.1.0a6 reports `Unsupported trace schema`.
Opening or rescoring it never imports a callback. A saved predicate can
show when it was false. To evaluate a different predicate, record again.

A failed-step count measures the number of physics samples in violation.
For example, the interlock fails at five consecutive steps during one press.
A missing reading prevents a pass. A recorded violation still fails its
check. Incomplete comparisons cannot establish a fix. Keep the default
`--gate all` when any remaining violation should block the change.
