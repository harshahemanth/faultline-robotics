# Faultline Robotics

A robot can finish its task and still bump a nearby object.
Faultline compares robot policies from the same starting state in simulation.
It reports task completion and the first physics step when an object moved
too far, contact force exceeded a limit or a joint left its allowed range.

## Quickstart

Start in an empty directory with Python 3.11 or newer and Bash or zsh.
The demo works offline after installation, without a clone, simulator or GPU.
The API may change during the alpha.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install faultline-robotics==0.1.0a9
faultline-robotics demo
```

Open **`faultline-demo/index.html`**. Switch between **Regression**
and **Fix**. The first failure is intentional. The demo exits 0 when
the walkthrough succeeds.

### Catch a regression

The demo creates two synthetic recordings named for a fix. Use the clean
run (`after`) as the baseline and reintroduce the bump (`before`).

```sh
faultline-robotics compare faultline-demo/after faultline-demo/before --out runs/regression
```

**FAIL and exit 1 are expected.** Both runs finish the task. In the
candidate, a nearby object moves **25 mm at step 42**, past its 10 mm
limit. It returns to its starting point by the final frame. Open
**`runs/regression/index.html`** to see the spike.

### Verify the fix

Switch back to the clean run. This comparison returns **PASS and exit 0**.

```sh
faultline-robotics compare faultline-demo/before faultline-demo/after --out runs/fixed
```

Run the same checks in Python.

```python
from faultline_robotics import compare

clean, bump = "faultline-demo/after", "faultline-demo/before"
change = compare(clean, bump)
fix = compare(bump, clean)
print(change["verdict"], change["counts"]["regressed"], "regressed")  # FAIL 1 regressed
print(fix["verdict"], fix["counts"]["improved"], "improved")  # PASS 1 improved
```

To repeat the demo, choose an unused path with
`faultline-robotics demo pair another-run`. The CLI is also available
through `python -m faultline_robotics`.

## Test your own policy

### Contact force and joint limits

**Upgrading from 0.1.0a7?** If your checks read MuJoCo contacts, forces
or sensors, [record both policies again](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/rules.md#measure-contact-force).
The old recordings could contain zeros or outdated readings even during an
impact. Rescoring uses the saved values.

The MuJoCo, Gymnasium and robosuite recorders can measure
[contact forces](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/rules.md#measure-contact-force),
joint speed and position directly. Try two pushes of the same block in
Gymnasium Robotics FetchPush-v4.

```sh
python -m pip install 'faultline-robotics[fetch]==0.1.0a9'
faultline-robotics init --example fetch
python fetch_push.py runs/fetch
```

Open `runs/fetch/report/index.html`. Both controllers should reach the
goal. The faster push exceeds the example limit of 800 N. The script exits
0 when it reproduces this expected failure. The force check adds the
normal forces between the gripper and block at each physics step.
Select **Normal force (max)** in the report to see how the largest
single contact stayed under the same limit.

### Custom checks

[Add a speed limit to an existing Gymnasium loop](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/rules.md#add-a-rule-to-an-existing-gymnasium-loop)
or record a boolean condition alongside task completion. The recorder
saves the measurements, so you can compare runs offline without loading
the controller. Custom checks use trace v5. Versions 1–4 remain readable.

To try both types of check, run the following in the quickstart environment.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9'
faultline-robotics init --example rules
python custom_rules.py runs/rules
```

Open `runs/rules/index.html`. The fast press triggers both buttons and
exceeds the speed limit. The adjusted press passes both checks.
The script exits 0 when it reproduces the regression and the fix.

### Gymnasium with MuJoCo

Use [`GymnasiumRecorder`](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#gymnasium-with-mujoco)
to capture each physics step inside a single standard `MujocoEnv`.
Try the editable button example in your quickstart environment.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9'
faultline-robotics init --example gymnasium
python gymnasium_buttons.py runs/gymnasium
```

**Expect FAIL and exit 1.** Both policies press Confirm. The shortcut
moves Cancel **4.76 mm** against a 3 mm limit. By the next observation
only 0.57 mm of movement is visible. Open `runs/gymnasium/report/index.html`.
The two policies [finish early](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#when-success-ends-an-episode)
at different steps. Each needs an explicit success signal and a complete
recording through the final action.
For [Meta-World Reach](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#meta-world-reach),
set `terminate_on_success=True` on the environment and `early_success_key="success"`
on the task. The recorder accepts `1.0` when the environment terminates.

### Standalone MuJoCo

Continue in the same environment. The `sim` extra installs MuJoCo.
`init` writes an editable scene, two controllers and the recording
loop to `mujoco_pair.py` in the current directory.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9'
faultline-robotics init
python mujoco_pair.py runs/route
```

Test a shortcut against the accepted detour. Expect **FAIL and exit 1**.

```sh
faultline-robotics compare runs/route/detour runs/route/straight --out runs/shortcut
```

Open **`runs/shortcut/index.html`**. Both routes reach the goal. The
straight route moves the parcel more than 10 mm at step 301 on the tested
build. The detour leaves it alone. `runs/route/report/index.html` shows
the reverse change passing.

To [use your scene](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#use-a-different-mujoco-scene),
change the XML, body names, goal, controller, settling and release checks.
Start both policies from the same state and record every physics step.
Use a new output path for each comparison.

### robosuite

Use robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7. Run
`faultline-robotics init --example robosuite` to copy the Panda reach.
The [robosuite recorder](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#robosuite)
captures each integration in both the default split loop and the classic
loop. For a task with three protected objects, use
`faultline-robotics init --example pickplace`.

The [CI guide](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/ci.md)
covers the default gate, which blocks any candidate failure. The
[comparison guide](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/comparisons.md)
explains the HTML, JSON, Markdown and JUnit XML reports.

## Protect several objects

Try three ways to open a drawer in a local CPU simulation. The drawer
must stay open at least 150 mm for the final 50 ms. The milk and the
glass have separate displacement and rotation limits.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9'
faultline-robotics demo drawer
```

Every route opens the drawer. Moving right fixes the milk violation
but bumps the glass. Open **`faultline-drawer/index.html`** and select
**Center route** to see the fix. Run `faultline-robotics init --example drawer`
to copy the scene and [adapt it to your task](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/tasks.md).

To allow spin and limit how far a bottle can tip, rescore a Task with
[`--upright bottle 0.2`](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/tasks.md#allow-spin-and-catch-tilt).
The limit is in radians.

## Check what happens after success

With the `sim` extra installed, run this MuJoCo example from an empty directory.

```sh
faultline-robotics init --example follow-up
python mujoco_follow_up.py runs/follow-up
```

Both sliders reach the goal. The faster one coasts out 0.10 seconds after
the motor switches off. Expect exit 1 and open `runs/follow-up/report/index.html`.
Use [follow-up checks](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/follow-up.md)
only when the simulator can legally continue.

To check a simulator upgrade with the policy held fixed, use
[`compare --mode simulator`](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/comparisons.md#compare-simulator-versions).
The report counts lost and gained tasks separately even if the total stays the same.

## Other tools

Install the `server` extra, then use `serve` to start the
[local dashboard](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/dashboard.md)
for the recordings from the quickstart.

```sh
python -m pip install 'faultline-robotics[server]==0.1.0a9'
faultline-robotics serve --root faultline-demo
```

Open `http://127.0.0.1:8765/` in your browser.

The `mcp` command exposes recorded evidence through an
[MCP server](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/mcp.md).

The [repository](https://github.com/harshahemanth/faultline-robotics)
includes the recorded LIBERO examples and video. Simulation results do not
establish safety on hardware.
