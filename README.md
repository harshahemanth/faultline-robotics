<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/wordmark-dark.svg">
    <img src="docs/brand/wordmark-light.svg" alt="Faultline" width="252">
  </picture>
</h1>

<p align="center"><strong>Regression tests for robot policies in simulation</strong></p>

<p align="center">
  <a href="https://github.com/harshahemanth/faultline-robotics/actions/workflows/ci.yml"><img src="https://github.com/harshahemanth/faultline-robotics/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status on main"></a>
  <img src="docs/badges/python.svg" alt="Python 3.11 or newer">
  <a href="LICENSE"><img src="docs/badges/license.svg" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="https://harshahemanth.github.io/faultline-robotics/"><strong>Try the interactive demo</strong></a> &nbsp; | &nbsp;
  <a href="https://harshahemanth.github.io/faultline-research/libero-object/"><strong>Read the study</strong> · The robot scored 45 out of 50 twice. Six results changed.</a>
</p>

<p align="center">
  <a href="docs/brand/faultline-demo.mp4" title="Open the demo with sound">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/brand/cover.png">
      <img src="docs/brand/preview.webp" width="100%" alt="Open the 27-second demo with sound. Faultline catches a bottle tipping at 6.264 seconds. Reconstructed scene and wrist views show how rotating both images 180° led to a missed grasp.">
    </picture>
  </a>
</p>

**The task passed. The bottle fell.** Both robot policies put the can in
the basket from [all 20 starting states](docs/libero.md#matched-comparison)
in [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), a robot
simulation benchmark. Policy A moved a nearby bottle more than 10 mm twice,
tipping it over on one of those runs. Policy B stayed within the limit.

Faultline compares policies from the same starting state and flags side
effects that task success misses. Set [movement limits for each object](#protect-several-objects),
[limit contact forces](docs/rules.md#measure-contact-force) or
[check joint speed and position](docs/rules.md#joint-speed-and-position).
See the first physics step where a check failed.
[Preview the result on a pull request](#pull-request-preview).

In a [separate camera test](docs/camera-rotation.md), SmolVLA placed
the can in 6.55 seconds. When we turned the scene and wrist images
upside down before sending them to the model, the can stayed on the table.

## Quickstart

**Alpha 0.1.0a9** · Python 3.11+ · Bash or zsh · Windows untested

Start in an empty directory. The demo runs offline after installation,
without a clone, simulator or GPU. The API may change during the alpha.
If you're testing a checkout, [install from source](#install-from-source)
and run `faultline-robotics demo`.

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

## Test your own policy

**Upgrading from 0.1.0a7?** A [contact force or sensor check](docs/rules.md#measure-contact-force)
could pass on a zero or outdated reading. Re-record both policies with
0.1.0a8 or later before trusting those checks. Rescoring uses the original values.

Add limits to `Task(rules=...)` in your [existing loop](docs/rules.md#add-a-rule-to-an-existing-gymnasium-loop).
The MuJoCo, Gymnasium and robosuite recorders measure them automatically.
Replace the body names, joint names and example limits with your own.

```python
from faultline_robotics import joint_position_limit, max_contact_force, max_joint_speed

rules = (
    max_contact_force("gripper", "bottle", newtons=50),
    max_joint_speed("elbow", rad_s=2),
    joint_position_limit("drawer", meters=(0, 0.3)),
)
```

By default, force is the **sum of the normal forces** between the two
body groups at each physics step. Use `aggregation="max"` for the largest
single contact. You can also [record your own checks](docs/rules.md#use-your-simulator).

### FetchPush-v4

Two scripted controllers push a block to the same goal. Only the faster
push exceeds the example's 800 N limit between observations.

```sh
python -m pip install 'faultline-robotics[fetch]==0.1.0a9'
faultline-robotics init --example fetch
python fetch_push.py runs/fetch
```

Open **`runs/fetch/report/index.html`**. Select **Normal force (sum)**
and **Normal force (max)** to see why the combined load fails even though
every individual contact passes. The example exits 0 when it reproduces
that regression.
[See how the recorder captures all 20 physics steps per action](docs/integrations.md#fetchpush-v4).

### Gymnasium with MuJoCo

One `env.step()` can advance the simulator ten times. The
[Gymnasium recorder](docs/integrations.md#gymnasium-with-mujoco) captures
every step inside a standard single-environment `MujocoEnv` loop.

```sh
python -m pip install 'faultline-robotics[gymnasium]==0.1.0a9'
faultline-robotics init --example gymnasium
python gymnasium_buttons.py runs/gymnasium
```

**Expect FAIL and exit 1.** Both policies press Confirm. The shortcut
also moves Cancel **4.76 mm**, exceeding the 3 mm limit. By the next observation
it is only 0.57 mm from its start. Open `runs/gymnasium/report/index.html`.
Both policies [finish early](docs/integrations.md#when-success-ends-an-episode)
with a verified success signal and a complete recording through the final action.
For [Meta-World Reach](docs/integrations.md#meta-world-reach), Faultline
recognizes `info["success"] == 1.0` when the environment terminates.

### robosuite

The [robosuite recorder](docs/integrations.md#robosuite) captures every
physics step in the default 1.5.2 loop and the classic 1.4.0 loop.
Try the headless Panda with MuJoCo 3.3.7.

- `faultline-robotics init --example robosuite` compares two reaches that
  finish at the same point. Only the low route bumps the cube.
- `faultline-robotics init --example pickplace` shows how a higher transfer
  [avoids disturbing a carton](docs/integrations.md#place-a-can-without-disturbing-the-groceries).

### Standalone MuJoCo

For a standalone MuJoCo scene, use the quickstart environment on CPU.
`init` copies an [editable Python file](src/faultline_robotics/mujoco_pair.py)
with the scene, two controllers, the physics loop and the comparison.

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

To [use your own scene](docs/integrations.md#use-a-different-mujoco-scene),
load your XML, set the two body names and goal in `Scenario`, then replace
`apply_policy`, the settle check and the release signal. Keep the
`MujocoRecorder.capture` calls at step zero and after every `mj_step`.
Run again with a new output path.

Using another simulator? [Record your own samples](docs/integrations.md#keep-an-existing-simulator-loop).
For [CI](docs/ci.md), the default `--gate all` blocks every candidate failure.

## Protect several objects

All three routes open a drawer. The left route bumps the milk. Moving
right protects the milk but bumps the glass. Only the center route
keeps both objects within their limits. Run the [drawer example](src/faultline_robotics/mujoco_drawer.py)
on CPU in your Python environment.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a9'
faultline-robotics demo drawer
```

Open **`faultline-drawer/index.html`**. Switch between the right route
that fails and the center route that passes. Select a check to plot both
runs. The whole comparison travels in that one offline file.
Run `faultline-robotics init --example drawer` to copy the scene and
[adapt the checks to your own task](docs/tasks.md).

If a bottle may spin but must stay upright, use
[`--upright bottle 0.2`](docs/tasks.md#allow-spin-and-catch-tilt) to
limit tilt to 0.2 radians while allowing the turn.

## Does success last?

Both controllers move a slider into its goal. After the motor switches off,
the faster slider coasts out **0.10 seconds later**. Record both runs and
check the next second at 20 Hz with the [follow-up example](docs/follow-up.md).

```sh
faultline-robotics init --example follow-up
python mujoco_follow_up.py runs/follow-up
```

This uses the `sim` extra. Expect exit 1. Open
`runs/follow-up/report/index.html` to see the first lost check.
For changes to the simulator itself, [compare two builds with one policy](docs/comparisons.md#compare-simulator-versions).

## Inspect the LIBERO recordings

The recordings from the video are in the repository. The fixed LIBERO
task monitors five protected objects and uses the benchmark's own
completion signal. You can inspect the recordings without MuJoCo or a GPU.

### Install from source

From a fresh directory, use these steps for the recorded examples or
to work with the source.

```sh
git clone https://github.com/harshahemanth/faultline-robotics.git
cd faultline-robotics
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Inspect policy A’s run from the opening scene. We recorded it with
MuJoCo `3.3.7`.

```sh
data=examples/libero/3.3.7
faultline-robotics inspect "$data/A/reset-03"
```

**FAIL is expected.** The bottle crossed the limit almost four seconds
before LIBERO recorded a successful placement at 10 seconds.

```text
Completion PASS  |  Constraint FAIL  |  Verdict FAIL
First observed violation at step 3132 (6.2640 s)
```

### Compare the two policies

The repository includes the two starts where the policies differed.
Compare baseline B with candidate A.

```sh
faultline-robotics compare "$data/B" "$data/A" \
  --min-pairs 2 --out runs/report
```

Expect **two regressions** and exit 1. Open
`runs/report/index.html` and select `reset-20`. With policy A, the bottle
moved 13.5 mm, then settled back to 3.4 mm from its starting position.
A check of the final frame alone would miss that failure.

### Pull request preview

The [GitHub Action](docs/ci.md#optional-pull-request-comment) can post
this summary on a pull request.

> ### Faultline · FAIL
>
> 2 of 2 matched · 2 regressed · 0 improved · 0 still failing · 0 inconclusive
>
> 2 candidate failures in the matched cases.
>
> Task completed 2 → 2 · Within limits 2 → 0
>
> Example candidate violation at step 3132 (6.2640 s). Displacement 10.130 mm (limit 10.000 mm).
>
> [View the sample report](docs/ci.md#sample-report)

## Guides

- **Simulation** · [Gymnasium](docs/integrations.md#gymnasium-with-mujoco) · [robosuite](docs/integrations.md#robosuite) · [MuJoCo](docs/integrations.md#use-a-different-mujoco-scene) · [LeRobot](docs/integrations.md#lerobot-policies) · [Isaac Lab (experimental)](docs/integrations.md#isaac-lab-pose-adapter--experimental)
- **Testing** · [Compare runs in Python](docs/comparisons.md#python-and-fresh-runs) · [Compare simulator versions](docs/comparisons.md#compare-simulator-versions) · [Check after success](docs/follow-up.md) · [Verify a fix with pytest](docs/regression.md)
- **Tools** · [Local dashboard](docs/dashboard.md) · [MCP server](docs/mcp.md)
- **Experiments** · [ACT on LIBERO](docs/libero.md) · [SmolVLA camera rotation](docs/camera-rotation.md)

The LIBERO results cover one simulated manipulation task. To evaluate a
change, run the new policy in the simulator. Results do not establish
safety on hardware.

[Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Example credits](THIRD_PARTY.md) · [Apache 2.0](LICENSE)
