# Faultline Robotics

A robot can finish its task and still bump a nearby object.
Faultline compares robot policies from the same starting state in simulation.
It checks task completion and identifies the first physics step when a
protected object moved or rotated too far. Use a built-in placement check
or supply your simulator's success signal and set limits for each object.

## Quickstart with the published alpha

Start in an empty directory with Python 3.11 or newer and Bash or zsh.
The demo works offline after installation, without a clone, simulator or GPU.
The API may change during the alpha.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install faultline-robotics==0.1.0a2
faultline-robotics demo
```

Open **`faultline-demo/report/index.html`**. Both synthetic runs reach the
goal. In the first run, the protected object moves **25 mm at step 42**,
then returns to its starting point. The 10 mm limit catches a failure
that the final frame would hide. The second run stays within the limit.

You can check the same recordings in Python.

```python
from faultline_robotics import compare

report = compare("faultline-demo/before", "faultline-demo/after")
print(report["verdict"], report["counts"]["improved"])  # PASS 1
```

To repeat the demo, choose an unused path with
`faultline-robotics demo pair another-run`. The CLI is also available
through `python -m faultline_robotics`.

## Test your own policy

Continue in the same environment. The `sim` extra installs MuJoCo.
`init` writes an editable scene, two controllers and the recording
loop to `mujoco_pair.py` in the current directory.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a2'
faultline-robotics init
python mujoco_pair.py runs/route
```

Open **`runs/route/report/index.html`**. Both routes reach the goal. The
straight route moves the parcel more than 10 mm at step 301 on the tested
build. The detour leaves it alone. Expect **one improvement**.

To [use your scene](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/integrations.md#use-a-different-mujoco-scene),
change the XML, body names, goal, controller, settling and release checks.
Start both policies from the same state and record every physics step.
Use a new output path for each comparison.

The [CI guide](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/ci.md)
covers the default gate, which blocks any candidate failure. The
[comparison guide](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/comparisons.md)
explains the HTML, JSON, Markdown and JUnit XML reports.

## Protect several objects

Try three ways to open a drawer in a local CPU simulation. The drawer
must stay open at least 150 mm for the final 50 ms. The milk and the
glass have separate displacement and rotation limits.

```sh
python -m pip install 'faultline-robotics[sim]==0.1.0a2'
faultline-robotics demo drawer
```

Every route opens the drawer. Moving right fixes the milk violation
but bumps the glass. Open **`faultline-drawer/index.html`** and select
**Center route** to see the fix. Run `faultline-robotics init --example drawer`
to copy the scene and [adapt it to your task](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/tasks.md).

## Other tools

Install the `server` extra, then use `serve` to start the
[local dashboard](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/dashboard.md)
for the recordings from the quickstart.

```sh
python -m pip install 'faultline-robotics[server]==0.1.0a2'
faultline-robotics serve --root faultline-demo
```

Open `http://127.0.0.1:8765/` in your browser.

The `mcp` command exposes recorded evidence through an
[MCP server](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/mcp.md).

The [repository](https://github.com/harshahemanth/faultline-robotics)
includes the recorded LIBERO examples and video. Simulation results do not
establish safety on hardware.
