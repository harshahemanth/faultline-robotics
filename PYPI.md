# Faultline Robotics

A robot can finish its task and still bump a nearby object.
Faultline compares robot policies from the same starting state in simulation.
The general recorder tracks **one target and one protected object**. It checks
that the target stays released inside the goal during the final hold window
and reports the first physics step when the protected object moves or
rotates too far.

## Quickstart

Start in an empty directory with Python 3.11 or newer and Bash or zsh.
The demo works offline after installation, without a clone, simulator or GPU.
The API may change during the alpha.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install faultline-robotics==0.1.0a1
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
python -m pip install 'faultline-robotics[sim]==0.1.0a1'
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

## Other tools

Install the `server` extra, then use `serve` to start the
[local dashboard](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/dashboard.md)
for the recordings from the quickstart.

```sh
python -m pip install 'faultline-robotics[server]==0.1.0a1'
faultline-robotics serve --root faultline-demo
```

Open `http://127.0.0.1:8765/` in your browser.

The `mcp` command exposes recorded evidence through an
[MCP server](https://github.com/harshahemanth/faultline-robotics/blob/main/docs/mcp.md).

The [repository](https://github.com/harshahemanth/faultline-robotics)
includes the recorded LIBERO examples and video. Simulation results do not
establish safety on hardware.
