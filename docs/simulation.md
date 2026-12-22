# Scripted tabletop simulation

The [optional runner](../src/faultline_robotics/sim.py) uses the same v1 trace and
scorer as the offline fixtures. From the repository root in an activated environment, run

```sh
python -m pip install -e '.[sim,dev]'
python -c 'import mujoco; print(mujoco.__version__)'
python -m pytest -q tests/test_mujoco.py tests/test_regression.py
python benchmarks/mujoco_cpu.py
```

Without MuJoCo the suite skips the simulator, regression and LIBERO monitor
modules. The explicit import above catches an incomplete setup.

## What the demo tests

Two free boxes start on a horizontal plane. A motion-capture body follows
waypoints or a [position feedback controller](regression.md). A [weld constraint](https://mujoco.readthedocs.io/en/stable/XMLreference.html#equality-weld)
attaches the target to the gripper from steps 1 through 1100.
Release means the weld is disabled. This idealization cannot test grasp
forces, slipping or gripper perception.

- Each step is 2 ms. Before step zero both boxes must stay below 1 mm/s
  and 0.01 rad/s for 25 consecutive steps within a 500-step settling budget.
  A timeout produces an empty, unsettled trace.
- The normal episode contains 1,500 integrations plus the baseline.
  After each integration, the recorder calls
  [mj_kinematics](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-kinematics)
  to refresh the world poses before copying them. The script updates once per step.
- The goal tolerance is 20 mm for the last 100 released samples. Neighbor
  limits are 10 mm and 0.2 rad throughout. The low path in `bump`
  pushes the neighbor through contact. The high path in `miss` stops 80 mm
  short of the goal.
- A simulator warning or nonfinite position or velocity stops capture before
  the affected sample. The original horizon stays in the manifest. A partial
  recording can preserve an earlier failure and cannot pass. Trace v1 reports
  incomplete data without encoding the specific simulator warning.

The separate [timing test](../tests/test_mujoco.py) compares a free body's
integrated coordinates with recorded positions and orientations. At 1 m/s
it should first exceed 11 mm at step 6. A one-step delay changes this to step 7.
The test checks the in-memory trace and the saved bundle.

## Interpret the benchmark

The [benchmark](../benchmarks/mujoco_cpu.py) warms up once and reports medians
over ten sequential trials with 10,000 integrations each. One measurement
uses a stationary scene in a single native stepping call. The other includes
model creation, settling, the scripted bump, waiting out the remaining time,
capturing every pose, saving, reloading and scoring. The 20-second episode
includes a long stationary tail. Per-stage medians need not sum to the overall
median. Peak RSS includes the Python process and imported libraries. The
bundle size covers the two v1 trace files. The benchmark excludes the
optional regression file and the time to export a test. These timings exclude images, rendering,
policy inference and hardware I/O.

## Local measurements

Measured 2026-12-20 on an Apple M4 Pro with 24 GiB of memory, macOS arm64,
Python 3.13.9, MuJoCo 3.17.0, NumPy 2.3.5 and PyArrow 21.0.0. The runner
used the scripted `bump` case. Each column is a separate process.
PyArrow reported that the sandbox denied access to CPU cache size and
feature queries. The 20-second run includes 17 extra seconds of rest.

| Measurement | [3 s demo](measurements/macos-3.17.0-3s.json) | [20 s episode](measurements/macos-3.17.0-20s.json) |
| --- | ---: | ---: |
| Trials after warm-up | 20 | 10 |
| Integrations per trial | 1,500 | 10,000 |
| Setup, settling, transfer and recording | 15.981 ms | 97.241 ms |
| Save and reload | 1.434 ms | 4.868 ms |
| Score | 0.278 ms | 1.147 ms |
| **Total median** | **17.801 ms** | **103.228 ms** |
| Steps per wall-clock second, end to end | 84,263 | 96,873 |
| Peak process RSS | 136.2 MiB | 167.2 MiB |
| Saved v1 trace | 107,106 bytes | 600,165 bytes |

Reproduce the shorter trial with
`python benchmarks/mujoco_cpu.py --integrations 1500 --repeats 20`.
The default command runs the longer trial. The times measure a warmed
Python process, excluding shell startup, imports and package installation.
These results support local CPU development. See the [SmolVLA pilot](smolvla.md#compute-and-reproduction)
for timings and memory with camera rendering and a pretrained model.
