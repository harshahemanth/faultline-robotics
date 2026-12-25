# Changelog

## Unreleased

- Capture every physics step in a standard Gymnasium MuJoCo environment
  with `GymnasiumRecorder`. Try `faultline-robotics init --example gymnasium`
  to see a button cross its limit and return between observations.
- Accept an early success when the environment reports it explicitly and
  the recording proves the final hold. Fixed-length tasks keep their
  original format. A cut-off recording still cannot pass.
- Allow a protected object to spin while limiting its tilt. Apply
  `stays_upright` or `--upright BODY MAX_TILT_RAD` to v2 or v3 Task
  recordings. Inspect the first crossing and the tilt plot in the report.
- Copy an editable robosuite PickPlace test with `faultline-robotics init
  --example pickplace`. Compare three paths from a settled start and
  inspect which grocery moved when the Panda transferred the can.

## 0.1.0a3 · Record robosuite actions and catch regressions

- Record each physics step in a native robosuite 1.4.0 control loop using
  `RobosuiteRecorder`. Copy the Panda example with
  `faultline-robotics init --example robosuite`. It compares two routes
  to the same point and detects when the lower one moves a protected cube.
- Open `faultline-demo/index.html` to switch between a blocked change
  and the fix. The previous `report/` folder still contains the fix.
  The editable MuJoCo example also checks the shortcut first.
- Try the Gymnasium keypad in `examples/gymnasium_keypad.py`. It shows
  how to capture a transient between observations when you control the
  physics loop.
- See completion and motion counts alongside the measured violation and
  limit in the optional pull request comment.

## 0.1.0a2 · Multi-object tasks

- Add `Task`, `MotionLimit` and `TaskRecorder` for a simulator's completion
  signal and separate displacement and rotation limits on named objects.
  The new `faultline.trace/2` format lives alongside the v1 placement format.
- Run `faultline-robotics demo drawer` with the `sim` extra, then copy the
  example with `faultline-robotics init --example drawer`.
- **CI behavior change for LIBERO.** The regressions gate now blocks a
  newly failing object or motion rule even when another rule already
  failed. Task recordings use the same semantics. Legacy placement checks
  still use the single combined motion result. The default gate is unchanged.
- View each protected object's two curves and first violations in the
  portable HTML report. The drawer example includes both comparisons in
  one offline file. Select a route or a check to change the plot.
- See the first newly failing motion check in Markdown, JUnit and CI
  even when an existing violation occurs earlier. JSON preserves both
  `first_observed` for each recording and `first_new_motion` for a regression.

## 0.1.0a1 · First alpha

- Compare saved runs or suites with a strict or regression-only gate,
  matched-case minimum, and separate task and movement outcomes.
- Export a portable HTML report with optional MP4, JSON, Markdown and
  JUnit XML. Inspect the first violation and displacement through time.
- Run `faultline-robotics demo` offline. Use `faultline-robotics init` to
  copy a MuJoCo example and adapt `MujocoRecorder` to your physics loop.
- Run paired CPU MuJoCo sweeps, record an external MuJoCo policy, wrap a
  loaded LeRobot policy or copy batched Isaac Lab poses. The Isaac Lab
  adapter is experimental.
- Inspect evidence from four local MCP tools. Enable three more tools
  explicitly for running tabletop trials, exporting tests and checking fixes.
- Queue comparisons through the self-hosted dashboard or API. Keep results
  in workspace-specific SQLite history. Optional fresh trials use the
  built-in controllers.
- Add a GitHub Action and an example CI workflow with optional PR comments.

The distribution and command are `faultline-robotics`. In Python, use
`import faultline_robotics`. This version reads `faultline.trace/1` and
`faultline.libero/1` recordings. The [comparison guide](docs/comparisons.md)
describes the execution context needed to match two runs.
