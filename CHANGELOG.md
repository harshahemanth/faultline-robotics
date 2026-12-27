# Changelog

## 0.1.0a9 · Check contact forces and joint limits in MuJoCo

- [Compare two pushes in FetchPush-v4](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/integrations.md#fetchpush-v4).
  Install the `fetch` extra and run `faultline-robotics init --example fetch`.
  The recorder captures all 20 physics steps per action and preserves
  the environment's finger reset. Both pushes reach the goal. Only the
  faster one exceeds the example force limit.
- [Limit contact forces](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/rules.md#measure-contact-force)
  between two named body groups. `max_contact_force` sums normal forces
  at each step by default. Choose `aggregation="max"` for a single contact.
- Set [joint speed and position limits](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a9/docs/rules.md#joint-speed-and-position)
  with `max_joint_speed` and `joint_position_limit`. MuJoCo, Gymnasium
  and robosuite recorders measure hinge and slide joints automatically.
- These checks use the existing v5 trace format. Existing recordings
  keep their scoring behavior. Re-record both sides to add a measurement.

## 0.1.0a8 · Fix false passes on contact force checks

- [Check simulated contact forces](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a8/docs/rules.md#measure-contact-force)
  at the baseline and every physics step. Gymnasium and robosuite could
  report zero during contact. Standalone MuJoCo could report an earlier
  force. All three recorders now refresh contacts, forces and sensors on
  a private copy before calling the rule.
- **Re-record both sides** if a check used these readings in 0.1.0a7.
  Rescoring cannot recover missing forces. The trace format is unchanged.
- Standalone MuJoCo capture leaves live poses and sensor buffers untouched.
  Measurement callbacks and `evaluate_mujoco` observations use the refreshed
  copy. Keep callbacks read-only. Recording stops if it cannot obtain
  reliable measurements.
- `compare` and `sweep` now print `>` in the terminal. Saved Markdown and
  XML keep their escaping.

## 0.1.0a7 · Check joint speeds and custom conditions

- [Add a custom check to your policy loop](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a7/docs/rules.md#add-a-rule-to-an-existing-gymnasium-loop).
  Record a boolean condition or a numeric measurement at every physics
  step, with or without protected objects. In the Meta-World example,
  three controllers open the drawer. Only the fastest exceeds the speed limit.
- The CLI, GitHub Action and offline report identify the first failed
  check. To try the interlock and speed checks, install the `gymnasium` extra
  and run `faultline-robotics init --example rules`.
- Recorders now accept a scalar NumPy boolean for `settled`. A failed
  start check still blocks a pass.
- Custom checks use [trace v5](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a7/docs/trace.md#custom-rules-v5).
  Rescoring reads saved values without importing callbacks. Upgrade your
  readers and CI before using v5. Version 0.1.0a6 reports `Unsupported trace schema`.
- Recordings from v1 through v4 retain their scoring rules. V4 remains
  the first-success format. A mismatch between a label and the fields or
  columns raises an error. Keep any [experimental custom v4 originals](https://github.com/harshahemanth/faultline-robotics/blob/v0.1.0a7/docs/trace.md#recordings-from-the-experimental-custom-v4-writer)
  and re-record in a new directory. Do not relabel those files.

## 0.1.0a6 · Compare simulator versions and check what happens after success

- Use `compare --mode simulator` to compare the same policy on two
  builds of one simulator. The default policy comparison still requires a
  matching runtime and recorded start. Reports separate task losses from
  gains and distinguish changed reset inputs from changes during settling.
- Record a live task through its first successful control with
  `Task(stop_on_success=True, ...)`. This opts into trace v4. Older
  recordings retain their existing format and scoring rules.
- Add `--follow-up-seconds 1` to require a second of continued success.
  The report distinguishes any loss at a control check from a loss at
  the last check. Try `faultline-robotics init --example follow-up` with
  the `sim` extra. Never continue a terminated or truncated environment.
- The GitHub Action accepts `mode` and `follow-up-seconds`. The offline
  report filters matched cases by task losses, gains, motion failures on
  completed tasks and follow-up losses.

## 0.1.0a5 · Record robosuite 1.5 and recognize Meta-World success

- Capture all physics steps in robosuite 1.5.2 with its default split
  loop. The classic loop and robosuite 1.4.0 still work. Both Panda
  examples use MuJoCo 3.3.7. Copy one with
  `faultline-robotics init --example robosuite` or
  `faultline-robotics init --example pickplace`.
- Accept exact floating-point `0.0` and `1.0` in the configured terminal
  success field. Meta-World Reach can now finish early when it reports
  `info["success"] == 1.0` and terminates. A manual stop, timeout or
  incomplete recording still cannot pass. The trace format is unchanged.

## 0.1.0a4 · Catch motion between Gymnasium observations

- Keep PyArrow below 26 on Python 3.11 and 3.12 to support environments
  with NumPy 1.26, including robosuite 1.5.2 with Mink 0.0.5. Python
  3.13 and newer require NumPy 2.1 or later and can use newer PyArrow.
- Capture every physics step in a single standard Gymnasium MuJoCo
  environment with `GymnasiumRecorder`. Install the `gymnasium` extra
  and run `faultline-robotics init --example gymnasium` to try it.
  The example catches a button moving 4.76 mm between observations.
- Opt into early success with `Task(early_success_key="is_success", ...)`.
  A successful termination needs complete physics evidence and the full
  final hold. A timeout or cut-off recording cannot shorten the check.
  This option writes trace v3, which requires a 0.1.0a4 or newer reader.
  Fixed-length recordings keep their original format.
- Allow a protected object to spin while limiting its tilt. Apply
  `stays_upright` or `--upright BODY MAX_TILT_RAD` to v2 or v3 Task
  recordings. Inspect the first crossing and the tilt plot in the report.
- Copy an editable robosuite PickPlace test with
  `faultline-robotics init --example pickplace`. Compare three paths and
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
