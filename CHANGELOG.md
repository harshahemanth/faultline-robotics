# Changelog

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
