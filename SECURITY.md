# Security and privacy

Faultline is an alpha tool for testing simulated behavior. Never use a
passing report as authorization to operate equipment or as evidence of
physical safety.

## Using the tools

- Load trusted traces, checkpoints and simulation files. Use a dedicated
  workspace. Keep secrets, unreviewed files, links and unrelated private
  directories outside it. Do not let untrusted writers modify the workspace
  while the server is running.
- The dashboard is for a single trusted team. Leave it on loopback for
  local use. For a remote deployment require a strong `FAULTLINE_TOKEN`,
  an HTTPS endpoint, network access controls and appropriate storage
  permissions. Do not expose the raw service to the public internet.
- Treat MCP as access to your workspace. A client can send returned
  evidence to a model provider. Keep `--allow-sim` off unless new files and
  CPU work are intended. Limit CPU, memory and disk usage outside the service.
- Reports, generated tests, SQLite history, raw trajectories and attached
  clips can reveal project identifiers and behavior. Check the files before
  sharing or uploading to CI. Faultline does not need analytics credentials.
- Use a dedicated Python environment. The robotics distribution and command
  are `faultline-robotics`. Import `faultline_robotics` in Python.
  The `faultline` name on PyPI refers to [another project](https://pypi.org/project/faultline/).

## Reporting a problem

If the repository's Security tab offers private vulnerability reporting,
use it. Otherwise open a minimal issue asking a maintainer for a private
contact channel. Keep customer traces, credentials and sensitive details
out of public issues. Include the affected revision and a small synthetic
reproduction when a private channel is available.
