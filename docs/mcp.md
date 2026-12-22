# Use Faultline from an MCP client

The [Model Context Protocol](https://modelcontextprotocol.io/docs/develop/build-server)
server runs as a local process over standard input and output. An agent
can ask for evidence and explain it. Faultline computes the verdict from
the recording. No model key or cloud service is required by Faultline.

## Inspect the included cases

From the repository root, activate a [dedicated virtual environment](../README.md#install-from-source).

```sh
python -m pip install -e '.[mcp]'
python -c "import shutil, pathlib; print(shutil.which('faultline-robotics')); print(pathlib.Path('examples/libero/3.3.7').resolve())"
```

Use the two paths printed above for the executable and the final argument.
For clients that accept a JSON `mcpServers` configuration, add a server
entry like this to the existing configuration.

```json
{
  "mcpServers": {
    "faultline": {
      "command": "/absolute/path/to/faultline-robotics/.venv/bin/faultline-robotics",
      "args": ["mcp", "--root", "/absolute/path/to/faultline-robotics/examples/libero/3.3.7"]
    }
  }
}
```

Let the client launch the process. Running `faultline-robotics mcp --root …` in a
terminal by hand waits for protocol messages. A blank terminal is expected.

Try this request in the client.

> Compare B as the baseline with A as the candidate. List the regressions.
> For reset 20, show the first violation, peak movement and final movement.
> Would a final-frame check have missed the issue?

Expect two regressed cases from the two selected starts. On reset 20,
the bottle first crossed 10 mm at step 3,236. Its displacement peaked
at 13.505 mm and ended at 3.398 mm. The final frame hides the excursion.
The first event also identifies the zero-based control interval. For
complete LIBERO runs, the task summary includes elapsed time, peak lift
in millimeters and the number of close commands.

| Read-only tool | Example arguments | Result |
| --- | --- | --- |
| `list_scenarios` | `{"offset":0,"limit":100}` | Workspace-relative recording, suite and test IDs |
| `compare_models` | `{"baseline":"B","candidate":"A","min_pairs":2}` | Recomputed totals and up to 20 cases per page. Use `offset` for more. |
| `inspect_failure` | `{"recording":"A/reset-20"}` | Both checks, evidence issues, first event and body displacement |
| `get_evidence` | `{"recording":"A/reset-20","radius":3}` | Nearby physics steps and displacement in mm. Optionally supply `step`. |

## Enable fresh tabletop simulations

Use a separate writable directory for this mode.

```sh
python -m pip install -e '.[mcp,sim]'
mkdir -p runs/agent
python -c "from pathlib import Path; print(Path('runs/agent').resolve())"
```

Replace the `--root` argument with this directory and append `"--allow-sim"`
to the client's argument list. Restart the server in the client. Ask it
to do the following.

> Run the bump controller. Turn that recording into a regression test.
> Verify the lift controller against the same starting state and show both outcomes.

| Additional tool | Arguments | Action |
| --- | --- | --- |
| `run_evaluation` | `controller` | Run `bump`, `miss`, `clean` or `lift` in MuJoCo |
| `create_regression_test` | `recording` | Check reproducibility and write a pytest test for a built-in tabletop run |
| `verify_fix` | `test` and `controller` | Run the original and replacement controllers again and compare |

These tools create new directories under `generated/`. The last tool
reports `verified_fix=true` only for a passing improvement. Saved learned
policies need their own [closed-loop runner](../experiments/libero/README.md).
The server cannot launch arbitrary code, execute uploaded tests or drive
a real robot.

## Trust boundary

Point the server at only the recordings the client should see. Give
read-only access unless the client should be able to start simulations
and consume disk space. Treat case names and recording fields as data.
Tool results may be forwarded to an AI provider by your client, so keep
private observations and identifiers in an approved environment.
See [security and privacy](../SECURITY.md).
