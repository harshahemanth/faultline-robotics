# Self-host the comparison dashboard

Use a single trusted workspace on one machine. Faultline queues comparisons,
keeps completed reports in SQLite and serves a browser interface. It has
one worker process, a bounded queue and optional scripted MuJoCo trials.
Managed cloud workers, multi-tenant accounts and arbitrary model uploads
are outside this alpha.

## Local use

From the [installed checkout](../README.md#install-from-source),
start with the included evidence.

```sh
python -m pip install -e '.[server]'
faultline-robotics serve --root examples/libero/3.3.7
```

Open [the local dashboard](http://127.0.0.1:8765/), choose **New comparison**,
and select B as the baseline and A as the candidate. Set the minimum to 2.
The two selected cases should both regress. Select `reset-20` to inspect the
brief excursion, then switch the inputs for a passing comparison. The history
menu returns to previous results. Use **Export JSON** for the selected job.

The default bind is `127.0.0.1:8765`. Use `--port` to change it. Stop with
Ctrl+C. The default history file is `runs/faultline-<workspace-id>.sqlite3`
under the launch directory. Specify `--db` to choose another location.
A database belongs to one resolved workspace path. Keep separate database
volumes for different datasets, even when mounting them at the same path.
Run only one service process per database.

For an empty workspace with live scripted trials, stop the previous server
and run the following.

```sh
python -m pip install -e '.[sim,server]'
mkdir -p runs/lab
faultline-robotics serve --root runs/lab --db runs/lab-history.sqlite3 --allow-sim
```

Choose **Fresh MuJoCo trials**, two controllers, a seed and a trial count.
The worker writes the baseline, candidate and actual starts under
`generated/` in the workspace. The [sweep protocol](integrations.md#run-a-batch-of-fresh-tabletop-trials)
explains the geometry. The worker accepts up to 1,000 pairs per sweep.
The server never silently retries a job interrupted by a restart.

## Docker

Build from the repository root. This example keeps the evidence read-only,
publishes the port on the host loopback interface and stores history
in a named volume.

```sh
docker build -t faultline-local .
export FAULTLINE_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker run --rm --name faultline-local -e FAULTLINE_TOKEN \
  -p 127.0.0.1:8765:8765 \
  --mount "type=bind,src=$PWD/examples/libero/3.3.7,dst=/data,readonly" \
  --mount type=volume,src=faultline-history,dst=/state \
  faultline-local
```

For browser access, make the generated token available to yourself in
your password manager or another private channel before starting the
container. Enter it when prompted. The client holds it in memory until
the tab closes or reloads. For a persistent service, supply a stable token
from your secret store. Do not commit it. Binding outside loopback requires
`FAULTLINE_TOKEN` with 32–256 printable ASCII characters excluding spaces.
Only use remote access behind HTTPS with appropriate network controls.

To run scripted sweeps in a container, use writable volumes for both
`/data` and `/state` and append `--allow-sim` to the command. The container
runs as UID 10001. Monitor capacity and remove old trial directories and
history files under your own retention policy. The API has no deletion
endpoint.

## HTTP interface

Use `Content-Type: application/json` for POST. If a token is configured,
send `Authorization: Bearer <token>` on every API request. Health and the
empty browser shell are public to clients that can reach the service.
There are no upload or code execution endpoints.

| Method and path | Purpose |
| --- | --- |
| `GET /healthz` | Check that the service responds |
| `GET /api/recordings` | List available recording, suite and test IDs |
| `POST /api/comparisons` | Queue `baseline` and `candidate` IDs, optional `gate` and `min_pairs` |
| `POST /api/sweeps` | With simulation enabled, queue two controller names as `baseline` and `candidate`, optional `gate`, `trials` and `seed` |
| `GET /api/comparisons` | Recent jobs, available controllers and trial limit |
| `GET /api/comparisons/{id}` | Status, progress, output folder if applicable and final report |

Both listing endpoints accept `offset` and `limit`, up to 500 items.
Submission returns HTTP 202 and a job ID. Poll for `complete` or `error`.
A completed job can have a failing or inconclusive verdict. There are
eight slots including the active job. A full queue returns 429.
`--workers` sets concurrent case comparisons within a job, between 1
and 16. It does not multiply inference workers.

```sh
curl -fsS -H 'Content-Type: application/json' \
  -d '{"baseline":"B","candidate":"A","min_pairs":2}' \
  http://127.0.0.1:8765/api/comparisons
```

This example uses the first local server without a token. Use the
[CLI](comparisons.md) to generate a portable HTML report with an MP4.
Keep the raw recordings if you need to audit or rescore a historical run.
