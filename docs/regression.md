# Reproduce one failed transfer

The original and candidate controllers run from one settled state. The
test requires successful placement and compliance with both neighbor
limits. The [simulation](simulation.md) is deterministic on the measured
build, uses idealized grasps and has no cameras, external assets or randomness.

## Run it

Start with the [base install](../README.md#install-from-source)
and run from the checkout root. Use a new output directory each time.
This example pins MuJoCo 3.17.0 to match the recorded results. The test
requires the scripted tabletop's saved state. The learned-policy examples
do not include that state.

```sh
python -m pip install -e '.[sim,dev]' 'mujoco==3.17.0'
mkdir -p runs
run=$(mktemp -d runs/transfer.XXXXXXXX)
faultline-robotics simulate bump "$run/original"
faultline-robotics export-test "$run/original" "$run/test"
```

The recording reported a successful placement and a neighbor violation.
Export checks that the recording is complete, restores the starting state
and runs the original controller. Every sample, the scenario and the
source must match the recording before a test is written.

Keep the same shell open so `$run` points at this test. To reproduce the
failure, run each command separately. Both should exit 1.

```sh
faultline-robotics rerun "$run/test" "$run/before" --json
python -m pytest -q "$run/test"
```

Try the feedback controller. Both commands below should exit 0.

```sh
faultline-robotics rerun "$run/test" "$run/after" --controller lift --json
FAULTLINE_CONTROLLER=lift python -m pytest -q "$run/test"
```

| Controller | How it chooses motion | Completion | Peak neighbor movement | Verdict |
| --- | --- | --- | ---: | --- |
| `bump` | Moves sideways before lifting | PASS | 25.187 mm | FAIL |
| `lift` | Waits for observed vertical clearance before moving sideways | PASS | 0.006 mm | PASS |

![At step 170 the original controller moved the neighbor beyond 10 mm. The lift controller stayed within the limit.](measurements/transfer.png)

The two other [scripts](../src/faultline_robotics/controllers.py) are `clean`, a
fixed high path, and `miss`, which stops short of the goal. Only `lift` uses
position feedback. It reads exact simulator positions every 2 ms and begins
moving sideways when the target center is at least 75 mm above the neighbor
center. This setup does not measure perception quality or learned behavior.

## What travels with a test

- `simulate` and `rerun` save the [v1 trace](trace.md) plus `start.json` when
  settling succeeds. Existing offline traces remain readable. Missing
  integration state cannot be reconstructed from body poses alone.
- `export-test` creates a directory containing `start.json` and a pytest
  file with a unique name so multiple exports can run together. The test
  is independent of the original files. It can run with the compatible
  Faultline package installed. Only built-in controllers are supported.
- The `faultline.tabletop/1` file stores the full
  [MuJoCo integration state](https://mujoco.readthedocs.io/en/stable/computation/#reproducibility)
  including warm-start values. It pins the built-in scene by hash, the
  MuJoCo version, OS family, machine architecture, integration and solver
  choices, thresholds, observation and action conventions, release schedule
  and reference controller. The seeds map is empty for this fixed scene.
  The checksum detects accidental edits. It does not authenticate authors.
- `rerun` checks those settings, restores the saved start and advances physics
  with freshly computed actions. It defaults to the original controller.
  Like `rescore`, it exits 0 for pass, 1 for failure or 2 for inconclusive
  data or input errors. With `--json`, a scored result goes to stdout.
  Invalid input gives a diagnostic on stderr without a report. The generated
  pytest test requires an explicit pass.

## Check repeatability

Run `python benchmarks/repeatability.py`. For each controller the
[experiment](../benchmarks/repeatability.py) records a reference trajectory
and compares 20 fresh restorations to it. It also checks that both reference
starts are identical to the exported state. On the tested Mac, every
[rerun](measurements/macos-3.17.0-reruns.json) matched all 1,501 × 83 state
values byte for byte and produced the same report for its controller.
Other versions, platforms and stochastic models need independent validation.
