# Saved LIBERO recordings

Follow the [base install](../../README.md#install-from-source)
and run these commands from the repository root. Pass the directory
containing `libero.json`. These examples support `inspect` and `rescore`.
Use [`compare`](../../docs/comparisons.md) on the paired ACT cases
or the two camera conditions from one build.
Use the [experiment runners](../../experiments/libero/README.md) to
generate new rollouts.

## SmolVLA

```sh
faultline-robotics inspect examples/libero/3.3.7/smolvla/reset-00
faultline-robotics inspect examples/libero/3.3.7/camera-pair/extra_180/reset-00/episode
```

The [camera pilot](../../docs/smolvla.md) used Linux arm64.
The separate [camera comparison](../../docs/camera-rotation.md) ran on
macOS arm64. Each side includes an `episode/` with poses, actions and
a manifest, plus numerical gripper and hand states in `frames/states.jsonl`.
The CLI recomputes the verdict from the tables, independent of the saved report.

The recordings contain no camera pixels. `predictions.json` summarizes the
original input check. [Run a new camera pair](../../experiments/libero/camera-protocol.md)
to collect and verify the RGB inputs in your own environment.
The [comparison video](../../docs/measurements/smolvla-camera-pair.mp4)
shows the recorded motion alongside reconstructed scene and wrist views.

## ACT

Choose a MuJoCo version, a frozen policy (`A` or `B`), and a saved start.
We kept both sides of each affected pair on both builds. These are selected
examples. Use the [full comparison](../../docs/libero.md) for the denominator.

```sh
faultline-robotics inspect examples/libero/3.3.7/A/reset-20
faultline-robotics rescore examples/libero/3.17.0/B/reset-03 --json
```

Each directory contains `libero.json`, `actions.parquet` and `poses.parquet`
for [offline rescoring](../../docs/trace.md). The supplemental `inputs.npy`
is a float64 array with one row per control. Its columns are the end-effector
position (3), observed quaternion in robosuite xyzw order (4), gripper joint
positions (2), control index divided by 280 (1), target position (3), target
minus hand (3) and basket minus hand (3). Load it with `allow_pickle=False`.
The physics table stores object orientations in MuJoCo wxyz order.

[Model files](../../experiments/libero/checkpoints/) include each policy's
normalization statistics. [Simulator setup](../../experiments/libero/README.md)
and [measurement conditions](../../docs/libero.md) are separate from the
offline package. The recordings originate from LIBERO simulations using [robosuite](https://github.com/ARISE-Initiative/robosuite/tree/v1.4.0).
