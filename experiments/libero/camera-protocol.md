# SmolVLA camera orientation diagnostic

Can applying LIBERO's image rotation twice change the outcome of the soup
transfer? This is an **exploratory check on development reset 0**. We chose
it after observing that an extra rotation changed the gripper command in
the first ten predictions with the saved inputs. The original pilot used
the correct mapping. This diagnostic deliberately introduces a processing
error. It does not establish how often this occurs in practice.

Run from the project root with Linux Docker containers.

```sh
bash experiments/libero/run.sh --camera-pair
```

1. Use the [pinned checkpoint, assets, timing and rules](README.md#fixed-protocol)
   for both episodes. Start each from reset 0 with seed 1000. Clear the
   policy queue and processor state. Use the same task instruction.
2. Run the canonical mapping first. In the second episode, rotate each
   canonical RGB array by another 180° before preprocessing. Preserve
   camera order, robot state conversion, instruction and action scaling.
   Let the policy observe the consequences of its own commands in both
   runs. The first ten commands come from one observation per condition.
3. End each episode on the first native success or at 280 commands. Rescore
   both recordings. Refuse a comparison on interrupted or incomplete data,
   a different checkpoint, seed, runtime, initial poses, robot state or
   initial camera pixels after reversing the additional rotation.
4. Report native placement and the five-neighbor check separately for both
   conditions, regardless of the direction of the difference. This is one
   pair with a known input change. Do not report a success rate, claim a
   general model weakness or combine these runs with a future evaluation.

The output includes `camera-pair.json` and directories `canonical/reset-00`
and `extra_180/reset-00`. Each contains the two initial policy inputs, an
`episode/` for offline scoring and `frames/` with the unperturbed scene and
wrist views side by side. Frame 000 shows the settled observation before
the first command. Frame N follows N controls. The last frame records the
terminal observation. The accompanying `states.jsonl` stores the eight
state values at that same control boundary.

## Verify the submitted inputs

A fresh local run includes lossless inputs in `decisions.parquet`.
The [example pair](../../docs/camera-rotation.md) includes the behavioral
evidence and prediction summary without RGB data. One row represents a policy prediction at
control 0, 10, 20 and so on, up to the final partial chunk. Each row stores
the zero-based integer control, eight float32 values in `robot_state` and
two fixed-size byte columns `camera1_rgb` and `camera2_rgb`. Each column
holds one 256 × 256 × 3 uint8 array in row-major RGB order. The images
already have the orientation submitted to the checkpoint.

The [archive writer](observations.py) selects the prediction boundaries
from the control frames. The [model check](verify_inputs.py) loads the pinned
checkpoint afresh, resets the policy and processors, sets the seed and
recomputes the executed commands. The checkpoint conditions on one
observation. While its queue has actions, calling `select_action` consumes
the queue without a new prediction.

To check the commands against your own captured inputs, use the directory
printed by `--camera-pair`. Replace the example directory with your run.
The launcher mounts that directory read-only in the inference container
and writes the verification results to a separate directory.

```sh
bash experiments/libero/run.sh --verify-inputs runs/libero/run-XXXXXXXX
```

The output `predictions.json` reports exact matches and the largest absolute
component difference on that runtime. This diagnostic measures numerical
agreement. It does not step the simulator or require bitwise agreement
across platforms. The Mac measurement used PyTorch 2.15.0 on four CPU
threads. The Linux image uses PyTorch 2.11.0+cpu. The single Linux pilot
ran before these two launcher options were added.
