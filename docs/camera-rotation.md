# What happens when both camera images turn upside down?

We started both runs from the same state and asked SmolVLA to put the
soup can in the basket. With the usual camera inputs, it succeeded in
6.55 seconds. For the second run, we rotated the scene and wrist images
180° in software before sending them to the model. The can stayed on
the table for all 14 seconds.

[![Play the camera test. The two robot views stay upright. Small scene and wrist panels show the normal inputs on the left and the upside-down inputs on the right. Only the left robot places the green can.](measurements/smolvla-camera-pair.png)](measurements/smolvla-camera-pair.mp4)

The **small panels** show the scene and wrist views at each model
prediction. The **large panels** show what the robot did from a fixed
viewpoint. The brackets follow the green can. The clocks show simulated
time and stop when each run ends.

In the right-hand run, every one of the 280 control commands told the
gripper to close. A single grasp can span many commands. We check whether
the can actually moved by measuring its height at each physics step.

The video reconstructs the views using recorded actions, object poses
and camera positions recovered from replay. The opening turn illustrates
the change in image orientation before the first command. Both inputs
then stay rotated throughout the second run. The original camera pixels
are omitted.

## Inspect the difference

From the [installed checkout](../README.md#install-from-source)
run the following commands. Only the offline package is required.

```sh
pair=examples/libero/3.3.7/camera-pair
faultline-robotics inspect "$pair/canonical/reset-00/episode"
faultline-robotics inspect "$pair/extra_180/reset-00/episode"
faultline-robotics rescore "$pair/extra_180/reset-00/episode" --json
```

The last command returns 1. It reads the raw tables and ignores the
cached reports. The [two episodes](../examples/libero/3.3.7/camera-pair/)
show different placement outcomes with the same neighbor verdict.

| Measurement | Expected orientation | Extra 180° |
| --- | ---: | ---: |
| Native basket predicate | PASS | FAIL |
| Five-neighbor check | PASS | PASS |
| Controls | 131 | 280 |
| Physics samples including the baseline | 3,276 | 7,001 |
| First gripper command | −0.995, open | +0.945, close |
| Gripper joint span at 0.5 s | 78.49 mm | 8.42 mm |
| First close command, zero-based | 46 | 0 |
| Close commands | 76 | 280 |
| Maximum rise above the starting height | 220.31 mm | <0.001 mm |
| Final displacement from the starting position | 520.86 mm | <0.001 mm |

Joint span is the difference between the two observed gripper joint
positions. A close command alone cannot confirm contact. The target poses
establish whether the can moved. LIBERO determines basket success. The
episode stops at that point, so it does not test whether the object stays
in the basket after release.

## How we checked the result

The [protocol](../experiments/libero/camera-protocol.md) fixes the public
checkpoint, reset 0, seed 1000, instruction, state conversion, action
scaling and motion limits. The runner reset the policy queue and processors
before each episode. Both starts had 66 quiet physics steps. The six
settled poses matched exactly. Reversing the extra rotation recovered the
same initial RGB pixels from both cameras and the same eight robot values.
Each run then generated actions from its own observations.

At recording time we retained the two camera inputs and the robot state
at every prediction. A fresh copy of the checkpoint
[reproduced all 411 commands](../examples/libero/3.3.7/camera-pair/predictions.json)
from 42 observations in that environment.

The included data lets you reproduce the **behavioral scores** from the
recorded actions, success flags and object poses. The prediction summary
records the original input hashes and agreement counts. To verify pixels
and run inference, [capture a new pair locally](../experiments/libero/camera-protocol.md).
Those steps require the model and scene downloads.

## Environment and scope

The matched pair ran on macOS arm64 with CPU inference and a local Mesa
22.3.6 softpipe build. The MuJoCo 3.3.7 build used an OSMesa OpenGL loader
and a local offscreen context. The simulator used Python 3.13.9, robosuite
1.4.0 and hf-libero 0.1.6. We loaded the verified reset array as NumPy
and deferred the benchmark module's unused Torch import. A Python 3.11.15
worker used CPU PyTorch 2.15.0 and LeRobot 0.7.1 with a syntax backport.
The worker called the same checkpoint loader, camera transform, preprocessor,
action selector and postprocessor as the Linux runner.

The earlier [Linux pilot](smolvla.md) succeeded after 204 controls.
Its initial images differed from the Mac by an average absolute 1.71
levels per scene channel and 1.06 per wrist channel on a 0–255 scale.
The Torch and simulator environments also differed. Neither run isolates
why the timing changed. The [Docker commands](../experiments/libero/camera-protocol.md)
provide a Linux reproduction path. Exact trajectories may differ.

**This is one deliberately introduced preprocessing error on a development
start.** We chose the check after seeing a changed first action. It gives
a concrete integration regression to test. It provides no frequency
estimate, general model ranking, security finding or hardware result.
