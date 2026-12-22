# What the task score missed

Two learned policies placed the alphabet soup in the basket on all 20
matched LIBERO-Object starts. On reset 3, **policy A tipped the salad
dressing over**. Faultline detected movement beyond 10 mm at physics step
3,132, or 6.264 s after settling. The bottle eventually moved 112.287 mm.
Policy B cleared the same bottle.

[![Recorded object motion for the two ACT models on reset 3. Policy A tips the bottle and B clears it.](measurements/libero-reset-03-337.png)](measurements/libero-reset-03-337.mp4)

The schematic slows down the transfer. The can and bottle follow their
recorded 500 Hz poses. A simplified gripper interpolates the 20 Hz hand
observations. Only the relevant objects are shown. These ACT models use
simulator state. The illustration is independent of the score.

## Inspect the evidence without a simulator

Install the offline package with `python -m pip install -e .` from the
repository root. Try the failure, the other checkpoint and a transient case.

```sh
faultline-robotics inspect examples/libero/3.3.7/A/reset-03
faultline-robotics inspect examples/libero/3.3.7/B/reset-03
faultline-robotics inspect examples/libero/3.3.7/A/reset-20
```

On reset 20 the failure is easy to miss. A moved the bottle 13.505 mm.
By the end only 3.398 mm of displacement remained. Rotation was also back
inside the 0.2 rad limit. Checking only the terminal state loses the event.
The 20 Hz observations catch these particular excursions. The separate
[between-observation test](../tests/test_libero_monitor.py) covers motion
that returns to baseline within one control interval.

```sh
faultline-robotics rescore examples/libero/3.3.7/A/reset-20 --json
```

This command intentionally returns 1. The [eight recordings](../examples/libero/)
include poses, observations, actual actions and task outcomes. Each native
success bit is an observation from LIBERO. Offline inspection cannot
recompute it without the full scene. LIBERO's basket predicate alone
does not establish a stable release.

## Matched comparison

The [experiment protocol](../experiments/libero/protocol.md) specifies
the two model hashes, the evaluation cases and the scoring rules.
The first run used MuJoCo 3.17.0
with two local robosuite compatibility edits. We then repeated the same
comparison on 3.3.7 with unmodified robosuite 1.4.0, within the version
range required by [HF LIBERO](https://github.com/huggingface/LIBERO/blob/4b89352/pyproject.toml).
The two builds used the same saved starts. Keep the results separate.

| MuJoCo | Policy | In basket | Neighbor violation | Passed both | Incomplete |
| --- | --- | ---: | ---: | ---: | ---: |
| [3.3.7](measurements/libero-act-3.3.7.json) | A | 20/20 | 2 | 18/20 | 0 |
| 3.3.7 | B | 20/20 | 0 | 20/20 | 0 |
| [3.17.0](measurements/libero-act-pairs.json) | A | 20/20 | 1 | 19/20 | 0 |
| 3.17.0 | B | 20/20 | 0 | 20/20 | 0 |

On 3.3.7 two pairs changed in B's favor and none in A's. The observed
difference was +10 percentage points. The conservative paired 95% interval
was −18.8 to +34.9 points, with exact two-sided sign-test p = 0.50.
On 3.17.0 the corresponding figures were one pair, +5 points,
−19.6 to +27.9 points and p = 1.00. These intervals assume independent
sampled pairs. The 20 starts are fixed, similar cases in a single task.
**The evidence supports a reproducible failure case. It is too limited
to rank policies generally.**

### Reading the report

This report uses B as the baseline and A as the candidate to show the two
regressions across all 20 starts on MuJoCo 3.3.7. The selected case is
reset 20, where the bottle crossed the limit and then settled back.
The [README comparison](../README.md#compare-the-two-policies) tests the opposite
change on those two starts, so both cases appear as improvements.

![Faultline report for 20 matched starts. In the selected case the bottle moves 13.5 mm and returns to 3.4 mm from its starting position.](measurements/comparison-report.png)

## What was learned

Each [LeRobot ACT](https://github.com/huggingface/lerobot/tree/v0.7.1/src/lerobot/policies/act)
model learned from 16 successful scripted demonstrations on indices 21–36.
The only teacher setting varied was the carry waypoint height, 19 cm for A
and 21 cm for B. Each model has 146,695 parameters, with no image encoder
or variational objective. Inputs include the hand pose, gripper opening,
normalized control index, target position and relative vectors to the
target and basket. No protected-object pose is an input. Predictions cover
eight actions. The first four are executed before the next policy query.

The [training code](../experiments/libero/act.py) uses seed 2026 and 1,500
minibatch updates. Retraining reproduced both weight files on the local
machine. At evaluation the [frozen models](../experiments/libero/checkpoints/)
controlled the arm in closed loop, without the teacher. Starts 0 and 37–39
were used for development. Evaluation used 1–20 with seed 1000 + index.
Starts 40–49 were held back. Recomputing actions from the 3.17.0 inputs
matched all 4,030 A actions and 3,965 B actions exactly.

The control loop, monitor, evidence files and offline scoring ran on a Mac
with Apple silicon. Physics used Python 3.13.9. The separate CPU learner
used Python 3.11.15 and PyTorch 2.15.0. A local copy of LeRobot 0.7.1 had
Python 3.12 type syntax adapted for the available interpreter. ACT itself
was unchanged. For 3.17.0, the robosuite edits converted joint type IDs to
Python integers and adapted the mass-matrix call. The 3.3.7 native library
and Python bindings were built from the [release source](https://github.com/google-deepmind/mujoco/tree/3.3.7).
The [Linux commands](../experiments/libero/README.md) are a separate
reproduction path. These results cover learned state control in simulation.
The [separate SmolVLA pilot](smolvla.md) used cameras and an instruction.
Neither experiment used physical hardware.

## Why the simulator version matters

On reset 3, A crossed the limit at the same step in both builds. On
3.17.0 the bottle rocked back, peaking
at 14.307 mm and finishing 4.344 mm from its start. On 3.3.7 it fell over.
On reset 20, A passed on 3.17.0 and failed on 3.3.7.

[Repeated closed-loop trials on 3.3.7](measurements/libero-act-3.3.7-reruns.json)
matched the corresponding saved files byte for byte in all 20 repeats for
each policy on each affected start. [On 3.17.0](measurements/libero-act-reruns.json)
we verified 20 repeats per policy on reset 3. These repeats measure local
determinism. They add no independent samples to the comparison.

We also ran an [open-loop diagnostic](../experiments/libero/diagnose.py).
For each build we executed the first 160 saved actions from each recording.
The same-build integrations reproduced all six tracked poses exactly. Here
is the [peak bottle displacement](measurements/libero-action-replay.json)
for A in the first eight seconds.

| Reset | Actions recorded on | Executed on 3.17.0 | Executed on 3.3.7 |
| ---: | --- | ---: | ---: |
| 3 | 3.17.0 | 14.307 mm | 3.993 mm |
| 3 | 3.3.7 | 4.307 mm | 112.287 mm |
| 20 | 3.17.0 | 2.180 mm | 1.890 mm |
| 20 | 3.3.7 | 11.482 mm | 13.505 mm |

On reset 3, swapping actions between builds would make the displacement
check appear clean in both directions. The recorded actions encode feedback
from their original build. Testing a proposed fix requires new predictions
from that policy on a fixed simulator build. This diagnostic leaves the
precise source of the numerical differences unresolved.
