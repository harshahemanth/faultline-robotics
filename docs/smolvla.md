# One transfer with SmolVLA

The public [SmolVLA LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d)
put the alphabet soup in the basket. All five nearby items stayed within
the motion limits. This was **one closed-loop simulation**, using reset 0
of LIBERO-Object task 0 and seed 1000. The instruction was “pick up the
alphabet soup and place it in the basket”.

Each observation included two 256 × 256 RGB views after LeRobot's 180°
rotation, the hand position, its axis-angle orientation and two gripper
joint positions. The model predicted ten actions at a time. The episode
ended partway through the 21st prediction.

The saved example includes the numerical recording. To see the camera
inputs, [run the pilot locally](../experiments/libero/README.md#run-the-separate-smolvla-pilot).

## Inspect the evidence

Install the [offline package](../README.md#install-from-source)
and run these commands from the repository root.

```sh
faultline-robotics inspect examples/libero/3.3.7/smolvla/reset-00
faultline-robotics rescore examples/libero/3.3.7/smolvla/reset-00 --json
```

The [recording](../examples/libero/3.3.7/smolvla/reset-00/) contains the
original manifest, action and pose tables and the Linux report.
Rescoring reads the tables directly. The placement check uses LIBERO's
recorded success signal. The motion check recomputes displacement and
rotation from poses at every integration.

| Measurement | Observed |
| --- | --- |
| Settling | 10 no-op controls, final 66 integrations quiet, 25 required |
| First native success | Control 204 of 280, counting from one |
| Time after settling | 10.2 simulated seconds |
| Physics evidence | 5,100 integrations at 500 Hz plus the settled baseline |
| Soup motion | 228.1 mm maximum rise, 502.7 mm from start at termination |
| Largest neighbor translation | Salad dressing at step 423, under 0.000004 mm |
| Largest neighbor rotation | Under 0.0000000004 rad |
| Motion limits | 10 mm and 0.2 rad relative to the settled pose |

The tiny neighbor readings are numerical variation. The five protected
objects were butter, cream cheese, milk, salad dressing and tomato sauce.
The basket was excluded. In 96 of the 204 outputs, the seventh value had
magnitude above one. The [Panda gripper](https://github.com/ARISE-Initiative/robosuite/blob/v1.4.0/robosuite/models/grippers/panda_gripper.py)
uses its sign to open or close. All six arm channels stayed within ±1.
The action table retains the model outputs as submitted.

## Compute and reproduction

The [Docker run](../experiments/libero/README.md#run-the-separate-smolvla-pilot)
used Linux arm64, CPU rendering, PyTorch 2.11.0+cpu, LeRobot 0.7.1,
hf-libero 0.1.6, robosuite 1.4.0 and MuJoCo 3.3.7. The launcher verified
three pinned snapshots before offline inference. The model loaded with
strict parameter matching. The [manifest](../examples/libero/3.3.7/smolvla/reset-00/libero.json)
records the model, assets, software versions and reset identities.

The episode took **74.68 seconds** from just before reset through the last
control. That excludes the image build, downloads, policy load and final
file writes. The Linux process peaked at **4,479 MiB (4.37 GiB)** through
that point, including initialization. Docker's VM and other processes use
additional memory.

On macOS arm64, a separate MuJoCo 3.3.7 build executed the 204 saved
actions from the same settled start. Every native success bit matched.
The largest positional difference across the six bodies and 5,101 samples
was below 3 × 10⁻¹⁵ m. This checks the recorded controls and physics.
It did not invoke the policy again.

A separate CPU check on the Mac used the same weights, the saved images,
robot state recovered from the settled simulation, and seed 1000. With
PyTorch 2.15.0 the largest absolute difference among the first 70 action
values was 3.58 × 10⁻⁷. Later inputs were not saved in this pilot.

## Interpretation

One successful episode validates that the camera, policy and scoring
pipeline ran together. It cannot estimate a success rate, establish
language understanding or predict behavior on hardware. The [paired ACT
results](libero.md) used different policies and simulator state. The
[orientation diagnostic](camera-rotation.md) tests a controlled change to
the image pipeline separately.
