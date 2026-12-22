# Example credits and data sources

Faultline source code uses the [Apache License 2.0](LICENSE). The
simulation software, models and scene assets used to generate recordings
have their own terms.

## What comes with the examples

- The [recordings](examples/libero/README.md) contain numerical actions,
  object poses, observed success signals, robot state and run metadata.
  The reported experiments use the LIBERO-Object soup transfer task.
- The two [ACT checkpoints](experiments/libero/checkpoints/) were trained
  for this experiment on scripted demonstrations generated with the
  [training code](experiments/libero/state.py). See the
  [protocol](experiments/libero/protocol.md) for the two configurations.
- The videos illustrate those measurements with independently drawn
  shapes. The ACT scenes use recorded object poses and interpolated
  gripper readings. The [camera comparison](docs/camera-rotation.md)
  uses recorded object poses and reconstructs the arm and camera views
  by replaying the saved actions. The graphics supply no inputs to the
  model or the scorer.

The examples exclude upstream meshes, textures, simulator camera pixels,
demonstration datasets, cached model downloads and pretrained SmolVLA
weights. No model or scene downloads are needed for offline rescoring.

## Where the measurements come from

[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) is the benchmark
from *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning*
by Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu and
Peter Stone. Its [license table](https://github.com/Lifelong-Robot-Learning/LIBERO#license)
lists MIT for the code and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
for the datasets. The experiments run new trials with a five-object
motion check in addition to the native basket predicate.

| Component | Use |
| --- | --- |
| [MuJoCo](https://github.com/google-deepmind/mujoco) and [robosuite](https://github.com/ARISE-Initiative/robosuite) | Physics, tasks and robot control |
| [Hugging Face LIBERO](https://github.com/huggingface/LIBERO) and [LeRobot](https://github.com/huggingface/lerobot) | Task integration, ACT implementation and visual-policy inference |
| [SmolVLA for LIBERO](https://huggingface.co/lerobot/smolvla_libero) and [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) | Camera experiment, architecture and tokenizer |

## When generating new scenes

The optional [experiment launcher](experiments/libero/README.md) uses
[pinned downloads](experiments/libero/artifacts.py), including the
[LIBERO scene assets](https://huggingface.co/datasets/lerobot/libero-assets).
Check the relevant terms before using the assets or distributing your
own renders. The LIBERO loader places the can and bottle in its
[HOPE object collection](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/objects/hope_objects.py).
[NVIDIA's HOPE dataset](https://github.com/swtyree/hope-dataset#license)
lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
[Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Faultline grants no rights to the separate asset downloads.
