# Released a6 recordings

These eight MuJoCo recordings were written by the public
[faultline-robotics 0.1.0a6 wheel](https://pypi.org/project/faultline-robotics/0.1.0a6/#files)
from [release commit b9b17a5](https://github.com/harshahemanth/faultline-robotics/commit/b9b17a5bd5dd22ced63a7181cfef220abc88cae1).
Its SHA-256 is `15ad2786662f632102a5cec5954e8d4fef0f7ca62bf3a381b7da74e726e9a1ae`.

We ran the bundled examples in an isolated process on macOS arm64 with
Python 3.13.9, NumPy 2.3.5, PyArrow 21.0.0, MuJoCo 3.17.0 and Gymnasium
1.4.0. We copied the directories below into `baseline` and `candidate`
without editing their contents. The v1, v2 and v4 files also matched the
original a6 release checks byte for byte.

| Schema | a6 example | Baseline | Candidate | Expected regression |
| --- | --- | --- | --- | --- |
| v1 | `mujoco_pair.run` | detour | straight | Parcel moves too far at step 301 |
| v2 | `mujoco_drawer.run_demo` | center | left | Motion limit exceeded at step 417 |
| v3 | `gymnasium_buttons.run` | baseline | candidate | Cancel crosses its limit at step 3, before termination at 10 |
| v4 | `mujoco_follow_up.run` | baseline | candidate | Both complete, then the candidate loses placement at step 175 during a one-second follow-up |

[Expected results](expected.json) contain the a6 scores and comparison
counts, transitions, regressed checks and follow-up observations.
[File checksums](SHA256SUMS) pin every original input. Preserve these
fixtures when modifying the current writer.

## Run the checks

From the repository root, `python -m pytest tests/test_trace_versions.py`
reads the fixtures offline. To also run the a6 reader, point
`FAULTLINE_A6_WHEEL` at the original wheel. CI downloads it without
installing it. The tests verify its digest before loading it in a separate
Python process. They check that a6 reads newly written v1 through v4 files,
agrees on the original pairs' full comparisons and rejects v5.

```sh
python -m pip download --no-deps --only-binary=:all: --dest runs/a6 faultline-robotics==0.1.0a6
export FAULTLINE_A6_WHEEL="$PWD/runs/a6/faultline_robotics-0.1.0a6-py3-none-any.whl"
python -m pytest -q tests/test_trace_versions.py
```
