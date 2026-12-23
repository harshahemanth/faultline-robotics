# Compare two policies

Pass the baseline first and the proposed candidate second. Faultline loads
the original samples and evaluates both policies against the same rules.
It never uses a cached verdict to decide whether a change passes.

## One command, four views

From the [installed checkout](../README.md#install-from-source),
run the following in Bash or zsh. Choose an unused output directory.

```sh
faultline-robotics compare examples/libero/3.3.7/A examples/libero/3.3.7/B \
  --min-pairs 2 --out runs/first-report \
  --clip docs/measurements/libero-reset-03-337.mp4
```

The two directories contain **two selected starts**, resets 3 and 20,
from a [20-start experiment](libero.md). Both policies place the soup.
A disturbs the bottle on both selected starts and B disturbs it on neither.
Expect `PASS` and two improved cases. Reverse the arguments to see two
regressions and exit 1. The clip covers reset 3, with A and B identified in
the video. Changing argument order does not edit the attached clip.

| File in `runs/first-report/` | Use |
| --- | --- |
| `index.html` | Open locally. Filter cases, select a row, inspect a plot, play the optional video or export the comparison. |
| `comparison.json` | Read the versioned `faultline.comparison/1` result in a program. |
| `summary.md` | Add a short, failure-first table to a review. It shows up to 20 rows. |
| `junit.xml` | Import gate failures and errors into a test dashboard. |

The standalone HTML includes its own scripts and styles. Its offline content
policy disables network connections. The optional MP4 must have a file type
box and be at most 25 MiB. Playback depends on local codec support. The clip
is supplied by the user and has no effect on the verdict. Review report
contents and media before sharing them.

## What counts as a match

A recording directory contains `manifest.json` or `libero.json` with its
raw tables. A suite contains immediate subdirectories named by case. Use
the same names on both sides. Every visible case directory counts, even
one that is empty or only appears on one side. Keep unrelated folders outside
the suite. One-to-one comparisons can have different directory names.

```text
runs/
  accepted/
    bin-014/manifest.json  states.parquet  context.json
    bin-015/manifest.json  states.parquet  context.json
  proposed/
    bin-014/manifest.json  states.parquet  context.json
    bin-015/manifest.json  states.parquet  context.json
```

The [integration guide](integrations.md) covers `context.json` and SDK calls.
Built-in tabletop runs carry a checked `start.json`. The LIBERO protocol
carries its own run metadata. Synthetic examples are for evaluator checks.
An ordinary v1 recording without execution context can still be inspected
and rescored on its own.

- A pair needs compatible formats, simulator runtimes, platform, task,
  thresholds, clock, initial state and, when present, seed. Faultline
  compares the sampled step-zero poses as well as the recorded identifiers.
  A shorter LIBERO run can be valid if the native task ended successfully.
- Across a suite, the policy on each side and runtime must stay consistent.
  Copied starts do not count as additional trials. A repeated start,
  unsupported combination or incomplete recording makes the gate inconclusive.
- The tool relies on the producer for accurate state, policy and seed
  identifiers. This is a compatibility check. It cannot authenticate the
  recorder, prove that a policy ran, or establish that a fix will transfer
  to hardware.

## How a release is gated

Task completion and motion are evaluated separately. For [Task](tasks.md)
and LIBERO recordings, each body has two checks, displacement and rotation.
If a policy fixes one violation but introduces another, the case is
`regressed` and lists both changes. Other rows are
`improved`, `still_failing`, `unchanged` or `inconclusive`.

| Option | Behavior |
| --- | --- |
| `--gate all` | Default. Block any matched candidate failure. |
| `--gate regressions` | Block any check that changes from PASS to FAIL. **A larger movement can pass if the same check already failed.** |
| `--min-pairs N` | Require at least N compatible cases. The default is 1. Missing or inconclusive cases always block a pass. |
| `--workers N` | Use 1 to 16 CPU workers to score up to 10,000 named pairs. The default is 1. |
| `--json` | Print the entire report instead of a Markdown summary. |

For example, suppose both policies complete the task and the movement
limit is 10 mm. Each row describes a separate pair of complete recordings.

| Baseline → candidate | Candidate motion | `all` (default) | `regressions` |
| --- | --- | --- | --- |
| Bottle moves 0 mm → 12 mm | FAIL | FAIL | FAIL |
| Bottle moves 12 mm → 40 mm | FAIL | FAIL | PASS |
| Milk moves 12 mm → butter moves 12 mm | FAIL | FAIL | FAIL |

The last row assumes both objects were monitored in both runs. The milk
improved, but the butter newly failed. A new rotation failure on an object
that already moved too far also blocks the gate. The JSON case lists these
transitions in `motion_changes`. When a motion check regresses,
`first_new_motion` identifies the first new violation, even if a known
failure happened earlier. Each side retains its own `first_observed` and
`checks` with limits, outcomes, peaks and first crossings.
The headline counts classify whole
cases, so one case with a fix and a regression counts once as regressed.

**Version note.** Version `0.1.0a1` combines all LIBERO motion into one
check and passes the last row under `--gate regressions`. Starting in
`0.1.0a2`, Faultline compares individual LIBERO rules. Classic `faultline.trace/1`
recordings still use one combined motion check on a single neighbor.
**Use `--gate all` for release decisions.**

Exit 0 means the chosen gate passed. Exit 1 means the candidate was
blocked by that gate. Exit 2 means insufficient evidence or an input error.
With `--json` a structured `INSUFFICIENT_DATA` result distinguishes an
inconclusive comparison from a command error. For an individual incomplete
episode, `inspect` may still show a confirmed violation. The comparison
keeps the quality issue and refuses to count it as a complete pair.

Select a protected body's displacement or rotation to graph the same rule
in both runs. Classic placements plot displacement relative to step zero.
When a complete LIBERO recording misses the task
without a movement violation, the graph shows positive target lift above
its initial height. The table also reports elapsed time and gripper-close
commands. A command does not prove the robot grasped the object.

Each graph uses the original physics clock.
It preserves extrema in time intervals and the first violation. The scorer
checks every physics step, including rotation in radians.
Reports for more than 1,000 pairs omit
curves to bound file size. Compare one pair for a detailed plot.

## Python and fresh runs

```python
from faultline_robotics import compare

report = compare("examples/libero/3.3.7/B", "examples/libero/3.3.7/A", min_pairs=2)
for case in report["cases"]:
    if case["regressions"]:
        print(case["case"], case["regressions"], case["candidate"]["first_observed"])
assert report["verdict"] == "FAIL"
```

Comparing existing traces answers what happened in those traces. To verify
a controller change, run it again with the same starts. Use the
[paired tabletop sweep](integrations.md#run-a-batch-of-fresh-tabletop-trials)
or the [learned-policy runners](../experiments/libero/README.md).
Choose evaluation cases, seeds and acceptance criteria before testing.
Counts here describe observed cases. They cannot establish future
reliability. The [frozen ACT analysis](libero.md) reports paired uncertainty
for that particular experiment.
