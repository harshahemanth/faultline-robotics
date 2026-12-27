# Gate a change in CI

A useful check compares **new candidate recordings** with accepted runs
from the same starts. Running the repository's sample data checks the
installation. It cannot detect a change in your own controller.

## Portable command

Record both policies with your normal simulator job. Write each start to
a named directory under both roots with [matching context](integrations.md).
Choose a minimum case count based on your evaluation protocol.

```sh
faultline-robotics compare runs/accepted runs/candidate \
  --min-pairs 20 --gate all --workers 4 --out runs/review
```

**Keep `--gate all` (the default) for release checks.** It blocks any
candidate failure. Missing or incompatible evidence blocks either gate.

> **Warning about `--gate regressions`** · This option only blocks newly
> failing checks. A bottle that already crossed its limit can move farther
> and still give exit 0. Starting in `0.1.0a2`, Task and LIBERO compare
> displacement and rotation for each body. Version `0.1.0a1` combines all
> LIBERO motion, so a newly affected object can slip through in that version.
> See the [worked examples](comparisons.md#how-a-release-is-gated).

Save `runs/review/`
even if the step exits nonzero. Your CI can read `junit.xml` without
a Faultline-specific plugin. For a single saved run, use
[`faultline-robotics rescore`](trace.md#verdict-policy) to return a status code.
`faultline-robotics inspect` displays the evidence and can exit successfully even
when the recorded behavior failed.

## GitHub Action

The [composite action](../action.yml) requires Bash and Python 3.11 or
newer. It creates an isolated environment by default, installs the action
checkout, compares the selected paths, writes the GitHub step summary and
uploads an artifact before applying the gate. A command error before a
report exists ends the action immediately. Hosted runners need package
index access or a configured wheel cache.

In this repository the [workflow](../.github/workflows/ci.yml) exercises
the following step. To try it, run a workflow from your own checkout with
`actions/checkout`, `actions/setup-python` and this step.

```yaml
- name: Compare two recorded policy runs
  uses: ./
  id: gate
  with:
    baseline: examples/libero/3.3.7/A
    candidate: examples/libero/3.3.7/B
    gate: all
    min-pairs: "2"
    clip: docs/measurements/libero-reset-03-337.mp4
    artifact-name: paired-evidence
```

The Action uses the same gates as the CLI. Keep `gate: all` to block every
candidate failure. The warning above also applies to `gate: regressions`.

For [custom checks](rules.md), use an Action revision and reader from
`0.1.0a7` or later. Both recordings must declare the same rules. The
Action scores the saved v5 readings without running your callbacks.
For checks that read MuJoCo contacts, forces or sensors, record both
sides with [0.1.0a8 or later](rules.md#measure-contact-force). Updating
the Action alone cannot correct an old recording.

Version `0.1.0a6` introduced two optional inputs that match the CLI.

| Input | Default | Use |
| --- | --- | --- |
| `mode` | `policy` | Select `simulator` only for [one policy on different engine versions](comparisons.md#compare-simulator-versions). |
| `follow-up-seconds` | empty | Set `"1"` to require [one second of recorded follow-up checks](follow-up.md) on every successful Task. |

Both options work together. A follow-up needs new observations from the
live run. CI reads those observations offline. A duration mismatch, missing
evidence or different command procedure makes the comparison inconclusive.

For [Task recordings with protected poses](tasks.md#allow-spin-and-catch-tilt), the
Action accepts an optional `upright` input starting with 0.1.0a4.
It replaces the named bodies' full rotation checks with tilt limits
from local +Z to world +Z. Give one body and limit in radians per line.
Both recordings must contain each body. Omit this input for LIBERO.

```yaml
with:
  baseline: runs/bottle/spin
  candidate: runs/bottle/tip
  upright: "bottle 0.2"
```

For a separate project with access to the action, replace `./` with
`<owner>/<repository>@<reviewed-full-commit-sha>` using the owner and
repository from your copy of Faultline. Supply your own
workspace-relative paths, adjust the minimum and omit the clip if you
have none. Use unique artifact names for multiple invocations. Set
`install: "false"` only when the Python executable on PATH can already
import the installed Faultline package in isolated mode.

The outputs are `verdict`, `counts` (JSON), and `artifact-url`. The bundle
contains HTML, JSON, Markdown and JUnit XML. A supplied video is embedded
in the HTML. Download and extract the artifact before opening the HTML.
GitHub artifact access and retention apply. This workflow requests 14
days of retention. Avoid uploading sensitive recordings, environment
identifiers or clips to a public repository.

## Optional pull request comment

The example workflow leaves comments disabled by default. A repository
maintainer can set the Actions variable `FAULTLINE_PR_COMMENTS` to
`true` to opt in. The separate job accepts only same-repository pull
requests and skips Dependabot. It needs permission to write pull request
comments. No checkout, external scripts from the pull request, or artifact
downloads run in this job.

The [preview](../README.md#compare-the-two-policies) shows a regression
from B to A. The sample workflow above uses the reverse comparison.
The comment shows how many runs finished the task and stayed within
limits. It includes an example violation when available, links to the
artifact and updates the prior bot comment. A failed job blocks merging
only when your repository requires the check.
Fork pull requests still get a job summary and artifact when checks run.
Keep the scoring job read-only. See GitHub's [action security guide](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions)
and [artifact documentation](https://github.com/actions/upload-artifact).

### Sample report

This is the Markdown summary for the [two selected LIBERO starts](libero.md#reading-the-report)
with B as the baseline and A as the candidate. The preview links here
instead of a temporary GitHub artifact. To explore the plots, run the
[comparison](../README.md#compare-the-two-policies) and open `runs/report/index.html`.

#### Faultline · FAIL

2 of 2 matched · 2 regressed · 0 improved · 0 still failing · 0 inconclusive

Gate `all` · 2 candidate failures across matched cases

| Matched cases | Baseline | Candidate |
| --- | ---: | ---: |
| Completed task | 2 | 2 |
| Within limits | 2 | 0 |

| Case | Change | Evidence |
| --- | --- | --- |
| reset-03 | regressed | Candidate salad_dressing_1 at 6.2640 s (step 3132), 10.130 mm &gt; 10.000 mm · New failure on salad_dressing_1 displacement, salad_dressing_1 rotation |
| reset-20 | regressed | Candidate salad_dressing_1 at 6.4720 s (step 3236), 10.076 mm &gt; 10.000 mm · New failure on salad_dressing_1 displacement, salad_dressing_1 rotation |
