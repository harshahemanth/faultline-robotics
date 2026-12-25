# Contributing

Start with the [source install](README.md#install-from-source) and the
[trace contract](docs/trace.md). Use Python 3.11 or newer in a dedicated
virtual environment. Optional simulations run on CPU.

## Development checks

From the repository root, install the development extras and run these
checks before submitting a change.

```sh
python -m pip install -e '.[dev,test,sim,mcp,server]'
ruff check src tests benchmarks experiments examples scripts
ruff format --check src tests benchmarks experiments examples scripts
python -m mypy
python -m pytest -q -rs --cov --cov-report=term-missing
```

CI runs mypy on Ubuntu with Python 3.11 and 3.13. Run it with the same
interpreter that installed the dependencies. Their type definitions can
use different Python syntax across versions. The Ubuntu Python 3.13 job
also runs Ruff and adds branch and subprocess coverage to the job summary.
Use `python -m pytest -q` for a faster local test run.

The distribution job installs the wheel and source archive outside the
checkout. It also runs the README and PyPI quickstart with a local copy
of the candidate wheel and its dependencies. Keep both pages and
[`quickstart_commands`](scripts/check_distribution.py) in sync.

The [robosuite checks](scripts/check_robosuite_install.py) use Python 3.11.
CI installs the wheel alongside robosuite 1.5.2 with pip and uv. It tries
both installation orders in fresh environments, runs `pip check` and reads
the demo recordings back from Parquet.

The [native checks](scripts/check_native.py) require both Reach routes
and the PickPlace regression on robosuite 1.4.0 and 1.5.2 with MuJoCo
3.3.7. The 1.5.2 job exercises both physics loops. A separate job runs
Meta-World Reach with and without termination on success. Missing cases,
skips, errors and failures all fail these jobs.

The unpinned MuJoCo job is a compatibility diagnostic. It first creates
and steps Panda without importing Faultline. If robosuite 1.5.2 hits the
known MuJoCo 3.17.0 hinge lookup error in both modes, the job warns and
records the coverage gap in its summary. A green diagnostic alone does
not establish recorder support. All other errors fail the job.

Mypy checks the package, including functions that still lack annotations.
Add parameter and return types to functions in `trace.py`, `scoring.py`
and `compare.py`. Keep commits focused and explain any change to a verdict
or recording format in the commit message.

## Check a distribution

In a clean checkout with a dedicated Python environment, run
`bash scripts/build_distribution.sh`. It installs the build tools,
creates a source archive and wheel in `dist/`, and checks the
[package description](PYPI.md) with Twine. Each artifact gets its own
fresh environment for the offline CLI demo and Python example.
This check never publishes a package.

## Release a version

**Pushing a version tag on the upstream repository requests a public
PyPI upload and a GitHub release.** Ordinary pushes to `main` run CI only.
For a build check, run **Publish to PyPI** on `main` with **both inputs
blank**. The check builds and tests both distributions and skips publication.

1. Set the version in `pyproject.toml`, update the installation commands and
   add a matching `## 0.1.0a2 · Title` section to [the changelog](CHANGELOG.md).
   Merge those changes into `main`. Review the exact commit and its CI run.
2. Create a single lightweight or annotated tag on that commit. Its name
   must be `v` followed by the exact package version. Alpha, beta and
   release candidate tags such as `v0.1.0a2`, `v0.1.0b1` and `v0.1.0rc1`
   create GitHub prereleases. A tag like `v0.1.0` creates a stable release.
   Development builds are ineligible.
3. When ready to publish, push **only that tag**. The [tag workflow](.github/workflows/release-tag.yml)
   requests the [publisher](.github/workflows/publish.yml) on `main`. Follow
   **Publish to PyPI** to see the actual result. The request job only
   confirms dispatch.

The publisher waits up to 25 minutes for successful push CI on the same
commit. It verifies that the tag points to the current tip of `main`,
checks both installs and rechecks the refs and CI before the PyPI upload.
Keep the GitHub `pypi` environment restricted to `main` and the existing
PyPI trusted publisher bound to `publish.yml`. Limit upstream version tag
creation to maintainers who may publish packages.

If the build stops before upload, resolve the problem and verify the
commit is still current. To retry the same tagged version from **Publish
to PyPI**, enter the full main commit SHA **and** the existing tag.
If PyPI succeeded and only the GitHub release failed, rerun just the
failed job. Check PyPI first if upload status is unclear. Never move a
published tag or reuse a published version for changed files.

## Tests and bug reports

For a scoring change, include a passing control, a known failure and an
incomplete recording. Check the first offending step as well as the
verdict. Preserve old recording formats or document an explicit migration.
Keep integrations optional so the offline scorer still imports without
the simulator or model runtime.

For a bug report, share `faultline-robotics --version`, platform, simulator version,
a minimal reproduction, expected behavior and observed result. Prefer
synthetic examples. Keep raw runs in the ignored `runs/` folder and
review the [privacy guidance](SECURITY.md) before attaching data.
