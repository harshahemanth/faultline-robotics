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
