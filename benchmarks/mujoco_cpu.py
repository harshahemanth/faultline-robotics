"""Run with python benchmarks/mujoco_cpu.py after installing Faultline with [sim]."""

import argparse
import json
import platform
import resource
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco as mj

from faultline_robotics import Outcome, load, save, score
from faultline_robotics.sim import TABLETOP, simulate


def trial(directory, integrations):
    # This baseline measures only the native integrator for resting boxes.
    model = mj.MjModel.from_xml_string(TABLETOP)
    data = mj.MjData(model)
    start = perf_counter()
    mj.mj_step(model, data, nstep=integrations)
    physics = perf_counter() - start
    if data.warning.number.any():
        raise RuntimeError("Simulator warning during stationary benchmark")

    start = perf_counter()
    trace = simulate("bump", integrations=integrations)
    recorded = perf_counter()
    save(trace, directory)
    reloaded = load(directory)
    loaded = perf_counter()
    report = score(reloaded)
    finished = perf_counter()

    if (
        report.issues
        or report.completion != Outcome.PASS
        or report.constraint != Outcome.FAIL
        or report != score(trace)
        or not trace.samples.equals(reloaded.samples)
    ):
        raise RuntimeError(f"Unexpected transfer result: {report}")

    times = {
        "stationary_physics": physics,
        "setup_settle_transfer_capture": recorded - start,
        "save_load": loaded - recorded,
        "score": finished - loaded,
        "transfer_through_score": finished - start,
    }
    return times, trace, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--integrations", type=int, default=10_000, help="Use 1500 for the 3 s demo"
    )
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.integrations < 1500 or args.repeats < 1:
        parser.error("Use at least 1500 integrations and a positive repeat count")
    with TemporaryDirectory() as root:
        trial(Path(root) / "warmup", args.integrations)
        runs = []
        for i in range(args.repeats):
            directory = Path(root) / str(i)
            times, trace, report = trial(directory, args.integrations)
            runs.append(times)
        seconds = {key: median(run[key] for run in runs) for key in times}
        size = sum(p.stat().st_size for p in directory.iterdir())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "mujoco": mj.__version__,
        "repeats": args.repeats,
        "integrations": args.integrations,
        "simulated_seconds": args.integrations * trace.scenario.dt,
        "first_violation_step": report.first_observed.step,
        "median_ms": {k: round(1000 * v, 3) for k, v in seconds.items()},
        "stationary_physics_steps_per_second": round(
            args.integrations / seconds["stationary_physics"]
        ),
        "transfer_through_score_steps_per_second": round(
            args.integrations / seconds["transfer_through_score"]
        ),
        "process_peak_rss_mib": round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
        "bundle_bytes": size,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
