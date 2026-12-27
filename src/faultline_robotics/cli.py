"""Command-line entry point for generating and rescoring trace bundles."""

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import pyarrow as pa

from . import libero, reporting, sweep
from .controllers import CONTROLLERS
from .demo import CASES, example, paired_demo
from .follow_up import FILENAME, gated_verdict, inspect_follow_up, requested_follow_up
from .measurements import is_measurement_version
from .scoring import Outcome, Report, RuleCheck, RuleViolation, TaskReport, score
from .trace import Task, load, save


def _millimeters(meters: float) -> str:
    if 0 < meters < 1e-6:
        return "<0.001 mm"
    return f"{meters * 1000:.6g} mm"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="faultline-robotics",
        description="Check task completion, object motion, forces and joint limits in simulation.",
        epilog="Try faultline-robotics demo to generate a comparison and an offline HTML report.",
    )
    try:
        release = version("faultline-robotics")
    except PackageNotFoundError:
        release = "source checkout"
    parser.add_argument("--version", action="version", version=f"faultline-robotics {release}")
    commands = parser.add_subparsers(dest="command", required=True)
    examples = {
        "route": "mujoco_pair.py",
        "drawer": "mujoco_drawer.py",
        "robosuite": "robosuite_reach.py",
        "pickplace": "robosuite_pickplace.py",
        "gymnasium": "gymnasium_buttons.py",
        "fetch": "fetch_push.py",
        "follow-up": "mujoco_follow_up.py",
        "rules": "custom_rules.py",
    }
    init = commands.add_parser(
        "init",
        help="copy an editable MuJoCo comparison into the current directory",
        description="Copy an editable MuJoCo example without overwriting an existing file. "
        "Choose route for placement or drawer for multiple protected objects. "
        "In robosuite 1.4.0 or 1.5.2, choose robosuite for a Panda reach or pickplace to "
        "move a can while protecting three other objects. Choose gymnasium "
        "to record a MuJoCo task with ten physics steps per action and early success. "
        "Choose fetch to compare gripper forces in FetchPush-v4. "
        "Choose rules to test a button interlock and speed. "
        "Choose follow-up to check whether a slider stays in its goal after the motor stops.",
    )
    init.add_argument("--example", choices=tuple(examples), default="route")
    init.add_argument(
        "path",
        type=Path,
        nargs="?",
        help="new Python file (defaults to the selected example's filename)",
    )
    reporting.add_compare(commands)
    sweep.add_sweep(commands)
    web = commands.add_parser("serve", help="run the comparison dashboard and queue")
    web.add_argument("--root", type=Path, required=True, help="trusted recording directory")
    web.add_argument(
        "--db", type=Path, help="workspace history (defaults to runs/faultline-<id>.sqlite3)"
    )
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--workers", type=int, default=2, help="parallel case comparisons per job")
    web.add_argument(
        "--allow-sim",
        action="store_true",
        help="allow built-in MuJoCo sweeps and writes under root/generated",
    )
    agent = commands.add_parser("mcp", help="serve a local recording workspace over MCP stdio")
    agent.add_argument("--root", type=Path, required=True, help="trusted recording directory")
    agent.add_argument(
        "--allow-sim",
        action="store_true",
        help="enable built-in MuJoCo runs and new test directories",
    )
    recording = "recording directory containing manifest.json or libero.json"
    output = "new output directory (must not already exist)"
    statuses = (
        "Exit 0 for PASS, 1 for FAIL or 2 for insufficient data or an error. "
        "With --json, a scored episode produces a report. Errors go to stderr."
    )
    demo = commands.add_parser(
        "demo",
        help="see a regression and its fix, or simulate a drawer with the sim extra",
        description="Run with no arguments to write a synthetic regression and its fix "
        "to faultline-demo/index.html. The demo exits 0 when the example works. "
        "Use compare to gate real changes. Use 'demo pair OUTPUT' to choose a new directory "
        "or 'demo transient OUTPUT' to save a single recording. "
        "Use 'demo drawer' to compare three MuJoCo pulls with two protected objects.",
    )
    demo.add_argument("case", choices=("pair", "drawer", *CASES), nargs="?", default="pair")
    demo.add_argument("path", type=Path, metavar="OUTPUT", nargs="?", help=output)
    sim = commands.add_parser(
        "simulate",
        help="record a scripted MuJoCo transfer on CPU",
        description="Run a tabletop controller and save a recording for export-test.",
    )
    sim.add_argument("case", choices=CONTROLLERS)
    sim.add_argument("path", type=Path, metavar="OUTPUT", help=output)
    export = commands.add_parser(
        "export-test",
        help="turn a scripted tabletop recording into a pytest test",
        description="Verify the original tabletop run and export its start and assertions.",
    )
    export.add_argument(
        "recording",
        type=Path,
        metavar="RECORDING",
        help="directory from simulate with start.json",
    )
    export.add_argument("path", type=Path, metavar="OUTPUT", help=output)
    rerun = commands.add_parser(
        "rerun",
        help="evaluate a tabletop controller from a saved start",
        description="Restore the tabletop state, compute fresh actions and save a new trace.",
        epilog=statuses,
    )
    rerun.add_argument(
        "test", type=Path, metavar="TEST", help="directory from export-test with start.json"
    )
    rerun.add_argument("path", type=Path, metavar="OUTPUT", help=output)
    rerun.add_argument(
        "--controller", choices=CONTROLLERS, help="defaults to the original controller"
    )
    view = commands.add_parser(
        "inspect",
        help="view a recorded episode offline",
        description="Print a report. A readable episode exits 0 even when its verdict is FAIL.",
        epilog="Use rescore to make a failing verdict fail a CI job.",
    )
    view.add_argument("path", type=Path, metavar="RECORDING", help=recording)
    grade = commands.add_parser(
        "rescore",
        help="score an existing recording and set CI exit status",
        description="Recompute a verdict from saved samples and rules without running a policy.",
        epilog=statuses,
    )
    grade.add_argument("path", type=Path, metavar="RECORDING", help=recording)
    for command in (view, grade):
        reporting.add_upright(command)
        reporting.add_follow_up(command)
    for command in (view, grade, rerun):
        command.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            filename = examples[args.example]
            args.path = args.path or Path(filename)
            template = (files("faultline_robotics") / filename).read_bytes()
            try:
                with args.path.open("xb") as output_file:
                    output_file.write(template)
            except FileExistsError:
                print(f"{args.path} already exists. Choose a new file.", file=sys.stderr)
                return 2
            except OSError as error:
                print(f"Cannot write {args.path} ({error.strerror})", file=sys.stderr)
                return 2
            print(f"Wrote {args.path}.")
            if args.example == "follow-up":
                print("Expect exit 1 when the faster slider coasts out of its goal.")
            if args.example in ("robosuite", "pickplace"):
                print("Use robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7.")
                if args.example == "robosuite":
                    print("Expect exit 1 when the low route moves the cube past its limit.")
                else:
                    print("Expect a motion failure on the low transfer and a passing fix.")
            elif args.example == "gymnasium":
                print(
                    "Use Gymnasium with MuJoCo. Expect exit 1 when the shortcut presses Cancel."
                )
            elif args.example == "fetch":
                print(
                    "Use the fetch extra. Expect both pushes to finish and one to exceed 800 N."
                )
            elif args.example == "rules":
                print(
                    "Use Gymnasium with MuJoCo. The example checks a regression and a fresh fix."
                )
            elif find_spec("mujoco") is None:
                constraint = f"=={release}" if release != "source checkout" else ""
                print(
                    f"Install MuJoCo with python -m pip install 'faultline-robotics[sim]{constraint}'"
                )
            print(f"Run python {shlex.quote(str(args.path))} runs/{args.example}")
            return 0
        if args.command == "compare":
            return reporting.run_compare(args)
        if args.command == "sweep":
            return sweep.command(args)
        if args.command == "serve":
            from .server import serve

            serve(args)
            return 0
        if args.command == "mcp":
            from .mcp_server import create_server

            create_server(args.root, allow_sim=args.allow_sim).run(transport="stdio")
            return 0
        if args.command == "demo":
            if args.case == "pair":
                return paired_demo(args.path or Path("faultline-demo"))
            if args.case == "drawer":
                from . import mujoco_drawer

                destination = args.path or Path("faultline-drawer")
                if destination.exists():
                    raise ValueError(
                        f"{destination} already exists. Try 'faultline-robotics demo drawer NEW_PATH'."
                    )
                print(
                    "MuJoCo drawer demo. The side routes should fail, the center route should pass."
                )
                status = mujoco_drawer.run_demo(destination)
                print("Run faultline-robotics init --example drawer to edit this scene.")
                return status
            if args.path is None:
                demo.error("An OUTPUT directory is required for a single recording")
            save(example(args.case), args.path)
        elif args.command in ("simulate", "export-test", "rerun"):
            try:
                from . import regression
            except ImportError as error:
                print(
                    f"MuJoCo unavailable ({error}). Install the sim extra with "
                    "python -m pip install 'faultline-robotics[sim]' "
                    "or use '.[sim]' from the checkout.",
                    file=sys.stderr,
                )
                return 2
            if args.command == "export-test":
                test_file = regression.export_test(args.recording, args.path)
                print(f"Wrote {test_file}")
                return 0
            if args.command == "rerun":
                regression.rerun(args.test, controller=args.controller, output=args.path)
            else:
                regression.record(args.case, args.path)
        report: Report
        terminal: dict[str, object] = {}
        upright = reporting.parse_upright(args)
        if (args.path / "libero.json").is_file():
            if upright:
                raise ValueError("Upright checks require a Task recording with poses")
            if (args.path / "manifest.json").exists():
                raise ValueError("Cannot mix tabletop and LIBERO manifests")
            report = libero.rescore(args.path)
            source = "libero_object/0"
            dt = libero.DT
            neighbor = report.first_body
            counts = f"{report.physics_samples} physics samples, {report.controls} controls"
        else:
            trace = load(args.path)
            report = score(trace, upright=upright)
            source = trace.source
            dt = trace.scenario.dt
            if isinstance(trace.scenario, Task):
                assert isinstance(report, TaskReport)
                neighbor = report.first_body
            else:
                neighbor = trace.scenario.neighbor
            counts = f"{len(trace.samples)}/{trace.scenario.steps} physics samples"
            if isinstance(trace.scenario, Task) and trace.scenario.stop_on_success:
                terminal = {"planned_samples": trace.scenario.steps, "stop_on_success": True}
                counts += "  |  stop at first successful control"
            if isinstance(trace.scenario, Task) and trace.scenario.early_success_key:
                terminal = {
                    "planned_samples": trace.scenario.steps,
                    "early_success_key": trace.scenario.early_success_key,
                    "end": asdict(trace.end) if trace.end else None,
                }
                if trace.end:
                    reason = "truncated" if trace.end.truncated else "terminated"
                    counts += (
                        f"  |  {reason} at step {trace.end.step}, "
                        f"{trace.scenario.early_success_key}={trace.end.success}"
                    )
        follow = None
        verdict = report.verdict
        if getattr(args, "follow_up_seconds", None) is not None:
            if not isinstance(report, TaskReport):
                raise ValueError("Follow-up requires a Task recording")
            follow = requested_follow_up(args.path, report.completion, args.follow_up_seconds)
            verdict = gated_verdict(report.verdict, follow)
            terminal["primary_verdict"] = report.verdict
        elif args.command == "inspect" and (args.path / FILENAME).is_file():
            follow = inspect_follow_up(args.path)
        if follow is not None:
            terminal["follow_up"] = asdict(follow)
    except ImportError as error:
        extra = {"serve": "server", "sweep": "sim", "demo": "sim"}.get(
            args.command, args.command
        )
        print(
            f"Optional dependency unavailable ({error}). Install the {extra} extra with "
            f"python -m pip install 'faultline-robotics[{extra}]'.",
            file=sys.stderr,
        )
        return 2
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        pa.ArrowException,
    ) as error:
        print(f"Cannot process recording: {error}", file=sys.stderr)
        return 2

    if getattr(args, "json", False):
        print(
            json.dumps(
                {"source": source, "verdict": verdict, **asdict(report), **terminal},
                allow_nan=False,
            )
        )
    else:
        print(f"{source}  |  {counts}")
        print(
            f"Completion {report.completion}  |  Constraint {report.constraint}  |  Verdict {verdict}"
        )
        if follow is not None:
            scope = "required" if "primary_verdict" in terminal else "informational"
            print(
                f"Follow-up {follow.outcome} over {follow.seconds:g} s ({scope})  |  "
                f"{follow.observed}/{follow.expected} controls  |  {follow.procedure}"
            )
            if follow.first_loss_step is not None:
                print(
                    f"First loss at step {follow.first_loss_step} (+{follow.first_loss_s:g} s)"
                )
            if follow.issue:
                print(f"Data quality: {follow.issue}")
            elif follow.at_end is not None:
                print("Complete at the end" if follow.at_end else "Incomplete at the end")
        if event := report.first_observed:
            print(f"First observed violation at step {event.step} ({event.step * dt:.4f} s)")
            if isinstance(event, RuleViolation):
                print(reporting.rule_evidence(asdict(event)))
            else:
                value, limit = reporting.crossing_values(event.value, event.limit)
                print(f"{neighbor} {event.rule} = {value} > {limit}")
        if isinstance(report, TaskReport):
            if report.completion_failed_step is not None:
                print(f"Completion signal false at hold step {report.completion_failed_step}")
            for check in report.checks:
                first = check.first_observed
                detail = f" at step {first.step}" if first else ""
                if isinstance(check, RuleCheck):
                    if check.limit is not None:
                        detail += f" (limit {check.limit:g} {check.unit})"
                    label = f"{check.name} [{check.version}] {check.rule}"
                    if is_measurement_version(check.version):
                        label = check.name
                        if check.peak is not None:
                            detail += (
                                f"  Peak {check.peak:g} {check.unit} at step {check.peak_step}"
                            )
                    print(f"  {label}  {check.outcome}{detail}")
                    continue
                if check.rule == "tilt_rad":
                    detail += f" (limit {check.limit:.6g} rad, local +Z against world +Z)"
                print(f"  {check.body} {check.rule}  {check.outcome}{detail}")
        if isinstance(report, libero.LiberoReport):
            if report.first_control is not None:
                print(f"Control interval {report.first_control} (zero-based)")
            if peak := report.max_displacement:
                last = "unavailable" if peak.last_m is None else _millimeters(peak.last_m)
                print(
                    f"{peak.body} peak displacement {_millimeters(peak.peak_m)} "
                    f"at step {peak.step}, last sample {last}"
                )
            if motion := report.task_motion:
                seconds = report.controls * libero.INTERVAL * dt
                if report.completion == Outcome.PASS:
                    print(f"LIBERO reported success at {seconds:.2f} s")
                else:
                    print(f"No LIBERO success by the {seconds:.2f} s time limit")
                print(
                    f"Peak target rise {_millimeters(motion.peak_rise_m)}  |  "
                    f"Gripper close commands {motion.close_commands}/{report.controls}"
                )
        for issue in report.issues:
            print(f"Data quality: {issue}")
    if args.command in ("rescore", "rerun"):
        return {Outcome.PASS: 0, Outcome.FAIL: 1, Outcome.INSUFFICIENT_DATA: 2}[verdict]
    return 0


if __name__ == "__main__":
    sys.exit(main())
