"""Human and machine-readable views of the same comparison."""

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .compare import EXIT
from .measurements import is_measurement_version
from .upright import stays_upright


def _clean(value):
    return re.sub(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]", " ", str(value))


def crossing_values(value: float, limit: float) -> tuple[str, str]:
    """Show enough significant digits to distinguish a crossing from its limit."""
    for digits in range(6, 18):
        shown = f"{value:.{digits}g}", f"{limit:.{digits}g}"
        if shown[0] != shown[1]:
            return shown
    return str(value), str(limit)


def rule_evidence(event):
    label = event["name"]
    if not is_measurement_version(event["version"]):
        label += f" (version {event['version']})"
    if event["rule"] == "predicate":
        return f"{label} returned false"
    value, limit = crossing_values(event["value"], event["limit"])
    unit = event["unit"]
    return f"{label} measured {value} {unit} > {limit} {unit}"


def _evidence(row):
    if row.get("problem"):
        return row["problem"]
    after = row["candidate"]
    if (
        after.get("stop_on_success")
        and after["completion"] == "FAIL"
        and not after["first_observed"]
    ):
        return f"Candidate timed out after {after['samples'] - 1} physics steps"
    if after["completion"] == "FAIL" and not after["first_observed"]:
        if after.get("completion_failed_step") is not None:
            return (
                f"Task incomplete at step {after['completion_failed_step']} in the hold window"
            )
        if task := after.get("task"):
            return (
                f"Timed out after {task['elapsed_s']:.2f} s, peak lift {task['peak_rise_mm']:.3f} mm, "
                f"{task['close_commands']}/{task['controls']} close commands"
            )
        return "Task did not finish successfully"
    if (
        event := row.get("first_new_constraint")
        or row.get("first_new_motion")
        or after["first_observed"]
        or row["baseline"]["first_observed"]
    ):
        side = "Candidate" if after["first_observed"] else "Baseline"
        if "name" in event:
            return f"{side} {rule_evidence(event)} at {event['seconds']:.4f} s (step {event['step']})"
        if event["rule"] == "displacement_m":
            metric = f"{1000 * event['value']:.3f} mm > {1000 * event['limit']:.3f} mm"
        elif event["rule"] == "tilt_rad":
            value, limit = crossing_values(event["value"], event["limit"])
            metric = f"tilt {value} rad > {limit} rad"
        else:
            metric = f"{event['value']:.3g} rad > {event['limit']:.3g} rad"
        return f"{side} {event['body']} at {event['seconds']:.4f} s (step {event['step']}), {metric}"
    if row["baseline"]["completion"] == "FAIL":
        return "Only the candidate completed the task"
    if after.get("follow_up") or row["baseline"].get("follow_up"):
        return "Both completed the primary task within limits"
    return "Both checks passed"


def _detail(row):
    details = [_evidence(row)]
    if row.get("problem") and (context := row.get("changes")):
        if context["simulator_changed"]:
            details.append(f"{context['baseline_engine']} to {context['candidate_engine']}")
        changed = [
            label
            for key, label in (
                ("policy_changed", "policy"),
                ("environment_changed", "environment"),
                ("configuration_changed", "configuration"),
                ("scene_changed", "scene or rules"),
                ("start_changed", "start or seed"),
            )
            if context[key]
        ]
        if changed:
            details.append("Also changed " + ", ".join(changed))
    if not row.get("problem"):
        for name in ("baseline", "candidate"):
            follow = row[name].get("follow_up")
            if follow and follow["first_loss_step"] is not None:
                ending = "recovered by the end" if follow["at_end"] else "still lost at the end"
                details.append(
                    f"{name.capitalize()} lost completion after {follow['first_loss_s']:g} s "
                    f"(step {follow['first_loss_step']}), {ending}"
                )
        if row.get("matched_on") == "assigned" and row["changes"]["recorded_start_changed"]:
            details.append("Same assigned reset, different recorded start")
    for change, label in (("regressed", "New failure"), ("improved", "Cleared")):
        changed = [
            item["name"] if "name" in item else f"{item['body']} {item['rule'].split('_')[0]}"
            for item in row.get("constraint_changes", row.get("motion_changes", []))
            if item["change"] == change
        ]
        if changed:
            details.append(f"{label} on " + ", ".join(changed))
    upright = [
        f"{check['body']} ({check['limit']} rad)"
        for check in row.get("candidate", {}).get("checks", [])
        if check["rule"] == "tilt_rad"
    ]
    if upright:
        details.append("Tilt replaces rotation for " + ", ".join(upright))
    return " · ".join(details)


def _field(value):
    # Avoid mentions, links, control characters and table delimiters in user data.
    return re.sub(r"[^\w .,:/+()<>·-]", " ", _clean(value)[:280])


def _highlights(report, field):
    matched = [row for row in report["cases"] if not row.get("problem")]
    lines = []
    if report.get("mode") == "simulator" and matched:
        changes = matched[0]["changes"]
        lines.append(
            f"**Simulator comparison** · {field(changes['baseline_engine'])} → "
            f"{field(changes['candidate_engine'])} · Same policy ID"
        )
        revision = matched[0]["identity"].get("checkpoint_revision")
        if revision:
            lines.append("Checkpoint " + field(revision[:12]))
    completion = report.get("transitions", {}).get("completion")
    if completion and (completion["changed"] or lines):
        lines.append(
            f"Task outcomes changed on {completion['changed']} of {completion['paired']} starts "
            f"· {completion['lost']} lost · {completion['gained']} gained"
        )
    if matched and (
        report.get("mode") == "simulator" or report.get("follow_up_seconds") is not None
    ):
        c = report["counts"]
        shares = []
        for side in ("baseline", "candidate"):
            total = c[side + "_completion_passed"]
            failed = c[side + "_completed_with_motion_failure"]
            shares.append(f"{failed}/{total} {side}" if total else f"no {side} successes")
        lines.append("Motion failures among completed tasks · " + " · ".join(shares))
    if report.get("follow_up_seconds") is not None:
        c = report["counts"]
        seconds = report["follow_up_seconds"]
        lines.append(
            f"**Follow-up over {seconds:g} s** · "
            + field(report["procedure"] or "No matched successes")
        )
        for side in ("baseline", "candidate"):
            checked = c[side + "_follow_up_checked"]
            if checked:
                lines.append(
                    f"{side.capitalize()} lost completion on {c[side + '_follow_up_failed']} of "
                    f"{checked} successful tasks · {c[side + '_lost_at_end']} incomplete at {seconds:g} s"
                )
    return ["", *[line + "  " for line in lines]] if lines else []


def markdown(report):
    return _summary(report, lambda value: html.escape(_field(value)))


def terminal(report):
    """Render comparisons as text. Only the Markdown destination needs HTML entities."""
    return _summary(report, _field).rstrip()


def _summary(report, field):
    c = report["counts"]
    warnings = []
    if report["gate"] == "regressions" and c["candidate_failed"] and not c["regressed"]:
        warnings.append(
            "**Candidate failures remain.** An already failing check can get worse. "
            "Use `--gate all` to block every candidate failure."
        )
    lines = [
        f"## Faultline · {report['verdict']}",
        f"{report['paired']} of {report['total']} matched · {c['regressed']} regressed · "
        f"{c['improved']} improved · {c['still_failing']} still failing · "
        f"{c['inconclusive']} inconclusive",
        f"Gate `{report['gate']}` · "
        f"{c['candidate_failed']} candidate failure{'s' if c['candidate_failed'] != 1 else ''} across matched cases",
        *_highlights(report, field),
        "",
        "| Matched cases | Baseline | Candidate |",
        "| --- | ---: | ---: |",
        f"| Completed task | {c['baseline_completion_passed']} | {c['candidate_completion_passed']} |",
        f"| Within limits | {c['baseline_constraint_passed']} | {c['candidate_constraint_passed']} |",
        "",
        *warnings,
        *report["issues"],
        "",
        "| Case | Change | Evidence |",
        "| --- | --- | --- |",
    ]

    rank = ["regressed", "inconclusive", "still_failing", "improved", "unchanged"]
    for row in sorted(report["cases"], key=lambda r: rank.index(r["change"]))[:20]:
        lines.append(f"| {field(row['case'])} | {row['change']} | {field(_detail(row))} |")
    if report["total"] > 20:
        lines.extend(["", "Showing 20 cases. See the full report for all results."])
    return "\n".join(lines) + "\n"


def junit(report):
    suite = ET.Element("testsuite", name="faultline")
    for row in report["cases"]:
        test = ET.SubElement(suite, "testcase", name=_clean(row["case"]), classname="faultline")
        detail = _clean(_detail(row))
        if row.get("problem"):
            ET.SubElement(test, "error", message=detail)
        elif row["change"] == "regressed" or (
            report["gate"] == "all"
            and row["candidate"].get("gate_verdict", row["candidate"]["verdict"]) == "FAIL"
        ):
            ET.SubElement(test, "failure", message=detail)
        ET.SubElement(test, "system-out").text = detail
    if report["paired"] < report["min_pairs"]:
        case = ET.SubElement(
            suite, "testcase", name="minimum matched cases", classname="faultline"
        )
        ET.SubElement(case, "error", message=report["issues"][0])
    suite.set("tests", str(len(suite)))
    for tag in ("error", "failure"):
        suite.set(tag + "s", str(len(suite.findall(f"testcase/{tag}"))))
    return ET.tostring(suite, encoding="unicode") + "\n"


def add_gate(parser):
    parser.add_argument(
        "--gate",
        choices=("all", "regressions"),
        default="all",
        help="all (default) blocks every candidate failure. regressions blocks only "
        "PASS to FAIL on completion or a constraint. Task and LIBERO check each "
        "body and rule. A larger movement can pass if the same check already failed.",
    )


def add_upright(parser):
    parser.add_argument(
        "--upright",
        action="append",
        nargs=2,
        metavar=("BODY", "MAX_TILT_RAD"),
        help="For a Task with poses, replace this body's full rotation check with a tilt limit "
        "in radians between local +Z and world +Z. Repeat for more bodies.",
    )


def parse_upright(args):
    return [
        stays_upright(body, max_tilt=float(limit))
        for body, limit in (getattr(args, "upright", None) or ())
    ]


def add_follow_up(parser):
    parser.add_argument(
        "--follow-up-seconds",
        type=float,
        metavar="SECONDS",
        help="Require each successful Task to stay complete at every control boundary "
        "for this duration. Missing follow-up evidence blocks the gate.",
    )


def add_compare(commands):
    p = commands.add_parser(
        "compare",
        help="compare a baseline and candidate on matched starts",
        description="Recompute verdicts on two recordings or directories of named recordings. "
        "Exit 0 if the gate passes, 1 if blocked, 2 for incompatible or missing evidence.",
    )
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    add_gate(p)
    add_upright(p)
    add_follow_up(p)
    p.add_argument(
        "--mode",
        choices=("policy", "simulator"),
        default="policy",
        help="policy requires matching builds. simulator requires different versions "
        "of the same engine, with unchanged policy and matched inputs.",
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--min-pairs", type=int, default=1)
    p.add_argument(
        "--json", action="store_true", help="write the complete comparison to stdout"
    )
    p.add_argument(
        "--out", type=Path, help="new directory for HTML, JSON, Markdown and JUnit XML"
    )
    p.add_argument(
        "--clip", type=Path, help="embed an optional MP4 in the HTML report (25 MiB maximum)"
    )


def save_report(report, output, *, clip=None):
    """Write HTML, JSON, Markdown and JUnit views of a comparison to a new directory."""
    from .webview import standalone

    output = Path(output)
    text = json.dumps(report, allow_nan=False)
    files = {
        "comparison.json": text + "\n",
        "summary.md": markdown(report),
        "junit.xml": junit(report),
        "index.html": standalone(report, clip=clip),
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        (output / name).write_text(value, encoding="utf-8")


def run_compare(args):
    from .compare import compare

    if args.clip and not args.out:
        raise ValueError("--clip requires --out")
    report = compare(
        args.baseline,
        args.candidate,
        gate=args.gate,
        mode=args.mode,
        follow_up_seconds=args.follow_up_seconds,
        min_pairs=args.min_pairs,
        workers=args.workers,
        upright=parse_upright(args),
    )
    if args.out:
        save_report(report, args.out, clip=args.clip)
    print(json.dumps(report, allow_nan=False) if args.json else terminal(report))
    return EXIT[report["verdict"]]
