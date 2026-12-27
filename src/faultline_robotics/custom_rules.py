"""Test a button interlock and a speed limit at every MuJoCo step."""

import argparse
from pathlib import Path

import numpy as np

from faultline_robotics import GymnasiumRecorder, Rule, Task, compare, save_report
from faultline_robotics.gymnasium_buttons import confirmed, make_env
from faultline_robotics.webview import standalone

# Change the version when you change how a reading is computed.
TASK = Task(
    steps=31,
    dt=0.005,
    control_interval=10,
    completion_id="confirm-depth-5mm-v1",
    hold_steps=3,
    early_success_key="is_success",
    rules=(
        Rule("Button interlock", version="1"),
        Rule("Confirm speed", version="1", max_value=0.25, unit="m/s"),
    ),
)


def interlock(data):
    """Return true unless both buttons are depressed by at least 3 mm."""
    confirm = data.joint("confirm").qpos[0]
    cancel = data.joint("cancel").qpos[0]
    return not (confirm >= 0.003 and cancel >= 0.003)


def speed(data):
    return abs(data.joint("confirm").qvel[0])


def record(output, policy, actions):
    with make_env() as env:
        env.reset(seed=7)
        data = env.unwrapped.data
        settled = bool(np.all(data.qvel == 0) and np.all(data.qacc == 0))
        recorder = GymnasiumRecorder(
            env,
            TASK,
            completed=confirmed,
            readings={"Button interlock": interlock, "Confirm speed": speed},
            seed=7,
            policy_id=policy,
            settled=settled,
        )
        for action in actions:
            _, _, terminated, truncated, _ = recorder.step(np.asarray(action))
            if terminated or truncated:
                break
        return recorder.save(output / policy)


def run(output: Path) -> int:
    output.mkdir(parents=True, exist_ok=False)
    # Pairs of actuator commands for Confirm and Cancel. Run each policy from reset.
    for name, actions in (
        ("baseline", [(0.3, 0), (0.8, 0)]),
        ("shortcut", [(0.8, 0.4)]),
        ("adjusted", [(0.35, 0), (0.68, 0)]),
    ):
        report = record(output, name, actions)
        print(f"{name}  |  Task {report.completion}  |  Constraints {report.constraint}")

    change = compare(output / "baseline", output / "shortcut")
    fix = compare(output / "shortcut", output / "adjusted")
    save_report(change, output / "regression")
    save_report(fix, output / "fix")
    page = standalone(
        change,
        example={
            "mode": "Gymnasium · MuJoCo · Custom rules",
            "title": "What happened between two button readings?",
            "description": "Each controller pressed Confirm. Select a rule to check the speed "
            "of the press or see when both buttons were down together.",
            "choices": ["Shortcut", "Adjusted press"],
            "alternative": fix,
        },
    )
    (output / "index.html").write_text(page, encoding="utf-8")
    print(f"Regression {change['verdict']}  |  Fix {fix['verdict']}")
    print(f"Open {output / 'index.html'}")
    if "INSUFFICIENT_DATA" in (change["verdict"], fix["verdict"]):
        return 2
    # The walkthrough succeeds only when both intended violations and the fix reproduce.
    case = change["cases"][0]
    broken = {
        check["name"] for check in case["constraint_changes"] if check["change"] == "regressed"
    }
    return (
        0
        if (
            case["baseline"]["verdict"] == case["candidate"]["completion"] == "PASS"
            and broken == {"Button interlock", "Confirm speed"}
            and fix["verdict"] == "PASS"
        )
        else 1
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new folder for recordings and reports")
    args = parser.parse_args()
    try:
        raise SystemExit(run(args.output))
    except FileExistsError:
        parser.error("Choose a new output directory")
    except ImportError as error:
        parser.error(f"{error}. Install the gymnasium extra in this environment.")
