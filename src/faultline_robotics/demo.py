"""Synthetic evaluator fixtures. These do not simulate rigid-body dynamics."""

from pathlib import Path

from .compare import EXIT, compare
from .reporting import save_report
from .trace import Recorder, Scenario, Trace, save
from .webview import standalone

CASES = ("clean", "bump", "transient", "miss", "tip", "missing")


def paired_demo(output: Path) -> int:
    """Show a regression and its reversal while keeping the original before/after files."""
    output.mkdir(parents=True, exist_ok=False)
    before, after = output / "before", output / "after"
    save(example("transient"), before)
    save(example("clean"), after)
    regression = compare(after, before)
    fixed = compare(before, after)
    regression["labels"] = {"baseline": "Clean run", "candidate": "Bump"}
    fixed["labels"] = {"baseline": "Bump", "candidate": "Clean run"}
    save_report(regression, output / "regression")
    save_report(fixed, output / "report")
    page = standalone(
        regression,
        example={
            "mode": "Synthetic tabletop demo",
            "title": "Both runs reach the goal.",
            "description": "A nearby object exceeds its limit for just three physics steps. "
            "The final frame looks the same in both runs.",
            "choices": ["Regression", "Fix"],
            "alternative": fixed,
        },
    )
    (output / "index.html").write_text(page, encoding="utf-8")

    print("Synthetic tabletop comparison")
    if (
        regression["verdict"] != "FAIL"
        or regression["counts"]["regressed"] != 1
        or fixed["verdict"] != "PASS"
        or fixed["counts"]["improved"] != 1
    ):
        print("Demo check failed. Expected one regression and one improvement.")
        return 2
    case = regression["cases"][0]
    for side in ("baseline", "candidate"):
        run = case[side]
        print(
            f"{side.title():<9}  Task {run['completion']}  |  Neighbor motion {run['constraint']}"
        )
    candidate = case["candidate"]
    if event := candidate["first_observed"]:
        print(
            f"At step {event['step']}, the neighbor moved {event['value'] * 1000:g} mm. "
            f"The limit was {candidate['limit_mm']:g} mm."
        )
        print(f"By the final frame it was {candidate['last_mm']:g} mm from its starting point.")
    for label, result in (("Regression", regression), ("Fix", fixed)):
        verdict = result["verdict"]
        print(f"{label:<10}  Gate {verdict}  |  compare exits {EXIT[verdict]}")
    print("The first failure is expected. The demo completed successfully.")
    print(f"Open {output / 'index.html'} to switch between the regression and the fix.")
    print("To try your own scene, run faultline-robotics init for an editable MuJoCo example.")
    return 0


def example(case: str) -> Trace:
    if case not in CASES:
        raise ValueError(f"Unknown fixture {case}")
    s = Scenario(steps=101, goal=(0.3, 0, 0))
    recorder = Recorder(s, settled=True, source=f"synthetic/{case}")
    for i in range(s.steps):
        t = min(i / 80, 1)
        target = ((0.2 if case == "miss" else 0.3) * t, 0, 0.2 * t * (1 - t))
        bump = (case == "bump" and i >= 42) or (case == "transient" and 42 <= i <= 44)
        neighbor = (0.15, 0.075 if bump else 0.05, 0)
        recorder.capture(
            i,
            target_xyz=target,
            released=i >= 80,
            neighbor_xyz=None if case == "missing" and i == 42 else neighbor,
            neighbor_wxyz=(0.8, 0.6, 0, 0) if case == "tip" and i >= 42 else (1, 0, 0, 0),
        )
    return recorder.finish()
