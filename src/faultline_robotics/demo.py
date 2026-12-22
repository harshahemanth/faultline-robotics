"""Synthetic evaluator fixtures. These do not simulate rigid-body dynamics."""

from pathlib import Path

from .compare import EXIT, compare
from .reporting import save_report
from .trace import Recorder, Scenario, Trace, save

CASES = ("clean", "bump", "transient", "miss", "tip", "missing")


def paired_demo(output: Path) -> int:
    """Build two synthetic recordings and an offline report using only the installed package."""
    output.mkdir(parents=True, exist_ok=False)
    before, after = output / "before", output / "after"
    save(example("transient"), before)
    save(example("clean"), after)
    result = compare(before, after)
    save_report(result, output / "report")
    case = result["cases"][0]
    print("Synthetic tabletop comparison")
    for label, side in (("Before", "baseline"), ("After", "candidate")):
        run = case[side]
        print(f"{label:<6}  Task {run['completion']}  |  Neighbor motion {run['constraint']}")
    baseline = case["baseline"]
    if event := baseline["first_observed"]:
        print(
            f"At step {event['step']}, the neighbor moved {event['value'] * 1000:g} mm. "
            f"The limit was {baseline['limit_mm']:g} mm."
        )
        print(f"By the final frame it was {baseline['last_mm']:g} mm from its starting point.")
    print(f"Open {output / 'report' / 'index.html'}")
    print("To try your own scene, run faultline-robotics init for an editable MuJoCo example.")
    return EXIT[result["verdict"]]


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
