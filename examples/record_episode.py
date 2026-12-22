"""Record a single placement or a matched pair from synthetic physics samples."""

import argparse
import platform
from pathlib import Path

from faultline_robotics import Context, Recorder, Scenario, save


def record_transfer(readings, *, settled, source):
    scenario = Scenario(
        steps=101,  # Baseline plus 100 integrations, even if the stream ends early.
        dt=0.002,
        control_interval=20,
        target="can",
        goal=(0.3, 0.0, 0.05),
        goal_radius=0.02,
        hold_steps=10,
        neighbor="bottle",
        max_displacement=0.01,
        max_rotation=0.2,
    )
    recorder = Recorder(scenario, settled=settled, source=source)
    for step, target, released, position, orientation in readings:
        recorder.capture(
            step,
            target_xyz=target,
            released=released,
            neighbor_xyz=position,
            neighbor_wxyz=orientation,
        )
    return recorder.finish()


def synthetic_readings(*, bump=True):
    """Replace this stream with time-aligned readings from your own physics loop."""
    for step in range(101):
        target = (0.3 * min(step / 80, 1), 0.0, 0.05)
        released = step >= 80
        # Only the baseline bumps the bottle between observations at steps 40 and 60.
        position = (0.15, 0.112 if bump and 42 <= step <= 44 else 0.1, 0.08)
        yield step, target, released, position, (1.0, 0.0, 0.0, 0.0)


def record_pair(output: Path):
    """Save comparable recordings under the same case name on both sides."""
    output.mkdir(parents=True, exist_ok=False)
    for side, policy, bump in (("baseline", "bump", True), ("candidate", "clear", False)):
        context = Context(
            engine="synthetic",
            version="1",
            platform=f"{platform.system()}-{platform.machine()}",
            scene="can-and-bottle-v1",
            start="placement-01",
            seed=0,
            policy=policy,
        )
        trace = record_transfer(
            synthetic_readings(bump=bump), settled=True, source="example/placement"
        )
        context.save(trace, output / side / "placement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new recording directory")
    parser.add_argument("--pair", action="store_true", help="record a baseline and candidate")
    args = parser.parse_args()
    try:
        if args.pair:
            record_pair(args.output)
            print(f"Saved baseline and candidate recordings to {args.output}")
        else:
            trace = record_transfer(
                synthetic_readings(), settled=True, source="synthetic/placement"
            )
            save(trace, args.output)
            print(f"Saved {trace.samples.num_rows} samples to {args.output}")
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new output directory.")
