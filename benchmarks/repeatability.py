"""Check full MuJoCo integration states for 20 reruns of each controller."""

import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import mujoco as mj
import numpy as np

from faultline_robotics import Outcome, regression, score, sim

REPEATS = 20


def observe(test, controller):
    # Instrument only this experiment, keeping the normal recorder lightweight.
    capture = sim.capture_pose
    states = []

    def snapshot(model, data, recorder, step, *, released):
        states.append(sim.integration_state(model, data))
        capture(model, data, recorder, step, released=released)

    with patch.object(sim, "capture_pose", snapshot):
        trace = regression.rerun(test, controller=controller)
    return np.stack(states), score(trace)


def main():
    result = {"platform": platform.platform(), "mujoco": mj.mj_versionString()}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        test = root / "test"
        original = regression.record("bump", root / "original")
        regression.export_test(root / "original", test)
        saved = json.loads((test / "start.json").read_text())
        initial = np.array(saved["initial_state"], dtype=np.float64)
        for case, expected in (("bump", Outcome.FAIL), ("lift", Outcome.PASS)):
            reference, report = observe(test, case)
            if (
                report.issues
                or report.completion != Outcome.PASS
                or report.constraint != expected
                or (case == "bump" and report != score(original))
                or reference[0].tobytes() != initial.tobytes()
            ):
                raise RuntimeError(f"Unexpected reference for {case}: {report}")
            identical = 0
            drift = 0.0
            changed = 0
            for _ in range(REPEATS):
                states, current = observe(test, case)
                if states.shape != reference.shape:
                    raise RuntimeError(f"Changed trajectory length for {case}")
                identical += states.tobytes() == reference.tobytes()
                drift = max(drift, float(np.max(np.abs(states - reference))))
                changed += current != report
            result[case] = {
                "reference_shape": list(reference.shape),
                "verdict": report.verdict,
                "first_violation_step": report.first_observed.step
                if report.first_observed
                else None,
                "reruns": REPEATS,
                "bit_identical": identical,
                "max_absolute_state_difference": drift,
                "report_changes": changed,
            }
    print(json.dumps(result, indent=2))
    if any(
        result[c]["bit_identical"] != REPEATS or result[c]["report_changes"]
        for c in ("bump", "lift")
    ):
        raise SystemExit("Detected repeatability differences")


if __name__ == "__main__":
    main()
