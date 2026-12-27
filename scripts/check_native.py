"""Require named native episodes to run from the installed package in CI."""

import argparse
from pathlib import Path
from xml.etree import ElementTree

REACH = "test_native_reach_preserves_observations_and_matches_direct_recording"
PICKPLACE = "test_native_pickplace_blocks_the_shortcut_and_accepts_a_fresh_fix"
PANDA_ROUTES = {
    f"{REACH}[{mode}-{route}]"
    for mode in ("default", "classic")
    for route in ("high-PASS", "low-FAIL")
}
CASES = {
    "fetchpush-1.4.3": {
        "test_fetch_push_matches_every_substep_and_preserves_native_transitions",
        "test_fetch_example_blocks_the_fast_push_after_both_placements",
        "test_fetch_goal_is_part_of_the_inferred_and_assigned_start",
        "test_fetch_timeout_does_not_pad_missing_physics_steps",
    },
    "robosuite-1.4.0": {f"{REACH}[high-PASS]", f"{REACH}[low-FAIL]", PICKPLACE},
    "robosuite-1.5.2": PANDA_ROUTES | {PICKPLACE},
    "robosuite-1.5.2-resolved": PANDA_ROUTES,
    "metaworld-3.1.2": {"test_drawer_speed_blocks_a_faster_pull_and_accepts_a_fresh_fix"}
    | {
        f"test_reach_success_requires_environment_termination[{mode}-{seed}]"
        for mode in ("terminal", "manual")
        for seed in (7, 11, 19)
    },
}


def check_native(suite: str, report: Path) -> None:
    """A green pytest run with optional simulator tests missing is insufficient."""
    tree = ElementTree.parse(report)
    missing = CASES[suite] - {case.get("name") for case in tree.iter("testcase")}
    if missing:
        raise SystemExit(f"{suite} missing native cases: {sorted(missing)}")
    for status in ("skipped", "error", "failure"):
        if tree.find(f".//{status}") is not None:
            raise SystemExit(f"{suite} reported {status}")
    print(f"{suite} ran all {len(CASES[suite])} required native cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=CASES)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    check_native(args.suite, args.report)
