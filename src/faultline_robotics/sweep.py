"""Fresh paired trials for the built-in transfer with varied obstacle locations."""

import json
from pathlib import Path

import numpy as np

from .controllers import CONTROLLERS
from .reporting import add_gate

MAX_TRIALS = 1000


def validate(baseline, candidate, trials, seed):
    if baseline not in CONTROLLERS or candidate not in CONTROLLERS:
        raise ValueError("Expected a built-in controller")
    if type(trials) is not int or not 1 <= trials <= MAX_TRIALS:
        raise ValueError(f"trials must be between 1 and {MAX_TRIALS}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")


def run_sweep(baseline, candidate, output, *, trials=10, seed=0, progress=None):
    """Integrate both controllers afresh from each settled start and retain raw traces."""
    import mujoco as mj

    from . import regression, sim

    validate(baseline, candidate, trials, seed)
    output = Path(output)
    model = mj.MjModel.from_xml_string(sim.TABLETOP)
    rng = np.random.default_rng(seed)
    # Keep the obstacle on the table and away from the target and goal at reset.
    offsets = rng.uniform([-0.035, -0.085], [0.035, 0.085], size=(trials, 2))
    experiment = {
        "schema": "faultline.sweep/1",
        "baseline": baseline,
        "candidate": candidate,
        "seed": seed,
        "trials": trials,
        "neighbor_xy_m": offsets.tolist(),
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "sweep.json").write_text(json.dumps(experiment, indent=2) + "\n")
    for i, xy in enumerate(offsets, 1):
        data = mj.MjData(model)
        data.joint(1).qpos[:2] = xy
        if not sim._settle(model, data, 500):
            raise ValueError(f"Start {i} did not settle")
        start = sim.integration_state(model, data)
        key = f"trial-{i:04}"
        for side, name in (("baseline", baseline), ("candidate", candidate)):
            regression._record(model, name, start, output / side / key)
        if progress:
            progress(i)
    return output / "baseline", output / "candidate"


def add_sweep(commands):
    p = commands.add_parser(
        "sweep", help="run paired MuJoCo controllers on varied obstacle positions"
    )
    p.add_argument("baseline", choices=CONTROLLERS)
    p.add_argument("candidate", choices=CONTROLLERS)
    p.add_argument("output", type=Path, help="new directory for both suites and a comparison")
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    add_gate(p)
    p.add_argument("--json", action="store_true")


def command(args):
    from .compare import EXIT, compare
    from .reporting import markdown, save_report

    a, b = run_sweep(
        args.baseline, args.candidate, args.output, trials=args.trials, seed=args.seed
    )
    result = compare(a, b, gate=args.gate, min_pairs=args.trials)
    result["labels"] = {"baseline": args.baseline, "candidate": args.candidate}
    save_report(result, args.output / "report")
    print(json.dumps(result, allow_nan=False) if args.json else markdown(result).rstrip())
    return EXIT[result["verdict"]]
