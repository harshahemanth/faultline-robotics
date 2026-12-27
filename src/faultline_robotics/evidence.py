"""Read the original physics samples. Cached reports never establish a verdict."""

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import libero
from .scoring import Outcome, Report, RuleCheck, RuleViolation, TaskReport, motion_series, score
from .trace import NEIGHBOR_XYZ, EpisodeEnd, Task, load, scenario_spec
from .upright import UprightRules, upright_rules

DATA_FILES = (
    "manifest.json",
    "states.parquet",
    "context.json",
    "start.json",
    "libero.json",
    "poses.parquet",
    "actions.parquet",
    "follow-up.json",
)


def check_files(path: Path) -> None:
    if path.is_symlink() or any((path / name).is_symlink() for name in DATA_FILES):
        raise ValueError("Symbolic links are not accepted in recording bundles")
    if (path / "manifest.json").exists() and (path / "libero.json").exists():
        raise ValueError("Cannot mix tabletop and LIBERO manifests")
    if any((path / name).exists() and not (path / name).is_file() for name in DATA_FILES):
        raise ValueError("Expected regular files in a recording bundle")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Identity:
    family: str
    runtime: str
    scene: str
    start: str
    policy: str
    engine: str
    reset: str | None = None
    simulator: str | None = None
    version: str | None = None
    environment: str | None = None
    configuration: str | None = None
    input_scene: str | None = None
    input_start: str | None = None
    seed: int | None = None
    checkpoint_revision: str | None = None
    initial_state_sha256: str | None = None

    def describe(self):
        return {
            name: getattr(self, name)
            for name in (
                "family",
                "runtime",
                "scene",
                "start",
                "policy",
                "engine",
                "reset",
                "version",
                "seed",
                "checkpoint_revision",
                "initial_state_sha256",
            )
        }

    @property
    def assigned_scene(self) -> str:
        return self.input_scene or self.scene

    @property
    def assigned_start(self) -> str:
        return self.input_start or self.start

    def changes(self, other: "Identity") -> dict:
        """Compare recorded identifiers. Keep assigned and observed starts separate."""
        return {
            "baseline_engine": self.engine,
            "candidate_engine": other.engine,
            "policy_changed": self.policy != other.policy
            or self.checkpoint_revision != other.checkpoint_revision,
            "checkpoint_changed": self.checkpoint_revision != other.checkpoint_revision,
            "seed_changed": self.seed != other.seed,
            "engine_changed": self.simulator != other.simulator,
            "simulator_changed": (self.simulator, self.version)
            != (other.simulator, other.version),
            "version_changed": self.version != other.version,
            "environment_changed": self.environment != other.environment,
            "configuration_changed": self.configuration != other.configuration,
            "scene_changed": self.assigned_scene != other.assigned_scene,
            "start_changed": self.assigned_start != other.assigned_start,
            "recorded_scene_changed": self.scene != other.scene,
            "recorded_start_changed": self.start != other.start,
        }


def _sample_curve(steps, values, buckets, event=None, *, exact=False, limit=None):
    """Retain extrema and the first offending step, without resampling the clock."""
    indices = {0, len(values) - 1}
    if event:
        indices.update(np.flatnonzero(steps == event.step)[:1])
        if limit is not None:
            # Preserve both sides of brief excursions, including returns. A
            # straight line from a peak to the last frame can hide a recovery.
            above = values > limit
            edges = np.flatnonzero(above[1:] != above[:-1])
            for edge in edges[:16]:
                indices.update((int(edge), int(edge + 1)))
            buckets = max(16, buckets)
    finite = np.flatnonzero(np.isfinite(values))
    for block in np.array_split(finite, min(buckets, len(finite)) or 1):
        if len(block):
            indices.add(int(block[values[block].argmax()]))
            indices.add(int(block[values[block].argmin()]))
    return [_point(steps, values, i, exact=exact) for i in sorted(indices)]


def _point(steps, values, index, *, exact=False):
    value = float(values[index])
    return [
        int(steps[index]) if np.isfinite(steps[index]) else None,
        (value if exact else round(value, 7)) if math.isfinite(value) else None,
    ]


@dataclass
class Evidence:
    report: Report
    dt: float
    body: str | None
    steps: np.ndarray
    mm: np.ndarray
    limit_mm: float | None
    identity: Identity | None
    control_interval: int
    lift_mm: np.ndarray | None = None
    poses: pa.Table | None = None
    completion_id: str | None = None
    terminal_task: Task | None = None
    end: EpisodeEnd | None = None

    @property
    def complete(self) -> bool:
        return not self.report.issues and Outcome.INSUFFICIENT_DATA not in (
            self.report.completion,
            self.report.constraint,
        )

    def window(self, step=None, radius=10):
        if type(radius) is not int or not 0 <= radius <= 100:
            raise ValueError("radius must be from 0 to 100")
        if step is None:
            event = self.report.first_observed
            step = (
                event.step
                if event
                else int(self.steps[-1])
                if len(self.steps) and np.isfinite(self.steps[-1])
                else 0
            )
        if type(step) is not int or step < 0:
            raise ValueError("step must be a nonnegative integer")
        if not len(self.mm):
            return []
        pick = np.flatnonzero((self.steps >= step - radius) & (self.steps <= step + radius))
        return [_point(self.steps, self.mm, i) for i in pick[: 2 * radius + 1]]

    def _timed_event(self, body, event):
        if not event:
            return None
        return {
            **asdict(event),
            **({} if isinstance(event, RuleViolation) else {"body": body}),
            "seconds": round(event.step * self.dt, 9),
            "control": (event.step - 1) // self.control_interval if event.step else None,
        }

    def summary(self, *, samples: int = 0) -> dict:
        report = self.report
        event = report.first_observed
        first = self._timed_event(self.body, event)
        finite = np.flatnonzero(np.isfinite(self.mm))
        peak = int(finite[self.mm[finite].argmax()]) if len(finite) else None
        data = {
            "verdict": report.verdict,
            "completion": report.completion,
            "constraint": report.constraint,
            "issues": list(report.issues),
            "first_observed": first,
            "body": self.body,
            "dt": self.dt,
            "samples": len(self.steps),
            "limit_mm": self.limit_mm,
            "peak_mm": float(self.mm[peak]) if peak is not None else None,
            "peak_step": int(self.steps[peak]) if peak is not None else None,
            "last_mm": _point(self.steps, self.mm, -1)[1] if len(self.mm) else None,
            "control_interval": self.control_interval,
        }
        if isinstance(report, TaskReport):
            data["completion_id"] = self.completion_id
            data["completion_failed_step"] = report.completion_failed_step
            if self.terminal_task is not None:
                data["planned_samples"] = self.terminal_task.steps
                if self.terminal_task.stop_on_success:
                    data["stop_on_success"] = True
                else:
                    data["early_success_key"] = self.terminal_task.early_success_key
                    data["end"] = asdict(self.end) if self.end else None
        if isinstance(report, TaskReport | libero.LiberoReport) and report.checks:
            checks = []
            for check in report.checks:
                item = asdict(check)
                if "local_up" in item:
                    item["local_up"] = list(item["local_up"])
                item["first_observed"] = self._timed_event(
                    item.get("body"), check.first_observed
                )
                checks.append(item)
            if samples and self.poses is not None and self.complete:
                # Bound the plot budget across all checks. Score from full-rate data.
                budget = max(2, samples // len(checks))
                by_key = {
                    (item["body"], item["rule"]): (check, item)
                    for check, item in zip(report.checks, checks, strict=True)
                    if "body" in item
                }
                for custom, reading in zip(report.checks, checks, strict=True):
                    if isinstance(custom, RuleCheck):
                        raw = self.poses[f"{custom.name}.reading"].to_numpy()
                        curve = _sample_curve(
                            self.steps, raw, budget, custom.first_observed, exact=True
                        )
                        if custom.rule == "predicate":
                            curve = [[step, bool(value)] for step, value in curve]
                        reading["curve"] = curve
                for body in dict.fromkeys(key[0] for key in by_key):
                    columns = [
                        self.poses[f"{body}.{axis}"].to_numpy() for axis in libero.POSE_AXES
                    ]
                    orientation = "tilt_rad" if (body, "tilt_rad") in by_key else "rotation_rad"
                    _, angular_check = by_key[(body, orientation)]
                    distance, angle = motion_series(
                        np.column_stack(columns[:3]),
                        np.column_stack(columns[3:]),
                        local_up=angular_check.get("local_up"),
                    )
                    for rule, values in (("displacement_m", distance), (orientation, angle)):
                        check, item = by_key[(body, rule)]
                        item["curve"] = _sample_curve(
                            self.steps,
                            values,
                            budget,
                            check.first_observed,
                            exact=rule == "tilt_rad",
                            limit=check.limit,
                        )
                        if check.first_observed:
                            above = values > check.limit
                            item["samples_above_limit"] = int(above.sum())
                            item["intervals_above_limit"] = int(above[0]) + int(
                                np.count_nonzero(above[1:] & ~above[:-1])
                            )
                            item["above_limit_at_end"] = bool(above[-1])
            data["checks"] = checks
        if isinstance(report, libero.LiberoReport) and report.task_motion:
            task = report.task_motion
            data["task"] = {
                "target": libero.BODIES[0],
                "controls": report.controls,
                "elapsed_s": round(report.controls * libero.INTERVAL * self.dt, 9),
                "peak_rise_mm": task.peak_rise_m * 1000,
                "close_commands": task.close_commands,
                "first_close_control": task.first_close_control,
            }
            if samples and self.lift_mm is not None and len(self.lift_mm):
                data["lift"] = _sample_curve(self.steps, self.lift_mm, samples)
        if samples and len(self.mm):
            data["movement"] = _sample_curve(
                self.steps, self.mm, samples, event, limit=self.limit_mm
            )
        return data


def _motion(table, columns):
    xyz = np.array([table[k].to_numpy() for k in columns]).T
    if not len(xyz):
        return np.empty(0)
    with np.errstate(invalid="ignore", over="ignore"):
        return 1000 * np.hypot.reduce(xyz - xyz[0], axis=1)


def _initial(table):
    if len(table) == 0 or table["step"].null_count or table["step"][0].as_py() != 0:
        raise ValueError("Missing step zero")
    return _digest([table.column(i)[0].as_py() for i in range(1, table.num_columns)])


def _required(obj, fields):
    if not isinstance(obj, dict) or any(
        not isinstance(obj.get(k), str) or not obj[k].strip() for k in fields
    ):
        raise ValueError(f"Missing environment identity. Require {', '.join(fields)}")
    return {k: obj[k] for k in fields}


def _libero_identity(path, rows):
    run = json.loads((path / "libero.json").read_text())["run"]
    _required(
        run, ("platform", "weights_sha256", "policy", "initial_state_sha256", "action_mode")
    )
    if any(type(run.get(k)) is not int or run[k] < 0 for k in ("seed", "reset_index")):
        raise ValueError("Missing reset index or seed")
    runtime = run.get("versions", run)
    engine = _required(runtime, ("mujoco", "robosuite", "numpy", "torch"))
    if "versions" in run:
        _required(runtime, ("python_sim", "python_model"))
        engine = runtime
    else:
        engine.update(_required(run, ("python", "python_train")))
    scene = _required(run, ("bddl_sha256", "starts_sha256", "libero_source", "lerobot_source"))
    scene.update(action_mode=run["action_mode"], instruction=run.get("instruction"))
    if not all(
        re.fullmatch("[0-9a-f]{64}", run[key])
        for key in ("initial_state_sha256", "weights_sha256", "starts_sha256", "bddl_sha256")
    ):
        raise ValueError("Invalid state or checkpoint identifier")
    if run["initial_state_sha256"] in run.get("train_initial_states", []):
        raise ValueError("Evaluation start overlaps the recorded training set")
    if type(run.get("quiet_steps")) is not int or run["quiet_steps"] < 25:
        raise ValueError("Missing settling evidence")
    policy = run["weights_sha256"]
    if "revision" in run:
        _required(run, ("revision",))
    if "camera_condition" in run:
        _required(run, ("camera_condition",))
        if (
            "initial_robot_state" not in run
            or np.asarray(run["initial_robot_state"], dtype=float).shape != (8,)
            or not np.isfinite(np.asarray(run["initial_robot_state"], dtype=float)).all()
        ):
            raise ValueError("Missing initial robot state")
        policy += "/" + run["camera_condition"]
    # In a simulator comparison only the build may vary. Settling, resource
    # usage and elapsed time are observations, not inputs to the policy.
    observations = {
        "mujoco",
        "versions",
        "quiet_steps",
        "initial_robot_state",
        "elapsed_seconds",
        "peak_model_mib",
        "peak_simulation_mib",
        "reset_index",
        "initial_state_sha256",
        "seed",
    }
    return Identity(
        "libero",
        _digest([run["platform"], engine]),
        _digest(scene),
        _digest(
            [
                run["initial_state_sha256"],
                run["seed"],
                run["reset_index"],
                run.get("initial_robot_state"),
                _initial(rows),
            ]
        ),
        policy,
        "MuJoCo " + engine["mujoco"],
        run["initial_state_sha256"],
        simulator="MuJoCo",
        version=engine["mujoco"],
        environment=_digest(
            [run["platform"], {k: v for k, v in engine.items() if k != "mujoco"}]
        ),
        configuration=_digest({k: v for k, v in run.items() if k not in observations}),
        input_start=_digest([run["initial_state_sha256"], run["seed"], run["reset_index"]]),
        seed=run["seed"],
        checkpoint_revision=run.get("revision", run["weights_sha256"]),
        initial_state_sha256=run["initial_state_sha256"],
    )


def _trace_identity(path, trace, upright=()):
    scenario = scenario_spec(trace.scenario)
    if upright:
        # Require matching recorded tasks as well as the effective rescore rules.
        scenario["upright"] = [asdict(rule) for rule in upright]
    initial = _initial(trace.samples)
    if isinstance(trace.scenario, Task) and (path / "start.json").exists():
        raise ValueError("A task recording needs context.json, not a tabletop start")
    if (path / "start.json").is_file():
        if (path / "context.json").exists():
            raise ValueError("Conflicting execution contexts")
        raw = json.loads((path / "start.json").read_text())
        _required(raw, ("sha256", "controller", "scene_sha256"))
        signature = raw.pop("sha256")
        payload = json.dumps(raw, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if (
            signature != hashlib.sha256(payload.encode()).hexdigest()
            or raw["schema"] != "faultline.tabletop/1"
        ):
            raise ValueError("Invalid tabletop starting state")
        if _digest(raw["scenario"]) != _digest(scenario):
            raise ValueError("Tabletop scenario changed")
        policy = raw.pop("controller")
        engine = raw.pop("engine")
        _required(engine, ("mujoco", "system", "machine"))
        state = raw.pop("initial_state")
        if (
            not isinstance(state, list)
            or not state
            or not all(type(v) is float and math.isfinite(v) for v in state)
        ):
            raise ValueError("Invalid integration state")
        if trace.source != f"mujoco/{engine['mujoco']}/scripted/{policy}":
            raise ValueError("Controller or simulator does not match the trace")
        return Identity(
            "tabletop",
            _digest(engine),
            _digest(raw),
            _digest([state, initial]),
            policy,
            "MuJoCo " + engine["mujoco"],
            simulator="MuJoCo",
            version=engine["mujoco"],
            environment=_digest({k: v for k, v in engine.items() if k != "mujoco"}),
        )
    if (path / "context.json").is_file():
        from .integration import CONTEXT_SCHEMA, Context, SimulationInputs

        info = json.loads((path / "context.json").read_text())
        if not isinstance(info, dict) or info.pop("schema", None) != CONTEXT_SCHEMA:
            raise ValueError("Unrecognized recording context")
        if not info.get("version"):
            raise ValueError("Unknown simulator version. Record the build in context.json")
        if "inputs" in info:
            if not isinstance(info["inputs"], dict):
                raise ValueError("Invalid simulation inputs")
            info["inputs"] = SimulationInputs(**info["inputs"])
        ctx = Context(**info)
        inputs = ctx.inputs
        # Preserve the v1 fingerprints for existing bundles. Additional source
        # identities can only make the default matching rules stricter.
        runtime = [ctx.engine, ctx.version, ctx.platform]
        scene = [scenario, ctx.scene]
        start = [initial, ctx.start, ctx.seed]
        if inputs:
            runtime.append(inputs.configuration_sha256)
            scene.append(inputs.scene_sha256)
            start.append(inputs.start_sha256)
        return Identity(
            "task" if isinstance(trace.scenario, Task) else "recording",
            _digest(runtime),
            _digest(scene),
            _digest(start),
            ctx.policy,
            f"{ctx.engine} {ctx.version}",
            simulator=ctx.engine,
            version=ctx.version,
            environment=_digest(ctx.platform),
            configuration=inputs.configuration_sha256 if inputs else None,
            input_scene=_digest([scenario, inputs.scene_sha256]) if inputs else None,
            input_start=_digest([inputs.start_sha256, ctx.seed]) if inputs else None,
            seed=ctx.seed,
            checkpoint_revision=ctx.checkpoint_revision,
            initial_state_sha256=inputs.start_sha256
            if inputs
            else ctx.start
            if re.fullmatch("[0-9a-f]{64}", ctx.start)
            else None,
        )
    if not isinstance(trace.scenario, Task) and trace.source.startswith("synthetic/"):
        return Identity(
            "synthetic", "synthetic", _digest(scenario), initial, trace.source, "Synthetic"
        )
    raise ValueError(
        "Missing context.json. Capture simulator, scene and start identifiers with Context"
    )


def inspect_episode(
    path: str | Path, *, identify: bool = False, upright: UprightRules = ()
) -> Evidence:
    path = Path(path)
    check_files(path)
    rules = upright_rules(upright)
    body: str | None
    if (path / "libero.json").is_file():
        if rules:
            raise ValueError("Upright checks require a Task recording with poses")
        libero_report = libero.rescore(path)
        peak = libero_report.max_displacement
        body = libero_report.first_body or (peak.body if peak else libero.BODIES[1])
        poses = pq.ParquetFile(path / "poses.parquet").read()
        displacement_mm = _motion(poses, [f"{body}.{axis}" for axis in "xyz"])
        height = poses[f"{libero.BODIES[0]}.z"].to_numpy()
        return Evidence(
            libero_report,
            libero.DT,
            body,
            poses["step"].to_numpy(),
            displacement_mm,
            libero.DISPLACEMENT * 1000,
            _libero_identity(path, poses) if identify else None,
            libero.INTERVAL,
            np.maximum(0, (height - height[0]) * 1000) if len(height) else None,
            poses=poses,
        )
    trace = load(path)
    scenario = trace.scenario
    report = score(trace, upright=rules)
    limit_mm: float | None
    if isinstance(scenario, Task):
        assert isinstance(report, TaskReport)
        if scenario.protected and not isinstance(report.first_observed, RuleViolation):
            first_body = report.first_body or scenario.protected[0].body
            rule = next(limit for limit in scenario.protected if limit.body == first_body)
            body = rule.body
            displacement_mm = _motion(trace.samples, rule.columns[:3])
            limit_mm = rule.max_displacement * 1000
        else:
            # A failed predicate or joint measurement has no displacement in mm.
            body, displacement_mm, limit_mm = None, np.empty(0), None
    else:
        body = scenario.neighbor
        displacement_mm = _motion(trace.samples, NEIGHBOR_XYZ)
        limit_mm = scenario.max_displacement * 1000
    return Evidence(
        report,
        scenario.dt,
        body,
        trace.samples["step"].to_numpy(),
        displacement_mm,
        limit_mm,
        _trace_identity(path, trace, rules) if identify else None,
        scenario.control_interval,
        poses=trace.samples if isinstance(scenario, Task) else None,
        completion_id=scenario.completion_id if isinstance(scenario, Task) else None,
        terminal_task=scenario
        if isinstance(scenario, Task)
        and (scenario.early_success_key or scenario.stop_on_success)
        else None,
        end=trace.end,
    )
