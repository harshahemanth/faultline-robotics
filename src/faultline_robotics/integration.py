"""Small boundaries for simulator owners. No policy framework imported at startup."""

from __future__ import annotations

import hashlib
import json
import platform as host
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .follow_up import FollowUp, FollowUpRecorder
from .measurements import bind_measurement
from .scoring import Report, score
from .trace import (
    EpisodeEnd,
    Reading,
    Recorder,
    Scenario,
    Task,
    TaskRecorder,
    _settled_flag,
    load,
    save,
)

if TYPE_CHECKING:
    import mujoco as mj

CONTEXT_SCHEMA = "faultline.context/1"


@dataclass(frozen=True)
class SimulationInputs:
    """Fingerprints of the inputs shared by two simulator builds, before settling.

    Include all scene assets, the assigned initial state, and all other execution
    settings (policy preprocessing, controllers, platform dependencies, etc.).
    Use a stable serialization that does not include the simulator version.
    """

    scene_sha256: str
    start_sha256: str
    configuration_sha256: str

    def __post_init__(self) -> None:
        for value in (self.scene_sha256, self.start_sha256, self.configuration_sha256):
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("Simulation inputs must be lowercase SHA-256 digests")

    @classmethod
    def from_bytes(
        cls, *, scene: bytes, start: bytes, configuration: bytes
    ) -> SimulationInputs:
        """Hash canonical bytes locally. Only the digests go into the recording."""
        inputs = (scene, start, configuration)
        if not all(isinstance(value, bytes) and value for value in inputs):
            raise ValueError("Supply nonempty bytes for scene, start and configuration")
        return cls(*(hashlib.sha256(value).hexdigest() for value in inputs))


@dataclass(frozen=True)
class Context:
    """Provenance for paired comparisons of external simulation recordings."""

    engine: str
    version: str
    platform: str
    scene: str
    start: str
    seed: int
    policy: str
    inputs: SimulationInputs | None = None
    checkpoint_revision: str | None = None

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        if self.inputs is not None and not isinstance(self.inputs, SimulationInputs):
            raise ValueError("Expected SimulationInputs")
        for f in fields(self):
            if f.name in ("seed", "inputs") or (
                f.name == "checkpoint_revision" and self.checkpoint_revision is None
            ):
                continue
            value = getattr(self, f.name)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(
                    f"Expected a nonempty {f.name} identifier of up to 256 characters"
                )

    def _serialize(self) -> str:
        info = {"schema": CONTEXT_SCHEMA, **asdict(self)}
        if self.inputs is None:
            del info["inputs"]
        if self.checkpoint_revision is None:
            del info["checkpoint_revision"]
        return json.dumps(info, indent=2) + "\n"

    def save(self, trace, path):
        """Store an episode with a context sidecar. Existing paths are never replaced."""
        save(trace, path)
        (Path(path) / "context.json").write_text(self._serialize())


class LeRobotPolicy:
    """Adapt a loaded LeRobot policy with the caller's observation and action processors."""

    def __init__(self, policy, *, preprocess, postprocess):
        self.policy = policy
        self.preprocess = preprocess
        self.postprocess = postprocess

    def reset(self):
        self.policy.reset()
        for processor in (self.preprocess, self.postprocess):
            if callable(getattr(processor, "reset", None)):
                processor.reset()

    def __call__(self, observation):
        return self.postprocess(self.policy.select_action(self.preprocess(observation)))


def _state_array(states, env_index):
    if type(env_index) is not int or env_index < 0:
        raise ValueError("Expected a nonnegative environment index")
    try:
        row = states[env_index]
    except (IndexError, TypeError) as exc:
        raise ValueError("Missing environment in batched state") from exc
    if hasattr(row, "detach"):
        row = row.detach().cpu().numpy()
    row = np.asarray(row, dtype=float)
    if row.shape not in ((7,), (13,)):
        raise ValueError("Expected a batched root pose or root state")
    return row


def capture_isaac(
    recorder, step, *, target_state, neighbor_state, released, quaternion_order, env_index=0
):
    """Copy a single Isaac Lab environment's world pose from batched root-state arrays."""
    if quaternion_order not in ("wxyz", "xyzw"):
        raise ValueError("Choose wxyz or xyzw for this simulator version")
    target = _state_array(target_state, env_index)
    neighbor = _state_array(neighbor_state, env_index)
    quat = neighbor[3:7] if quaternion_order == "wxyz" else neighbor[[6, 3, 4, 5]]
    recorder.capture(
        step,
        target_xyz=target[:3],
        neighbor_xyz=neighbor[:3],
        neighbor_wxyz=quat,
        released=released,
    )


class MujocoRecorder:
    """Record a caller-owned MuJoCo loop. This class never steps the simulator.

    Construct at the settled start. Capture step 0 before the first action, then
    capture every physics step. Use released for a Scenario or completed for a Task.
    Force and joint helpers bind to the model. Supply readings for custom rules only.
    Measurement callbacks share a refreshed, read-only scratch state per sample.
    Stop on False and save the partial recording so the lost evidence is visible.
    """

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        scenario: Scenario | Task,
        *,
        released: Callable[[mj.MjData], bool | None] | None = None,
        completed: Callable[[mj.MjData], bool | np.bool_ | None] | None = None,
        readings: Mapping[str, Callable[[mj.MjData], Reading]] | None = None,
        policy_id: str,
        seed: int,
        settled: bool | np.bool_,
        inputs: SimulationInputs | None = None,
        checkpoint_revision: str | None = None,
    ) -> None:
        import mujoco as mj

        from .sim import _valid, integration_state

        if getattr(data, "model", model) is not model:
            raise ValueError("Use MjData created from the supplied MuJoCo model")
        if not np.isclose(scenario.dt, model.opt.timestep, atol=1e-12, rtol=0):
            raise ValueError("Scenario timestep differs from MuJoCo")
        settled = _settled_flag(settled)
        custom = dict(readings) if readings is not None else {}
        expected: set[str] = set()
        self._readings: dict[str, Callable[[mj.MjData], Reading]] = {}
        if isinstance(scenario, Task):
            for rule in scenario.rules:
                reader = bind_measurement(model, rule)
                if reader is None:
                    expected.add(rule.name)
                else:
                    self._readings[rule.name] = reader
        if expected != custom.keys() or not all(map(callable, custom.values())):
            raise ValueError(
                "Pass one readings callback per custom Rule and none for built-in measurements"
            )
        self._readings.update(custom)
        if isinstance(scenario, Task):
            if not callable(completed) or released is not None:
                raise ValueError("Task requires a completed callback and no released callback")
            bodies = [("protected", rule.body) for rule in scenario.protected]
        else:
            if not callable(released) or completed is not None:
                raise ValueError(
                    "Scenario requires a released callback and no completed callback"
                )
            bodies = [("target", scenario.target), ("neighbor", scenario.neighbor)]
        for role, name in bodies:
            if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) < 0:
                raise ValueError(f"Unknown MuJoCo {role} body {name!r}. Use a body name.")
        model_bytes = np.zeros(mj.mj_sizeModel(model), dtype=np.uint8)
        mj.mj_saveModel(model, None, model_bytes)
        self._state = integration_state(model, data)
        self._context = Context(
            engine="MuJoCo",
            version=mj.mj_versionString(),
            platform=f"{host.system()}-{host.machine()}",
            scene=hashlib.sha256(model_bytes.data).hexdigest(),
            start=hashlib.sha256(self._state.tobytes()).hexdigest(),
            seed=seed,
            policy=policy_id,
            inputs=inputs,
            checkpoint_revision=checkpoint_revision,
        )
        self._model = model
        self._data = data
        self._sample = mj.MjData(model)
        self._released = released
        self._completed = completed
        self._start = float(data.time)
        self._active = settled and _valid(data)
        self._saved: Path | None = None
        self._final_state: bytes | None = None
        self._recorder: Recorder | TaskRecorder
        if isinstance(scenario, Task):
            self._recorder = TaskRecorder(
                scenario, settled=self._active, source="mujoco/adapter"
            )
        else:
            self._recorder = Recorder(scenario, settled=self._active, source="mujoco/adapter")

    @property
    def settled(self) -> bool:
        """Whether the initial state was settled and free from simulator errors."""
        return self._recorder.settled

    @property
    def success_step(self) -> int | None:
        """Stop at this step when a Task requests first-success capture."""
        return self._recorder.success_step if isinstance(self._recorder, TaskRecorder) else None

    def _matches_last_pose(self) -> bool:
        """Catch resets or edits between environment steps without refreshing the sample."""
        return np.array_equal(self._data.qpos, self._sample.qpos) and np.array_equal(
            self._data.qvel, self._sample.qvel
        )

    def _snapshot(self) -> mj.MjData:
        """Recompute measurements at the recorded time without stepping the live scene."""
        import mujoco as mj

        from .sim import STATE, refresh_measurements

        mj.mj_getState(self._model, self._data, self._state, STATE)
        mj.mj_setState(self._model, self._sample, self._state, STATE)
        refresh_measurements(self._model, self._sample)
        return self._sample

    def capture(self, step: int) -> bool:
        """Sample the current state. A simulator warning or clock error ends recording."""
        from .sim import _record_pose, _valid

        expected = self._start + step * self._recorder.scenario.dt
        if (
            not self._active
            or not _valid(self._data)
            or not np.isclose(self._data.time, expected, atol=1e-9, rtol=0)
        ):
            self._active = False
            return False
        # If refresh or a callback raises, never confirm a later terminal success.
        self._active = False
        sample = self._snapshot()
        if isinstance(self._recorder, TaskRecorder):
            assert self._completed is not None
            poses = {}
            for limit in self._recorder.scenario.protected:
                body = sample.body(limit.body)
                poses[limit.body] = (body.xpos, body.xquat)
            self._recorder.capture(
                step,
                completed=self._completed(sample),
                poses=poses,
                readings={name: read(sample) for name, read in self._readings.items()},
            )
            if step == self._recorder.scenario.steps - 1 or step == self.success_step:
                self._final_state = self._state.tobytes()
        else:
            assert self._released is not None
            _record_pose(sample, self._recorder, step, released=self._released(sample))
        self._active = True
        return True

    def save(self, output: str | Path, *, end: EpisodeEnd | None = None) -> Report:
        """Write samples, rules and comparison context to a new directory and score them."""
        if end is None:
            trace = self._recorder.finish()
        else:
            from .sim import _valid

            if not isinstance(self._recorder, TaskRecorder) or not isinstance(end, EpisodeEnd):
                raise ValueError("Only a Task can supply an EpisodeEnd")
            expected = self._start + end.step * self._recorder.scenario.dt
            if (
                not self._active
                or not _valid(self._data)
                or not np.isclose(self._data.time, expected, rtol=0, atol=1e-9)
            ):
                raise ValueError("Cannot confirm termination after an interrupted recording")
            trace = self._recorder.finish(end=end)
        self._context.save(trace, output)
        self._saved = Path(output).absolute()
        return score(trace)

    def follow_up(
        self,
        advance: Callable[[], None],
        *,
        procedure: str,
        seconds: float = 1.0,
    ) -> FollowUp:
        """Observe a live Task after save. The caller advances one control per call.

        Supply the same declared command procedure for both policies. Only use
        when the simulator can legally continue, never after termination or reset.
        A broken clock or simulator warning stops collection and saves partial data.
        """
        from .sim import _valid, integration_state

        if self._saved is None or self._completed is None or not callable(advance):
            raise ValueError("Save a Task first and supply a control-interval callback")
        follow = FollowUpRecorder(self._saved, procedure=procedure, seconds=seconds)
        saved = load(self._saved)
        context = self._saved / "context.json"
        if (
            not self._active
            or not _valid(self._data)
            or self._final_state != integration_state(self._model, self._data).tobytes()
            or not context.is_file()
            or context.read_text() != self._context._serialize()
            or saved.source != self._recorder.source
            or saved.scenario != self._recorder.scenario
            or not saved.samples.equals(self._recorder.finish().samples)
        ):
            raise ValueError("The simulation or saved Task changed before follow-up")
        for step in follow.steps:
            advance()
            expected = self._start + step * saved.scenario.dt
            if (
                not _valid(self._data)
                or not np.isclose(self._data.time, expected, atol=1e-9, rtol=0)
                or not np.isclose(
                    self._model.opt.timestep, saved.scenario.dt, atol=1e-12, rtol=0
                )
            ):
                break
            follow.capture(step, completed=self._completed(self._snapshot()))
        return follow.save()


def evaluate_mujoco(
    model,
    data,
    scenario,
    policy,
    *,
    observe,
    apply_action,
    released=None,
    completed=None,
    readings=None,
    output,
    policy_id,
    seed,
    settled,
    inputs=None,
    checkpoint_revision=None,
):
    """Run from a caller-prepared start, hold each action for one control interval.

    The caller owns initialization, seeding, settling, preprocessing and actuator mapping.
    Only this loop may advance the simulation. Measurements and observations
    use the current scratch state. Only apply_action receives the live MjData.
    """
    import mujoco as mj

    if Path(output).exists():
        raise FileExistsError(output)
    recorder = MujocoRecorder(
        model,
        data,
        scenario,
        released=released,
        completed=completed,
        readings=readings,
        policy_id=policy_id,
        seed=seed,
        settled=settled,
        inputs=inputs,
        checkpoint_revision=checkpoint_revision,
    )
    if recorder.settled and callable(getattr(policy, "reset", None)):
        policy.reset()
    if recorder.capture(0):
        for step in range(1, scenario.steps):
            if (step - 1) % scenario.control_interval == 0:
                apply_action(data, policy(observe(recorder._sample)))
            mj.mj_step(model, data)
            if not recorder.capture(step) or recorder.success_step is not None:
                break
    return recorder.save(output)
