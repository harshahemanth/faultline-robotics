"""Small boundaries for simulator owners. No policy framework imported at startup."""

from __future__ import annotations

import hashlib
import json
import platform as host
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .scoring import Report, score
from .trace import Recorder, Scenario, save

if TYPE_CHECKING:
    import mujoco as mj

CONTEXT_SCHEMA = "faultline.context/1"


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

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        for f in fields(self):
            if f.name == "seed":
                continue
            value = getattr(self, f.name)
            if not isinstance(value, str) or not value.strip() or len(value) > 256:
                raise ValueError(
                    f"Expected a nonempty {f.name} identifier of up to 256 characters"
                )

    def save(self, trace, path):
        """Store a v1 episode with a context sidecar. Existing paths are never replaced."""
        save(trace, path)
        info = {"schema": CONTEXT_SCHEMA, **asdict(self)}
        (Path(path) / "context.json").write_text(json.dumps(info, indent=2) + "\n")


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
    capture every physics step. The release callback reads the current state.
    Stop on False and save the partial recording so the lost evidence is visible.
    """

    def __init__(
        self,
        model: mj.MjModel,
        data: mj.MjData,
        scenario: Scenario,
        *,
        released: Callable[[mj.MjData], bool | None],
        policy_id: str,
        seed: int,
        settled: bool,
    ) -> None:
        import mujoco as mj

        from .sim import _valid, integration_state

        if getattr(data, "model", model) is not model:
            raise ValueError("Use MjData created from the supplied MuJoCo model")
        if not np.isclose(scenario.dt, model.opt.timestep, atol=1e-12, rtol=0):
            raise ValueError("Scenario timestep differs from MuJoCo")
        if type(settled) is not bool:
            raise ValueError("Specify whether the start settled")
        for role, name in (("target", scenario.target), ("neighbor", scenario.neighbor)):
            if mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) < 0:
                raise ValueError(f"Unknown MuJoCo {role} body {name!r}. Use a body name.")
        model_bytes = np.zeros(mj.mj_sizeModel(model), dtype=np.uint8)
        mj.mj_saveModel(model, None, model_bytes)
        self._context = Context(
            engine="MuJoCo",
            version=mj.mj_versionString(),
            platform=f"{host.system()}-{host.machine()}",
            scene=hashlib.sha256(model_bytes.data).hexdigest(),
            start=hashlib.sha256(integration_state(model, data).tobytes()).hexdigest(),
            seed=seed,
            policy=policy_id,
        )
        self._model = model
        self._data = data
        self._released = released
        self._start = float(data.time)
        self._active = settled and _valid(data)
        self._recorder = Recorder(scenario, settled=self._active, source="mujoco/adapter")

    @property
    def settled(self) -> bool:
        """Whether the initial state was settled and free from simulator errors."""
        return self._recorder.settled

    def capture(self, step: int) -> bool:
        """Copy current poses. A simulator warning or clock error ends this recording."""
        from .sim import _valid, capture_pose

        expected = self._start + step * self._recorder.scenario.dt
        if (
            not self._active
            or not _valid(self._data)
            or not np.isclose(self._data.time, expected, atol=1e-9, rtol=0)
        ):
            self._active = False
            return False
        capture_pose(self._model, self._data, self._recorder, step, released=self._released)
        return True

    def save(self, output: str | Path) -> Report:
        """Write samples, rules and comparison context to a new directory and score them."""
        trace = self._recorder.finish()
        self._context.save(trace, output)
        return score(trace)


def evaluate_mujoco(
    model,
    data,
    scenario,
    policy,
    *,
    observe,
    apply_action,
    released,
    output,
    policy_id,
    seed,
    settled,
):
    """Run from a caller-prepared start, hold each action for one control interval.

    The caller owns initialization, seeding, settling, preprocessing and actuator mapping.
    Only this loop may advance the simulation. Callbacks receive a live MjData.
    """
    import mujoco as mj

    if Path(output).exists():
        raise FileExistsError(output)
    recorder = MujocoRecorder(
        model,
        data,
        scenario,
        released=released,
        policy_id=policy_id,
        seed=seed,
        settled=settled,
    )
    if recorder.settled and callable(getattr(policy, "reset", None)):
        policy.reset()
    if recorder.capture(0):
        for step in range(1, scenario.steps):
            if (step - 1) % scenario.control_interval == 0:
                apply_action(data, policy(observe(data)))
            mj.mj_step(model, data)
            if not recorder.capture(step):
                break
    return recorder.save(output)
