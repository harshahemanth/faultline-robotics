"""Shared headless Panda setup for the two editable robosuite examples."""

import numpy as np


def make_panda(scene: str, *, horizon: int, seed: int, lite_physics: bool | None = None):
    """Create a fresh OSC_POSE controller and scene for each matched start."""
    import robosuite

    if robosuite.__version__.startswith("1.4."):
        if lite_physics:
            raise ValueError("robosuite 1.4 uses sim.step. Split physics requires 1.5.")
        from robosuite.controllers import load_controller_config

        np.random.seed(seed)
        options = {"controller_configs": load_controller_config(default_controller="OSC_POSE")}
    elif robosuite.__version__.startswith("1.5."):
        # 1.5 uses a per-environment generator. Its Panda defaults to OSC_POSE.
        options = {"seed": seed}
        if lite_physics is not None:
            options["lite_physics"] = lite_physics
    else:
        raise ValueError(
            f"Unknown Panda configuration in robosuite {robosuite.__version__}. "
            "Try robosuite 1.4.0 or 1.5.2 with MuJoCo 3.3.7."
        )
    try:
        return robosuite.make(
            scene,
            robots="Panda",
            control_freq=20,
            horizon=horizon,
            initialization_noise=None,
            hard_reset=False,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            **options,
        )
    except AssertionError as error:
        import mujoco

        if (robosuite.__version__, mujoco.__version__) == ("1.5.2", "3.17.0"):
            error.add_note(
                "Panda setup failed before recording. For a get_joint_qpos_addr error, "
                "try a fresh Python 3.11 environment with robosuite==1.5.2 and mujoco==3.3.7."
            )
        raise


def panda_gripper(env):
    """robosuite 1.5 stores the grippers by arm, even on the single-arm Panda."""
    gripper = env.robots[0].gripper
    return gripper["right"] if isinstance(gripper, dict) else gripper
