"""Run the same editable example distributed by `faultline-robotics init`."""

from faultline_robotics.mujoco_pair import main, run

__all__ = ["run"]

if __name__ == "__main__":
    raise SystemExit(main())
