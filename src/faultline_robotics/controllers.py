"""Scripted controls for the built-in tabletop. Positions use world metres."""

CONTROLLERS = ("clean", "bump", "miss", "lift")
RELEASE_AFTER = 1100


def waypoints(case: str):
    if case == "lift":
        return None
    if case not in CONTROLLERS:
        raise ValueError(f"Unknown transfer case {case!r}")
    # World-space gripper waypoints, in metres. The low route nudges the
    # neighbor with the target before lifting clear of the table.
    x_end = 0.08 if case == "miss" else 0.16
    x_lift = -0.025 if case == "bump" else -0.16
    return [
        (0, -0.16, 0.095),
        (200, x_lift, 0.095),
        (400, x_lift, 0.205),
        (800, x_end, 0.205),
        (1000, x_end, 0.095),
        (RELEASE_AFTER, x_end, 0.095),
        (1300, x_end, 0.205),
    ]


def lift(target, neighbor, gripper, goal, holding):
    """Lift until the observed target clears the neighbor, then move and lower."""
    x, _, z = gripper
    if not holding:
        destination_z = goal[2] + 0.18
        destination_x = goal[0]
    elif abs(target[0] - goal[0]) <= 0.002:
        destination_z = goal[2] + 0.07
        destination_x = goal[0]
    else:
        destination_z = neighbor[2] + 0.18
        destination_x = goal[0] if target[2] >= neighbor[2] + 0.075 else x

    # Cap the motion along each axis at 0.3 m/s at the scene's 500 Hz rate.
    def advance(current, destination):
        return current + max(-0.0006, min(0.0006, destination - current))

    return advance(x, destination_x), 0, advance(z, destination_z)
